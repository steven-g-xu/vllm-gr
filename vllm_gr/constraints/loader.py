# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Construct independent CPU/CUDA/NPU Backends from a canonical Artifact."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from vllm_gr.config.models import (
    DEFAULT_DEPLOYMENT,
    MAX_CONSTRAINT_CANDIDATE_WIDTH,
    ConstraintBackendKind,
    ConstraintTableSpec,
)
from vllm_gr.constraints import readiness as constraint_readiness
from vllm_gr.constraints.artifact import load_constraint_table_artifact
from vllm_gr.constraints.backend import (
    BackendState,
    Capabilities,
    ConstraintBackend,
    ConstraintBackendInfo,
)
from vllm_gr.constraints.cpu_backend import CPUConstraintBackend
from vllm_gr.constraints.npu_tables import build_npu_stage_vocab, npu_trie_arrays
from vllm_gr.constraints.readiness import ReadinessCase, readiness_cases
from vllm_gr.constraints.table import (
    CONSTRAINT_TABLE_TENSOR_NAMES,
    ConstraintTable,
    token_id_window,
)

if TYPE_CHECKING:
    from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
    from vllm_gr.constraints.npu_backend import NPUConstraintBackend
    from vllm_gr.ops.npu.rec_constrained_topk import NPUConstraintOp

_LOGIT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_loader_inputs(
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
) -> None:
    if not isinstance(device, torch.device):
        raise ValueError(f"constraint device must be torch.device, got {device!r}")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"constraint vocab_size must be positive, got {vocab_size!r}")
    if dtype not in _LOGIT_DTYPES:
        raise ValueError(f"constraint dtype must be fp16/bf16/fp32, got {dtype}")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"constraint max_rows must be positive, got {max_rows!r}")


def _backend_info(
    table: ConstraintTable,
    *,
    backend: ConstraintBackendKind,
    max_top_k: int,
    max_rows: int,
    host_memory_bytes: int,
    device_memory_bytes: int,
    capabilities: Capabilities = Capabilities(),
) -> ConstraintBackendInfo:
    return ConstraintBackendInfo(
        table_metadata=table.metadata,
        backend=backend,
        max_top_k=max_top_k,
        max_rows=max_rows,
        host_memory_bytes=host_memory_bytes,
        device_memory_bytes=device_memory_bytes,
        capabilities=capabilities,
    )


def _max_top_k(config: ConstraintTableSpec) -> int:
    max_top_k = config.max_top_k
    assert max_top_k is not None
    return max_top_k


def _load_table(config: ConstraintTableSpec, *, vocab_size: int) -> ConstraintTable:
    assert config.path is not None
    assert config.artifact_digest is not None
    assert config.tokenizer_digest is not None
    return load_constraint_table_artifact(
        config.path,
        expected_digest=config.artifact_digest,
        expected_tokenizer_digest=config.tokenizer_digest,
        expected_vocab_size=vocab_size,
        expected_format=config.format,
    )


def _reject_unsupported_last_vocab_prefix(table: ConstraintTable) -> None:
    """Fail closed for a known fused-kernel t0 boundary limitation.

    The current kernel rejects ``t0 == vocab_size - 1`` before reading the
    otherwise-valid final CSR offset. Without retaining a Host fallback, the
    only semantics-preserving Python behavior is to reject such an Artifact.
    """

    vocab = table.metadata.vocab_size
    for trie_id in range(table.metadata.trie_count):
        last = (trie_id + 1) * vocab - 1
        if int(table.prefix1_offsets[last]) != int(table.prefix1_offsets[last + 1]):
            raise RuntimeError(
                "NPU rec_constrained_topk does not support an active prefix at "
                "token ID vocab_size - 1; use the CPU Backend or a fixed NPU kernel"
            )


def _upload_table_tensor(array: NDArray[Any], device: torch.device) -> torch.Tensor:
    # Canonical arrays are permanently read-only. Use a writable staging copy
    # so torch.from_numpy never observes a non-writable buffer.
    staging = np.array(array, copy=True)
    try:
        return torch.from_numpy(staging).to(device=device)
    finally:
        del staging


def _unique_storage_bytes(tensors: dict[str, torch.Tensor]) -> int:
    """Count each owned storage once, independent of allocator state."""

    seen: set[tuple[str, int, int]] = set()
    total = 0
    for tensor in tensors.values():
        storage = tensor.untyped_storage()
        size = int(storage.nbytes())
        key = (str(tensor.device), int(storage.data_ptr()), size)
        if key not in seen:
            seen.add(key)
            total += size
    return total


def _upload_npu_backend(
    table: ConstraintTable,
    *,
    device: torch.device,
    op: NPUConstraintOp,
    max_top_k: int,
    max_rows: int,
    enable_npu_stage_vocab: bool = False,
    stage_lm_head: bool = DEFAULT_DEPLOYMENT.npu_stage_lm_head,
) -> tuple[NPUConstraintBackend, tuple[ReadinessCase, ...]]:
    from vllm_gr.constraints.npu_backend import NPUConstraintBackend

    cases = tuple(
        case
        for trie_id in range(table.metadata.trie_count)
        for case in readiness_cases(table, max_top_k, trie_id)
    )
    device_tables: dict[str, torch.Tensor] = {}
    trie_tables: list[tuple[torch.Tensor, ...]] = []
    stage_vocab = None
    backend: NPUConstraintBackend | None = None

    def upload(array: NDArray[Any], target: torch.device) -> torch.Tensor:
        tensor = _upload_table_tensor(array, target)
        device_tables[f"owned_{len(device_tables)}"] = tensor
        return tensor

    try:
        for trie_id in range(table.metadata.trie_count):
            trie_tables.append(
                tuple(upload(array, device) for array in npu_trie_arrays(table, trie_id))
            )
        if enable_npu_stage_vocab and stage_lm_head:
            stage_vocab = build_npu_stage_vocab(table, device, upload)
            if stage_vocab is not None:
                device_tables.update(stage_vocab.owned_tensors())
        constraint_readiness.synchronize(device)
        info = _backend_info(
            table,
            backend=ConstraintBackendKind.NPU,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=_unique_storage_bytes(device_tables),
            capabilities=Capabilities(host_routing=True, sliced_logits=stage_vocab is not None),
        )
        backend = NPUConstraintBackend(
            first_token_ids=trie_tables[0][0],
            prefix1_offsets=trie_tables[0][1],
            prefix1_values=trie_tables[0][2],
            prefix1_pair_keys=trie_tables[0][3],
            prefix2_value_offsets=trie_tables[0][4],
            prefix2_values=trie_tables[0][5],
            info=info,
            op=op,
            stage_vocab=stage_vocab,
            trie_tables=tuple(trie_tables),
        )
        return backend, cases
    except BaseException:
        if backend is not None:
            backend.close()
        stage_vocab = None
        trie_tables.clear()
        device_tables.clear()
        raise


def _upload_cuda_backend(
    table: ConstraintTable,
    *,
    device: torch.device,
    max_top_k: int,
    max_rows: int,
) -> tuple[CUDAConstraintBackend, tuple[ReadinessCase, ...]]:
    from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
    from vllm_gr.ops.cuda.rec_constrained_topk import validate_cuda_sort_capacity

    validate_cuda_sort_capacity(
        table.max_first_degree,
        table.metadata.max_prefix1_degree,
        table.metadata.max_prefix2_degree,
    )
    # device readiness costs ~60 ms per trie (3 kernel launches + host checks); at 87,796
    # tries that is ~90 min of startup. Verify a deterministic sample instead of every trie.
    _tc = table.metadata.trie_count
    _ids = (range(_tc) if _tc <= 64 else sorted({*range(16), *range(_tc - 16, _tc),
                                                  *(i * (_tc - 1) // 31 for i in range(32))}))
    cases = tuple(
        case
        for trie_id in _ids
        for case in readiness_cases(table, max_top_k, trie_id)
    )
    device_tables: dict[str, torch.Tensor] = {}
    backend: CUDAConstraintBackend | None = None
    try:
        for name in CONSTRAINT_TABLE_TENSOR_NAMES:
            host = getattr(table, name)
            if name == "prefix1_offsets" and table.metadata.trie_count > 1:
                # device ABI: [first_base, first_stride, offsets...] so the kernel reads the
                # row geometry without a signature change (single-trie tables are unchanged).
                host = np.concatenate(
                    [np.asarray([table.metadata.first_base, table.metadata.row_stride], np.int32), host]
                )
            device_tables[name] = _upload_table_tensor(host, device)
        if table.metadata.trie_count > 1:
            device_tables["first_token_offsets"] = _upload_table_tensor(table.root_offsets, device)
        constraint_readiness.synchronize(device)
        window = token_id_window(table.first_token_ids, table.prefix1_values, table.prefix2_values)
        info = _backend_info(
            table,
            backend=ConstraintBackendKind.CUDA,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=_unique_storage_bytes(device_tables),
            capabilities=Capabilities(
                fixed_output=True,
                sliced_logits=window != (0, table.metadata.vocab_size),
                kernel_valid_mask=True,
            ),
        )
        backend = CUDAConstraintBackend(
            first_token_ids=device_tables["first_token_ids"],
            prefix1_offsets=device_tables["prefix1_offsets"],
            prefix1_values=device_tables["prefix1_values"],
            prefix1_pair_keys=device_tables["prefix1_pair_keys"],
            prefix2_value_offsets=device_tables["prefix2_value_offsets"],
            prefix2_values=device_tables["prefix2_values"],
            info=info,
            vocab_slice=window,
            first_token_offsets=device_tables.get("first_token_offsets"),
            max_first_degree=table.max_first_degree,
        )
        return backend, cases
    except BaseException:
        if backend is not None:
            backend.close()
        device_tables.clear()
        raise


def _load_cpu_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
    enable_npu_stage_vocab: bool = False,
    stage_lm_head: bool = DEFAULT_DEPLOYMENT.npu_stage_lm_head,
) -> ConstraintBackend:
    del device, dtype, enable_npu_stage_vocab, stage_lm_head
    table = _load_table(config, vocab_size=vocab_size)
    info = _backend_info(
        table,
        backend=ConstraintBackendKind.CPU,
        max_top_k=_max_top_k(config),
        max_rows=max_rows,
        host_memory_bytes=table.total_bytes,
        device_memory_bytes=0,
    )
    return CPUConstraintBackend(table, info)


def _load_cuda_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
    enable_npu_stage_vocab: bool = False,
    stage_lm_head: bool = DEFAULT_DEPLOYMENT.npu_stage_lm_head,
) -> ConstraintBackend:
    del enable_npu_stage_vocab, stage_lm_head
    max_top_k = _max_top_k(config)
    if max_top_k > MAX_CONSTRAINT_CANDIDATE_WIDTH:
        raise ValueError(
            f"CUDA constraint max_top_k must be <= {MAX_CONSTRAINT_CANDIDATE_WIDTH}, "
            f"got {max_top_k}"
        )
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"CUDA constraint logits must be fp16/bf16, got {dtype}")
    if device.type != "cuda":
        raise RuntimeError(f"CUDA constraint backend requires a CUDA device, got {device}")
    table = _load_table(config, vocab_size=vocab_size)
    backend, cases = _upload_cuda_backend(
        table,
        device=device,
        max_top_k=max_top_k,
        max_rows=max_rows,
    )
    del table
    try:
        backend.verify(
            cases=cases,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
        )
        backend.mark_ready()
        return backend
    except BaseException:
        backend.close()
        raise


def _load_npu_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
    enable_npu_stage_vocab: bool = False,
    stage_lm_head: bool = DEFAULT_DEPLOYMENT.npu_stage_lm_head,
) -> ConstraintBackend:
    from vllm_gr.ops.npu.rec_constrained_topk import resolve_rec_constrained_topk_npu

    max_top_k = _max_top_k(config)
    if max_top_k > MAX_CONSTRAINT_CANDIDATE_WIDTH:
        raise ValueError(
            f"NPU constraint max_top_k must be <= {MAX_CONSTRAINT_CANDIDATE_WIDTH}, got {max_top_k}"
        )
    if device.type != "npu":
        raise RuntimeError(f"NPU constraint backend requires an NPU device, got {device}")
    op = resolve_rec_constrained_topk_npu()
    table = _load_table(config, vocab_size=vocab_size)
    _reject_unsupported_last_vocab_prefix(table)
    backend, cases = _upload_npu_backend(
        table,
        device=device,
        op=op,
        max_top_k=max_top_k,
        max_rows=max_rows,
        enable_npu_stage_vocab=enable_npu_stage_vocab,
        stage_lm_head=stage_lm_head,
    )
    # Each root's readiness case retains only bounded Python token tuples,
    # never NumPy views. Drop the full Host table before launching readiness.
    del table
    try:
        backend.verify(
            cases=cases,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
        )
        backend.mark_ready()
        return backend
    except BaseException:
        backend.close()
        raise


def _load_platform_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
    enable_npu_stage_vocab: bool = False,
    stage_lm_head: bool = DEFAULT_DEPLOYMENT.npu_stage_lm_head,
) -> ConstraintBackend:
    del enable_npu_stage_vocab, stage_lm_head
    from vllm_gr.platforms import get_current_gr_platform

    platform = get_current_gr_platform()
    max_top_k = _max_top_k(config)
    table = _load_table(config, vocab_size=vocab_size)
    platform_backend = platform.create_constraint_backend(
        table, device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
    )
    # A ready backend owns its tables until close(). Check metadata before
    # publishing it to the runner or replacing the active version on reload.
    try:
        info = platform_backend.info
        if (
            info.backend is not ConstraintBackendKind.PLATFORM
            or info.table_metadata != table.metadata
            or info.max_rows < max_rows
            or info.max_top_k < max_top_k
            or platform_backend.state is not BackendState.READY
        ):
            raise ValueError(
                f"GR platform {platform.backend_id!r} returned incompatible constraint metadata"
            )
    except BaseException:
        platform_backend.close()
        raise
    return platform_backend


_Factories = Callable[..., ConstraintBackend]

_FACTORIES: dict[ConstraintBackendKind, _Factories] = {
    ConstraintBackendKind.CPU: _load_cpu_backend,
    ConstraintBackendKind.CUDA: _load_cuda_backend,
    ConstraintBackendKind.NPU: _load_npu_backend,
    ConstraintBackendKind.PLATFORM: _load_platform_backend,
}


def load_constraint_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
    enable_npu_stage_vocab: bool = False,
    stage_lm_head: bool = DEFAULT_DEPLOYMENT.npu_stage_lm_head,
) -> ConstraintBackend | None:
    """Load exactly one independent Backend, or return ``None`` when disabled."""

    if not config.enabled:
        return None
    backend_kind = config.backend
    if backend_kind is ConstraintBackendKind.AUTO:
        from vllm_gr.platforms import get_current_gr_platform

        backend_kind = ConstraintBackendKind(get_current_gr_platform().canonical_constraint_backend)
    _validate_loader_inputs(
        device=device,
        vocab_size=vocab_size,
        dtype=dtype,
        max_rows=max_rows,
    )
    if config.path is None or config.artifact_digest is None or config.tokenizer_digest is None:
        raise ValueError("enabled constraint table configuration is incomplete")
    factory = _FACTORIES.get(backend_kind)
    if factory is None:
        raise RuntimeError(f"unsupported constraint table backend {backend_kind!r}")
    return factory(
        config,
        device=device,
        vocab_size=vocab_size,
        dtype=dtype,
        max_rows=max_rows,
        enable_npu_stage_vocab=enable_npu_stage_vocab,
        stage_lm_head=stage_lm_head,
    )


__all__ = ["load_constraint_backend"]
