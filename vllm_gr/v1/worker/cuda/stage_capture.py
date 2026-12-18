# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Prepare the persistent stage execution view for shared Beam Forward capture."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.logger import init_logger
from vllm_gr.v1.worker.hybrid import state_group_indices
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchParams,
    BeamOutputOptions,
)
from vllm_gr.v1.beam.dispatch import (
    GR_STAGE_OUTPUT_ATTR,
    GRDeviceStateRef,
    GRExecutionCapacity,
    GRStageKind,
    GRStageMetadata,
)

if TYPE_CHECKING:
    from vllm_gr.v1.worker.cuda.gpu_stage_hooks import CudaStageHooksType

logger = init_logger(__name__)


def _capture_batches(
    worker: Any,
    batches: tuple[int, ...],
    *,
    hooks_type: CudaStageHooksType,
    allow_eager_fallback: bool,
    log_radix_summary: bool = True,
) -> dict[int, str]:
    from vllm_gr.v1.attention.backends.beam_prefix_calibrate import (
        ensure_prefix_calibration,
    )

    # Measure or load the device-local prefix cost model before Beam capture.
    # The probe needs the GPU to itself and degrades to no calibration on failure.
    ensure_prefix_calibration(worker)
    failures = {}
    radix_capture_rows: dict[tuple[int, int], bool] | None = {} if log_radix_summary else None
    for batch in batches:
        error = _capture_batch(
            worker,
            batch,
            hooks_type=hooks_type,
            allow_eager_fallback=allow_eager_fallback,
            radix_capture_rows=radix_capture_rows,
        )
        if error is not None:
            failures[batch] = error
    if radix_capture_rows:
        captured = sum(radix_capture_rows.values())
        logger.info(
            "Radix selection startup capture: captured_rows=%d, eager_rows=%d",
            captured,
            len(radix_capture_rows) - captured,
        )
    return failures


def _null_state_blocks(worker: Any, batch_size: int) -> tuple[tuple[int, ...], ...] | None:
    """Null-block recurrent-state table for capture (hybrid models only)."""
    kv_cache_config = getattr(worker, "kv_cache_config", None)
    if kv_cache_config is None or not state_group_indices(kv_cache_config):
        return None
    return ((0,) * len(kv_cache_config.kv_cache_groups),) * batch_size


def _capture_batch(
    worker: Any,
    batch_size: int,
    *,
    hooks_type: CudaStageHooksType,
    allow_eager_fallback: bool,
    radix_capture_rows: dict[tuple[int, int], bool] | None = None,
) -> str | None:
    """Capture the explicit batch selected by the V2 entry point."""
    from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeCaptureUnsupported
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        get_stage_runner,
    )
    from vllm_gr.v1.worker.gr_context import (
        _get_gr_config,
    )

    cfg = _get_gr_config(worker)
    width = cfg.beam_max_width
    GRExecutionCapacity(width)
    sessions = getattr(worker, "_beam_sessions", {})
    if sessions:
        raise RuntimeError("Asynchronous scheduling startup capture requires drained Beam sessions")
    worker._beam_sessions = sessions
    name = "__async_scheduling_startup_capture__"
    request_ids = (
        (name,) if batch_size == 1 else tuple(f"{name}_{index}" for index in range(batch_size))
    )
    m = GRStageMetadata(
        session_id=name,
        dispatch_id=0,
        stage_index=0,
        kind=GRStageKind.PREFILL,
        decode_step=None,
        is_last_stage=False,
        input_device_state=None,
        output_device_state=GRDeviceStateRef(name, 0),
        # The capture includes Decode step 0 after the first Prefill token.
        beam_params=BeamBatchParams(width, 2, 0.0, (), True),
        output_options=BeamOutputOptions(width, True, True, True),
        num_prompt_tokens=batch_size,
        request_ids=request_ids,
        num_prompt_tokens_by_request=(1,) * batch_size,
    )
    scheduled = SimpleNamespace(num_scheduled_tokens=dict.fromkeys(request_ids, 1))
    setattr(scheduled, GR_STAGE_OUTPUT_ATTR, {name: m})
    owner = get_stage_runner(worker, scheduled, hooks_type=hooks_type, for_startup_capture=True)
    owner.previous = m
    # The null block is a safe capture prefix. Real requests replace its
    # contents and actual length while the device table address stays fixed.
    # Both runner surfaces consume the same published KV metadata, without
    # creating a fake entry in native request state.
    graph = None
    fallback_error = None
    try:
        try:
            decode = replace(
                m,
                kind=GRStageKind.DECODE,
                stage_index=1,
                decode_step=0,
                is_last_stage=True,
                input_device_state=GRDeviceStateRef(name, 0),
                output_device_state=GRDeviceStateRef(name, 1),
                kv_blocks=((0,),) * batch_size,
                # Hybrid models: the null block is also a safe recurrent-state capture target.
                state_blocks=_null_state_blocks(worker, batch_size),
            )
            owner.prepared = owner.prepare_cpu(decode, 0)
            owner._bind_attention(decode)
            # Keep the startup fallback graph at model capacity. Measured
            # length buckets are captured lazily against real request buffers.
            if getattr(getattr(owner, "metadata", None), "prefix_length_bucket", 0):
                assert owner.inputs is not None
                owner.metadata.prefix_length_bucket = 0
                owner.metadata.prefix_max_seq_len = (
                    (owner.inputs.max_model_len + owner.inputs.block_size - 1)
                    // owner.inputs.block_size
                    * owner.inputs.block_size
                )
            owner.input_ids.zero_()
            owner.positions.zero_()
            owner.execution_mask.zero_()
            owner.beam.session.context.decode_step_buf.fill_(-1)
            try:
                graph = owner.capture_forward()
            except BeamDecodeCaptureUnsupported as error:
                if not allow_eager_fallback:
                    raise
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Decode capture did not leave capture mode") from error
                # Failed capture ran on a side stream. Drain it before ending
                # the dummy session; a device error here aborts startup.
                torch.accelerator.synchronize(worker.device)
                fallback_error = error
            workspace = owner.beam.workspace
            if workspace.radix_scratch is not None:
                for runner in owner.beam.runners:
                    if graph is not None and graph.ready:
                        runner.capture_radix_selection()
                    if radix_capture_rows is not None:
                        row = runner.workspace_index
                        # Batch sizes reuse workspace rows, and a larger batch
                        # can successfully retry a previously refused capture.
                        radix_capture_rows[id(workspace), row] = row in workspace.radix_graphs
        finally:
            done = torch.Event()
            done.record()
            owner.release(owner.binding, consumer_done=done)
        if not owner.closed:
            raise RuntimeError("Decode startup resources were not released")
        torch.cuda.current_stream(worker.device).synchronize()
        if graph is not None and not graph.ready:
            raise RuntimeError("Decode capture completed without a ready graph")
    except Exception:
        if graph is not None:
            graph.clear()
        raise

    if fallback_error is not None:
        logger.warning(
            "GR Decode capture unsupported; cleanup and device checks succeeded. "
            "Using eager Decode for B=%d: %s",
            batch_size,
            fallback_error,
        )
        return str(fallback_error)
    if graph is None:
        raise RuntimeError("Decode capture completed without a graph candidate")
    # Publishing is the final step: no serving path can see this graph before
    # the startup owner has been released and its GPU work has completed.
    owner.graph = graph
    return None
