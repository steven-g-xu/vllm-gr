# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR settings shared by the platforms that place tensors on ``cuda`` (CUDA and ROCm).

This module imports neither ``vllm.platforms.cuda`` nor ``vllm.platforms.rocm``:
the upstream CUDA platform module needs vLLM's CUDA extension, which a CPU-only or
Ascend build does not have. A GR platform for one vendor must not pull in the other
vendor's native platform just to reuse these defaults.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CompilationMode
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

WORKER_CLS = "vllm_gr.v1.worker.cuda.worker.CudaGRWorker"
CANONICAL_CONSTRAINT_BACKEND = "cuda"
DEFAULT_WORKER_DECISION = True
SUPPORTS_UNCONSTRAINED = True
SUPPORTS_DYNAMIC_WIDTH = True


# Qwen3 and the Qwen3.5 hybrid (Gated DeltaNet) text decoder share the vocabulary
# projection requirement: a BF16 head loses ~2.5pp recall@20 on SID decoding.
_FP32_HEAD_MODEL_TYPES = ("qwen3", "qwen3_5", "qwen3_5_text")
# Qwen3.5 runs without torch.compile (eager + breakable CUDA graphs), so its
# FP32 head cannot be gated on the inductor compile mode.
_NO_COMPILE_HEAD_MODEL_TYPES = ("qwen3_5", "qwen3_5_text")


def check_and_update_gr_config(config: VllmConfig, platform_name: str = "CUDA") -> None:
    """Validate and finalize GR settings that CUDA-placement platforms share."""
    from vllm_gr.config import ConstraintMode, GRAttentionBackend, GRConfig
    from vllm_gr.v1.beam.admission import beam_execution_batch_limit

    gr = GRConfig.from_vllm_config(config)
    if gr.npu_decode_execution == "xllm":
        raise ValueError(f"{platform_name} does not support npu_decode_execution='xllm'")
    if gr.beam_sid_stage_vocab:
        raise ValueError("beam.sid_stage_vocab requires the Ascend NPU backend")
    if gr.beam_max_width is None or gr.attention_backend is not GRAttentionBackend.CUSTOM:
        return
    compilation = config.compilation_config
    model = config.model_config
    if (
        getattr(getattr(model, "hf_text_config", None), "model_type", None)
        in _NO_COMPILE_HEAD_MODEL_TYPES
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and getattr(model.hf_config, "head_dtype", None) is None
    ):
        model.hf_config.head_dtype = "float32"
    if (
        compilation.mode is CompilationMode.VLLM_COMPILE
        and compilation.backend == "inductor"
        and model.dtype == torch.bfloat16
        and model.hf_text_config.model_type in _FP32_HEAD_MODEL_TYPES
        and model.quantization is None
    ):
        if gr.constraint_config.mode is ConstraintMode.TABLE:
            # Keep eager BF16 rounding boundaries and preserve the order
            # of close constrained logits with FP32 projection output.
            compilation.inductor_compile_config.setdefault("emulate_precision_casts", True)
            if getattr(model.hf_config, "head_dtype", None) is None:
                model.hf_config.head_dtype = "float32"
        elif gr.constraint_config.mode is ConstraintMode.NONE:
            # Persistent tiling changes the Q/K RMSNorm reduction order.
            compilation.inductor_compile_config.setdefault("triton.persistent_reductions", False)
    if compilation.mode is not CompilationMode.NONE and compilation.backend == "inductor":
        # Keep the reduction order stable across independently compiled Beam engines.
        compilation.inductor_compile_config.setdefault("dynamic_scale_rblock", False)
    if (
        gr.deployment.prefill_graph_enabled
        and not config.model_config.enforce_eager
        and compilation.cudagraph_mode.has_full_cudagraphs()
        and config.cache_config.enable_extensible_kv_cache
        and any(
            1 < size <= beam_execution_batch_limit(config.scheduler_config)
            for size in gr.deployment.beam_batch_sizes
        )
    ):
        # vLLM 0.34.0 can fail when a multi-request GR Prefill graph
        # captured with extensible KV is replayed after cache sizing.
        config.cache_config.enable_extensible_kv_cache = False
        logger.warning(
            "Using the fixed %s KV cache for multi-request GR Prefill FULL graphs "
            "to avoid a replay failure with vLLM 0.34.0.",
            platform_name,
        )
