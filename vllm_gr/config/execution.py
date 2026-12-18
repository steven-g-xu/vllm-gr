# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam startup requirements shared by frontends and workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_gr.config.models import GRConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.platforms.interface import GRPlatform


def require_beam_config(config: object) -> None:
    if GRConfig.from_vllm_config(config).beam_max_width is None:
        raise ValueError("Beam search requires gr.beam_width configured at engine startup")


def validate_gr_execution_config(config: Any) -> None:
    """Reject unsupported Asynchronous scheduling runtimes before native/Worker request allocation."""
    require_beam_config(config)
    validate_gr_execution_runtime(config)


def validate_user_kv_startup(config: VllmConfig, platform: GRPlatform) -> None:
    """Check static User KV requirements before native Worker startup."""
    platform.validate_user_kv_startup(config)
    validate_gr_execution_config(config)


def validate_gr_execution_runtime(config: Any) -> None:
    """Validate runtime capabilities after the persistent protocol is admitted."""
    if not config.scheduler_config.async_scheduling:
        raise ValueError("Asynchronous scheduling requires async_scheduling=True")
    if getattr(config.scheduler_config, "enable_chunked_prefill", False):
        raise ValueError("beam_search requires enable_chunked_prefill=False")
    if getattr(config.scheduler_config, "long_prefill_token_threshold", 0):
        raise ValueError("beam_search does not support partial Prefill scheduling")
    parallel = getattr(config, "parallel_config", None)
    for name in (
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            raise ValueError("Asynchronous scheduling requires TP/PP/DP/DCP/PCP=1")
    if getattr(parallel, "use_ubatching", False):
        raise ValueError("Asynchronous scheduling does not support microbatching")
    for name in ("speculative_config", "lora_config", "kv_transfer_config", "ec_transfer_config"):
        if getattr(config, name, None) is not None:
            raise ValueError(f"Asynchronous scheduling does not support {name}")
    model = getattr(config, "model_config", None)
    if any(getattr(model, name, False) for name in ("is_encoder_decoder", "is_multimodal_model")):
        raise ValueError("Asynchronous scheduling requires a text decoder model")
    if getattr(model, "is_hybrid", False):
        validate_hybrid_recurrent_support(config)
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    if getattr(model, "quantization", None) is not None:
        raise ValueError("Asynchronous scheduling does not support quantization")


# Hybrid (attention + recurrent) text decoders the replay-suffix path can run. Each entry is a
# Hugging Face architecture whose non-attention layers are Qwen-style Gated DeltaNet layers.
SUPPORTED_HYBRID_ARCHITECTURES = frozenset({"Qwen3_5ForCausalLM"})


def validate_hybrid_recurrent_support(config: Any) -> None:
    """Admit only hybrid models whose recurrent layers the replay kernel implements.

    Everything here is knowable at startup, so reject it at startup instead of at the first
    Worker session (a Worker exception kills the EngineCore).
    """
    model = config.model_config
    device_type = getattr(getattr(config, "device_config", None), "device_type", "cuda")
    if device_type not in ("cuda", "rocm", None):
        raise ValueError(
            f"Hybrid recurrent beam search is implemented for CUDA only; got device {device_type!r}"
        )
    architectures = tuple(getattr(model.hf_config, "architectures", None) or ())
    if not architectures or not set(architectures) <= SUPPORTED_HYBRID_ARCHITECTURES:
        raise ValueError(
            "Asynchronous scheduling supports hybrid models only for "
            f"{sorted(SUPPORTED_HYBRID_ARCHITECTURES)}; got {list(architectures)}"
        )
    # A cached prompt-end state would be a different object per prefix, which the replay design
    # does not plan for: reject, do not guess.
    cache = getattr(config, "cache_config", None)
    if getattr(cache, "enable_prefix_caching", False):
        raise ValueError(
            "Beam search on hybrid models requires enable_prefix_caching=False "
            "(recurrent prompt state is not prefix-cacheable)"
        )
    if getattr(cache, "mamba_cache_mode", "none") != "none":
        raise ValueError("Beam search on hybrid models requires mamba_cache_mode='none'")
    layer_types = set(getattr(model.hf_text_config, "layer_types", None) or ())
    if layer_types - {"full_attention", "linear_attention"}:
        raise ValueError(
            "Asynchronous scheduling supports only full_attention and linear_attention "
            f"(Gated DeltaNet) layers; got {sorted(layer_types)}"
        )
