"""Config gate / capture-double regressions for the replay-suffix (B) tree. CPU only."""
from __future__ import annotations

import sys as _sys
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.config import execution as ex

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
_SAVED = {k: v for k, v in _sys.modules.items() if k == "vllm" or k.startswith(("vllm.", "vllm_gr"))}


@pytest.fixture(autouse=True)
def _restore_import_state(monkeypatch):
    for name, module in _SAVED.items():
        monkeypatch.setitem(_sys.modules, name, module)


def _cfg(*, arch=("Qwen3_5ForCausalLM",), layer_types=("linear_attention", "full_attention"), prefix=False, mamba="none",
         hybrid=True, tp=1, chunked=False, mm=False, dtype=torch.bfloat16, quant=None, device=None):
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True, enable_chunked_prefill=chunked, long_prefill_token_threshold=0),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        speculative_config=None, lora_config=None, kv_transfer_config=None, ec_transfer_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=prefix, mamba_cache_mode=mamba),
        model_config=SimpleNamespace(is_encoder_decoder=False, is_hybrid=hybrid, is_multimodal_model=mm, dtype=dtype, quantization=quant,
                                     hf_config=SimpleNamespace(architectures=list(arch)),
                                     hf_text_config=SimpleNamespace(layer_types=list(layer_types))),
    )
    if device:
        cfg.device_config = SimpleNamespace(device_type=device)
    return cfg


def test_qwen35_hybrid_is_admitted():
    ex.validate_gr_execution_runtime(_cfg())


def test_dense_unchanged():
    ex.validate_gr_execution_runtime(_cfg(hybrid=False, arch=("Qwen3ForCausalLM",)))


def test_prefix_caching_rejected():
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        ex.validate_gr_execution_runtime(_cfg(prefix=True))


@pytest.mark.parametrize("mode", ["all", "align"])
def test_mamba_cache_mode_rejected(mode):
    with pytest.raises(ValueError, match="mamba_cache_mode"):
        ex.validate_gr_execution_runtime(_cfg(mamba=mode))


@pytest.mark.parametrize("kw,match", [({"tp": 2}, "TP/PP/DP"), ({"chunked": True}, "chunked"), ({"mm": True}, "text decoder"),
                                      ({"dtype": torch.float32}, "FP16 or BF16"), ({"quant": "fp8"}, "quantization")])
def test_generic_rejections_still_apply_to_hybrid(kw, match):
    with pytest.raises(ValueError, match=match):
        ex.validate_gr_execution_runtime(_cfg(**kw))


# --- NPU gate (review finding S1 / "NPU gate removed") ---------------------------------------
@pytest.mark.parametrize("device", ["npu", "cpu"])
def test_hybrid_gate_rejects_non_cuda_devices(device):
    with pytest.raises(ValueError, match="CUDA"):
        ex.validate_gr_execution_runtime(_cfg(device=device))


@pytest.mark.parametrize("device", ["cuda", "rocm"])
def test_hybrid_gate_admits_cuda_family(device):
    ex.validate_gr_execution_runtime(_cfg(device=device))


# --- architecture / layer-type allowlist: reject at config time, not at the first Worker session -----------
@pytest.mark.parametrize("arch", [("Qwen3NextForCausalLM",), ("NemotronHForCausalLM",), ("Mamba2ForCausalLM",), ()])
def test_unreplayable_hybrid_architectures_rejected_at_config_time(arch):
    with pytest.raises(ValueError, match="hybrid"):
        ex.validate_gr_execution_runtime(_cfg(arch=arch))


@pytest.mark.parametrize("types", [("linear_attention", "sliding_attention"), ("mamba", "full_attention")])
def test_unsupported_layer_types_rejected_at_config_time(types):
    with pytest.raises(ValueError):
        ex.validate_gr_execution_runtime(_cfg(layer_types=types))


# --- C2: capture with worker doubles ----------------------------------------------------------
def test_null_state_blocks_tolerates_worker_without_kv_cache_config():
    """Existing worker doubles have no kv_cache_config; capture must not read it unconditionally (27 test regressions)."""
    from vllm_gr.v1.worker.cuda.stage_capture import _null_state_blocks

    assert _null_state_blocks(SimpleNamespace(), 2) is None


# --- worker-side layer validation ----------------------------------------------------------------
def test_require_replayable_layer_rejects_foreign_layer_types():
    from vllm_gr.v1.worker.cuda.gdn_replay import require_replayable_layer

    with pytest.raises(ValueError, match="cannot replay"):
        require_replayable_layer("model.layers.0.mamba", SimpleNamespace())


# --- prefix caching default (Triton/vLLM serving frontends default it to True) ---------------------------------
def _args(prefix, hybrid, boom=False):
    calls = []

    def create_model_config():
        calls.append(1)
        if boom:
            raise RuntimeError("bad model")
        return SimpleNamespace(is_hybrid=hybrid)

    return SimpleNamespace(enable_prefix_caching=prefix, create_model_config=create_model_config), calls


@pytest.mark.parametrize("prefix", [None, True])
def test_hybrid_prefix_caching_default_is_forced_off_instead_of_failing_startup(prefix, caplog):
    import logging

    from vllm_gr.engine.arg_utils import _disable_prefix_caching_for_hybrid

    args, _ = _args(prefix, True)
    with caplog.at_level(logging.WARNING):
        _disable_prefix_caching_for_hybrid(args)
    assert args.enable_prefix_caching is False
    assert any("prefix caching is disabled" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("prefix", [None, True])
def test_dense_prefix_caching_untouched(prefix):
    from vllm_gr.engine.arg_utils import _disable_prefix_caching_for_hybrid

    args, _ = _args(prefix, False)
    _disable_prefix_caching_for_hybrid(args)
    assert args.enable_prefix_caching is prefix


def test_explicit_false_skips_model_config_build_and_config_errors_are_left_to_native_creation():
    from vllm_gr.engine.arg_utils import _disable_prefix_caching_for_hybrid

    args, calls = _args(False, True)
    _disable_prefix_caching_for_hybrid(args)
    assert not calls
    args, _ = _args(None, True, boom=True)
    _disable_prefix_caching_for_hybrid(args)
    assert args.enable_prefix_caching is None
