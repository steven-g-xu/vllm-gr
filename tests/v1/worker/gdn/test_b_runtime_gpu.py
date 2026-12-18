"""GDNReplayRuntime / forward-core routing with doubles (GPU for the tensors)."""
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.gpu_test, pytest.mark.l2, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]
dev = "cuda"


def _layer(prefix, dim=6144, hv=16):
    return SimpleNamespace(prefix=prefix, conv_dim=dim, num_v_heads=hv)


def _owner(names_by_group, B=2, W=4, steps=5, max_batch=3, state_rows=None, dynamic=None):
    layers = {n: _layer(n) for names in names_by_group.values() for n in names}
    kvg = [SimpleNamespace(layer_names=tuple(names_by_group.get(g, ()))) for g in range(max(names_by_group) + 2)]
    worker = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers),
        kv_cache_config=SimpleNamespace(kv_cache_groups=kvg),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    hp = torch.randint(0, W, (max_batch, steps, W), dtype=torch.int32, device=dev)
    state = SimpleNamespace(beam_width=W, device=torch.device(dev), history_parent_ids=hp, max_new_tokens=steps)
    owner = SimpleNamespace(
        worker=worker, beam=SimpleNamespace(state=state, workspace=SimpleNamespace(max_batch=max_batch, max_decode_steps=steps)),
        dynamic=dynamic, bindings=tuple(range(B)),
        state_rows=torch.tensor(state_rows if state_rows is not None else list(range(B)), dtype=torch.long, device=dev),
    )
    return owner


@pytest.fixture()
def _no_global_patch(monkeypatch):
    import vllm_gr.v1.worker.cuda.gdn_replay as g
    monkeypatch.setattr(g, "install_forward_core_patch", lambda: None)
    return g


def _meta(step, blocks):
    return SimpleNamespace(decode_step=step, state_blocks=blocks)


GROUPS = {2: ("model.layers.9.linear_attn", "model.layers.1.linear_attn"), 0: ("model.layers.4.linear_attn", "model.layers.0.linear_attn"), 1: ("model.layers.8.linear_attn",)}


def test_each_layer_gets_its_own_history_slice_regardless_of_group_or_layer_order(_no_global_patch):
    g = _no_global_patch
    owner = _owner(GROUPS)
    rt = g.GDNReplayRuntime(owner, (0, 1, 2))
    metas = rt.bind(owner, _meta(0, ((1, 2, 3), (4, 5, 6))))
    assert set(metas) == {n for ns in GROUPS.values() for n in ns}
    ptrs = {n: (m.hist_x.data_ptr(), m.hist_ba.data_ptr()) for n, m in metas.items()}
    assert len({p[0] for p in ptrs.values()}) == len(ptrs) == 5
    span = rt.hist_x[0].numel() * rt.hist_x.element_size()
    ordered = sorted(p[0] for p in ptrs.values())
    assert all(b - a >= span for a, b in zip(ordered, ordered[1:])), "history slices overlap"
    for n, m in metas.items():  # group id must match the layer's own group
        assert m.group == next(gi for gi, ns in GROUPS.items() if n in ns)


def test_ancestry_follows_the_sessions_own_state_rows_not_row_zero(_no_global_patch):
    g = _no_global_patch
    owner = _owner(GROUPS, B=2, state_rows=[2, 0])
    rt = g.GDNReplayRuntime(owner, (0, 1, 2))
    rt.bind(owner, _meta(3, ((1, 2, 3), (4, 5, 6))))
    expect = g.build_ancestors(owner.beam.state.history_parent_ids[owner.state_rows], 3)
    assert torch.equal(rt.anc[:8, :4], expect[:, :4])


def test_state_idx_follows_blocks_and_survives_capture_style_rebinds(_no_global_patch):
    g = _no_global_patch
    owner = _owner(GROUPS)
    rt = g.GDNReplayRuntime(owner, (0, 1, 2))
    real = ((11, 12, 13), (21, 22, 23))
    rt.bind(owner, _meta(0, real))
    assert [rt.state_idx[k][:2].tolist() for k in (0, 1, 2)] == [[11, 21], [12, 22], [13, 23]]
    rt.bind(owner, _meta(0, ((0, 0, 0), (0, 0, 0))))  # a lazy graph capture binds the null block
    assert rt.state_idx[0][:2].tolist() == [0, 0]
    rt.bind(owner, _meta(1, real))  # ... then the real request must see its own blocks again, not a cached key
    assert [rt.state_idx[k][:2].tolist() for k in (0, 1, 2)] == [[11, 21], [12, 22], [13, 23]]
    rt.bind(owner, _meta(1, ((31, 32, 33),)))  # smaller batch
    assert rt.state_idx[0][0].item() == 31


def test_step_scalar_is_published_for_graph_replay(_no_global_patch):
    g = _no_global_patch
    owner = _owner(GROUPS)
    rt = g.GDNReplayRuntime(owner, (0, 1, 2))
    ptr = rt.step_dev.data_ptr()
    for s in (0, 3, 1):
        rt.bind(owner, _meta(s, ((1, 2, 3), (4, 5, 6))))
        assert rt.step_dev.item() == s and rt.step_dev.data_ptr() == ptr


def test_geometry_mismatch_and_missing_state_blocks_raise(_no_global_patch):
    g = _no_global_patch
    owner = _owner(GROUPS, steps=5)
    rt = g.GDNReplayRuntime(owner, (0, 1, 2))
    with pytest.raises(RuntimeError, match="recurrent-state blocks"):
        rt.bind(owner, _meta(0, None))
    other = _owner(GROUPS, steps=5, W=6)
    with pytest.raises(RuntimeError, match="different Beam geometry"):
        rt.bind(other, _meta(0, ((1, 2, 3), (4, 5, 6))))
    longer = _owner(GROUPS, steps=5); longer.beam.state.max_new_tokens = 9
    with pytest.raises(RuntimeError, match="different Beam geometry"):
        rt.bind(longer, _meta(0, ((1, 2, 3), (4, 5, 6))))
    bigger = _owner(GROUPS, B=3, max_batch=3); rt2 = g.GDNReplayRuntime(_owner(GROUPS, max_batch=2), (0, 1, 2))
    with pytest.raises(RuntimeError, match="different Beam geometry"):
        rt2.bind(bigger, _meta(0, ((1, 2, 3),) * 3))


def test_runtime_refuses_dynamic_owner(_no_global_patch):
    g = _no_global_patch
    with pytest.raises(ValueError, match="dynamic"):
        g.GDNReplayRuntime(_owner(GROUPS, dynamic=object()), (0, 1, 2))


def test_forward_core_routes_only_replay_metadata(monkeypatch):
    import vllm.forward_context as fc
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as q
    import vllm_gr.v1.worker.cuda.gdn_replay as g

    calls = []
    monkeypatch.setattr(q.QwenGatedDeltaNetAttention, "_forward_core", lambda self, *a: calls.append("native"))
    monkeypatch.setattr(g, "_PATCHED", False)
    monkeypatch.setattr(g, "replay_core", lambda *a: calls.append("replay"))
    holder = {}
    monkeypatch.setattr(fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=holder["a"]))
    g.install_forward_core_patch()
    layer = SimpleNamespace(prefix="model.layers.0.linear_attn")
    meta = g.GDNReplayMetadata(batch=None, group=0, hist_x=None, hist_ba=None)
    for attn, want in (({layer.prefix: meta}, "replay"), ({layer.prefix: object()}, "native"), ({}, "native"), (None, "native"), ([{layer.prefix: meta}], "native")):
        holder["a"] = attn
        calls.clear()
        q.QwenGatedDeltaNetAttention._forward_core(layer, None, None, None, None)
        assert calls == [want], (attn, calls)


def test_require_replayable_layer_rejects_conv_bias_and_accepts_plain_layer(monkeypatch):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as q
    import vllm_gr.v1.worker.cuda.gdn_replay as g

    class Fake(q.QwenGatedDeltaNetAttention):
        def __init__(self, bias):
            self.gqa_interleaved_layout = False
            self.tp_size = 1
            self.head_k_dim = 128
            self.conv1d = SimpleNamespace(bias=bias)

    g.require_replayable_layer("ok", Fake(None))
    with pytest.raises(ValueError, match="conv bias"):
        g.require_replayable_layer("biased", Fake(torch.zeros(1)))


def test_vllm_private_api_contract_the_replay_patch_depends_on():
    """The patch replaces a PRIVATE method of vLLM 0.34.0. Fail loudly in CI if a vLLM bump changes what it relies on."""
    import inspect
    import re

    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as q

    sig = list(inspect.signature(q.QwenGatedDeltaNetAttention._forward_core).parameters)
    assert sig == ["self", "mixed_qkv", "b", "a", "core_attn_out"], sig
    assert "self._forward_core(" in inspect.getsource(q.qwen_gdn_attention_core), "custom op no longer routes through _forward_core"
    src = inspect.getsource(q) + inspect.getsource(inspect.getmodule(q.QwenGatedDeltaNetAttention.__mro__[1]))
    for attr in ("conv_dim", "num_v_heads", "num_k_heads", "head_k_dim", "head_v_dim", "tp_size", "A_log", "dt_bias", "conv1d", "gqa_interleaved_layout", "prefix", "kv_cache"):
        assert re.search(rf"self\.{attr}\b", src), attr
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: F401
