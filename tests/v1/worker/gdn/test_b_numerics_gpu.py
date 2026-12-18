"""Numerical drift guard: replay kernel vs native vLLM kernels vs an fp64 oracle, incl. extreme inputs. CI-able (one GPU, ~1 min).
Criterion: replay error vs oracle <= 2x native error vs oracle + 1.5 bf16 ulp (relative to max|oracle|), and replay-native <= 4 bf16 ulp."""
import zlib

import pytest
import torch

from gdn_ref import Env, err, oracle64
from vllm_gr.v1.worker.cuda.gdn_replay import build_ancestors

pytestmark = [pytest.mark.gpu_test, pytest.mark.l2, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]
ULP = 2 ** -8  # bf16 relative resolution

CASES = {
    "nominal": {},
    "large_inputs": dict(x_scale=30.0),
    "huge_inputs": dict(x_scale=300.0),
    "tiny_inputs_l2_eps": dict(x_scale=1e-3),
    "large_conv_weights": dict(w_scale=4.0),
    "no_decay_gate": dict(a_shift=-40.0, a_scale=0.1, dtb_shift=-5.0),          # softplus -> 0, g -> 0
    "saturated_decay_gate": dict(a_shift=40.0, a_scale=0.1),                     # softplus linear branch, exp(g) -> 0
    "slow_A": dict(alog_shift=-8.0),
    "fast_A": dict(alog_shift=6.0),
    "beta_one": dict(b_shift=30.0, b_scale=0.1),
    "beta_zero": dict(b_shift=-30.0, b_scale=0.1),
    "wide_gates": dict(a_scale=8.0, b_scale=8.0),
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("B,W,S", [(2, 8, 5)])
def test_replay_tracks_native_and_oracle(name, B, W, S):
    env = Env(B, W, S, seed=zlib.crc32(name.encode()) % 1000, **CASES[name])
    parents = env.parents()
    for step in (0, 2, S - 1):
        anc = build_ancestors(parents, step)
        rep, nat, o64 = env.replay(anc, step), env.reference(anc, step), oracle64(env, anc, step)
        assert torch.isfinite(rep.float()).all() == torch.isfinite(nat.float()).all()
        scale = max(o64.abs().max().item(), 1e-6)
        e_rep = (rep.double() - o64).abs().max().item() / scale
        e_nat = (nat.double() - o64).abs().max().item() / scale
        e_rn = (rep.double() - nat.double()).abs().max().item() / scale
        assert e_rep <= 2 * e_nat + 1.5 * ULP, (name, step, e_rep, e_nat)
        assert e_rn <= 4 * ULP, (name, step, e_rn)
