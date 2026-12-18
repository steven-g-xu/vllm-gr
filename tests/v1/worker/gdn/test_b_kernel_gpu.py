"""Replay kernel invariants on GPU: native-sequential equivalence, no state write, stale-history immunity, layouts."""
import pytest
import torch

from gdn_ref import Env, dev, err, HV, V
from vllm_gr.v1.worker.cuda.gdn_replay import build_ancestors

pytestmark = [pytest.mark.gpu_test, pytest.mark.l2, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]
TOL = 2e-2  # relative to max|ref| (bf16 outputs; observed 4.9e-4 absolute on this data)


@pytest.mark.parametrize("B,W,S", [(1, 1, 4), (1, 20, 5), (3, 5, 6), (2, 33, 4)])
@pytest.mark.parametrize("kind", ["random", "same", "identity", "reverse"])
def test_matches_native_sequential_decode_at_every_step(B, W, S, kind):
    env = Env(B, W, S, seed=B * 100 + W)
    parents = env.parents(kind)
    for step in range(S):
        anc = build_ancestors(parents, step)
        e, scale = err(env.replay(anc, step), env.reference(anc, step))
        assert e < TOL * max(scale, 1.0), (kind, step, e, scale)


def test_replay_never_writes_the_state_pools():
    env = Env(2, 5, 4, seed=3)
    parents = env.parents()
    ssm0, conv0 = env.prompt_ssm.clone(), env.prompt_conv.clone()
    for step in range(4):
        env.replay(build_ancestors(parents, step), step)
    assert torch.equal(env.prompt_ssm, ssm0) and torch.equal(env.prompt_conv, conv0)


def test_stale_history_cannot_reach_the_output():
    """Only (m <= step, ancestor row) history entries and anc[:, :step+1] may be read. Poison everything else with NaN/garbage."""
    B, W, S, step = 2, 6, 6, 3
    env = Env(B, W, S, seed=5)
    parents = env.parents()
    anc = build_ancestors(parents, step)
    base = env.replay(anc, step)
    hx, hba = env.hx.clone(), env.hba.clone()
    used = torch.zeros(S, B * W, dtype=torch.bool, device=dev)
    for m in range(step + 1):
        used[m, anc[:, m].long()] = True
    hx[~used] = float("nan"); hba[~used] = float("nan")
    anc2 = anc.clone(); anc2[:, step + 1:] = 10 ** 6
    poisoned = env.replay(anc2, step, hx=hx, hba=hba)
    assert torch.equal(base, poisoned)


def test_other_requests_history_and_state_do_not_leak():
    """Changing request 1's prompt state or history must not change request 0's rows."""
    env = Env(2, 4, 4, seed=9)
    parents = env.parents(); step = 3
    anc = build_ancestors(parents, step)
    base = env.replay(anc, step)
    ssm = env.prompt_ssm.clone(); conv = env.prompt_conv.clone()
    ssm[env.req_blk[1]] = torch.randn_like(ssm[env.req_blk[1]]); conv[env.req_blk[1]] = 7
    hx = env.hx.clone(); hx[:, 4:] = torch.randn_like(hx[:, 4:])
    out = env.replay(anc, step, hx=hx, ssm=ssm, conv=conv)
    assert torch.equal(base[:4], out[:4]) and not torch.equal(base[4:], out[4:])


def test_state_idx_selects_each_requests_own_block_in_any_order():
    env = Env(3, 3, 3, seed=11, nb=12, req_blk=[9, 2, 6])
    parents = env.parents(); step = 2
    anc = build_ancestors(parents, step)
    e, scale = err(env.replay(anc, step), env.reference(anc, step))
    assert e < TOL * max(scale, 1.0)


def test_transposed_conv_state_layout_is_read_correctly():
    """vLLM may hold the conv state as [blk, dim, 3] (dim-first) or as a transposed view of [blk, 3, dim]."""
    env = Env(2, 4, 4, seed=13)
    parents = env.parents(); step = 3
    anc = build_ancestors(parents, step)
    base = env.replay(anc, step)
    sd = env.prompt_conv.transpose(-1, -2).contiguous()  # [blk, 3, dim] storage
    out = env.replay(anc, step, conv=sd.transpose(-1, -2))  # same logical tensor, different strides
    assert torch.equal(base, out)


@pytest.mark.parametrize("B,W,S", [(1, 1, 3), (2, 7, 5), (3, 20, 8)])
def test_build_ancestors_matches_pointer_chase(B, W, S):
    g = torch.Generator(device="cpu"); g.manual_seed(B * W)
    parents = torch.randint(0, W, (B, S, W), generator=g, dtype=torch.int32)
    for step in range(S):
        anc = build_ancestors(parents, step)
        for b in range(B):
            for w in range(W):
                cur = w
                for m in range(step, -1, -1):
                    assert int(anc[b * W + w, m]) == b * W + cur, (b, w, m, step)
                    if m > 0:
                        cur = int(parents[b, m, cur])


def test_build_ancestors_writes_into_a_noncontiguous_slice_of_the_worker_buffer():
    """The worker passes self.anc[:rows, :steps] of a larger [R_max, S_max] buffer."""
    B, W, S = 2, 5, 3
    parents = torch.randint(0, W, (B, S, W), dtype=torch.int32, device=dev)
    big = torch.full((4 * W, 8), -7, dtype=torch.int32, device=dev)
    build_ancestors(parents, 2, out=big[: B * W, :S])
    assert torch.equal(big[: B * W, :S], build_ancestors(parents, 2))
    assert (big[B * W:] == -7).all() and (big[:, S:] == -7).all()


def test_hist_write_stores_current_token_inputs_at_step_and_row_only():
    from vllm_gr.v1.worker.cuda.gdn_replay import hist_write

    S, R, DIM = 4, 6, 6144
    hist_x = torch.full((S, R, DIM), -1.0, device=dev, dtype=torch.bfloat16)
    hist_ba = torch.full((S, R, 2 * HV), -1.0, device=dev, dtype=torch.bfloat16)
    for step in (2, 0, 3):
        x = torch.randn(R, DIM, device=dev).to(torch.bfloat16)
        ab = torch.randn(R, 2 * HV, device=dev).to(torch.bfloat16)   # a and b are column slices of one buffer (strided views)
        before_x, before_ba = hist_x.clone(), hist_ba.clone()
        hist_write(x, ab[:, :HV], ab[:, HV:], hist_x, hist_ba, torch.tensor([step], dtype=torch.int32, device=dev))
        assert torch.equal(hist_x[step], x) and torch.equal(hist_ba[step], ab)
        keep = torch.ones(S, dtype=torch.bool, device=dev); keep[step] = False
        assert torch.equal(hist_x[keep], before_x[keep]) and torch.equal(hist_ba[keep], before_ba[keep])
