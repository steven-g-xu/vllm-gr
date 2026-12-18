# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,misc,attr-defined"
"""Hybrid KV accounting in the GR Scheduler, adapted to the replay-suffix (B) design: ONE state block per state group.

A recurrent KV group holds ``1 + beam_width`` state blocks per request (Prefill state + one per beam)
on top of the attention extent. Admission has to count them exactly: one block short admits a batch
the pool cannot back (``reserve`` then raises "lost reserved KV capacity" mid-generation), one block
over rejects a batch that fits.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
from vllm_gr.v1.beam.dispatch import GRStageKind
from vllm_gr.v1.core.sched.beam_async_scheduler import (
    _admit_owner,
    _first_prefill_cache_pins,
    add_gr_session,
    attach_gr_stage_metadata,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


# Other tests in this suite stub/purge ``vllm`` entries in ``sys.modules``; the code under test imports vllm lazily,
# so give every test here the modules that were importable when this file was collected.
import sys as _sys

_SAVED_MODULES = {k: v for k, v in _sys.modules.items() if k == "vllm" or k.startswith(("vllm.", "vllm_gr"))}


@pytest.fixture(autouse=True)
def _restore_import_state(monkeypatch):
    for name, module in _SAVED_MODULES.items():
        monkeypatch.setitem(_sys.modules, name, module)

BS = 16  # attention block size


def _mamba(width):
    return MambaSpec(
        block_size=1024,
        shapes=((3, 8), (2, 4, 4)),
        dtypes=(torch.bfloat16, torch.float32),
        num_speculative_blocks=0,
    )


def _attn():
    return FullAttentionSpec(block_size=BS, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)


def _groups(width, n_state=3, attn_first=False):
    specs = [_mamba(width)] * n_state
    specs = [_attn(), *specs] if attn_first else [*specs, _attn()]
    return SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=s) for s in specs])


class _Pool:
    def __init__(self, num_gpu_blocks, free):
        self.num_gpu_blocks = num_gpu_blocks
        self.free = free
        self.touched = []
        self.freed = []

    def get_num_free_blocks(self):
        return self.free

    def touch(self, blocks):
        self.touched.append(list(blocks))

    def free_blocks(self, blocks):
        self.freed.append(list(blocks))


def _scheduler(
    prompts,
    *,
    width=4,
    n_state=3,
    num_gpu_blocks=1000,
    free=1000,
    watermark=0,
    max_active=8,
    attn_first=False,
    running=(),
    held=None,
    kv_config="default",
):
    ids = [f"r{i}" for i in range(len(prompts))]
    requests = {
        rid: SimpleNamespace(request_id=rid, num_prompt_tokens=n, num_computed_tokens=0)
        for rid, n in zip(ids, prompts)
    }
    pool = _Pool(num_gpu_blocks, free)
    kvc = _groups(width, n_state, attn_first) if kv_config == "default" else kv_config
    manager = SimpleNamespace(
        kv_cache_config=kvc,
        block_pool=pool,
        watermark_blocks=watermark,
        prefix_cache_lookup_enabled=lambda r: False,
        get_blocks=lambda rid: held[rid],
        max_model_len=512,
        enable_caching=False,
    )
    sch = SimpleNamespace(
        kv_cache_manager=manager,
        kv_cache_config=_groups(width, n_state, attn_first) if kv_config == "default" else kv_config,
        block_size=BS,
        requests=requests,
        running=[requests[i] for i in running],
        kv_holding_waiting=FCFSRequestQueue(),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=100000, async_scheduling=True),
        max_num_active_reqs=max_active,
    )
    owner = SimpleNamespace(request_ids=tuple(ids), max_decode_steps=3, user_kv=None)
    return sch, owner


def _need(prompts, width, n_state, decode=3):
    return sum(-(-(p + decode) // BS) + n_state for p in prompts)


@pytest.mark.parametrize("attn_first", [False, True])
@pytest.mark.parametrize("prompts", [[20], [20, 100, 7, 33]])
def test_admission_counts_exactly_attention_extent_plus_state_blocks(prompts, attn_first):
    need = _need(prompts, 4, 3)
    sch, owner = _scheduler(prompts, free=need, attn_first=attn_first)
    assert _first_prefill_cache_pins(sch, owner, None) == ()  # fits exactly
    sch, owner = _scheduler(prompts, free=need - 1, attn_first=attn_first)
    assert _first_prefill_cache_pins(sch, owner, None) is None  # one short: wait, do not admit


def test_state_block_count_scales_with_width_and_groups():
    for width, n_state in [(1, 1), (20, 3), (8, 2)]:
        need = _need([40], width, n_state)
        sch, owner = _scheduler([40], width=width, n_state=n_state, free=need)
        assert _first_prefill_cache_pins(sch, owner, None) == ()
        sch, owner = _scheduler([40], width=width, n_state=n_state, free=need - 1)
        assert _first_prefill_cache_pins(sch, owner, None) is None


def test_dense_model_accounting_is_unchanged():
    sch, owner = _scheduler([40], kv_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=_attn())]))
    need = -(-(40 + 3) // BS)
    sch.kv_cache_manager.block_pool.free = need
    assert _first_prefill_cache_pins(sch, owner, None) == ()
    sch.kv_cache_manager.block_pool.free = need - 1
    assert _first_prefill_cache_pins(sch, owner, None) is None


def test_batch_larger_than_pool_is_rejected_not_queued_forever():
    need = _need([40], 4, 3)
    sch, owner = _scheduler([40], num_gpu_blocks=need, free=need)  # pool has num_gpu_blocks-1 usable
    with pytest.raises(GRAdmissionError, match="total native KV capacity"):
        _first_prefill_cache_pins(sch, owner, None)
    sch, owner = _scheduler([40], num_gpu_blocks=need + 1, free=need)
    assert _first_prefill_cache_pins(sch, owner, None) == ()


def test_multi_request_watermark_is_added_once():
    need = _need([20, 20], 4, 3)
    sch, owner = _scheduler([20, 20], watermark=5, free=need + 5)
    assert _first_prefill_cache_pins(sch, owner, None) == ()
    sch, owner = _scheduler([20, 20], watermark=5, free=need + 4)
    assert _first_prefill_cache_pins(sch, owner, None) is None


def test_two_attention_groups_are_rejected_as_admission_error():
    cfg = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=s) for s in (_attn(), _attn(), _mamba(4))]
    )
    sch, owner = _scheduler([20], kv_config=cfg)
    with pytest.raises(GRAdmissionError, match="exactly one attention"):
        _first_prefill_cache_pins(sch, owner, None)


def _blk(i, null=False):
    b = KVCacheBlock(block_id=i)
    b.is_null = null
    return b


def test_partially_held_request_only_counts_missing_blocks():
    # r0 already holds 1 block in each state group (the Prefill state) and 1 of 2 attention blocks.
    blocks = KVCacheBlocks(((_blk(10),), (_blk(11),), (_blk(12),), (_blk(13),)))
    sch, owner = _scheduler([20], held={"r0": blocks})
    sch.running = [sch.requests["r0"]]
    extent = -(-(20 + 3) // BS)  # 2
    missing = extent - 1  # only the second attention block
    sch.kv_cache_manager.block_pool.free = missing
    assert _first_prefill_cache_pins(sch, owner, None) == ()
    sch.kv_cache_manager.block_pool.free = missing - 1
    assert _first_prefill_cache_pins(sch, owner, None) is None


def test_held_state_blocks_count_toward_total_capacity():
    blocks = KVCacheBlocks(((_blk(10),), (_blk(11),), (_blk(12),), (_blk(13), _blk(14))))
    # holds 5 blocks, needs 0 more -> needs num_gpu_blocks-1 >= 5
    sch, owner = _scheduler([20], held={"r0": blocks}, num_gpu_blocks=5, free=100)
    sch.running = [sch.requests["r0"]]
    with pytest.raises(GRAdmissionError, match="total native KV capacity"):
        _first_prefill_cache_pins(sch, owner, None)
    sch, owner = _scheduler([20], held={"r0": blocks}, num_gpu_blocks=6, free=100)
    sch.running = [sch.requests["r0"]]
    assert _first_prefill_cache_pins(sch, owner, None) == ()


# --------------------------------------------------------------------------- publication of state blocks


def _gr_scheduler(width=4, n_state=3, attn_first=False, batch=1, state_len=1):
    """Fake native scheduler good enough for add_gr_session / attach_gr_stage_metadata."""
    from vllm.v1.core.sched.interface import PauseState

    req = make_batch_request() if batch == 1 else make_multi_batch_request()
    ids = [it.request.request_id for it in req.items]
    plen = [len(it.request.prompt_token_ids) for it in req.items]
    requests = {
        rid: SimpleNamespace(
            request_id=rid,
            is_prefill_chunk=False,
            num_output_placeholders=0,
            num_prompt_tokens=n,
            num_computed_tokens=n,
        )
        for rid, n in zip(ids, plen)
    }
    pool = _Pool(10_000, 10_000)
    nstate = state_len
    tables = {}
    nxt = 1
    order = ["a"] + ["m"] * n_state if attn_first else ["m"] * n_state + ["a"]
    for rid in ids:
        groups = []
        for kind in order:
            n = 2 if kind == "a" else nstate
            groups.append([_blk(nxt + k) for k in range(n)])
            nxt += n
        tables[rid] = KVCacheBlocks(tuple(groups))
    kvc = _groups(width, n_state, attn_first)
    manager = SimpleNamespace(
        kv_cache_config=kvc,
        block_pool=pool,
        get_blocks=lambda rid: tables[rid],
        watermark_blocks=0,
        max_model_len=512,
        enable_caching=False,
        prefix_cache_lookup_enabled=lambda r: False,
    )
    sch = SimpleNamespace(
        block_size=BS,
        cache_config=SimpleNamespace(block_size=BS),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, max_num_batched_tokens=4096, max_num_seqs=8
        ),
        requests=requests,
        waiting=FCFSRequestQueue(),
        kv_holding_waiting=FCFSRequestQueue(),
        async_kv_waiting=FCFSRequestQueue(),
        running=[],
        pause_state=PauseState.UNPAUSED,
        kv_cache_manager=manager,
        kv_cache_config=_groups(width, n_state, attn_first),
    )
    sch.kv_cache_manager.kv_cache_config = sch.kv_cache_config
    sch.kv_cache_config.kv_cache_groups = (
        [SimpleNamespace(kv_cache_spec=_attn())] + [SimpleNamespace(kv_cache_spec=_mamba(width))] * n_state
        if attn_first
        else [SimpleNamespace(kv_cache_spec=_mamba(width))] * n_state + [SimpleNamespace(kv_cache_spec=_attn())]
    )
    return sch, req, tables, pool


@pytest.mark.parametrize("attn_first", [False, True])
def test_stage_metadata_publishes_attention_row_and_per_group_state_blocks(attn_first):
    sch, req, tables, pool = _gr_scheduler(attn_first=attn_first)
    session = add_gr_session(sch, req)
    assert _admit_owner(sch) is session
    out = SimpleNamespace(num_scheduled_tokens={r: 3 for r in session.request_ids})
    m = attach_gr_stage_metadata(sch, out, session)
    assert m.kind is GRStageKind.PREFILL
    ids = tables[session.request_ids[0]].get_block_ids()
    attn_gid = 0 if attn_first else 3
    state_gids = (1, 2, 3) if attn_first else (0, 1, 2)
    assert m.kv_blocks == (tuple(ids[attn_gid]),)
    assert m.state_blocks == (tuple(ids[g][0] if g in state_gids else 0 for g in range(4)),)
    # every group's blocks (state and attention) are leased for the dispatch, none dropped
    touched = {b.block_id for blocks in pool.touched for b in blocks}
    assert touched == {i for g in ids for i in g}
    leased = {b.block_id for groups in session._kv_dispatch_leases[m.dispatch_id] for b in groups}
    assert leased == touched


def test_stage_metadata_batch_keeps_request_order_for_state_blocks():
    sch, req, tables, pool = _gr_scheduler(batch=2)
    sch.scheduler_config.max_num_batched_tokens = 8
    session = add_gr_session(sch, req)
    assert _admit_owner(sch) is session
    out = SimpleNamespace(num_scheduled_tokens={r: 3 for r in session.request_ids})
    m = attach_gr_stage_metadata(sch, out, session)
    for row, rid in enumerate(session.request_ids):
        ids = tables[rid].get_block_ids()
        assert m.state_blocks[row] == tuple(ids[g][0] if g in (0, 1, 2) else 0 for g in range(4))


def test_dense_stage_metadata_has_no_state_blocks():
    sch, req, tables, pool = _gr_scheduler(n_state=0)
    sch.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=_attn())])
    sch.kv_cache_manager.kv_cache_config = sch.kv_cache_config
    tables[next(iter(tables))] = KVCacheBlocks(([_blk(1), _blk(2)],))
    session = add_gr_session(sch, req)
    assert _admit_owner(sch) is session
    out = SimpleNamespace(num_scheduled_tokens={r: 3 for r in session.request_ids})
    m = attach_gr_stage_metadata(sch, out, session)
    assert m.state_blocks is None and m.kv_blocks == ((1, 2),)


# --------------------------------------------------------------------------- per-request rejection


def _dynamic(req, **kw):
    import msgspec

    return msgspec.structs.replace(
        req,
        beam_params=msgspec.structs.replace(req.beam_params, **kw),
        output_options=msgspec.structs.replace(req.output_options, num_return_sequences=1),
    )


@pytest.mark.parametrize(
    "kw",
    [{"dynamic_beam_widths": (4, 2, 1)}, {"per_parent_beam_widths": (4, 2, 1)}],
)
def test_dynamic_beam_geometry_is_rejected_at_admission_not_in_the_worker(kw):
    """A Worker-side ValueError kills the EngineCore (EngineDeadError); admission must refuse it."""
    sch, req, _, _ = _gr_scheduler()
    req = _dynamic(req, **kw)
    with pytest.raises(GRAdmissionError, match="dynamic beam widths"):
        add_gr_session(sch, req)


def test_constant_dynamic_widths_are_not_treated_as_dynamic():
    sch, req, _, _ = _gr_scheduler()
    add_gr_session(sch, _dynamic(req, dynamic_beam_widths=(4, 4, 4)))


def test_dense_model_still_admits_dynamic_widths():
    sch, req, _, _ = _gr_scheduler(n_state=0)
    sch.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=_attn())])
    sch.kv_cache_manager.kv_cache_config = sch.kv_cache_config
    add_gr_session(sch, _dynamic(req, dynamic_beam_widths=(4, 2, 1)))


def test_dispatch_lease_keeps_every_group_alive_across_abort_then_frees_all_of_them():
    """Abort mid-decode: native free must not recycle state blocks while a dispatch is in flight (no leak, no double free)."""
    from vllm.v1.core.block_pool import BlockPool

    sch, req, tables, _ = _gr_scheduler()
    pool = BlockPool(num_gpu_blocks=64, enable_caching=False, hash_block_size=BS)
    rid = next(iter(tables))
    lens = [len(g) for g in tables[rid].blocks]
    real = tuple(pool.get_new_blocks(n) for n in lens)  # one block set per KV group, like a native allocation
    tables[rid] = KVCacheBlocks(real)
    sch.kv_cache_manager.block_pool = pool
    baseline = pool.get_num_free_blocks()
    session = add_gr_session(sch, req)
    assert _admit_owner(sch) is session
    m = attach_gr_stage_metadata(sch, SimpleNamespace(num_scheduled_tokens={rid: 3}), session)
    assert all(b.ref_cnt == 2 for g in real for b in g)  # request + dispatch lease
    for g in real:  # native abort: finish_requests frees the request's blocks group by group
        pool.free_blocks(reversed(g))
    assert pool.get_num_free_blocks() == baseline  # nothing recycled while leased
    assert all(b.ref_cnt == 1 for g in real for b in g)
    for blocks in session._kv_dispatch_leases.pop(m.dispatch_id):  # update_gr_from_output
        pool.free_blocks(blocks)
    assert pool.get_num_free_blocks() == baseline + sum(lens)
    assert all(b.ref_cnt == 0 for g in real for b in g)


def _advance_to_decode(sch, session):
    from vllm_gr.v1.beam.dispatch import GRDeviceStateRef

    out = SimpleNamespace(num_scheduled_tokens={r: 3 for r in session.request_ids})
    m0 = attach_gr_stage_metadata(sch, out, session)
    for rid in session.request_ids:
        sch.requests[rid].num_computed_tokens += 1  # native _update_after_schedule
    return SimpleNamespace(num_scheduled_tokens={r: 1 for r in session.request_ids}), m0


def test_decode_stage_publishes_live_state_blocks():
    sch, req, tables, pool = _gr_scheduler()
    session = add_gr_session(sch, req)
    assert _admit_owner(sch) is session
    out1, m0 = _advance_to_decode(sch, session)
    m1 = attach_gr_stage_metadata(sch, out1, session)
    assert m1.kind is GRStageKind.DECODE and m1.state_blocks == m0.state_blocks and all(b > 0 for b in m1.state_blocks[0][:3])


def test_decode_stage_rejects_a_null_state_block():
    """A state group that lost its block must not be dispatched on the null page (Decode would replay garbage)."""
    sch, req, tables, pool = _gr_scheduler()
    session = add_gr_session(sch, req)
    assert _admit_owner(sch) is session
    out1, _ = _advance_to_decode(sch, session)
    rid = session.request_ids[0]
    null = KVCacheBlock(block_id=0); null.is_null = True
    groups = list(tables[rid].blocks); groups[0] = (null,)
    tables[rid] = KVCacheBlocks(tuple(groups))
    with pytest.raises(RuntimeError, match="no recurrent state block"):
        attach_gr_stage_metadata(sch, out1, session)


def test_state_block_is_the_first_block_of_its_group():
    """The prompt-end state lives in the group's first block (block table slot 0), whatever follows it."""
    sch, req, tables, pool = _gr_scheduler(state_len=3)
    session = add_gr_session(sch, req)
    assert _admit_owner(sch) is session
    out = SimpleNamespace(num_scheduled_tokens={r: 3 for r in session.request_ids})
    m = attach_gr_stage_metadata(sch, out, session)
    ids = tables[session.request_ids[0]].get_block_ids()
    assert m.state_blocks == (tuple(ids[g][0] if g < 3 else 0 for g in range(4)),)
