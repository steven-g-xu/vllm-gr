# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Replay-suffix Gated DeltaNet decode for persistent Beam execution (RFC #1095).

Hybrid (GDN + attention) models keep ONE recurrent state per request: the state
at the end of the prompt, written by native Prefill into the request's Mamba
block. That block is never written again. Every Decode step re-derives each
beam's recurrent state by replaying the beam's own suffix (``step + 1`` tokens)
starting from the shared prompt state, so Beam reorder needs no state movement.

What a GDN layer needs for the replay is the layer's *own input* for every
suffix token, not the model's hidden state: ``hist_x[step, row]`` holds the
pre-convolution ``mixed_qkv`` projection and ``hist_ba`` the ``a``/``b`` gate
inputs of the token fed at that Decode step. They are produced once, when that
token is the current token, and then only *read* through the Beam ancestry
(``anc``), which is derived from the persistent ``history_parent_ids`` table.
Nothing is copied on reorder.

One Triton program per ``(value block, row, value head)`` fuses: causal conv over
``[prompt conv state | suffix]`` -> SiLU -> L2 norm -> gating -> delta rule,
starting from the shared prompt state and never writing a state back.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)
_DEBUG = bool(int(os.environ.get("GR_GDN_REPLAY_DEBUG", "0")))


@triton.jit
def _gdn_replay_kernel(
    hist_x,  # [S, R, DIM]  pre-conv mixed_qkv of fed tokens
    hist_ba,  # [S, R, 2*HV] a | b of fed tokens
    anc,  # [R, S] int32: ancestor row (absolute) of row r at step m
    ssm_pool,  # [NB, HV, V, K] recurrent state pool
    conv_pool,  # [NB, DIM, 3] conv state view (any strides)
    state_idx,  # [B] int32 prompt-state block of each request, for this layer
    conv_w,  # [DIM, 4]
    A_log,  # [HV]
    dt_bias,  # [HV]
    out,  # [R, HV, V]
    step_ptr,  # [1] int32 device scalar: index of the current token; suffix length is step + 1
    stride_hx_s,
    stride_hx_r,
    stride_hb_s,
    stride_hb_r,
    stride_anc_r,
    stride_ssm_blk,
    stride_cv_blk,
    stride_cv_dim,
    stride_cv_pos,
    stride_cw_dim,
    stride_cw_tap,
    stride_out_r,
    W: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_rh = tl.program_id(1)
    step = tl.load(step_ptr)
    r = i_rh // HV
    hv = i_rh % HV
    h = hv // (HV // H)
    req = r // W

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    key_dim = H * K
    ch_q = h * K + o_k
    ch_k = key_dim + h * K + o_k
    ch_v = 2 * key_dim + hv * V + o_v

    blk = tl.load(state_idx + req).to(tl.int64)
    p_h0 = ssm_pool + blk * stride_ssm_blk + hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_v[:, None], other=0).to(tl.float32)

    a_log = tl.load(A_log + hv).to(tl.float32)
    dtb = tl.load(dt_bias + hv).to(tl.float32)
    neg_decay = -tl.exp(a_log)

    # Conv taps are loop invariant.
    wq0 = tl.load(conv_w + ch_q * stride_cw_dim + 0 * stride_cw_tap).to(tl.float32)
    wq1 = tl.load(conv_w + ch_q * stride_cw_dim + 1 * stride_cw_tap).to(tl.float32)
    wq2 = tl.load(conv_w + ch_q * stride_cw_dim + 2 * stride_cw_tap).to(tl.float32)
    wq3 = tl.load(conv_w + ch_q * stride_cw_dim + 3 * stride_cw_tap).to(tl.float32)
    wk0 = tl.load(conv_w + ch_k * stride_cw_dim + 0 * stride_cw_tap).to(tl.float32)
    wk1 = tl.load(conv_w + ch_k * stride_cw_dim + 1 * stride_cw_tap).to(tl.float32)
    wk2 = tl.load(conv_w + ch_k * stride_cw_dim + 2 * stride_cw_tap).to(tl.float32)
    wk3 = tl.load(conv_w + ch_k * stride_cw_dim + 3 * stride_cw_tap).to(tl.float32)
    wv0 = tl.load(conv_w + ch_v * stride_cw_dim + 0 * stride_cw_tap, mask=mask_v, other=0).to(
        tl.float32
    )
    wv1 = tl.load(conv_w + ch_v * stride_cw_dim + 1 * stride_cw_tap, mask=mask_v, other=0).to(
        tl.float32
    )
    wv2 = tl.load(conv_w + ch_v * stride_cw_dim + 2 * stride_cw_tap, mask=mask_v, other=0).to(
        tl.float32
    )
    wv3 = tl.load(conv_w + ch_v * stride_cw_dim + 3 * stride_cw_tap, mask=mask_v, other=0).to(
        tl.float32
    )

    b_o = tl.zeros([BV], dtype=tl.float32)
    for j in range(0, step + 1):
        aq = tl.zeros([K], dtype=tl.float32)
        ak = tl.zeros([K], dtype=tl.float32)
        av = tl.zeros([BV], dtype=tl.float32)
        for m in tl.static_range(4):
            t = j - 3 + m
            in_hist = t >= 0
            in_conv = t < 0
            row_t = tl.load(anc + r * stride_anc_r + t, mask=in_hist, other=0).to(tl.int64)
            base = hist_x + t * stride_hx_s + row_t * stride_hx_r
            cbase = conv_pool + blk * stride_cv_blk + (t + 3) * stride_cv_pos
            xq = tl.load(base + ch_q, mask=in_hist, other=0).to(tl.float32) + tl.load(
                cbase + ch_q * stride_cv_dim, mask=in_conv, other=0
            ).to(tl.float32)
            xk = tl.load(base + ch_k, mask=in_hist, other=0).to(tl.float32) + tl.load(
                cbase + ch_k * stride_cv_dim, mask=in_conv, other=0
            ).to(tl.float32)
            xv = tl.load(base + ch_v, mask=in_hist & mask_v, other=0).to(tl.float32) + tl.load(
                cbase + ch_v * stride_cv_dim, mask=in_conv & mask_v, other=0
            ).to(tl.float32)
            if m == 0:
                aq += wq0 * xq
                ak += wk0 * xk
                av += wv0 * xv
            elif m == 1:
                aq += wq1 * xq
                ak += wk1 * xk
                av += wv1 * xv
            elif m == 2:
                aq += wq2 * xq
                ak += wk2 * xk
                av += wv2 * xv
            else:
                aq += wq3 * xq
                ak += wk3 * xk
                av += wv3 * xv
        # SiLU, rounded to the activation dtype like the native conv kernel.
        yq = (aq * tl.sigmoid(aq)).to(out.dtype.element_ty).to(tl.float32)
        yk = (ak * tl.sigmoid(ak)).to(out.dtype.element_ty).to(tl.float32)
        yv = (av * tl.sigmoid(av)).to(out.dtype.element_ty).to(tl.float32)

        yq = yq / tl.sqrt(tl.sum(yq * yq) + 1e-6)
        yk = yk / tl.sqrt(tl.sum(yk * yk) + 1e-6)
        yq = yq * SCALE

        row_j = tl.load(anc + r * stride_anc_r + j).to(tl.int64)
        a_val = tl.load(hist_ba + j * stride_hb_s + row_j * stride_hb_r + hv).to(tl.float32)
        b_val = tl.load(hist_ba + j * stride_hb_s + row_j * stride_hb_r + HV + hv).to(tl.float32)
        x = a_val + dtb
        softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        g = neg_decay * softplus_x
        beta = tl.sigmoid(b_val)

        b_h *= tl.exp(g)
        yv = yv - tl.sum(b_h * yk[None, :], 1)
        yv = yv * beta
        b_h += yv[:, None] * yk[None, :]
        b_o = tl.sum(b_h * yq[None, :], 1)

    p_o = out + r * stride_out_r + hv * V + o_v
    tl.store(p_o, b_o.to(out.dtype.element_ty), mask=mask_v)


@triton.jit
def _hist_write_kernel(
    x,
    a,
    b,
    hist_x,
    hist_ba,
    step_ptr,
    stride_x,
    stride_a,
    stride_b,
    stride_hx_s,
    stride_hx_r,
    stride_hb_s,
    stride_hb_r,
    DIM: tl.constexpr,
    HV: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    step = tl.load(step_ptr).to(tl.int64)
    dst = hist_x + step * stride_hx_s + r * stride_hx_r
    for off in range(0, DIM, BLOCK):
        o = off + tl.arange(0, BLOCK)
        tl.store(dst + o, tl.load(x + r * stride_x + o, mask=o < DIM), mask=o < DIM)
    oh = tl.arange(0, BLOCK_H)
    mh = oh < HV
    db = hist_ba + step * stride_hb_s + r * stride_hb_r
    tl.store(db + oh, tl.load(a + r * stride_a + oh, mask=mh), mask=mh)
    tl.store(db + HV + oh, tl.load(b + r * stride_b + oh, mask=mh), mask=mh)


def hist_write(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    hist_x: torch.Tensor,
    hist_ba: torch.Tensor,
    step: torch.Tensor,
) -> None:
    """``hist_*[step, row] = layer inputs of the current token`` for every row (device step)."""
    rows, hv = x.shape[0], a.shape[1]
    assert x.stride(1) == 1 and a.stride(1) == 1 and b.stride(1) == 1
    _hist_write_kernel[(rows,)](
        x, a, b, hist_x, hist_ba, step,
        x.stride(0), a.stride(0), b.stride(0),
        hist_x.stride(0), hist_x.stride(1), hist_ba.stride(0), hist_ba.stride(1),
        DIM=x.shape[1], HV=hv, BLOCK=1024, BLOCK_H=triton.next_power_of_2(hv),
        num_warps=4,
    )  # fmt: skip


def gdn_replay(
    *,
    hist_x: torch.Tensor,
    hist_ba: torch.Tensor,
    anc: torch.Tensor,
    ssm_pool: torch.Tensor,
    conv_pool: torch.Tensor,
    state_idx: torch.Tensor,
    conv_w: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out: torch.Tensor,
    step: int | torch.Tensor,
    width: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> None:
    """Write the current-token GDN output of every row into ``out`` ([R, HV, V]).

    ``step`` is a device scalar so the launch is CUDA-graph replayable; an int is
    uploaded for convenience (tests, eager use).
    """
    if not isinstance(step, torch.Tensor):
        step = torch.tensor([step], dtype=torch.int32, device=out.device)
    rows = out.shape[0]
    assert head_k_dim == triton.next_power_of_2(head_k_dim)
    bv = 32
    grid = (triton.cdiv(head_v_dim, bv), rows * num_v_heads)
    assert out.stride(-1) == 1 and ssm_pool.stride(-1) == 1 and ssm_pool.stride(-2) == head_k_dim
    _gdn_replay_kernel[grid](
        hist_x,
        hist_ba,
        anc,
        ssm_pool,
        conv_pool,
        state_idx,
        conv_w,
        A_log,
        dt_bias,
        out,
        step,
        hist_x.stride(0),
        hist_x.stride(1),
        hist_ba.stride(0),
        hist_ba.stride(1),
        anc.stride(0),
        ssm_pool.stride(0),
        conv_pool.stride(0),
        conv_pool.stride(1),
        conv_pool.stride(2),
        conv_w.stride(0),
        conv_w.stride(1),
        out.stride(0),
        W=width,
        H=num_k_heads,
        HV=num_v_heads,
        K=head_k_dim,
        V=head_v_dim,
        BV=bv,
        SCALE=head_k_dim**-0.5,
        num_warps=1,
        num_stages=2,
    )


def build_ancestors(
    parents: torch.Tensor, step: int, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Absolute ancestor rows ``[R, S]`` of every row, from request-local parents.

    ``parents[b, j, w]`` is the beam (at fed-token index ``j - 1``) from which
    beam ``w`` at fed-token index ``j`` descends. ``anc[b*W + w, m]`` is the
    absolute row ``b*W + beam`` holding the token fed at index ``m`` on the path
    to ``(b, w)``, for ``m <= step``.
    """
    batch, steps, width = parents.shape
    if out is None:
        out = torch.zeros((batch * width, steps), dtype=torch.int32, device=parents.device)
    view = out.view(batch, width, steps)
    cur = torch.arange(width, device=parents.device, dtype=torch.int32).expand(batch, width)
    view[:, :, step] = cur
    for j in range(step, 0, -1):
        cur = parents[:, j].gather(1, cur.to(torch.int64)).to(torch.int32)
        view[:, :, j - 1] = cur
    offset = (torch.arange(batch, device=parents.device, dtype=torch.int32) * width)[:, None, None]
    view[:, :, : step + 1] += offset
    return out


@dataclass
class GDNReplayBatch:
    """Per-dispatch facts shared by every GDN layer."""

    step: int  # host copy, for diagnostics only; kernels read ``step_dev``
    step_dev: torch.Tensor  # [1] int32, stable address across graph replays
    width: int
    anc: torch.Tensor
    # kv_cache_group index -> [B] int32 prompt-state block of each request.
    state_idx: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass
class GDNReplayMetadata:
    """The ``attn_metadata`` value of one GDN layer during Beam Decode."""

    batch: GDNReplayBatch
    group: int
    hist_x: torch.Tensor  # [S, R, DIM]
    hist_ba: torch.Tensor  # [S, R, 2*HV]


def replay_core(
    layer: Any,
    meta: GDNReplayMetadata,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
) -> None:
    """GDN core for one Beam Decode step of one layer (replaces ``_forward_core``)."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    batch = meta.batch
    rows = mixed_qkv.shape[0]
    hv = layer.num_v_heads // layer.tp_size
    # Persist the current token's layer inputs; later steps read them via ``anc``.
    hist_write(mixed_qkv, a, b, meta.hist_x, meta.hist_ba, batch.step_dev)
    kv = layer.kv_cache
    conv_state = kv[0] if is_conv_state_dim_first() else kv[0].transpose(-1, -2)
    conv_w = layer.conv1d.weight.view(layer.conv1d.weight.size(0), layer.conv1d.weight.size(2))
    gdn_replay(
        hist_x=meta.hist_x,
        hist_ba=meta.hist_ba,
        anc=batch.anc,
        ssm_pool=kv[1],
        conv_pool=conv_state,
        state_idx=batch.state_idx[meta.group],
        conv_w=conv_w,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        out=core_attn_out[:rows],
        step=batch.step_dev,
        width=batch.width,
        num_k_heads=layer.num_k_heads // layer.tp_size,
        num_v_heads=hv,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
    )


_PATCHED = False


def install_forward_core_patch() -> None:
    """Route Beam Decode metadata to the replay path; everything else is native."""
    global _PATCHED
    if _PATCHED:
        return
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    native = QwenGatedDeltaNetAttention._forward_core

    def _forward_core(self, mixed_qkv, b, a, core_attn_out):  # type: ignore[no-untyped-def]
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            meta = metadata.get(self.prefix)
            if isinstance(meta, GDNReplayMetadata):
                return replay_core(self, meta, mixed_qkv, b, a, core_attn_out)
        return native(self, mixed_qkv, b, a, core_attn_out)

    QwenGatedDeltaNetAttention._forward_core = _forward_core  # type: ignore[method-assign]
    _PATCHED = True


def require_replayable_layer(name: str, layer: Any) -> None:
    """The replay kernel implements Qwen3.5-style Gated DeltaNet (non-interleaved qkv)."""
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    if not isinstance(layer, QwenGatedDeltaNetAttention) or layer.gqa_interleaved_layout:
        raise ValueError(f"persistent GR cannot replay recurrent layer {name}: {type(layer)}")
    if layer.tp_size != 1:
        raise ValueError("persistent GR GDN replay requires tensor parallel size 1")
    if getattr(getattr(layer, "conv1d", None), "bias", None) is not None:
        # The replay kernel implements a bias-free causal conv; a bias would be dropped silently.
        raise ValueError(f"persistent GR GDN replay does not support a conv bias ({name})")
    if layer.head_k_dim != triton.next_power_of_2(layer.head_k_dim):
        raise ValueError("persistent GR GDN replay requires a power-of-two key head dim")


class GDNReplayRuntime:
    """Worker-owned history buffers: fixed addresses, shared by every runner and CUDA graph.

    Graphs captured at startup bind these tensors, so a later runner (a different
    Beam session, batch size or ``max_new_tokens``) must reuse them instead of
    allocating its own.
    """

    def __init__(self, owner: Any, state_groups: tuple[int, ...]) -> None:
        worker = owner.worker
        state = owner.beam.state
        if owner.dynamic is not None:
            raise ValueError("GDN replay does not support dynamic Beam widths")
        install_forward_core_patch()
        logger.warning("GDN replay-suffix path active (debug=%s)", _DEBUG)
        layers = worker.compilation_config.static_forward_context
        self.layer_group: dict[str, int] = {}
        for group_index in state_groups:
            for name in worker.kv_cache_config.kv_cache_groups[group_index].layer_names:
                self.layer_group[name] = group_index
        # Execution order == layer index order, which is the hist index.
        self.layer_names = tuple(self.layer_group)
        first = layers[self.layer_names[0]]
        count = len(self.layer_names)
        workspace = owner.beam.workspace
        self.max_batch = workspace.max_batch
        self.width = state.beam_width
        rows = self.max_batch * self.width
        self.steps = workspace.max_decode_steps
        dtype = worker.model_config.dtype
        device = state.device
        self.hist_x = torch.zeros((count, self.steps, rows, first.conv_dim), dtype=dtype, device=device)
        self.hist_ba = torch.zeros(
            (count, self.steps, rows, 2 * first.num_v_heads), dtype=dtype, device=device
        )
        self.anc = torch.zeros((rows, self.steps), dtype=torch.int32, device=device)
        self.step_dev = torch.zeros(1, dtype=torch.int32, device=device)
        self.state_idx = {
            g: torch.zeros(self.max_batch, dtype=torch.int32, device=device) for g in state_groups
        }
        self._state_key: tuple[tuple[int, ...], ...] | None = None

    def check(self, owner: Any) -> None:
        state, batch = owner.beam.state, len(owner.bindings)
        if (
            state.beam_width != self.width
            or batch > self.max_batch
            or state.max_new_tokens > self.steps
        ):
            raise RuntimeError("GDN replay buffers were sized for a different Beam geometry")

    def bind(self, owner: Any, m: Any) -> dict[str, GDNReplayMetadata]:
        self.check(owner)
        if m.decode_step is None or m.state_blocks is None:
            raise RuntimeError("hybrid Beam Decode requires published recurrent-state blocks")
        batch = len(owner.bindings)
        if m.state_blocks != self._state_key:
            for group, tensor in self.state_idx.items():
                tensor[:batch].copy_(
                    torch.tensor([row[group] for row in m.state_blocks], dtype=torch.int32),
                    non_blocking=False,
                )
            self._state_key = m.state_blocks
        parents = owner.beam.state.history_parent_ids[owner.state_rows]
        rows, steps = batch * self.width, parents.shape[1]
        build_ancestors(parents, m.decode_step, out=self.anc[:rows, :steps])
        if _DEBUG:
            self._check_ancestry(owner, m.decode_step)
        self.step_dev.fill_(m.decode_step)
        meta = GDNReplayBatch(m.decode_step, self.step_dev, self.width, self.anc, self.state_idx)
        return {
            name: GDNReplayMetadata(meta, group, self.hist_x[i], self.hist_ba[i])
            for i, (name, group) in enumerate(self.layer_group.items())
        }

    def _check_ancestry(self, owner: Any, step: int) -> None:
        """Debug: tokens read through the ancestry must be the beam's own sequence."""
        state, rows = owner.beam.state, owner.state_rows
        tokens, sequence = state.history_token_ids[rows], state.sequence[rows]
        active = state.active_mask[rows]
        batch, width = tokens.shape[0], self.width
        local = self.anc[: batch * width, : tokens.shape[1]].reshape(batch, width, -1) - (
            torch.arange(batch, device=tokens.device, dtype=torch.int32) * width
        )[:, None, None]
        for j in range(step + 1):
            got = tokens[:, j].gather(1, local[:, :, j].to(torch.int64))
            bad = (got != sequence[:, :, j]) & active
            if bool(bad.any()):
                raise RuntimeError(f"GDN replay ancestry mismatch at fed token {j} (step {step})")
        logger.warning("GDN replay ancestry verified for step %d", step)
