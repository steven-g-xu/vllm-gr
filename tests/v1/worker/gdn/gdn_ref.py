"""Shared helpers: native-kernel sequential reference for the replay kernel (GPU)."""
import torch
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating_delta_rule_update

dev = "cuda"
H = HV = 16
K = V = 128
DIM = 2 * H * K + HV * V


class Env:
    """Random prompt states for B requests plus layer weights; native decode on scratch blocks."""

    def __init__(self, B, W, S, P=12, seed=0, dtype=torch.bfloat16, x_scale=1.5, w_scale=0.4, nb=None, req_blk=None, dim_first=True, a_shift=0.0, a_scale=1.0, b_shift=0.0, b_scale=1.0, alog_shift=0.0, dtb_shift=0.0):
        g = torch.Generator(device=dev); g.manual_seed(seed)
        self.B, self.W, self.S, self.dt = B, W, S, dtype
        self.g = g
        rnd = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g) * sc
        self.conv_w = rnd(DIM, 4, sc=w_scale).to(dtype)
        self.A_log = rnd(HV, sc=0.5) + alog_shift
        self.dt_bias = rnd(HV, sc=0.5) + dtb_shift
        self.nb = nb or (B + 4)
        self.scratch = self.nb - 1
        self.req_blk = req_blk or list(range(1, B + 1))
        self.ssm = torch.zeros(self.nb, HV, V, K, device=dev, dtype=torch.float32)
        self.conv = torch.zeros(self.nb, DIM, 3, device=dev, dtype=dtype)
        for r in range(B):
            for _ in range(P):
                self.native_token(rnd(DIM, sc=x_scale).to(dtype), (rnd(HV) * a_scale + a_shift).to(dtype), (rnd(HV) * b_scale + b_shift).to(dtype), self.req_blk[r])
        self.prompt_ssm, self.prompt_conv = self.ssm.clone(), self.conv.clone()
        R = B * W
        self.hx = rnd(S, R, DIM, sc=x_scale).to(dtype)
        self.hba = torch.cat([rnd(S, R, HV) * a_scale + a_shift, rnd(S, R, HV) * b_scale + b_shift], -1).to(dtype)

    def native_token(self, x, a, b, blk):
        idx = torch.tensor([blk], dtype=torch.int32, device=dev)
        y = causal_conv1d_update(x.clone()[None], self.conv, self.conv_w, None, "silu", conv_state_indices=idx, validate_data=True)
        q, k, v = torch.split(y, [H * K, H * K, HV * V], dim=-1)
        o, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log, a=a[None], b=b[None], dt_bias=self.dt_bias,
            q=q.reshape(1, 1, H, K).contiguous(), k=k.reshape(1, 1, H, K).contiguous(), v=v.reshape(1, 1, HV, V).contiguous(),
            initial_state=self.ssm, inplace_final_state=True, cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            ssm_state_indices=idx, use_qk_l2norm_in_kernel=True)
        return o.reshape(HV, V)

    def reference(self, anc, step, hx=None, hba=None):
        """Sequential native decode along each row's ancestry on a scratch copy of its request's prompt state."""
        hx = self.hx if hx is None else hx
        hba = self.hba if hba is None else hba
        R = self.B * self.W
        ref = torch.empty(R, HV, V, device=dev, dtype=self.dt)
        for r in range(R):
            self.ssm[self.scratch] = self.prompt_ssm[self.req_blk[r // self.W]]
            self.conv[self.scratch] = self.prompt_conv[self.req_blk[r // self.W]]
            for m in range(step + 1):
                row = int(anc[r, m])
                o = self.native_token(hx[m, row], hba[m, row, :HV], hba[m, row, HV:], self.scratch)
            ref[r] = o
        return ref

    def replay(self, anc, step, hx=None, hba=None, state_idx=None, ssm=None, conv=None):
        from vllm_gr.v1.worker.cuda.gdn_replay import gdn_replay
        out = torch.empty(self.B * self.W, HV, V, device=dev, dtype=self.dt)
        gdn_replay(hist_x=self.hx if hx is None else hx, hist_ba=self.hba if hba is None else hba, anc=anc,
                   ssm_pool=self.prompt_ssm if ssm is None else ssm, conv_pool=self.prompt_conv if conv is None else conv,
                   state_idx=state_idx if state_idx is not None else torch.tensor(self.req_blk, dtype=torch.int32, device=dev),
                   conv_w=self.conv_w, A_log=self.A_log, dt_bias=self.dt_bias, out=out, step=step, width=self.W,
                   num_k_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V)
        return out

    def parents(self, kind="random"):
        B, W, S = self.B, self.W, self.S
        if kind == "random":
            return torch.randint(0, W, (B, S, W), device=dev, dtype=torch.int32, generator=self.g)
        if kind == "same":  # every child descends from beam 0
            return torch.zeros((B, S, W), device=dev, dtype=torch.int32)
        if kind == "identity":
            return torch.arange(W, device=dev, dtype=torch.int32).expand(B, S, W).contiguous()
        if kind == "reverse":
            return torch.arange(W - 1, -1, -1, device=dev, dtype=torch.int32).expand(B, S, W).contiguous()
        raise ValueError(kind)


def err(a, b):
    return (a.float() - b.float()).abs().max().item(), b.float().abs().max().item()


def oracle64(env, anc, step):
    """Pure-torch float64 reference of the same math (independent of both the native and the replay kernels)."""
    import torch.nn.functional as F
    from gdn_ref import H
    B, W = env.B, env.W
    R = B * W
    req = torch.tensor([env.req_blk[r // W] for r in range(R)], device=dev)
    S = env.prompt_ssm[req].double().clone()
    cst = env.prompt_conv[req].double()
    w = env.conv_w.double(); A = env.A_log.double(); dtb = env.dt_bias.double()
    hx, hba = env.hx.double(), env.hba.double()
    anc = anc.long()
    for j in range(step + 1):
        win = [hx[j - 3 + m, anc[:, j - 3 + m]] if j - 3 + m >= 0 else cst[:, :, j - 3 + m + 3] for m in range(4)]
        y = F.silu((torch.stack(win, -1) * w[None]).sum(-1))
        q, k, v = torch.split(y, [H * K, H * K, HV * V], -1)
        q = q.view(R, H, K); k = k.view(R, H, K); v = v.view(R, HV, V)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * K ** -0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        a, b = hba[j, anc[:, j], :HV], hba[j, anc[:, j], HV:]
        g = -torch.exp(A)[None] * F.softplus(a + dtb[None])
        S = S * torch.exp(g)[:, :, None, None]
        vn = (v - (S * k[:, :, None, :]).sum(-1)) * torch.sigmoid(b)[:, :, None]
        S = S + vn[:, :, :, None] * k[:, :, None, :]
        o = (S * q[:, :, None, :]).sum(-1)
    return o
