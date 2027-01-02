import gc
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("TRITON_ALLOW_FP_FUSION", "1")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_MAX = 448.0
ENC_BUCKETS = (128, 256, 384, 512)
WARMUP_ENC_BUCKETS = (384, 256, 128)
LANG_BUCKET = 64
W8A16_MAX_M = 224
FP8_SKIP = ("proj_out", "alignment_head", "model.encoder.subsampler")
LOG_ZERO_GUARD_VALUE = 2**-24
FBANK_EPSILON = 1e-5
FLAT_SIGNAL_MEL_STD = 0.70


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)


def fold_conformer_batchnorm(model: nn.Module) -> int:
    folded = 0
    for block in model.model.encoder.layers:
        conv_mod = block.conv
        dw = conv_mod.depthwise_conv
        bn = conv_mod.norm
        if isinstance(bn, nn.BatchNorm1d):
            w = dw.weight.detach().float()
            b = dw.bias.detach().float() if dw.bias is not None else torch.zeros(w.shape[0], device=w.device)
            scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
            dw.weight.data.copy_((w * scale.view(-1, 1, 1)).to(dw.weight.dtype))
            new_b = (b - bn.running_mean.detach().float()) * scale + bn.bias.detach().float()
            if dw.bias is None:
                dw.bias = nn.Parameter(new_b.to(dw.weight.dtype))
            else:
                dw.bias.data.copy_(new_b.to(dw.bias.dtype))
            conv_mod.norm = nn.Identity()
            folded += 1
    return folded


def fuse_linear_pair(a: nn.Linear, b: nn.Linear) -> nn.Linear:
    has_bias = a.bias is not None or b.bias is not None
    fused = nn.Linear(a.in_features, a.out_features + b.out_features, bias=has_bias, device=a.weight.device, dtype=a.weight.dtype)
    fused.weight.data[: a.out_features].copy_(a.weight.data)
    fused.weight.data[a.out_features :].copy_(b.weight.data)
    if has_bias:
        fused.bias.data[: a.out_features].copy_(a.bias.data if a.bias is not None else 0)
        fused.bias.data[a.out_features :].copy_(b.bias.data if b.bias is not None else 0)
    return fused


def fuse_linear_triple(a: nn.Linear, b: nn.Linear, c: nn.Linear) -> nn.Linear:
    has_bias = a.bias is not None or b.bias is not None or c.bias is not None
    n1, n2, n3 = a.out_features, b.out_features, c.out_features
    fused = nn.Linear(a.in_features, n1 + n2 + n3, bias=has_bias, device=a.weight.device, dtype=a.weight.dtype)
    fused.weight.data[:n1].copy_(a.weight.data)
    fused.weight.data[n1 : n1 + n2].copy_(b.weight.data)
    fused.weight.data[n1 + n2 :].copy_(c.weight.data)
    if has_bias:
        fused.bias.data[:n1].copy_(a.bias.data if a.bias is not None else 0)
        fused.bias.data[n1 : n1 + n2].copy_(b.bias.data if b.bias is not None else 0)
        fused.bias.data[n1 + n2 :].copy_(c.bias.data if c.bias is not None else 0)
    return fused


class _FusedEncoderFeedForward(nn.Module):
    def __init__(self, ff: nn.Module):
        super().__init__()
        self.gate_up_proj = fuse_linear_pair(ff.gate_proj, ff.up_proj)
        self.gate_size = ff.gate_proj.out_features
        self.down_proj = ff.down_proj
        self.act_fn = ff.act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up_proj(x)
        return self.down_proj(self.act_fn(gu[..., : self.gate_size]) * gu[..., self.gate_size :])


class _FusedEncoderAttention(nn.Module):
    def __init__(self, attn: nn.Module):
        super().__init__()
        self.head_dim = attn.head_dim
        self.num_key_value_groups = attn.num_key_value_groups
        self.scaling = attn.scaling
        self.q_size = attn.q_proj.out_features
        self.kv_size = attn.k_proj.out_features
        self.qkv_proj = fuse_linear_triple(attn.q_proj, attn.k_proj, attn.v_proj)
        self.o_proj = attn.o_proj
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        **_kwargs,
    ) -> tuple[torch.Tensor, None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        qkv = self.qkv_proj(hidden_states)
        q = self.q_norm(qkv[..., : self.q_size].view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(qkv[..., self.q_size : self.q_size + self.kv_size].view(hidden_shape)).transpose(1, 2)
        v = qkv[..., self.q_size + self.kv_size :].view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rope(q, k, cos, sin)
        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            is_causal=False,
            scale=self.scaling,
            enable_gqa=(self.num_key_value_groups > 1),
        )
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1)
        return self.o_proj(attn_output), None


class _LinearPointwiseConvModule(nn.Module):
    def __init__(self, conv: nn.Module):
        super().__init__()
        self.pointwise_conv1 = _conv1d_k1_to_linear(conv.pointwise_conv1)
        self.depthwise_conv = conv.depthwise_conv
        self.norm = conv.norm
        self.activation = conv.activation
        self.pointwise_conv2 = _conv1d_k1_to_linear(conv.pointwise_conv2)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden_states = F.glu(self.pointwise_conv1(hidden_states), dim=-1)
        hidden_states = hidden_states.transpose(1, 2)
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                all_masked_rows = torch.all(~attention_mask, dim=2)
            else:
                all_masked_rows = torch.all(~(attention_mask == 0.0), dim=2)
            hidden_states = hidden_states.masked_fill(all_masked_rows, 0.0)
        hidden_states = self.activation(self.norm(self.depthwise_conv(hidden_states)))
        hidden_states = hidden_states.transpose(1, 2)
        return self.pointwise_conv2(hidden_states)


def _conv1d_k1_to_linear(conv: nn.Conv1d) -> nn.Linear:
    lin = nn.Linear(
        conv.in_channels,
        conv.out_channels,
        bias=(conv.bias is not None),
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    lin.weight.data.copy_(conv.weight.detach().squeeze(-1))
    if conv.bias is not None:
        lin.bias.data.copy_(conv.bias.detach())
    return lin


def fuse_encoder_projections(model: nn.Module) -> int:
    fused = 0
    for block in model.model.encoder.layers:
        if hasattr(block, "feed_forward1") and hasattr(block.feed_forward1, "gate_proj"):
            block.feed_forward1 = _FusedEncoderFeedForward(block.feed_forward1)
            fused += 1
        if hasattr(block, "feed_forward2") and hasattr(block.feed_forward2, "gate_proj"):
            block.feed_forward2 = _FusedEncoderFeedForward(block.feed_forward2)
            fused += 1
        if hasattr(block, "self_attn") and hasattr(block.self_attn, "q_proj"):
            block.self_attn = _FusedEncoderAttention(block.self_attn)
            fused += 1
    return fused


def convert_encoder_pointwise_convs(model: nn.Module) -> int:
    converted = 0
    for block in model.model.encoder.layers:
        conv = getattr(block, "conv", None)
        if (
            conv is not None
            and isinstance(getattr(conv, "pointwise_conv1", None), nn.Conv1d)
            and conv.pointwise_conv1.kernel_size == (1,)
            and isinstance(getattr(conv, "pointwise_conv2", None), nn.Conv1d)
            and conv.pointwise_conv2.kernel_size == (1,)
        ):
            block.conv = _LinearPointwiseConvModule(conv)
            converted += 1
    return converted


def fuse_decoder_projections(model: nn.Module) -> None:
    for layer in model.model.decoder.layers:
        sa = layer.self_attn
        if hasattr(sa, "q_proj") and not hasattr(sa, "qkv_proj"):
            sa.qkv_proj = fuse_linear_triple(sa.q_proj, sa.k_proj, sa.v_proj)
            sa.q_size = sa.q_proj.out_features
            sa.kv_size = sa.k_proj.out_features
            del sa.q_proj, sa.k_proj, sa.v_proj
        ca = layer.encoder_attn
        if hasattr(ca, "k_proj") and not hasattr(ca, "kv_proj"):
            ca.kv_proj = fuse_linear_pair(ca.k_proj, ca.v_proj)
            ca.k_size = ca.k_proj.out_features
            del ca.k_proj, ca.v_proj
        mlp = layer.mlp
        if hasattr(mlp, "gate_proj") and not hasattr(mlp, "gate_up_proj"):
            mlp.gate_up_proj = fuse_linear_pair(mlp.gate_proj, mlp.up_proj)
            mlp.gate_size = mlp.gate_proj.out_features
            del mlp.gate_proj, mlp.up_proj


def _make_triton_fp8_gemv():
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_gemv_kernel(
        x_ptr, w_ptr, s_ptr, b_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(x_ptr + pid_m * stride_xm + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        scale = tl.load(s_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
        out = acc * scale
        if HAS_BIAS:
            out += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_m * stride_ym + offs_n * stride_yn, out.to(tl.bfloat16), mask=mask_n)

    @triton.jit
    def _fp8_gemv2_kernel(
        x_ptr, w_ptr, s_ptr, b_ptr, y_ptr,
        N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x0 = tl.load(x_ptr + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + stride_xm + offs_k * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc0 += tl.sum(w * x0[None, :], axis=1)
            acc1 += tl.sum(w * x1[None, :], axis=1)
        scale = tl.load(s_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
        out0 = acc0 * scale
        out1 = acc1 * scale
        if HAS_BIAS:
            b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            out0 += b
            out1 += b
        tl.store(y_ptr + offs_n * stride_yn, out0.to(tl.bfloat16), mask=mask_n)
        tl.store(y_ptr + stride_ym + offs_n * stride_yn, out1.to(tl.bfloat16), mask=mask_n)

    def run(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None):
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = x2d.shape
        N = w_fp8.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        if M == 2:
            block_n = 16
            block_k = 256 if K >= 256 else 128
            grid = (triton.cdiv(N, block_n),)
            _fp8_gemv2_kernel[grid](
                x2d, w_fp8, w_scale, bias if bias is not None else w_scale, y,
                N, K,
                x2d.stride(0), x2d.stride(1),
                w_fp8.stride(0), w_fp8.stride(1),
                y.stride(0), y.stride(1),
                HAS_BIAS=(bias is not None),
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
            return y.view(*orig_shape, N)
        block_n = 16
        block_k = 256 if K >= 256 else 128
        grid = (triton.cdiv(N, block_n), M)
        _fp8_gemv_kernel[grid](
            x2d, w_fp8, w_scale, bias if bias is not None else w_scale, y,
            M, N, K,
            x2d.stride(0), x2d.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=(bias is not None),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return y.view(*orig_shape, N)

    return run


_TRITON_FP8_GEMV = None
_TRITON_FP8_W8A16 = None
_TRITON_FP8_QUANT = None
_TRITON_KV_WRITE = None


def _make_triton_fp8_w8a16():
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_w8a16_mm_kernel(
        x_ptr, w_ptr, s_ptr, b_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(x, tl.trans(w), acc)
        scale = tl.load(s_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
        out = acc * scale[None, :]
        if HAS_BIAS:
            out += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            out.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    def run(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None):
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = x2d.shape
        N = w_fp8.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        bm = 16 if M <= 32 else 32
        bn = 64
        bk = 64
        grid = (triton.cdiv(N, bn), triton.cdiv(M, bm))
        _fp8_w8a16_mm_kernel[grid](
            x2d, w_fp8, w_scale, bias if bias is not None else w_scale, y,
            M, N, K,
            x2d.stride(0), x2d.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=(bias is not None),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=4,
            num_stages=3,
        )
        return y.view(*orig_shape, N)

    return run


def triton_fp8_w8a16_mm(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None):
    global _TRITON_FP8_W8A16
    if _TRITON_FP8_W8A16 is None:
        _TRITON_FP8_W8A16 = _make_triton_fp8_w8a16()
    return _TRITON_FP8_W8A16(x, w_fp8, w_scale, bias)


@torch.library.custom_op("stity::fp8_mm", mutates_args=())
def _fp8_mm_op(
    x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None, can_scaled_mm: bool
) -> torch.Tensor:
    M = x.numel() // x.shape[-1]
    if M <= 2:
        return triton_fp8_gemv(x, w_fp8, w_scale, bias)
    if M <= W8A16_MAX_M or not can_scaled_mm:
        return triton_fp8_w8a16_mm(x, w_fp8, w_scale, bias)
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    x_q, x_scale = triton_fp8_quant_pad16(x2d)
    out = torch._scaled_mm(
        x_q,
        w_fp8.t(),
        scale_a=x_scale,
        scale_b=w_scale.unsqueeze(0),
        out_dtype=torch.bfloat16,
        bias=bias,
        use_fast_accum=True,
    )
    return out[:M].view(*orig_shape, w_fp8.shape[0])


@_fp8_mm_op.register_fake
def _(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None, can_scaled_mm: bool):
    return torch.empty((*x.shape[:-1], w_fp8.shape[0]), device=x.device, dtype=torch.bfloat16)


def _make_triton_kv_write():
    import triton
    import triton.language as tl

    @triton.jit
    def _kv_write_kernel(
        k_src_ptr, v_src_ptr, k_dst_ptr, v_dst_ptr, pos_ptr,
        stride_sb, stride_sh,
        stride_db, stride_dh, stride_dt,
        N_KV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // N_KV
        h = pid % N_KV
        pos = tl.load(pos_ptr)
        d = tl.arange(0, HEAD_DIM)
        src_off = b * stride_sb + h * stride_sh + d
        dst_off = b * stride_db + h * stride_dh + pos * stride_dt + d
        tl.store(k_dst_ptr + dst_off, tl.load(k_src_ptr + src_off))
        tl.store(v_dst_ptr + dst_off, tl.load(v_src_ptr + src_off))

    def run(k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pos: torch.Tensor):
        kc = k.contiguous()
        vc = v.contiguous()
        bsz, n_kv, _, head_dim = kc.shape
        _kv_write_kernel[(bsz * n_kv,)](
            kc, vc, k_cache, v_cache, pos,
            kc.stride(0), kc.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            N_KV=n_kv,
            HEAD_DIM=head_dim,
            num_warps=2,
        )

    return run


@torch.library.custom_op("stity::cohere_kv_write", mutates_args=("k_cache", "v_cache"))
def _cohere_kv_write_op(
    k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pos: torch.Tensor
) -> None:
    global _TRITON_KV_WRITE
    if _TRITON_KV_WRITE is None:
        _TRITON_KV_WRITE = _make_triton_kv_write()
    _TRITON_KV_WRITE(k, v, k_cache, v_cache, pos)


@_cohere_kv_write_op.register_fake
def _(k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pos: torch.Tensor) -> None:
    return None


def triton_fp8_gemv(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None):
    global _TRITON_FP8_GEMV
    if _TRITON_FP8_GEMV is None:
        _TRITON_FP8_GEMV = _make_triton_fp8_gemv()
    return _TRITON_FP8_GEMV(x, w_fp8, w_scale, bias)


@torch.library.custom_op("stity::fp8_gemv", mutates_args=())
def _fp8_gemv_op(
    x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return triton_fp8_gemv(x, w_fp8, w_scale, bias)


@_fp8_gemv_op.register_fake
def _(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None):
    return torch.empty((*x.shape[:-1], w_fp8.shape[0]), device=x.device, dtype=torch.bfloat16)


def _make_triton_fp8_quant_pad16():
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_rowwise_quant_kernel(
        x_ptr, xq_ptr, xs_ptr,
        M, K,
        stride_xm, stride_xk,
        stride_qm, stride_qk,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            tl.store(xs_ptr + row, 1.0)
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                tl.store(
                    xq_ptr + row * stride_qm + offs * stride_qk,
                    tl.zeros((BLOCK_K,), dtype=tl.float32).to(tl.float8e4nv),
                    mask=mask,
                )
            return
        if K <= BLOCK_K:
            offs = tl.arange(0, BLOCK_K)
            mask = offs < K
            vals = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(vals), axis=0)
            scale = tl.maximum(amax, 1e-8) / 448.0
            tl.store(xs_ptr + row, scale)
            q = (vals * (1.0 / scale)).to(tl.float8e4nv)
            tl.store(xq_ptr + row * stride_qm + offs * stride_qk, q, mask=mask)
            return
        amax = 0.0
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            vals = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))
        scale = tl.maximum(amax, 1e-8) / 448.0
        tl.store(xs_ptr + row, scale)
        inv_scale = 1.0 / scale
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            vals = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
            q = (vals * inv_scale).to(tl.float8e4nv)
            tl.store(xq_ptr + row * stride_qm + offs * stride_qk, q, mask=mask)

    def run(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        M, K = x2d.shape
        M_pad = ((M + 15) // 16) * 16
        x_q = torch.empty((M_pad, K), device=x2d.device, dtype=torch.float8_e4m3fn)
        x_scale = torch.empty((M_pad, 1), device=x2d.device, dtype=torch.float32)
        block_k = 2048 if K > 2048 else triton.next_power_of_2(max(K, 16))
        _fp8_rowwise_quant_kernel[(M_pad,)](
            x2d, x_q, x_scale,
            M, K,
            x2d.stride(0), x2d.stride(1),
            x_q.stride(0), x_q.stride(1),
            BLOCK_K=block_k,
            num_warps=4 if block_k <= 1024 else 8,
        )
        return x_q, x_scale

    return run


def triton_fp8_quant_pad16(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _TRITON_FP8_QUANT
    if _TRITON_FP8_QUANT is None:
        _TRITON_FP8_QUANT = _make_triton_fp8_quant_pad16()
    return _TRITON_FP8_QUANT(x2d)


@torch.library.custom_op("stity::fp8_quant_pad16", mutates_args=())
def _fp8_quant_pad16_op(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return triton_fp8_quant_pad16(x2d)


@_fp8_quant_pad16_op.register_fake
def _(x2d: torch.Tensor):
    M, K = x2d.shape
    M_pad = ((M + 15) // 16) * 16
    return (
        torch.empty((M_pad, K), device=x2d.device, dtype=torch.float8_e4m3fn),
        torch.empty((M_pad, 1), device=x2d.device, dtype=torch.float32),
    )


def _has_fp8_tensor_cores() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


def token_margin(logprob: float, best: float, second: float) -> float:
    """How far a word piece leads the strongest other one; negative when it was not the favourite."""
    return best - second if logprob >= best - 1e-3 else logprob - best


def spec_accept_len(
    d_toks: list[int],
    t1_i: list[int],
    t2_i: list[int],
    t1_v: list[float],
    t2_v: list[float],
    lp2_non_eos: list[float],
    eos_id: int,
    safety_margin: float,
) -> int:
    a = 0
    for cand_a in range(1, len(d_toks) + 1):
        j = cand_a - 1
        if t1_i[j] != d_toks[j] or t1_i[j] == eos_id or t2_i[j] == eos_id:
            break
        cum_surp = max(0.0, -lp2_non_eos[cand_a])
        ok = True
        for u in range(cand_a - 1, -1, -1):
            if (t1_v[u] - t2_v[u]) <= cum_surp + safety_margin:
                ok = False
                break
            cum_surp += -t1_v[u]
        if ok:
            a = cand_a
    return a


def spec_instant_eos_ok(
    a: int,
    d_len: int,
    t1_i: list[int],
    t1_v: list[float],
    t2_v: list[float],
    lp2_non_eos_a: float,
    eos_id: int,
    max_new: int,
    safety_margin: float,
) -> bool:
    if a != d_len or t1_i[a] != eos_id or (t1_v[a] - t2_v[a]) <= safety_margin:
        return False
    norm_score = sum(t1_v[: a + 1]) / (a + 1)
    prefix_s = 0.0
    for u in range(a):
        if (prefix_s + t2_v[u]) / max_new >= norm_score:
            return False
        prefix_s += t1_v[u]
    return (prefix_s + lp2_non_eos_a) / max_new < norm_score


class FP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear, always_gemv: bool = False):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.always_gemv = always_gemv
        self.can_scaled_mm = (
            _has_fp8_tensor_cores()
            and (self.in_features % 16 == 0)
            and (self.out_features % 16 == 0)
        )
        self.use_scaled_mm = (not always_gemv) and self.can_scaled_mm
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1).clamp(min=1e-8) / FP8_MAX
        w_q = (w / scale.unsqueeze(1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_fp8", w_q)
        self.register_buffer("w_scale", scale.to(torch.float32).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.always_gemv:
            return _fp8_gemv_op(x, self.w_fp8, self.w_scale, self.bias)
        return _fp8_mm_op(x, self.w_fp8, self.w_scale, self.bias, self.can_scaled_mm)

    def forward_prefill(self, x: torch.Tensor) -> torch.Tensor:
        return _fp8_mm_op(x, self.w_fp8, self.w_scale, self.bias, self.can_scaled_mm)

    def forward_scaled_mm(self, x: torch.Tensor) -> torch.Tensor:
        if not self.can_scaled_mm:
            return _fp8_gemv_op(x, self.w_fp8, self.w_scale, self.bias)
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        x_q, x_scale = _fp8_quant_pad16_op(x2d)
        out = torch._scaled_mm(
            x_q,
            self.w_fp8.t(),
            scale_a=x_scale,
            scale_b=self.w_scale.unsqueeze(0),
            out_dtype=torch.bfloat16,
            bias=self.bias,
            use_fast_accum=True,
        )
        return out[:M].view(*orig_shape, self.out_features)


def quantize_model_fp8(model: nn.Module, skip_prefixes=FP8_SKIP) -> int:
    replaced = 0
    for name, module in list(model.named_modules()):
        if any(name.startswith(p) for p in skip_prefixes):
            continue
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if any(full.startswith(p) for p in skip_prefixes):
                continue
            if isinstance(child, nn.Linear) and child.in_features >= 256 and child.out_features >= 256:
                always_gemv = full.startswith("model.decoder") and not full.endswith(".kv_proj")
                setattr(module, child_name, FP8Linear(child, always_gemv=always_gemv))
                replaced += 1
    return replaced


class FastCohereEngine:
    def __init__(
        self,
        model,
        *,
        max_dec_len: int = 512,
        compile_encoder: bool = True,
        compile_prefill: bool = False,
        use_graphs: bool = True,
    ):
        self.model = model
        self.dec = model.model.decoder
        self.proj = model.model.multi_modal_projector
        self.lm_head = model.proj_out
        self.layers = list(self.dec.layers)
        self.n_layers = len(self.layers)
        cfg = self.dec.config
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.max_dec_len = max_dec_len
        self.device = next(model.parameters()).device
        self.dtype = torch.bfloat16
        self.eos = model.config.eos_token_id
        self.use_graphs = use_graphs

        pos = torch.arange(max_dec_len, device=self.device).unsqueeze(0)
        dummy = torch.empty((1, max_dec_len, cfg.hidden_size), device=self.device, dtype=self.dtype)
        cos, sin = self.dec.rotary_emb(dummy, pos)
        self.cos_table = cos[0].contiguous()
        self.sin_table = sin[0].contiguous()
        self.pos_arange = torch.arange(max_dec_len, device=self.device)

        self.self_k = torch.zeros(
            (self.n_layers, 2, self.n_kv, max_dec_len, self.head_dim),
            device=self.device, dtype=self.dtype,
        )
        self.self_v = torch.zeros_like(self.self_k)
        self._swap_k = torch.empty((self.n_layers, self.n_kv, max_dec_len, self.head_dim), device=self.device, dtype=self.dtype)
        self._swap_v = torch.empty_like(self._swap_k)
        self.last_lang_logits: torch.Tensor | None = None
        self._g_step_i64 = torch.zeros((3,), device=self.device, dtype=torch.long)
        self._cpu_step_i64 = torch.zeros((3,), dtype=torch.long, pin_memory=(self.device.type == "cuda"))
        self.g_tok = {
            1: torch.zeros((1, 1), device=self.device, dtype=torch.long),
            2: self._g_step_i64[:2].view(2, 1),
        }
        self.g_pos = self._g_step_i64[2:3]
        self.g_logits = {b: torch.zeros((b, cfg.vocab_size), device=self.device, dtype=self.dtype) for b in (1, 2)}
        self.g_scores = torch.zeros((2, 1), device=self.device, dtype=torch.float32)
        self._cpu_scores = torch.zeros((2, 1), dtype=torch.float32, pin_memory=(self.device.type == "cuda"))
        self.g_beam2_packed = torch.zeros((12,), device=self.device, dtype=torch.float32)

        self.g_ck_pool = torch.zeros(
            (self.n_layers, 1, self.n_heads, max(ENC_BUCKETS), self.head_dim),
            device=self.device, dtype=self.dtype,
        )
        self.g_cv_pool = torch.zeros_like(self.g_ck_pool)
        self.g_ck: dict[tuple[int, int], torch.Tensor] = {}
        self.g_cv: dict[tuple[int, int], torch.Tensor] = {}
        self.g_cmask: dict[int, torch.Tensor] = {}
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._graph_pool = torch.cuda.graph_pool_handle() if (use_graphs and self.device.type == "cuda") else None
        self.g_lang_tok = torch.zeros((1, 5), device=self.device, dtype=torch.long)
        self.g_lang_cmask = torch.ones((1, 1, 1, LANG_BUCKET), device=self.device, dtype=torch.bool)
        self.g_lang_lp = torch.zeros((cfg.vocab_size,), device=self.device, dtype=torch.float32)
        self._lang_pos_arange = torch.arange(LANG_BUCKET, device=self.device)
        self._lang_head_cached: list[int] | None = None
        self._lang_graph: torch.cuda.CUDAGraph | None = None
        self._lang_ck: torch.Tensor | None = None
        self._lang_cv: torch.Tensor | None = None
        self._fbank_mel: torch.Tensor | None = None
        self._fbank_win: torch.Tensor | None = None
        self._fbank_cfg: tuple[int, int, int, float] | None = None
        self.last_fbank_std: float = FLAT_SIGNAL_MEL_STD

        self._step_compiled = torch.compile(self._step_body, mode="default", fullgraph=True) if use_graphs else self._step_body
        self._lang_compiled = self._lang_body
        self.enc = model.model.encoder
        self._enc_blocks_fn = torch.compile(self._run_encoder_blocks, dynamic=True) if compile_encoder else self._run_encoder_blocks
        self._prefill_fn = torch.compile(self._prefill_core, dynamic=True) if compile_prefill else self._prefill_core
        self.compile_prefill = compile_prefill
        self.align_layer = model.config.alignment_head_config.word_timestamp_layer + 1

    def _run_encoder_blocks(self, hidden_states, cos, sin):
        align_out = None
        for idx, layer in enumerate(self.enc.layers):
            hidden_states = layer(
                hidden_states,
                attention_mask=None,
                conv_mask=None,
                position_embeddings=(cos, sin),
            )
            if idx + 1 == self.align_layer:
                align_out = hidden_states
        enc_hidden = self.enc.out_norm(hidden_states)
        enc_proj = self.proj(enc_hidden)
        bsz, src_len, _ = enc_proj.shape
        ck_list, cv_list = [], []
        for layer in self.layers:
            ca = layer.encoder_attn
            kv = ca.kv_proj(enc_proj)
            ck_list.append(ca.k_norm(kv[..., : ca.k_size].view(bsz, src_len, self.n_heads, self.head_dim)).transpose(1, 2))
            cv_list.append(kv[..., ca.k_size :].view(bsz, src_len, self.n_heads, self.head_dim).transpose(1, 2))
        return torch.stack(ck_list, dim=0), torch.stack(cv_list, dim=0), align_out

    def _step_body(self, tok_ids, pos_idx, ck_buf, cv_buf, cmask):
        bsz = tok_ids.shape[0]
        self_mask = (self.pos_arange <= pos_idx).view(1, 1, 1, self.max_dec_len)
        h = self.dec.embed_tokens(tok_ids)
        cos = self.cos_table.index_select(0, pos_idx).unsqueeze(0)
        sin = self.sin_table.index_select(0, pos_idx).unsqueeze(0)
        for idx, layer in enumerate(self.layers):
            residual = h
            x = layer.input_layernorm(h)
            sa = layer.self_attn
            qkv = sa.qkv_proj(x)
            q = sa.q_norm(qkv[..., : sa.q_size].view(bsz, 1, self.n_heads, self.head_dim)).transpose(1, 2)
            k = sa.k_norm(qkv[..., sa.q_size : sa.q_size + sa.kv_size].view(bsz, 1, self.n_kv, self.head_dim)).transpose(1, 2)
            v = qkv[..., sa.q_size + sa.kv_size :].view(bsz, 1, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            torch.ops.stity.cohere_kv_write(k, v, self.self_k[idx], self.self_v[idx], pos_idx)
            attn = F.scaled_dot_product_attention(
                q, self.self_k[idx, :bsz], self.self_v[idx, :bsz],
                attn_mask=self_mask, is_causal=False, enable_gqa=True,
            )
            h = residual + sa.o_proj(attn.transpose(1, 2).reshape(bsz, 1, -1))

            residual = h
            x = layer.post_attention_layernorm(h)
            ca = layer.encoder_attn
            q = ca.q_norm(ca.q_proj(x).view(bsz, 1, self.n_heads, self.head_dim)).permute(1, 2, 0, 3)
            attn = F.scaled_dot_product_attention(q, ck_buf[idx], cv_buf[idx], attn_mask=cmask, is_causal=False)
            h = residual + ca.o_proj(attn.permute(2, 0, 1, 3).reshape(bsz, 1, -1))

            residual = h
            gu = layer.mlp.gate_up_proj(layer.final_layernorm(h))
            gs = layer.mlp.gate_size
            h = residual + layer.mlp.down_proj(F.silu(gu[..., :gs]) * gu[..., gs:])

        return self.lm_head(self.dec.norm(h))[:, 0, :]

    def _lang_body(self, tok_ids, ck_buf, cv_buf, cmask):
        bsz, seq_len = tok_ids.shape
        h = self.dec.embed_tokens(tok_ids)
        cos = self.cos_table[:seq_len].unsqueeze(0)
        sin = self.sin_table[:seq_len].unsqueeze(0)
        for idx, layer in enumerate(self.layers):
            residual = h
            x = layer.input_layernorm(h)
            sa = layer.self_attn
            qkv = sa.qkv_proj.forward_prefill(x) if isinstance(sa.qkv_proj, FP8Linear) else sa.qkv_proj(x)
            q = sa.q_norm(qkv[..., : sa.q_size].view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
            k = sa.k_norm(qkv[..., sa.q_size : sa.q_size + sa.kv_size].view(bsz, seq_len, self.n_kv, self.head_dim)).transpose(1, 2)
            v = qkv[..., sa.q_size + sa.kv_size :].view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            o_in = attn.transpose(1, 2).reshape(bsz, seq_len, -1)
            h = residual + (sa.o_proj.forward_prefill(o_in) if isinstance(sa.o_proj, FP8Linear) else sa.o_proj(o_in))

            residual = h
            x = layer.post_attention_layernorm(h)
            ca = layer.encoder_attn
            cq = ca.q_proj.forward_prefill(x) if isinstance(ca.q_proj, FP8Linear) else ca.q_proj(x)
            q = ca.q_norm(cq.view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, ck_buf[idx], cv_buf[idx], attn_mask=cmask, is_causal=False)
            co_in = attn.transpose(1, 2).reshape(bsz, seq_len, -1)
            h = residual + (ca.o_proj.forward_prefill(co_in) if isinstance(ca.o_proj, FP8Linear) else ca.o_proj(co_in))

            residual = h
            mx = layer.final_layernorm(h)
            gu = layer.mlp.gate_up_proj.forward_prefill(mx) if isinstance(layer.mlp.gate_up_proj, FP8Linear) else layer.mlp.gate_up_proj(mx)
            gs = layer.mlp.gate_size
            md_in = F.silu(gu[..., :gs]) * gu[..., gs:]
            h = residual + (layer.mlp.down_proj.forward_prefill(md_in) if isinstance(layer.mlp.down_proj, FP8Linear) else layer.mlp.down_proj(md_in))
        logits = self.lm_head(self.dec.norm(h)[:, -1:, :])[0, 0]
        return F.log_softmax(logits.float(), dim=-1)

    @torch.no_grad()
    def _ensure_lang_graph(self):
        if self._lang_graph is not None:
            return
        numel = self.n_layers * self.n_heads * LANG_BUCKET * self.head_dim
        ck = self.g_ck_pool.view(-1)[:numel].view(self.n_layers, 1, self.n_heads, LANG_BUCKET, self.head_dim)
        cv = self.g_cv_pool.view(-1)[:numel].view(self.n_layers, 1, self.n_heads, LANG_BUCKET, self.head_dim)
        self._lang_ck = ck
        self._lang_cv = cv
        self.g_lang_cmask.fill_(True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.g_lang_lp.copy_(self._lang_compiled(self.g_lang_tok, ck, cv, self.g_lang_cmask))
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool):
            self.g_lang_lp.copy_(self._lang_compiled(self.g_lang_tok, ck, cv, self.g_lang_cmask))
        self._lang_graph = g
        torch.cuda.synchronize()

    @torch.no_grad()
    def _ensure_graph(self, num_beams: int, bucket: int):
        key = (num_beams, bucket)
        if key in self.graphs:
            return
        if bucket not in self.g_cmask:
            self.g_cmask[bucket] = torch.ones((1, 1, 1, bucket), device=self.device, dtype=torch.bool)
        numel = self.n_layers * self.n_heads * bucket * self.head_dim
        ck = self.g_ck_pool.view(-1)[:numel].view(self.n_layers, 1, self.n_heads, bucket, self.head_dim)
        cv = self.g_cv_pool.view(-1)[:numel].view(self.n_layers, 1, self.n_heads, bucket, self.head_dim)
        cm = self.g_cmask[bucket]
        self.g_ck[key] = ck
        self.g_cv[key] = cv
        self.g_pos.fill_(7)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                out = self._step_compiled(self.g_tok[num_beams], self.g_pos, ck, cv, cm)
                if num_beams == 2:
                    lps = F.log_softmax(out.float(), dim=-1)
                    top2_b = torch.topk(lps, 2, dim=-1).values
                    cand_vals, cand_flat = torch.topk((self.g_scores + lps).view(-1), 4)
                    self.g_beam2_packed.copy_(torch.cat([cand_vals, cand_flat.float(), top2_b.flatten()]))
                else:
                    self.g_logits[1].copy_(out)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool):
            out = self._step_compiled(self.g_tok[num_beams], self.g_pos, ck, cv, cm)
            if num_beams == 2:
                lps = F.log_softmax(out.float(), dim=-1)
                top2_b = torch.topk(lps, 2, dim=-1).values
                cand_vals, cand_flat = torch.topk((self.g_scores + lps).view(-1), 4)
                self.g_beam2_packed.copy_(torch.cat([cand_vals, cand_flat.float(), top2_b.flatten()]))
            else:
                self.g_logits[1].copy_(out)
        self.graphs[key] = g
        torch.cuda.synchronize()

    def init_fbank(self, feature_extractor) -> None:
        self._fbank_mel = feature_extractor.mel_filters.to(device=self.device, dtype=torch.float32).contiguous()
        self._fbank_win = torch.hann_window(feature_extractor.win_length, periodic=False, device=self.device)
        self._fbank_cfg = (
            int(feature_extractor.n_fft),
            int(feature_extractor.hop_length),
            int(feature_extractor.win_length),
            float(feature_extractor.preemphasis or 0.0),
        )

    @torch.no_grad()
    def extract_features(self, audio: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        n_fft, hop_length, win_length, preemphasis = self._fbank_cfg
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(self.device, non_blocking=True)
        n = x.shape[0]
        if preemphasis:
            y = x.clone()
            y[1:].sub_(x[:-1], alpha=preemphasis)
        else:
            y = x
        stft = torch.stft(
            y, n_fft, hop_length=hop_length, win_length=win_length,
            window=self._fbank_win, return_complex=True, pad_mode="constant",
        )
        spec = stft.real.square().add_(stft.imag.square())
        total_frames = spec.shape[1]
        n_valid = (n + n_fft // 2 * 2 - n_fft) // hop_length
        mel = torch.mm(self._fbank_mel, spec[:, :n_valid]).add_(LOG_ZERO_GUARD_VALUE).log_().transpose(0, 1)
        mean = mel.mean(dim=0, keepdim=True)
        std = mel.std(dim=0, unbiased=True, keepdim=True) if n_valid > 1 else torch.zeros_like(mean)
        self.last_fbank_std = float(std.mean().item()) if n_valid > 1 else 0.0
        mel = (mel - mean) / (std + FBANK_EPSILON)
        out = torch.zeros((1, total_frames, mel.shape[1]), device=self.device, dtype=self.dtype)
        out[0, :n_valid] = mel.to(self.dtype)
        mask = torch.zeros((1, total_frames), device=self.device, dtype=torch.bool)
        mask[0, :n_valid] = True
        return out, mask

    @torch.no_grad()
    def encode(self, features: torch.Tensor, mask: torch.Tensor, want_alignment: bool):
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

        features = features.contiguous()
        mask = mask.bool().contiguous()
        hidden_states = self.enc.subsampler(features, mask)
        t_enc = hidden_states.shape[1]
        pos_ids = torch.arange(t_enc, device=hidden_states.device)[None]
        cos, sin = self.enc.rotary_emb(hidden_states, pos_ids)
        enc_ck, enc_cv, align_hidden = self._enc_blocks_fn(hidden_states, cos, sin)
        alignment = None
        if want_alignment:
            head = self.model.alignment_head.word_timestamp_head[str(self.model.config.alignment_head_config.word_timestamp_layer)]
            alignment = CohereAsrV2AlignmentLogits(word_timestamp_logits=head(align_hidden.to(head.weight.dtype)))
        return t_enc, enc_ck, enc_cv, alignment

    def _prefill_core(self, input_ids: torch.Tensor, ck_stack: torch.Tensor, cv_stack: torch.Tensor):
        bsz, seq_len = input_ids.shape
        h = self.dec.embed_tokens(input_ids)
        cos = self.cos_table[:seq_len].unsqueeze(0)
        sin = self.sin_table[:seq_len].unsqueeze(0)
        ks, vs = [], []
        for idx, layer in enumerate(self.layers):
            residual = h
            x = layer.input_layernorm(h)
            sa = layer.self_attn
            qkv = sa.qkv_proj.forward_prefill(x) if isinstance(sa.qkv_proj, FP8Linear) else sa.qkv_proj(x)
            q = sa.q_norm(qkv[..., : sa.q_size].view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
            k = sa.k_norm(qkv[..., sa.q_size : sa.q_size + sa.kv_size].view(bsz, seq_len, self.n_kv, self.head_dim)).transpose(1, 2)
            v = qkv[..., sa.q_size + sa.kv_size :].view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            ks.append(k)
            vs.append(v)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=(seq_len > 1), enable_gqa=True)
            o_in = attn.transpose(1, 2).reshape(bsz, seq_len, -1)
            h = residual + (sa.o_proj.forward_prefill(o_in) if isinstance(sa.o_proj, FP8Linear) else sa.o_proj(o_in))

            residual = h
            x = layer.post_attention_layernorm(h)
            ca = layer.encoder_attn
            cq = ca.q_proj.forward_prefill(x) if isinstance(ca.q_proj, FP8Linear) else ca.q_proj(x)
            q = ca.q_norm(cq.view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, ck_stack[idx], cv_stack[idx], is_causal=False)
            co_in = attn.transpose(1, 2).reshape(bsz, seq_len, -1)
            h = residual + (ca.o_proj.forward_prefill(co_in) if isinstance(ca.o_proj, FP8Linear) else ca.o_proj(co_in))

            residual = h
            mx = layer.final_layernorm(h)
            gu = layer.mlp.gate_up_proj.forward_prefill(mx) if isinstance(layer.mlp.gate_up_proj, FP8Linear) else layer.mlp.gate_up_proj(mx)
            gs = layer.mlp.gate_size
            md_in = F.silu(gu[..., :gs]) * gu[..., gs:]
            h = residual + (layer.mlp.down_proj.forward_prefill(md_in) if isinstance(layer.mlp.down_proj, FP8Linear) else layer.mlp.down_proj(md_in))
        return self.dec.norm(h), torch.stack(ks, dim=0), torch.stack(vs, dim=0)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        ck_list,
        cv_list,
        *,
        write_cache: bool,
        cross_slice: int | None = None,
        tail_n: int = 1,
        lang_pos: int | None = None,
    ) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        if isinstance(ck_list, torch.Tensor):
            ck_stack = ck_list if cross_slice is None else ck_list[:, :, :, -cross_slice:, :]
            cv_stack = cv_list if cross_slice is None else cv_list[:, :, :, -cross_slice:, :]
        else:
            ck_stack = torch.stack([c if cross_slice is None else c[:, :, -cross_slice:, :] for c in ck_list], dim=0)
            cv_stack = torch.stack([c if cross_slice is None else c[:, :, -cross_slice:, :] for c in cv_list], dim=0)
        norm_h, ks, vs = self._prefill_fn(input_ids, ck_stack, cv_stack)
        if write_cache:
            bsz = input_ids.shape[0]
            self.self_k[:, :bsz, :, :seq_len, :].copy_(ks)
            self.self_v[:, :bsz, :, :seq_len, :].copy_(vs)
        if lang_pos is not None and 0 <= lang_pos < seq_len:
            self.last_lang_logits = self.lm_head(norm_h[:, lang_pos : lang_pos + 1, :])[0, 0]
        else:
            self.last_lang_logits = None
        return self.lm_head(norm_h[:, seq_len - tail_n :, :])

    @torch.no_grad()
    def language_logprobs(self, ck_list, cv_list, head_ids: list[int], lang_ids: dict[str, int], cross_slice: int | None = None) -> dict[str, float]:
        t_enc = ck_list.shape[3] if isinstance(ck_list, torch.Tensor) else ck_list[0].shape[2]
        t_src = t_enc if cross_slice is None else min(t_enc, cross_slice)
        langs_list = list(lang_ids.keys())
        tids = [lang_ids[k] for k in langs_list]
        if self.use_graphs and len(head_ids) == 5 and t_src <= LANG_BUCKET:
            self._ensure_lang_graph()
            if self._lang_head_cached != head_ids:
                self.g_lang_tok.copy_(torch.tensor([head_ids], device=self.device, dtype=torch.long))
                self._lang_head_cached = list(head_ids)
            if isinstance(ck_list, torch.Tensor):
                self._lang_ck[:, :, :, :t_src, :].copy_(ck_list[:, :, :, -t_src:, :])
                self._lang_cv[:, :, :, :t_src, :].copy_(cv_list[:, :, :, -t_src:, :])
            else:
                for idx in range(self.n_layers):
                    self._lang_ck[idx, :, :, :t_src, :].copy_(ck_list[idx][:, :, -t_src:, :])
                    self._lang_cv[idx, :, :, :t_src, :].copy_(cv_list[idx][:, :, -t_src:, :])
            self.g_lang_cmask.copy_((self._lang_pos_arange < t_src).view(1, 1, 1, LANG_BUCKET))
            self._lang_graph.replay()
            vals = self.g_lang_lp[tids].tolist()
            return dict(zip(langs_list, vals))
        inp = torch.tensor([head_ids], device=self.device, dtype=torch.long)
        lp = F.log_softmax(self.prefill(inp, ck_list, cv_list, write_cache=False, cross_slice=cross_slice)[0, 0].float(), dim=-1)
        vals = lp[tids].tolist()
        return dict(zip(langs_list, vals))

    def _bucket(self, t_enc: int) -> int | None:
        for b in ENC_BUCKETS:
            if t_enc <= b:
                return b
        return None

    def _prep_cross_kv(self, num_beams: int, t_enc: int, bucket: int | None, ck_list, cv_list):
        if self.use_graphs and bucket is not None:
            self._ensure_graph(num_beams, bucket)
            ck_buf, cv_buf, cmask = self.g_ck[(num_beams, bucket)], self.g_cv[(num_beams, bucket)], self.g_cmask[bucket]
            if isinstance(ck_list, torch.Tensor):
                ck_buf[:, :, :, :t_enc, :].copy_(ck_list)
                cv_buf[:, :, :, :t_enc, :].copy_(cv_list)
            else:
                for idx in range(self.n_layers):
                    ck_buf[idx, :, :, :t_enc, :].copy_(ck_list[idx])
                    cv_buf[idx, :, :, :t_enc, :].copy_(cv_list[idx])
            cmask.copy_((torch.arange(bucket, device=self.device) < t_enc).view(1, 1, 1, bucket))
            return ck_buf, cv_buf, cmask
        if isinstance(ck_list, torch.Tensor):
            ck_buf, cv_buf = ck_list, cv_list
        else:
            ck_buf, cv_buf = torch.stack(list(ck_list)), torch.stack(list(cv_list))
        return ck_buf, cv_buf, torch.ones((1, 1, 1, t_enc), device=self.device, dtype=torch.bool)

    def _run_step1(self, bucket: int | None, ck_buf, cv_buf, cmask) -> torch.Tensor:
        if self.use_graphs and bucket is not None:
            self.graphs[(1, bucket)].replay()
            return self.g_logits[1]
        return self._step_body(self.g_tok[1], self.g_pos, ck_buf, cv_buf, cmask)

    def _run_step2_packed(self, bucket: int | None, ck_buf, cv_buf, cmask) -> list[float]:
        if self.use_graphs and bucket is not None:
            self.graphs[(2, bucket)].replay()
            return self.g_beam2_packed.tolist()
        out = self._step_body(self.g_tok[2], self.g_pos, ck_buf, cv_buf, cmask)
        lps = F.log_softmax(out.float(), dim=-1)
        top2_b = torch.topk(lps, 2, dim=-1).values
        cand_vals, cand_flat = torch.topk((self.g_scores + lps).view(-1), 4)
        return torch.cat([cand_vals, cand_flat.float(), top2_b.flatten()]).tolist()

    @torch.no_grad()
    def decode(
        self,
        prefix: list[int],
        ck_list,
        cv_list,
        max_new_tokens: int,
        num_beams: int = 2,
        draft: list[int] | None = None,
        spec_margin: float = 0.5,
        lang_pos: int | None = None,
    ):
        pref_len = len(prefix)
        max_new = min(max_new_tokens, self.max_dec_len - pref_len - 1)
        if max_new <= 0:
            return [], [], [], []
        t_enc = ck_list.shape[3] if isinstance(ck_list, torch.Tensor) else ck_list[0].shape[2]
        bucket = self._bucket(t_enc)

        if num_beams == 1:
            inp = torch.tensor([prefix], device=self.device, dtype=torch.long)
            lp = F.log_softmax(self.prefill(inp, ck_list, cv_list, write_cache=True, lang_pos=lang_pos)[0, 0].float(), dim=-1)
            top2 = torch.topk(lp, 2)
            tok = int(top2.indices[0])
            gen_ids = [tok]
            gen_lps = [float(top2.values[0])]
            gen_margins = [float(top2.values[0] - top2.values[1])]
            if tok == self.eos or max_new <= 1:
                return gen_ids, gen_lps, gen_margins, []
            ck_buf, cv_buf, cmask = self._prep_cross_kv(1, t_enc, bucket, ck_list, cv_list)
            for step in range(1, max_new):
                if tok == self.eos:
                    break
                p = pref_len + step - 1
                self.g_tok[1][0, 0] = tok
                self.g_pos[0] = p
                lps = F.log_softmax(self._run_step1(bucket, ck_buf, cv_buf, cmask)[0].float(), dim=-1)
                top2 = torch.topk(lps, 2)
                tok = int(top2.indices[0])
                gen_ids.append(tok)
                gen_lps.append(float(top2.values[0]))
                gen_margins.append(float(top2.values[0] - top2.values[1]))
            return gen_ids, gen_lps, gen_margins, []

        d_toks = [t for t in (draft or ()) if t != self.eos][: max(0, max_new - 1)]
        if d_toks:
            full_in = prefix + d_toks
            inp = torch.tensor([full_in], device=self.device, dtype=torch.long)
            lps_all = F.log_softmax(
                self.prefill(inp, ck_list, cv_list, write_cache=True, tail_n=len(d_toks) + 1, lang_pos=lang_pos)[0].float(),
                dim=-1,
            )
            top3_v, top3_i = torch.topk(lps_all, 3, dim=-1)
            t1_v = top3_v[:, 0].tolist()
            t2_v = top3_v[:, 1].tolist()
            t3_v = top3_v[:, 2].tolist()
            t1_i = top3_i[:, 0].tolist()
            t2_i = top3_i[:, 1].tolist()
            lp2_non_eos = [
                (v3 if i2 == self.eos else v2) if i1 != self.eos else v2
                for i1, i2, v2, v3 in zip(t1_i, t2_i, t2_v, t3_v)
            ]
            all_match = all(
                t1_i[j] == d_toks[j] and t1_i[j] != self.eos and t2_i[j] != self.eos
                for j in range(len(d_toks))
            )
            if all_match and spec_instant_eos_ok(
                len(d_toks), len(d_toks), t1_i, t1_v, t2_v, lp2_non_eos[len(d_toks)], self.eos, max_new, spec_margin
            ):
                seq = d_toks + [self.eos]
                lps_out = t1_v[: len(d_toks) + 1]
                m_out = [x - y for x, y in zip(t1_v[: len(d_toks) + 1], t2_v[: len(d_toks) + 1])]
                return seq, lps_out, m_out, []
            a = spec_accept_len(d_toks, t1_i, t2_i, t1_v, t2_v, lp2_non_eos, self.eos, spec_margin)
            base_seq = d_toks[:a]
            base_lps = t1_v[:a]
            base_m = [x - y for x, y in zip(t1_v[:a], t2_v[:a])]
            base_score = sum(base_lps)
            lp = lps_all[a]
        else:
            inp = torch.tensor([prefix], device=self.device, dtype=torch.long)
            lp = F.log_softmax(self.prefill(inp, ck_list, cv_list, write_cache=True, lang_pos=lang_pos)[0, 0].float(), dim=-1)
            a, base_seq, base_lps, base_m, base_score = 0, [], [], [], 0.0

        vocab = lp.shape[0]
        top_vals, top_idx = torch.topk(lp, 4)
        vals0, idx0 = top_vals.tolist(), top_idx.tolist()

        finished, active_scores, active_seqs, active_lps, active_margins = [], [], [], [], []
        for rank, (v, tid) in enumerate(zip(vals0, idx0)):
            sc = base_score + v
            seq = base_seq + [tid]
            tlp = base_lps + [v]
            tmg = base_m + [token_margin(v, vals0[0], vals0[1])]
            if tid == self.eos:
                if rank < 2:
                    finished.append((sc / len(seq), seq, tlp, tmg))
            elif len(active_seqs) < 2:
                active_scores.append(sc)
                active_seqs.append(seq)
                active_lps.append(tlp)
                active_margins.append(tmg)
        if len(finished) >= 2 or not active_seqs:
            finished.sort(key=lambda x: -x[0])
            b2 = [] if a > 0 else (finished[1][1] if len(finished) > 1 else [])
            return finished[0][1], finished[0][2], finished[0][3], b2

        kv_len = pref_len + a
        self.self_k[:, 1, :, :kv_len, :].copy_(self.self_k[:, 0, :, :kv_len, :])
        self.self_v[:, 1, :, :kv_len, :].copy_(self.self_v[:, 0, :, :kv_len, :])
        ck_buf, cv_buf, cmask = self._prep_cross_kv(2, t_enc, bucket, ck_list, cv_list)
        non_blocking = self.device.type == "cuda"

        for step in range(a + 1, max_new):
            p = pref_len + step - 1
            self._cpu_step_i64[0] = active_seqs[0][-1]
            self._cpu_step_i64[1] = active_seqs[1][-1]
            self._cpu_step_i64[2] = p
            self._g_step_i64.copy_(self._cpu_step_i64, non_blocking=non_blocking)
            self._cpu_scores[0, 0] = active_scores[0]
            self._cpu_scores[1, 0] = active_scores[1]
            self.g_scores.copy_(self._cpu_scores, non_blocking=non_blocking)

            packed = self._run_step2_packed(bucket, ck_buf, cv_buf, cmask)
            c_vals, c_flat = packed[:4], [int(x) for x in packed[4:8]]
            best_two = packed[8:10], packed[10:12]

            new_scores, new_seqs, new_lps, new_margins, src_beams = [], [], [], [], []
            for rank, (score, flat_idx) in enumerate(zip(c_vals, c_flat)):
                bi, tid = flat_idx // vocab, flat_idx % vocab
                tok_lp = score - active_scores[bi]
                seq = active_seqs[bi] + [tid]
                tlp = active_lps[bi] + [tok_lp]
                tmg = active_margins[bi] + [token_margin(tok_lp, *best_two[bi])]
                if tid == self.eos:
                    if rank < 2:
                        finished.append((score / len(seq), seq, tlp, tmg))
                elif len(new_seqs) < 2:
                    new_scores.append(score)
                    new_seqs.append(seq)
                    new_lps.append(tlp)
                    new_margins.append(tmg)
                    src_beams.append(bi)

            if len(finished) >= 2:
                finished.sort(key=lambda x: -x[0])
                if finished[1][0] >= ((max(new_scores) / (step + 1)) if new_scores else -1e9):
                    break
            if not new_seqs:
                break
            if src_beams == [1, 0]:
                self._swap_k[:, :, : p + 1, :].copy_(self.self_k[:, 0, :, : p + 1, :])
                self.self_k[:, 0, :, : p + 1, :].copy_(self.self_k[:, 1, :, : p + 1, :])
                self.self_k[:, 1, :, : p + 1, :].copy_(self._swap_k[:, :, : p + 1, :])
                self._swap_v[:, :, : p + 1, :].copy_(self.self_v[:, 0, :, : p + 1, :])
                self.self_v[:, 0, :, : p + 1, :].copy_(self.self_v[:, 1, :, : p + 1, :])
                self.self_v[:, 1, :, : p + 1, :].copy_(self._swap_v[:, :, : p + 1, :])
            elif src_beams == [0, 0]:
                self.self_k[:, 1, :, : p + 1, :].copy_(self.self_k[:, 0, :, : p + 1, :])
                self.self_v[:, 1, :, : p + 1, :].copy_(self.self_v[:, 0, :, : p + 1, :])
            elif src_beams == [1, 1]:
                self.self_k[:, 0, :, : p + 1, :].copy_(self.self_k[:, 1, :, : p + 1, :])
                self.self_v[:, 0, :, : p + 1, :].copy_(self.self_v[:, 1, :, : p + 1, :])
            active_scores, active_seqs, active_lps, active_margins = new_scores, new_seqs, new_lps, new_margins

        if not finished:
            b2 = [] if a > 0 else (active_seqs[1] if len(active_seqs) > 1 else [])
            return active_seqs[0], active_lps[0], active_margins[0], b2
        finished.sort(key=lambda x: -x[0])
        b2 = [] if a > 0 else (finished[1][1] if len(finished) > 1 else [])
        return finished[0][1], finished[0][2], finished[0][3], b2

    @torch.no_grad()
    def warmup(self, num_beams: int = 2) -> None:
        if not self.device.type == "cuda":
            return
        n_mels = self.model.config.encoder_config.num_mel_bins
        for n_frames in (100, 600):
            feats = torch.zeros((1, n_frames, n_mels), device=self.device, dtype=self.dtype)
            mask = torch.ones((1, n_frames), device=self.device, dtype=torch.bool)
            self.encode(feats, mask, True)
        if self.compile_prefill:
            ck = torch.zeros((self.n_layers, 1, self.n_heads, 64, self.head_dim), device=self.device, dtype=self.dtype)
            cv = torch.zeros_like(ck)
            for sl in (6, 24):
                inp = torch.ones((1, sl), device=self.device, dtype=torch.long)
                self._prefill_fn(inp, ck, cv)
        if self.use_graphs:
            self._ensure_lang_graph()
            for bucket in WARMUP_ENC_BUCKETS:
                self._ensure_graph(num_beams, bucket)
        torch.cuda.synchronize()


def build_fast_engine(model_id: str, device: str, mode: str):
    from transformers import CohereAsrV2ForConditionalGeneration

    model = CohereAsrV2ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16).eval()
    fold_conformer_batchnorm(model)
    convert_encoder_pointwise_convs(model)
    fuse_encoder_projections(model)
    fuse_decoder_projections(model)
    if mode == "fast_fp8":
        quantize_model_fp8(model)
    model = model.to(device)
    model.generation_config.max_length = None
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    is_compiled_cuda = device.startswith("cuda") and mode in ("fast_bf16", "fast_fp8")
    engine = FastCohereEngine(
        model,
        compile_encoder=is_compiled_cuda,
        compile_prefill=is_compiled_cuda,
        use_graphs=device.startswith("cuda"),
    )
    engine.warmup(num_beams=2)
    return model, engine
