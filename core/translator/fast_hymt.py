import gc
import logging
import math
import os
import threading
import unicodedata

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("TRITON_ALLOW_FP_FUSION", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

FP8_MAX = 448.0
W8A16_MAX_M = 96
_TRITON_LOCK = threading.Lock()
_TRITON_FP8_GEMV = None
_TRITON_FP8_W8A16 = None
_TRITON_FP8_QUANT = None
_TRITON_GQA_DECODE = None
_SM89_CACHE: dict[int, bool] = {}


def has_fp8_tensor_cores(device: torch.device | str) -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _SM89_CACHE:
        major, minor = torch.cuda.get_device_capability(idx)
        _SM89_CACHE[idx] = (major, minor) >= (8, 9)
    return _SM89_CACHE[idx]


def _make_triton_fp8_gemv():
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_gemv_kernel(
        x_ptr, w_ptr, s_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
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
        tl.store(y_ptr + pid_m * stride_ym + offs_n * stride_yn, (acc * scale).to(tl.bfloat16), mask=mask_n)

    def run(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = x2d.shape
        N = w_fp8.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        block_n = 16
        block_k = 256 if K >= 256 else 128
        grid = (triton.cdiv(N, block_n), M)
        _fp8_gemv_kernel[grid](
            x2d, w_fp8, w_scale, y,
            M, N, K,
            x2d.stride(0), x2d.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return y.view(*orig_shape, N)

    return run


def triton_fp8_gemv(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    global _TRITON_FP8_GEMV
    if _TRITON_FP8_GEMV is None:
        with _TRITON_LOCK:
            if _TRITON_FP8_GEMV is None:
                _TRITON_FP8_GEMV = _make_triton_fp8_gemv()
    return _TRITON_FP8_GEMV(x, w_fp8, w_scale)


@torch.library.custom_op("stity::hymt_fp8_gemv", mutates_args=())
def _hymt_fp8_gemv_op(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    return triton_fp8_gemv(x, w_fp8, w_scale)


@_hymt_fp8_gemv_op.register_fake
def _(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor):
    return torch.empty((*x.shape[:-1], w_fp8.shape[0]), device=x.device, dtype=torch.bfloat16)


def _make_triton_gqa_decode():
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_qknorm_kv_kernel(
        qkv_ptr, cos_ptr, sin_ptr, pos_ptr, qn_ptr, kn_ptr, q_out_ptr, k_cache_ptr, v_cache_ptr,
        stride_kh, stride_kt, stride_vh, stride_vt,
        N_HEADS: tl.constexpr,
        N_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pos = tl.load(pos_ptr)
        d1 = tl.arange(0, HALF_D)
        d2 = HALF_D + d1
        head_dim = 2 * HALF_D
        cos1 = tl.load(cos_ptr + pos * head_dim + d1).to(tl.float32)
        cos2 = tl.load(cos_ptr + pos * head_dim + d2).to(tl.float32)
        sin1 = tl.load(sin_ptr + pos * head_dim + d1).to(tl.float32)
        sin2 = tl.load(sin_ptr + pos * head_dim + d2).to(tl.float32)
        if pid < N_HEADS:
            base = pid * head_dim
            x1 = tl.load(qkv_ptr + base + d1).to(tl.float32)
            x2 = tl.load(qkv_ptr + base + d2).to(tl.float32)
            r1 = x1 * cos1 - x2 * sin1
            r2 = x2 * cos2 + x1 * sin2
            inv_rms = tl.rsqrt((tl.sum(r1 * r1, axis=0) + tl.sum(r2 * r2, axis=0)) / head_dim + EPS)
            w1 = tl.load(qn_ptr + d1).to(tl.bfloat16)
            w2 = tl.load(qn_ptr + d2).to(tl.bfloat16)
            tl.store(q_out_ptr + base + d1, (r1 * inv_rms).to(tl.bfloat16) * w1)
            tl.store(q_out_ptr + base + d2, (r2 * inv_rms).to(tl.bfloat16) * w2)
        else:
            kv_h = pid - N_HEADS
            k_base = (N_HEADS + kv_h) * head_dim
            v_base = (N_HEADS + N_KV + kv_h) * head_dim
            x1 = tl.load(qkv_ptr + k_base + d1).to(tl.float32)
            x2 = tl.load(qkv_ptr + k_base + d2).to(tl.float32)
            r1 = x1 * cos1 - x2 * sin1
            r2 = x2 * cos2 + x1 * sin2
            inv_rms = tl.rsqrt((tl.sum(r1 * r1, axis=0) + tl.sum(r2 * r2, axis=0)) / head_dim + EPS)
            w1 = tl.load(kn_ptr + d1).to(tl.bfloat16)
            w2 = tl.load(kn_ptr + d2).to(tl.bfloat16)
            k_dst = k_cache_ptr + kv_h * stride_kh + pos * stride_kt
            tl.store(k_dst + d1, (r1 * inv_rms).to(tl.bfloat16) * w1)
            tl.store(k_dst + d2, (r2 * inv_rms).to(tl.bfloat16) * w2)
            v1 = tl.load(qkv_ptr + v_base + d1)
            v2 = tl.load(qkv_ptr + v_base + d2)
            v_dst = v_cache_ptr + kv_h * stride_vh + pos * stride_vt
            tl.store(v_dst + d1, v1)
            tl.store(v_dst + d2, v2)

    @triton.jit
    def _gqa_decode_attn_kernel(
        q_ptr, k_cache_ptr, v_cache_ptr, pos_ptr, out_ptr,
        stride_kh, stride_kt, stride_vh, stride_vt,
        attn_scale,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        h = tl.program_id(0)
        kv_h = h // N_REP
        seq_len = tl.load(pos_ptr) + 1
        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(q_ptr + h * HEAD_DIM + offs_d).to(tl.float32)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for t0 in range(0, seq_len, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mask_t = offs_t < seq_len
            k = tl.load(
                k_cache_ptr + kv_h * stride_kh + offs_t[:, None] * stride_kt + offs_d[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1) * attn_scale
            scores = tl.where(mask_t, scores, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.where(m_new == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.where(mask_t, tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(
                v_cache_ptr + kv_h * stride_vh + offs_t[:, None] * stride_vt + offs_d[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
        tl.store(out_ptr + h * HEAD_DIM + offs_d, (acc / l_i).to(tl.bfloat16))

    def run(
        qkv: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        pos: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        n_heads: int,
        n_kv: int,
        head_dim: int,
        eps: float,
    ) -> torch.Tensor:
        if k_cache.stride(2) != 1 or v_cache.stride(2) != 1:
            raise ValueError("k_cache and v_cache must be contiguous on the last dimension")
        if head_dim < 2 or (head_dim & (head_dim - 1)) != 0:
            raise ValueError(f"head_dim must be a power of 2 >= 2, got {head_dim}")
        with torch.cuda.device(qkv.device):
            qkv1d = qkv.reshape(-1).contiguous()
            cos_c = cos_table.contiguous()
            sin_c = sin_table.contiguous()
            qn_c = q_norm.contiguous()
            kn_c = k_norm.contiguous()
            q_buf = torch.empty((n_heads, head_dim), device=qkv.device, dtype=torch.bfloat16)
            out = torch.empty((1, 1, n_heads * head_dim), device=qkv.device, dtype=torch.bfloat16)
            _rope_qknorm_kv_kernel[(n_heads + n_kv,)](
                qkv1d, cos_c, sin_c, pos, qn_c, kn_c, q_buf, k_cache, v_cache,
                k_cache.stride(0), k_cache.stride(1), v_cache.stride(0), v_cache.stride(1),
                N_HEADS=n_heads,
                N_KV=n_kv,
                HALF_D=head_dim // 2,
                EPS=eps,
                num_warps=2,
            )
            _gqa_decode_attn_kernel[(n_heads,)](
                q_buf, k_cache, v_cache, pos, out,
                k_cache.stride(0), k_cache.stride(1), v_cache.stride(0), v_cache.stride(1),
                1.0 / math.sqrt(head_dim),
                N_REP=n_heads // n_kv,
                HEAD_DIM=head_dim,
                BLOCK_T=32,
                num_warps=4,
            )
            return out

    return run


def triton_gqa_decode_step(
    qkv: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    n_heads: int,
    n_kv: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    global _TRITON_GQA_DECODE
    if _TRITON_GQA_DECODE is None:
        with _TRITON_LOCK:
            if _TRITON_GQA_DECODE is None:
                _TRITON_GQA_DECODE = _make_triton_gqa_decode()
    return _TRITON_GQA_DECODE(
        qkv, cos_table, sin_table, pos, q_norm, k_norm, k_cache, v_cache, n_heads, n_kv, head_dim, eps
    )


@torch.library.custom_op("stity::hymt_gqa_decode", mutates_args=("k_cache", "v_cache"))
def _hymt_gqa_decode_op(
    qkv: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    n_heads: int,
    n_kv: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    return triton_gqa_decode_step(
        qkv, cos_table, sin_table, pos, q_norm, k_norm, k_cache, v_cache, n_heads, n_kv, head_dim, eps
    )


@_hymt_gqa_decode_op.register_fake
def _(
    qkv: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    n_heads: int,
    n_kv: int,
    head_dim: int,
    eps: float,
):
    return torch.empty((1, 1, n_heads * head_dim), device=qkv.device, dtype=torch.bfloat16)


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
        with _TRITON_LOCK:
            if _TRITON_FP8_QUANT is None:
                _TRITON_FP8_QUANT = _make_triton_fp8_quant_pad16()
    return _TRITON_FP8_QUANT(x2d)


def quantize_rowwise_fp8(w: torch.Tensor, device: str, chunk_rows: int = 16384) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    w_q = torch.empty((rows, cols), device=device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows,), device=device, dtype=torch.float32)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        wf = w[r0:r1].detach().to(device=device, dtype=torch.float32)
        s = wf.abs().amax(dim=-1).clamp(min=1e-8) / FP8_MAX
        scale[r0:r1].copy_(s)
        w_q[r0:r1].copy_((wf / s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn))
    return w_q, scale


def _make_triton_fp8_w8a16():
    import triton
    import triton.language as tl

    @triton.jit
    def _hymt_fp8_w8a16_kernel(
        x_ptr, w_ptr, s_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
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
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            (acc * scale[None, :]).to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    def run(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = x2d.shape
        N = w_fp8.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        bm = 16 if M <= 32 else 32
        bn = 64
        bk = 64
        grid = (triton.cdiv(N, bn), triton.cdiv(M, bm))
        _hymt_fp8_w8a16_kernel[grid](
            x2d, w_fp8, w_scale, y,
            M, N, K,
            x2d.stride(0), x2d.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=4,
            num_stages=3,
        )
        return y.view(*orig_shape, N)

    return run


def triton_fp8_w8a16_mm(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    global _TRITON_FP8_W8A16
    if _TRITON_FP8_W8A16 is None:
        with _TRITON_LOCK:
            if _TRITON_FP8_W8A16 is None:
                _TRITON_FP8_W8A16 = _make_triton_fp8_w8a16()
    return _TRITON_FP8_W8A16(x, w_fp8, w_scale)


def fp8_linear(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    M, K = x2d.shape
    N = w_fp8.shape[0]
    if M <= 2:
        return triton_fp8_gemv(x, w_fp8, w_scale)
    if M <= W8A16_MAX_M:
        return triton_fp8_w8a16_mm(x, w_fp8, w_scale)
    if K % 16 == 0 and N % 16 == 0 and has_fp8_tensor_cores(x.device):
        x_q, x_scale = triton_fp8_quant_pad16(x2d.contiguous())
        out = torch._scaled_mm(
            x_q,
            w_fp8.t(),
            scale_a=x_scale,
            scale_b=w_scale.view(1, -1),
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )[:M]
        return out.view(*orig_shape, N)
    return triton_fp8_w8a16_mm(x, w_fp8, w_scale)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)


class _FP8Layer:
    def __init__(self, layer: nn.Module, device: str, eps: float):
        sa = layer.self_attn
        mlp = layer.mlp
        self.eps = eps
        self.in_norm = layer.input_layernorm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        self.post_norm = layer.post_attention_layernorm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        self.q_norm = sa.query_layernorm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        self.k_norm = sa.key_layernorm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        self.q_size = sa.q_proj.out_features
        self.kv_size = sa.k_proj.out_features
        self.gate_size = mlp.gate_proj.out_features
        qkv_w = torch.cat([sa.q_proj.weight.detach(), sa.k_proj.weight.detach(), sa.v_proj.weight.detach()], dim=0)
        self.qkv_w, self.qkv_s = quantize_rowwise_fp8(qkv_w, device)
        self.o_w, self.o_s = quantize_rowwise_fp8(sa.o_proj.weight.detach(), device)
        gu_w = torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0)
        self.gu_w, self.gu_s = quantize_rowwise_fp8(gu_w, device)
        self.down_w, self.down_s = quantize_rowwise_fp8(mlp.down_proj.weight.detach(), device)


def build_lang_vocab_permutation(tokenizer, vocab_size: int) -> tuple[list[int], list[int], int, int]:
    """Partition vocab rows into [common(en) | hangul(ko) | other] for target-language lm_head slicing."""
    special = set(getattr(tokenizer, "all_special_ids", ()) or ())
    for marker in ("<｜hy_end▁of▁sentence｜>", "<｜hy_EOT｜>"):
        tid = tokenizer.convert_tokens_to_ids(marker)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None):
            special.add(int(tid))

    def _is_hangul(ch: str) -> bool:
        return (
            "\uac00" <= ch <= "\ud7a3"
            or "\u1100" <= ch <= "\u11ff"
            or "\u3130" <= ch <= "\u318f"
        )

    def _is_common(ch: str) -> bool:
        if ord(ch) < 128 or ch == "\ufffd":
            return True
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "Z", "S", "N"):
            return True
        return "LATIN" in unicodedata.name(ch, "")

    common_ids: list[int] = []
    hangul_ids: list[int] = []
    other_ids: list[int] = []
    tok_n = min(len(tokenizer), vocab_size)
    for i in range(tok_n):
        if i in special:
            common_ids.append(i)
            continue
        s = tokenizer.decode([i], skip_special_tokens=False)
        if not s:
            common_ids.append(i)
            continue
        if "\u2192" in s or "<think" in s or "</think" in s:
            other_ids.append(i)
            continue
        if all(_is_common(c) for c in s):
            common_ids.append(i)
        elif any(_is_hangul(c) for c in s) and all(_is_common(c) or _is_hangul(c) for c in s):
            hangul_ids.append(i)
        else:
            other_ids.append(i)
    for i in range(tok_n, vocab_size):
        other_ids.append(i)

    perm = common_ids + hangul_ids + other_ids
    inv = [0] * vocab_size
    for new_idx, old_idx in enumerate(perm):
        inv[old_idx] = new_idx
    en_end = len(common_ids)
    ko_end = en_end + len(hangul_ids)
    return perm, inv, en_end, ko_end


class FastHyMTEngine:
    def __init__(self, model_id: str, device: str = "cuda", max_seq_len: int = 768, tokenizer=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.max_seq_len = max_seq_len
        self._gen_lock = threading.Lock()
        if not has_fp8_tensor_cores(device):
            raise RuntimeError(f"FastHyMTEngine requires SM >= 8.9 CUDA GPU, got {device}")
        raw = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).eval()
        cfg = raw.config
        if not getattr(cfg, "tie_word_embeddings", False):
            raise ValueError(f"{model_id} does not use tied embeddings")
        if getattr(cfg, "attention_bias", False) or getattr(cfg, "mlp_bias", False):
            raise ValueError(f"{model_id} uses linear biases not supported by FastHyMTEngine")
        if not getattr(cfg, "use_qk_norm", True):
            raise ValueError(f"{model_id} disables QK-norm required by FastHyMTEngine")
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps

        emb_raw = raw.model.embed_tokens.weight.detach()
        vocab_size = emb_raw.shape[0]
        tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_id)
        perm, inv, en_end, ko_end = build_lang_vocab_permutation(tok, vocab_size)
        self._perm_to_orig: list[int] = perm
        self._orig_to_perm: list[int] = inv
        self._lang_limits: dict[str, int] = {
            "en": en_end,
            "ko": ko_end,
            "all": vocab_size,
        }
        perm_idx = torch.tensor(perm, dtype=torch.long)
        emb_sorted = emb_raw.index_select(0, perm_idx)

        with torch.cuda.device(self.device):
            self.emb_w, self.emb_s = quantize_rowwise_fp8(emb_sorted, device)
            del emb_sorted, emb_raw
            self.final_norm = raw.model.norm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
            self.layers = [_FP8Layer(layer, device, self.eps) for layer in raw.model.layers]

            dummy = torch.empty((1, max_seq_len, self.hidden), device=device, dtype=torch.bfloat16)
            pos = torch.arange(max_seq_len, device=device)[None]
            rotary = raw.model.rotary_emb.to(device)
            with torch.no_grad():
                cos, sin = rotary(dummy, pos)
            self.cos_table = cos[0].to(torch.bfloat16).contiguous()
            self.sin_table = sin[0].to(torch.bfloat16).contiguous()

            del raw, dummy, rotary
            gc.collect()
            torch.cuda.empty_cache()

            self.k_cache = torch.zeros(
                (self.n_layers, self.n_kv, max_seq_len, self.head_dim), device=device, dtype=torch.bfloat16
            )
            self.v_cache = torch.zeros_like(self.k_cache)
            self._cached_prompt: list[int] = []
            self.g_tok = torch.zeros((1, 1), device=device, dtype=torch.long)
            self.g_pos = torch.zeros((1,), device=device, dtype=torch.long)
            self.g_next = torch.zeros((1,), device=device, dtype=torch.long)
            self._step_compiled = torch.compile(self._step_decode_body, dynamic=False)
            self._graph_pool = torch.cuda.graph_pool_handle()
            self._graphs: dict[str, torch.cuda.CUDAGraph] = {}
            for key in ("all", "en", "ko"):
                self._capture_graph(key)
            self._graph = self._graphs["all"]

    def _lang_key(self, target_lang: str) -> str:
        code = (target_lang or "").strip().lower().split("-")[0]
        return code if code in ("en", "ko") else "all"

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb_w[ids].to(torch.bfloat16) * self.emb_s[ids].to(torch.bfloat16).unsqueeze(-1)

    def _step_decode_body(self, tok: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = self._embed(tok)
        for idx, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.in_norm, layer.eps)
            qkv = torch.ops.stity.hymt_fp8_gemv(x, layer.qkv_w, layer.qkv_s)
            attn = torch.ops.stity.hymt_gqa_decode(
                qkv,
                self.cos_table,
                self.sin_table,
                pos,
                layer.q_norm,
                layer.k_norm,
                self.k_cache[idx],
                self.v_cache[idx],
                self.n_heads,
                self.n_kv,
                self.head_dim,
                layer.eps,
            )
            h = residual + torch.ops.stity.hymt_fp8_gemv(attn, layer.o_w, layer.o_s)

            residual = h
            gu = torch.ops.stity.hymt_fp8_gemv(rms_norm(h, layer.post_norm, layer.eps), layer.gu_w, layer.gu_s)
            gs = layer.gate_size
            h = residual + torch.ops.stity.hymt_fp8_gemv(F.silu(gu[..., :gs]) * gu[..., gs:], layer.down_w, layer.down_s)
        return rms_norm(h, self.final_norm, self.eps)

    def _capture_graph(self, key: str = "all") -> None:
        limit = self._lang_limits[key]
        emb_w = self.emb_w[:limit]
        emb_s = self.emb_s[:limit]
        self.g_tok.fill_(0)
        self.g_pos.fill_(0)
        with torch.no_grad():
            for _ in range(3):
                h = self._step_compiled(self.g_tok, self.g_pos)
                _ = torch.ops.stity.hymt_fp8_gemv(h, emb_w, emb_s)[0, 0].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, pool=self._graph_pool):
            h = self._step_compiled(self.g_tok, self.g_pos)
            logits = torch.ops.stity.hymt_fp8_gemv(h, emb_w, emb_s)
            self.g_next.copy_(logits[0, 0].argmax(dim=-1, keepdim=True))
        self._graphs[key] = g
        self._cached_prompt = []
        torch.cuda.synchronize()

    @torch.no_grad()
    def _prefill(self, input_ids: torch.Tensor, start_pos: int = 0, limit: int | None = None) -> torch.Tensor:
        delta = input_ids.shape[1]
        end_pos = start_pos + delta
        h = self._embed(input_ids)
        cos = self.cos_table[start_pos:end_pos].unsqueeze(0)
        sin = self.sin_table[start_pos:end_pos].unsqueeze(0)
        attn_mask = None
        if start_pos > 0 and delta > 1:
            q_pos = torch.arange(start_pos, end_pos, device=self.device)[:, None]
            k_pos = torch.arange(0, end_pos, device=self.device)[None, :]
            attn_mask = q_pos >= k_pos
        for idx, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.in_norm, layer.eps)
            qkv = fp8_linear(x, layer.qkv_w, layer.qkv_s)
            q = qkv[..., : layer.q_size].view(1, delta, self.n_heads, self.head_dim).transpose(1, 2)
            k = qkv[..., layer.q_size : layer.q_size + layer.kv_size].view(1, delta, self.n_kv, self.head_dim).transpose(1, 2)
            v = qkv[..., layer.q_size + layer.kv_size :].view(1, delta, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            q = rms_norm(q, layer.q_norm, layer.eps)
            k = rms_norm(k, layer.k_norm, layer.eps)
            self.k_cache[idx, :, start_pos:end_pos, :].copy_(k[0])
            self.v_cache[idx, :, start_pos:end_pos, :].copy_(v[0])
            if start_pos == 0:
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=(delta > 1), enable_gqa=True)
            else:
                k_all = self.k_cache[idx, :, :end_pos, :].unsqueeze(0)
                v_all = self.v_cache[idx, :, :end_pos, :].unsqueeze(0)
                attn = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=attn_mask, is_causal=False, enable_gqa=True
                )
            h = residual + fp8_linear(attn.transpose(1, 2).reshape(1, delta, -1), layer.o_w, layer.o_s)

            residual = h
            gu = fp8_linear(rms_norm(h, layer.post_norm, layer.eps), layer.gu_w, layer.gu_s)
            gs = layer.gate_size
            h = residual + fp8_linear(F.silu(gu[..., :gs]) * gu[..., gs:], layer.down_w, layer.down_s)
        last_h = rms_norm(h[:, -1:, :], self.final_norm, self.eps)
        emb_w = self.emb_w if limit is None else self.emb_w[:limit]
        emb_s = self.emb_s if limit is None else self.emb_s[:limit]
        logits = triton_fp8_gemv(last_h, emb_w, emb_s)
        return logits[0, 0].argmax(dim=-1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        eos_ids: set[int],
        on_token=None,
        given_up: threading.Event | None = None,
        target_lang: str = "",
    ) -> list[int]:
        if not prompt_ids or max_new_tokens <= 0:
            return []
        max_prompt = self.max_seq_len - 1
        if len(prompt_ids) > max_prompt:
            keep_head = min(64, max_prompt // 4)
            keep_tail = max_prompt - keep_head
            log.warning(
                "[HYMT-TRUNC] prompt %d tokens exceeds %d; keeping head=%d + tail=%d",
                len(prompt_ids), max_prompt, keep_head, keep_tail,
            )
            prompt_ids = prompt_ids[:keep_head] + prompt_ids[-keep_tail:]
        seq_len = len(prompt_ids)
        max_new = min(max_new_tokens, self.max_seq_len - seq_len)
        if max_new <= 0:
            return []
        lang_limits = getattr(self, "_lang_limits", None)
        o2p = getattr(self, "_orig_to_perm", None)
        p2o = getattr(self, "_perm_to_orig", None)
        if lang_limits is not None and o2p is not None and p2o is not None:
            key = self._lang_key(target_lang)
            limit = lang_limits[key]
            graph = self._graphs[key]
            prompt_perm = [o2p[t] for t in prompt_ids]
            eos_perm = {o2p[t] for t in eos_ids if 0 <= t < len(o2p)}
            prefill_kw = {"limit": limit}
        else:
            graph = getattr(self, "_graph", None)
            prompt_perm = list(prompt_ids)
            eos_perm = eos_ids
            prefill_kw = {}
        with self._gen_lock, torch.cuda.device(self.k_cache.device):
            common = 0
            limit_c = min(len(self._cached_prompt), seq_len - 1)
            while common < limit_c and self._cached_prompt[common] == prompt_perm[common]:
                common += 1
            self._cached_prompt = []
            inp = torch.tensor([prompt_perm[common:]], device=self.k_cache.device, dtype=torch.long)
            next_tok = int(self._prefill(inp, start_pos=common, **prefill_kw).item())
            self._cached_prompt = list(prompt_perm)
            if next_tok in eos_perm:
                return []
            out_orig = [p2o[next_tok] if p2o is not None else next_tok]
            if on_token is not None:
                try:
                    on_token(list(out_orig))
                except Exception:
                    pass
            pos = seq_len
            for _ in range(max_new - 1):
                if given_up is not None and given_up.is_set():
                    break
                self.g_tok.fill_(next_tok)
                self.g_pos.fill_(pos)
                graph.replay()
                next_tok = int(self.g_next.item())
                if next_tok in eos_perm:
                    break
                out_orig.append(p2o[next_tok] if p2o is not None else next_tok)
                if on_token is not None and len(out_orig) % 2 == 1:
                    try:
                        on_token(list(out_orig))
                    except Exception:
                        pass
                pos += 1
            return out_orig

    @torch.no_grad()
    def score_nll(self, prefix_ids: list[int], target_ids: list[int]) -> float:
        if not prefix_ids or not target_ids:
            return 0.0
        full = prefix_ids + target_ids
        if len(full) > self.max_seq_len:
            overflow = len(full) - self.max_seq_len
            prefix_ids = prefix_ids[overflow:]
            if not prefix_ids:
                return 0.0
            full = prefix_ids + target_ids
        p_len = len(prefix_ids)
        t_len = len(target_ids)
        o2p = self._orig_to_perm
        full_perm = [o2p[t] for t in full]
        targets_perm = [o2p[t] for t in target_ids]
        with self._gen_lock, torch.cuda.device(self.k_cache.device):
            self._cached_prompt = []
            inp = torch.tensor([full_perm[:-1]], device=self.k_cache.device, dtype=torch.long)
            delta = inp.shape[1]
            h = self._embed(inp)
            cos = self.cos_table[:delta].unsqueeze(0)
            sin = self.sin_table[:delta].unsqueeze(0)
            for idx, layer in enumerate(self.layers):
                residual = h
                x = rms_norm(h, layer.in_norm, layer.eps)
                qkv = fp8_linear(x, layer.qkv_w, layer.qkv_s)
                q = qkv[..., : layer.q_size].view(1, delta, self.n_heads, self.head_dim).transpose(1, 2)
                k = qkv[..., layer.q_size : layer.q_size + layer.kv_size].view(1, delta, self.n_kv, self.head_dim).transpose(1, 2)
                v = qkv[..., layer.q_size + layer.kv_size :].view(1, delta, self.n_kv, self.head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                q = rms_norm(q, layer.q_norm, layer.eps)
                k = rms_norm(k, layer.k_norm, layer.eps)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=(delta > 1), enable_gqa=True)
                h = residual + fp8_linear(attn.transpose(1, 2).reshape(1, delta, -1), layer.o_w, layer.o_s)
                residual = h
                gu = fp8_linear(rms_norm(h, layer.post_norm, layer.eps), layer.gu_w, layer.gu_s)
                gs = layer.gate_size
                h = residual + fp8_linear(F.silu(gu[..., :gs]) * gu[..., gs:], layer.down_w, layer.down_s)
            tgt_h = rms_norm(h[:, p_len - 1 : p_len - 1 + t_len, :], self.final_norm, self.eps)
            logits = fp8_linear(tgt_h, self.emb_w, self.emb_s).float()
            targets = torch.tensor([targets_perm], device=self.k_cache.device, dtype=torch.long)
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1), reduction="mean")
            return float(loss.item())
