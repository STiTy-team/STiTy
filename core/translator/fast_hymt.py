import gc
import math
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_MAX = 448.0
_TRITON_LOCK = threading.Lock()
_TRITON_FP8_GEMV = None
_TRITON_FP8_QUANT = None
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
        block_n = 8
        block_k = 512 if K >= 512 else 128
        grid = (triton.cdiv(N, block_n), M)
        _fp8_gemv_kernel[grid](
            x2d, w_fp8, w_scale, y,
            M, N, K,
            x2d.stride(0), x2d.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=2,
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
            q = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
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


def fp8_linear(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    M, K = x2d.shape
    N = w_fp8.shape[0]
    if M <= 2:
        return triton_fp8_gemv(x, w_fp8, w_scale)
    if M >= 8 and K % 16 == 0 and N % 16 == 0 and has_fp8_tensor_cores(x.device):
        x_q, x_scale = triton_fp8_quant_pad16(x2d.contiguous())
        out = torch._scaled_mm(
            x_q,
            w_fp8.t(),
            scale_a=x_scale,
            scale_b=w_scale.view(1, -1),
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )[:M]
        return out.view(*orig_shape, N)
    return triton_fp8_gemv(x, w_fp8, w_scale)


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


class FastHyMTEngine:
    def __init__(self, model_id: str, device: str = "cuda", max_seq_len: int = 768):
        from transformers import AutoModelForCausalLM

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
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps

        with torch.cuda.device(self.device):
            self.emb_w, self.emb_s = quantize_rowwise_fp8(raw.model.embed_tokens.weight.detach(), device)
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
            self.g_tok = torch.zeros((1, 1), device=device, dtype=torch.long)
            self.g_pos = torch.zeros((1,), device=device, dtype=torch.long)
            self.g_mask = torch.zeros((1, 1, 1, max_seq_len), device=device, dtype=torch.bfloat16)
            self.g_next = torch.zeros((1,), device=device, dtype=torch.long)
            self._step_compiled = torch.compile(self._step_decode_core, dynamic=False)
            self._graph = None
            self._capture_graph()

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb_w[ids].to(torch.bfloat16) * self.emb_s[ids].to(torch.bfloat16).unsqueeze(-1)

    def _step_decode_core(
        self, tok: torch.Tensor, pos: torch.Tensor, attn_bias: torch.Tensor
    ) -> torch.Tensor:
        h = self._embed(tok)
        cos = self.cos_table[pos].unsqueeze(0)
        sin = self.sin_table[pos].unsqueeze(0)
        for idx, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.in_norm, layer.eps)
            qkv = torch.ops.stity.hymt_fp8_gemv(x, layer.qkv_w, layer.qkv_s)
            q = qkv[..., : layer.q_size].view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = qkv[..., layer.q_size : layer.q_size + layer.kv_size].view(1, 1, self.n_kv, self.head_dim).transpose(1, 2)
            v = qkv[..., layer.q_size + layer.kv_size :].view(1, 1, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            q = rms_norm(q, layer.q_norm, layer.eps)
            k = rms_norm(k, layer.k_norm, layer.eps)
            self.k_cache[idx].index_copy_(1, pos, k[0])
            self.v_cache[idx].index_copy_(1, pos, v[0])
            qg = q.view(self.n_kv, self.n_rep, 1, self.head_dim)
            scores = torch.matmul(qg, self.k_cache[idx].unsqueeze(1).transpose(-2, -1)) * self.attn_scale
            scores = scores + attn_bias
            probs = F.softmax(scores.float(), dim=-1).to(torch.bfloat16)
            attn = torch.matmul(probs, self.v_cache[idx].unsqueeze(1)).reshape(1, 1, self.hidden)
            h = residual + torch.ops.stity.hymt_fp8_gemv(attn, layer.o_w, layer.o_s)

            residual = h
            gu = torch.ops.stity.hymt_fp8_gemv(rms_norm(h, layer.post_norm, layer.eps), layer.gu_w, layer.gu_s)
            gs = layer.gate_size
            h = residual + torch.ops.stity.hymt_fp8_gemv(F.silu(gu[..., :gs]) * gu[..., gs:], layer.down_w, layer.down_s)
        logits = torch.ops.stity.hymt_fp8_gemv(rms_norm(h, self.final_norm, self.eps), self.emb_w, self.emb_s)
        return logits[0, 0].argmax(dim=-1, keepdim=True)

    def _capture_graph(self) -> None:
        self.g_tok.fill_(0)
        self.g_pos.fill_(0)
        self.g_mask.fill_(-1e4)
        self.g_mask[..., 0] = 0.0
        with torch.no_grad():
            for _ in range(3):
                _ = self._step_compiled(self.g_tok, self.g_pos, self.g_mask)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            self.g_next.copy_(self._step_compiled(self.g_tok, self.g_pos, self.g_mask))
        self._graph = g
        torch.cuda.synchronize()

    @torch.no_grad()
    def _prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        h = self._embed(input_ids)
        cos = self.cos_table[:seq_len].unsqueeze(0)
        sin = self.sin_table[:seq_len].unsqueeze(0)
        for idx, layer in enumerate(self.layers):
            residual = h
            x = rms_norm(h, layer.in_norm, layer.eps)
            qkv = fp8_linear(x, layer.qkv_w, layer.qkv_s)
            q = qkv[..., : layer.q_size].view(1, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = qkv[..., layer.q_size : layer.q_size + layer.kv_size].view(1, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            v = qkv[..., layer.q_size + layer.kv_size :].view(1, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            q = rms_norm(q, layer.q_norm, layer.eps)
            k = rms_norm(k, layer.k_norm, layer.eps)
            self.k_cache[idx, :, :seq_len, :].copy_(k[0])
            self.v_cache[idx, :, :seq_len, :].copy_(v[0])
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=(seq_len > 1), enable_gqa=True)
            h = residual + fp8_linear(attn.transpose(1, 2).reshape(1, seq_len, -1), layer.o_w, layer.o_s)

            residual = h
            gu = fp8_linear(rms_norm(h, layer.post_norm, layer.eps), layer.gu_w, layer.gu_s)
            gs = layer.gate_size
            h = residual + fp8_linear(F.silu(gu[..., :gs]) * gu[..., gs:], layer.down_w, layer.down_s)
        last_h = rms_norm(h[:, -1:, :], self.final_norm, self.eps)
        logits = triton_fp8_gemv(last_h, self.emb_w, self.emb_s)
        return logits[0, 0].argmax(dim=-1)

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int, eos_ids: set[int]) -> list[int]:
        if not prompt_ids or max_new_tokens <= 0:
            return []
        max_prompt = self.max_seq_len - 1
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        seq_len = len(prompt_ids)
        max_new = min(max_new_tokens, self.max_seq_len - seq_len)
        if max_new <= 0:
            return []
        with self._gen_lock, torch.cuda.device(self.device):
            self.k_cache.zero_()
            self.v_cache.zero_()
            inp = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
            next_tok = int(self._prefill(inp).item())
            if next_tok in eos_ids:
                return []
            out = [next_tok]
            self.g_mask.fill_(-1e4)
            self.g_mask[..., :seq_len] = 0.0
            pos = seq_len
            for _ in range(max_new - 1):
                self.g_tok.fill_(next_tok)
                self.g_pos.fill_(pos)
                self.g_mask[..., pos] = 0.0
                self._graph.replay()
                next_tok = int(self.g_next.item())
                if next_tok in eos_ids:
                    break
                out.append(next_tok)
                pos += 1
            return out
