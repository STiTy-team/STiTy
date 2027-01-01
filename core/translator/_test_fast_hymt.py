import math
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from core.translator.fast_hymt import (
    FastHyMTEngine,
    apply_rope,
    fp8_linear,
    quantize_rowwise_fp8,
    rms_norm,
    triton_gqa_decode_step,
)
from core.translator.local_translator import HyMTTranslator


class FastHyMTKernelTest(unittest.TestCase):
    def test_quantize_rowwise_fp8_preserves_bf16_across_gemv_mid_and_padded_scaled_mm(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.bfloat16)
        wq, ws = quantize_rowwise_fp8(w, "cuda", chunk_rows=24)
        self.assertEqual(wq.dtype, torch.float8_e4m3fn)
        self.assertEqual(ws.shape, (64,))
        w_ref = w.to("cuda").float().t()
        for m in (1, 5, 13, 16):
            x = torch.randn(1, m, 128, device="cuda", dtype=torch.bfloat16)
            ref = torch.matmul(x.float(), w_ref)
            out = fp8_linear(x, wq, ws).float()
            self.assertEqual(out.shape, (1, m, 64))
            rel_err = (out - ref).abs().mean() / ref.abs().mean().clamp(min=1e-6)
            self.assertLess(float(rel_err), 0.05)

    def test_rms_norm_and_rope_numerical_correctness(self):
        x = torch.tensor([[[3.0, 4.0]]], dtype=torch.bfloat16)
        w = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        y = rms_norm(x, w, 0.0)
        rms = (12.5) ** 0.5
        self.assertAlmostEqual(float(y[0, 0, 0]), 3.0 / rms, places=2)
        self.assertAlmostEqual(float(y[0, 0, 1]), 8.0 / rms, places=2)

        q = torch.tensor([[[[1.0, 0.0, 0.0, 1.0]]]], dtype=torch.bfloat16)
        k = q.clone()
        cos = torch.zeros(1, 1, 4, dtype=torch.bfloat16)
        sin = torch.ones(1, 1, 4, dtype=torch.bfloat16)
        qr, kr = apply_rope(q, k, cos, sin)
        expected = torch.tensor([[[[0.0, -1.0, 1.0, 0.0]]]], dtype=torch.bfloat16)
        self.assertTrue(torch.allclose(qr, expected))
        self.assertTrue(torch.allclose(kr, expected))

    def test_generate_boundary_conditions_without_loading_weights(self):
        eng = FastHyMTEngine.__new__(FastHyMTEngine)
        eng.max_seq_len = 8
        self.assertEqual(eng.generate([], 10, {1}), [])
        self.assertEqual(eng.generate([1, 2], 0, {1}), [])

    def test_prompt_truncation_keeps_instruction_head_and_source_tail(self):
        eng = FastHyMTEngine.__new__(FastHyMTEngine)
        eng.max_seq_len = 21
        eng._cached_prompt = []
        eng._gen_lock = threading.Lock()
        eng.k_cache = torch.zeros(1)
        seen = []

        def fake_prefill(inp, start_pos=0):
            seen.append(inp[0].tolist())
            return torch.tensor(1)

        eng._prefill = fake_prefill
        long_prompt = list(range(100, 140))
        with patch("torch.cuda.device", lambda _: nullcontext()):
            eng.generate(long_prompt, 4, {1})
        self.assertEqual(len(seen[0]), 20)
        self.assertEqual(seen[0][:5], long_prompt[:5])
        self.assertEqual(seen[0][-15:], long_prompt[-15:])

    def test_it_stops_when_nobody_waits_for_the_reply(self):
        eng = FastHyMTEngine.__new__(FastHyMTEngine)
        eng.max_seq_len, eng._cached_prompt, eng._gen_lock = 64, [], threading.Lock()
        eng.k_cache = torch.zeros(1)
        eng._prefill = lambda inp, start_pos: torch.tensor(5)
        eng.g_tok, eng.g_pos, eng.g_next = torch.zeros(1), torch.zeros(1), torch.tensor(5)
        given_up, steps = threading.Event(), []

        def replay():
            steps.append(1)
            if len(steps) == 3:
                given_up.set()

        eng._graph = SimpleNamespace(replay=replay)
        with patch("torch.cuda.device", lambda _: nullcontext()):
            self.assertEqual(len(eng.generate([1, 2], 32, {1}, given_up=given_up)), 4)
            self.assertEqual(eng.generate([1, 2, 3], 4, {1}), [5] * 4)

    def test_hymt_cpu_fallback_does_not_deadlock(self):
        tr = HyMTTranslator("tencent/Hy-MT2-1.8B", device="cpu", quant="fast_fp8")
        called = []

        def fake_super_load(self_obj):
            called.append(True)
            self_obj._model = object()

        with patch("core.translator.local_translator.LLMTranslator._ensure_loaded", fake_super_load):
            tr._ensure_loaded()
        self.assertEqual(called, [True])

    def test_triton_gqa_decode_step_matches_eager_and_ignores_future_slots(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(7)
        n_heads, n_kv, head_dim, max_seq, eps = 16, 4, 128, 96, 1e-5
        cos_table = torch.randn(max_seq, head_dim, device="cuda", dtype=torch.bfloat16)
        sin_table = torch.randn(max_seq, head_dim, device="cuda", dtype=torch.bfloat16)
        q_norm = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        k_norm = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        for pos_val in (0, 7, 31, 32, 45, 63, 64, 95):
            k_cache = torch.randn(n_kv, max_seq, head_dim, device="cuda", dtype=torch.bfloat16)
            v_cache = torch.randn(n_kv, max_seq, head_dim, device="cuda", dtype=torch.bfloat16)
            if pos_val + 1 < max_seq:
                k_cache[:, pos_val + 1 :, :] = float("nan")
                v_cache[:, pos_val + 1 :, :] = float("nan")
            k_ref = k_cache.clone()
            v_ref = v_cache.clone()
            qkv = torch.randn(1, 1, (n_heads + 2 * n_kv) * head_dim, device="cuda", dtype=torch.bfloat16)
            pos = torch.tensor([pos_val], device="cuda", dtype=torch.long)

            out = triton_gqa_decode_step(
                qkv, cos_table, sin_table, pos, q_norm, k_norm, k_cache, v_cache, n_heads, n_kv, head_dim, eps
            )
            self.assertFalse(torch.isnan(out).any())
            if pos_val > 0:
                self.assertTrue(torch.equal(k_cache[:, :pos_val, :], k_ref[:, :pos_val, :]))
                self.assertTrue(torch.equal(v_cache[:, :pos_val, :], v_ref[:, :pos_val, :]))

            q_sz, kv_sz = n_heads * head_dim, n_kv * head_dim
            q = qkv[..., :q_sz].view(1, 1, n_heads, head_dim).transpose(1, 2)
            k = qkv[..., q_sz : q_sz + kv_sz].view(1, 1, n_kv, head_dim).transpose(1, 2)
            v = qkv[..., q_sz + kv_sz :].view(1, 1, n_kv, head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos_table[pos_val : pos_val + 1].unsqueeze(0), sin_table[pos_val : pos_val + 1].unsqueeze(0))
            q = rms_norm(q, q_norm, eps)
            k = rms_norm(k, k_norm, eps)
            k_ref[:, pos_val, :] = k[0, :, 0, :]
            v_ref[:, pos_val, :] = v[0, :, 0, :]
            self.assertTrue(torch.allclose(k_cache[:, pos_val, :].float(), k_ref[:, pos_val, :].float(), atol=3e-2, rtol=3e-2))
            self.assertTrue(torch.allclose(v_cache[:, pos_val, :].float(), v_ref[:, pos_val, :].float(), atol=1e-5))
            ref = F.scaled_dot_product_attention(
                q, k_ref[:, : pos_val + 1, :].unsqueeze(0), v_ref[:, : pos_val + 1, :].unsqueeze(0),
                is_causal=False, enable_gqa=True, scale=1.0 / math.sqrt(head_dim),
            ).transpose(1, 2).reshape(1, 1, q_sz)
            self.assertTrue(torch.allclose(out.float(), ref.float(), atol=5e-2, rtol=5e-2))

        bad_k = torch.randn(n_kv, head_dim, max_seq, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        bad_v = torch.randn(n_kv, head_dim, max_seq, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        with self.assertRaises(ValueError):
            triton_gqa_decode_step(
                qkv, cos_table, sin_table, torch.tensor([0], device="cuda"), q_norm, k_norm,
                bad_k, bad_v, n_heads, n_kv, head_dim, eps,
            )

    def test_prompt_kv_prefix_cache_tracking_and_invalidation(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        import threading

        eng = FastHyMTEngine.__new__(FastHyMTEngine)
        eng.max_seq_len = 8
        eng._gen_lock = threading.Lock()
        eng.k_cache = torch.zeros((1, 1, 8, 4), device="cuda", dtype=torch.bfloat16)
        eng._cached_prompt = []
        calls = []

        def fake_prefill(inp, start_pos=0):
            calls.append((inp[0].tolist(), start_pos))
            if inp[0, 0].item() == 99:
                raise RuntimeError("boom")
            return torch.tensor(1, device="cuda", dtype=torch.long)

        eng._prefill = fake_prefill
        eng.generate([10, 20, 30, 40], 4, {1})
        eng.generate([10, 20, 30, 40, 50], 4, {1})
        eng.generate([10, 20, 30, 40], 4, {1})
        with self.assertRaises(RuntimeError):
            eng.generate([10, 20, 99], 4, {1})
        self.assertEqual(eng._cached_prompt, [])
        eng.generate([10, 20, 30], 4, {1})
        self.assertEqual(
            calls,
            [
                ([10, 20, 30, 40], 0),
                ([50], 4),
                ([40], 3),
                ([99], 2),
                ([10, 20, 30], 0),
            ],
        )


if __name__ == "__main__":
    unittest.main()
