import unittest
from unittest.mock import patch

import torch

from core.translator.fast_hymt import FastHyMTEngine, apply_rope, fp8_linear, quantize_rowwise_fp8, rms_norm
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

    def test_hymt_cpu_fallback_does_not_deadlock(self):
        tr = HyMTTranslator("tencent/Hy-MT2-1.8B", device="cpu", quant="fast_fp8")
        called = []

        def fake_super_load(self_obj):
            called.append(True)
            self_obj._model = object()

        with patch("core.translator.local_translator.LLMTranslator._ensure_loaded", fake_super_load):
            tr._ensure_loaded()
        self.assertEqual(called, [True])


if __name__ == "__main__":
    unittest.main()
