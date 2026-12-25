import unittest

import torch

from core.translator.fast_hymt import apply_rope, fp8_linear, quantize_rowwise_fp8, rms_norm


class FastHyMTKernelTest(unittest.TestCase):
    def test_quantize_rowwise_fp8_preserves_bf16_matrix_within_fp8_tolerance(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.bfloat16)
        wq, ws = quantize_rowwise_fp8(w, "cuda", chunk_rows=24)
        self.assertEqual(wq.dtype, torch.float8_e4m3fn)
        self.assertEqual(ws.shape, (64,))
        x = torch.randn(1, 1, 128, device="cuda", dtype=torch.bfloat16)
        ref = torch.matmul(x.float(), w.to("cuda").float().t())
        out_gemv = fp8_linear(x, wq, ws).float()
        rel_err = (out_gemv - ref).abs().mean() / ref.abs().mean().clamp(min=1e-6)
        self.assertLess(float(rel_err), 0.05)

        x_prefill = torch.randn(1, 16, 128, device="cuda", dtype=torch.bfloat16)
        ref_p = torch.matmul(x_prefill.float(), w.to("cuda").float().t())
        out_p = fp8_linear(x_prefill, wq, ws).float()
        rel_err_p = (out_p - ref_p).abs().mean() / ref_p.abs().mean().clamp(min=1e-6)
        self.assertLess(float(rel_err_p), 0.05)

    def test_rms_norm_and_rope_shapes(self):
        x = torch.randn(1, 4, 16, dtype=torch.bfloat16)
        w = torch.ones(16, dtype=torch.bfloat16)
        y = rms_norm(x, w, 1e-5)
        self.assertEqual(y.shape, x.shape)
        q = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
        k = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16)
        cos = torch.ones(1, 4, 8, dtype=torch.bfloat16)
        sin = torch.zeros(1, 4, 8, dtype=torch.bfloat16)
        qr, kr = apply_rope(q, k, cos, sin)
        self.assertTrue(torch.allclose(qr, q))
        self.assertTrue(torch.allclose(kr, k))


if __name__ == "__main__":
    unittest.main()
