import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

COHERE_DIR = Path(__file__).resolve().parent
if str(COHERE_DIR) not in sys.path:
    sys.path.insert(0, str(COHERE_DIR))

from fast_engine import (
    FP8Linear,
    fold_conformer_batchnorm,
    fuse_linear_pair,
    fuse_linear_triple,
    triton_fp8_quant_pad16,
)


class FastEnginePrimitivesTest(unittest.TestCase):
    def test_fold_conformer_batchnorm_matches_conv_plus_bn(self):
        torch.manual_seed(0)
        dw = nn.Conv1d(16, 16, kernel_size=9, padding=4, groups=16, bias=True).eval()
        bn = nn.BatchNorm1d(16).eval()
        nn.init.uniform_(bn.weight, 0.5, 1.5)
        nn.init.uniform_(bn.bias, -0.5, 0.5)
        nn.init.uniform_(bn.running_mean, -1.0, 1.0)
        nn.init.uniform_(bn.running_var, 0.2, 2.0)

        x = torch.randn(1, 16, 40)
        expected = bn(dw(x))
        fake_model = SimpleNamespace(model=SimpleNamespace(encoder=SimpleNamespace(layers=[SimpleNamespace(conv=SimpleNamespace(depthwise_conv=dw, norm=bn))])))
        folded = fold_conformer_batchnorm(fake_model)
        self.assertEqual(folded, 1)
        self.assertIsInstance(fake_model.model.encoder.layers[0].conv.norm, nn.Identity)
        actual = fake_model.model.encoder.layers[0].conv.depthwise_conv(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_fuse_linear_pair_and_triple_match_separate_projections(self):
        torch.manual_seed(1)
        a = nn.Linear(32, 16, bias=True)
        b = nn.Linear(32, 24, bias=True)
        c = nn.Linear(32, 8, bias=True)
        x = torch.randn(2, 5, 32)
        ab = fuse_linear_pair(a, b)(x)
        self.assertTrue(torch.allclose(ab, torch.cat([a(x), b(x)], dim=-1), atol=1e-5))
        abc = fuse_linear_triple(a, b, c)(x)
        self.assertTrue(torch.allclose(abc, torch.cat([a(x), b(x), c(x)], dim=-1), atol=1e-5))

    def test_fp8_linear_quantization_preserves_weights(self):
        torch.manual_seed(2)
        lin = nn.Linear(64, 32, bias=True)
        fp8 = FP8Linear(lin, always_gemv=True)
        dequant = fp8.w_fp8.float() * fp8.w_scale.unsqueeze(1)
        cos = torch.nn.functional.cosine_similarity(dequant.flatten(), lin.weight.detach().float().flatten(), dim=0)
        self.assertGreater(float(cos), 0.998)

    def test_triton_fp8_quant_pad16_matches_reference(self):
        if not torch.cuda.is_available():
            return
        torch.manual_seed(3)
        for M, K in [(13, 1280), (26, 1280), (63, 5120), (16, 256)]:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            xq, xs = triton_fp8_quant_pad16(x)
            m_pad = ((M + 15) // 16) * 16
            self.assertEqual(tuple(xq.shape), (m_pad, K))
            self.assertEqual(tuple(xs.shape), (m_pad, 1))
            ref_scale = x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 448.0
            self.assertTrue(torch.allclose(xs[:M], ref_scale, atol=1e-5, rtol=1e-4))
            deq = xq[:M].float() * xs[:M]
            cos = torch.nn.functional.cosine_similarity(deq.flatten(), x.float().flatten(), dim=0)
            self.assertGreater(float(cos), 0.998)
            if m_pad > M:
                self.assertEqual(float(xq[M:].float().abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
