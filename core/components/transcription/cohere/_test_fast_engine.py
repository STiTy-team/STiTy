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
    convert_encoder_pointwise_convs,
    fold_conformer_batchnorm,
    fuse_decoder_projections,
    fuse_encoder_projections,
    fuse_linear_pair,
    fuse_linear_triple,
    quantize_model_fp8,
    spec_accept_len,
    spec_instant_eos_ok,
    token_margin,
    triton_fp8_gemv,
    triton_fp8_quant_pad16,
)
import worker


class TokenMarginTest(unittest.TestCase):
    def test_the_favourite_leads_the_runner_up(self):
        self.assertAlmostEqual(token_margin(-0.1, -0.1, -2.4), 2.3)

    def test_a_rescued_piece_trails_the_favourite(self):
        self.assertAlmostEqual(token_margin(-2.4, -0.1, -2.4), -2.3)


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

    def test_spec_accept_len_enforces_dominance_and_eos_guard(self):
        eos = 99
        d_toks = [10, 20, 30]
        t1_i = [10, 20, 30, eos]
        t2_i = [11, 21, 31, 40]
        t1_v = [-0.02, -0.03, -0.02, -0.01]
        t2_v = [-5.0, -5.0, -5.0, -5.0]
        lp2_ne = [-5.0, -0.4, -5.0, -0.4]
        self.assertEqual(spec_accept_len(d_toks, t1_i, t2_i, t1_v, t2_v, lp2_ne, eos, 0.5), 3)
        t2_eos = [11, eos, 31, 40]
        self.assertEqual(spec_accept_len(d_toks, t1_i, t2_eos, t1_v, t2_v, lp2_ne, eos, 0.5), 1)
        tight_ne = [-5.0, -5.0, -5.0, -4.8]
        self.assertEqual(spec_accept_len(d_toks, t1_i, t2_i, t1_v, t2_v, tight_ne, eos, 0.5), 0)

    def test_spec_instant_eos_ok_enforces_length_normalized_bound(self):
        eos = 99
        t1_i = [10, 20, eos]
        t1_v = [-0.01, -0.01, -0.01]
        t2_v = [-4.0, -4.0, -4.0]
        self.assertTrue(spec_instant_eos_ok(2, 2, t1_i, t1_v, t2_v, -4.0, eos, 40, 0.5))
        t1_weak = [-0.6, -0.05]
        t2_weak = [-1.2, -2.0]
        self.assertFalse(spec_instant_eos_ok(1, 1, [10, eos], t1_weak, t2_weak, -2.0, eos, 40, 0.5))

    def test_spec_draft_skipped_when_partial_has_sentence_end(self):
        s = object.__new__(worker.LocalAgreementStream)
        s.speculative_decode = True
        s.sure_end_margin = 1.5
        s.partial = [("hello", [1]), ("world.", [2])]
        self.assertEqual(s._spec_draft(), [1, 2])
        s.partial = [("hello.", [1]), ("next", [2])]
        self.assertIsNone(s._spec_draft())
        s.speculative_decode = False
        s.partial = [("hello", [1])]
        self.assertIsNone(s._spec_draft())

    def test_fuse_decoder_cross_kv_and_fp8_tensorcore_routing(self):
        torch.manual_seed(4)

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.q_proj = nn.Linear(256, 256)
                self.self_attn.k_proj = nn.Linear(256, 256)
                self.self_attn.v_proj = nn.Linear(256, 256)
                self.encoder_attn = nn.Module()
                self.encoder_attn.k_proj = nn.Linear(256, 256)
                self.encoder_attn.v_proj = nn.Linear(256, 256)
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(256, 256)
                self.mlp.up_proj = nn.Linear(256, 256)

        root = nn.Module()
        root.model = nn.Module()
        root.model.decoder = nn.Module()
        root.model.decoder.layers = nn.ModuleList([_Block()])
        x = torch.randn(1, 7, 256)
        ca = root.model.decoder.layers[0].encoder_attn
        expected_kv = torch.cat([ca.k_proj(x), ca.v_proj(x)], dim=-1)
        fuse_decoder_projections(root)
        self.assertTrue(hasattr(ca, "kv_proj"))
        self.assertFalse(hasattr(ca, "k_proj"))
        self.assertTrue(torch.allclose(ca.kv_proj(x), expected_kv, atol=1e-5))
        quantize_model_fp8(root)
        self.assertIsInstance(ca.kv_proj, FP8Linear)
        self.assertFalse(ca.kv_proj.always_gemv)
        self.assertTrue(root.model.decoder.layers[0].self_attn.qkv_proj.always_gemv)

    def test_convert_encoder_pointwise_convs_and_fuse_encoder_projections(self):
        torch.manual_seed(5)

        class _FFN(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.Linear(32, 64, bias=True)
                self.up_proj = nn.Linear(32, 64, bias=True)
                self.down_proj = nn.Linear(64, 32, bias=True)
                self.act_fn = nn.functional.silu

            def forward(self, x):
                return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        class _Conv(nn.Module):
            def __init__(self):
                super().__init__()
                self.pointwise_conv1 = nn.Conv1d(32, 64, kernel_size=1, bias=True)
                self.depthwise_conv = nn.Conv1d(32, 32, kernel_size=5, padding=2, groups=32, bias=True)
                self.norm = nn.Identity()
                self.activation = nn.functional.silu
                self.pointwise_conv2 = nn.Conv1d(32, 32, kernel_size=1, bias=True)

            def forward(self, x, attention_mask=None):
                h = nn.functional.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
                h = self.activation(self.norm(self.depthwise_conv(h)))
                return self.pointwise_conv2(h).transpose(1, 2)

        block = nn.Module()
        block.feed_forward1 = _FFN()
        block.feed_forward2 = _FFN()
        block.conv = _Conv()
        root = nn.Module()
        root.model = nn.Module()
        root.model.encoder = nn.Module()
        root.model.encoder.layers = nn.ModuleList([block])

        x = torch.randn(1, 12, 32)
        exp_ff1 = block.feed_forward1(x)
        exp_conv = block.conv(x)

        self.assertEqual(convert_encoder_pointwise_convs(root), 1)
        self.assertEqual(fuse_encoder_projections(root), 2)
        self.assertIsInstance(block.conv.pointwise_conv1, nn.Linear)
        self.assertIsInstance(block.conv.pointwise_conv2, nn.Linear)
        self.assertTrue(torch.allclose(block.feed_forward1(x), exp_ff1, atol=1e-5))
        self.assertTrue(torch.allclose(block.conv(x), exp_conv, atol=1e-5))

    def test_triton_fp8_gemv2_matches_gemv1_and_bf16(self):
        if not torch.cuda.is_available():
            return
        torch.manual_seed(6)
        lin = nn.Linear(256, 384, bias=True).to("cuda", dtype=torch.bfloat16)
        fp8 = FP8Linear(lin, always_gemv=True).to("cuda")
        x = torch.randn(2, 1, 256, device="cuda", dtype=torch.bfloat16)
        out2 = triton_fp8_gemv(x, fp8.w_fp8, fp8.w_scale, fp8.bias)
        out0 = triton_fp8_gemv(x[:1], fp8.w_fp8, fp8.w_scale, fp8.bias)
        out1 = triton_fp8_gemv(x[1:], fp8.w_fp8, fp8.w_scale, fp8.bias)
        self.assertTrue(torch.allclose(out2[:1], out0, atol=1e-3, rtol=1e-3))
        self.assertTrue(torch.allclose(out2[1:], out1, atol=1e-3, rtol=1e-3))
        x_prefill = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16)
        out_p = fp8.forward_scaled_mm(x_prefill)
        ref_p = lin(x_prefill).detach()
        cos = torch.nn.functional.cosine_similarity(out_p.float().flatten(), ref_p.float().flatten(), dim=0)
        self.assertGreater(float(cos), 0.995)


if __name__ == "__main__":
    unittest.main()
