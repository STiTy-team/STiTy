import unittest

import numpy as np

from core.components.overlap.separator import TigerSeparator, is_novel_overlap_text


class NoveltyGateTests(unittest.TestCase):
    def test_cross_lingual_turn_is_novel(self):
        self.assertTrue(
            is_novel_overlap_text(
                "Wow, okay, this place is packed.",
                "여기가 을지로에서 제일 유명한 집이라서요.",
                candidate_lang="en",
                primary_lang="ko",
            )
        )
        self.assertTrue(
            is_novel_overlap_text(
                "여기 정말 진짜 맛있어요",
                "This place is great.",
                candidate_lang="ko",
                primary_lang="en",
            )
        )

    def test_bilingual_primary_still_blocks_duplicate_korean(self):
        self.assertFalse(
            is_novel_overlap_text(
                "이라서요. 목요일은 거의 항상 웨이팅 있어요.",
                "Well, we've been here. 목요일은 거의 항상 웨이팅 있어요. 그래요.",
                candidate_lang="ko",
                primary_lang="en",
            )
        )
        self.assertFalse(
            is_novel_overlap_text(
                "어서 오세요. 몇 분이세요?",
                "안녕하세요. 몇 분이세요? 다섯 명이요.",
                candidate_lang="ko",
                primary_lang="en",
            )
        )

    def test_same_language_duplicate_is_rejected(self):
        self.assertFalse(
            is_novel_overlap_text(
                "Well I had the cat as well and I have a spare one.",
                "Well, I have the cat as well, but, uh, I've got the spare one.",
                candidate_lang="en",
                primary_lang="en",
            )
        )

    def test_same_language_distinct_second_speaker_is_accepted(self):
        self.assertTrue(
            is_novel_overlap_text(
                "So this is just introductions for our kickoff meeting.",
                "We'll get around to that later. My name is Chiara and I'm the marketing expert.",
                candidate_lang="en",
                primary_lang="en",
            )
        )

    def test_short_filler_or_fragment_is_rejected(self):
        self.assertFalse(
            is_novel_overlap_text(
                "um yeah okay",
                "Let's move on to the budget.",
                candidate_lang="en",
                primary_lang="en",
            )
        )
        self.assertFalse(
            is_novel_overlap_text(
                "on it",
                "No it really wouldn't be.",
                candidate_lang="en",
                primary_lang="en",
            )
        )

    def test_tiger_net_forward_shape_and_finite(self):
        import torch

        from core.components.overlap._tiger_arch import TigerNet

        net = TigerNet(
            out_channels=16,
            in_channels=32,
            num_blocks=1,
            upsampling_depth=2,
            att_n_head=2,
            att_hid_chan=2,
            win=640,
            stride=160,
            num_sources=2,
            sample_rate=16000,
        ).eval()
        with torch.no_grad():
            out = net(torch.randn(1, 1, 16000))
        self.assertEqual(tuple(out.shape), (1, 2, 16000))
        self.assertTrue(torch.isfinite(out).all())

    def test_separator_short_input_returns_empty(self):
        sep = TigerSeparator()
        sep._model = object()
        res = sep.separate(np.zeros(4000, dtype=np.float32))
        self.assertEqual(res.tracks, [])


if __name__ == "__main__":
    unittest.main()
