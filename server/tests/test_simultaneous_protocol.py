import asyncio
import unittest

from core.components.registry import Partial, Transcribed, Translated
from core.pipeline.revise import RevisingTranslationProcessor

from app.api.v1.schema.conversation import FinalMessage, PartialMessage
from app.models.conversation.events import ConversationEvent, FinalOutput, PartialTranscript, SegmentId, SegmentTimeline
from app.models.conversation.feed import Inbox
from app.models.conversation.participant import Participant


class _FakeMT:
    def __init__(self, replies: dict[tuple[str, str], str]):
        self.replies = replies

    def start(self, **_):
        pass

    async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
        return self.replies[(text, prefix)], source_lang or "ko"


class SimultaneousServerProtocolTest(unittest.TestCase):
    def test_timeline_keeps_nonempty_mid_sentence_lcp_and_early_commits(self):
        tl = SegmentTimeline("conv-1")
        lcp = Translated(
            original="",
            translation="Yesterday I went to a cafe,",
            language="ko",
            target_lang="en",
            commit_reason="lcp",
            decision_audio_sec=2.0,
            committed_elapsed_sec=2.1,
        )
        empty = Translated(
            original="",
            translation="",
            language="ko",
            target_lang="en",
            commit_reason="lcp",
            decision_audio_sec=2.0,
            committed_elapsed_sec=2.1,
        )
        ev = tl.stamp(lcp, 0.0, 2.0)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.record.translation, "Yesterday I went to a cafe,")
        self.assertIsNone(tl.stamp(empty, 0.0, 2.0))

    def test_delivery_routes_lcp_early_and_unclear_cleanly(self):
        p = Participant(id="p1", inbox=Inbox(), lang="en", target_lang="ko")
        seg = SegmentId("conv-1", 1)

        src_partial = ConversationEvent(seg, Partial(text="어제 카페에", language="ko", seq=1), 0.0, 1.0)
        out_src = p.delivery.accept(src_partial)
        self.assertEqual(len(out_src), 1)
        self.assertIsInstance(out_src[0], PartialTranscript)
        msg_src = PartialMessage.of(out_src[0]).encode()
        self.assertNotIn("translation", msg_src)
        self.assertNotIn("committedTranslation", msg_src)

        lcp = ConversationEvent(
            SegmentId("conv-1", 2),
            Translated(
                original="",
                translation="Yesterday I went to a cafe,",
                language="ko",
                target_lang="en",
                commit_reason="lcp",
                decision_audio_sec=2.0,
                committed_elapsed_sec=2.1,
            ),
            0.0,
            2.0,
        )
        out_lcp = p.delivery.accept(lcp)
        self.assertEqual(len(out_lcp), 1)
        self.assertIsInstance(out_lcp[0], FinalOutput)
        self.assertEqual(out_lcp[0].commit_reason, "lcp")

        tr_ev = ConversationEvent(
            SegmentId("conv-1", 3),
            Transcribed(
                original="아이고.",
                language="ko",
                commit_reason="dot",
                decision_audio_sec=3.0,
                committed_elapsed_sec=3.1,
            ),
            2.0,
            3.0,
        )
        self.assertEqual(p.delivery.accept(tr_ev), [])
        unclear_ev = ConversationEvent(
            SegmentId("conv-1", 3),
            Translated(
                original="아이고.",
                translation="Oh dear.",
                language="ko",
                target_lang="en",
                commit_reason="dot",
                decision_audio_sec=3.0,
                committed_elapsed_sec=3.1,
                unclear=True,
            ),
            2.0,
            3.0,
        )
        out_final = p.delivery.accept(unclear_ev)
        self.assertEqual(len(out_final), 1)
        self.assertTrue(out_final[0].unclear)
        encoded = FinalMessage.of(out_final[0]).encode()
        self.assertTrue(encoded["unclear"])
        self.assertEqual(encoded["commitReason"], "dot")

    def test_end_to_end_revising_translation_processor_streams_provisional_lcp_and_final(self):
        c1 = "제가 어제 친구들이랑 연세대에 갔는데"
        full = f"{c1} 사람이 너무 많았어요."
        mt = _FakeMT(
            {
                ("제가 어제 친구들이랑 연세대에", ""): "Yesterday I went to Yonsei with friends",
                (c1, ""): "Yesterday I went to Yonsei with friends,",
                (full, "Yesterday I went to Yonsei with friends,"): "and it was way too crowded.",
            }
        )
        proc = RevisingTranslationProcessor(
            {"translation": mt},
            settings={
                "min_src_words": 3,
                "src_step_words": 1,
                "force_prefix": True,
                "draft_pending": True,
                "clause_emit": True,
                "clause_min_words": 4,
            },
        )
        proc.start(languages=["ko", "en"], target_lang="en")

        p = Participant(id="p1", inbox=Inbox(), lang="en", target_lang="ko")
        tl = SegmentTimeline("conv-2")

        async def run():
            out1 = await proc.process(
                Partial(
                    text="제가 어제 친구들이랑 연세대에",
                    language="ko",
                    seq=1,
                    confirmed="제가 어제 친구들이랑 연세대에",
                    pending="",
                    decode_step=1,
                )
            )
            out2 = await proc.process(
                Partial(
                    text=f"{c1} 사람이",
                    language="ko",
                    seq=2,
                    confirmed=c1,
                    pending="사람이",
                    decode_step=2,
                )
            )
            tr = Transcribed(
                original=full,
                language="ko",
                commit_reason="dot",
                decision_audio_sec=4.0,
                committed_elapsed_sec=4.1,
            )
            ev_tr = tl.stamp(tr, 0.0, 4.0)
            p.delivery.accept(ev_tr)
            out3 = await proc.process(tr)
            return out1, out2, ev_tr, out3

        out1, out2, ev_tr, out3 = asyncio.run(run())
        self.assertEqual(len(out1), 1)
        self.assertIsInstance(out1[0], Partial)
        self.assertEqual(out1[0].translation, "Yesterday I went to Yonsei with friends")
        self.assertEqual(out1[0].target_lang, "en")

        lcp_out = [x for x in out2 if isinstance(x, Translated)]
        self.assertEqual(len(lcp_out), 1)
        self.assertEqual(lcp_out[0].commit_reason, "lcp")
        self.assertEqual(lcp_out[0].translation, "Yesterday I went to Yonsei with friends,")
        ev_lcp = tl.stamp(lcp_out[0], 0.0, 2.5)
        delivered_lcp = p.delivery.accept(ev_lcp)
        self.assertEqual(len(delivered_lcp), 1)
        self.assertEqual(delivered_lcp[0].translation, "Yesterday I went to Yonsei with friends,")

        part_out = [x for x in out2 if isinstance(x, Partial)]
        self.assertEqual(part_out[0].committed_translation, "Yesterday I went to Yonsei with friends,")
        msg_part = PartialMessage.of(PartialTranscript.of(ConversationEvent(ev_tr.segment, part_out[0], 0.0, 2.5))).encode()
        self.assertEqual(msg_part["committedTranslation"], "Yesterday I went to Yonsei with friends,")
        self.assertEqual(msg_part["targetLang"], "en")

        ev_final = ConversationEvent(ev_tr.segment, out3[0], ev_tr.started_at, ev_tr.ended_at)
        delivered_final = p.delivery.accept(ev_final)
        self.assertEqual(len(delivered_final), 1)
        self.assertEqual(delivered_final[0].translation, "and it was way too crowded.")

    def test_revising_processor_fires_early_speak_on_second_hearing_with_same_open_src(self):
        full = "어제 친구랑 카페에 갔어요."
        mt = _FakeMT({(full, ""): "I went to a cafe with my friend yesterday."})
        proc = RevisingTranslationProcessor(
            {"translation": mt},
            settings={
                "min_src_words": 4,
                "src_step_words": 1,
                "force_prefix": True,
                "draft_pending": True,
                "early_speak": True,
            },
        )
        proc.start(languages=["ko", "en"], target_lang="en")

        async def run():
            out1 = await proc.process(
                Partial(
                    text=full,
                    language="ko",
                    seq=1,
                    confirmed="어제 친구랑",
                    pending="카페에 갔어요.",
                    decode_step=1,
                )
            )
            out2 = await proc.process(
                Partial(
                    text=full,
                    language="ko",
                    seq=2,
                    confirmed="어제 친구랑",
                    pending="카페에 갔어요.",
                    ready_end_eol="카페에 갔어요.",
                    vad_silence_sec=0.35,
                    decode_step=2,
                )
            )
            out3 = await proc.process(
                Transcribed(
                    original=full,
                    language="ko",
                    commit_reason="dot",
                    decision_audio_sec=3.0,
                    committed_elapsed_sec=3.1,
                )
            )
            return out1, out2, out3

        out1, out2, out3 = asyncio.run(run())
        self.assertEqual(len(out1), 1)
        self.assertIsInstance(out1[0], Partial)
        self.assertEqual(out1[0].translation, "I went to a cafe with my friend yesterday.")
        early = [x for x in out2 if isinstance(x, Translated)]
        self.assertEqual(len(early), 1)
        self.assertEqual(early[0].commit_reason, "early")
        self.assertEqual(early[0].translation, "I went to a cafe with my friend yesterday.")
        self.assertEqual(out3[0].translation, "")

    def test_revising_processor_prefetches_and_early_speaks_2_word_korean_sentence(self):
        full = "김태호로 예약했습니다."
        mt = _FakeMT({(full, ""): "I have a reservation under Kim Tae-ho."})
        proc = RevisingTranslationProcessor(
            {"translation": mt},
            settings={
                "min_src_words": 3,
                "src_step_words": 1,
                "force_prefix": True,
                "draft_pending": True,
                "sentence_slot": True,
                "early_speak": True,
            },
        )
        proc.start(languages=["ko", "en"], target_lang="en")

        async def run():
            out1 = await proc.process(
                Partial(
                    text=full,
                    language="ko",
                    seq=1,
                    confirmed="",
                    pending=full,
                    decode_step=1,
                )
            )
            out2 = await proc.process(
                Partial(
                    text=full,
                    language="ko",
                    seq=2,
                    confirmed="",
                    pending=full,
                    ready_end_eol=full,
                    vad_silence_sec=0.35,
                    decode_step=2,
                )
            )
            return out1, out2

        out1, out2 = asyncio.run(run())
        self.assertEqual(out1[0].translation, "I have a reservation under Kim Tae-ho.")
        early = [x for x in out2 if isinstance(x, Translated)]
        self.assertEqual(len(early), 1)
        self.assertEqual(early[0].commit_reason, "early")
        self.assertEqual(early[0].translation, "I have a reservation under Kim Tae-ho.")

    def test_all_three_production_profiles_load_cleanly_for_server_deployment(self):
        from core import config as core_config
        from core.pipeline import pipelines
        from core.pipeline.revise import RevisingCascadePipeline

        profiles = [
            "asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm2_sguard_beam2_reg_ctx2_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try09_uend_wafer_hop05a3_rehear_ahead_fastbf16_mm15b2_fharv_spec_espeak_cemit_s1_mid20_eol03",
            "asr.cohere-2b+mt.deepseek-v4.1-flash_prod_hybrid_fp8_fm2_ctx2_mid20_eol03_fb4bit",
            "asr.cohere-2b+mt.hy-mt2-1.8b_lid_ep0_fm2_sguard_beam2_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_uend_hop05a3_rehear_ahead_fastfp8_mm15b2_fharv_spec_espeak_cemit_s1_mid20_eol03_local4bit",
        ]
        for name in profiles:
            cfg = core_config.load_pipeline(name)
            self.assertEqual(cfg.pipeline.name, "cascade:revise")
            cls = pipelines.get(cfg.pipeline.name)
            self.assertIs(cls, RevisingCascadePipeline)
            self.assertEqual(len(cls.STAGES), 2)
            self.assertIs(cls.STAGES[1].processor, RevisingTranslationProcessor)


if __name__ == "__main__":
    unittest.main()
