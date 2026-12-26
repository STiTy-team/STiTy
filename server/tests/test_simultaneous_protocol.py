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

    async def close(self):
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
        self.assertNotIn("speaker", encoded)

        spk_ev = ConversationEvent(
            SegmentId("conv-1", 4),
            Translated(
                original="안녕하세요.",
                translation="Hello.",
                language="ko",
                target_lang="en",
                commit_reason="dot",
                decision_audio_sec=4.0,
                committed_elapsed_sec=4.1,
                speaker="Speaker 1",
            ),
            3.0,
            4.0,
        )
        p.delivery.accept(
            ConversationEvent(
                SegmentId("conv-1", 4),
                Transcribed("안녕하세요.", "ko", "dot", 4.0, 4.1, speaker="Speaker 1"),
                3.0,
                4.0,
            )
        )
        spk_out = p.delivery.accept(spk_ev)
        self.assertEqual(FinalMessage.of(spk_out[0]).encode()["speaker"], "Speaker 1")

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
            "asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_bf16_fm2_ctx2_mid20_eol03_lcut_bictx",
            "asr.cohere-2b+mt.deepseek-v4.1-flash_prod_hybrid_fp8_fm2_ctx2_mid20_eol03_fb4bit",
            "asr.cohere-2b+mt.hy-mt2-1.8b_prod_local_dual_triton_fp8_fm2_mid20_eol03",
        ]
        for name in profiles:
            cfg = core_config.load_pipeline(name)
            self.assertEqual(cfg.pipeline.name, "cascade:revise")
            cls = pipelines.get(cfg.pipeline.name)
            self.assertIs(cls, RevisingCascadePipeline)
            self.assertEqual(len(cls.STAGES), 2)
            self.assertIs(cls.STAGES[1].processor, RevisingTranslationProcessor)

    def test_stity_profile_overlays_load_all_three_production_configs(self):
        import os
        from unittest.mock import patch

        from app.config import load_config

        expected = {
            "cloud": "asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_bf16_fm2_ctx2_mid20_eol03_lcut_bictx",
            "hybrid": "asr.cohere-2b+mt.deepseek-v4.1-flash_prod_hybrid_fp8_fm2_ctx2_mid20_eol03_fb4bit",
            "local": "asr.cohere-2b+mt.hy-mt2-1.8b_prod_local_dual_triton_fp8_fm2_mid20_eol03",
        }
        for profile, expected_pipeline in expected.items():
            with patch.dict(os.environ, {"STITY_PROFILE": profile}, clear=False):
                cfg = load_config()
                self.assertEqual(cfg.pipeline_name, expected_pipeline)
                self.assertEqual(cfg.server.host, "0.0.0.0")
        for bad in ("nonexistent", "../application", "cloud/../../etc"):
            with patch.dict(os.environ, {"STITY_PROFILE": bad}, clear=False):
                with self.assertRaises(ValueError):
                    load_config()

    def test_health_service_reports_runtime_stats_and_degraded_breaker(self):
        from types import SimpleNamespace

        from app.config import load_config
        from app.models.conversation import Conversation
        from app.services.conversation.conversation import ConversationService
        from app.services.health import HealthService

        cfg = load_config()
        svc = ConversationService(cfg)
        health = HealthService(cfg)
        self.assertEqual(health.check(svc), "ok")
        self.assertEqual(
            health.runtime(svc),
            {
                "active_rooms": 0,
                "active_participants": 0,
                "transcription_workers": 0,
                "translation_workers": 0,
                "degraded_translators": 0,
                "fallback_calls": 0,
            },
        )
        conv = Conversation(id="ROOM01")
        conv.participants["p1"] = Participant(id="p1", inbox=Inbox(), lang="ko", target_lang="en")
        conv.transcription_worker = SimpleNamespace()
        conv.translation_workers["en"] = SimpleNamespace(degraded=True, fallback_calls=3)
        svc.conversations[conv.id] = conv
        self.assertEqual(health.check(svc), "degraded")
        self.assertEqual(
            health.runtime(svc),
            {
                "active_rooms": 1,
                "active_participants": 1,
                "transcription_workers": 1,
                "translation_workers": 1,
                "degraded_translators": 1,
                "fallback_calls": 3,
            },
        )

    def test_multi_target_room_fans_out_one_asr_to_two_revising_translation_workers(self):
        from app.models.conversation import Conversation
        from app.services.conversation.workers import TranslationWorker

        c1 = "제가 어제 친구들이랑 연세대에 갔는데"
        full = f"{c1} 사람이 너무 많았어요."
        mt_en = _FakeMT(
            {
                (c1, ""): "Yesterday I went to Yonsei University with my friends,",
                (full, ""): "Yesterday I went to Yonsei University with my friends, and there were so many people.",
                (full, "Yesterday I went to Yonsei University with my friends,"): "and there were so many people.",
            }
        )
        mt_ja = _FakeMT(
            {
                (c1, ""): "昨日友達と延世大学に行ったのですが、",
                (full, ""): "昨日友達と延世大学に行ったのですが、人がとても多かったです。",
                (full, "昨日友達と延世大学に行ったのですが、"): "人がとても多かったです。",
            }
        )
        opts = {
            "agree_k": 2,
            "mask_k": 2,
            "min_src_words": 3,
            "src_step_words": 1,
            "min_emit_words": 3,
            "clause_snap": True,
            "clause_emit": True,
            "clause_min_words": 4,
            "force_prefix": True,
            "draft_pending": True,
        }
        proc_en = RevisingTranslationProcessor(parts={"translation": mt_en}, settings=opts)
        proc_ja = RevisingTranslationProcessor(parts={"translation": mt_ja}, settings=opts)

        async def run():
            conv = Conversation(id="MULTI1")
            p_en = Participant(id="p-en", inbox=Inbox(), lang="en", target_lang="en")
            p_ja = Participant(id="p-ja", inbox=Inbox(), lang="ja", target_lang="ja")
            conv.add(p_en)
            conv.add(p_ja)
            w_en = TranslationWorker(conv, "en", proc_en)
            w_ja = TranslationWorker(conv, "ja", proc_ja)
            await asyncio.sleep(0.01)

            for seq, step in ((1, 1), (2, 2)):
                ev = conv.stamp(
                    Partial(
                        text=f"{c1} 사람이",
                        language="ko",
                        seq=seq,
                        confirmed="",
                        pending=f"{c1} 사람이",
                        decode_step=step,
                    ),
                    0.0,
                    float(step),
                )
                conv.publish(ev)
                await w_en.settle()
                await w_ja.settle()

            ev_fin = conv.stamp(
                Transcribed(original=full, language="ko", commit_reason="dot", decision_audio_sec=3.0, committed_elapsed_sec=3.1),
                0.0,
                3.0,
            )
            conv.publish(ev_fin)
            await w_en.settle()
            await w_ja.settle()
            await w_en.close()
            await w_ja.close()

            p_en.inbox.end()
            p_ja.inbox.end()

            async def collect_finals(p):
                finals = []
                while (msg := await p.inbox.get()) is not None:
                    if isinstance(msg, ConversationEvent):
                        for out in p.delivery.accept(msg):
                            if isinstance(out, FinalOutput):
                                finals.append((out.commit_reason, out.translation))
                return finals

            return await collect_finals(p_en), await collect_finals(p_ja)

        en_finals, ja_finals = asyncio.run(run())
        self.assertEqual(en_finals[0], ("lcp", "Yesterday I went to Yonsei University with my friends,"))
        self.assertEqual(en_finals[1], ("dot", "and there were so many people."))
        self.assertEqual(ja_finals[0], ("lcp", "昨日友達と延世大学に行ったのですが、"))
        self.assertEqual(ja_finals[1], ("dot", "人がとても多かったです。"))

    def test_room_topic_and_glossary_propagate_from_ws_schema_to_translation_workers(self):
        from types import SimpleNamespace

        from app.api.v1.schema.conversation import ConfigMessage, StartMessage
        from app.models.conversation import Conversation

        start = StartMessage.model_validate(
            {
                "type": "start",
                "lang": "ko",
                "targetLang": "en",
                "topic": "  Korean   business dinner \n in Seoul  ",
                "glossary": ["SRT", "  SRT ", "Suseo Station", "", "2차 (second round)"],
            }
        )
        self.assertEqual(start.topic, "Korean business dinner in Seoul")
        self.assertEqual(start.glossary, ["SRT", "Suseo Station", "2차 (second round)"])

        seen = []
        conv = Conversation(id="GLOSS1")
        conv.translation_workers["en"] = SimpleNamespace(
            update_context=lambda *, topic, glossary: seen.append((topic, glossary))
        )
        conv.set_context(topic=start.topic, glossary=start.glossary)
        self.assertEqual(seen[-1], ("Korean business dinner in Seoul", ("SRT", "Suseo Station", "2차 (second round)")))

        cfg_msg = ConfigMessage.model_validate({"type": "config", "glossary": ["Brightline"]})
        conv.set_context(topic=cfg_msg.topic, glossary=cfg_msg.glossary)
        self.assertEqual(seen[-1], ("Korean business dinner in Seoul", ("Brightline",)))

    def test_streaming_drafts_emit_incremental_partials_through_translation_worker(self):
        from app.models.conversation import Conversation
        from app.services.conversation.workers import TranslationWorker

        class _StreamingMT:
            def start(self, **_):
                pass

            async def close(self):
                pass

            async def translate(self, text, target_lang, source_lang=None, context=None, prefix="", on_delta=None):
                if on_delta is not None:
                    on_delta("We need")
                    await asyncio.sleep(0.05)
                    on_delta("We need to cut latency.")
                return "We need to cut latency.", source_lang or "ko"

        async def run():
            conv = Conversation(id="STRM01")
            p = Participant(id="p1", inbox=Inbox(), lang="en", target_lang="en")
            conv.add(p)
            proc = RevisingTranslationProcessor(
                parts={"translation": _StreamingMT()},
                settings={"min_src_words": 2, "stream_drafts": True},
            )
            worker = TranslationWorker(conv, "en", proc)
            await asyncio.sleep(0.01)
            conv.publish(
                conv.stamp(
                    Partial(
                        text="우리는 지연을 줄여야",
                        language="ko",
                        seq=1,
                        confirmed="우리는 지연을",
                        pending="줄여야",
                    ),
                    0.0,
                    1.0,
                )
            )
            await worker.settle()
            await worker.close()
            p.inbox.end()
            partials = []
            while (msg := await p.inbox.get()) is not None:
                if isinstance(msg, ConversationEvent):
                    for out in p.delivery.accept(msg):
                        if isinstance(out, PartialTranscript) and out.translation:
                            partials.append(out.translation)
            return partials

        streamed = asyncio.run(run())
        self.assertGreaterEqual(len(streamed), 2)
        self.assertEqual(streamed[0], "We need")
        self.assertEqual(streamed[-1], "We need to cut latency.")


if __name__ == "__main__":
    unittest.main()
