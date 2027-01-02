import asyncio
import threading
import unittest
from types import SimpleNamespace

from core.translator.local_translator import (
    HyMTTranslator,
    LLMTranslator,
    NLLBTranslator,
    TranslateGemmaTranslator,
    guess_lang_code,
    make_translator,
)


class GivenUpTest(unittest.TestCase):
    def test_a_translation_nobody_waits_for_is_not_made(self):
        translator, free, made = HyMTTranslator(quant="cpu_q4"), threading.Event(), []
        stopped = []

        def generate(prompt_ids, *_, given_up, **__):
            made.append(prompt_ids)
            stopped.append(given_up)
            free.wait(2)
            return prompt_ids

        translator._ensure_loaded = lambda: None
        translator._fast_engine = SimpleNamespace(generate=generate)
        translator._eos_ids = set()
        translator._build_prompt = lambda text, *_, **__: text
        translator._tokenizer = type(
            "Tokenizer",
            (),
            {
                "__call__": lambda _, text, **__: {"input_ids": text},
                "decode": lambda _, ids, **__: ids,
            },
        )()

        async def run():
            waiting = [
                asyncio.create_task(translator.translate(f"Line {i}.", "ko", "en")) for i in range(4)
            ]
            await asyncio.sleep(0.1)
            for task in waiting:
                task.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
            last = asyncio.create_task(translator.translate("Last.", "ko", "en"))
            await asyncio.sleep(0.05)
            free.set()
            return await last

        self.assertEqual(asyncio.run(run()), ("Last.", "en"))
        self.assertEqual(len(made), 2)
        self.assertEqual(made[-1], "Last.")
        self.assertTrue(stopped[0].is_set())


class LogTest(unittest.TestCase):
    def test_what_was_said_stays_out_of_the_log(self):
        translator = HyMTTranslator()
        translator._translate_sync = lambda *_, **__: "secret"
        said = "This line is long enough to be tried a second time."
        with self.assertLogs("core.translator.local_translator", "INFO") as logs:
            asyncio.run(translator.translate(said, "ko", "en", ["Before."]))
        self.assertNotIn("secret", "".join(logs.output))


class GuessLangTest(unittest.TestCase):
    def test_majority_script_handles_code_switching(self):
        self.assertEqual(guess_lang_code("Okay, uh, 감사합니다, everyone. Did I say that right?"), "en")
        self.assertEqual(guess_lang_code("그 Comprehensible Input은 혹시 어떻게 하다가 시작하게 되신 거예요?"), "ko")
        self.assertEqual(guess_lang_code("うん。"), "ja")

    def test_mixed_script_translation_routing(self):
        translator = LLMTranslator()
        calls = []

        def fake_sync(text, tgt, src, ctx, prefix=""):
            calls.append((src, tgt, text))
            if src == tgt:
                return text
            return f"<{src}->{tgt}>"

        translator._translate_sync = fake_sync
        # Korean with acronym stays Korean (no redundant MT).
        out, src = asyncio.run(translator.translate("PPT 다시 한 번만 보내주시겠어요?", "ko", ""))
        self.assertEqual((out, src), ("PPT 다시 한 번만 보내주시겠어요?", "ko"))
        # Korean + full English clause translates into Korean.
        out, src = asyncio.run(
            translator.translate("PDF 자료도 준비해 놨어요. Click the link down below.", "ko", "")
        )
        self.assertEqual((out, src), ("<en->ko>", "en"))
        # Mostly English + Korean word translates into both en and ko.
        out, src = asyncio.run(
            translator.translate("Okay, uh, 감사합니다, everyone. Did I say that right?", "ko", "")
        )
        self.assertEqual((out, src), ("<en->ko>", "en"))
        out, src = asyncio.run(
            translator.translate("Okay, uh, 감사합니다, everyone. Did I say that right?", "en", "")
        )
        self.assertEqual((out, src), ("<ko->en>", "ko"))


class DispatchTest(unittest.TestCase):
    def test_model_names_pick_their_prompt_format(self):
        cases = {
            "google/translategemma-4b-it": TranslateGemmaTranslator,
            "tencent/Hy-MT2-1.8B": HyMTTranslator,
            "Qwen/Qwen3.5-4B": LLMTranslator,
            "unsloth/gemma-3-4b-it": LLMTranslator,
            "facebook/nllb-200-distilled-600M": NLLBTranslator,
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertIs(type(make_translator(name)), expected)

    def test_quant_reaches_llm_backends(self):
        self.assertEqual(make_translator("tencent/Hy-MT2-1.8B", quant="none").quant, "none")


class HyMTPromptTest(unittest.TestCase):
    def test_no_system_message_and_card_instruction(self):
        messages = HyMTTranslator()._messages("안녕하세요.", "en", "ko")
        self.assertEqual(
            messages,
            [
                {
                    "role": "user",
                    "content": (
                        "Translate the following text into English. Note that you should only output "
                        "the translated result without any additional explanation:\n\n안녕하세요."
                    ),
                }
            ],
        )

    def test_context_goes_into_background_block(self):
        messages = HyMTTranslator()._messages(
            "네, 앉으세요.",
            "en",
            "ko",
            context=[
                {"text": "이 자리 비었나요?", "lang": "ko", "translation": "Is this seat free?"}
            ],
        )
        content = messages[0]["content"]
        self.assertTrue(
            content.startswith("[Background Information]\n- [Korean] 이 자리 비었나요?")
        )
        self.assertTrue(content.endswith("[Source Text]\n네, 앉으세요."))

    def test_braces_in_source_do_not_break_formatting(self):
        content = HyMTTranslator()._messages("{x} 값", "en", "ko")[0]["content"]
        self.assertTrue(content.endswith("{x} 값"))


class TranslateGemmaTest(unittest.TestCase):
    def test_structured_user_message_without_system(self):
        messages = TranslateGemmaTranslator()._messages("안녕", "en", "ko")
        self.assertEqual(
            messages,
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": "ko",
                            "target_lang_code": "en",
                            "text": "안녕",
                        }
                    ],
                }
            ],
        )

    def test_context_is_dropped(self):
        translator = TranslateGemmaTranslator()
        seen = []
        translator._translate_sync = lambda text, tgt, src, ctx: seen.append(ctx) or "Hi."
        result = asyncio.run(translator.translate("안녕.", "en", "ko", context=["앞 문장."]))
        self.assertEqual(result, ("Hi.", "ko"))
        self.assertEqual(seen, [[]])
        self.assertFalse(TranslateGemmaTranslator.SUPPORTS_CONTEXT)


class _Tokenizer:
    eos_token_id = 0

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **_):
        return "<bos>" + messages[-1]["content"]

    def __call__(self, text, **kwargs):
        import torch

        self.calls.append(kwargs)
        return {"input_ids": torch.tensor([[1, 2]])}

    def decode(self, ids, **_):
        return "Hello."


class _Model:
    def generate(self, **_):
        import torch

        return torch.tensor([[1, 2, 3]])


class TokenizationTest(unittest.TestCase):
    def test_template_bos_is_not_doubled(self):
        translator = LLMTranslator()
        translator._tokenizer, translator._model, translator._device = _Tokenizer(), _Model(), "cpu"
        self.assertEqual(translator._translate_sync("안녕.", "en", "ko"), "Hello.")
        self.assertIs(translator._tokenizer.calls[0]["add_special_tokens"], False)

    def test_lang_vocab_permutation_partitions_en_ko_and_other(self):
        from core.translator.fast_hymt import build_lang_vocab_permutation

        class FakeTok:
            all_special_ids = [0, 1]
            unk_token_id = 99
            vocab = ["<eos>", "<bos>", "Hello", "3:30", "café", "안녕", "하세요", "你好", "→", "<think>", "\ufffd"]

            def __len__(self):
                return len(self.vocab)

            def convert_tokens_to_ids(self, tok):
                return self.vocab.index(tok) if tok in self.vocab else None

            def decode(self, ids, skip_special_tokens=False):
                return self.vocab[ids[0]]

        perm, inv, en_end, ko_end = build_lang_vocab_permutation(FakeTok(), vocab_size=13)
        self.assertEqual(len(perm), 13)
        self.assertEqual(sorted(perm), list(range(13)))
        for orig_id, p_id in enumerate(inv):
            self.assertEqual(perm[p_id], orig_id)
        en_set = set(perm[:en_end])
        ko_set = set(perm[:ko_end])
        other_set = set(perm[ko_end:])
        # Special + ASCII + Latin + raw-byte fallback in EN
        self.assertTrue({0, 1, 2, 3, 4, 10}.issubset(en_set))
        # Hangul in KO (and not in EN)
        self.assertTrue({5, 6}.issubset(ko_set - en_set))
        # CJK, formatting markers, and padding rows in OTHER
        self.assertTrue({7, 8, 9, 11, 12}.issubset(other_set))


if __name__ == "__main__":
    unittest.main()
