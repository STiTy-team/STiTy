import asyncio
import unittest
from unittest import mock

from core.components.translation import spoken_form
from core.components.translation.spoken_form import SpokenForm, is_safe


class IsSafeTest(unittest.TestCase):
    def test_keeps_a_shorter_line_with_the_same_facts(self):
        self.assertTrue(is_safe("어, 그러니까 물냉 셋, 비냉 둘로 할게요.", "물냉 셋, 비냉 둘로 할게요."))
        self.assertTrue(is_safe("스타일이나 화장 같은 것도요?", "스타일이나 화장도요?"))

    def test_refuses_a_changed_line(self):
        for line, short in (
            ("어, 그러니까 물냉 셋, 비냉 둘로 할게요.", "물냉 둘, 비냉 둘로 할게요."),
            ("세 번 데이트하면 상대방이 알아요.", "데이트하면 상대가 알아요."),
            ("데이트하면 상대방이 금방 알아요.", "세 번이면 금방 알아요."),
            ("그 생선 살아 있는 거예요?", "그 생선 살아 있어요."),
            ("네, 그래서 좋아요.", "네, 그래서 정말로 좋아요."),
            ("네, 그래서 좋아요.", "..."),
            ("네, 그래서 좋아요.", ""),
            ("식사 전에는 절대 드시면 안 됩니다.", "식사 전에 드세요."),
            ("아직 계약서에 서명하지 않았습니다.", "계약서에 서명했습니다."),
            ("그러니까 환불이 불가능하다는 거예요.", "죄송합니다."),
            ("회의는 내일 오전 10시에 시작해요.", "회의는 오후 10시에 시작해요."),
            ("거기까지 한 3시간 정도 걸려요.", "거기까지 3분 정도 걸려요."),
            ("가격은 그러니까 5만 원이에요.", "가격은 5만 달러예요."),
            ("오늘 아침은 영하 15도였어요.", "오늘 아침은 15도였어요."),
            ("우리 열두 시 반에 만나요.", "우리 열두 시에 만나요."),
            ("어른 3명이랑 아이 5명이에요.", "어른 5명, 아이 3명이에요."),
            ("제 번호는 010-1234-5678이에요.", "이게 제 번호예요."),
            ("그러니까 이건 정말 중요해요.", "이건 중요해요.\n(짧게)"),
        ):
            with self.subTest(short=short):
                self.assertFalse(is_safe(line, short))


class SpokenFormTest(unittest.IsolatedAsyncioTestCase):
    def form(self, chat):
        form = SpokenForm({"model": "m", "local_fallback": {"model": "never"}})
        form._api._chat = mock.AsyncMock(side_effect=chat)
        return form

    async def test_returns_the_short_line(self):
        form = self.form(lambda *_: " 네, 그래서요. ")
        self.assertEqual(await form.shorten("그러니까, 네, 그래서요.", "ko"), "네, 그래서요.")

    async def test_never_loads_the_local_model(self):
        self.assertIsNone(self.form(None)._api._fallback_cfg)

    async def test_short_lines_and_other_languages_cost_nothing(self):
        form = self.form(lambda *_: "x")
        self.assertIsNone(await form.shorten("네, 맞아요.", "ko"))
        self.assertIsNone(await form.shorten("This is a fairly long English line.", "en"))
        form._api._chat.assert_not_awaited()

    async def test_an_error_or_a_late_answer_keeps_the_full_line(self):
        async def late(*_):
            await asyncio.sleep(5)

        with mock.patch.object(spoken_form, "ANSWER_WITHIN_SEC", 0.01):
            self.assertIsNone(await self.form(late).shorten("그러니까, 네, 그래서요.", "ko"))
        self.assertIsNone(await self.form(RuntimeError("down")).shorten("그러니까, 네, 그래서요.", "ko"))


if __name__ == "__main__":
    unittest.main()
