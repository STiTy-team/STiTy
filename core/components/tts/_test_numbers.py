import unittest

from core.components.tts.numbers import integer_words, spell_numbers


class NumberTests(unittest.TestCase):
    def check(self, lang, cases):
        for text, spoken in cases.items():
            self.assertEqual(spell_numbers(text, lang), spoken, text)

    def test_large_english_numbers_become_words(self):
        self.check(
            "en",
            {
                "We had 1,200 testers.": "We had one thousand two hundred testers.",
                "It costs $1,250.50.": "It costs one thousand two hundred fifty point five zero dollars.",
                "3,400,000 people": "three million four hundred thousand people",
                "₩5,000, please": "five thousand won, please",
                "¥10,000": "ten thousand yen",
                "$3.5 million": "three point five million dollars",
                "$50": "50 dollars",
                "10~15%": "10 to fifteen percent",
                "25000": "twenty-five thousand",
                "3.2%": "three point two percent",
                "The budget's 230 million anyway, so it's about a 10% increase.": (
                    "The budget's two hundred thirty million anyway, so it's about a ten percent increase."
                ),
            },
        )

    def test_large_korean_numbers_become_words(self):
        self.check(
            "ko",
            {
                "테스터가 1,200명 있었어요.": "테스터가 천이백 명 있었어요.",
                "12,500원이에요.": "만 이천오백 원이에요.",
                "한 2,300만 원 정도": "한 이천삼백만 원 정도",
                "110,000,000원": "일억 천만 원",
                "비용은 $50예요.": "비용은 50달러예요.",
                "1,250.5점": "천이백오십 점 오 점",
                "10~15% 정도": "10에서 십오 퍼센트 정도",
                "이자가 4.75%예요.": "이자가 사 점 칠오 퍼센트예요.",
                "0.5%": "영 점 오 퍼센트",
                "잠깐, 2억 3천이요?": "잠깐, 이억 삼천이요?",
                "1만 명, 450명": "1만 명, 450명",
            },
        )

    def test_what_is_not_a_large_amount_stays_as_written(self):
        for text in ("010-1234-5678", "Galaxy S2100", "3:30", "450", "v1.2.3000", "007"):
            for lang in ("en", "ko"):
                self.assertEqual(spell_numbers(text, lang), text)
        self.assertEqual(spell_numbers("1,200人", "ja"), "1,200人")

    def test_english_years_are_read_in_pairs(self):
        self.check(
            "en",
            {
                "in 1998": "in nineteen ninety-eight",
                "Um, 2015.": "Um, twenty fifteen.",
                "2005, 2000": "two thousand five, two thousand",
                "1905 or 1900": "nineteen oh five or nineteen hundred",
                "1500 people": "fifteen hundred people",
            },
        )

    def test_short_money_suffixes(self):
        self.check(
            "en",
            {
                "$3.5M or $20k": "three point five million dollars or 20 thousand dollars",
                "$5bn.": "5 billion dollars.",
                "$1": "1 dollar",
                "$1-2": "$1-2",
                "$5x": "$5x",
            },
        )
        self.check("ko", {"$20k는": "이만 달러는", "$1.25M": "백이십오만 달러", "$5는": "5달러는"})

    def test_korean_pieces_are_not_trillions(self):
        self.check("ko", {"피자 2조각": "피자 2조각", "2조 원": "이조 원"})

    def test_group_edges(self):
        self.assertEqual(integer_words(1_000_001, "en"), "one million one")
        self.assertEqual(integer_words(10_000, "ko"), "만")
        self.assertEqual(integer_words(100_010_000, "ko"), "일억 일만")


if __name__ == "__main__":
    unittest.main()
