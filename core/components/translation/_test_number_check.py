import unittest

from core.components.translation.number_check import check_numbers, stated, with_digits

KEPT = [
    ("이 차 어디로 갈까요?", "Where should we go for the second round?"),
    ("한 번 먹어 봐요.", "Give it a try."),
    ("몇 분이세요?", "How many people are in your party?"),
    ("아, 열 나요.", "Oh, I have a fever."),
    ("리셋 버튼 눌러 주세요.", "Please press the reset button."),
    ("이 병은 뭐예요?", "What is this bottle?"),
    ("사원이에요.", "I'm an employee."),
    ("네, 분명히 그래요.", "Yes, definitely."),
    ("세월이 흘렀어요.", "Time went by."),
    ("만 오천 원이에요.", "It's 15,000 won."),
    ("이만 삼천 원입니다.", "That's 23,000 won."),
    ("오만 원이요.", "Fifty thousand won."),
    ("스물다섯 살이에요.", "I'm 25."),
    ("예산이 2억 3천이에요.", "The budget is 230 million."),
    ("12개월이요.", "A year."),
    ("2주 전에요.", "14 days ago."),
    ("30분 정도 걸려요.", "It takes about half an hour."),
    ("오후 세 시예요.", "It's 15:00."),
    ("1920년대였어요.", "It was the 1920s."),
    ("crash rate's down to three point two percent", "크래시율이 3.2%까지 떨어졌어요"),
    ("only about four-fifty were active", "450명 정도만 활동했어요"),
    ("it's the fifteenth", "15일이에요"),
    ("one or two people", "한두 명이요"),
    ("만 삼 년 됐어요.", "It's been three full years."),
    ("만 십팔 세 이상이요.", "18 and over."),
    ("이 만 원짜리 주세요.", "This 10,000 won one, please."),
    ("이 천 원은 뭐예요?", "What's this 1,000 won?"),
    ("열 두 시에 봐요.", "See you at twelve."),
    ("스물 다섯 살이에요.", "I'm 25."),
    ("twenty one-dollar bills", "1달러짜리 스무 장"),
    ("two hundred-dollar bills", "100달러짜리 두 장"),
    ("half seven people left", "일곱 명 중 절반이 떠났어요"),
    ("네 개가 짖어.", "Your dog is barking."),
    ("네 시간 괜찮아요.", "Yes, I have time."),
    ("저는 이천 시에 살아요.", "I live in Icheon."),
    ("군만두개 나왔어요?", "Are the fried dumplings out?"),
    ("7시 45분이요.", "Quarter to eight."),
    ("3만 오천 원이요.", "35,000 won."),
    ("2배로 늘었어요.", "It doubled."),
    ("50% 할인이요.", "Half price."),
    ("이틀 전이요.", "The day before yesterday."),
    ("at 15:40", "오후 3시 40분에요"),
    ("two and a half million", "250만이요"),
    ("five or six hundred", "오륙백이요"),
    ("Thanks a million!", "정말 고마워요!"),
    ("우리가 2대 0으로 이겼어요.", "We won two to zero."),
    ("저 열 한 번 재 주세요.", "Check my fever once, please."),
    ("내가 네 살 빼 줄게.", "I'll help you lose weight."),
    ("우리동네판이에요.", "It's our neighbourhood edition."),
    ("we ate half six on the plate", "접시에 있던 여섯 개 중 절반을 먹었어요"),
    ("백 열 두 명이요.", "112 people."),
    ("네, 010 1234 56780.", "Yes, 010 1234 5678."),
]
LOST = [
    ("그럼 물냉셋 비냉 둘로 할게요.", "Then two cold noodles, one with broth and one spicy.", 3),
    ("만 오천 원이에요.", "It's 50,000 won.", 15000),
    ("열흘 정도 걸렸어요.", "It took about two weeks.", 10),
    ("예산이 2억 3천만 원이에요.", "The budget is 23 million won.", 230_000_000),
    ("사 개월 동안요.", "For a month.", 4),
    ("by half three tomorrow", "내일 두시 반까지요", 3),
]


class NumberCheckTests(unittest.TestCase):
    def test_correct_translations_pass(self):
        for source, translation in KEPT:
            with self.subTest(source=source):
                self.assertTrue(check_numbers(source, translation).ok, check_numbers(source, translation))

    def test_lost_quantities_are_found(self):
        for source, translation, lost in LOST:
            with self.subTest(source=source):
                self.assertIn(lost, check_numbers(source, translation).missing)

    def test_numbers_are_written_as_digits(self):
        for text, written in [
            ("그럼 물냉셋 비냉 둘로 할게요.", "그럼 물냉 3 비냉 2로 할게요."),
            ("만 오천 원이에요.", "15000 원이에요."),
            ("소주 두 병에 맥주 세 병이요", "소주 2 병에 맥주 3 병이요"),
            ("by half three tomorrow", "by 3:30 tomorrow"),
            ("two kids and three dogs", "2 kids and 3 dogs"),
            ("열 두 시에 봐요", "12 시에 봐요"),
            ("만 삼 년 됐어요", "만 삼 년 됐어요"),
            ("half seven people left", "half 7 people left"),
            ("숫자가 없어요.", "숫자가 없어요."),
            ("전세 3억 5천이에요", "전세 3억 5천만이에요"),
            ("전세 3억 5천. 와.", "전세 3억 5천만. 와."),
            ("3억 5천만 원", "3억 5천만 원"),
            ("3억 5천 500원", "3억 5천 500원"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(with_digits(text), written)
                self.assertEqual(sorted(stated(with_digits(text))), sorted(stated(written)))


if __name__ == "__main__":
    unittest.main()
