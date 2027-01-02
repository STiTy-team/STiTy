import unittest

from core.components.tts.spoken_text import spoken_text


class SpokenTextTests(unittest.TestCase):
    def check(self, lang, cases):
        for text, spoken in cases.items():
            self.assertEqual(spoken_text(text, lang), spoken, text)

    def test_english_money_dates_and_times(self):
        self.check(
            "en",
            {
                "It's $12.50.": "It's twelve dollars and fifty cents.",
                "$0.99 or $1.01": "ninety-nine cents or one dollar and one cent",
                "$1,250.00": "one thousand two hundred fifty dollars",
                "€300 and £45": "300 euros and 45 pounds",
                "by 2026-10-15.": "by October 15th, twenty twenty-six.",
                "on Nov. 3rd": "on November 3rd",
                "at 3:30 PM, 11:05 or 9:00": "at three thirty PM, eleven oh five or nine o'clock",
                "from 15:00 to 9:00 a.m.": "from three PM to nine AM",
            },
        )

    def test_english_phone_numbers_units_and_short_forms(self):
        self.check(
            "en",
            {
                "It's 010-1234-5678.": "It's zero one zero, one two three four, five six seven eight.",
                "5km, 10 min, 23.5 kg": "5 kilometers, 10 minutes, twenty-three point five kilograms",
                "It was -5°C.": "It was minus 5 degrees Celsius.",
                "100 km/h": "100 kilometers per hour",
                "Smith vs. Lee, No. 7": "Smith versus Lee, number 7",
                "Want some? No. 3 is enough.": "Want some? No. 3 is enough.",
                "No—not the 4th — the 3rd": "No, not the 4th, the 3rd",
                "10–15 people": "10 to 15 people",
                "Q&A": "Q and A",
                "emma@brightline.io": "emma@brightline dot io",
            },
        )

    def test_korean_counts_use_korean_numbers(self):
        self.check(
            "ko",
            {
                "3시 30분": "세 시 30분",
                "12시간": "열두 시간",
                "27살, 20명": "스물일곱 살, 스무 명",
                "1번째, 2번째": "첫 번째, 두 번째",
                "1시리즈 제3권": "1시리즈 제3권",
                "영하 -5°C": "영하 5 도",
                "사과 5개랑 2병": "사과 다섯 개랑 두 병",
                "15시": "15시",
                "3개월, 2병원, 50달러": "3개월, 2병원, 50달러",
                "2.5시간": "이 점 오 시간",
            },
        )

    def test_korean_dates_phone_numbers_units_and_letters(self):
        self.check(
            "ko",
            {
                "010-9876-5432예요": "공일공, 구팔칠육, 오사삼이예요",
                "119에 전화, 112 신고, 119명": "일일구에 전화, 일일이 신고, 119명",
                "2026-10-06": "이천이십육 년 시월 6일",
                "6월 10일, 16월": "유월 10일, 16월",
                "11:05에": "열한 시 5분에",
                "5km쯤, 84㎡": "5 킬로미터쯤, 84 제곱미터",
                "-5℃, 100km/h": "영하 5 도, 시속 100 킬로미터",
                "KTX 말고 SRT": "케이티엑스 말고 에스알티",
                "OK, €800": "오케이, 800유로",
                "emma@naver.com": "emma 골뱅이 naver 닷 com",
                "진짜요ㅋㅋㅋ": "진짜요",
            },
        )

    def test_what_has_no_rule_stays_as_written(self):
        for text in ("Yes.", "Route 66", "a 2-1 win", "well-known"):
            self.assertEqual(spoken_text(text, "en"), text)
        for text in ("네.", "3번이요.", "Michael이랑"):
            self.assertEqual(spoken_text(text, "ko"), text)
        self.assertEqual(spoken_text("3時30分 1,200人", "ja"), "3時30分 1,200人")


if __name__ == "__main__":
    unittest.main()
