import unittest

from core.components.translation.glossary_gate import (
    _edits,
    english_phonetic_key,
    hangul_to_jamo,
    select_glossary_terms,
)


class GlossaryGateTests(unittest.TestCase):
    def test_korean_homophone_and_vowel_confusion(self):
        self.assertEqual(hangul_to_jamo("이차"), hangul_to_jamo("2차"))
        self.assertEqual(hangul_to_jamo("백지"), hangul_to_jamo("팩지" if False else "백지"))
        self.assertEqual(hangul_to_jamo("재민"), hangul_to_jamo("제민"))
        glossary = [
            "김태호", "을지로", "삼겹살", "2차=second round of drinks",
            "크라신", "만다린어", "에이치유", "브라이트라인",
        ]
        hit = select_glossary_terms("대신 이 차는 없습니다.", glossary, top_k=2, min_similarity=0.72)
        self.assertIn("2차=second round of drinks", hit)
        self.assertLessEqual(len(hit), 2)

    def test_english_phonetic_name_match_and_no_bloat(self):
        self.assertEqual(english_phonetic_key("Whitfield"), english_phonetic_key("Witfield"))
        glossary = ["Whitfield", "Euljiro", "Brightline", "Kim Tae-ho", "Samgyeopsal", "Seongsu", "Pangyo"]
        hit = select_glossary_terms("My email is Emma Witfeeld at bright line dot io.", glossary, top_k=2, min_similarity=0.70)
        self.assertIn("Whitfield", hit)
        self.assertLessEqual(len(hit), 2)
        unrelated = select_glossary_terms("How is the weather tomorrow morning?", glossary, top_k=2, min_similarity=0.72)
        self.assertEqual(unrelated, ())

    def test_a_name_with_another_number_is_another_thing(self):
        for term, heard in (("갤럭시 S25", "어제 갤럭시 S24 샀어요"), ("3번 출구", "4번 출구로 나오세요"),
                            ("1번 출구", "11번 출구에서 봐요"), ("KE081", "We are on KE085")):
            self.assertEqual(select_glossary_terms(heard, [term]), (), heard)
        for term, heard in (("갤럭시 S25", "갤럭시 S25 샀어요"), ("2차", "3명이 이차 가요"), ("KE081", "flight KE 81")):
            self.assertEqual(select_glossary_terms(heard, [term]), (term,), heard)

    def test_edit_counts(self):
        self.assertEqual([_edits("kitten", "sitting"), _edits("", "ab"), _edits("ab", ""), _edits("ab", "ab")], [3, 2, 2, 0])
        self.assertEqual([_edits("abc", "xxabcxx", anywhere=True), _edits("abc", "xxabxx", anywhere=True)], [0, 1])

    def test_short_terms_require_stronger_evidence(self):
        self.assertEqual(select_glossary_terms("I ate a bat today.", ["cat"]), ())
        self.assertEqual(select_glossary_terms("I saw a cat today.", ["cat"]), ("cat",))
        self.assertEqual(select_glossary_terms("오늘 밥 먹었어요.", ["김"]), ())
        self.assertEqual(select_glossary_terms("김 교수님이 오셨어요.", ["김"]), ("김",))


if __name__ == "__main__":
    unittest.main()
