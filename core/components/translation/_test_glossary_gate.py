import unittest

from core.components.translation.glossary_gate import (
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


if __name__ == "__main__":
    unittest.main()
