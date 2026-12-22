from core.utils.turns import language_turns


def turns(text):
    words = text.split()
    edges = [0, *language_turns(words), len(words)]
    return [" ".join(words[a:b]) for a, b in zip(edges, edges[1:])]


def test_two_speakers_in_two_languages_are_separated():
    assert turns("고기는 제가 굽겠습니다. So what's good here?") == ["고기는 제가 굽겠습니다.", "So what's good here?"]
    assert turns("이모님 여기 주문할게요. Wait, 이모? Is she your aunt?") == [
        "이모님 여기 주문할게요.", "Wait, 이모? Is she your aunt?"]


def test_a_clause_change_needs_words_on_both_sides():
    assert len(turns("Because if you're adding another QA cycle, QA 한 사이클 더 돌리면 되니까")) == 2
    assert len(turns("Okay, 어, 감사합니다")) == 1


def test_embedded_english_stays_in_the_korean_sentence():
    for text in ["저도 comprehensive input으로 되게 유명한 영상 있잖아요.", "PPT 다시 한 번만 보내주시겠어요?",
                 "그래서 영어로는 input is king 이렇게 얘기를 했어.", "부산도 KTX로 두 시간 반 정도 걸리고요."]:
        assert turns(text) == [text]


def test_long_unpunctuated_runs_are_separated():
    assert len(turns("한 십 퍼센트 늘어나는 거죠 wait wait that is one right 원이요 원 달러면 저희 회사 망해요")) == 3


def test_one_language_is_never_cut():
    assert turns("Hello. How are you? Fine, thanks.") == ["Hello. How are you? Fine, thanks."]
