from core.pipeline.commit_controller import draft_source


def test_pending_words_join_the_draft_except_the_live_edge():
    assert draft_source("그리고 이모가 폴란드에서", "한국어 선생님을 하", 4) == "그리고 이모가 폴란드에서 한국어 선생님을"


def test_draft_stops_at_the_sentence_that_will_be_committed():
    assert draft_source("I think it is", "fine. And then we", 4) == "I think it is fine."


def test_short_sentences_stay_with_the_next_one():
    assert draft_source("네.", "그럼 저희가 다시", 4) == "네. 그럼 저희가"


def test_without_pending_words_nothing_changes():
    assert draft_source("one two three four five", "", 4) == "one two three four five"
