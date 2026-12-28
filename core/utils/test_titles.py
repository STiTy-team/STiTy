import pytest

from core.components.transcription.cohere import transcriber as cohere
from core.components.transcription.cohere.test_language import transcriber
from core.pipeline import commit_controller
from core.utils import turns

RULES = [turns.SENTENCE_END, cohere.SENTENCE_END, commit_controller.SENTENCE_END]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("word", ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "(Mr.", "Thanks, Mr."])
def test_a_title_does_not_end_a_sentence(rule, word):
    assert not rule.search(word)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("word", ["him.", "Mr?", "PMs.", "HDr.", "mr.", "네.", "Kim!", "好。", "U.S."])
def test_other_words_still_end_one(rule, word):
    assert rule.search(word)


def test_a_title_stays_with_its_name():
    t = transcriber(["ko", "en"], min_commit_words=2)
    t._take({"final": "Yes, sir. Is that Mr.", "pending": "Kim?", "language": "en"})
    t._commit_to_last_sentence_end()
    assert [c.original for c in t.out] == ["Yes, sir."]
    t._take({"final": "Kim?", "pending": "", "language": "en"})
    t._commit_to_last_sentence_end()
    assert [c.original for c in t.out] == ["Yes, sir.", "Is that Mr. Kim?"]


def test_a_title_is_still_shown_when_the_speaker_stops_there():
    t = transcriber(["ko", "en"], min_commit_words=2)
    t._take({"final": "Thank you, Mr.", "pending": "", "language": "en"})
    t._commit_to_last_sentence_end()
    assert t.out == []
    t._commit(t.confirmed, "vad", t.confirmed_languages)
    assert [c.original for c in t.out] == ["Thank you, Mr."]


def test_the_draft_goes_on_past_a_title():
    assert commit_controller.draft_source("I told Mr. Kim", "about it", 2) == "I told Mr. Kim about"
