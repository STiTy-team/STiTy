from types import SimpleNamespace

from core.components.transcription.cohere.transcriber import (
    CohereTranscriber,
    commit_language,
    confidence,
    dominant_language,
)
from core.components.transcription.cohere.worker import (
    choose_language,
    echo_free,
    ends_in_loop,
    find_gaps,
    is_real_speech,
    most_likely,
    tail_frames,
)


def transcriber(languages, detect=True, **settings):
    t = CohereTranscriber(
        CohereTranscriber.validate({"detect_language": detect, **settings}), cfg=SimpleNamespace()
    )
    t.start(languages=languages)
    return t


def test_most_likely_picks_highest_logprob():
    assert most_likely({"ko": -1.4, "en": -4.2}) == "ko"
    assert most_likely({"ko": -2.6, "en": -1.9, "de": -3.0}) == "en"


def test_choose_language_keeps_open_decoding_while_the_model_picks_a_configured_language():
    scores = {"ko": -0.02, "en": -5.9, "ja": -5.2}
    assert choose_language(scores, ["ko", "en"]) == ("ko", None)


def test_choose_language_constrains_decoding_when_the_model_picks_an_unconfigured_language():
    scores = {"ja": -0.01, "ko": -5.6, "en": -6.9, "zh": -7.0}
    assert choose_language(scores, ["ko", "en"]) == ("ko", "ko")
    assert choose_language(scores, ["en", "zh"]) == ("en", "en")


def test_dominant_language_counts_words_and_breaks_ties_by_latest():
    assert dominant_language(["ko", "ko", "en"], "") == "ko"
    assert dominant_language(["ko", "en"], "") == "en"
    assert dominant_language(["", ""], "ko") == "ko"
    assert dominant_language([], "") == ""


def test_commit_written_in_two_configured_alphabets_gets_no_language():
    mixed = "Because if you're adding another QA cycle, QA 한 사이클 더 돌리면 되니까"
    assert commit_language(mixed, ["en"] * 12, ["ko", "en"], "") == ""
    assert commit_language("Oh, 그럼요.", ["en", "en"], ["ko", "en"], "") == ""
    assert commit_language("네, 그럼요.", ["ko", "ko"], ["ko", "en"], "") == "ko"
    assert commit_language("Guten Tag, thank you.", ["de"] * 4, ["de", "en"], "") == "de"


def test_single_configured_language_is_never_dropped():
    assert commit_language("PPT 다시 보내주세요.", ["ko"] * 3, [], "ko") == "ko"


def test_candidates_only_with_setting_and_several_languages():
    assert transcriber(["ko", "en"]).candidates == ["ko", "en"]
    assert transcriber(["ko", "en"], detect=False).candidates == []
    assert transcriber(["en"]).candidates == []
    assert transcriber(["en"]).language == "en"


def test_commits_carry_the_language_of_their_words():
    t = transcriber(["ko", "en"])
    t._take({"final": "Thank", "pending": "you", "language": "ko"})
    t._take({"final": "you so much.", "pending": "", "language": "en"})
    t._commit_to_last_sentence_end()
    assert [(c.original, c.language) for c in t.out] == [("Thank you so much.", "en")]
    assert t.confirmed == "" and t.confirmed_languages == []


def test_dot_commit_splits_word_languages_with_the_words():
    t = transcriber(["ko", "en"])
    t._take({"final": "네 알겠습니다.", "pending": "", "language": "ko"})
    t._take({"final": "Thank you", "pending": "", "language": "en"})
    t._commit_to_last_sentence_end()
    assert [(c.original, c.language) for c in t.out] == [("네 알겠습니다.", "ko")]
    assert t.confirmed == "Thank you" and t.confirmed_languages == ["en", "en"]
    assert t.heard_language == "en"


def test_without_detection_language_stays_empty():
    t = transcriber(["ko", "en"], detect=False)
    t._take({"final": "네 알겠습니다.", "pending": "", "language": None})
    t._commit_to_last_sentence_end()
    assert [c.language for c in t.out] == [""]
    assert t.heard_language == ""


def test_tail_frames_keeps_the_last_seconds_of_encoder_frames():
    assert tail_frames(250, 20.0, 4.0) == 50
    assert tail_frames(250, 20.0, 0.0) == 250
    assert tail_frames(25, 2.0, 4.0) == 25
    assert tail_frames(250, 20.0, 0.01) == 1


def test_short_sentence_waits_for_the_next_one():
    t = transcriber(["ko", "en"], min_commit_words=3)
    t._take({"final": "Yes. I", "pending": "", "language": "en"})
    t._commit_to_last_sentence_end()
    assert t.out == [] and t.confirmed == "Yes. I"
    t._take({"final": "went home.", "pending": "", "language": "en"})
    t._commit_to_last_sentence_end()
    assert [c.original for c in t.out] == ["Yes. I went home."]
    assert t.confirmed == ""


def test_held_short_sentence_is_committed_at_the_flush():
    t = transcriber(["ko", "en"], min_commit_words=3)
    t._take({"final": "네.", "pending": "", "language": "ko"})
    t._commit_to_last_sentence_end()
    assert t.out == []
    t._commit(t.confirmed, "vad", t.confirmed_languages)
    assert [(c.original, c.commit_reason) for c in t.out] == [("네.", "vad")]


def test_without_minimum_short_sentences_commit_at_once():
    t = transcriber(["ko", "en"])
    t._take({"final": "Yes. I", "pending": "", "language": "en"})
    t._commit_to_last_sentence_end()
    assert [c.original for c in t.out] == ["Yes."]


def test_quant_setting_is_validated_and_defaults_unset():
    assert "quant" not in CohereTranscriber.validate({})
    assert CohereTranscriber.validate({"quant": "4bit"})["quant"] == "4bit"


def test_script_language_guard_overrides_stale_encoder_label_and_flags_foreign_script():
    assert commit_language("We get along. We vibe.", ["ko", "ko", "ko", "ko"], ["ko", "en"], "", script_guard=True) == "en"
    assert commit_language("안녕하세요.", ["en"], ["ko", "en"], "", script_guard=True) == "ko"
    assert commit_language("Okay, uh, 감사합니다, everyone.", ["ko", "ko"], ["ko", "en"], "", script_guard=True) == ""
    assert commit_language("うん。", ["en"], ["ko", "en"], "", script_guard=True) == ""


def test_num_beams_defaults_to_greedy():
    assert CohereTranscriber.validate({})["num_beams"] == 1
    assert CohereTranscriber.validate({"num_beams": 4})["num_beams"] == 4


def test_a_commit_reports_the_mean_token_logprob_of_its_own_words():
    t = transcriber(["ko", "en"], min_commit_words=2)
    t._take({"language": "en", "final": "I agree. But", "pending": "", "scores": [[-0.2, 1], [-0.4, 2], [-3.0, 1]]})
    t._commit_to_last_sentence_end()
    assert [(c.original, c.confidence) for c in t._drain()] == [("I agree.", -0.2)]
    assert t.confirmed_scores == [[-3.0, 1]]
    assert confidence([]) is None


def test_a_latin_word_keeps_a_latin_language_when_the_next_speaker_is_korean():
    t = transcriber(["ko", "en"], open_languages=True, min_commit_words=2)
    t._take({"language": "ko", "latin": "en", "final": "Mild is my friend.", "pending": ""})
    t._commit_to_last_sentence_end()
    assert [c.language for c in t._drain()] == ["en"]


def test_ends_in_loop_needs_a_long_exact_repeat():
    assert ends_in_loop([9, 9, 7] + [1, 2, 3, 4, 5] * 4)
    assert not ends_in_loop([1, 2, 3, 4, 5] * 3)
    assert not ends_in_loop([1, 2] * 4)
    assert not ends_in_loop([1, 2, 3, 4, 5] * 4 + [8])


def test_find_gaps_reports_only_new_words_after_a_long_hole():
    spans = [(1.5, 1.8), (1.9, 2.2), (4.0, 4.4), (4.5, 4.9)]
    assert find_gaps(spans, 0, 1.0) == [(0, 0.0, 1.5), (2, 2.2, 4.0)]
    assert find_gaps(spans, 1, 1.0) == [(2, 2.2, 4.0)]
    assert find_gaps(spans, 3, 1.0) == []


def test_echo_free_drops_edge_words_heard_twice():
    found = ["Okay,", "마이크", "씨", "He's"]
    assert found[echo_free(found, "okay", "he's")] == ["마이크", "씨"]
    assert found[echo_free(found, "", "")] == found
    assert ["Yes."][echo_free(["Yes."], "yes", "")] == []


def test_is_real_speech_wants_more_confidence_from_shorter_lines():
    assert is_real_speech("괜찮으세요? 에어컨 때문에.", -0.02)
    assert is_real_speech("Oh, thank you so much, this is lovely. Cheers.", -0.43)
    assert not is_real_speech("Thank you.", -0.12)
    assert not is_real_speech("ハハハハ!", -0.03)
    assert not is_real_speech("あっとこっとこっとこ。", -0.35)
    assert not is_real_speech("", 0.0)
