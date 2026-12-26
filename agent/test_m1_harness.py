"""Unit tests for M1 trace divergence & generalization evaluation harness."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from beam_divergence import classify_beam_divergence, summarize_divergence_records
from dump_risk_traces import compute_acoustic_telemetry
from eval_generalization import (
    compute_aurc,
    compute_auroc,
    compute_cpwer,
    compute_critical_errors,
    paired_bootstrap_ci,
)
import numpy as np


def test_beam_divergence_classes():
    assert classify_beam_divergence(["hello", "world."], ["hello", "world."])["kind"] == "identical"
    assert classify_beam_divergence(["Hello,", "world."], ["hello", "world"])["kind"] == "punct_case"
    assert classify_beam_divergence(["um", "hello", "world"], ["hello", "world"])["kind"] == "filler"
    neg = classify_beam_divergence(["I", "will", "go"], ["I", "will", "not", "go"], beam_diff=0.2)
    assert neg["kind"] == "negation" and neg["risk_tier"] == "high"
    num = classify_beam_divergence(["total", "is", "2000"], ["total", "is", "3000"], beam_diff=0.3)
    assert num["kind"] == "number" and num["risk_tier"] == "high"
    ent = classify_beam_divergence(["Meet", "Kim", "tomorrow"], ["Meet", "Park", "tomorrow"], beam_diff=0.4)
    assert ent["kind"] == "entity"
    lex = classify_beam_divergence(["I", "like", "apples"], ["I", "like", "oranges"], beam_diff=0.5)
    assert lex["kind"] == "lexical"


def test_divergence_summary():
    recs = [
        {"scene": "s1", "utt": 0, "t_scene": 1.0, "beam1": [{"t": "Hello,"}], "beam2": ["hello"], "beam_diff": 0.1},
        {"scene": "s1", "utt": 0, "t_scene": 2.0, "beam1": [{"t": "2"}], "beam2": ["3"], "beam_diff": 0.2},
        {"loop_restart": True},
    ]
    s = summarize_divergence_records(recs)
    assert s["steps"] == 2
    assert s["counts_by_kind"]["punct_case"] == 1
    assert s["counts_by_kind"]["number"] == 1
    assert s["low_risk_share"] == 0.5


def test_cpwer_permutation_invariant():
    ref = {"S1": "hello world how are you", "S2": "good morning everyone"}
    hyp_swapped = {"Speaker 2": "hello world how are you", "Speaker 1": "good morning everyone"}
    assert compute_cpwer(ref, hyp_swapped) == 0.0
    hyp_err = {"Speaker 2": "hello earth how are you", "Speaker 1": "good morning everyone"}
    assert compute_cpwer(ref, hyp_err) == round(1 / 8, 4)


def test_aurc_and_auroc():
    # Perfect ranking: low risk has 0 error, high risk has 1 error
    res = compute_aurc([0.1, 0.2, 0.8, 0.9], [0.0, 0.0, 1.0, 1.0])
    assert res["mean_error"] == 0.5
    assert res["aurc"] < 0.25
    assert res["coverage_at_5pct_err"] == 0.5
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0


def test_critical_errors():
    rows = [
        {"src": "총 187,500원", "ref": "It is 187,500 won.", "mt": "It is 180,000 won."},
        {"src": "안 가요", "ref": "I am not going.", "mt": "I am going."},
        {"src": "안녕하세요", "ref": "Hello.", "mt": ""},
        {"src": "네", "ref": "Yes.", "mt": "yes yes yes yes yes yes yes yes"},
    ]
    res = compute_critical_errors(rows, [{"type": "translated", "unclear": True}, {"type": "translated", "unclear": False}])
    assert res["number_mismatch_count"] == 1
    assert res["negation_flip_count"] == 1
    assert res["dropped_count"] == 1
    assert res["runaway_loop_count"] == 1
    assert res["unclear_rate"] == 0.5


def test_paired_bootstrap_and_acoustic():
    ci = paired_bootstrap_ci([0.70, 0.72, 0.68, 0.71], [0.75, 0.77, 0.73, 0.76], n_boot=200)
    assert ci["delta_mean"] == 0.05 and ci["ci95_low"] > 0.0
    silence = np.zeros(16000, dtype=np.float32)
    tel_sil = compute_acoustic_telemetry(silence)
    assert tel_sil["rms_db"] <= -90.0 and tel_sil["speech_frac"] == 0.0
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16000, dtype=np.float32) / 16000)
    tel_tone = compute_acoustic_telemetry(tone)
    assert -20.0 < tel_tone["rms_db"] < -10.0 and tel_tone["clip_frac"] == 0.0
