"""M8 Fast Probe: Meaning-Relevant Beam Divergence (D) using resident FastHyMTEngine FP8
forced teacher-forced NLL scoring (0 extra VRAM, ~15 ms target).
Tests whether semantic cross-beam divergence |NLL(tgt1|beam1) - NLL(tgt1|beam2)| separates
harmless flicker/spelling/dialect variants from true meaning flips (negation, number, lexical).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer
from core.translator.fast_hymt import FastHyMTEngine
from core.pipeline.divergence import classify_divergence

MODEL_ID = "tencent/Hy-MT2-1.8B"

# Curated realistic Korean/English beam1-vs-beam2 pairs covering harmless flicker vs meaning flips
PROBE_PAIRS = [
    # Harmless (label=0): punctuation, spacing, filler, mild spelling/dialect
    ("harmless_punct", 0, "오늘 회의 몇 시예요?", "오늘 회의 몇 시예요.", "What time is the meeting today?"),
    ("harmless_space", 0, "할 수 있어요.", "할수 있어요.", "I can do it."),
    ("harmless_filler", 0, "음, 내일 오전 열 시에 봐요.", "내일 오전 열 시에 봐요.", "See you tomorrow at 10 AM."),
    ("harmless_variant", 0, "그거 괜찮은 것 같아요.", "그거 괜찮은 거 같아요.", "I think that looks fine."),
    ("harmless_en_punct", 0, "Yeah, I think so too.", "Yeah I think so, too.", "네, 저도 그렇게 생각해요."),
    ("harmless_en_filler", 0, "Uh, let's start the meeting now.", "Let's start the meeting now.", "자, 이제 회의를 시작합시다."),
    ("harmless_ko_dialect", 0, "부산 가시면 거기 꼭 드세요.", "부산 가시믄 거기 꼭 드이소.", "If you go to Busan, definitely try it there."),
    ("harmless_en_case", 0, "See you on Monday morning.", "see you on monday morning.", "월요일 아침에 봬요."),
    # Meaning flips (label=1): negation, number, entity, lexical contradiction
    ("flip_neg_ko", 1, "내일 회의에 갈게요.", "내일 회의에 안 갈게요.", "I will go to the meeting tomorrow."),
    ("flip_neg_en", 1, "It is a critique.", "It is not a critique.", "그건 비판입니다."),
    ("flip_num_ko", 1, "총 2명 예약했습니다.", "총 5명 예약했습니다.", "I booked for 2 people in total."),
    ("flip_num_en", 1, "We launch on November 3rd.", "We launch on November 13th.", "11월 3일에 출시합니다."),
    ("flip_entity_ko", 1, "김태호로 예약했습니다.", "박태호로 예약했습니다.", "The reservation is under Kim Tae-ho."),
    ("flip_entity_en", 1, "Are you from Belgium?", "Are you Belgian?", "벨기에에서 오셨나요?"),
    ("flip_lex_ko", 1, "삼겹살 2인분 주세요.", "목살 2인분 주세요.", "Two servings of pork belly, please."),
    ("flip_lex_en", 1, "Please push the deadline forward.", "Please push the deadline back.", "마감일을 앞당겨 주세요."),
]


def make_prompt(tok, src: str, tgt_lang: str) -> list[int]:
    prompt = f"Translate the following segment into {tgt_lang}, without additional explanation.\n\n{src}"
    res = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
    return list(res["input_ids"]) if hasattr(res, "keys") and "input_ids" in res else list(res)


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    t_load = time.perf_counter()
    eng = FastHyMTEngine(MODEL_ID, device="cuda", max_seq_len=512)
    torch.cuda.empty_cache()
    peak_mib = torch.cuda.max_memory_allocated() / 1048576
    print(f"Loaded FastHyMTEngine FP8 in {time.perf_counter()-t_load:.1f}s (peak={peak_mib:.0f} MiB)")

    # Warmup
    p0 = make_prompt(tok, "안녕하세요.", "English")
    t0_ids = tok.encode("Hello.", add_special_tokens=False)
    eng.score_nll(p0, t0_ids)
    torch.cuda.synchronize()

    rows = []
    sem_scores = []
    lex_scores = []
    labels = []
    lat_ms = []
    for name, label, b1, b2, tgt_ref in PROBE_PAIRS:
        tgt_lang = "Korean" if any("\uac00" <= c <= "\ud7a3" for c in tgt_ref) else "English"
        p1 = make_prompt(tok, b1, tgt_lang)
        p2 = make_prompt(tok, b2, tgt_lang)
        t_ids = tok.encode(tgt_ref, add_special_tokens=False)
        t_start = time.perf_counter()
        nll1 = eng.score_nll(p1, t_ids)
        nll2 = eng.score_nll(p2, t_ids)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t_start) * 1000.0
        d_sem = abs(nll2 - nll1)
        lex = classify_divergence(b1.split(), b2.split())
        sem_scores.append(d_sem)
        lex_scores.append(lex.score)
        labels.append(label)
        lat_ms.append(ms)
        rows.append({
            "name": name,
            "label": label,
            "nll1": round(nll1, 4),
            "nll2": round(nll2, 4),
            "d_semantic": round(d_sem, 4),
            "lex_kind": lex.kind,
            "lex_score": lex.score,
            "ms": round(ms, 2),
        })
        print(f"  [{label}] {name:20s} d_sem={d_sem:.4f} (nll {nll1:.2f}->{nll2:.2f}) lex={lex.kind}:{lex.score:.2f} {ms:.1f}ms")

    # Hybrid score = normalized d_sem + lex_score
    sem_arr = [min(1.0, s / 0.8) for s in sem_scores]
    hyb_scores = [0.55 * s + 0.45 * l for s, l in zip(sem_arr, lex_scores)]
    peak_after = torch.cuda.max_memory_allocated() / 1048576

    report = {
        "n_pairs": len(rows),
        "mean_pair_ms": round(sum(lat_ms) / len(lat_ms), 2),
        "extra_vram_mib": round(peak_after - peak_mib, 1),
        "total_vram_mib": round(peak_after, 1),
        "auroc_semantic_nll_only": auroc(sem_scores, labels),
        "auroc_lexical_classifier_only": auroc(lex_scores, labels),
        "auroc_hybrid_sem_plus_lex": auroc(hyb_scores, labels),
        "harmless_mean_d_sem": round(sum(s for s, y in zip(sem_scores, labels) if y == 0) / 8, 4),
        "flip_mean_d_sem": round(sum(s for s, y in zip(sem_scores, labels) if y == 1) / 8, 4),
        "rows": rows,
    }
    print("\nSUMMARY:", json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    out = ROOT / "agent/logs/m8_divergence_probe.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
