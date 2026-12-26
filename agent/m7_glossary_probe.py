"""M7 Probe: verify phonetically-gated top-2 glossary retrieval across all 50 northstar devlong lines
plus noisy ASR homophones (prompt bloat reduction, entity/homophone recall, CPU latency).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.components.translation.glossary_gate import select_glossary_terms

ROOM_GLOSSARY = [
    "김태호=Kim Tae-ho",
    "을지로=Euljiro",
    "삼겹살=samgyeopsal",
    "목살=pork neck",
    "참이슬=Chamisul",
    "계란찜=steamed egg",
    "산낙지=live octopus",
    "물냉면=mul-naengmyeon (cold broth)",
    "비냉=bibim-naengmyeon (spicy)",
    "2차=second round of drinks",
    "Whitfield",
    "Brightline",
    "Emma",
    "Michael",
    "나우바인=Nowine",
    "앱스토어=App Store",
    "현지화=localization",
    "마감일=deadline",
]

HOMOPHONE_CASES = [
    ("대신 이 차는 아마 아 이 차 이 차 없습니다.", "2차=second round of drinks"),
    ("여기는 저희 나우바인데 손님한테 계산하게 하면", "나우바인=Nowine"),
    ("아, 성낙지 그거 맛있죠.", "산낙지=live octopus"),
    ("Emma dot Witfeeld at bright line dot io", "Whitfield"),
    ("물냉셋 비냉 둘로 할게요", "비냉=bibim-naengmyeon (spicy)"),
    ("오늘 김태호 부장님 오시나요?", "김태호=Kim Tae-ho"),
]


def main() -> None:
    run_p = ROOT / "bench/runs/northstar_ko+en-en_devlong/asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_bf16_fm2_ctx2_mid20_eol03_lcut_bictx_spk/comet_inputs.jsonl"
    srcs = [json.loads(l)["src"] for l in run_p.open() if l.strip()]

    t0 = time.perf_counter()
    injected_counts = []
    for s in srcs:
        hits = select_glossary_terms(s, ROOM_GLOSSARY, top_k=2)
        injected_counts.append(len(hits))
    ms_per_turn = (time.perf_counter() - t0) * 1000.0 / max(1, len(srcs))

    homophone_hits = 0
    details = []
    for src, target in HOMOPHONE_CASES:
        hits = select_glossary_terms(src, ROOM_GLOSSARY, top_k=2, min_similarity=0.70)
        ok = target in hits
        homophone_hits += int(ok)
        details.append({"src": src, "target": target, "hits": list(hits), "hit": ok})
        print(f"  [{'HIT' if ok else 'MISS'}] {src!r} -> {hits}")

    full_terms = len(ROOM_GLOSSARY)
    avg_terms = sum(injected_counts) / max(1, len(injected_counts))
    report = {
        "n_turns": len(srcs),
        "full_glossary_size": full_terms,
        "mean_injected_terms": round(avg_terms, 3),
        "prompt_term_reduction_pct": round((1.0 - avg_terms / full_terms) * 100.0, 1),
        "unrelated_zero_term_turns": sum(1 for c in injected_counts if c == 0),
        "cpu_ms_per_turn": round(ms_per_turn, 3),
        "homophone_recall": f"{homophone_hits}/{len(HOMOPHONE_CASES)}",
        "details": details,
    }
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    out = ROOT / "agent/logs/m7_glossary_probe.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
