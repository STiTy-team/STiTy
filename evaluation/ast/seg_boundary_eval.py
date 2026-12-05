#!/usr/bin/env python3
"""모델이 낸 `<SEG>` 위치를 판정기 참조 분절과 비교한다 (Boundary Prediction 평가).

참조는 판정기 라벨(`<SEG:점수>` 가 단어 사이마다 박힌 jsonl)에 점수 임계값 θ 를 걸어
만든다. 학습 데이터를 만들 때와 같은 규칙이다 — 점수 `>= θ` 인 자리만 경계.

예측은 둘 중 하나다.
  * `gen`   : ASR 모델에 오디오를 통째로 넣어 생성한 텍스트 (vLLM, 발화 단위, 오프라인).
              `--stream-chunk 1.0` 을 주면 청크 단위 스트리밍 디코딩으로 생성한다.
  * `--pred-ast` : 스트리밍 평가 서버 결과(test_ast.py 의 metric.json)의 커밋 조각
  * `label` : 다른 판정기 라벨 파일에 같은 θ 를 건 것 — 라벨러끼리의 일치도(천장)를 잴 때

비교는 **단어 위치** 로 한다. 경계 위치 p 는 "그 앞에 있는 단어 수" 다. 예측 텍스트는
ASR 오류가 섞이므로 참조 단어열과 difflib 으로 정렬한 뒤 예측 경계를 참조 위치로 옮긴다.
발화 끝 경계는 셈에서 뺀다 — 참조에는 항상 있고, 세면 Recall 이 부풀려진다.

지표 (허용 범위 k 단어마다)
  P  = 맞춘 예측 경계 / 예측 경계      R = 맞춘 참조 경계 / 참조 경계      F1
  맞춤은 거리 <= k 인 쌍을 가까운 것부터 일대일로 묶는다 (한 참조에 예측 둘이 붙지 않게).
  Boundary Deviation = 예측 경계마다 가장 가까운 참조 경계까지 단어 거리의 평균
                       (반대 방향, 참조 -> 가장 가까운 예측 도 같이 낸다)

오디오는 논문 AST 평가와 같은 것을 써야 한다. `build_manifest_covost2.py` 는 앞뒤 무음을
`librosa.effects.trim(top_db=30)` 으로 잘라 낸다. 학습 폴더의 원본 CommonVoice 클립은 그보다
중앙값 1.2초 길고, 첫 1초가 무음인 발화에서 평가 서버가 지어낸 문장을 `<SEG>` 와 함께 바로
커밋한다(실측: 원본 클립 스트리밍 F1 0.58, 트림 후 0.65). `--audio-dir` 에는 트림한 클립을 준다.
manifest 의 `duration` 도 실제 파일 길이와 맞아야 한다 — 클라이언트가 그만큼만 잘라 보낸다.

    # 1) 생성 (GPU). --model 은 절대 경로 — 상대 경로면 vLLM 이 HF 저장소 이름으로 읽고 죽는다
    python evaluation/ast/seg_boundary_eval.py gen \
        --model $PWD/Qwen3-ASR/finetuning/Qwen3-ASR-1.7B-en-covost2-vox-mix-t91-merged \
        --labels core/.../full_judge44/labels/best.jsonl \
        --subset evaluation/ast/subsets/covost2_en_test_n3000.json \
        --audio-dir <트림한 클립 폴더> --out preds.jsonl
    # 2) 채점 (CPU)
    python evaluation/ast/seg_boundary_eval.py score --ref-labels best.jsonl --theta 91 \
        --pred preds.jsonl --subset ... --out report.json
    #    라벨러 천장: --pred 대신 --pred-labels 다른라벨.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

SEG_SCORE_RE = re.compile(r"<SEG:(\d+)>")
PUNCT_RE = re.compile(r"[^\w']+")
HEADER_RE = re.compile(r"language\s+\S+?<asr_text>")


def load_labels(path: str) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["utt_id"]] = r
    return out


def load_subset(path: str | None) -> list[str] | None:
    if not path:
        return None
    d = json.load(open(path, encoding="utf-8"))
    return d["utt_ids"] if isinstance(d, dict) else d


def label_to_words_bounds(seg_text: str, theta: int) -> tuple[list[str], set[int]]:
    """`w0 <SEG:s> w1 <SEG:s> w2` -> (단어들, 문장 중간 경계 위치 집합)."""
    words, bounds = [], set()
    for tok in re.split(r"(<SEG:\d+>)", seg_text):
        m = SEG_SCORE_RE.fullmatch(tok)
        if m:
            if int(m.group(1)) >= theta:
                bounds.add(len(words))
        else:
            words += tok.split()
    return words, {b for b in bounds if 0 < b < len(words)}


def gen_text_to_words_bounds(text: str) -> tuple[list[str], set[int]]:
    """모델 출력 -> (단어들, 경계 위치 집합). 위치 0 과 끝은 빼지 않고 둔다(정렬 뒤에 뺀다)."""
    text = HEADER_RE.sub(" ", text)
    text = text.split("<asr_text>")[-1]
    text = re.sub(r"<\|[^|]*\|>", " ", text)          # <|im_end|> 같은 특수 토큰
    words, bounds = [], set()
    for tok in re.split(r"(<SEG>)", text):
        if tok == "<SEG>":
            bounds.add(len(words))
        else:
            words += tok.split()
    return words, bounds


def norm(w: str) -> str:
    return PUNCT_RE.sub("", w.lower())


def map_positions(pred_words: list[str], ref_words: list[str]) -> list[int]:
    """예측 위치 p(0..len) -> 참조 위치. 정렬된 단어끼리 위치를 이어 붙인다."""
    sm = difflib.SequenceMatcher(a=[norm(w) for w in pred_words],
                                 b=[norm(w) for w in ref_words], autojunk=False)
    # m[j] = 예측 단어 j 다음 자리(위치 j+1)에 대응하는 참조 위치
    m = [0] * len(pred_words)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for t in range(i2 - i1):
            if tag in ("equal", "replace") and j2 > j1:
                # 길이가 다른 replace 는 비례로 늘이거나 줄인다
                m[i1 + t] = j1 + min(j2 - j1, round((t + 1) * (j2 - j1) / (i2 - i1)))
            else:                                       # insert: 참조에 없는 단어
                m[i1 + t] = j1
    return [0] + m


def match(pred: list[int], ref: list[int], k: int) -> int:
    """거리 <= k 인 쌍을 가까운 것부터 일대일로 묶어 개수를 낸다."""
    pairs = sorted((abs(p - r), i, j) for i, p in enumerate(pred)
                   for j, r in enumerate(ref) if abs(p - r) <= k)
    up, ur, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in up and j not in ur:
            up.add(i); ur.add(j); n += 1
    return n


def wer(hyp: list[str], ref: list[str]) -> tuple[int, int]:
    h, r = [norm(w) for w in hyp if norm(w)], [norm(w) for w in ref if norm(w)]
    d = list(range(len(r) + 1))
    for i in range(1, len(h) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(r) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (h[i - 1] != r[j - 1]))
    return d[len(r)], len(r)


# ── gen ──────────────────────────────────────────────────────────────────────

async def gen_async(args) -> None:
    import numpy as np
    import soundfile as sf
    from qwen_asr import Qwen3ASRModel

    labels = load_labels(args.labels)
    ids = load_subset(args.subset) or sorted(labels)
    audio_dir = Path(args.audio_dir)
    todo, missing = [], []
    for u in ids:
        p = audio_dir / f"{u}.wav"
        (todo if p.exists() else missing).append(u)
    print(f"[gen] 대상 {len(ids)} | 오디오 없음 {len(missing)} -> 제외: {missing}", flush=True)

    done = set()
    out_path = Path(args.out)
    if out_path.exists():
        done = {json.loads(l)["utt_id"] for l in open(out_path, encoding="utf-8") if l.strip()}
        print(f"[gen] 이어서: 이미 {len(done)}개", flush=True)
    todo = [u for u in todo if u not in done]

    model = os.path.abspath(args.model)
    asr = Qwen3ASRModel.LLM(model=model, gpu_memory_utilization=args.gpu_mem,
                            max_new_tokens=args.max_new_tokens, max_model_len=4096)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    n = 0

    async def one(u: str, fo) -> None:
        nonlocal n
        wav, sr = sf.read(str(audio_dir / f"{u}.wav"), dtype="float32")
        if wav.ndim > 1:
            wav = wav[:, 0]
        async with sem:
            if args.stream_chunk:
                # 서버처럼 0.2초씩 밀어 넣고, 청크마다 앞 `<SEG>` 까지를 고정 접두로 이어 생성한다.
                # 끝에 무음을 붙인 뒤 남은 오디오를 마저 디코딩한다.
                st = asr.init_streaming_state(unfixed_chunk_num=2, unfixed_token_num=5,
                                              chunk_size_sec=args.stream_chunk)
                w = np.concatenate([wav, np.zeros(int(args.trailing_silence * 16000), np.float32)])
                for i in range(0, len(w), 3200):
                    await asr.streaming_transcribe(w[i:i + 3200], st)
                await asr.finish_streaming_transcribe(st)
                raw = st._raw_decoded
            else:
                raw = (await asr._infer_asr([""], [wav], [None]))[0]
        async with lock:
            fo.write(json.dumps({"utt_id": u, "raw": raw}, ensure_ascii=False) + "\n")
            fo.flush()
            n += 1
            if n % 200 == 0:
                print(f"[gen] {n}/{len(todo)}", flush=True)

    with open(out_path, "a", encoding="utf-8") as fo:
        await asyncio.gather(*[one(u, fo) for u in todo])
    print(f"[gen] 완료 {n}개 -> {out_path}", flush=True)


# ── score ────────────────────────────────────────────────────────────────────

def score(args) -> None:
    ref = load_labels(args.ref_labels)
    ids = load_subset(args.subset)
    ks = [int(x) for x in args.tolerances.split(",")]

    if args.pred:
        preds = {}
        for l in open(args.pred, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                preds[r["utt_id"]] = gen_text_to_words_bounds(r["raw"])
        mode = "gen"
    elif args.pred_ast:
        # 스트리밍 서버 결과(test_ast.py 의 metric.json). 커밋 조각을 이어 붙이고,
        # `<SEG>` 로 커밋된 조각 뒤만 경계로 본다(timeout·finish 커밋은 경계가 아니다).
        preds, reasons = {}, {}
        for r in json.load(open(args.pred_ast, encoding="utf-8"))["rows"]:
            words, bounds = [], set()
            for sg in r["segments"]:
                words += sg["original"].replace("<SEG>", " ").split()
                reasons[sg["commit_reason"]] = reasons.get(sg["commit_reason"], 0) + 1
                if sg["commit_reason"] == "seg":
                    bounds.add(len(words))
            preds[r["utt_id"]] = (words, bounds)
        mode = "gen"
    else:
        other = load_labels(args.pred_labels)
        preds = {u: label_to_words_bounds(r["seg_text"], args.theta) for u, r in other.items()}
        mode = "label"

    use = [u for u in (ids or sorted(ref)) if u in ref and u in preds]
    tp = {k: [0, 0] for k in ks}              # k -> [맞춘 예측, 맞춘 참조] (일대일이라 같다)
    n_pred = n_ref = 0
    dev_p2r, dev_r2p = [], []
    errs = words = 0
    n_end_mapped = 0                          # 예측 경계가 참조 끝/처음으로 옮겨져 빠진 수
    per_utt = []
    for u in use:
        rw, rb = label_to_words_bounds(ref[u]["seg_text"], args.theta)
        pw, pb = preds[u]
        if mode == "gen":
            mp = map_positions(pw, rw)
            mapped = sorted({mp[p] for p in pb})
            mid = [p for p in mapped if 0 < p < len(rw)]
            n_end_mapped += len(mapped) - len(mid)
            e, w = wer(pw, rw); errs += e; words += w
        else:
            mid = sorted(pb)
        rlist = sorted(rb)
        n_pred += len(mid); n_ref += len(rlist)
        for k in ks:
            c = match(mid, rlist, k)
            tp[k][0] += c
        if rlist:
            dev_p2r += [min(abs(p - r) for r in rlist) for p in mid]
        if mid:
            dev_r2p += [min(abs(p - r) for p in mid) for r in rlist]
        per_utt.append({"utt_id": u, "ref": rlist, "pred": mid, "n_words": len(rw)})

    rep = {"mode": mode, "theta": args.theta, "n_utts": len(use),
           "n_ref_bounds": n_ref, "n_pred_bounds": n_pred,
           "ref_bounds_per_utt": round(n_ref / len(use), 3),
           "pred_bounds_per_utt": round(n_pred / len(use), 3), "metrics": {}}
    for k in ks:
        c = tp[k][0]
        P = c / n_pred if n_pred else 0.0
        R = c / n_ref if n_ref else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        rep["metrics"][f"tol{k}"] = {"P": round(P, 4), "R": round(R, 4), "F1": round(F, 4)}
    rep["deviation_pred_to_ref"] = {"mean": round(st.mean(dev_p2r), 3), "median": st.median(dev_p2r),
                                    "n": len(dev_p2r)} if dev_p2r else None
    rep["deviation_ref_to_pred"] = {"mean": round(st.mean(dev_r2p), 3), "median": st.median(dev_r2p),
                                    "n": len(dev_r2p)} if dev_r2p else None
    if mode == "gen":
        rep["asr_wer_vs_label_text"] = round(errs / words, 4) if words else None
        rep["pred_bounds_at_edge_dropped"] = n_end_mapped
    if args.pred_ast:
        rep["commit_reasons"] = reasons
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.per_utt:
            with open(args.per_utt, "w", encoding="utf-8") as f:
                for r in per_utt:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    g = sp.add_parser("gen")
    g.add_argument("--model", required=True)
    g.add_argument("--labels", required=True, help="발화 목록을 얻을 라벨 jsonl")
    g.add_argument("--subset")
    g.add_argument("--audio-dir", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--gpu-mem", type=float, default=0.35)
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--concurrency", type=int, default=32)
    g.add_argument("--stream-chunk", type=float, default=None,
                   help="청크 초. 주면 오프라인 대신 스트리밍 디코딩으로 생성한다")
    g.add_argument("--trailing-silence", type=float, default=0.5,
                   help="스트리밍 때 끝에 붙이는 무음(초)")

    s = sp.add_parser("score")
    s.add_argument("--ref-labels", required=True)
    s.add_argument("--theta", type=int, default=91)
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred", help="gen 출력 jsonl")
    src.add_argument("--pred-labels", help="다른 라벨 jsonl (라벨러끼리 일치도)")
    src.add_argument("--pred-ast", help="스트리밍 서버 결과 metric.json (test_ast.py)")
    s.add_argument("--subset")
    s.add_argument("--tolerances", default="0,1,2")
    s.add_argument("--out")
    s.add_argument("--per-utt")

    a = ap.parse_args()
    if a.cmd == "gen":
        asyncio.run(gen_async(a))
    else:
        score(a)


if __name__ == "__main__":
    main()
