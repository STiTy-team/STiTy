"""CPU Confirmation-Rule Replay Lab & Signal Analyzer (dev traces only).
Analyzes:
  1. Safe ceiling: first decode after which a confirmed sentence never changes.
  2. Punctuation / capitalization flicker resets of LocalAgreement-3.
  3. Per-signal precision/recall & delay savings for early sentence confirmation
     (confidence, min word lp, top1-top2 margin, beam1==beam2, beam score gap,
      alignment edge distance, word age, words after, trailing silence).
  4. Leave-one-scene-out (LOSO) multi-signal classifier & error-budget rules.

usage: python3 -I agent/replay_lab.py agent/logs/trace_ns_fp16.jsonl [...]
"""
import json
import math
import re
import sys
from collections import defaultdict
from statistics import mean, median

END = re.compile(r"[.?!。？！]$")
NON_WORD = re.compile(r"[^\w]")


def bare(w: str) -> str:
    return NON_WORD.sub("", w.lower())


def load_utterances(paths: list[str]):
    utts = defaultdict(list)
    for p in paths:
        with open(p) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("loop_restart"):
                    continue
                utts[(p, rec["scene"], rec["utt"])].append(rec)
    return utts


def analyze_flicker_and_ceiling(utts):
    total_steps = 0
    punct_resets = 0
    punct_reset_words = 0
    sentences = []
    # Also collect candidate early-cut events for multi-signal analysis
    candidates = []

    for (path, scene, utt_id), steps in sorted(utts.items()):
        # Reconstruct utterance-wide word timeline using step-by-step full text (forced + beam1)
        # Note: whenever cut_s advances (window trim), forced shrinks, so track full cumulative finalized prefix!
        cum_confirmed = []  # list of words finalized before current step
        step_full = []  # per step: (t_scene, n_cum_confirmed, beam1_list, rec)
        for rec in steps:
            step_full.append((rec["t_scene"], list(cum_confirmed), rec))
            cum_confirmed.extend(rec["confirmed_added"])

        final_words = list(cum_confirmed)
        final_bare = [bare(w) for w in final_words]

        # Check punctuation/case flicker between consecutive steps' beam1 (at same prefix)
        prev_beam1 = None
        prev_n_conf = 0
        for t_scene, conf_before, rec in step_full:
            total_steps += 1
            b1 = rec["beam1"]
            if prev_beam1 is not None and not rec["last"]:
                # shift prev_beam1 by how many words were confirmed between prev and cur
                shift = len(conf_before) - prev_n_conf
                if 0 <= shift <= len(prev_beam1):
                    p_rem = prev_beam1[shift:]
                    # find first mismatch
                    exact_k = 0
                    for a, b in zip(p_rem, b1):
                        if a["ids"] != b["ids"]:
                            break
                        exact_k += 1
                    bare_k = 0
                    for a, b in zip(p_rem, b1):
                        if bare(a["t"]) != bare(b["t"]):
                            break
                        bare_k += 1
                    if bare_k > exact_k:
                        punct_resets += 1
                        punct_reset_words += bare_k - exact_k
            prev_beam1 = b1
            prev_n_conf = len(conf_before)

        # Find every finalized sentence boundary (ending in END) and the step where it was finalized
        # Track when each word index in final_words got finalized
        word_final_t = []
        word_final_step = []
        for s_idx, (t_scene, conf_before, rec) in enumerate(step_full):
            for _ in rec["confirmed_added"]:
                word_final_t.append(t_scene)
                word_final_step.append(s_idx)

        sent_start = 0
        for i, w in enumerate(final_words):
            if END.search(w) or i == len(final_words) - 1:
                sent_end = i + 1
                if sent_end - sent_start >= 1 and END.search(final_words[sent_end - 1]):
                    cut_step = word_final_step[sent_end - 1]
                    cut_t = word_final_t[sent_end - 1]
                    target_bare = final_bare[sent_start:sent_end]
                    target_exact = final_words[sent_start:sent_end]
                    # Walk backwards from cut_step to find first step where full hyp[:sent_end] matches target_bare
                    # AND stays matching for all steps up to cut_step (safe ceiling!)
                    first_safe_step = cut_step
                    first_exact_safe_step = cut_step
                    for s in range(cut_step - 1, -1, -1):
                        _, cb, r = step_full[s]
                        full_w = cb + [x["t"] for x in r["beam1"]]
                        if len(full_w) >= sent_end and [bare(x) for x in full_w[sent_start:sent_end]] == target_bare:
                            first_safe_step = s
                        else:
                            break
                    for s in range(cut_step - 1, -1, -1):
                        _, cb, r = step_full[s]
                        full_w = cb + [x["t"] for x in r["beam1"]]
                        if len(full_w) >= sent_end and full_w[sent_start:sent_end] == target_exact:
                            first_exact_safe_step = s
                        else:
                            break
                    sentences.append({
                        "scene": scene,
                        "len": sent_end - sent_start,
                        "cut_t": cut_t,
                        "safe_bare_t": step_full[first_safe_step][0],
                        "safe_exact_t": step_full[first_exact_safe_step][0],
                        "save_bare": cut_t - step_full[first_safe_step][0],
                        "save_exact": cut_t - step_full[first_exact_safe_step][0],
                        "is_last_step": step_full[cut_step][2]["last"],
                        "text": " ".join(target_exact),
                    })
                sent_start = sent_end

        # Build candidate early-confirmation examples for EVERY step where an unconfirmed sentence end appears in beam1
        # Track consecutive appearances (exact & bare) of prefixes ending at sentence end
        hist_exact = []  # list of list[tuple(word, ids)]
        hist_bare = []   # list of list[str]
        word_first_seen = {}  # (global_idx, bare_word) -> first t_scene

        for s_idx, (t_scene, conf_before, rec) in enumerate(step_full):
            if rec["last"]:
                continue
            b1 = rec["beam1"]
            n_conf = len(conf_before)
            full_exact = conf_before + [x["t"] for x in b1]
            full_bare = [bare(x) for x in full_exact]

            for gi, bw in enumerate(full_bare):
                key = (gi, bw)
                if key not in word_first_seen:
                    word_first_seen[key] = t_scene

            # Count how many previous consecutive steps agreed on prefix up to g_end
            # Compare against prior steps' full_exact / full_bare
            hist_exact.append(full_exact)
            hist_bare.append(full_bare)

            # Look for sentence ends inside unconfirmed portion (beyond what current rule already confirmed at this step)
            already_cut = n_conf + rec["agreed_n"]
            for k in range(len(b1)):
                g_end = n_conf + k + 1
                if g_end <= already_cut:
                    continue
                if not END.search(b1[k]["t"]):
                    continue
                # Sentence candidate ends at g_end (1-indexed in full utterance), index k in beam1
                # Count consecutive exact & bare hearings of prefix [:g_end]
                n_exact = 1
                for prev in reversed(hist_exact[:-1]):
                    if len(prev) >= g_end and prev[n_conf:g_end] == full_exact[n_conf:g_end]:
                        n_exact += 1
                    else:
                        break
                n_bare = 1
                for prev in reversed(hist_bare[:-1]):
                    if len(prev) >= g_end and prev[n_conf:g_end] == full_bare[n_conf:g_end]:
                        n_bare += 1
                    else:
                        break

                # Find when this exact position was eventually finalized and whether bare words match final
                if g_end <= len(final_bare):
                    safe_bare = (full_bare[n_conf:g_end] == final_bare[n_conf:g_end])
                    safe_exact = (full_exact[n_conf:g_end] == final_words[n_conf:g_end])
                    saved_sec = word_final_t[g_end - 1] - t_scene
                else:
                    safe_bare = False
                    safe_exact = False
                    saved_sec = 0.0

                seg = b1[: k + 1]
                tot_tok = sum(x["n"] for x in seg)
                mean_lp = sum(x["lp"] for x in seg) / tot_tok if tot_tok else -9.0
                min_w_lp = min((x["lp"] / max(1, x["n"])) for x in seg)
                last_w = seg[-1]
                last_lp = last_w["lp"] / max(1, last_w["n"])
                min_margin = min(x["min_m"] for x in seg)
                mean_margin = sum(x["mean_m"] for x in seg) / len(seg)
                last_min_margin = last_w["min_m"]
                last_mean_margin = last_w["mean_m"]

                # Beam2 agreement on seg
                b2 = rec.get("beam2") or []
                b2_exact = len(b2) >= k + 1 and b2[: k + 1] == [x["t"] for x in seg]
                b2_bare = len(b2) >= k + 1 and [bare(x) for x in b2[: k + 1]] == [bare(x["t"]) for x in seg]
                b2_last_bare = len(b2) >= k + 1 and bare(b2[k]) == bare(last_w["t"])

                # Alignment edge distance
                edge_dist = (rec["window_s"] - last_w["e"]) if last_w["e"] is not None else None
                age_sec = t_scene - word_first_seen.get((g_end - 1, full_bare[g_end - 1]), t_scene)
                words_after = len(b1) - (k + 1)

                candidates.append({
                    "scene": scene,
                    "utt": utt_id,
                    "step": s_idx,
                    "g_end": g_end,
                    "t_scene": t_scene,
                    "saved_sec": round(saved_sec, 3),
                    "safe_bare": safe_bare,
                    "safe_exact": safe_exact,
                    "n_exact": n_exact,
                    "n_bare": n_bare,
                    "words_after": words_after,
                    "mean_lp": mean_lp,
                    "min_w_lp": min_w_lp,
                    "last_lp": last_lp,
                    "min_margin": min_margin,
                    "mean_margin": mean_margin,
                    "last_min_margin": last_min_margin,
                    "last_mean_margin": last_mean_margin,
                    "b2_exact": int(b2_exact),
                    "b2_bare": int(b2_bare),
                    "b2_last_bare": int(b2_last_bare),
                    "beam_diff": rec.get("beam_diff") if rec.get("beam_diff") is not None else 0.0,
                    "edge_dist": edge_dist if edge_dist is not None else -1.0,
                    "age_sec": age_sec,
                    "sil": rec["sil"],
                    "seg_len": k + 1,
                    "text": " ".join(x["t"] for x in seg),
                    "final_text": " ".join(final_words[n_conf:g_end]) if g_end <= len(final_words) else "<SHORTER>",
                })

    return total_steps, punct_resets, punct_reset_words, sentences, candidates


def eval_rule(candidates, pred_fn, name):
    # Per unique (scene, utt, g_end), take the FIRST step where pred_fn fires
    first_fire = {}
    for c in candidates:
        key = (c["scene"], c["utt"], c["g_end"])
        if key not in first_fire and pred_fn(c):
            first_fire[key] = c
    fired = list(first_fire.values())
    if not fired:
        print(f"  {name:52s} fired=   0")
        return
    n = len(fired)
    bad = sum(not c["safe_bare"] for c in fired)
    bad_ex = sum(not c["safe_exact"] for c in fired)
    avg_save = mean(c["saved_sec"] for c in fired)
    tot_save = sum(c["saved_sec"] for c in fired)
    print(
        f"  {name:52s} fired={n:4d}  err_bare={bad:3d} ({bad/n:5.1%})  "
        f"err_ex={bad_ex:3d}  avg_save={avg_save:.2f}s  tot_save={tot_save:6.1f}s"
    )
    return fired


def main():
    paths = sys.argv[1:]
    utts = load_utterances(paths)
    total_steps, punct_resets, punct_reset_words, sentences, candidates = analyze_flicker_and_ceiling(utts)

    print(f"=== TRACE SUMMARY ({len(paths)} file(s), {len(utts)} utts, {total_steps} steps) ===")
    print(f"Punctuation/case flicker resets: {punct_resets}/{total_steps} steps ({punct_resets/max(1,total_steps):.1%}), {punct_reset_words} word-steps lost")

    non_vad = [s for s in sentences if not s["is_last_step"]]
    all_s = sentences
    print(f"\n=== SAFE CEILING (first decode after which sentence NEVER changes) ===")
    for label, group in (("All sentences", all_s), ("Mid-stream (non-VAD) sentences", non_vad), ("VAD-flushed sentences", [s for s in sentences if s["is_last_step"]])):
        if not group:
            continue
        sb = [s["save_bare"] for s in group]
        se = [s["save_exact"] for s in group]
        print(
            f"  {label:32s} n={len(group):4d} | "
            f"safe_bare mean={mean(sb):.2f}s med={median(sb):.2f}s (>0.5s: {sum(x>=0.5 for x in sb)}/{len(group)}) | "
            f"safe_exact mean={mean(se):.2f}s med={median(se):.2f}s"
        )

    print(f"\n=== CANDIDATE EARLY-CONFIRMATION RULES ({len(candidates)} candidate step-events) ===")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1, "Baseline: 2x exact, 1+ word after")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["mean_lp"] >= -0.1, "Rejected SURE-END -0.1 (2x, 1+ after, lp>=-0.1)")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["mean_lp"] >= -0.05, "Rejected SURE-END -0.05 (2x, 1+ after, lp>=-0.05)")
    eval_rule(candidates, lambda c: c["n_exact"] >= 3 and c["words_after"] >= 1, "Rejected THIRD-HEARING (3x exact, 1+ after)")
    print("  --- Tolerant (bare) matching ---")
    eval_rule(candidates, lambda c: c["n_bare"] >= 3 and c["words_after"] >= 1, "3x BARE (ignore punct/case), 1+ after")
    eval_rule(candidates, lambda c: c["n_bare"] >= 3 and c["n_exact"] < 3 and c["words_after"] >= 1, "ONLY extra from 3x BARE (punct flicker rescued!)")
    eval_rule(candidates, lambda c: c["n_bare"] >= 3 and c["words_after"] >= 2, "3x BARE, 2+ words after")
    print("  --- Beam-1 == Beam-2 agreement ---")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["b2_bare"], "2x exact + 1+ after + beam2 bare agree")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["b2_exact"], "2x exact + 1+ after + beam2 exact agree")
    eval_rule(candidates, lambda c: c["n_bare"] >= 2 and c["words_after"] >= 1 and c["b2_bare"] and c["mean_lp"] >= -0.08, "2x bare + 1+ after + beam2 bare + lp>=-0.08")
    print("  --- Top-2 Token Margin (Selective Lookahead) ---")
    for m_thr in (2.0, 3.0, 4.0, 5.0):
        eval_rule(candidates, lambda c, t=m_thr: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["last_min_margin"] >= t, f"2x exact + 1+ after + last_min_margin >= {m_thr}")
    for m_thr in (1.5, 2.5, 3.5):
        eval_rule(candidates, lambda c, t=m_thr: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["min_margin"] >= t, f"2x exact + 1+ after + seg min_margin >= {m_thr}")
    print("  --- Alignment Edge Distance (AlignAtt) ---")
    for d_thr in (0.5, 1.0, 1.5, 2.0):
        eval_rule(candidates, lambda c, t=d_thr: c["n_exact"] >= 2 and c["edge_dist"] >= t, f"2x exact + edge_dist >= {d_thr}s")
        eval_rule(candidates, lambda c, t=d_thr: c["n_exact"] >= 1 and c["edge_dist"] >= t and c["mean_lp"] >= -0.05, f"1x exact + edge_dist >= {d_thr}s + lp>=-0.05")
    print("  --- Multi-Signal Combos ---")
    eval_rule(candidates, lambda c: c["n_bare"] >= 2 and c["words_after"] >= 1 and c["b2_bare"] and c["edge_dist"] >= 1.0 and c["last_min_margin"] >= 2.0, "2x bare + 1+aft + b2_bare + edge>=1.0 + lmargin>=2")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["b2_exact"] and c["edge_dist"] >= 1.0 and c["min_margin"] >= 2.0, "2x ex + 1+aft + b2_ex + edge>=1.0 + min_m>=2")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["edge_dist"] >= 1.2 and c["sil"] >= 0.4 and c["mean_lp"] >= -0.08, "2x ex + edge>=1.2 + sil>=0.4 + lp>=-0.08")
    eval_rule(candidates, lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["edge_dist"] >= 1.0 and c["min_w_lp"] >= -0.1 and c["b2_bare"], "2x ex + 1+aft + edge>=1.0 + min_w_lp>=-0.1 + b2")
    eval_rule(candidates, lambda c: c["n_bare"] >= 3 and c["edge_dist"] >= 1.0 and c["last_min_margin"] >= 2.0, "3x bare + edge>=1.0 + last_min_margin>=2.0")

    # Show sample errors of rejected THIRD-HEARING and SURE-END -0.05 to see WHY they fail!
    print("\n=== SAMPLE ERRORS OF SURE-END -0.05 & THIRD-HEARING ===")
    for label, fn in (
        ("SURE-END -0.05 errors", lambda c: c["n_exact"] >= 2 and c["words_after"] >= 1 and c["mean_lp"] >= -0.05),
        ("THIRD-HEARING errors", lambda c: c["n_exact"] >= 3 and c["words_after"] >= 1),
    ):
        seen = set()
        errs = []
        for c in candidates:
            key = (c["scene"], c["utt"], c["g_end"])
            if key not in seen and fn(c):
                seen.add(key)
                if not c["safe_bare"]:
                    errs.append(c)
        print(f"  {label}: {len(errs)}")
        for e in errs[:8]:
            print(f"    [{e['scene']}] lp={e['mean_lp']:.3f} min_m={e['min_margin']:.2f} b2={e['b2_bare']} edge={e['edge_dist']:.2f}s | EARLY: {e['text']!r} -> FINAL: {e['final_text']!r}")


if __name__ == "__main__":
    main()
