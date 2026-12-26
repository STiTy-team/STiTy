# Prompt for the next agent: continue the STiTy experiment loop

You are taking over an experiment loop in `/home/hyoungjoojin/Desktop/projects/skkai/STiTy`. STiTy translates live conversation (Korean <-> English first, other languages may turn up unannounced) from ONE microphone, and what it has said cannot be taken back. It is a student project for school. Your job is to make it better on real conversations, and to be honest about what is proven.

## 1. Read first, in this order
1. `CLAUDE.md` and `.claude/rules/*.md` (plain wording, cost tracking, long jobs in tmux, no docs for deleted features).
2. `agent/HANDOFF.md`: current mainline (section 1), what was tried and ruled out (sections 3-8).
3. The last ~10 lines of `agent/ledger.jsonl`: every experiment has one line, with its numbers and decision. The newest is 103.
4. `reports/Realtime speech translation next steps.md`: the research report with ranked ideas and links. The notes behind it are in `research_notes/Realtime speech translation next steps/` (nine topics, start with `00_brief.md`).
5. `agent/FINAL_PIPELINE_PLAN.md`: read it, never edit, move or delete it.
6. `agent/PRODUCTION_ITERATION_PLAN.md`: active 7-layer production cascade & continuous module iteration plan (`M1` → `M14`) on branch `codeep` (supersedes the old `core/`-only freeze per user direction 2026-12-26).
`stity-bench-agent-prompt.md` (repo root) is the original long operating prompt. Where it conflicts with this file or with the user, the user wins, then this file.

## 2. The system now
Silero VAD (800 ms) -> Cohere Transcribe 2.0 (2B, FP16, beam 2), decoded again every 0.5 s on a window of up to 20 s with confirmed words forced as a prefix; three matching decodes confirm a word -> a line is cut at a sentence end -> DeepSeek v4.1 Flash through OpenRouter translates. Drafts are translated while the sentence is open, and a complete sentence is sent before it is cut (`head_start`).
- Code: `core/components/transcription/cohere/{worker,transcriber}.py`, `core/pipeline/revise.py`, `core/components/translation/api.py`.
- Branch `codeep` is the mainline (treat `codeep` like the main branch; do not use `main` for now). The config name is in HANDOFF section 1. Each config has a live version (`..._revise_async_commit_open_...`) and a fast one (`..._reg_revise_open_...`).
- Machine: laptop GPU with 6 GB, the recognizer takes about 4.8 GB. One GPU job at a time.

## 3. Where it stands
Against the team's saved runs, six northstar scenes, same answer key (`agent/shipped_score.sh r2`, side-by-side text for dev scenes: `python3 -I agent/baseline_talk.py vela-en`):

| | shipped `asr.qwen-seg-koen+mt.qwen3.5-4b` | `vela@v2` | ours |
|---|---|---|---|
| Word error rate | .197 | .198 | .129 |
| COMET into English | .684 | .708 | .753 |
| COMET into Korean | .663 | .743 | .863 |
| Delay with computing, into English, dev scenes | 2.99 s | 3.02 s | 3.79 s |

Against vela, paired over sentences: into Korean +.119 [.071, .178], into English +.045 [.001, .084]. Different machines, so delay is approximate.

**What is NOT proven. Do not oversell it:**
- Four of the six scenes (1, 2, 5, 6) were used for tuning. On scenes 3-4 into English we do not lead (.677 against .703, 22 sentences, 3 of ours without a translation).
- About 100 experiments ran, many judged on the same four scenes. The held-out recordings (v3 testlong) have been scored many times. Their quality has not risen since 2026-12-22 (.758 -> .753 into English, .808 -> .805 into Korean, word error .202 -> .206); that work bought speed, noise handling and fallbacks.
- Part of the Korean gain may be style: the translator is told to use polite speech, as the references do.
- Never tested in the app, with a live microphone, or by human raters. Shipped pipelines were never run on the v3 recordings.

**Most useful next proof:** new recordings nobody has tuned on, ours and vela on both, and a blind choice by people. This needs the user (recording, consent, a bigger GPU for vela: its saved runs peaked at about 11 GB).

## 4. The last experiments: three ways to cut earlier, none merged (ledger 100, 102, 103)
| Rule | Live delay, dev (3.79 s today) | Dev word error | Held-out word error |
|---|---|---|---|
| 2nd matching decode if confidence >= -0.1 | 3.32 s | no clear change | +.0016, clearly worse |
| 2nd matching decode if confidence >= -0.05 | 3.47 s | no change | +.0014, clearly worse |
| 3rd matching decode at a sentence end (today the last word often needs a 4th) | 3.38 s | no change | +.0022, clearly worse |

Held-out COMET did not clearly change in any of them. The rule, written before each run, was that word error must not be clearly worse, so all three stayed out. The cost is small (about .2 points), and whether it is worth 0.3-0.4 s is the user's decision. Do not switch one on yourself, and do not try variants on the held-out set.
**Lesson:** the dev sets do not show this kind of error. Before testing another confirmation rule, get dev recordings that do (new recordings outside northstar).
Code: the first two are `sure_end_confidence` (on the mainline, off). The third is `trust_sentence_end` on `agent/rejected/THIRD-HEARING`, which also removes `sure_end_confidence`; its scripts `agent/third_runs.sh` and `agent/third_heldout.sh` are good templates (`git show agent/rejected/THIRD-HEARING:agent/third_runs.sh`).

## 5. What the research says to do next
The biggest piece of delay is the ~1.4 s a finished sentence waits for confirmation. More evidence that the words are right is needed, not more repetition or more trust in confidence. Gains below are arithmetic, not measurements, and section 4 shows that dev results alone do not settle them.

1. **Replay tool.** Log every decode once (tokens, top-two scores, word times), then score confirmation rules on CPU. First number to get: the safe ceiling, i.e. the delay if a line is cut at the first decode after which its text never changes. If that saves under 0.3 s, drop this path. Limit: replay is exact only until a rule changes the forced prefix, so it ranks rules and proves nothing. Start from `agent/wait_lab.py`.
2. **Number format.** The recognizer is published in BF16; `worker.py` loads it in FP16. On 2026-12-21 FP16 had .0033 more word error than 4-bit on the long dev set [.0003, .0085]; cause unproven, and I found no record of a BF16 run. Test FP16 / BF16 / 4-bit on dev. 4-bit would also free GPU memory.
3. **Ignore punctuation and capitals when matching decodes.** Today a moved comma restarts the count. A line cut still needs a trustworthy sentence end.
4. **Several signals for a word**: how long it has survived, distance from the audio edge (the method AlignAtt), margin between the best and second candidate, whether the next word started. Judge each against confidence alone. AlignAtt had mixed results and collapsed after long silence in one paper, so include pauses.
5. **Cheaper decodes, then shorter steps** only while a finished sentence waits. Profile first; needs roughly 0.12 s per decode.
6. **Local fallback translator** (Hy-MT2, or Hy-MT3 1.8B) for outages over 10 s, which still lose lines. Needs item 2's memory or the CPU.
7. **Better evaluation**: questions about key facts, counts of serious errors, quality at 1-4 s after the speaker stops, new sealed scenes. With 81 lines only COMET gains of about .025-.05 are visible.
8. Later: a second small recognizer as witness, speaker change as evidence (not as a cut), names matched by sound, pitch as a question hint.
9. Finetuning is the last resort. Closest recipe: Confucius4-R2T2 (teach the text decoder to wait).

**Skip** (reasons in the report): end-to-end models on 6 GB, denoising, reinforcement learning, a separate text-only correction step, looser agreement on translations, and everything HANDOFF lists as ruled out.
**Check before citing:** most sources were read through page summaries. AI Hub data has licence limits (Korean nationals, separate agreement to take data abroad).
**Also worth doing:** simplify. `cut_at_unmarked_ends` and `rehear_confidence` changed nothing on held-out data; test whether they earn their place.

## 6. How an experiment is run
1. Branch `agent/x/NAME` from `codeep`. One change, as a setting that is off by default, with unit tests. No code comments.
2. New config = new file name, added with `git add -f` (configs are ignored by git). Never change what an existing config means.
3. Write the merge rule in a committed script BEFORE the run. Commit first: the bench refuses uncommitted changes under `core/`, `bench/`, `Qwen3-ASR/`. Do not edit those or switch branches while a run is active.
4. Run through `agent/bench_local.sh CONFIG DATASET TAG` only (it blocks uploads), in tmux, from a script with a marker file. `STITY_BENCH_PACE=fast` gives quality and audio-clock delay; delay with computing (`longyaal_ca_ms`) needs a live run.
5. Dev sets: `northstar_ko+en-en_devlong`, `northstar-v3_ko+en-en_devlong`, `northstar-chaos_ko+en-en_devlong`. Compare with `agent/send_report.sh TAG SET BASE_RUN`, and read the changed lines (`agent/same_lines.py`), not only the scores.
6. Held-out (`*_testlong`, northstar scenes 3-4): numbers only, once per idea, only after dev passes. Never read their text or failures.
7. Tests: `uv run --project bench pytest -q core`, and by name the `_test_*.py` files in `core/pipeline`, `core/components/translation` and `core/components/transcription/cohere` (pytest on `core` alone does not collect all of them).
8. Log one ledger line (kept or not), update HANDOFF, commit, and only for a merge fast-forward the mainline: `git fetch -q . BRANCH:codeep`.
Recognizer text is identical between repeats; COMET moves about .01; live delay moves about 0.03 s on northstar and up to 0.4 s on held-out into English.

## 7. Limits set by the user
- One microphone only. No changes in `server/` or `mobile/`. The user builds the single final pipeline when the loop is declared finished.
- Nothing leaves the machine: no git push, pull requests, uploads, Discord or bench-manager queueing. Reading the team's S3 runs is allowed (`agent/s3_runs.py`, `agent/s3_get.py`). Transcript text may go to OpenRouter; audio may not leave.
- OpenRouter budget $5 in total; $1.98 was used by 2026-12-25 01:45. Check: `uv run --project bench python agent/spend.py --budget-usd 5 --since 2026-12-22T15:00`. Every paid call must log its usage. Never print or commit keys or `.env`.
- Never commit to `main` (use `codeep` as the mainline branch for now), no git worktrees, never delete `agent/rejected/*` branches or old logs. Stop only processes you started; tmux sessions `home` and `stity` are the user's.
- The KsponSpeech copies on Hugging Face are not used.
- Answer the user briefly, in plain words, conclusion first, including what failed.

## 8. Decisions waiting for the user
- Has the loop finished, and what lead counts as "large"?
- Is about .2 points more word error acceptable for 0.3-0.4 s less delay (section 4)?
- Show unconfirmed text in grey, add voice output, or send any audio to Google for comparison? (All three need permission.)
- New recordings and human ratings before the final presentation?

**Start by** checking `git status`, `git branch --show-current` (`codeep`) and the last ledger line, then tell the user in a few lines what you will do first. The last agent was asked to stop after THIRD-HEARING, so start new experiments only when the user tells you to continue.
