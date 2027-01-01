# Handoff prompt for Claude Opus 5.6: continue the ideas loop on STiTy

Paste everything below the line into Claude Code, started in `/home/hyoungjoojin/Desktop/projects/skkai/STiTy`.

---

You are taking over an autonomous improvement loop on **STiTy**, a real-time single-microphone, multi-speaker, multilingual (mainly Korean↔English) speech translation system. The previous agent (Gemini, in the Antigravity CLI) hit its usage limit partway through a task. Continue exactly where it stopped. Don't redo finished work.

## 1. What the user asked for (their words, summarized)

- `ideas/STiTy improvement plan.md` holds a long research plan: about 22 ranked "changes" plus about 1,220 ideas with verdicts. Take the ideas **one by one**, build them, test them, improve them, and write down the results.
- **Don't drop an idea because a first experiment was miscalibrated or had buggy code.** Check the parser, thresholds and test harness before you call something negative.
- Write the code, then have it verified. Kernel-level work (Triton/CUDA) needs extra care and its own correctness tests.
- Once an idea is **fully explored**, **remove its entry from `ideas/STiTy improvement plan.md`** and write the result to `agent/idea_results/NN_<name>.md`. Cover what was built, the measured numbers, why it was kept or rejected, and the follow-up experiments that come from real research or from what this run showed.
- **Use `northstar-field` to decide what to work on** (user, 2027-01-01): run the pipeline on it, find failures and regressions by situation, test ideas against them, think of new approaches, fix, recheck. Follow `agent/FIELD_LOOP.md`.
- Keep going without a human in the loop. Pick the next highest-ROI idea yourself.

## 2. Hard rules (user mandates)

- Branch **`codeep`** is the mainline. Never touch `main`. Do each idea in its own git worktree under `/mnt/T7/skkai/worktrees/<idea>` on branch `agent/x/<idea>`, then fast-forward merge into `codeep` and remove the worktree.
- **Prefix every shell command that creates files with `umask 022`.**
- **No `#` comments in `core/`.** Every merged module needs unit tests (`_test_*.py` next to it).
- Bulky files (scratch, runs, caches, datasets) go on `/mnt/T7/skkai/`. Datasets live at `/home/hyoungjoojin/Desktop/projects/skkai/datasets` (on T7).
- Fixed core pipeline, don't replace: ASR `CohereLabs/cohere-transcribe-2.0` (`fast_fp8`), primary MT `deepseek/deepseek-v4.1-flash` on OpenRouter, fallback MT local `tencent/Hy-MT2-1.8B`.
- GPU: RTX 1000 Ada with 6 GB, and the desktop already holds about 1.37 GB. All helper models (Powerset, CAM++, TIGER, Supertonic) stay on CPU.
- OpenRouter budget is $10. About $3.50 is spent. Check with `bench/.venv/bin/python agent/spend.py --budget-usd 10.00`.
- When latency and accuracy pull against each other, prefer the simpler and more maintainable design.
- Log every experiment in `agent/ledger.jsonl`. The next seq is **202**. Keep `agent/HANDOFF.md` section 14 current.

## 3. Tools and test commands

- Core tests: `core/components/transcription/cohere/.venv/bin/python -m unittest <files>`, and `... -m unittest discover -s core/pipeline -p "_test_*.py"`.
- Translation tests that need httpx: `bench/.venv/bin/python -m unittest core/components/translation/_test_*.py`.
- Server tests: `PYTHONPATH=server:. bench/.venv/bin/python -m unittest server/tests/test_speech.py server/tests/test_echo_drop.py server/tests/test_speech_protocol.py server/tests/test_speaker_names.py server/tests/test_simultaneous_protocol.py server/tests/test_busy_translation.py server/tests/test_translation_outage.py server/tests/test_worker_observers.py`.
- Mobile: `cd mobile && npx tsc --noEmit && pnpm test` (381 tests at the last run).
- Blind AB+BA text judge: `/home/hyoungjoojin/.gemini/antigravity-cli/brain/28048a1d-edcd-4f1f-b5d4-9405e7873214/scratch/opus_judge.py --pairs P.json --out V.json`. It calls `~/.local/share/claude/versions/2.1.241 -p --model opus`. `/usr/sbin/claude` is broken and `2.1.243` segfaults.
- Code reviewer: `.../scratch/opus_review.py "<instruction>" file1 file2`. **Its 120 s timeout was too short for Idea 1.** Raise it to 300 s or split the input.
- Live server harnesses, which start the FastAPI WebSocket server with `STITY_PROFILE=alpha`: `.../scratch/verify_sc7_alpha_soak.py` (full gauntlet) and `verify_sc5_live_bargein.py`. The server starts with `uv run --project bench --no-sync --with dependency-injector --with pyfiglet --with qrcode python -u -m app`. The WebSocket handshake is `{"type":"start","lang":"auto","targetLang":"en","langMap":{"ko":"en","en":"ko"}}`. Before starting a GPU job, kill leftover processes with `pkill -f "[c]ohere/worker.py"`.
- Saved bench runs for offline replay are in `bench/runs/<dataset>/<config>/{items.jsonl,comet_inputs.jsonl,comet_scores.jsonl}`.
- **Audio check:** the previous agent judged TTS `.wav` files by listening (Gemini multimodal). You can't. Use a round trip instead: transcribe the TTS output with Cohere and compare it with the intended text. Use WER plus a number and name check.

## 4. Earlier work already merged on `codeep` (don't redo)

SC-1 to SC-7 (ledger 194–200): Supertonic `steps=3` with a distinct voice per speaker; trigger-gated CPU TIGER overlap recovery; `STITY_PROFILE=alpha` (`server/configs/production.alpha.yml` and `configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_prod_alpha_single_channel.yml`, force-added because `configs/pipelines/` is gitignored); speaker-ID fragmentation fix and eager TTS prewarm; TIGER+EchoDetector echo barge-in recovery plus a 1.17 GB CUDA leak fix in `api.py`; SNR-aware `voiced_slice` for far-field speaker embeddings. M48 `gap_piece_sec` was rejected. Live result of the alpha profile: TTS first chunk 315.6 → 234.7 ms at the median, peak VRAM 5,061 MB, and a unanimous Opus AB+BA win. Details are in `agent/HANDOFF.md` §14.

## 5. Progress on the ideas loop

### Idea 0: make gains visible. DONE, merged `bafbbfcb`, ledger 201
- `core/components/translation/replay_cache.py`: an opt-in exact-request SQLite cache, switched on by `STITY_MT_CACHE_PATH`. It is wired into `ApiTranslation._ask` and `_chat_stream`, does its I/O through `asyncio.to_thread`, fails open, and never stores a fallback-model reply under the primary model's key.
- `agent/eval_split.py RUN_A [RUN_B]` splits WER into missing, misheard and added words, and reports empty-MT-penalized COMET. On v3 devlong, 420 of 627 errors are added words.
- Written up in `agent/idea_results/00_eval_cache_and_split_wer.md`. The two matching rows are removed from the ideas file.
- **Not committed yet in the main checkout:** the ledger line for seq 201, `agent/idea_results/00_…md`, and the edit to the ideas file. `ideas/` is untracked. Commit these (`git add -f` where needed) first.
- The rest of plan step 0 is still open: repair references (the 17 bad ones among the worst 80) and about 40 regression clips.

### Idea 1: number check by rule. IN PROGRESS, uncommitted in worktree `/mnt/T7/skkai/worktrees/idea-1-number-check`
Files:
- `core/components/translation/number_check.py` (new): `extract_numbers` and `check_numbers(src, tgt) -> NumberCheckResult(ok, missing_in_tgt, extra_in_tgt, ...)`. It handles Sino and native Korean numerals, counters, glued forms (물냉셋, 아메리카노두잔), day words (열흘), 2억 3천, comma digits, phone numbers, English compounds, decades, months and school years, and skips idioms such as 이 차 / 2차 (second round), 한 번, 하나도 and 열 나요.
- `core/components/translation/_test_number_check.py` (new, 5 tests, including a processor retry test).
- `core/pipeline/revising_processor.py`: new `_verify_numbers()`, called in all final-commit paths and the overlap path. On a mismatch it asks the translator once more with a hint. If that still fails and nothing was spoken yet, it appends the missing source digits as " (3)". `memory.record_translation` now runs after the check.
- `core/pipeline/revise.py`: setting `number_check` (default False).
- The alpha pipeline YAML has `number_check: true`.

Measured so far:
- Offline on 394 stored sentences (v3 DeepSeek, v3 Hy-MT2, ns dev Hy-MT2, ns devlong cloud): every flag I inspected was a real quantity error, about 2–4% of lines (物냉 셋 → "two", 4개월 → "one", 4개 → "nine", 450명 dropped, 삼겹 셋 dropped). No parser false alarms after calibration. All 65 core pipeline and translation tests pass.
- Live DeepSeek repair with the hint: 5 of 5 non-empty replies fixed (three/two noodles, 4 or 5 months, ten days, 450 people and 37 percent, 230 million won). Cost $0.003. One call came back empty with `finish_reason=length`; find out why. It may be `max_tokens` or reasoning tokens, with `reasoning_effort=""` in that test.

**Check these before merging. I suspect they are real problems:**
1. **The hint travels inside `context`.** `ApiTranslation._prompt` shows context only through `_turns_to_show`, which needs `context_turns > 0` and either `context_on_fragments` or a finished sentence. The live test used `context_turns=2`, so it worked there. Where context is hidden, above all Hy-MT2 local with `context_turns: 0`, the hint is silently dropped. The retry prompt then equals the first prompt, **and the new replay cache would hand back the same wrong answer.** Fix it properly: add an explicit constraint or notes argument to the translators (api.py and local.py), or pass the hint outside `context`. Test it with context hidden.
2. The hint is a fake "earlier turn" in the memory context. That is a hack. Replace it with a proper argument.
3. The appended " (3)" text reaches TTS and the captions. Decide whether it should be spoken. It might be better as a caption-only field or kept out of TTS.
4. The retry adds up to `DRAFT_PATIENCE_SEC` (4 s) of delay on flagged lines. Measure the extra delay on the roughly 2–4% of lines that retry, and consider a tighter timeout.
5. The Opus code review of Idea 1 never finished (it timed out). Run it again with a longer timeout and fix what it finds.
6. After that: run all tests, commit, merge into `codeep`, write `agent/idea_results/01_number_check.md` and ledger 202, and remove change 1 from the ideas file (its ranking row, "## 1. Number check by rule" under Detail by stage, and the matching verdict rows).

### Idea 18: event pickup and CPU cores. STARTED, findings only
- ONNX Runtime spinning is already off (`allow_spinning=0`) in supertonic, openvoice and powerset. **`core/components/transcription/cohere/speaker.py` (CamPlusEmbedder) does not set `allow_spinning=0`, `inter_op_num_threads` or the memory-arena option.** That is a cheap and concrete fix.
- The Cohere worker ticks by `poll_sec` (0.1 s in `transcriber.py` POLICY_DEFAULTS) and `hop`. The plan claims that picking up a finished decode takes about 44.6 ms (seq 108). Confirm it with timestamps on one live minute before building the event-driven pickup. The plan's stop rule applies: quit if it is a bench-clock artefact or the slowest tenth improves by less than 10%.

## 6. Suggested order after that

Follow the plan's ranking and stop rules, adjusted for what was found:
1. Finish Idea 1 (above).
2. Idea 18 (the speaker.py spinning fix plus measured pickup).
3. Idea 3, word-level language labels. Replay saved transcripts. Pass means at least 9 of 26 wrong segments fixed and no more than 1 new one.
4. Idea 2, spoken-line lane. Replay the 299 stored lines in a queue simulation, and check short forms for dropped facts with the number check plus an Opus judge.
5. Idea 9, Cohere timing heads (CTC after encoder block 8, word start/end). Check first whether `fast_engine.py` keeps them, then run them offline on the 18 skipped turns.
6. Then ideas 5, 7, 8, 6, 17, 11, 15, 20, 19 and so on.

For each idea, write the pass mark down before the run, replay with `STITY_MT_CACHE_PATH=/mnt/T7/skkai/cache/mt_exact.sqlite`, score with `agent/eval_split.py`, run a blind Opus AB+BA judge on the text, and confirm with a live server run for anything that touches the server.
