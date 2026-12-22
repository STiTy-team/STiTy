# Agent journal (newest on top)

## 2026-12-22 — TR-01-REG: clause chunking + self-paced continuation (kept as optional low-latency profile)

- `TR01CONT` (continuation, no clause cuts): best dev COMET (`v3_devlong 0.8010`, `v3_ko_devlong 0.8514`) but LongYAAL `+1312 / +617 ms` vs `DS-REV`.
- `TR01SEG7` (clause7 + continuation + `preserve_backchannels`): T3 LongYAAL `-468 / -218 ms`, RTF `-30%`, ~3x fewer calls, COMET n.d.; `ns_kodev -0.0166` worse; blind `claude-opus-5-6` `ns_dev 9-4-2` but `v3_devlong 5-9-1`, `v3_ko_devlong 5-9-1` (backchannel drops/misalignment).
- Decision: code merged opt-in; `DS-REV` remains the quality mainline, `TR01SEG7` is the latency/cost profile.
- Next: fix short-backchannel handling in continuation (emit empty only when covered by an open sentence; otherwise translate), then re-judge.

## 2026-12-22 — PX-02: Full async hard-commit FIFO MT queue (`async_commit: true`) (KEPT, merged into agent/main)

Extended `PX-01` (`async_revise: true`) with opt-in `async_commit: true` in `RevisingCascadePipeline` (`core/pipeline/revise.py`, verified by `test_async_commit_does_not_block_listen_and_preserves_fifo_order`) so `dot`/`vad` hard commits execute DeepSeek HTTP calls in a strict FIFO background queue without ever blocking `listen()` or Cohere GPU ASR:
- Real-time `ns_devlong-rt` vs `DS-REV-ASYNC`:
  - **Blocking RTF: `0.310 -> 0.199` (`-35.8%`, straight down to Cohere's pure-ASR floor across all 4 scenes!)**
  - **`token_emission_ca_ms`: `1151 -> 953 ms` (`-204.9 ms [-266.3, -143.6]`, `better`!)**
  - **`LongYAAL_CA`: `4810 -> 4731 ms` (`-79 ms`)**, **COMET: `0.7663 -> 0.7706` (`+0.0043` n.d.)**, `0` API errors.
- Note on `v3_devlong2-rt`: laptop was on `Discharging` battery power during `v3_devlong2-rt`, causing 2x GPU clock variance even on zero-MT passthrough `K4arBf38sHs` (`126.6 s -> 169.9-275.2 s`), while `Ux-TMWnmntM` stayed clean (`COMET 0.8038-0.8093` vs `0.8068`, `0` errors).
- Merged into `agent/main` (`agent/kept/PX-02`).

Moving next to **`TR-01-REG`:** purpose-built self-paced simultaneous streaming (`core/components/translation/continuation.py` upgraded with `spoken_register`) paired with training-free **Korean/English morphosyntactic clause chunking** (the zero-training twin of `<SEG>` — 1x API calls instead of 3.5x, zero LCP-2 wait, built-in `OpenSentence` mid-sentence continuity!), evaluated via COMET/LongYAAL + blind `claude-opus-5-6` bilingual judge!

## 2026-12-22 — DS-BRIDGE-MEM: Mid-sentence bridge, interjection preservation & async session memory (reverted on T1)

Tested bundling `bridge_fragments`, `preserve_interjections`, and non-blocking async `session_memory` on top of `DS-REV`, evaluated with BOTH paired bootstrap COMET/LongYAAL AND blind side-by-side `claude-opus-5-6` bilingual judging (`scratch/opus_blind_eval.py`, strictly dev splits only):
- `ns_dev` (`ko->en`): COMET `+0.0085 [+0.0011, +0.0169]` **better** (`0.7821 -> 0.7906`), `LAAL -70 ms`, blind Opus 5.6 `7-4-4`.
- `ns_kodev` (`en->ko`): COMET `-0.0213 [-0.0328, -0.0099]` **worse** (`0.8632 -> 0.8419`), blind Opus 5.6 `4-10-1`.
- `v3_devlong` (`ko->en`): COMET `-0.0069` n.d. (`LongYAAL -144 ms`), blind Opus 5.6 `4-10-1`.
- Blind `claude-opus-5-6` pinpointed the exact bug in 44 s: `BRIDGE_OPEN_NOTE` fired on EVERY speculative `cascade:revise` draft (since open drafts never end in `.!?`), causing premature mid-phrase truncations (`"let me give"`, `"an older"`, `"저는-"`) and empty boundary splits (`u004`), while 3 extra prompt notes diluted `SPOKEN_REGISTER_NOTE` (`"이모야?"`).
- Reverted on T1 (`agent/rejected/DS-BRIDGE-MEM`).

Moving next to **`PX-02` (Full Async Hard-Commit MT Queue in `cascade:revise`):** eliminates the `850–1350 ms` blocking HTTP wait on `dot`/`vad` hard commits during real-time streaming while keeping 100% identical text/COMET/WER, followed by **`TR-01-REG`** (purpose-built `continuation.py` with `spoken_register` + Korean/English morphosyntactic clause triggers)!

## 2026-12-22 — ASR-REP-WARMUP: `no_repeat_ngram_size=6` & adaptive warmup hop `1.0 s -> 0.5 s` (reverted on T1)

Tested two opt-in zero-slicing Cohere 2.0 worker settings across noisy (`cafe_rest_items`, `cafe_rest_long`) and clean (`ns_dev`, `ns_devlong`, `v3_devlong`) splits:
- `REP6` (`no_repeat_ngram_size=6`): improved noisy `cafe_rest_items` (`0.2848 -> 0.2819`, ko `0.3886 -> 0.3829`) slightly, but regressed clean `v3_devlong` (`+0.0053 [+0.0020, +0.0085]` worse) by blocking natural Korean phrase repeats within a 20 s window.
- `W20H05` (`warmup_sec=2.0, fast_hop_sec=0.5`): slashed `tok_emit` (`-138 to -419 ms`, `better` on all 4 splits) and boosted multi-speaker LID (`+11.2%` clean, `+9.4%` noisy), and slightly improved noisy `cafe_rest_long` (`0.2998 -> 0.2989`), **but `0.5 s` lookahead under `agreement=2` still hurt Korean agglutinative WER on clean longform** (`ns_devlong +0.0144`, `v3_devlong +0.0136` worse, ko `0.1825 -> 0.2082`).
- Reverted on T1 (`agent/rejected/ASR-REP-WARMUP`).

Now pivoting directly to **`DS-BRIDGE-MEM`** (cross-turn mid-sentence continuation bridge, 감탄사/interjection preservation, and non-blocking async long-term entity/topic session memory, evaluated with COMET/LongYAAL + blind `claude-opus-5-6` bilingual judge), followed by **`TR-01-REG`** (self-paced `continuation.py` + morphosyntactic clause chunking) and **`PX-02`** (full async hard-commit MT queue)!

## 2026-12-22 — SP-01: Streaming CAM++ speaker-change boundary flush (reverted on T1)

Tested CPU-only streaming 3D-Speaker CAM++ (`silero+spk`, `thr=0.25` and `0.18`, `consec=2`, `min_turn_sec=1.5`) across clean multi-speaker `ns_devlong`, noisy `cafe_rest_long`, and monologue/interview `v3_devlong`.
- Speaker-change flushes gave big multi-speaker LID jumps (`ns_devlong 0.756 -> 0.836 [+8.0%]`, `cafe_rest_long 0.683 -> 0.793 [+11.0%]`) and faster `tok_emit` (`-108 ms`, `-304 ms`, `-61 ms` all `better`).
- However, because CAM++ needs 1.0 s of Speaker B audio to confirm the change, hard-flushing Cohere's buffer at time `t` sliced directly through Speaker B's opening syllables, degrading WER on every split (`ns_devlong +0.095/+0.057`, `cafe_rest_long +0.108/+0.079`, `v3_devlong +0.014/+0.006` worse).
- Reverted on T1 (`agent/rejected/SP-01`). Lesson: never hard-flush ASR audio mid-voiced-syllable.

Now moving to three zero-slicing, high-ROI experiments:
1. **`ASR-REP-WARMUP`:** Cohere 2.0 `no_repeat_ngram_size=4` (to kill noisy cafe English repetition loops like `"I'm sorry." x4` at zero clean cost) + adaptive warmup hop (`warmup_sec=1.5, fast_hop_sec=0.5` to capture `-250 ms` steady-state ASR latency without `AS-08` cold-start WER damage).
2. **`TR-01-REG`:** Self-paced simultaneous `continuation.py` upgraded with `spoken_register` + Korean/English morphosyntactic clause chunking (zero-training twin of `<SEG>`, 1x API calls, no LCP-2 wait).
3. **`PX-02`:** Full async hard-commit MT queue in `RevisingCascadePipeline` to hide `850-1350 ms` DeepSeek HTTP wait on real-time pacing!

## 2026-12-22 — FE-DNS: Causal streaming GTCRN CPU neural denoising (reverted on T1)

Tested causal streaming GTCRN (`gtcrn_simple.onnx`, 524 KB CPU ONNX via `sherpa-onnx`, `~9 ms/200 ms`, `0` GPU VRAM) in always-on and noise-floor-gated (`-34 dBFS`) modes across real DEMAND cafe + MIT restaurant reverb (`cafe_rest_long`, `cafe_rest_items`), heavy cafe + Arvedi hall reverb (`cafe_heavy_long`), and clean regression guards (`ns_devlong`, `ns_dev`).
- Both modes significantly regressed longform noisy WER (`cafe_rest_long 0.2998 -> 0.3487 [+0.0474 worse]`, `cafe_heavy_long 0.4425 -> 0.5546 [+0.1147 worse]`), slowed `tok_emit` (`+121..+1017 ms worse`), and cut Silero VAD triggers (`40 -> 17`).
- Tag audit on `cafe_rest_items` revealed WHY: Cohere 2.0's 48-layer Conformer handles raw noisy speech better on normal speakers (`A/B/C/D +0.025..+0.058`, `INT +0.212`, `DIS +0.059`, `NUM +0.123` worse under GTCRN), while GTCRN only helped quiet/mumbled `MUM` (`1.258 -> 0.813`) and Speaker E (`0.996 -> 0.767`) by breaking **Cohere beam=2 English repetition loops** (`"I'm sorry." x4`, `"I don't know why." x4`).
- Reverted on T1 (`agent/rejected/FE-DNS`), preserving the dev-only noisy stress dataset YAMLs (`northstar_ko+en-en_dev_cafe_restaurant.yml`, `northstar_ko+en-en_devlong_cafe_heavy.yml`) and `sherpa-onnx` on `agent/main`.

Now believe: do NOT run single-channel tiny neural denoisers ahead of Cohere 2.0 + Silero VAD. Instead, attack the actual measured bottlenecks directly:
1. **`SP-01` (CAM++ CPU streaming speaker-change detection)** on multi-speaker rapid-handoff & overlapping rooms (`ns_devlong` has 83 speaker switches, 50 `<350 ms` rapid handoffs, 3 direct overlaps!).
2. **`TR-01-REG` + `CP-SYNTAX` (Self-paced `continuation.py` with `spoken_register` + Korean/English morphosyntactic clause chunking):** the zero-training twin of `<SEG>` — 1x API calls, no LCP-2 wait, handles disfluent/stuttering speech cleanly.
3. **`ASR-REP` + `AS-WARMUP`:** decoder `no_repeat_ngram_size` to kill noisy cafe repetition loops (`I'm sorry. x4`) at zero clean cost, plus adaptive warmup hop (`1.0 s -> 0.5 s` after 1.5 s) + `PX-02` async commit MT queue!

## 2026-12-22 — DS-STICKY: Draft-anchored monotonic stability (`sticky_draft: true`) (reverted on T1)

Tested passing `prev_draft` into speculative `cascade:revise` calls to stop DeepSeek paraphrase jitter.
- Latency dropped hugely across all 4 dev splits (`v3_devlong 5595 -> 4553 ms [-1,042 ms]`, `v3_ko_devlong 4452 -> 3928 ms [-524 ms]`, `ns_dev -67 ms`, `ns_kodev -53 ms`; LCP commits more than doubled `76->156` / `55->151`).
- However, COMET dropped significantly on 4/4 splits (`-0.0252`, `-0.0182`, `-0.0074`, `-0.0262` worse).
- Log audit revealed a fundamental insight: **independent re-translation in `DS-REV` acts as an implicit semantic uncertainty filter.** Anchoring draft `t` onto draft `t-1` disabled that filter, causing LCP-2 to lock early ASR mishears (`v3_devlong u095` `"The pants are my... my... around me too"`, `-0.221`), premature SOV guesses (`u078`, `-0.222`), and literal idioms (`ns_kodev u018`, `-0.126`).
- Reverted on T1 (`agent/rejected/DS-STICKY`).

Now believe: keep independent re-translation in `DS-REV`, and now tackle **real-world noisy/reverberant/multi-speaker/quiet/stuttering robustness (`FE-DNS` SNR-gated GTCRN CPU neural denoiser + `SP-01` CAMPPlus streaming speaker-change detector)** alongside **latency architectures that preserve quality (`TR-01-REG` self-paced continuation, `AS-WARMUP` adaptive warmup hop `1.0s->0.5s`, and `PX-02` full async commit MT queue)**.

## 2026-12-22 — DS-REV: Concurrent `cascade:revise` with DeepSeek prefix continuation (KEPT, merged into agent/main)

Completed T1 (`ns_dev`, `ns_kodev`), held-out T3 (`v3_en_testlong`, `v3_ko_testlong`), and real-time `async_revise: true` (`ns_devlong-rt`) confirmation for `DS-REV` (`DSREV-PFX`) vs `DSREG1` (`cascade`), with `0` API errors across all 7 splits:
- **`v3_devlong` (`ko->en`):** `LongYAAL 6877 -> 5595 ms` (**`-1,282 ms`**), COMET `0.7993 -> 0.7984` (`-0.0010` n.d.), `0` boundary word duplicates.
- **`v3_ko_devlong` (`en->ko`):** `LongYAAL 4864 -> 4452 ms` (**`-412 ms`**), COMET `0.8497 -> 0.8468` (`-0.0029` n.d.), `0` boundary word duplicates.
- **`ns_dev` (`ko->en`):** `LAAL 3658 -> 3595 ms` (`-63 ms`), COMET `0.7841 -> 0.7821` (`-0.0020` n.d.).
- **`ns_kodev` (`en->ko`):** `LAAL 3743 -> 3516 ms` (**`-227 ms`**), COMET **`0.8593 -> 0.8632` (`+0.0039` n.d.)**.
- **Held-out T3 `v3_en_testlong` (`ko->en`):** `LongYAAL 5347 -> 4582 ms` (**`-765 ms`**), COMET `0.7577 -> 0.7525` (`-0.0052` n.d.).
- **Held-out T3 `v3_ko_testlong` (`en->ko`):** `LongYAAL 4027 -> 3986 ms` (`-41 ms`), COMET **`0.8076 -> 0.8076` (`+0.0001` n.d.)**.
- **Real-Time `ns_devlong-rt` (`async_revise: true`):** `LongYAAL 3894 -> 3812 ms (-82 ms)`, `LongYAAL_CA 4866 -> 4810 ms (-56 ms)`, COMET `0.7672 -> 0.7663` (`-0.0009` n.d.), **blocking RTF `0.307 -> 0.310` (wall `550.28 -> 550.16 s`)** — proving true full-duplex parallel GPU-ASR + HTTP-MT concurrency!
- Merged into `agent/main` (`agent/kept/DS-REV`). Also installed real DEMAND SCAFE cafe noise + MIT/Arvedi restaurant/hall RIRs (`datasets/augment/`) for noisy/reverb/multi-speaker stress testing.

Now believe: next highest-ROI creative paths are:
1. **`DS-STICKY` (Draft-Anchored Monotonic Stability):** pass `previous_draft` into speculative `cascade:revise` calls to stop DeepSeek's opening-word paraphrase jitter that broke LCP-2 (`5595 ms` vs Hy-MT2's `4640 ms`), targeting `< 4500 ms` LongYAAL with zero COMET loss!
2. **`TR-01-REG` (Self-Paced Simultaneous `continuation.py` + `spoken_register` + morphosyntactic clause triggers):** 1x API calls instead of 3.5x, zero LCP-2 wait.
3. **`FE-DNS` (SNR-gated GTCRN CPU neural denoising/dereverberation)** on real DEMAND cafe noise + MIT restaurant reverb (`ns_devlong_cafe_restaurant`, dev scenes 1/2/5/6 only) + clean regression guard.
4. **`SP-01` (CAMPPlus CPU streaming speaker-change detection)** on rapid 83-switch multi-speaker `ns_devlong` + `AS-WARMUP` + `PX-02` async hard-commit MT queue!

## 2026-12-22 — DS-REV: Concurrent `cascade:revise` with DeepSeek prefix continuation (T1 strong win, paused before T3 at OpenRouter 402)

Implemented prompt-based `prefix` continuation + `strip_spoken_prefix` anti-repeat guard + `allow_empty` handling in `ApiTranslation` (`core/components/translation/api.py`, tested in `_test_api.py` 18/18 passing) on branch `agent/x/DS-REV`, and screened `DSREV-PFX` (`force_prefix: true`, `temperature: 0.0`) vs `DSREV-NOPFX` (`force_prefix: false`) on `v3_devlong` and `v3_ko_devlong` paired against `DSREG1`:
- **`DSREV-PFX` (`force_prefix: true`, `0` errors across BOTH splits):**
  - `v3_devlong` (`ko->en`): **`LongYAAL 6877 -> 5595 ms (-1,282 ms = -1.28 s faster!)`**, `COMET 0.7993 -> 0.7984 (-0.0010 [-0.0113, +0.0086] n.d.)`, `76` LCP early commits, **`0` boundary word duplicates** across all 45 early-commit chains.
  - `v3_ko_devlong` (`en->ko`): **`LongYAAL 4864 -> 4452 ms (-412 ms faster!)`**, `COMET 0.8497 -> 0.8468 (-0.0029 [-0.0178, +0.0126] n.d.)`, `55` LCP early commits, **`0` boundary word duplicates** across all 48 early-commit chains.
- **`DSREV-NOPFX` (`force_prefix: false`)** was clearly inferior on `v3_devlong` (`0.7956` COMET, `6185 ms` LongYAAL) and hit **`HTTP 402 Payment Required`** partway through run 4 (`v3_ko_devlong`) once cumulative OpenRouter free-tier usage reached `$0.1958` (`total_credits: 0`, `5,720` total calls).
- Also removed the revoked `...8206` duplicate `OPENROUTER_API_TOKEN` line from `.env` (retaining only the active `...257d` token).
- **Branch `agent/x/DS-REV` (`b0f6b7bb`) is cleanly saved and ready to resume immediately once OpenRouter credits are topped up:** run `DSREV-PFX` on `ns_dev`/`ns_kodev`, held-out T3 (`v3_en_testlong` + `v3_ko_testlong`), and real-time concurrency verification (`DSREV-PFX-ASYNC` with `async_revise: true` on `ns_devlong-rt` and `v3_devlong2-rt`) + head-to-head vs `TR-01` (`continuation`), then merge into `agent/main`.

## 2026-12-22 — DS-CTX-REG: DeepSeek spoken register & fragment context (KEPT, merged into agent/main)

Added opt-in `spoken_register`, `context_on_fragments`, and `bilingual_history` to `ApiTranslation` (`core/components/translation/api.py`, tested in `_test_api.py`).
- **T1 ablation (`ns_dev` + `ns_kodev`):** `context_turns=3` + `bilingual_history` (`DSCTX3`) slightly hurt both splits (`-0.0040`, `-0.0026`) from multi-turn over-anchoring/bleed, whereas adding `spoken_register: true` jumped `ns_kodev` `+0.0130` over `DSCTX3`.
- **Isolated winner `DSREG1` (`context_turns=1`, `context_on_fragments: true`, `spoken_register: true`) vs `DSB2` (`BEAM2` + DeepSeek baseline):**
  - `ns_kodev` (`en->ko`): COMET `0.8327 -> 0.8593` (**`+0.0265 [+0.0088, +0.0458]`, `better`**).
  - `v3_ko_devlong` (`en->ko`): COMET `0.8462 -> 0.8497` (`+0.0035`), `LongYAAL 4937 -> 4864 ms (-73 ms)`.
  - `v3_devlong` (`ko->en`): COMET `0.7973 -> 0.7993` (`+0.0020`), `LongYAAL 6949 -> 6877 ms (-72 ms)`.
  - `ns_dev` (`ko->en`): COMET `0.7867 -> 0.7841` (`-0.0027` n.d.), `LAAL -0.3 ms`.
- **Held-out T3 confirmation (numbers only, 0 errors):**
  - `v3_ko_testlong` (`en->ko`): COMET **`0.7897 -> 0.8076` (`+0.0178 [+0.0040, +0.0301]`, `better`)**, `LongYAAL 4112 -> 4027 ms (-85 ms)`.
  - `v3_en_testlong` (`ko->en`): COMET **`0.7416 -> 0.7577` (`+0.0161 [-0.0001, +0.0311]`)**, `LongYAAL 5342 -> 5347 ms (+5 ms)`, `RTF 0.265 -> 0.256`.
- **Log-verified human quality fixes:** fixed 반말 drops (`ns_kodev u028` `+0.191`, `u005` `+0.190` `목요일인데 방금 술을 네 병이나 시킨 거예요?`, `K4arBf38sHs` Turn 4 `어, 그래.` -> `어, 그래요.`, `v3_ko_devlong u036` `+0.214`) and natural English phrasing (`v3_devlong u041 +0.178`, `u118 +0.167`).
- Also verified via `events.jsonl` audit that `HG-02` (VAD-gated pre-roll intake) has zero headroom on dev (`0` silence-gap commits, `94.6–99.9%` VAD coverage) and skipped it cleanly.

Now believe: DeepSeek translation quality (`0.8593` `ns_kodev`, `0.8497` `v3_ko_devlong`, `0.8076` T3 `ko`, `0.7577` T3 `en`) is dramatically ahead of local Hy-MT2, and the single biggest remaining gap in the entire system is **end-to-end streaming latency (`v3_devlong LongYAAL 6877 ms`, `v3_ko_devlong 4864 ms`)** because plain `cascade` waits for full `.?!`/VAD commits. Next: **`DS-REV` — add prefix-continuation support to `ApiTranslation` and bring `cascade:revise` (`clause_snap`, `force_prefix`, `tail_mask`, `max_wait_words: 4`, `async_revise: true`) to DeepSeek v4.1 Flash** for TRUE concurrent GPU-ASR + Network-MT execution (and compare head-to-head against `translation: continuation` `TR-01`)!

## 2026-12-22 — FE-03: Causal streaming noise-gated AGC + 80 Hz HPF (reverted on T1)

Wired optional `enhancement` into `stages.hear` (`cascade`, `cascade:revise`, `cascade:v2`) and tested `AgcEnhancer` (`target=-20 dBFS`, `floor=-42 dBFS`, 80 Hz HPF, linear peak limit `0.95`) in both bidirectional (`[-6, +15 dB]`) and boost-only (`[0, +15 dB]`) modes on `ns_dev`, `ns_devlong`, and `v3_devlong` (`$0` pure-ASR vs `BEAM2`).
- Both variants were net negative on WER (`ns_dev +0.0049 / +0.0002`, `ns_devlong +0.0008 / +0.0052`, `v3_devlong +0.0021 / +0.0033` n.d.) and **significantly regressed `ns_devlong` `tok_emit` (`+63.9 ms` / `+95.8 ms` worse)**.
- Log inspection showed why streaming AGC differs from offline whole-clip normalization: 200 ms chunk gain updates introduce non-stationary amplitude steps that perturb utterance-start mel features (`ns_106` `그럼요. 네,` -> `여대`, `ns_081` `어. 넘어갔나?` -> `Oh. 너무 건너?`, `ns_115` `2차` -> `이 차`) and boost quiet breath/pauses enough to delay Silero VAD silence triggers (`scene6 tok_emit 804 -> 951 ms`).
- Reverted on T1 (`agent/rejected/FE-03`).

Now believe: do not put time-varying dynamic gain ahead of VAD + Cohere 2.0. Move next to **`HG-02` (VAD-gated speech intake with pre-roll ring buffer)** to eliminate silence decodes/hallucinations and cut RTF, then pivot heavily into the **DeepSeek translation + commit/parallel execution backend (`DS-CTX-REG` + `DS-REV` / `TR-01`)** where the largest end-to-end COMET (+register/context) and latency (`-1.5 to -2.0 s` LongYAAL) gains live.

## 2026-12-22 — AS-02B: Confidence-gated forced configured-language decode (`force_lang_margin=1.5`) (reverted on T3)

Screened `force_lang_margin` (`0.0` vs `1.5`) on `ns_dev`, `ns_devlong`, `v3_devlong`, and ran held-out T3 `v3_testlong` for `FLANG15`.
- Dev: killed all foreign-script leaks (`ns_dev 2->0`, `ns_devlong 1->0`), fixed `ns_013` (`딩봉 -> 띵동`) and `scene5` (`아직의 그 -> 아재 개그`), `ns_dev` WER `-0.0023` / CER `-0.0113`. However on `v3_devlong`, forcing `<|ko|>` transliterated inline English (`input is king -> 인풋이 킹`, WER `+0.00095`).
- Held-out T3 `v3_testlong`: WER `+0.0012 [-0.0010, +0.0045]` n.d., CER `+0.0013` n.d., **`token_emission_ms +22.3 ms [+3.7, +54.0]` worse** -> fails 6.4.4, reverted (`agent/rejected/AS-02B`).
- Also moved `datasets` from `~/Desktop/archive/skkai/datasets` to `~/Desktop/projects/skkai/datasets` and updated `.env` + `agent/SETTINGS.md`.

Now believe: Cohere 2.0 FP16 `beam=2` + `AS-02` + `AS-EP` + `FRAG-MERGE` + `LANG-GUARD` is near its streaming single-model ceiling without weight updates — the two highest-ROI frontiers now are:
1. **Front-end / new system modules (`FE-03` causal streaming AGC + high-pass filter wired into `stages.hear`, plus `HG-02` VAD-gated speech intake)**
2. **Full-system Commit Controller + Parallel Execution + Translation Backend (`DS-REV`: bringing `cascade:revise` + `TAIL-MASK` + `CP-05` + `PX-01` async concurrent speculative MT + `TR-06` polite spoken register + `CX-01` multi-turn/fragment context to DeepSeek v4.1 Flash!)**

## 2026-12-22 — AS-08: Alignment-head `tail_hold_sec=0.35` & `hop_sec=0.5` 2x2 screen (reverted on T1)

Benchmarked Cohere 2.0 `alignment_head` word timestamps (`+0.8 ms` GPU / `7.2 ms` CPU per hop) and screened 2×2 `hop_sec` (`1.0 / 0.5`) × `tail_hold_sec` (`0.0 / 0.35`) on `ns_dev`:
- `TH35` (`h=1.0, th=0.35`): WER `0.1438 -> 0.1448`, `tok_emit 562 -> 568 ms` (only 1/89 item changed).
- `H05` (`h=0.5, th=0.0`): **`tok_emit 562 -> 277 ms (-285 ms!)`**, **but ko WER `0.1543 -> 0.1752 (+0.021)`**, `foreign 2 -> 3`.
- `H05TH35` (`h=0.5, th=0.35`): `tok_emit 291 ms`, ko WER still `0.1752` (`en` improved `0.1352 -> 0.1314`).
Log audit revealed two crisp mechanisms: (1) under `agreement=2`, agreed words already appeared `>= hop` seconds ago, so `tail_hold_sec=0.35` is redundant; (2) `hop=0.5` hurts Korean WER on **cold-start 0.5 s hops** (`ns_039` `ははは。`, `ns_031` `You didi`, `ns_081` `Oh.`, `ns_093` `Uh...`, `ns_017` `주세요.` bleed) before enough speech exists to identify the language.
Reverted on T1 (`agent/rejected/AS-08`).

Now believe: the fastest, cleanest remaining wins before fine-tuning are:
1. **`AS-02B` (Forced configured-language decode / margin + cold-start warmup):** stops `<|unklang|>` Japanese leaks (`うん。`, `どうよ。`, `ええ。`, `ははは。`) and wrong-language cold starts (`You didi`, `Oh.`), which ALSO unlocks `hop=0.5` low-latency streaming!
2. **`FE-03` (Causal loudness normalization / AGC frontend):** boosts quiet speakers (`spk=E`, `v3_dev` ko WER `-0.0034` offline).
3. **`HG-02` (VAD-gated ASR intake / silence word filter):** stops pre-speech/trailing-silence hallucinations (`주세요.`, `하겠습니다.`, `Long time no see.`).
4. **Cohere 2.0 8-layer decoder LoRA / `<SEG>` fine-tuning:** breaks through the base 2B model ceiling on conversational Korean.

## 2026-12-21 — AS-07: Free open-sentence decode (`unforced_open: true`) (reverted on T1)

Tested removing forced-prefix lock-in on the uncommitted open sentence (`unforced_open: true`, locking via op `L` only on dot commits).
T1 screen vs `BEAM2` mainline:
- `ns_dev`: WER `0.1438 -> 0.1419` (en `0.1333 -> 0.1238`, ko `0.1543 -> 0.1600`), **but `tok_emit` regressed `+165 ms` (`562 -> 728 ms`)**, RTF `0.165 -> 0.197`; fixed `ns_025` (`day -> date`), `ns_042` (`컴펌 -> 컨펌`), `ns_043`, `ns_091`, but regressed `ns_115` (`2차 -> 이 차`) and `ns_081`.
- `v3_devlong`: **`8oL03cm1kMc` WER blew up `0.1998 -> 0.2360`** (dropped 25-word & 16-word clauses when 20 s trim fired while punctuation flicker reset `open_agreed` to empty!), **`iYlfxC9AubA` `0.0558 -> 0.0840`** (50 words dropped), and **`tok_emit` jumped `+303..+769 ms`** across all 4 videos!
Reverted immediately on T1 (`agent/rejected/AS-07`).

Now believe: forced-prefix decoding is essential for streaming LCP stability & low emission latency — fixing early-tail lock-in must happen by **holding back unstable live-tail words** (using Cohere 2.0's built-in `alignment_head` word timestamps, `AS-08`), NOT by unlocking the entire open sentence!
Next: **`AS-08`** (alignment-timestamp live-tail holdback + faster `hop_sec=0.5`) and **`AS-02B`** (confidence-gated forced configured-language decode to kill Japanese leaks).

## 2026-12-21 — ASR-2B-BEAM: `num_beams=2` in Cohere Transcribe 2.0 FP16 streaming (kept)

Offline-vs-streaming ceiling audit on Cohere 2.0 (209 dev items) showed beam search improved both `ns_dev` and `v3_dev` Korean WER with zero English loss (unlike Nano `ASR-BEAM`). Added opt-in `num_beams` (default 1) to `worker.py` and `transcriber.py`, swept `1 / 2 / 4` on pure-ASR (`$0` API cost) across `ns_dev`, `v3_devlong`, `v3_dev`, and clean held-out T3 `v3_testlong`.
Results (`beam=2` vs greedy `beam=1`):
- `v3_devlong` (4 videos): WER **`-0.0045 [-0.0085, -0.0005]` better** (`0.1372 -> 0.1326`, ko `0.1911 -> 0.1825`, en `0.0833 -> 0.0827`), CER `0.0990 -> 0.0972`, RTF `0.209 -> 0.229`, 0 degenerate decodes.
- `v3_dev` (441 items): WER `-0.0082`, CER `-0.0038`, empty outputs `2 -> 1`.
- `ns_dev` (89 items): item-mean WER `-0.0015`, CER `-0.0012`, `tok_emit -19 ms`.
- Hand-read log diffs verified real meaning/entity fixes (`ns_115` `이 차 -> 2차`, `ns_081` `너무 건너 -> 넘어갔나`, `8oL03cm1kMc` `팩지 -> 백지`, `만다리노 -> 만다린어`, `안녕하시어요 -> 안녕하세요`, `컴프리엔서블 인풋 -> Comprehensive Input`, `스티븐 크라시 -> 크라신`, `iYlfxC9AubA_0067` dropped `Long time no see.` hallucination).
- Held-out T3 `v3_testlong`: paired **CER `-0.0006` better**, WER `-0.0003` (`en 0.0976 -> 0.0960`, `ko 0.1764 -> 0.1750`), `tok_emit -3.9 ms`, RTF `0.210 -> 0.227`. (`beam=4` regressed T3 mixed `en+ko` to `0.3543` and corrupted `SRT -> 스탈티` on `ns_091`, so `beam=2` is the clean winner.)

Now believe: `num_beams=2` on Cohere 2.0 FP16 is a clean, generalizable accuracy upgrade; remaining streaming losses (`ns_016` hallucination, `ns_036` opening mishear/dup, `ns_029`/`ns_099` Japanese leaks) come from `forced`-prefix lock-in and `<|unklang|>` decoding.
Next: **`AS-07`** (eliminate `forced`-prefix lock-in on the uncommitted open sentence via free open-sentence re-decode + window trim at commits).

## 2026-12-21 — DS-BASE: Cohere 2.0 (FP16) + DeepSeek v4.1 Flash baseline & ASR-only pivot (kept)

User fixed the stack to Cohere Transcribe 2.0 (standalone GPU) + DeepSeek v4.1 Flash (OpenRouter `OPENROUTER_API_TOKEN`), and instructed to focus strictly on **transcription accuracy & latency** after this baseline completes.
Verified Cohere 2.0 standalone fits on the 6 GB RTX 1000 Ada (`4,716–4,988 MiB / 6,141 MiB`, `RTF 0.21–0.29`). OpenRouter ran 567 calls across all 4 dev splits (`$0.017`, `0` errors).
Paired vs `PX-01` (`HYMAIN`, Cohere 2.0 4-bit + Hy-MT2 4-bit):
- `ns_dev`: COMET **`+0.0369 [+0.0165, +0.0588]` better** (`0.7452 -> 0.7821`), WER `0.1390 -> 0.1429` n.d.
- `ns_kodev`: COMET `+0.0178 [-0.0063, +0.0425]` (`0.8124 -> 0.8302`).
- `v3_devlong`: COMET **`+0.0160 [+0.0029, +0.0291]` better** (`0.7808 -> 0.7968`), **WER `+0.0033 [+0.0003, +0.0085]` worse** (`0.1338 -> 0.1372`), LongYAAL `6157 -> 6747 ms`.
- `v3_ko_devlong`: COMET `+0.0024` (`0.8340 -> 0.8364`), LongYAAL `4588 -> 5551 ms`.

**Key ASR discovery:** `CohereLabs/cohere-transcribe-2.0` has native checkpoint `dtype: bfloat16`. `worker.py` was casting `quant=none` to `torch.float16`, causing a statistically significant WER regression vs 4-bit NF4 (which used `bfloat16` compute)!
Next: pure-ASR optimization loop on Cohere Transcribe 2.0 — start with native BF16 dtype fix + offline-vs-streaming ceiling audit, configured-script vocabulary mask, beam search / unforced tail / alignment-margin streaming latency, multi-module AGC/VAD/two-pass, and Cohere 2.0 QLoRA/SEG fine-tuning.

## 2026-12-17 — PX-01: Non-blocking async concurrent speculative MT in `cascade:revise` (kept)

Preflight: GPU idle, `/mnt/T7` mounted, `agent/main@498fd6e3`.
In synchronous `cascade:revise`, every speculative MT hop blocked `listen()` for 350-450 ms on the audio ingestion path, inflating blocking RTF to 0.35-0.37 and delaying subsequent ASR chunks even though 4/5 real-time 200 ms chunks sit idle between 1.0 s ASR hops.
Change: added opt-in `async_revise: true` (default `false`) in `core/pipeline/revise.py`: runs speculative re-translation in a single coalesced background `asyncio.Task`, harvesting completed drafts on subsequent chunks and awaiting cleanly before hard commits/finish. 21/21 unit tests pass.

Ran (real-time pacing, back-to-back A/B vs `CP-05` sync mainline, `agent/runs/1218-0127..0215-PX01-*`):
- `ns_devlong-rt` (4 scenes): `RTF` **0.350 -> 0.313 (-10.6%)**, `token_emission_ca_ms` **-30.7 ms [-46.1, -17.9] better** (p50 **1046.7 -> 989.7 ms, -57.0 ms**, p90 **2399.7 -> 2302.1 ms, -97.5 ms**), `LongYAAL_CA` `4562.8 -> 4576.3 ms`, `COMET 0.7369 -> 0.7369 (+0.0000)`, `WER 0.0`.
- `v3_devlong2-rt` (17.6 min): `RTF` **0.370 -> 0.308 (-16.8%)**, `token_emission_ca_ms` `975.0 -> 935.9 ms` (p50 **883.4 -> 827.3 ms, -56.1 ms**), `LongYAAL_CA` **5093.0 -> 5088.6 ms (-4.4 ms)**, `COMET 0.7933 -> 0.7933 (+0.0000)`, `WER 0.0`.
Kept as new mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard_tmask_mw4_async`.

Now believe: overlapping speculative MT with real-time audio arrival completely eliminates the compute overhead of re-translation (bringing RTF below single-pass `ASR-2B-Q4`) with zero text or quality change.
Next: run final end-to-end milestone verification comparing our full new mainline directly against original `B0-P` (`asr.cohere-nano+mt.hy-mt2-1.8b.yml`) and pre-session mainline (`_lid_ctx0_ep0`) across real-time latency, dev, and held-out T3 splits, and update `agent/HANDOFF.md`.

## 2026-12-17 — CP-05: Bounded `max_wait_words: 4` fallback + mixed-script passthrough guard (kept)

Preflight: GPU idle, `/mnt/T7` mounted, `agent/main@689504a7`.
Audit of `TAIL-MASK` found 24 long unpunctuated emits on `v3_devlong` and 11 on `v3_ko_devlong`.
Change: added opt-in `max_wait_words` (default `0`; swept `8 -> 4`) with `DANGLING_TAIL` function-word trim in `core/pipeline/revise.py`, plus fixed a mixed-script same-language passthrough prefix bug discovered on `8oL03cm1kMc` during `mw8` (`LLMTranslator._translate_sync` strips `prefix` on same-language passthrough; `_maybe_revise` skips when `not src_lang and detected == target`). 20/20 unit tests pass.

Ran (fast, vs `TAIL-MASK` mainline): `mw8` screen (`v3_devlong` -22 ms / COMET +0.0000, `v3_ko_devlong` -10 ms / COMET -0.0000), then `mw4` full T2 + T3 (`agent/runs/1218-0027..0114-CP05mw4-*`):
- `v3_devlong` (`ko->en`, n=147): LongYAAL **4716.9 -> 4640.3 ms (-76.6 ms)**, COMET **0.7749 -> 0.7782 (+0.0033 [-0.0052, +0.0172])**, dups `10 -> 10`.
- `v3_ko_devlong` (`en->ko`, n=294): LongYAAL **4248.9 -> 4141.8 ms (-107.1 ms)**, COMET `-0.0005 [-0.0015, +0.0002]` n.d., RTF `0.432 -> 0.429`, dups `3 -> 3`.
- `ns_dev`: LAAL `-5.4 ms`, COMET `+0.0004`; `ns_kodev`: LAAL `-40.7 ms`, COMET `+0.0001`.
- Held-out T3 `v3_en_testlong`: LongYAAL `3968.0 -> 3972.6 ms (+4.6 ms)`, COMET **+0.0010 [-0.0001, +0.0025]**, RTF `0.333 -> 0.332`.
- Held-out T3 `v3_ko_testlong`: LongYAAL **3827.1 -> 3776.4 ms (-50.7 ms)**, COMET **+0.0012 [-0.0002, +0.0032]**, RTF `0.393 -> 0.385`.
Kept as new mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard_tmask_mw4`.

Now believe: with `force_prefix: true` (`TR-09`) + `tail_mask: true` + `DANGLING_TAIL` trim, breaking unpunctuated agreed prefixes at `max_wait_words=4` improves BOTH latency AND COMET (5/6 splits positive including both T3 held-out splits!).
Next: `PX-01` (non-blocking async concurrent speculative MT in `cascade:revise`), validated on real-time `ns_devlong-rt` and `v3_devlong2-rt`.

## 2026-12-17 — TAIL-MASK: Live-tail-relative `mask_k` in `cascade:revise` (kept)

Preflight: GPU idle, `/mnt/T7` mounted, `agent/main@e6d40a44`.
Audit of `LANG-GUARD` `v3_ko_devlong` (`K4arBf38sHs 1-23s`) found `safe_len = lcp_length(window) - mask_k` systematically hid agreed clause boundaries whenever `draft[t-1]` ended at or diverged right after a comma, even when `draft[t]` already had 5+ tokens past that boundary.
Change: added opt-in `tail_mask: true` (default `false`) in `core/pipeline/revise.py` (`safe_len = min(lcp, len(latest) - mask_k)`), plus unit tests in `_test_revise.py` (18/18 pass).

Ran (fast, vs `LANG-GUARD` mainline): `v3_devlong`, `v3_ko_devlong`, `ns_dev`, `ns_kodev`, and clean held-out T3 `v3_en_testlong`, `v3_ko_testlong` (`agent/runs/1217-2039..2123-TMASK-*`).
Came out (paired bootstrap 95% CI):
- `v3_devlong` (`ko->en`, n=147): LongYAAL **5102.1 -> 4716.9 ms (-385.2 ms)**, COMET `-0.0018 [-0.0064, +0.0022]` n.d., RTF `0.357 -> 0.346`, LCP share `15.4% -> 20.3%`, boundary 3-gram dups `11 -> 10`.
- `v3_ko_devlong` (`en->ko`, n=294): LongYAAL **4511.4 -> 4248.9 ms (-262.5 ms)**, COMET **+0.0011 [-0.0048, +0.0080]** n.d., RTF `0.445 -> 0.432`, LCP share `7.8% -> 14.0%`, dups `3 -> 3`.
- `ns_dev`: LAAL **-48.6 ms [-105, -10] better**, COMET `-0.0023` n.d., RTF `0.252 -> 0.249`.
- `ns_kodev`: LAAL **-149.4 ms [-326, -37] better**, COMET `-0.0023` n.d., RTF `0.256 -> 0.256`.
- Held-out T3 `v3_en_testlong`: LongYAAL **4143.0 -> 3968.0 ms (-175.1 ms)**, COMET **+0.0004 [-0.0025, +0.0028]** n.d., RTF `0.346 -> 0.333`, LCP `6.8% -> 11.1%`.
- Held-out T3 `v3_ko_testlong`: LongYAAL **4048.0 -> 3827.1 ms (-220.9 ms)**, COMET **+0.0004 [-0.0026, +0.0038]** n.d., RTF `0.395 -> 0.393`, LCP `1.9% -> 7.3%`.
Kept as new mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard_tmask`.

Now believe: anchoring `mask_k` to the live tail of `latest` rather than `lcp` is strictly superior — faster latency AND faster compute (shorter continuation decodes) with zero quality loss.
Next: `CP-05` (bounded `max_wait_words` fallback for unpunctuated long monologues) and `PX-01` (non-blocking async concurrent speculative MT for real-time `LongYAAL_CA` & `TTS backlog`).

## 2026-12-17 — AS-15: Abbreviation & ellipsis-safe dot-commit boundary (reverted on T1 screen)

Preflight: GPU idle, `/mnt/T7` mounted, `agent/main@a91e87ff`.
Checked per-item COMET on `AS15-ns_kodev` (`agent/runs/1217-100309-AS15-ns_kodev-fast`, branch `agent/rejected/AS-15`): only 3 items differed (`ns_117` +0.0073, `ns_108` -0.0108, `ns_010` -0.0819 where merging across `...` made Hy-MT2 transliterate `Mild` as `미들/마일드`). Overall `ns_kodev` COMET `-0.0022 [-0.0068, +0.0004]` n.d., BLEU `+0.039`, `laal_ms +45 ms`. Reverted quickly per screening protocol.
Next: `CP-09` (direction-aware Korean clause-snap in `cascade:revise`), then `CP-05` (bounded max-wait commit fallback) and `PX-01` (non-blocking async speculative MT).

## 2026-12-17 — Session checkpoint: Hy-MT2 precision/MBR probe + AS-15 paused for shutdown (handoff written)

Preflight: GPU idle after cleanly stopping `AS-15` T1 screen (`task-646`) at user shutdown request. Mainline unchanged at `agent/main@2f0f26b2` (`asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard`).
Probed (`agent/scratch/probe_hymt.py`, 89 northstar dev items, scored with `wmt22-comet-da`):
- `Hy-MT2-1.8B` `4bit_greedy`: COMET `0.7759` (`ko->en 0.7475`, `en->ko 0.8124`), `348 ms/call`, `1232 MiB` load / `1724 MiB` peak.
- `Hy-MT2-1.8B` `bf16_greedy`: COMET `0.7667` (`-0.009` worse), `430 ms/call` (slower), `4184 MiB` load / `4656 MiB` peak (OOMs next to 1.5 GB Cohere 2.0).
- `Hy-MT2-1.8B` `bf16_mbr5` (chrF-MBR, 1 greedy + 4 sampled): COMET `0.7671` (`+0.0004` over `bf16_greedy`), `906 ms/call` (2.1x slower).
Also audited noise/hallucination status: `datasets/augment/` has no room/noise `.wav` files installed locally, and Cohere 2.0 4-bit has ~0 silence hallucinations on clean/real dev runs.
Started `AS-15` (`safe_sentence_end: true` on branch `agent/x/AS-15@ce47f909`, 17/17 tests pass); `AS15-ns_kodev` completed (`agent/runs/1217-100309-AS15-ns_kodev-fast`): fixed `ns_108` (`Mr. Kim` -> `킴 씨`) and `ns_117`, while merging `ns_010` (`Mild is...`) slightly shifted Hy-MT2 transliteration (`ns_kodev` COMET `-0.0022` n.d., BLEU `+0.039`, LAAL `+45 ms`). Paused before `AS15-ns_dev` finished; wrote full continuation guide in `agent/HANDOFF.md`.

Next: read `agent/HANDOFF.md` — wrap up or refine `AS-15` (abbreviations-only), then build `CP-09`/`CP-05` (direction-aware Korean clause-snap + bounded max-wait commit controller) and `PX-01` (non-blocking async speculative MT in `cascade:revise`).

## 2026-12-17 — LANG-GUARD: Script-consistent commit language guard + majority-script `guess_lang_code` (kept)

Preflight: GPU idle (6 GB), `/mnt/T7` mounted, $0 API budget. Mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix`.
Audit of CP-02d mainline found 7 untranslated English/code-switched commits on `v3_ko_devlong` (5 pure-English sentences mislabelled `lang='ko'` by stale 3s encoder-tail LID, plus 2 code-switched sentences routed to `ko` by first-Hangul-wins `guess_lang_code`), plus `ns_121` on `ns_kodev` and Japanese `うん。` mislabelled `lang='en'` on `ns_dev`.
Change: added opt-in `script_language_guard: true` (default `false`) to `CohereTranscriber.commit_language` and `RevisingCascadePipeline._open_language` (single configured script overrides stale tail LID; mixed/foreign script returns `""`), upgraded `guess_lang_code` in `local_translator.py` to weighted majority script (`Hangul/Kana/Han * 2` vs `Latin`), and added `_needs_mixed_translation` so mixed-script text translates when it contains foreign script or `>= 3` lowercase English words (leaving Korean acronym lines like `PPT`/`KTX`/`SRT` verbatim). 33/33 unit tests pass.

Ran (fast, vs CP-02d mainline): `ns_dev`, `ns_kodev`, `v3_devlong`, `v3_ko_devlong`, and clean held-out T3 `v3_en_testlong`, `v3_ko_testlong` (`agent/runs/1217-0850..0948-LG-*`).
Came out (paired bootstrap 95% CI):
- `v3_ko_devlong` (`en->ko`, n=294): COMET **+0.0048 [+0.0012, +0.0098] better** (`0.8256 -> 0.8304`), `lang_detect_accuracy` **0.9475 -> 0.9600**, LongYAAL `4507 -> 4511 ms`, WER 0.0, all 7 untranslated commits fixed.
- `v3_devlong` (`ko->en`, n=147): COMET `0.0000`, LongYAAL `5102 -> 5102 ms`, `lang_detect_accuracy` **0.9475 -> 0.9600**, RTF `0.362 -> 0.357` (skipped redundant MT on pure-English turns).
- `ns_kodev`: COMET `+0.0024 [0.0000, +0.0072]`, LAAL `-5 ms`; `ns_121` translated cleanly, `PPT`/`KTX`/`SRT` untouched.
- `ns_dev`: COMET `-0.0029 [-0.0087, 0.0000]` n.d., BLEU `+0.61`; only `ns_029` changed (`うん。` -> `Yes.`).
- Held-out T3 `v3_ko_testlong` (`en->ko`, n=269): COMET **+0.0015 [0.0000, +0.0037]**, `lang_detect_accuracy` **0.9951 -> 0.9975**, LongYAAL `4048 -> 4048 ms`, RTF `0.397 -> 0.395`.
- Held-out T3 `v3_en_testlong` (`ko->en`, n=69): COMET `0.0000`, `lang_detect_accuracy` **0.9951 -> 0.9975**, LongYAAL `4143 -> 4143 ms`.
Kept as new mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard`.

Now believe: commit-language routing is now near-ceiling (`0.9975` on held-out v3 testlong, `0.9600` on devlong).
Next: audit cafe+restaurant noise & hallucination slices (dev-only scenes `[scene1, scene2, scene5, scene6]` + FLEURS hallu) and implement `HG-02` (VAD-grounded non-speech gate) / `HG-01` (loop/hallucination guard), plus investigate `CP-05`/`PX-01` latency & quality gains.

## 2026-12-17 — CP-02: Re-translation + Clause-Snapped LCP-2 Commit Controller with Hard Prefix Forcing (kept)

Preflight: GPU idle (6 GB), `/mnt/T7` mounted, $0 API budget. Mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4`.
Change: added opt-in hard assistant-prefix forcing (`prefix=""`) to `LLMTranslator` / `LocalTranslation` (`TR-09`) and implemented
`RevisingCascadePipeline` (`cascade:revise` in `core/pipeline/revise.py`, 7 unit tests in `_test_revise.py`). On every ASR hop (+2 words
after 4 words), re-translates the open ASR-confirmed clause with `prefix=" ".join(spoken_tokens)` so Hy-MT2-1.8B generates strictly
the continuation; emits irreversible target clauses once `k=2` consecutive drafts agree minus `mask_k=2` tail words snapped to the last
target clause punctuation (`clause_snap: true`, `min_emit_words: 3`); continues from `prefix` at turn close (reusing cached continuation
if source unchanged).

Ablation on dev + continuous `v3_devlong`:
- CP-02a (raw LCP-2, free re-translation): `v3_devlong` LongYAAL -1829 ms, but COMET -0.0254 worse (mid-phrase cuts after 'of'/'at'/'But' + suffix-alignment drops).
- CP-02b (no mid-turn dot cuts): `ns_dev` LAAL +480 ms, `ns_kodev` +338 ms, COMET -0.0096 n.d. (abandoned).
- CP-02c (`clause_snap: true`, free re-translation): `v3_devlong` LongYAAL -1962 ms, `ns_dev` COMET -0.0002 / `ns_kodev` -0.0008, but `v3_devlong` still -0.0184 worse (1-word accidental match on 'there' at word 77 dropped 65 words).
- **CP-02d (`clause_snap: true` + `force_prefix: true`, `TR-09`)**: eliminated alignment & rewording losses completely!
  - `v3_devlong` (`ko->en`): LongYAAL **6858 -> 5102 ms (-1756 ms)**, COMET **-0.0022 [-0.0057, +0.0022] n.d.**, WER 0.0, dup_units 6->6, RTF 0.362.
  - `v3_ko_devlong` (`en->ko`): LongYAAL **4838 -> 4507 ms (-331 ms)**, COMET **-0.0016 [-0.0039, +0.0000] n.d.**, WER 0.0, dup_units 1->1, RTF 0.429.
  - `ns_dev`: COMET 0.0000, LAAL -51 ms; `ns_kodev`: COMET +0.0012, LAAL -5 ms.
  - Held-out T3 `v3_en_testlong`: LongYAAL **4623 -> 4143 ms (-480 ms)**, COMET **-0.0004 [-0.0116, +0.0123] n.d.**, WER 0.0, RTF 0.340.
  - Held-out T3 `v3_ko_testlong`: LongYAAL **4081 -> 4048 ms (-33 ms)**, COMET **+0.0003 [-0.0001, +0.0009] n.d.**, WER 0.0, RTF 0.397.
  - Real-time `ns_devlong-rt`: **LongYAAL_CA 4771 -> 4722 ms (-49 ms)**, **TTS backlog p90 17.54 -> 15.54 s (-2.00 s)**, COMET -0.0001 n.d., RTF 0.324 -> 0.366 (+13%, <0.50).
Kept as new mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix`.

Now believe: hard assistant-prefix forcing on a causal MT model + clause-snapped LCP-2 is the exact mechanism needed to make
re-translation work for irrevocable spoken output — winning back 0.5-1.8 s of longform latency (and 2.0 s of TTS backlog) with zero
quality loss and zero duplication.
Next: `LANG-FIX` (majority-script `guess_lang_code` + wrong-script guard) and `HG-01`/`HG-02` (hallucination & VAD-grounded non-speech guards).

## 2026-12-17 — TR-02: Local 4B 4-bit translator swap vs Hy-MT2-1.8B 4-bit (reverted; Hy-MT2 wins cleanly)

Preflight: GPU idle (6 GB), `/mnt/T7` mounted, $0 API budget. Mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4`.
Tested three 4B 4-bit local models next to Cohere 2.0 4-bit (all fit cleanly on 6 GB, RTF 0.23-0.26, `context_turns: 0`) on
northstar dev (`ns_dev` ko->en, `ns_kodev` en->ko):
- `unsloth/gemma-3-4b-it-bnb-4bit` (~3.1 GB): ko->en -0.0139 [-0.0314, +0.0024] n.d., en->ko -0.0263 [-0.0547, -0.0002] worse.
- `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` (~2.6 GB): ko->en -0.0249 [-0.0441, -0.0065] worse, en->ko -0.0324 [-0.0594, -0.0051] worse.
- `Infomaniak-AI/vllm-translategemma-4b-it` (4-bit, ~3.1 GB): ko->en +0.0008 [-0.0154, +0.0190] n.d., en->ko -0.0225 [-0.0445, -0.0035] worse.

Now believe: `Hy-MT2-1.8B` (4-bit, 1.2 GB VRAM) is clearly the best local ko<->en translator on this GPU — swapping MT models alone
does not beat it (confirming the research review's core thesis). The real remaining levers are system-level:
(1) `CP-02` re-translation + LCP agreement commit controller (revise open sentence on every ASR hop, commit only stable prefixes,
    winning back latency while keeping/improving full-sentence quality!),
(2) `LANG-FIX` majority-script `guess_lang_code` (fixes code-switched English lines with 1 Hangul word passing through untranslated),
(3) `HG-01` / `HG-02` hallucination & VAD-grounded non-speech guards, and `PX-04` MBR / `AS-07` free re-decode.
Next: build and test `CP-02` (re-translation + LCP agreement commit controller) and `LANG-FIX` / `HG-02`.

## 2026-12-17 — ASR-2B-Q4: Cohere Transcribe 2.0 (2B) + Hy-MT2 1.8B both on 6 GB GPU via 4-bit NF4 (kept)

Preflight: GPU idle (RTX 1000 Ada 6 GB), `/mnt/T7` HF cache mounted, $0 API budget, user approved installing `bitsandbytes`.
Change: installed `bitsandbytes==0.51.0` in `bench/` and `core/components/transcription/cohere/` (+ `accelerate`); added opt-in
`quant` (`4bit`/`8bit`, off by default) on `CohereTranscriber`/`worker.py` skipping `lm_head`, `proj_out`, `alignment_head`.
VRAM probes: Cohere 2.0 4-bit = 1489 MiB alloc (1505 MiB peak), Hy-MT2 1.8B 4-bit = 1232 MiB alloc (~2.7 GB combined on GPU).
FP16 Cohere 2.0 + 4-bit Hy-MT2 OOMed on T0 smoke; 4-bit + 4-bit passed T0 smoke cleanly (RTF 0.248, translate p50 0.40 s vs 5.0 s CPU).

Ran (fast, vs `fm4` mainline): all 4 dev splits (`ns_dev`, `v3_dev`, `ns_kodev`, `v3_kodev`), continuous `v3_devlong`, and T3 held-out
`v3_en_test` & `v3_ko_test` (`agent/runs/1217-0254..0406-ASR2B-q4q4-*`).
Came out (paired bootstrap 95% CI):
- Dev pooled `ko->en` COMET: **+0.0166 [+0.0063, +0.0268] better** (`v3_dev` **+0.0174 [+0.0059, +0.0291]**, `ns_dev` +0.0143 n.d.).
- Dev Korean WER: `ns_dev` **-0.0860 [-0.1539, -0.0341] better** (0.284->0.198), `v3_dev` **-0.0382 [-0.0602, -0.0184] better** (0.200->0.162); `ns_dev` en WER **-0.0165 better**; `meaning_asr` 12->7 (v3), 9->6 (ns).
- Continuous `v3_devlong`: COMET **+0.0098 [+0.0006, +0.0197] better**, ko WER **-0.0077 better**, en WER +0.0009 n.d., `false_breaks` 167->137, RTF 0.283.
- Held-out T3 `v3_test`: COMET +0.0074 (`ko->en`) and +0.0058 (`en->ko`) n.d. (both positive), `wrong_script` 2->0, `meaning_asr` 10->5, `omission` 8->4, `dup_units` 1->0, `empty` 1->0, `laal_ms` +22/-22 ms, RTF 0.209/0.229, no worse axis.
Kept as new mainline: `asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4` (resolves ASK #4).

Now believe: the bottleneck has shifted decisively from ASR to MT (Hy-MT2 literal idioms, broken Korean register, no instruction/context
capability) and the single-pass commit policy. Also spotted a real code-switch bug in `local_translator.py` `guess_lang_code`: any English
sentence containing even one Hangul word (e.g. "안녕하세요") is classified as `ko` and passed through untranslated when `target=ko`.
Next: (1) fix `guess_lang_code` majority-script bug, (2) swap Hy-MT2-1.8B to a 4-bit 4B instruction-following local translator
(`Qwen3-4B-Instruct-2507` / `gemma-3-4b-it`, ~3.0-3.5 GB fits next to Cohere 2.0 4-bit's 1.5 GB on 6 GB VRAM!), (3) build the
re-translation + agreement commit controller (CP-02 + TR-01) and cross-speaker context (CX-01).

## 2026-12-17 — Screening batch SB2 wrapped up (7 ideas: FRAG-MERGE kept, 6 reverted incl. VAD-SIL on T3)

Preflight: GPU idle (RTX 1000 Ada 6 GB; NVML mismatch 620.70.06 vs 620.85, CUDA works), `/mnt/T7` HF cache mounted,
$0 API budget, user approved installing quantization packages (`bitsandbytes`) so Cohere 2.0 + 4-bit MT fit on 6 GB.
Base: mainline `asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0` (fast pacing, item level; attribution on 80 worst dev
sentences: 38 ASR, 17 MT, 8 unit, 17 reference).

Came out (paired bootstrap 95% CI, all 4 dev splits pooled n=530 COMET / 530 WER unless noted):
- AGREE-3 (`agreement: 3`): ns -0.019 / v3 +0.005 n.d., laal +676/+946 ms, empty 0->1. Reverted.
- SRC-HINT (`name_source` on Hy-MT2): all n.d. (-0.006 to -0.000), meaning_mt 3->6. Reverted.
- FILLER-STRIP (`strip_edge_words`): v3 en->ko -0.0013 worse, rest n.d. Reverted.
- CTX-SHORT (`context_below_words: 4`): ns en->ko -0.0029 worse, dup units 1->5. Reverted.
- WINDOW (`window_sec/keep_sec` 30/10 and 12/4): item level identical; v3 devlong n.d. (12/4 en WER +0.005 worse, RTF 0.15->0.28). Reverted.
- VAD-SIL (`min_silence_ms` 500/1200/1500): dev sil1500 looked strong (pooled WER -0.0112 [-0.0170, -0.0064], v3 dev COMET +0.0058 better, v3 devlong COMET +0.0075 better, ns wrong_script 2->0; ns dev COMET -0.017 was one empty item `ns_029`). On held-out v3 test (T3), sil1500 reversed: WER +0.0076 [-0.0003, +0.0162] (en +0.0067, ko +0.0093), ko->en COMET -0.0058 [-0.0203, +0.0043], empty 1->2 -> did not generalize. Reverted.
- FRAG-MERGE (`min_commit_words` 2/3/4): plateau at 3-4 words; fm4 pooled dev COMET +0.0008 [+0.0001, +0.0016] better (en->ko +0.0010 [+0.0003, +0.0019]), WER 0.0, false breaks v3 dev 28->22 / 69->54; T3 v3 test COMET +0.0003 (ko->en) / +0.0005 (en->ko) n.d., WER 0.0, false breaks 86->63 (-27%), laal +186/+48 ms, empty 1->1, no regressions. Kept (`asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0_fm4`).

Now believe: minor tuning on Nano + Hy-MT2-1.8B fp16 has hit diminishing returns (~0.001 COMET); the remaining big
gains require (1) fixing remaining dot-commit bugs (ellipses `...` and abbreviations `Mr.`/`Dr.` in `SENTENCE_END`),
(2) unlocking 4-bit quantization (`bitsandbytes`) so Cohere Transcribe 2.0 (2B) + 4-bit Hy-MT2 / 4-bit instruction-following
LLM (Qwen3-4B / Gemma-3-4B) run together on the 6 GB GPU, (3) a re-translation + agreement commit controller (CP-02 + TR-01)
instead of translating segments once, and (4) hallucination/non-speech guards (HG-01/HG-02).
Next: AS-15 (ellipsis/abbreviation dot-commit fix), then QUANT-2B (install `bitsandbytes`, run Cohere 2.0 + 4-bit MT on GPU).

## 2026-12-15 — Screening batch SB1 on the ep0 mainline (6 ideas + WPE, nothing kept)

Preflight: GPU idle before each queue, one job at a time, $0, fast pacing, item level. Code for all ideas on one branch
(agent/rejected/SB1), each behind its own setting, off by default, one wip commit per idea; mainline ep0 on northstar dev
at that code is 0/89 items different from the AS-EP run, so the AS-EP ep0 runs serve as bases for v3 dev / ko targets.
Tools: agent/sb/screen.py (compare + WER per language + rank/dupe counters), agent/sb/pooled.py, agent/sb/spec.py.

Came out (COMET in the dataset's direction, paired bootstrap):
- ASR-CTX (context slot, N 20/50): untrained slot, the model continues the context text ("You've never seen me before.");
  v3 English WER +0.019 / +0.030 worse, COMET n.d. Reverted.
- ASR-2B (2.0 on GPU, Hy-MT2 on CPU): v3 COMET +0.016 [+0.006, +0.027] better, Korean WER -0.036 / -0.086 better,
  meaning_asr 12->5; translation on CPU 5.0 s p50, v3 dev run 29 min. 2.0 on CPU: 3.3 s per 20 s window. Blocked by
  hardware -> ASK #4.
- HYMT-DECODE (beam 4; current = greedy with repetition_penalty 1.05 from the generation config): all n.d. Reverted.
- FINAL-REDECODE (15 s): few transcripts change, n.d., as AS-01 predicted. Reverted.
- ASR-CLEAN (own idea, clean transcript mode): mixed +0.003/-0.005/-0.003/-0.001. Reverted.
- ASR-BEAM (own idea, Nano beam 2/4/8): dev pooled ko->en COMET +0.006 [+0.000, +0.013], WER -0.010 better, plateau
  over widths; held-out v3 test English WER +0.027 [+0.005, +0.059] worse, COMET n.d. -> did not generalize. Reverted.
- WPE: not runnable as one change (no enhancement slot in cascade, nara_wpe missing, per-chunk WPE). Not run.

Now believe: on this card the remaining quality is in the ASR's word errors, and only a bigger ASR moves them
(prompting, re-decoding and search do not). Mainline unchanged: ep0, northstar dev COMET 0.736, WER 0.175.
Next: ASR-2B with translation off the GPU (needs the user, ASK #4); a stateful WPE only if far-field data appears.

## 2026-12-15 — Step 0: AS-EP (endpoint off) adopted under the user's quality-first priority

Preflight: GPU idle (153 MiB), load 0.3, $0. Base = T3V3-ctx0 runs (no core/ bench/ change since TR-CTX, so same code).
Ran ep0 on v3 test items (fast, en and ko targets; agent/sb/t3ep.sh; runs 1215-164111-SB-ep0-en_test-fast,
1215-164906-SB-ep0-ko_test-fast). Numbers only, no cases read.
Came out: COMET ko->en +0.019 [+0.010, +0.028] better, en->ko +0.000 [-0.009, +0.009] n.d.; WER en -0.035 [-0.065, -0.007],
ko -0.035 [-0.070, -0.007] better; wrong script 2->2, duplicates 1->1, false breaks 145->86; audio-clock laal +647 ms /
+352 ms; one empty item (0->1, same as on v3 dev). No quality axis worse -> squash-merged, branch agent/kept/AS-EP,
mainline `asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0`.
Next: screening batch (ASR-CTX, ASR-2B, HYMT-DECODE, FINAL-REDECODE, WPE) against this mainline.

## 2026-12-15 — AS-04 hold a trailing sentence mark until a later word or a flush (breaks gone, latency not won back; reverted)

Preflight: GPU idle (98 MiB) before each job, one job at a time, $0. Fast runs at load 1-18 (other users); real time
after the machine went idle (load 0.6-1.9, except the first dev30 base run which started at 4.4 after a 90 min wait;
gpu_other_peak_mib 11 in every real-time run incl. base). Behaviour check: mainline dev30 fast at the AS-04 commit is
0/30 items different from the AS-EP base, so AS-EP/AS-03 runs serve as baselines and curves A/B.

Change (branch agent/rejected/AS-04): Cohere setting `hold_sentence_end` (off by default). If the last word of the
current hypothesis ends in SENTENCE_END (. ? !, now defined once in the worker, imported by the transcriber), it is
taken off the agreed prefix and also off an endpoint finalization; it stays pending until a later word is decoded after
it or the stream is flushed/closed. While only the held word is pending the endpoint does not re-trigger decodes every
poll. 10 unit tests (fake model). Note: component discovery imports test modules, so tests must not import pytest.

Ran (agent/as04/fast.sh, rt.sh, rt2.sh): hold with endpoint off at hop 0.5/0.7/1.0 and with endpoint 0.6 at hop 1.0
on v3 dev (both targets), northstar dev, v3 devlong (fast); real time on dev30 (both targets) and v3 devlong2 for
mainline vs hold hop 0.5. Tables: agent/as04/curve_fast.txt, curve_rt.txt.

Came out: breaks v3 9.05 -> 0.38-0.50/min at every point (B hop 0.5 had 5.61), northstar 2.3 -> 0.26-0.51, longform
19.2 -> 4.5-4.8; v3 COMET better (hop 0.5 ko->en +0.0096 [+0.0024, +0.017], en->ko +0.043). But commits moved to the
VAD flush (v3 vad share 4% -> 77-83%, segments/item 1.90 -> 1.24-1.34): with more audio Nano rewrites its own
'.' into a run-on, so true sentence ends wait too. laal v3 +734 [+388, +1071] ms at hop 0.5 (+1103 at hop 1.0),
en->ko +1.5 s, longform +1.3 to +2.3 s; the hop barely matters once marks are held (5.09/5.24/5.46 s). Northstar hop
0.5 COMET -0.031 [-0.071, -0.004] worse. Real time dev30 laal_ca +247 / +224 ms n.d., COMET -0.020 / -0.006 n.d.,
devlong2 -122 ms (1 video); RTF 0.147 -> 0.227 (+54%, guard fails). Where latencies overlap the hold points are at
or below curve B (en->ko -0.002..+0.001, northstar -0.017/-0.006). No point meets 6.4.

Now believe: the pause break mechanism is confirmed (holding the tail mark removes ~95% of breaks at any hop), but an
unbounded hold trades the break for flush latency. The mark needs evidence with a time limit. Next: AS-05 bounded
hold, a held mark becomes agreed after surviving k more decodes with no later word (k 1-3 at hop 0.5).

## 2026-12-15 — AS-03 quality-latency curves: endpoint vs decode hop (no clean win, curve to the user)

Preflight: GPU idle (82 MiB) before each job, one job at a time, $0. Fast runs at load 5-8, then the machine went idle:
all real-time runs at load average 0.3-2.4 (other GPU use 25 MiB in every run, base included), so this time the
real-time latency is usable. Reused AS-EP runs: no change under core/ bench/ Qwen3-ASR/ between their commits and this one.

Looked at: worker `_tick`/`_agreed`; `endpoint_silence_sec: 0` disables the endpoint (`_at_endpoint` checks > 0); hop is
checked on the 0.1 s poll grid, so 0.75/0.33 would really be 0.8/0.4: swept 1.0/0.7/0.5/0.3 instead.

Ran (agent/as03/fast.sh, rt.sh, rt2.sh, rt3.sh; runs agent/runs/1215-06*..10*-AS-03*): endpoint off at hop 0.7/0.5/0.3
on v3 dev (en and ko target), northstar dev, v3 devlong; endpoint 1.0/1.5 on v3 devlong; real time on dev30 (both
targets) and v3 devlong2 for main, off+hop 1.0/0.7/0.5. Tables: agent/as03/curve_fast.txt, curve_rt.txt, matched_fast.json.

Came out: off+hop 1.0 real-time laal_ca +557 [271, 917] / +553 [237, 1080] ms (idle machine confirms AS-EP). hop 0.7:
+73 [-414, +514] / +175 [-371, +865] n.d., breaks v3 9.1->2.1/min, northstar 2.3->1.2, v3 longform 19.2->6.6; COMET v3
ko->en -0.002 n.d., en->ko +0.043 better, northstar -0.013 [-0.027, -0.0003] worse, longform -0.011 [-0.020, -0.0005]
worse; audio-clock en->ko +1284 ms. hop 0.5/0.3: faster than main, COMET -0.018/-0.069 (v3 ko->en), breaks 5.6/16.7/min.
At matched audio-clock latency curve B >= A on v3 (+0.002 ko->en, +0.009 en->ko, 4-6x fewer breaks), < A on northstar
(-0.018). RTF 0.15-0.20 real time at every hop (more commits keep the window short), so compute is not the limit.

Now believe: hop and endpoint threshold are two handles on one mechanism. A pause-period becomes final whenever two
decodes inside the pause agree (short hop) or the energy test fires (endpoint). Latency and breaks trade along one
line until confirmation is tied to evidence after the period, not to the clock. Next: AS-04, a trailing sentence-final
mark does not count toward agreement until a later word or a VAD flush; run it at hop 0.5-0.7 with the endpoint off.

## 2026-12-15 — AS-EP energy endpoint sweep: off removes 91% of false sentence breaks, costs latency (inconclusive)

Preflight: GPU idle (82 MiB) before each job, one job at a time, $0. Load average 9-19 from other users' jobs all
along: real-time latency is indicative only (gpu_other_peak_mib 9 in both real-time pairs).

Ranked (mainline `_lid_ctx0` re-run at c9e7ba1e, fast): new agent/ep/rank.py counts per harm category; a false
sentence break is a commit boundary where neither the reference nor an offline Cohere decode (item language,
agent/ep/offline_ends.py) ends a sentence. Northstar dev: wrong-script 2, meaning errors (COMET<0.65) 12 of 50,
omissions 1, dup 0, false breaks 18 of 91 boundaries. v3 dev: 0, 21 of 147, 1, 1, false breaks 308 of 399 (9/min).
Read 19 northstar + 21 v3 cases: meaning errors are mostly Nano mishearings (not a policy mechanism); false breaks
come from endpoint steps (17/18, 285/308) and in 11 of 19 northstar items the fragment was translated into wrong or
invented content. On street interviews the energy test reads 2.7 s of 'silence' in mid-speech, so English sentences
go out one hop (1 s) at a time.

Ran: endpoint_silence_sec 0.6/0.8/1.0/1.5/off on v3 dev: breaks 308/270/216/155/28, no plateau; off confirmed on
northstar dev (18->2), devlong, v3 devlong, both target languages, and real time (dev30, two v3 videos).
COMET up (v3 ko->en +0.006 better, en->ko +0.042 better, rest n.d.), WER n.d. lower, but latency up everywhere
(audio-clock laal +0.4-0.5 s, en->ko +1.6 s; real time laal_ca +632 ms worse, longyaal_ca +223 ms). Only 16-22% of
true sentence ends had a real >= 0.6 s pause (agent/ep/gaps.py), so the endpoint was buying latency by finalizing
unagreed words; a VAD-grounded endpoint would not win it back. Fails 6.4.2: not merged, T3 not run.

Now believe: fragments are the largest policy-attackable harm on real conversation, and fixing them costs ~0.2-0.6 s
unless the agreement itself gets faster. Next: team call (ASK #3); AS-03 hop 0.5 s with the endpoint off.

## 2026-12-15 — T3-V3 clean held-out check of AS-02 and TR-CTX on v3 test (both hold)

Preflight: GPU idle (137 MiB), one job at a time, $0. Other users' gem5/cc1plus jobs pushed the load to 17-51 on
32 cores, so fast runs took 10-13 min each; computation-aware latency from these runs means nothing.

Looked at: nothing from the test videos but aggregate numbers and counter counts (no transcripts, translations or
failure lists). Behaviour check at 84c61625: B0-P dev30 and `_lid@v2` dev30 are 0/30 items different from earlier runs.

Ran (fast, 12 runs, `agent/runs/*T3V3-*`): B0-P, `_lid`, `_lid_ctx0` on `northstar-v3_ko+en-{en,ko}_{test,testlong}`.
Analysis `agent/t3v3/analyze.py` (compare.py + wrong_lang.py + count_dupes.py, paired over the 4 videos).
AS-02 vs B0-P: wrong-script words items 9 -> 2, -1.75/video [-4.0, -0.25] better; longform 0 -> 0, output identical.
COMET items +0.0003 [-0.0052, +0.0062] (into en, 140 sent.), +0.0012 [-0.0009, +0.0041] (into ko, 269); WER +0.0084
[-0.0036, +0.0231] n.d. (en +0.007, ko +0.011). TR-CTX vs AS-02: duplicated units items 7 -> 1 (en) and 1 -> 0 (ko),
longform 14 -> 1 (en) and 5 -> 1 (ko), per-video intervals touch 0; COMET items +0.0034 [-0.0023, +0.0097] / +0.0014
[-0.0012, +0.0044], longform +0.0032 [-0.0212, +0.0270] / +0.0039 [-0.0116, +0.0206], WER identical. No 'worse' on any
quality axis. Output length ratio 1.15-1.21 for all three (subtitle references are condensed), not a change effect.

Now believe: both kept changes hold on clean held-out data; the scene 3-4 item COMET loss of TR-CTX did not reappear.
AS-02's item WER point estimate (+0.8 points) is above the T2 tolerance but not significant: watch it as v3 grows.
Next: AS-01 endpoint mid-sentence commits, screened on v3 dev.

## 2026-12-15 — DS-01 northstar v3 from YouTube, first slice (kept)

Preflight: GPU idle (137 MiB) before each GPU job, one job at a time, $0. Other users' gem5 jobs held ~20 CPU
cores, which slowed the offline decode (OMP_NUM_THREADS=4 helped).

Looked at: agent/yt_fetch.sh and agent/templates/convert.py (never run before). Search was broken (format string
called a Python method); bestaudio can pick YouTube's machine-dubbed English track; most Korean channels
(Asian Boss, Korean Englishman) burn subtitles into the picture, so they have no human track at all. Channels
with uploader-made ko AND en tracks: Sean Pablo (street interviews), Didi's Korean Culture Podcast (CC BY,
two-person Korean talk), TTMIK, JOLLY. Learner channels with scripted/slow dialogues were skipped.

Built: 8 videos, one excerpt each (dev ~9 min, test ~7 min), 63 min, 852 items, split by channel before
conversion (Didi on both sides, different guests). Every reference is a human subtitle; an offline Cohere decode
only chose which track is the spoken one per sentence. Hygiene: sync median similarity 0.85-1.00 per video;
3 random dev items per video read: in sync, subtitles drop fillers. 12 backchannels took the video's language,
1 dropped, 2 test items lack English (WER only; bench then skips 2 test videos in en longform COMET).
Word alignments by Qwen3-ForcedAligner-0.6B (1.8 GB download, as the contract does).

Ran (mainline `_lid_ctx0`, fast): v3 dev items WER 0.145 (en 0.089, ko 0.201), COMET 0.762 [0.745, 0.778];
dev longform WER 0.150, COMET 0.764 [0.745, 0.781], lang_detect 0.985, status ok, nothing degenerate.

Now believe: v3 is usable as the clean held-out set; it has no in-video code-switching, so northstar-260928 stays
the code-switching check. Next: T3 re-check of AS-02 and TR-CTX on v3 test; more Korean channels toward 2 h.

## 2026-12-14 — TR-CTX kept by the user's call (main thread)

TR-CTX (`context_turns: 0` for the local Hy-MT2 translator) came back inconclusive under 6.4.4: duplicates
6->0 (items) and 5->0 (longform) on dev, COMET better on dev items (+0.011) and dev longform (+0.028), test
longform +0.034 (n.s.), but test items -0.0076 [-0.015, -0.001] on 22 sentences. The user said to do whatever
gives the highest performance on this question, so it is kept: longform is the decision mode and improved on
both sides, a spoken repeat is the worse harm, and scenes 3-4 were already contaminated. Mainline config is now
`asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0`. Must be re-checked on fresh v3 held-out videos.

## 2026-12-14 — TR-CTX how many earlier turns the local translator sees (inconclusive, not merged)

Preflight: GPU idle (137 MiB) before the sweep, one job at a time, $0.

Looked at: cascade `said_so_far` -> `LocalTranslation` -> `LLMTranslator.context_window` (default 1) -> Hy-MT2's
`[Background Information]` prompt; core/translator/LOCAL_TRANSLATION.md (team: +0.0076 COMET for 1 turn with Qwen3-4B,
saturating; same-speaker context hurt in the demo). Believed: the 1.8B model copies the background into the output.

Measured first: agent/count_dupes.py flags a unit whose translation shares >= 2 word 3-grams, or >= 3 content words
making >= 60% of its content, with the previous 3 units' translations, unless its own source repeats theirs. Hand
check: 15/19 flagged are real repeats/background translations (FPs: an echo question, a correct short reply, a
background-borrowed mistranslation twice); 19/20 random unflagged correct (one paraphrased background missed).

Change (branch agent/rejected/TR-CTX): `context_turns` setting on `local` (unset = translator default 1), unit tests;
configs `_lid_ctx{0,1,2,3}`. ctx1 reproduces the mainline byte for byte.

Ran (fast, base `_lid@v2` re-run at this commit): dup units items 6/0/6/6/6, longform 5/0/5/7/4 (base/0/1/2/3).
COMET ctx0 vs base: dev items +0.0113 [+0.0013, +0.0221] better, dev longform +0.0280 [+0.0033, +0.0611] better;
ctx2/ctx3 no better than 1 on items, between on longform. WER/segments/commit reasons/lang labels identical; length
ratio items 1.078 -> 1.058, longform 1.009 -> 1.032. Real-time devlong: longyaal_ca 3705 -> 3574 ms, nothing worse.
T3 (held-out, numbers only, failures not read): testlong dup 2 -> 0, COMET +0.034 [-0.004, +0.096]; test items dup
0 -> 0, COMET -0.0076 [-0.015, -0.001] worse on 22 sentences. Rule 6.4.4 fails -> not merged, report on main.

Now believe: for Hy-MT2 1.8B, the background turn costs more than it gives on dev, clearly in continuous conversation.
The single held-out "worse" is small and on a contaminated set; it needs the team's call or a fresh v3 held-out.
Where context still helps (물냉/비냉 named in the earlier turn) a selective variant could keep it: context only
across a speaker/language change, or no context for short units. Next: team decision (ASK #2), then AS-01 endpoint
mid-sentence commits.

## 2026-12-14 — held-out contamination note (main thread)

The AS-02 subagent read failure cases from held-out longform runs (scene3, scene4) after AS-02 was accepted,
and proposed AS-02b (pass through only target-script text) from them. Per rule 5 this counts as reading
held-out failures: AS-02b may only proceed if the same failure is shown on dev data, and northstar scenes 3-4
are no longer a clean held-out set. A fresh held-out split comes from northstar v3 (YouTube) videos.

## 2026-12-14 — AS-02 decoding language from the model's language slot (kept)

Preflight: GPU idle (137 MiB) before each job, one job at a time, $0.

Looked at: the worker's prompt (`<|{lang or 'unklang'}|>`), the processor's prompt slots (14 languages), the
cascade (`item.language == target` passes text through untranslated; empty language -> the translator guesses).
Probe (agent/as02/probe_lid.py, 89 dev items offline): the decoder's language-slot log-probs, restricted to {ko, en},
pick the item language 88/89; the unrestricted top-1 is ja/zh on exactly the wrong-script items. Mean log-prob of one
decode per language: 77/89. So the slot is a free, strong signal (one decoder step on the encoder pass already made).

Variant A (always decode in the best configured language): dev wrong-script words 7 -> 0, but 13 items' text
changed, ns_001 came out empty (ko prompt on a window that opens with 2.8 s silence), COMET -0.015 [-0.050, +0.010].
Kept variant A': decode open while the model's own pick is configured, in the best configured language otherwise:
7 -> 2, 6 items changed, COMET +0.0035 [-0.008, +0.017], CER better. Labels from the whole window were poor in
longform (lang_detect 0.62: 45 en commits labelled ko, the window still holds the previous speaker); reading the slot
over only the last N s of encoder frames: sweep 1/2/3/4/6 s -> 0.72/0.79/0.81/0.76/0.70, kept 3 s (plateau 2-4).
Commits mixing two configured alphabets get no label (else the en label passes Korean through untranslated;
agent/HACKS.md).

Ran (B0-P vs `asr.cohere-nano+mt.hy-mt2-1.8b_lid@v2`): wrong-script words dev 7 -> 2 (per scene -1.25 [-1.75, -1.0]),
dev longform 7 -> 2 ([-2.5, -0.25]), test 3 -> 0, test longform 2 -> 1. COMET/WER/latency no difference anywhere;
RTF real time 0.176 -> 0.180 (dev30), 0.206 -> 0.204 (devlong); longyaal_ca 3740 -> 3656 ms; lang_detect 0.96 item,
0.81 longform, 0.89/0.87 test. Runs in ledger seq 7.

Now believe: wrong-script decodes are fixed by using the model's own language choice, not by forcing a language.
New failures from labels (held-out longform): kana laughter labelled en is passed through untranslated; English
labelled ko goes to Hy-MT2, which then also translates its background turn (ASK #1). Remaining wrong script:
laughter and backchannels (ははは, 哟요), decoded open because the model's pick there was configured.
Next: AS-02b (pass through only text in the target alphabet), ASK #1 context_turns, endpoint false breaks.

## 2026-12-14 — DS-06 fast screening pacing

Preflight: GPU idle (137 MiB), one job at a time, $0.

Looked at: bench/__main__.py, core/utils/audio.py, core/pipeline/cascade.py + stages.py, the Cohere transcriber
and worker, silero VAD, the local Hy-MT2 translator. Believed: the real-time sleep only adds waiting. Found:
the bench awaits each 200 ms chunk (VAD, Cohere request/reply, inline translation) before the next; Cohere's
hop/poll/endpoint and silero's windows count samples; no timeouts or time-based polling in the path. Only
`timing.elapsed` (committed/translated_elapsed_sec) reads the wall clock, so only `*_ca_ms`, `avg_fsl_sec`
and wall time depend on pacing.

Change: `STITY_BENCH_PACE=fast` (default `realtime`) skips the sleep; `summary.json` `pacing.pace` records
it; bench_local.sh appends `-fast` to the tag. Unit test core/utils/test_audio.py.

Ran: `agent/runs/1214-205902-DS-06-gpu-dev30-fast` vs `1214-202158-B0-P-dev30-en`: 0/30 items differ
(originals, translations, commit reasons, decision audio times, 53 segments, per-item WER/CER, 17 COMET
sentences). laal_ms/yaal_ms/token_emission_ms identical; laal_ca_ms -1105 (meaningless). Wall 287 s -> 59 s.
Device variants (fast): Cohere CPU fp32 + Hy-MT2 GPU 135 s, both CPU 282 s, both also 0/30 differing.
GPU for both is fastest; the CPU configs are timing records, not baselines.

Now believe: quality screens can run fast; latency claims need real-time runs on both sides. Next: AS-02.

## 2026-12-14 — v0-full, B0-P dev30 x2, AS-01 audit

Preflight: GPU idle (137 MiB) before each job; one GPU job at a time; $0 spent.

v0-full (`agent/runs/1214-201530-v0-full-B0-P-items-en`, 120 items): status ok, COMET 0.707 (ko items
only; en→en is skipped), WER 0.199 (en 0.131, ko 0.268). diagnose.py and compare.py ran as written; I
added `--ids` to diagnose.py so the held-out items never reach its output (`agent/diag/v0-full-items-en.json`
is dev only). make_report.py gained an optional `tables` list.

B0-P dev30 (`agent/runs/1214-202158-B0-P-dev30-en`, r2 `agent/runs/1214-202643-B0-P-dev30-en-r2`): COMET
0.7354, WER 0.238 (ko 0.306, en 0.170), CER 0.123, 1.77 segments per item, commits dot 88.7% / vad 11.3% /
finish 0, laal_ca_ms 3612, RTF 0.17, peak 4.66 GB, wall 287 s per run. Noise floor: the two runs are
text-identical (greedy decoding); laal_ca_ms +3 ms [-4, +10]. compare.py calls avg_fsl_sec (+3 ms) and
token_emission_ca_ms (+6 ms) "worse" between identical runs, so wall-clock deltas under ~20 ms are noise.

AS-01 (`reports/AS-01.html`): offline Nano decode of every dev item span (`agent/offline_cohere.py`,
`agent/as01/offline_dev.jsonl`) plus a replay of the worker's LocalAgreementStream at the run's VAD flush
times; the replay equals the bench transcript on 89/89 items, so the replay's step log stands in for the
missing worker events. What I believed: words are lost between confirmations. What came out: they are
not, at item level. Streaming vs offline: 4 of 979 words differ as losses, none from agreement; trims,
hard cuts and [DEGENERATE] drops never fire (items < 20 s). The real problems:
- `<|unklang|>` decoding also hits item-level runs: bench passes [ko, en] to every item, so
  `start()` sets language "". 6 of 50 ko items come out in Japanese, Chinese or Vietnamese script
  (16 words), and the translator turns them into content never said ("Ah, it's a tail."). Decoding
  with the item's language fixes all 6 offline. (Correction to my earlier note that this only shows
  in longform runs.)
- Item spans: ns_030 starts inside 사백오십 (aligned at 0.00 s); with 1 s of earlier audio Nano hears
  "450명이면". 7 words over 6 items lost to item boundaries, plus 2 items carrying the previous item's
  tail. A dataset issue; it disappears in longform.
- Leading fillers (음, 아, oh, um) dropped in 17 items, offline too: model, low harm.
- Not loss but splitting: 24 of 86 dot-commit boundaries are not sentence ends in the offline decode,
  21 of them from endpoint steps, which accept every word (half of all words skip agreement) including
  a period the model writes at a pause. Fragments ("부정님 이거 절대 안." | "지세요.") are mistranslated
  or replaced by a repeat of the previous sentence (ASK #1).
- Nano returns nothing for a 10.5 s span that opens with 2.8 s of silence (ns_001, offline). The stream
  avoided it but misheard the first word; offline from VAD start gets it right.

Missing log fields: the worker reports no per-step events (endpoint firing, trim, hard cut, degenerate
drop) and /tmp/cohere-worker.log has no timestamps or item ids, so none of these can be attributed from
a bench run alone; the replay script is the workaround.

Next: AS-02, language-constrained decoding when several languages are configured (6 items / 16 words on
dev). Then endpoint false breaks (21). A longform audit for trim and hard-cut paths.

## 2026-12-14 — T0 smoke

Run `agent/runs/1214-195558-t0-B0-P-smoke` (pipeline `asr.cohere-nano+mt.hy-mt2-1.8b@v2`; v1 failed: the
bench env has no bitsandbytes and `local` defaults to 4-bit, so v2 sets `quant: none`). Peak GPU 4.8 GB of
6 GB, RTF 0.22. COMET 0.742, WER 0.083 on 3 items. Gate: no errors or empty outputs, CER ok, length gate
fails on ns_030 (0.62: "사백오십 명이면" never confirmed, so the number 450 is lost). ns_001: first word
misheard ("어 재우세요"), and the second commit's translation repeats the earlier sentences because `local`
always passes one previous turn as Hy-MT2 background (agent/ASK.md #1). Item-level runs set the language
per item, so the empty-language weak spot only shows on longform/mixed runs.

Next: full item-level baseline (running), split by scene, AS-01 audit.

## 2026-12-14 — bring-up

Preflight: branch `agent/main` from `experiment/loop` @ `28e5e8e` (the commit the prompt was written
against, so its repo facts hold). GPU idle, 51 GB free on /home (at the 50 GB floor; prune runs early).
Settings in `agent/SETTINGS.md`.

Looked at: `core/components/transcription/cohere/{transcriber,worker}.py` in full. Weak spots the prompt
lists are visible in code: `start()` sets `language=""` when both ko and en are configured, so the worker
decodes with `<|unklang|>` and every `Transcribed`/`Partial` has an empty language; hard cut at
`min(window+10, 34)` s re-decodes the head without the forced prefix; endpoint is an energy test relative
to the window's own 10th percentile.

Ran: T0 smoke, B0-P (`asr.cohere-nano+mt.hy-mt2-1.8b`) on `northstar_ko+en-en_smoke` (ns_001, ns_002, ns_030).

Next: T0 gate, then item-level baseline over all 120 items to split by scene (6.2), then the AS-01 audit.
