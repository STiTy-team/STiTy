# STiTy v2 — 7-Layer Production Cascade & Continuous Module Iteration Plan (`codeep`)

> **Operating Branch:** **`codeep`** (treat `codeep` like `main`; do not use `main` for now).
> **Hardware Target (Single Local Machine):** `NVIDIA RTX 1000 Ada Laptop GPU` (`6,141 MiB` total NVML; `101–339 MiB` true free VRAM in current prod profiles, or `~2,212 MiB` free if Cloud ASR uses `fast_fp8`) + `Intel Core i9-13950HX` (**24 cores / 32 threads**, `46 GiB` free RAM, ~97% idle CPU).
> **Core Methodology:** Continuous iterative module loop (**Fast Probe → Opt-In Integration → Side-by-Side Log & Metric Inspection → Value-Aware Keep / Refine / Drop → Next Module**). No rigid day-by-day schedule. Deterministic/hard-coded engineered modules are welcome whenever they clearly generalize. Slight improvements or neutral-metric modules that add genuine system value are **kept** after verifying actual utterance logs.

---

## 1. Current Baseline on `codeep` (Verified Before M1)
- **Profile 1 Cloud Flagship (`fast_bf16` + DeepSeek v4.1 Flash):** `northstar` 6-scene `ko→en` COMET **`0.7716`** (`+0.0639` vs `vela@v2`), live `CA` **`2,792 ms`** (`-282 ms`), WER **`0.1347`** (`r2norm`); `en→ko` COMET **`0.8467`** (`+0.1033`), live `CA` **`2,864 ms`**. Unseen `northstar-v3` `*_testlong`: WER **`0.2038`**, CER **`0.1326`**, `ko→en` `2,992 ms` (`0.7534`), `en→ko` `2,733 ms` (`0.8126`).
- **Profile 3 Local `$0`-API (`fast_fp8` + `FastHyMTEngine` v2 Triton FP8/FlashDecoding/CUDA Graph @ `95.8 tok/s`):** `northstar` 6-scene `ko→en` **`0.7254`** / **`2,756 ms`**, `en→ko` **`0.8102`** / **`2,611 ms`**; unseen `v3` `ko→en` `2,734 ms` (`0.7274`), `en→ko` `2,532 ms` (`0.7946`).
- **Already wired opt-in:** CPU ONNX CAM++ diarization + bounded Dirichlet speaker-to-language prior (`0 MiB` GPU VRAM, `0.2038` unseen WER, `-134 ms` `en→ko` LongYAAL), room `topic` + `glossary` across Cloud & Local, `stream_drafts` (`49 ms` Local / `403 ms` Cloud TTFT), `AdaptiveEchoGuard`, pluggable `TtsEngine` + `prefetchHead()`, `0/300 s` noise-only hallucinations, **391/391 tests green**.
- **Empirically Dead Ends (Do NOT Re-Introduce):** Standalone neural denoisers before Cohere (`dpdfnet8`/`GTCRN` doubled chaos char error `0.243 → 0.489`), `WPE` dereverb, fast 200 ms chunk AGC (`FE-03`), hard speaker-change flushes (`SP-01`), blind source separation before ASR, small-corpus LoRA (`exp111/113`), dialect/filler regex lists, unsupervised regex entity extraction (`exp141`), `hop_sec=0.40` (`exp143`), `Hy-MT2 context_turns=1` (`exp144`), text-only ASR rewriters without audio.

---

## 2. The 7-Layer Production Cascade Architecture

Raw 16 kHz PCM stays **intact into ASR** (zero serial denoiser artifacts), while parallel CPU layers extract acoustic, speaker, overlap, echo, and prosody metadata that coordinate downstream risk-calibrated commitment, resilient translation, speaker-adaptive streaming neural TTS, and async meeting intelligence:

- **L1 — Acoustic Capture, Echo & Signal Telemetry (Client + CPU):** OS hardware AEC (`VoiceProcessingIO`/`AcousticEchoCanceler`) + server check of each line against the audio we synthesized (`core/components/echo/reference.py`) + parallel acoustic telemetry (`SNR`, VAD-voiced RMS for `quiet: 0.509` detection, clipping, reverb, speech rate).
- **L2 — Parallel CPU Scene Analysis (`0 MiB` GPU):** Silero VAD + speaker-adaptive pause tracker • CPU ONNX CAM++ diarizer + Dirichlet lang prior • CPU ONNX 7-class powerset overlap detector (`~1.5 MB` INT8) • F0 pitch/intonation detector (Korean question rise + acoustic speaker profile: F0 median/spread, formant/spectral centroid proxy for gender/age/timbre).
- **L3 — Streaming ASR & Evidence Frame (GPU):** `Cohere 2B fast_fp8 / fast_bf16` (CUDA Graph speculative beam-2) emitting typed Evidence Frames (beam-1, beam-2, token margins, AlignAtt layer-8 word-edge distance, timestamps, speech-to-token coverage).
- **L4 — Epistemic Risk & Commit Orchestrator (The Brain):** Meaning-Relevant Beam Divergence ($D$) + unified `<20`-parameter monotonic risk scorer across a **Reversibility Ladder** (`Wait → Grey Draft → Solid Caption → Spoken Neural TTS → Spoken Interpreter Repair`) + Spoken-Text Ledger + `QualityGate`.
- **L5 — Context-Aware Resilient MT (1 Room → N Target Langs):** Speaker-attributed bilingual memory (`[S1 (ko): src => tgt]`) • phonetically-gated top-2 glossary retrieval • medium-risk dual-beam Cloud MT • SSE/Local `stream_drafts` • hedged router + circuit breaker + `$0` Custom Triton FP8 fallback.
- **L6 — Streaming Neural TTS with Speaker-Adaptive Voice Cloning / Matching (Isolated CPU Process / Freed GPU Option):** `core/components/tts/` with two-tier voice adaptation:
  - **Tier A (Guaranteed `0 MiB` GPU Baseline):** Acoustic speaker-profile extraction (F0 pitch, pitch spread, spectral centroid / formant proxy for gender & age, speaking rate) → continuous style-embedding interpolation / pitch-and-age-matched multi-voice synthesis (**Supertonic ONNX** KO+EN / **Kokoro-82M** EN/JA/ZH / **MeloTTS** / native phone fallback).
  - **Tier B (True Lightweight Zero-Shot Voice Cloning — Fast Probe):** Benchmark fast zero-shot cloning (**OpenVoice v2 tone-color converter on CPU** over Supertonic/MeloTTS/Kokoro base audio, **ZipVoice / CosyVoice2 / Chatterbox** ONNX/FP8) using 3–6 s ephemeral in-memory CAM++ voiced clips; ship if `RTF < 0.30` and `<10%` ASR slowdown under live GPU load!
  - Plus speculative clause pre-synthesis, 10–20 ms crossfade stitching, native mobile streaming PCM sink (`AVAudioPlayerNode` / `AudioTrack`), 4-step backlog pacing (`1.0–1.30×`), and instant barge-in abort.
- **L7 — Meeting Intelligence, UX & Observability (Async Off-Hot-Path):** Tap-to-name speaker chips → auto-glossary sync, pre-call/live glossary & 1-tap "Pin Term", muted `unclear` card with 2 s audio replay & tap-to-back-translate, async Meeting Copilot sidecar (rolling bilingual summary & speaker-attributed action items at `0 ms` hot-path cost), Prometheus `/metrics` waterfall telemetry, and 20-min soak + sealed generalization evaluation.

---

## 3. Continuous Module Iteration Loop (Repeat Continuously for `M1` → `M14`)

For every module, run on a short branch `agent/x/m<N>-<slug>` from **`codeep`**:
1. **Fast Probe (15–30 min, `$0` or `<$0.02`):** Verify core mechanism & CPU/GPU latency gate on cached traces or small stress audio before full wiring.
2. **Wire Opt-In Module:** Clean interface under `core/`, `server/`, or `mobile/` (default off until verified; zero `#` comments in `core/`; unit tests required).
3. **Comparative Benchmark:** Run identical before/after audio across dev + targeted generalization stress slices (WER, space-free KO CER, COMET, LID, live `CA` latency, Quality@Deadline, plus module-specific metrics).
4. **Inspect Actual Utterance Logs Side-by-Side (Mandatory):** Read 10–15 changed utterances across clean, noisy, quiet, dialect, stutter, and overlap slices.
5. **Value-Aware Keep / Refine / Drop:**
   - **KEEP** if (a) new system capability works cleanly in logs/audio with no meaningful regression on core metrics/VRAM, OR (b) slight-to-clear quality/latency/robustness win verified in actual logs across ≥2 regimes.
   - **REFINE** (1 fast pass) if logs show the mechanism works with a clear fixable edge case.
   - **DROP** (log in `agent/ledger.jsonl`) if it degrades clean/shifted speech or exceeds compute/latency budgets.
6. **Commit, Fast-Forward Merge into `codeep`, Log in `agent/ledger.jsonl` & `agent/HANDOFF.md`, and Immediately Start the Next Module.**

---

## 4. Prioritized Continuous Module Backlog (`M1` → `M14`)

| ID | Module | Layer | Primary Files | Generalization Target & Key Gate |
|---|---|---|---|---|
| **M1** | **Unified Multi-Signal Trace Dumper & Generalization Eval Harness** | Infra | `agent/dump_risk_traces.py`, `agent/eval_generalization.py` | Captures per-hop beam-1/beam-2, margins, AlignAtt, CAM++, SNR, timestamps once; adds Quality@Deadline (`2/3/4/6 s`), Risk–Coverage AUC, cpWER, Critical-Error checks across dev + chaos + public OOD slices (EdAcc, FluencyBank, AMI/LibriCSS, MUSAN). |
| **M2** | **Streaming Neural TTS + Acoustic Speaker Voice Matching / Lightweight Voice Cloning** | L6 | `core/components/tts/` (`base.py`, `voice_profile.py`, `supertonic.py`, `kokoro.py`, `openvoice.py`, `worker.py`), `server/` `TtsWorker`, `mobile/` native PCM sink | Isolated CPU worker (`0 MiB` GPU). Acoustic speaker profiling (F0/timbre/age/rate → voice preset/style-blend) + Fast Probe of zero-shot tone-color voice cloning (OpenVoice v2 / ZipVoice / Supertonic ref). Gate: `RTF < 0.30`, `<10%` ASR hop slowdown, 20-min thermal check. |
| **M3** | **Parallel Acoustic Telemetry Bus & Quiet/Noise Coaching** | L1 | `core/components/telemetry/acoustic.py`, `mobile/` coach banner | Raw PCM stays intact to ASR. Computes CPU SNR, VAD-voiced RMS (`quiet: 0.509` cell), clipping, speech rate; tests VAD-gated ultra-quiet leveling (`<-32 dBFS` only) without touching silence; emits `"Move closer to mic"` when quiet/risk persists. |
| **M4** | **CPU Powerset Overlap Detection & Multi-Talker Protection** | L2 | `core/components/overlap/powerset.py`, `core/components/transcription/cohere/worker.py` | ~`1.5 MB` INT8 ONNX 7-class powerset detector (`enable_cpu_mem_arena=False`, `<8 ms`/chunk, `0 MiB` GPU). Freezes CAM++ & Dirichlet prior during overlap, holds mid-overlap cuts, protects short `"네"`/`"no"`, exposes `overlap: true`. |
| **M5** | **Single-Mic Echo Check Against Our Own Audio** | L1+L2 | `core/components/echo/reference.py`, `mobile/src/services/audio/speech-energy.ts` | (1) OS AEC + `AdaptiveEchoGuard` in the app; (2) on the server a line is dropped only when the audio we sent is found in it, covers most of the speech, and no stretch of words is foreign to what we sent. Measured by `agent/m21_echo_probe.py` on simulated rooms. Gate: `<1%` self-translation loop & `>90%` real barge-in recall on live speaker sweep. |
| **M6** | **F0 Pitch & Korean Question-Intonation Detector** | L2 | `core/components/prosody/intonation.py` | Speaker-normalized final-250 ms F0 slope (`<3 ms` CPU). Adds `[rising_intonation]` hint only when Korean punctuation is ambiguous and SNR is decent. Gate: `<20%` tag error + log-verified question fixes. |
| **M7** | **Phonetically-Gated Top-2 Glossary & Name Retrieval** | L5 | `core/components/translation/glossary_gate.py`, `api.py`, `local.py` | Korean jamo + English phonetic edit distance injecting at most top-2 sound-alike glossary/speaker terms per turn. Fixes names/homophones (`이 차 → 2차`) with near-zero prompt bloat and zero harm on unrelated lines. |
| **M8** | **Meaning-Relevant Beam Divergence ($D$) & Dual-Beam Medium-Risk MT** | L4+L5 | `core/pipeline/divergence.py`, `core/translator/fast_hymt.py` | Forced-scores beam-1 vs beam-2 via resident `FastHyMT` (~15 ms, `0` extra VRAM; tests Profile 1 Cloud ASR `fast_fp8` `-1.86 GB` unlock!). Low $D$ (harmless dialect/spelling flicker) commits fast; high $D$ holds or sends both beams to Cloud MT. |
| **M9** | **Unified Monotonic Risk Policy & Reversibility Ladder** | L4 | `core/pipeline/risk_policy.py`, `revising_processor.py` | `<20`-param monotonic logistic/tree risk scorer over 8 language-agnostic signals + conversation-level conformal calibration (`τ_tts < τ_text`, single dial $\lambda$). Ablates H1 (AUC > single signal), H2 (latency at matched COMET), H3 (OOD transfer on 사투리/noise/overlap/stutters). |
| **M10** | **Spontaneous Speech, Stutter/Self-Repair & Spoken-Text Ledger** | L2+L4+L5 | `core/pipeline/spoken_ledger.py`, `api.py` | Speaker-adaptive pause prior + verbatim ASR / intended-meaning Cloud MT prompt (preserves unfinished thoughts, never invents endings) + Spoken-Text Ledger emitting concise verbal interpreter repairs (*"Wednesday, rather"*) when post-speech self-repair contradicts spoken facts. |
| **M11** | **Speaker-Attributed Bilingual Memory** | L5 | `core/pipeline/memory.py` | Upgrades `[src => tgt]` to `[S1 (ko): src => tgt]` when diarization is active for multi-speaker pronoun & Korean politeness (`해요체` vs casual) continuity. |
| **M12** | **Mobile Production UX Bundle & Profile Promotion** | L1+L6+L7 | `mobile/`, `server/configs/production.*.yml` | Tap-to-name `S1`/`S2` chips → auto-glossary, pre-call/live glossary drawer + 1-tap "Pin Term", muted `unclear` replay + tap-to-back-translate, native route-change/interruption auto-resume, enable verified opt-ins (`speaker_diarization`, `stream_drafts`) in `production.*.yml`. |
| **M13** | **Async Meeting Copilot Sidecar** | L7 | `server/app/services/copilot/`, `mobile/` records | Passive off-hot-path subscriber producing rolling bilingual summary + speaker-attributed action items + Markdown/JSON export (`0 ms` live `CA` impact). |
| **M14** | **Waterfall Observability, 20-Min Soak & Sealed Generalization Freeze** | L7 | `server/app/services/metrics.py`, `agent/soak_test.py` | Prometheus `/metrics` waterfall (`mic→VAD→ASR→Risk→MT→TTS`), 20-min full-stack soak + 15 s outage + crash recovery, frozen SHA256 single-shot sealed 1-mic evaluation + blind human A/B + S3 `tp1` upload + `v2.0-rc1` tag on `codeep`. |

---

## 5. Paper-Readiness & Anti-Overfitting Checklist
- Keep **ordinary speech** for fitting/calibrating `<20`-param risk weights; keep **사투리 / accented EN / stutters / overlap / noise / laptop echo / fresh sealed 1-mic recordings** as OOD evaluation slices (plus leave-one-condition-out CV).
- Separate ASR accent errors from MT dialect lexical errors (compare live ASR→MT vs gold-dialect-transcript→MT); report Jeju (제주어) separately.
- Always report **paired conversation-level bootstrap 95% CIs**, **coverage %** alongside error rate, **Quality@Deadline**, and **side-by-side utterance logs**.
- Keep **all tests green (`core` + `server` + `mobile` + `tsc`)** and GPU VRAM within 6 GB at every merge into `codeep`.
