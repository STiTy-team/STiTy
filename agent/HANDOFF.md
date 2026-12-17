# STiTy Autonomous Research Summary & Handoff (2026-12-18)

## 1. Current Mainline (`agent/main@2bba9d64`)

- **Mainline pipeline config**:
  `configs/pipelines/asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard_tmask_mw4_async.yml`
- **Architecture (~2.7 GB VRAM total on 6 GB RTX 1000 Ada Laptop GPU, $0 API budget, real-time RTF `0.308–0.313`)**:
  - **VAD**: `silero` (`min_silence_ms: 800`)
  - **ASR**: `CohereLabs/cohere-transcribe-2.0` (2B, `quant: 4bit` NF4, ~1.5 GB VRAM), `endpoint_silence_sec: 0.0`, `detect_language: true`, `language_tail_sec: 3.0`, `min_commit_words: 4`, `script_language_guard: true`
  - **Commit Controller (`cascade:revise`)**: re-translates open ASR-confirmed clause on +2 word hops with hard assistant-prefix forcing (`force_prefix: true`, `TR-09`), live-tail-relative `mask_k=2` (`tail_mask: true`), clause-snapped LCP-2 (`clause_snap: true`, `min_emit_words: 3`), bounded unpunctuated fallback (`max_wait_words: 4` with `DANGLING_TAIL` trim, `CP-05`), mixed-script same-language passthrough guard, and non-blocking async concurrent speculative MT (`async_revise: true`, `PX-01`)
  - **MT**: `tencent/Hy-MT2-1.8B` (`quant: 4bit` NF4, ~1.2 GB VRAM), `context_turns: 0`, weighted majority-script `guess_lang_code` + `_needs_mixed_translation`

---

## 2. End-to-End Cumulative Gains (Paired Bootstrap, 95% CI)

### vs Original `B0-P` (`asr.cohere-nano+mt.hy-mt2-1.8b.yml`)
| Split | COMET (95% CI) | WER | Latency |
|---|---|---|---|
| **T3 `v3_ko_testlong` (held-out, n=269)** | `0.7703 → 0.7948` (**`+0.0245 [+0.0077, +0.0408]` better**) | ko `0.181 → 0.179` | LongYAAL `3671 → 3776 ms` (`+105 ms`) |
| **T3 `v3_en_testlong` (held-out, n=69)** | `0.6804 → 0.7103` (**`+0.0298 [-0.0018, +0.0669]`**) | ko `0.181 → 0.179` | LongYAAL `3678 → 3973 ms` (`+295 ms`) |
| **Real-time `ns_devlong-rt` (4 scenes)** | `0.6876 → 0.7369` (**`+0.0493 [+0.0145, +0.0919]` better**) | **`0.191 → 0.125`** (-34%) | LongYAAL_CA `3740 → 4576 ms` |
| **`ns_dev` (`ko->en`, n=50)** | `0.7214 → 0.7456` (**`+0.0242 [+0.0027, +0.0461]` better**) | **ko `0.230 → 0.152`** (-34%) | LAAL `2861 → 3538 ms` |

### vs Pre-Session Mainline (`AS-EP`, `asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0.yml`)
| Split | COMET | WER | Latency |
|---|---|---|---|
| **Real-time `v3_devlong2-rt` (17.6 min)** | `0.7884 → 0.7933` (`+0.0049`) | ko `0.171 → 0.170` | **LongYAAL_CA `6333 → 5089 ms` (`-1244 ms`!)** |
| **`v3_devlong` (`ko->en`, n=147)** | `0.7691 → 0.7782` (`+0.0090`) | ko `0.193 → 0.185` | **LongYAAL `5469 → 4640 ms` (`-829 ms`!)** |
| **`ns_dev` (`ko->en`, n=50)** | `0.7364 → 0.7456` (`+0.0092`) | **ko `0.211 → 0.152`** (-28%) | LAAL `3318 → 3538 ms` |
| **`ns_kodev` (`en->ko`, n=39)** | `0.8053 → 0.8115` (`+0.0061`) | **ko `0.211 → 0.152`** (-28%) | LAAL `3295 → 3449 ms` |

---

## 3. All Kept & Reverted Experiments This Iteration

### Kept & Merged into `agent/main`
1. **`FRAG-MERGE`** (`f37c4b0d`, `reports/FRAG-MERGE.html`): `min_commit_words: 4` (`-27%` false breaks on T3, `+0.0008` pooled dev COMET).
2. **`ASR-2B-Q4`** (`52defc15`, `reports/ASR-2B-Q4.html`): 4-bit NF4 Cohere 2.0 + 4-bit Hy-MT2-1.8B on 6 GB GPU (`+0.0166` pooled dev `ko->en` COMET, `-30%` ko WER, T3 `meaning_asr` `10→5`, `omission` `8→4`).
3. **`CP-02`** (`db8fb789`, `reports/CP-02.html`): `cascade:revise` + clause-snapped LCP-2 + hard assistant-prefix forcing (`TR-09`) (`v3_devlong` LongYAAL `-1756 ms`, T3 `v3_en_testlong` `-480 ms`, real-time TTS backlog p90 `-2.00 s`).
4. **`LANG-GUARD`** (`2f0f26b2`, `reports/LANG-GUARD.html`): `script_language_guard: true` + weighted majority-script `guess_lang_code` (`v3_ko_devlong` COMET `+0.0048 [+0.0012, +0.0098]` better, T3 `lang_detect_accuracy` `0.9951→0.9975`, fixed all 7 untranslated code-switched/English utterances).
5. **`TAIL-MASK`** (`689504a7`, `reports/TAIL-MASK.html`): `tail_mask: true` (`safe_len = min(lcp, len(latest) - mask_k)`) — 6/6 split latency & RTF win (`v3_devlong -385 ms`, `v3_ko_devlong -263 ms`, T3 `v3_en_testlong -175 ms`, `v3_ko_testlong -221 ms`, both T3 `+0.0004` COMET).
6. **`CP-05`** (`498fd6e3`, `reports/CP-05.html`): `max_wait_words: 4` with `DANGLING_TAIL` trim + mixed-script same-language passthrough prefix bugfix (`v3_devlong -77 ms` & COMET `+0.0033 → 0.7782`, `v3_ko_devlong -107 ms`, T3 `v3_ko_testlong -51 ms → 3776 ms` & COMET `+0.0012`, T3 `v3_en_testlong` COMET `+0.0010`).
7. **`PX-01`** (`2bba9d64`, `reports/PX-01.html`): `async_revise: true` non-blocking concurrent speculative MT — real-time blocking RTF `0.350→0.313` (`-10.6%`) on `ns_devlong-rt` and `0.370→0.308` (`-16.8%`) on `v3_devlong2-rt`, `token_emission_ca` p50 `-56..-57 ms` (`better` on `ns_devlong-rt`), 100% identical text/COMET/WER.

### Reverted / Ruled Out (Do NOT Re-Test)
- SB2 reverted: `AGREE-3`, `SRC-HINT`, `FILLER-STRIP`, `CTX-SHORT`, `WINDOW`, `VAD-SIL` (reversed on T3).
- `TR-02` (`reports/TR-02.html`): 4B 4-bit MT models (`gemma-3-4b-it`, `Qwen3-4B-Instruct`, `TranslateGemma-4B`) all lost `-0.023..-0.032` COMET vs Hy-MT2-1.8B 4-bit on `en->ko`.
- `Hy-MT2-1.8B` BF16 & `chrF-MBR5` (`agent/scratch/probe_hymt.py`): BF16 `-0.009` worse & OOMs; `chrF-MBR5` `+0.0004` at 2.1× latency.
- `AS-15` (`reports/AS-15.html`): ellipsis/abbreviation dot filter (`ns_kodev` COMET `-0.0022` n.d., only 3 dev hits).

---

## 4. Next Directions (If Continuing Further)

- **Quality ceiling on 6 GB ($0 local)**: `Hy-MT2-1.8B` 4-bit is now the dominant remaining quality bottleneck (literal idioms, occasional Korean register slips). Breaking through to +0.02..+0.04 more COMET requires either (a) a stronger local MT model when a larger GPU (12–24 GB) is available, or (b) selective API escalation (`RF-01`/`RF-02`) once an API budget is approved.
- **Noise & Speaker handling**: Installing DEMAND cafe/restaurant noise wavs (`datasets/augment/install.sh`) unlocks `HG-01`/`HG-02` noise/VAD-gating evaluation; streaming diarization (`SP-01`/`SP-03`) unlocks speaker-change hard boundaries on multi-speaker rooms.
- **Further latency/pacing**: `CP-04` (TTS-queue-paced commit sizing), `PX-01` extension to async hard-commit translation (non-blocking `dot`/`vad` MT queue), and `AS-08` (live-tail word holdback) remain clean next experiments.
- **Remember after reboot**: verify `/mnt/T7` HF cache is mounted; next ledger seq = **40**; never push to remote or read held-out T3 transcripts.
