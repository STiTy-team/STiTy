# STiTy Autonomous Research Summary & Handoff (2026-12-22)

## 1. Current Mainline (`agent/main`) — Cohere Transcribe 2.0 (FP16) + DeepSeek v4.1 Flash (OpenRouter)

- **Quality + real-time mainline config** (`DS-REV` + `PX-02`, merged):
  `configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit.yml`
  (`cascade:revise`, `force_prefix`, `async_revise`, `async_commit`; real-time blocking RTF 0.199 on ns_devlong-rt)
- **Optional low-latency/low-cost profile** (`TR-01-REG`, merged opt-in):
  `configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_clause7_cont_reg.yml`
  (held-out T3 LongYAAL -468/-218 ms, ~3x fewer API calls, COMET n.d., weaker on short backchannels)
- **Pure-ASR config**: `configs/pipelines/asr.cohere-2b+mt.none_lid_ep0_fm4_sguard_beam2.yml`
- **Ruled out this cycle (do not re-test as-is)**: `AS-07`, `AS-08`, `AS-02B`, `FE-03`, `DS-STICKY`, `FE-DNS`, `SP-01`, `ASR-REP-WARMUP`, `DS-BRIDGE-MEM` (bundle). `HG-02` audited: no headroom.
- **Tools**: `claude -p --model opus` works; `opus_blind_eval.py` (in the conversation scratch dir) is a blind judge, dev splits only. Next ledger seq = **56**. OpenRouter balance is about $19.4 of $20.
- **Architecture (6 GB RTX 1000 Ada Laptop GPU, ~4.8 GB VRAM for FP16 Cohere 2.0 standalone, OpenRouter DeepSeek v4.1 Flash MT)**:
  - **VAD**: `silero` (`min_silence_ms: 800`)
  - **ASR**: `CohereLabs/cohere-transcribe-2.0` (2B, FP16 `quant: none`), `hop_sec: 1.0`, `window_sec: 20.0`, `keep_sec: 6.0`, `agreement: 2`, `endpoint_silence_sec: 0.0`, `detect_language: true`, `language_tail_sec: 3.0`, `min_commit_words: 4`, `script_language_guard: true`, **`num_beams: 2`** (`ASR-2B-BEAM`)
  - **MT**: `api` (`deepseek/deepseek-v4.1-flash` via OpenRouter `OPENROUTER_API_TOKEN`), `reasoning_effort: ""`, `context_turns: 1`, **`context_on_fragments: true`**, **`spoken_register: true`** (`DS-CTX-REG`)
- **Datasets location**: `/home/hyoungjoojin/Desktop/projects/skkai/datasets` (updated in `.env` and `agent/SETTINGS.md`; includes `northstar-260928` and YouTube `northstar-v3`).

---

## 2. Cumulative Gains Across This Cycle (Paired Bootstrap, 95% CI)

### Held-Out T3 (`northstar-v3` testlong, numbers only)
| Stage | `v3_en_testlong` (`ko→en`) COMET | `v3_ko_testlong` (`en→ko`) COMET | T3 ASR WER / CER | T3 LongYAAL (en / ko) |
|---|---|---|---|---|
| Previous local mainline (`PX-01`, Hy-MT2 4-bit) | `0.7103` | `0.7948` | ko `0.179` | `3973 / 3776 ms` |
| `DSB2` (`Cohere 2.0 FP16 beam=2` + `DeepSeek` base) | `0.7416` | `0.7897` | `0.2019` (`en 0.0960`, `ko 0.1750`, CER `-0.0006` better vs beam=1) | `5342 / 4112 ms` |
| **`DS-CTX-REG` (`agent/main` current)** | **`0.7577`** (`+0.0161 [-0.0001, +0.0311]` vs `DSB2`, **`+0.0474`** vs `PX-01`) | **`0.8076`** (**`+0.0178 [+0.0040, +0.0301]` better** vs `DSB2`) | `0.2019` | `5347 / 4027 ms` (`-85 ms` ko) |

### Dev Splits (`northstar-260928` + YouTube `northstar-v3`)
| Split | `PX-01` (Hy-MT2) | `DS-BASE` (`beam=1`) | `DSB2` (`beam=2`) | `DS-CTX-REG` (`agent/main`) | `DS-REV` (`agent/x/DS-REV`, T1) |
|---|---|---|---|---|---|
| `ns_dev` (`ko→en`) | `0.7452` | `0.7821` | `0.7867` | `0.7841` | pending top-up |
| `ns_kodev` (`en→ko`) | `0.8124` | `0.8302` | `0.8327` | **`0.8593`** (**`+0.0265` better**) | pending top-up |
| `v3_devlong` (`ko→en`) | `0.7808` (`4717 ms`) | `0.7968` (`6747 ms`) | `0.7973` (`6949 ms`) | **`0.7993`** (`6877 ms`) | **`0.7984`** (**`5595 ms`, `-1,282 ms`!**) |
| `v3_ko_devlong` (`en→ko`) | `0.8340` (`4588 ms`) | `0.8364` (`5551 ms`) | `0.8462` (`4937 ms`) | **`0.8497`** (`4864 ms`) | **`0.8468`** (**`4452 ms`, `-412 ms`!**) |

---

## 3. All Experiments This Cycle (Ledger Seq 40–47)

### Kept & Merged into `agent/main`
1. **`DS-BASE`** (`agent/kept/DS-BASE`, `reports/DS-BASE.html`, seq 40): Cohere 2.0 FP16 + DeepSeek v4.1 Flash via OpenRouter (`ns_dev +0.0369` better, `v3_devlong +0.0160` better).
2. **`ASR-2B-BEAM`** (`agent/kept/ASR-2B-BEAM`, `reports/ASR-2B-BEAM.html`, seq 41): Opt-in `num_beams: 2` in Cohere 2.0 FP16 (`v3_devlong` WER **`-0.0045` better**, `ko 0.1911→0.1825`; T3 `v3_testlong` **CER `-0.0006` better**, `tok_emit -4 ms`; log-verified entity fixes `이 차→2차`, `팩지→백지`, `만다리노→만다린어`, `크라시→크라신`).
3. **`DS-CTX-REG`** (`agent/kept/DS-CTX-REG`, `reports/DS-CTX-REG.html`, seq 46): Opt-in `spoken_register: true` (natural spoken interpretation + polite Korean `해요체` default) + `context_on_fragments: true` (`context_turns=1`, after `ctx3` ablation hurt `-0.0040/-0.0026`). Dev `ns_kodev` **`+0.0265` better**, T3 `v3_ko_testlong` **`+0.0178` better**, T3 `v3_en_testlong` **`+0.0161`**, `LongYAAL -72..-85 ms`.

### Reverted / Ruled Out (Do NOT Re-Test)
- **`AS-07`** (`agent/rejected/AS-07`, seq 42): `unforced_open: true` — punctuation flicker reset LCP, `+165..+769 ms` `tok_emit` and dropped 16–25 word clauses at 20 s trims.
- **`AS-08`** (`agent/rejected/AS-08`, seq 43): `tail_hold_sec=0.35` (redundant under `agreement=2`) and `hop_sec=0.5` (cold-start wrong-language/Japanese locks, ko WER `+0.021`).
- **`AS-02B`** (`agent/rejected/AS-02B`, seq 44): `force_lang_margin=1.5` — killed dev foreign leaks, but transliterated inline English on `v3_devlong` and failed T3 (`tok_emit +22.3 ms` worse).
- **`FE-03`** (`agent/rejected/FE-03`, seq 45): Causal 200 ms chunk-wise AGC + 80 Hz HPF — chunk gain pumping hurt utterance starts (`ns_106`, `ns_081`, `ns_115`) and delayed Silero VAD silence triggers (`ns_devlong tok_emit +63.9/+95.8 ms` worse).
- **`HG-02` (audited & skipped)**: Dev `events.jsonl` audit showed `94.6–99.9%` Silero VAD coverage and `0` silence-gap commits across `ns_dev`, `ns_devlong`, and `v3_devlong`.

### Ready to Resume After OpenRouter Credit Top-Up
- **`DS-REV`** (`agent/x/DS-REV@b0f6b7bb`, `reports/DS-REV.html`, seq 47): Prompt prefix-continuation + `strip_spoken_prefix` anti-repeat guard in `ApiTranslation` (`force_prefix: true`, `temperature: 0.0`, `18/18` unit tests passing). T1 already proved **`-1,282 ms` LongYAAL on `v3_devlong`** (`-0.0010` COMET n.d.) and **`-412 ms` on `v3_ko_devlong`** (`-0.0029` COMET n.d.) with **`0` boundary word duplicates** across all 93 early-commit chains.
- **OpenRouter status**: `.env` now holds only the valid key (`...257d`); cumulative usage reached **`$0.1958`** (`5,720` calls) on `$0` credits, triggering `HTTP 402 Payment Required` during run 4 (`DSREV-NOPFX-v3_ko_devlong`).
- **Immediate next steps once credits are charged (~$1–5 is plenty for dozens of full runs)**:
  1. Checkout `agent/x/DS-REV` and run `DSREV-PFX` on `ns_dev` + `ns_kodev` + held-out T3 (`v3_en_testlong`, `v3_ko_testlong`).
  2. Run real-time pacing (`ns_devlong-rt`, `v3_devlong2-rt`, `STITY_BENCH_PACE` unset) comparing `DSREG1` (`cascade`), `DSREV-PFX` (`async_revise: false`), and `DSREV-PFX-ASYNC` (`async_revise: true`) to confirm concurrent GPU-ASR + HTTP-MT RTF and `LongYAAL_CA` / TTS backlog wins; squash-merge `DS-REV` into `agent/main`.
  3. Head-to-head benchmark `translation: continuation` (`TR-01`, `core/components/translation/continuation.py`) vs `DS-REV`.
  4. Next ledger seq = **48**. Never push to remote or inspect held-out T3 transcripts.
