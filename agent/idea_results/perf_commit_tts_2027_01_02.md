# Commit logic, GPU/CPU low-level optimization, TTS, and streaming translation (2027-01-02)

Ledger entries: 280, 281, 282, 283. Measured on this laptop (i9-13950HX, RTX 1000 Ada 6 GB).

## 1. Transcription commit logic (ledger 280)

- **C8.2** (`worker.py`): Removed `self.history = []` in `LocalAgreementStream._trim` so open words keep their agreement streak across sliding-window trims instead of waiting 3 more hops (1.5 s). Snapped cuts in `_trim`, `_restart`, `_hard_cut`, and `_keep_unconfirmed` to the 80 ms encoder frame grid (1,280 samples).
- **C10.1** (`worker.py`, `transcriber.py`): One transient empty decode while `self.partial` is open no longer votes `[]` into `self.history` or wipes the speculative draft (two consecutive empties still clear). In `CohereTranscriber.transcribe`, `_offer_partial()` now runs before `_settle()` and `_settle()` is skipped while `words_gone` is active, preventing `unsettled` audio from being truncated to 2 s mid-speech.
- **C4.1** (`worker.py`, `telemetry/acoustic.py`): Ignored muted frames (`<= -84 dBFS`) when computing noise-floor percentiles in `trailing_silence()` and `AcousticTelemetryBus.observe()`, while still counting muted tails after live speech as silence.
- **C8.1** (`worker.py`, `transcriber.py`): Added `feed_whole()` and worker op `W` so `_rehear_at_home()` decodes finished audio once per `<= window_sec` segment instead of stepping every 0.5 s hop.
- **C12.19** (`commit_controller.py`, `revising_processor.py`, `server/app/services/conversation/workers.py`): Added `forget_draft()` on topic/glossary updates, clearing cached draft state while keeping already-spoken tokens intact.

## 2. GPU/CPU low-level optimizations (ledger 281)

| Benchmark (RTX 1000 Ada / i9-13950HX) | Before | After | Gain |
|---|---:|---:|---|
| Cohere VRAM allocated | 2,581.1 MB | 2,277.7 MB | -303.4 MB |
| Cohere VRAM reserved | 2,957.0 MB | 2,480.9 MB | -476.1 MB |
| CUDA graph cross-KV buffers | 83.9 MB | 16.8 MB | -67.1 MB (-80%) |
| Cohere fbank + encode (2.0 s) | 27.42 ms | 25.35 ms | -7.5% |
| Cohere fbank + encode (5.0 s) | 30.49 ms | 26.80 ms | -12.1% |
| Cohere fbank + encode (10.0 s) | 67.69 ms | 30.37 ms | 2.23x (-55.1%) |
| Cohere fbank + encode (15.0 s) | 92.32 ms | 38.73 ms | 2.38x (-58.0%) |
| Cohere prefill (len=90) | 14.93 ms | 7.66 ms | 1.95x (-48.7%) |
| Cohere decode step (beam=2, bucket=128) | 2.222 ms | 1.996 ms | -10.2% |
| CAM++ speaker embed (3 s, 28.9 ms) | serial (GPU idle) | overlapped with GPU encode | ~29 ms hidden/hop |
| Hy-MT2 prefill (M=6) | 22.15 ms | 17.66 ms | -20.3% |
| Echo `to_rate` (44.1k -> 8k) | 16.57 ms | 3.81 ms | 4.35x |
| Echo `is_echo` (10 s line x 6 clips) | 24.57 ms | 18.29 ms | -25.6% |

- **GPU (`fast_engine.py`)**: Converted 96 encoder pointwise `Conv1d(k=1)` layers to `nn.Linear` -> `FP8Linear` (C8.24); fused encoder Q/K/V and FFN1/FFN2 gate+up projections (C8.22); enabled Ada FP8 `use_fast_accum=True` on `_scaled_mm` (GPU-17, verified 0.99930 cosine similarity and EN/KO transcription accuracy); added fused 2-beam `_fp8_gemv2_kernel` reading weights once for both beams (C8.43); routed `prefill` `seq_len >= 8` to Tensor-Core `_scaled_mm` via zero-graph-break `forward_scaled_mm` while keeping `seq_len < 8` on GEMV (C8.21); dropped redundant clamps/divides in `_fp8_rowwise_quant_kernel` (C8.28); shared one `(n_layers, 1, n_heads, max_bucket, head_dim)` cross-KV buffer across beams and buckets with a shared `torch.cuda.graph_pool_handle()` (C8.31, C8.32); moved mel filterbank onto GPU (`extract_features`, 0.22–0.30 ms vs 2.56–4.07 ms CPU).
- **GPU (`fast_hymt.py`)**: Lowered `_scaled_mm` threshold from `M >= 8` to `M >= 4` (C8.21); added single-pass `K <= BLOCK_K` path and dropped redundant clamps in `_fp8_rowwise_quant_kernel` (C8.28); kept `use_fast_accum=False` after testing showed no prefill gain (17.41 vs 17.53 ms) on memory-bound Hy-MT2; skipped C12.13 because Python gap between `.item()` and `.replay()` measured < 0.1 ms (stop rule: < 0.5 ms); preserved instruction head + source tail on prompt overflow (C12.18).
- **Triton pinning (C12.31)**: Pinned `TRITON_DEFAULT_FP_FUSION=1` and `TRITON_ALLOW_FP_FUSION=1`.
- **CPU (`worker.py`, `echo/reference.py`)**: Overlapped CAM++ `embed_audio` on a background thread during GPU encode (C7.9) + `torch.set_num_threads(1)`; 7-smooth FFT padding in `to_rate` and shared float32 line FFT across candidate clips in `EchoDetector.is_echo` (C3.5, C13.4).

## 3. TTS quality and latency (ledger 282)

- **C13.4** (`tts/base.py`): 7-smooth zero-padded FFT resampling in `resample_audio` cut 44.1k -> 24k average from **21.72 ms to 4.57 ms** (4.75x faster).
- **C13.6** (`tts/base.py`): Replaced single-sample 2% (-34 dB) trim threshold with 20 ms frame RMS at -40 dB below peak plus a 20 ms cosine fade-out so quiet final consonants (`s`, `sh`, `요`, `스`) are preserved without clicks.
- **C13.12** (`supertonic.py`, `clauses.py`, `worker_proc.py`, `client.py`, server speech stack): Added optional `unfinished: bool` flag so early pieces and non-final clauses append `,` with a 0.12 s clause pause instead of a forced `.` and 0.25 s sentence pause. Also fixed a 7-arg `SynthesisResult` bug on empty text in `supertonic.py`.
- **C13.17** (`supertonic.py`): Replaced random `np.random.randn` with deterministic per-voice `np.random.default_rng` seeded from `voice_id` (or explicit `seed`) for consistent timbre and reproducible synthesis.

## 4. Translation streaming and resilience (ledger 283)

- **C12.1** (`translation/api.py`): Kept HTTP/TLS connections alive by configuring `httpx.Limits(keepalive_expiry=60.0)` and draining the SSE stream cleanly after `[DONE]` (with a 50 ms cap) instead of breaking early.
- **C12.2** (`translation/api.py`): Replaced whole-response `fallback_after_sec` timeout on streaming drafts with per-phase timeouts: TTFT (`fallback_after_sec`), inter-token stall (`0.6 s`), and overall `timeout_sec`.
- **C12.4** (`translation/api.py`): Added `trips_breaker()` so 400/422 client errors and single `EmptyReply` lines do not trip the cloud circuit breaker.
- **C11.4** (`translation/glossary_gate.py`): Raised minimum similarity threshold for short phonetic/jamo terms so short names require stronger proof while exact matches still score 1.0.
