# Open-source projects for real-time transcription, translation and voice pipelines (state: 25 Dec 2026)

Reading guide. "States" = the project's own page says so. "Read in code" = I read the source file on GitHub's default branch on 25 Dec 2026. Everything under *Inferences* is mine. Nothing was run. Numbers from different projects use different hardware, audio and definitions of delay: do not compare them directly. Stars and "last push" come from the GitHub API on 25 Dec 2026; "last push" can be any branch.

## 1. Confirmation, segmentation, translation trigger, buffering and fallback in each project

### Takeaway
Two projects already stream this exact recognizer family, and both get words out faster by (a) decoding more often and requiring words to be stable for a *length of time* rather than a number of decodes, and (b) finalising everything at once on a short pause. A second family (AlignAtt: SimulStreaming, simulstream, NeMo's Canary) needs only one decode, because it looks at which audio frame each word was attending to. NeMo and simulstream do this on Canary, a Conformer encoder + transformer decoder like Cohere's.

### Cited Findings

**A. Projects streaming Cohere Transcribe 2 itself (closest relatives)**

- **cohere-metal** (Swift/Metal, Nano model). `LiveTyping` types a word once it "has come out the same for 0.3 s of speech, never types the newest word, and types a word's punctuation with the word after it"; re-reads every 0.1 s; a 1 s pause ends a piece, which is read once more whole. — [README, Live typing](https://github.com/BradleyFarquharson/cohere-metal#live-typing)
  - States, 300 LibriSpeech test clips, M5 Pro: append-only mode median 0.36 s after the word ends, 90% within 2.76 s, WER 1.78% live vs 1.77% whole clip. Correcting mode: 0.34 s / 0.68 s. — [same](https://github.com/BradleyFarquharson/cohere-metal#live-typing)
  - Append-only still changes 1.81 words per 100 at the very end, so it is not strictly irreversible. — [same](https://github.com/BradleyFarquharson/cohere-metal#live-typing)
  - Most churn is not words: 1,427 of 1,985 changes to words other than the newest two were punctuation or capitals. — [same](https://github.com/BradleyFarquharson/cohere-metal#live-typing)
  - Ending pieces at 0.6 s pauses was quicker but less accurate (3.01% vs 2.82% on one-minute takes); 1.5 s gave 2.58% with more changes. — [same](https://github.com/BradleyFarquharson/cohere-metal#live-typing)
  - The previous read is passed as a *guess*; its small models check 32 guessed tokens at once instead of writing them one by one. Same text, a read takes ~12 ms instead of 16-19 ms. — [same](https://github.com/BradleyFarquharson/cohere-metal#live-typing)
- **ctstream** (`pepinu/cohere-transcribe-stream`, CUDA + MLX, Nano). LocalAgreement-2, 1 s hop, 20 s window, finalised words forced as decoder prefix. Between steps it checks trailing audio every 0.1 s; after 0.6 s of non-speech it runs one step at once and finalises everything pending, without waiting for agreement. — [REPORT.md](https://github.com/pepinu/cohere-transcribe-stream/blob/main/docs/REPORT.md)
  - States, RTX 3090: last word final 0.58-0.71 s after speech ends (median; p95 1.0-1.8 s); mid-sentence words 1.5-2.2 s; paired WER cost of streaming 0.16-0.51 points. — [README](https://github.com/pepinu/cohere-transcribe-stream#results)
  - Pause length trade-off (FLEURS en dev, 3090): 0.4 s → +0.63 WER points, 0.42 s delay; 0.6 s → +0.25, 0.60 s; 0.8 s → +0.23, 0.80 s. — [REPORT.md 5.5](https://github.com/pepinu/cohere-transcribe-stream/blob/main/docs/REPORT.md)
  - States why agreement errs: "two agreeing hypotheses can both be wrong about a word that only the following words settle". And: "Most of the latency is set by the policy (hop, agreement, endpointing), not by the device." — [REPORT.md 5.4](https://github.com/pepinu/cohere-transcribe-stream/blob/main/docs/REPORT.md)
  - Window is trimmed at the *widest pause* after a finalised word, located by the model's own alignment head; the hard cut never fired. — [REPORT.md](https://github.com/pepinu/cohere-transcribe-stream/blob/main/docs/REPORT.md)
  - No Chinese or Japanese streaming (whole-word policy). Read speech only; Korean is listed as supported but not measured. 0 stars, last push 8 Dec 2026. — [README](https://github.com/pepinu/cohere-transcribe-stream#limitations)
- **WhisperLiveKit** added Cohere Transcribe 2 on 8 Dec 2026 under LocalAgreement. `cohere_backend.py` calls `generate(..., return_alignment_logits=True)` then `processor.align_word_timestamps`, so agreement works on timed words. — [code](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/whisperlivekit/cohere_backend.py), [issue 513](https://github.com/QuentinFuxa/WhisperLiveKit/issues/513)
  - `confidence_validation` option: a word with probability > 0.95 is committed on first sight (read in `HypothesisBuffer.flush`). — [code](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/whisperlivekit/local_agreement/online_asr.py)
- **sokuji** (AGPL-3.0). `commit.ts` defaults: 3 agreeing runs, last word held back (2 characters for CJK/Hangul), and the hold-back is lifted when tokens have not changed for 0.6 s of audio. Compares text after NFKC + lower-casing, without punctuation. Finds where settled text ends in the new hypothesis by edit distance on the last 6 tokens (at most a third edited), so a rewrite such as "twenty five" → "25" does not break the match. — [commit.ts](https://github.com/kizuna-ai-lab/sokuji/blob/main/electron/engine/asr/commit.ts)
- **CrispASR** "utterance stream" for offline recognizers: re-decode each 1 s, commit on a 0.8 s pause; above 20 s commits only words ending at least 2 s before the buffer end. — [docs/streaming.md](https://github.com/CrispStrobe/CrispASR/blob/main/docs/streaming.md)
- **cohere-transcribe-ui** (Simon Willison) and **earshot** (WebGPU): text updates about every 0.3 s; commits after a pause (1 s in earshot) or a 20 s cap; no word-level confirmation. — [cohere-transcribe-ui](https://github.com/simonw/cohere-transcribe-ui), [earshot](https://github.com/rjwittams/earshot)

**B. Attention-based confirmation (one decode, no agreement)**

- **SimulStreaming** (ufal). `simul_whisper.py::infer` stops as soon as the newest token's most-attended frame is within `frame_threshold` of the end of the audio, and drops that token. The last word is always cut unless an end-of-word detector fires. If attention jumps back more than `rewind_threshold` (200 frames) the segment is skipped. — [code](https://github.com/ufal/SimulStreaming/blob/main/simulstreaming/whisper/simul_whisper/simul_whisper.py)
  - States ~5x faster than whisper_streaming and best system at IWSLT 2025 simultaneous track. — [README](https://github.com/ufal/SimulStreaming)
- **simulstream** (FBK). `base_streamatt.py::alignatt_policy`: normalise cross-attention over frames, take each token's peak frame, cut at the first token peaking inside the last `cutoff_frame_num` frames, strip the incomplete last word. `_update_speech_history` also trims audio by attention. — [code](https://github.com/hlt-mt/simulstream/blob/main/simulstream/server/speech_processors/base_streamatt.py)
  - Ready config for Canary-1b-v2: 0.96 s chunks, cross-attention layer -2, cutoff 8 frames, 5 beams, 8x subsampling. — [canary_streamatt.yaml](https://github.com/hlt-mt/simulstream/blob/main/config/canary_streamatt.yaml)
- **NeMo** (NVIDIA) ships streaming Canary with `waitk` or `alignatt`; defaults `alignatt_thr=8`, `xatt_scores_layer=-2`, `exclude_sink_frames=8` (skip the first frames, which attract attention for no reason). States wait-k is more accurate, AlignAtt faster. — [docs](https://github.com/NVIDIA-NeMo/Speech/blob/main/docs/source/asr/streaming_decoding/canary_chunked_and_streaming_decoding.rst)
  - Loop detector on tokens: catches "a a a a", "a b a b a b", "a b c a b c a b c". — [aed_batched_streaming.py](https://github.com/NVIDIA-NeMo/Speech/blob/main/nemo/collections/asr/parts/submodules/aed_decoding/aed_batched_streaming.py)
- **AlignAtt4LLM** applies the same idea to *translation* with an ordinary LLM: a few calibrated attention heads show which source word each output token depends on; tokens leaning on unheard source are held. States 25.4 ms/token in vLLM with monitoring vs 63.7 ms in Transformers. — [README](https://github.com/QuentinFuxa/Alignatt4LLM)
  - WhisperLiveKit's client sends committed words *plus the unstable tail*; the server drafts over the tail but only emits what committed words support, and releases held tokens on commit without another decode. — [docs](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/translation-alignatt.md)
  - A bundled local calibration exists only for Hy-MT2-1.8B-8bit, English → Chinese, on MLX. — [docs](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/simul_mt_calibration.md)

**C. Other confirmation rules**

- **RealtimeSTT** `realtime_text_stabilizer.py` counts evidence *per character*: letters need 2 confirmations spanning ≥ 0.60 s; spaces and punctuation need 4, plus stable text to their right. One odd hypothesis (similarity < 0.35) is ignored instead of resetting the count. — [code](https://github.com/KoljaB/RealtimeSTT/blob/master/RealtimeSTT/core/realtime_text_stabilizer.py)
- **WhisperLive** completes every segment but the last; the last is forced complete after more than 10 identical outputs (`same_output_threshold`), using the end time seen at the first repeat. — [code](https://github.com/collabora/WhisperLive/blob/main/whisper_live/backend/base.py)
- **unmute** (Kyutai): the recognizer itself predicts a pause (> 0.6 triggers). It then pushes `delay_sec` of zeros faster than real time, so the model's built-in delay is flushed at compute speed. — [code](https://github.com/kyutai-labs/unmute/blob/main/unmute/unmute_handler.py)
- **sherpa-onnx** endpoint rules: 2.4 s silence with nothing decoded; 1.2 s after something decoded; or 20 s length. — [endpoint.h](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/endpoint.h)

**D. Translation trigger and speculation**

- **LiveCaptions-Translator**: translate at a sentence end, or after the text has changed more than `MaxSyncInterval` times, or after it stood still for `MaxIdleInterval` polls (25 ms each). When a newer request finishes, older ones are cancelled. A very short last sentence is joined to the previous one first. — [Translator.cs](https://github.com/SakiRinn/LiveCaptions-Translator/blob/master/src/Translator.cs), [TranslationTaskQueue.cs](https://github.com/SakiRinn/LiveCaptions-Translator/blob/master/src/models/TranslationTaskQueue.cs)
- **Pipecat** `SpeculationGate`: a response generated on a *predicted* end of turn is held, then released on confirmation or dropped on withdrawal. An `EagerMatchPolicy` decides whether the final text is close enough to the predicted one to keep the response. — [speculation_gate.py](https://github.com/pipecat-ai/pipecat/blob/main/src/pipecat/turns/speculation_gate.py), [eager_end_of_turn_mixin.py](https://github.com/pipecat-ai/pipecat/blob/main/src/pipecat/turns/eager_end_of_turn_mixin.py)
- **LiveKit Agents** `DynamicEndpointing` learns the minimum pause from the speaker's own pauses (moving average, alpha 0.9, fixed ceiling). — [endpointing.py](https://github.com/livekit/agents/blob/main/livekit-agents/livekit/agents/voice/endpointing.py)
- **huggingface/speech-to-speech**: work starts speculatively at a soft end; output is held 800 ms; if Smart Turn says "incomplete", starting waits 600 ms, output is gated up to 2 s, and resumed speech reopens the turn. — [README](https://github.com/huggingface/speech-to-speech#smart-turn-endpointing)
- **Luna-Translator** `segment_cap.go`: a segment open longer than 45 s is cut at the last clause mark; the later real final is trimmed to the part not yet sent, so nothing is lost or doubled. — [docs](https://github.com/VUILabsAI/Luna-Translator/blob/main/docs/engineering-streaming.md)
- **cicada** splits on energy: 0.6 s pause, 8 s maximum, forced cut at the quietest frame of the last 2 s; rejects steady noise and low rumble by simple level statistics. — [segmenter.py](https://github.com/wquguru/cicada/blob/main/linux/cicada/core/segmenter.py)
- **simul-subtitle**: translation fails if no first token in 5 s or no finish in 8 s; on first use it tries 7 request variants to switch off model "thinking" and caches the one that works (first is `thinking: {"type":"disabled"}` for DeepSeek). — [docs/translation.md](https://github.com/KorenKrita/simul-subtitle/blob/main/docs/translation.md)
- **Hy-MT3-1.8B-StreamRevise** (model, zh/en/ja only): prompt carries the previous translation, source-only context and an explicit state "in progress / sentence finished", so partial output keeps its prefix and adds no early full stop. — [model card](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF)

### Inferences
- **Time-based confirmation (strongest cheap idea).** Three matches at a 0.5 s hop means at least 1.0 s between first and third sighting. The same rule at a 0.2 s hop spans 0.4 s. This differs from the ruled-out "2 matches" because the count stays; but closely spaced decodes make correlated mistakes, so error may still rise. cohere-metal's near-zero WER cost is on clean read English, not conversation. Needs a faster decode first (section 4).
- **Ignore punctuation and case when matching**, and settle a mark with the word after it. Check whether the present match already does. If a sentence end must itself match three times, separate the rule for the words from the rule for the mark.
- **Previous hypothesis as a guess to verify**, not as a forced prefix. Output is identical to normal greedy decoding, only faster. It is not the ruled-out "decoding without the forced prefix". Beam 2 complicates it.
- **AlignAtt on the Cohere decoder** is a different source of evidence from agreement and token confidence: "is this word looking at audio far enough from the edge?" Could be used as a *veto* on early confirmation. No project I found has done it on Cohere; choice of layer/heads would need calibration. It needs attention weights, which fused attention kernels do not return.
- **CTC as a second witness.** The model carries a small CTC head (section 4). If the CTC reading of the same audio supports a word seen only twice, confirm it. Untested by anyone I found.
- A short-pause trigger (0.6 s) resembles the ruled-out "energy endpointing" and "extra decode at a pause". What is new in ctstream is finalising *everything pending* without agreement; the measured cost (+0.25 to +0.63 points on clean speech) suggests caution.

### Gaps
- No project reports confirmation delay on Korean conversation, or on code-switched speech.
- Kyutai delayed-streams-modeling, StreamSpeech, seamless_communication, TEN framework, FunASR: only metadata or README checked, not their streaming code. FBK's SimulSeamless is represented here through simulstream's Seamless configs.

## 2. Measured delay and quality; maintenance and licence

### Takeaway
Few projects publish both delay and quality. The best-documented are ctstream, cohere-metal and WhisperLiveKit's newer evaluations. Popular apps mostly publish nothing. SimulEval is archived; OmniSTEval and simulstream are the maintained tools.

### Cited Findings

| Project | Stars | Last push | Licence | Publishes delay + quality? |
|---|---:|---|---|---|
| [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) | 11,489 | 2026-12-24 | Apache-2.0 | Yes, FLEURS |
| [SimulStreaming](https://github.com/ufal/SimulStreaming) | 703 | 2026-11-29 | MIT | In its paper |
| [whisper_streaming](https://github.com/ufal/whisper_streaming) | 3,690 | 2025-11-12 | MIT | In its paper; superseded |
| [WhisperLive](https://github.com/collabora/WhisperLive) | 4,386 | 2026-12-20 | MIT | not checked |
| [RealtimeSTT](https://github.com/KoljaB/RealtimeSTT) | 10,290 | 2026-12-20 | Apache-2.0 | not checked |
| [delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling) | 3,066 | 2026-01-26 | Apache-2.0 | not checked |
| [unmute](https://github.com/kyutai-labs/unmute) | 1,580 | 2026-09-09 | MIT | not checked |
| [seamless_communication](https://github.com/facebookresearch/seamless_communication) | 11,925 | 2026-12-07 | non-standard | not checked |
| [simulstream](https://github.com/hlt-mt/simulstream) | 35 | 2026-09-30 | Apache-2.0 | Tool for measuring both |
| [OmniSTEval](https://github.com/pe-trik/OmniSTEval) | 12 | 2026-06-02 | Apache-2.0 | Tool for measuring both |
| [SimulEval](https://github.com/facebookresearch/SimulEval) | 126 | 2024-09-13, **archived** | CC-BY-SA-4.0 | Tool |
| [StreamSpeech](https://github.com/ictnlp/StreamSpeech) | 1,295 | 2025-06-29 | MIT | In its paper |
| [Pipecat](https://github.com/pipecat-ai/pipecat) | 18,151 | 2026-12-24 | BSD-2 | n/a |
| [LiveKit Agents](https://github.com/livekit/agents) | 16,022 | 2026-12-24 | Apache-2.0 | n/a |
| [TEN framework](https://github.com/TEN-framework/ten-framework) | 11,285 | 2026-12-21 | non-standard | n/a |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | 16,854 | 2026-12-24 | Apache-2.0 | n/a |
| [FunASR](https://github.com/modelscope/FunASR) | 21,391 | 2026-12-23 | MIT | not checked |
| [LiveCaptions-Translator](https://github.com/SakiRinn/LiveCaptions-Translator) | 4,277 | 2026-08-17 | Apache-2.0 | No numbers seen |
| [Luna-Translator](https://github.com/VUILabsAI/Luna-Translator) | 6,495 | 2026-12-24 | Apache-2.0 | Says it does not publish synthetic latency numbers |
| [sokuji](https://github.com/kizuna-ai-lab/sokuji) | 1,605 | 2026-12-24 | **AGPL-3.0** | Components, very thorough |
| [cicada](https://github.com/wquguru/cicada) | 4,861 | 2026-12-21 | Apache-2.0 | not checked |
| [AlignAtt4LLM](https://github.com/QuentinFuxa/Alignatt4LLM) | 12 | 2026-11-07 | MIT | Yes, IWSLT 2026 |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) | 901 | 2026-12-24 | MIT | Speed and quality per quantisation |

- WhisperLiveKit's M5 table (90 clips per language): e.g. Nemotron 0.6B English WER 19.3%, end-of-file p95 0.122 s. These are screening runs. — [summary](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/benchmarks/evaluations/m5-20261107/summary.md)
- WhisperLiveKit's own notes warn that its older README scatter plots "cannot establish a ranking of current backends", and that a 3-sample translation demo "establish[es] no quality figure". — [benchmarks](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/benchmarks/README.md), [notes](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/benchmarks/evaluations/translation-fleurs-en-zh/NOTES.md)
- OmniSTEval re-cuts long output to match the reference sentences, then scores BLEU/chrF/COMET and delay (LongYAAL). v0.1.10 fixed a bug that could *underestimate* LongYAAL for simulstream logs. — [README](https://github.com/pe-trik/OmniSTEval)
- Korean GitHub projects found by search ("실시간 통역", "실시간 번역 음성") had 0-1 stars; most call cloud APIs. More useful Korean ones: [transcribe2kr.cpp](https://github.com/jayl930/transcribe2kr.cpp) (long Korean meetings on Apple silicon) and [local-stt-box-for-korean](https://github.com/dalsoop/local-stt-box-for-korean) (Cohere 2 + Nemotron 3 Diarization, 19 stars).

### Inferences
- Three evaluation habits worth copying: paired bootstrap intervals on the same utterances (ctstream); delay per word measured against the model's own word end times (ctstream, cohere-metal); recording churn split into words vs punctuation (cohere-metal). They need no new data and make small differences readable.
- sokuji's AGPL means reimplementing ideas rather than copying code, unless the licence suits.

### Gaps
- I did not verify any published number. IWSLT paper tables were not opened.

## 3. Reusable parts for CPU or under 1 GB of GPU memory

### Takeaway
Best finds: SaT for Korean sentence ends in unpunctuated text, Nemotron 3 Diarization for who-speaks-when, and Hy-MT3-1.8B as a local translator. Smart Turn is small but an independent test found it weak on real conversation.

### Cited Findings

**Voice activity**
- FireRedVAD (~0.57-0.59 M parameters, 2.2 MB; streaming version; also speech/singing/music detection). States F1 97.57 vs Silero 95.95 and TEN-VAD 95.19, false alarms 2.69% vs 9.41% and 15.47%, on its own test set, non-streaming. Apache-2.0. — [README](https://github.com/FireRedTeam/FireRedVAD)
- CrispASR's Cohere card: "Don't put a VAD in front of Transcribe 2": behind Silero, WER rose 4.98 → 5.23% on 5,010 clips (7 European languages). — [card](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)

**End of turn**
- Smart Turn v3.2: 8 M parameters, 8 MB int8 / 32 MB fp32, audio-only, 23 languages including Korean, "as little as 10 ms on some CPUs". BSD-2. — [README](https://github.com/pipecat-ai/smart-turn)
- Independent test by sokuji: on real pauses AUC 0.65-0.66 (AMI meetings) and 0.58-0.59 (Japanese phone calls), where 0.5 is a coin toss, against 93.7% on the official test. It cut sentence-end delay from 1.45 s to 0.35-0.5 s but added 131 mid-sentence cuts per hour for 70 at sentence ends. The int8 file flipped 18% of decisions on real Japanese pauses. They ship it off by default. — [design note](https://github.com/kizuna-ai-lab/sokuji/blob/main/docs/superpowers/specs/2026-10-07-smart-turn-frontend-design.md)
- Namo Turn Detector v1 Korean: text-based DistilBERT, quantised ONNX, states 97.3% accuracy and < 14 ms, Apache-2.0. Self-reported on its own set. — [card](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Korean)
- LiveKit's open-weight text turn detector plugin is deprecated; model under LiveKit's own licence; < 500 MB RAM. — [README](https://github.com/livekit/agents/tree/main/livekit-plugins/livekit-plugins-turn-detector)
- TEN Turn Detection: Qwen2.5-7B based, English and Chinese only, so too large here. — [README](https://github.com/TEN-framework/ten-turn-detection)

**Punctuation and sentence ends** (sokuji's benchmark; 101 passages, ~20 per language; sentence end accepted after 8 more characters) — [benchmark note](https://github.com/kizuna-ai-lab/sokuji/blob/main/docs/superpowers/notes/2026-09-14-asr-punctuation-benchmark.md)
- Korean streaming sentence ends, precision/recall: SaT `sat-3l-sm` 100/87.5; koen-punct 100/75.0; PCS-47 100/66.7. SaT is MIT licensed, 251 MB in 8-bit, 28 ms for 120 characters on 4 CPU threads (DGX Spark).
- SaT English falls from F1 98.6 to 64.6 without capitals.
- "End-of-input bias": every model tends to see the end of a prefix as a sentence end; one Japanese phrase scored 0.971 at the end and 0.000 once text followed. "Only marks with right context" are evidence.
- Memory in use is far above file size (about 1-2 GB in their browser runtime).

**Who is speaking**
- Nemotron 3 Diarization: up to 8 speakers, one checkpoint for 0.32 s, 0.64 s or 1.04 s input delay, OpenMDW-1.1 licence. — [card](https://huggingface.co/nvidia/Nemotron-3-Diarization). A community export names it "100M". ONNX, GGUF and MLX conversions exist. — [search](https://huggingface.co/models?search=nemotron-3-diarization)
- fastdiar (Microsoft, MIT): 2.4-10.4 M parameters, fixed 960 ms delay, weaker point is overlap (it claims best results on *low-overlap* sets). — [README](https://github.com/microsoft/fastdiar)
- eDIAR adds unlimited speakers on top of Nemotron 3 by clustering inside its 8 slots; revises labels for 10 s. — [README](https://github.com/KyuDan1/eDIAR)
- WhisperLiveKit's joining rule: each word goes to the speaker with the largest time overlap; words past the diarizer's clock wait in a buffer instead of being guessed. — [docs](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/alignement_principles.md)

**Alignment**
- Built into Cohere Transcribe 2: word times from the same encoder pass, and forced alignment of any given text without decoding. Word timing was evaluated on English, French and Dutch only. — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)

**Language identification**
- Cohere's auto mode does not report the language and is worse on clips under 4 s (+0.90 points under 3 s, "mostly from transcribing a word or two in another language"); the card says to merge pieces shorter than 4 s or pass the language. — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- CrispASR's `probe` method encodes once and decodes per candidate language, scoring length x text-language agreement x distinct-token ratio. Implemented for the older (v1) model. — [README](https://github.com/CrispStrobe/CrispASR#readme)
- transcribe.cpp suggests a separate language-ID model limited to an allowed list, then passing the language. — [docs](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/cohere-v2.md)

**Small local translators**
- Hy-MT3-1.8B (24 Nov 2026, Apache-2.0, 102 languages): GGUF 1.35 GB (Q4_K_M) or 1.91 GB (Q8). States it beats Microsoft Translator and Qwen-MT-Flash on general translation, scored by the vendor's own metric. — [card](https://huggingface.co/tencent/Hy-MT3-1.8B), [files](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/tree/main)
- Hy-MT2-1.8B (33 languages, card lists Korean): 1.13 GB Q4_K_M; vendor's 1.25-bit version 440 MB. — [card](https://huggingface.co/tencent/Hy-MT2-1.8B), [files](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/tree/main)
- TranslateGemma 4B exists in GGUF builds; size and Korean quality not checked. — [search](https://huggingface.co/models?search=translategemma)

**Second recognizer**
- Nemotron 3.5 ASR streaming 0.6B: true streaming with cached state, chunks 80 ms to 1.12 s, punctuation, Korean "transcription-ready". FLEURS Korean CER 7.12% at 1.12 s, vs 2.28% for Cohere 2B on its own card. — [Nemotron card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), [Cohere card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- Cohere Nano: Korean FLEURS CER 3.13% in 8-bit (0.49 GB) vs 2.46% for the 2B in 8-bit, on 100 clips. — [card](https://huggingface.co/Jayl930/cohere-transcribe-2.0-transcribe2kr-GGUF)

### Inferences
- SaT (or Namo) could judge sentence completeness on the *unconfirmed* text and decide when to ask for a translation early. It should not cut lines, because of the end-of-input bias.
- For several sentences in one line, SaT is a cheap CPU second opinion on where to split.
- Nemotron 3 at 0.32-1.04 s could mark speaker changes as line boundaries. This is not the ruled-out overlap gate: it would cut lines, not block them.
- A local 1.8B translator is a natural network-failure fallback and costs no API budget. Quality against the present API is unknown, and probably lower.

### Gaps
- No independent Korean-English scores for Hy-MT3-1.8B found. StreamRevise does not cover Korean.
- No Korean results for Smart Turn on real conversation. Smart Turn's per-language figures were not extracted.
- Memory use of Nemotron 3 Diarization not stated in what I read.

## 4. Inference engines for a Conformer encoder + transformer decoder

### Takeaway
Quantised ggml builds of this exact model exist and cut weights from 4.3 GB to 1.5 GB with no measured loss on 5,010 clips. On speed, plain Transformers is the slow path: hand-tuned CUDA code reports about 7x. CTranslate2 does not support the model yet.

### Cited Findings

**Quantisation of the 2B model** (CrispASR; 5,010 clips in 7 European languages, Metal, greedy, clean mode) — [card](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)

| Weights | Size | WER all | WER core |
|---|---:|---:|---:|
| fp32 reference | - | 4.98 | 3.49 |
| F16 | 4.01 GiB | 4.98 | 3.50 |
| Q8_0 | 2.15 GiB | 4.98 | 3.49 |
| **Q5_K** | **1.41 GiB** | **4.98** | **3.48** |
| Q4_K | 1.17 GiB | 5.00 | 3.52 |

- Korean, 100 FLEURS clips: 8-bit CER 2.46% vs 2.48% fp32. — [card](https://huggingface.co/Jayl930/cohere-transcribe-2.0-transcribe2kr-GGUF)
- Beam 4 lowered WER by only 0.04 points at 2.1-2.5x the time. — [card](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)
- In use, a user running the 2B at Q8_0 on a 2080 Ti saw 2.3 GB after loading, creeping up and settling at 3.1-3.2 GB. Switches: `CRISPASR_COHERE_V2_BATCH=1`, `_DIRECT_CONV=1`, `_CROSS_F16=1`, `_TRIM=1`, `_CHUNK_SECONDS=N`. — [issue 664](https://github.com/CrispStrobe/CrispASR/issues/664)

**Speed**
- ctstream on a 3090, *Nano*: one step on a 20 s window takes 0.072 s with the forced prefix; from scratch 0.126 s vs 1.03 s in Transformers. Of the 0.072 s, the encoder is 0.008 s and the decoder with prefix 0.063 s. Method: one CUDA graph per decoder step, fixed-size cache, encoder graphs per length bucket. — [REPORT.md 5.3](https://github.com/pepinu/cohere-transcribe-stream/blob/main/docs/REPORT.md)
- cohere-asr.c (antirez, MIT, plain C, CUDA/ROCm/Metal/OpenBLAS): 2B on a 4 s clip 52 ms (CUDA, NVIDIA GB10); matches Cohere's reference on 56/56 outputs. Greedy only; weights stay FP16 on GPU, so no memory saving. — [BENCHMARKS.md](https://github.com/antirez/cohere-asr.c/blob/main/BENCHMARKS.md), [README](https://github.com/antirez/cohere-asr.c)
- Transformers can compile decoding: `cache_implementation="static"` with `CompileConfig` for this model. — [docs](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2)

| Engine | Cohere Transcribe 2 | Note |
|---|---|---|
| Transformers ≥ 5.27 | Yes, official | Simplest; alignment heads available — [card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |
| ggml: [CrispASR](https://github.com/CrispStrobe/CrispASR), [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) | Yes, quantised | Python binding in CrispASR; both keep word times |
| [cohere-asr.c](https://github.com/antirez/cohere-asr.c) | Yes, FP16 | Smallest code to study |
| vLLM | Yes, official weights repo | Built for many requests; encoder graphs give ~2x on short clips but are not merged — [issue 74152](https://github.com/vllm-project/vllm/issues/74152) |
| ONNX: sherpa-onnx | Nano, int8 | Export and runtime merged Dec 2026 — [PR 4481](https://github.com/k2-fsa/sherpa-onnx/pull/4481); 2B ONNX exists from [onnx-community](https://huggingface.co/onnx-community/cohere-transcribe-2.0-ONNX) |
| CTranslate2 | **Not yet** | Listed on the 5.0 roadmap — [issue 2219](https://github.com/OpenNMT/CTranslate2/issues/2219) |
| TensorRT | Via [fast-gpu-asr](https://github.com/SoundsGoodAI/fast-gpu-asr), FP8 encoder | Named by Cohere's card; aimed at batches |
| TensorRT-LLM | Not found | Search only showed Canary-related issues |
| SGLang | v1 model merged | [PR 47049](https://github.com/sgl-project/sglang/pull/47049); a v2 file exists in `sglang-omni` |
| MLX | Yes | Apple only |
| whisper.cpp | No issue or support found | - |

**Useful internals of the model**
- 48 encoder layers, 8 decoder layers. CTC head on encoder layer 8, word-boundary head on layer 24. — [config](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/raw/main/config.json)
- CrispASR is testing layer-8 CTC output as a draft that the decoder then verifies in blocks. Pull request still open on 25 Dec; it says "No speedup claim". — [PR 748](https://github.com/CrispStrobe/CrispASR/pull/748)

### Inferences
- **Weights shrink by 1.9 GB (Q8) or 2.6 GB (Q5_K).** Against today's ~4.8 GB in use, the one Q8 report above (3.2 GB ceiling) suggests about 1.6 GB freed. That is room for a local translator, diarization or a second recognizer beside the 2B on 6 GB. Korean at Q5_K is unmeasured; Q8 is the safe first step. Changing engine also changes the audio front end, prefix forcing and beam, each of which must be re-checked.
- **Speed is the enabler, not the goal.** If a 20 s window step fell well below 0.2 s, the hop could shrink. In ctstream's figures the *decoder* dominates, so a guess-and-verify step or greedy decoding helps more than a faster encoder. Those are Nano figures: the 2B encoder is much larger, so profile first.
- **Beam 2 → greedy** looks nearly free according to CrispASR's figures, but quantised or greedy decoding loops more (section 5). Test together with the loop escape.
- Because the CTC head sits at layer 8 of 48, about a sixth of the encoder gives a rough reading. That could run more often than the full model, for example to detect "a new word has started".

### Gaps
- No published timing for the 2B on a 6 GB laptop GPU.
- Whether CrispASR or cohere-asr.c accept an arbitrary forced text prefix was not verified. cohere-asr.c's documented options show none.

## 5. What maintainers and users report going wrong

### Takeaway
The recurring failures are repetition loops, invented words at the end of an utterance, errors at cut points, and small benchmarks that mislead. Several come with a tested remedy.

### Cited Findings
- **Loops, attention-based decoding.** WhisperLiveKit fell into endless repetition with noise or overlapping voices. Fixes: cap on accumulated attention, token budget cut from ~2000 to ~450 per 20 s, and a reset only when the emitted history matches a repeated phrase; a plain word-count limit was judged too blunt. — [issue 326](https://github.com/QuentinFuxa/WhisperLiveKit/issues/326). SimulStreaming's hallucination issue has only a TODO in its body. — [issue 49](https://github.com/ufal/SimulStreaming/issues/49)
- **Loops, Cohere 2.** Quantised *Nano* in verbatim + greedy mode added ~70 junk words after a 33 s French clip; F16, beam 5, clean mode and the 2B at Q4/Q5 did not. A frequency penalty had no effect. — [CrispASR 672](https://github.com/CrispStrobe/CrispASR/issues/672). Japanese loops occurred with the 2B as well, even in a 4.8 s chunk; the remedy is a beam-5 retry, then decoding the chunk in shorter parts. — [674](https://github.com/CrispStrobe/CrispASR/issues/674), [676](https://github.com/CrispStrobe/CrispASR/pull/676)
- cohere-asr.c warns the 2B "can collapse identical repeated sentences in the same window"; smaller windows can help. — [README](https://github.com/antirez/cohere-asr.c)
- **Invented endings.** A Hacker News user reports "thank you" and "yeah" at the end of utterances with Cohere 2. One anecdote. — [HN](https://news.ycombinator.com/item?id=50815435). Cohere's card reports 0.00% of non-speech clips with any output for the 2B. — [card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- **Capital letters after a cut.** When a piece ends mid-sentence the next starts with a capital; simple lower-casing breaks German nouns. — [CrispASR 746](https://github.com/CrispStrobe/CrispASR/issues/746)
- **Not repeatable by default.** Cohere's audio front end adds random dither; in vLLM the output then depends on batch and request order. — [vLLM 73882](https://github.com/vllm-project/vllm/issues/73882)
- **Wrong tokenizer.** Loading the model by name from cache "can silently replace the CTC tokenizer with the decoder tokenizer"; WhisperLiveKit downloads a snapshot and checks the blank index. — [cohere_backend.py](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/whisperlivekit/cohere_backend.py)
- **No names list.** A user transcribing council meetings needs a second LLM pass for names. — [HN](https://news.ycombinator.com/item?id=50841557). The card confirms custom vocabulary is unsupported. — [card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0). Outside the model, hotwords exist in CrispASR ([689](https://github.com/CrispStrobe/CrispASR/pull/689)) and as an open pull request in [cohere-asr.c](https://github.com/antirez/cohere-asr.c/pull/6).
- **Fine-tuning trap.** Training loss for the older Cohere model in Transformers was shifted twice; reported June 2026 with several fix pull requests to July. — [issue 46894](https://github.com/huggingface/transformers/issues/46894)
- **int8 punctuation models** can break silently: one published build turned about half of the sentence ends into commas. — [sokuji](https://github.com/kizuna-ai-lab/sokuji/blob/main/docs/superpowers/notes/2026-09-14-asr-punctuation-benchmark.md)

### Inferences
- **Hotwords by nudging token scores in the decoder** is different from the ruled-out glossary in the *translation* prompt and from n-best reranking. It targets proper names directly. Risk: false insertions. No accuracy figures found.
- Check whether dither is on in the benchmark. If so, fixing its seed would remove one source of run-to-run noise at no cost.
- A loop reset triggered by repeated *phrases* is safer than one triggered by length.

### Gaps
- Reddit: one search returned no relevant threads, so r/LocalLLaMA and r/speechtech are effectively not covered.
- Issue lists were searched by keyword, not read in full.

## 6. Ranked shortlist for the report writer (my judgement)

### Takeaway
The delay problem has three independent levers with working reference code: make each decode cheaper, count agreement in seconds rather than decodes, and add a second kind of evidence.

### Cited Findings
- Sources are in sections 1-5; no new facts here.

### Inferences
1. **Cheaper step.** Profile encoder vs decoder; try static cache + compile in Transformers, then a quantised ggml build. Low risk, frees memory.
2. **Shorter hop, same three matches, minimum time span** (cohere-metal, RealtimeSTT). Depends on 1. Measure word error on conversation, not read speech.
3. **Punctuation-blind matching with a mark settled by the next word**, and edit-distance anchoring (cohere-metal, sokuji). A small code change.
4. **Attention or CTC evidence as a veto or second witness** for confirming on the second match (simulstream, NeMo, CrispASR). Most novel; moderate effort.
5. **Local fallback translator** (Hy-MT3-1.8B) in the freed memory. Needs a Korean check.
6. **Speaker change as a line boundary** (Nemotron 3 Diarization or fastdiar).
7. **Paired bootstrap intervals** for every comparison (ctstream).

### Gaps
- None of these combinations has been shown on Korean-English conversation by any project found.
