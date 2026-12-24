# Streaming speech recognition and end-of-utterance detection (as of 2026-12-25)

How to read the evidence tags:
- **[vendor]** the maker's own number. **[author]** a paper's or community model author's own number. **[third party]** measured by someone who did not make that model (they may still be promoting a rival model). **[snippet]** seen only in a search-result summary; the page itself was not opened.
- Three papers were read in full text: R2T2 (2611.06043), Next-Turn (2606.18094), Canary+AlignAtt (IWSLT 2026). Other pages were read through a page-summarising tool, so re-check a number on the page before quoting it formally.
- CER = character error rate, WER = word error rate. Korean CER and WER are not comparable, and **numbers from different harnesses are not comparable** (see the 7 / 9.5 / 14 % example below).
- No model was run or downloaded. Nothing here was measured on the project's audio or on a 6 GB laptop GPU.

## Which open models stream natively, and how good are they in Korean?

### Takeaway
Real Korean streaming models now exist at 0.6B (Nemotron 3.5 and two Korean finetunes), but none shown here comes near the offline 2B model's Korean accuracy on published numbers. They look like assistants (early text, second opinion), not replacements. The best "big model made streaming" is Confucius4-R2T2, whose Korean is untrained transfer.

### Cited Findings

**Main comparison**

| Model | How it streams | Korean result | English result | Size | Licence | Source |
|---|---|---|---|---|---|---|
| Cohere Transcribe 2.0 (reference, offline) | none; vLLM only cuts by VAD | FLEURS CER 2.28 [vendor] | 4.39 WER, 7 English sets [vendor, snippet] | 2B | Apache 2.0 [snippet] | [card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [docs](https://docs.cohere.com/docs/transcribe) |
| Cohere Transcribe 2.0 **Nano** (offline) | none | FLEURS CER 2.67 [vendor] | 5.22 WER [vendor, secondary source](https://www.orcarouter.ai/ko/blog/cohere-transcribe-2-0-launch) | 450M | Apache 2.0 | [card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) |
| NVIDIA Nemotron 3.5 ASR Streaming | cache-aware; chunks 80/160/320/560/1120 ms | FLEURS CER 7.59 (80 ms) to 7.12 (1.12 s) with language given; 8.31 to 7.30 auto [vendor] | FLEURS WER 9.43 to 7.91 given; 9.72 to 8.84 auto [vendor] | 0.6B | OpenMDW-1.1 | [card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) |
| KoASR-Stream v3.1-punct (2026-12-07) | Nemotron 3.5 finetune; 80/320/1120 ms | own "KoCER": FLEURS 4.18/3.81/3.66; real noisy SVQ 12.0/10.8/9.7 [author] | not stated | 0.6B; 751 MB Q8 GGUF | OpenMDW-1.1 | [card](https://huggingface.co/minpeter/koasr-stream-0.6b) |
| korean-noisy-streaming-asr | Nemotron 3.5 finetune; 80/320 ms | CER conversation 10.40/10.22; conversation+noise 15.62/14.94; real noisy places 14.49/13.72 [author] | not stated | 0.6B | OpenMDW-1.1 | [card](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b) |
| Confucius4-R2T2 (Nov 2026) | Qwen3-ASR-1.7B taught to say "Wait"; chunks 80 ms to 2 s; never changes released text | FLEURS CER 6.77 (U=0), 7.52 (U=1), vs 4.22 for its base offline [author] | 5.76 error averaged over 13 English+Chinese sets vs 5.15 offline base [author] | 1.7B LM + 300M encoder | weights: NetEase licence; code Apache 2.0 | [paper](https://arxiv.org/abs/2611.06043), [card](https://huggingface.co/netease-youdao/Confucius4-R2T2) |
| Voxtral Mini 4B Realtime | delayed stream, 80 to 2400 ms, 480 ms advised | FLEURS WER 15.74 (480 ms), 14.30 (2.4 s) [author] | En-short 8.47, En-long 7.73 WER (480 ms) [author] | about 4B | Apache 2.0 | [paper](https://arxiv.org/html/2602.11298v2) |
| Qwen3-ASR 0.6B/1.7B | re-decodes accumulated audio, vLLM only; no timestamps while streaming | 1.7B at 2 s chunks: FLEURS CER 6.20 vs 4.22 offline [third party: R2T2] | average over its test sets 3.33 streaming vs 2.69 offline (1.7B) [vendor] | 0.6B / 1.7B | not confirmed on the pages read | [README](https://raw.githubusercontent.com/QwenLM/Qwen3-ASR/HEAD/README.md), [R2T2](https://arxiv.org/abs/2611.06043) |
| Korean zipformer 174M (sherpa-onnx) | streaming transducer, chunk 16/32/64 | KsponSpeech CER 8.26/7.82/7.53 [author] | not stated (trained on Korean only) | 174M, int8 ONNX | Apache 2.0; AI-Hub data terms to check | [card](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m) |
| Kakao Kanana-2-audio-encoder (2026-12-04) | block-causal encoder, 80 ms to 30 s | average CER at 80 ms: 6.52 (600M), 7.69 (120M) [vendor] | Tiny 4.41 WER at 80 ms [vendor] | 600M / 121.6M | Kanana Open License | [news](https://biz.heraldcorp.com/article/10958996), [tiny card](https://huggingface.co/kakaocorp/kanana-2-audio-encoder-tiny) |

**Same Korean test bench, several models** (CER %, run by the author of the first model, so a competitor's view) — [card](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b)

| Model | Real noisy places | Conversation + noise | Clean conversation | FLEURS (read speech) |
|---|---|---|---|---|
| korean-noisy-streaming 320 ms | 13.72 | 14.94 | 10.22 | 8.25 |
| Nemotron 3.5 original, 80 ms | 32.53 | 28.92 | 19.11 | 9.53 |
| Confucius4-R2T2, 160 ms | 19.74 | 19.87 | 13.48 | 7.04 |
| Voxtral Realtime, 480 ms | 40.52 | 34.57 | 23.89 | 5.77 |
| Zipformer 174M, 320 ms | 24.87 | 19.25 | 10.31 | 9.43 |
| Whisper large-v3 via SimulStreaming | 33.68 | 17.05 | 15.15 | 75.04 (repetition loops) |

- Model ranking flips between read speech and conversation: Voxtral is best on FLEURS and worst of the rows shown on all three conversation/noise columns (a KsponSpeech-only zipformer, left out here, is worse on the noisy-places and FLEURS sets because it often returned empty text) — [card](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b).
- **Contested:** unmodified Nemotron 3.5 on FLEURS Korean is 7.12 on [NVIDIA's card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), 14.195 in [KoASR's harness](https://huggingface.co/minpeter/koasr-stream-0.6b) (both 1.12 s), and 9.53 at 80 ms in [a third harness](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b).
- R2T2's English/Chinese comparison at 160 ms (total error): R2T2 5.76, AssemblyAI 8.27, X-ASR 8.97, Nemotron 3.5 14.21, Voxtral 19.35 [author; read directly] — [paper](https://arxiv.org/abs/2611.06043).
- Nemotron has built-in punctuation and an auto-language mode that adds a language tag after the final punctuation; its card gives no accuracy for mixed-language speech — [card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b).
- KoASR-Stream: Korean punctuation F1 about 83 % on FLEURS; that set has only one question; single stream on 12 CPU threads ran 5 to 10 times faster than real time [author] — [card](https://huggingface.co/minpeter/koasr-stream-0.6b).
- Zipformer 174M runs at about 0.05 to 0.07 of real time on one CPU thread; scores exclude punctuation — [card](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m).
- Community ONNX int4 and int8 exports of Nemotron 3.5 exist [snippet] — [int4](https://huggingface.co/onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4), [CPU variant](https://huggingface.co/DimQ1/nemotron-speech-onnx). One LiteRT int8 build reports int8 costing about +5.6 WER in English [snippet] — [card](https://huggingface.co/soniqo/Nemotron-3.5-ASR-Streaming-Multilingual-0.6B-LiteRT-INT8).
- Voxtral memory: vLLM recipe asks for 16 GB or more at BF16; community quantised builds claim roughly 2 to 5 GB [snippet] — [recipe](https://recipes.vllm.ai/mistralai/Voxtral-Mini-4B-Realtime-2602), [VQF](https://huggingface.co/tantk/Voxtral-4B-Realtime-VQF).
- Kanana encoders output features only, no text; a decoder would have to be trained — [card](https://huggingface.co/kakaocorp/kanana-2-audio-encoder-tiny).

**Not usable for Korean streaming**
- Kyutai STT: 1B is English+French (0.5 s delay, semantic VAD), 2.6B English only (2.5 s delay); CC-BY 4.0 [snippet] — [Kyutai](https://kyutai.org/stt), [card](https://huggingface.co/kyutai/stt-1b-en_fr).
- Moonshine: a Korean Tiny model exists but is not listed as streaming; Medium Streaming (245M) is English [snippet] — [FAQ](https://www.mintlify.com/moonshine-ai/moonshine/resources/faq), [Korean tiny](https://huggingface.co/moonshine-ai/moonshine-tiny-ko).
- FunASR: the Korean README gives Fun-ASR-Nano Chinese/English/Japanese; the 31-language one is Fun-ASR-MLT-Nano. WebSocket streaming in its table is attributed to Paraformer [snippet] — [README_ko](https://raw.githubusercontent.com/modelscope/FunASR/main/README_ko.md). SenseVoiceSmall covers Korean with language identification [snippet] — [GitHub](https://github.com/QwenAudio/SenseVoice).
- Qwen3-ASR-causal (append-only encoder): English only, other languages "degraded severely"; live WER 17.6 vs 7.6 offline on long talks; median delay 4.1 s per committed word. A clear negative result for making the encoder causal — [GitHub](https://github.com/QuentinFuxa/Qwen3-ASR-causal).

### Inferences
- Replacement looks unattractive. On FLEURS Korean, Nano (2.67) and the 2B (2.28) are far below every streaming model above (3.7 to 8), though harnesses differ. Moving to a streaming model would probably trade away the present quality lead.
- **Best new component: Cohere Nano.** Same family and output style, nearly the same Korean FLEURS score, 450M. Weights at 2 bytes each are about 0.9 GB (my arithmetic, excluding working memory). Uses: denser hops, or fallback. Weak spots: mixed-language speech 14.91 % WER vs 7.05 for the 2B, and +2.29 points on clips under 3 s in auto-language mode ([Nano card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), [2B card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)). Both hit known weak areas (short utterances, unannounced languages).
- A CPU-side Nemotron or KoASR fits beside a GPU already using about 4.8 GB. R2T2 cannot sit beside the 2B: 2.0B weights at 2 bytes are about 4 GB.
- Korean finetunes give no English numbers; assume English may have worsened until tested. Original Nemotron is the safer bilingual choice but is weak on conversational Korean.

### Gaps
- No Korean conversational or noisy score found for Cohere 2.0 or Nano, so the gap to streaming models on real talk is unknown.
- No 6 GB laptop GPU speed or memory figure for any model.
- R2T2's NetEase licence text could not be opened (404); check it before use.
- Independent leaderboards gave no Korean streaming ranking: [Artificial Analysis](https://artificialanalysis.ai/ko/speech-to-text/streaming) shows values only in charts and uses AA-AgentTalk, VoxPopuli and Earnings22, with no language filter shown.
- Microsoft VibeVoice-ASR-Streaming-7B appeared in search; Korean support and date unverified, and 7B is too large here.

## Which hybrid designs could shorten the delay without losing the big model?

### Takeaway
Three ideas have evidence: judge words by *where in the audio* they sit instead of by repeated agreement (AlignAtt), check the previous text in one pass instead of regenerating it, and let a cheap model draft. A second, different model as the "second witness" is my own proposal; I found no direct test of it.

### Cited Findings

**Attention/time-based confirmation (AlignAtt family)**
- Rule: drop the end of the hypothesis from the first word whose decoder attention points too close to the end of the audio; needs no training — [IWSLT 2026 Canary paper](https://aclanthology.org/2026.iwslt-1.22.pdf).
- Simul-Whisper, 1 s chunks, average added WER over offline: LocalAgreement 6.90 vs 2.34 with attention rule + cut-word detection (large-v2); 10.59 vs 1.46 (medium); 6.93 vs 3.23 (small). Delay usually 1 to 2 chunks, while LocalAgreement's is higher and less predictable [author] — [Simul-Whisper](https://arxiv.org/html/2406.10052v1).
- It carries over to a non-Whisper encoder-decoder: Canary-1B-v2 + AlignAtt beat an organisers' cascade with LocalAgreement Qwen3-ASR-1.7B in the high-delay setting (En-De XCOMET-XL .8776 vs .8428, delay 3761 vs 3353 ms). In the low-delay setting BLEU was *worse* (20.70 vs 22.59) and XCOMET-XL slightly better (.7744 vs .7651). Different models, so this does not isolate the rule. The authors had to add forced-prefix support and fix cross-attention output in NeMo's beam decoder; forced prefix plus context together stalled the model [author; read directly] — [paper](https://aclanthology.org/2026.iwslt-1.22.pdf).
- Cohere 2.0 and Nano have two small heads on the encoder that time words from the same encoder pass: 10 ms resolution with `return_alignment_logits=True`, 80 ms with `return_word_timestamp_logits=True`. They can align an existing transcript running only the encoder. Timing was evaluated only in English, French and Dutch — [2B card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [Nano card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

**Cheaper repeated decodes**
- R2T2 lists four tricks that do not change the model: cache finished encoder windows, stop as soon as the model says "Wait", limit context, and *pre-fill verification*: feed the previous uncertain ending back in, keep what the model still agrees with, regenerate only from the first disagreement. With greedy decoding this gives the same output up to numerical precision. Encoder caching works only because that encoder uses separate 8 s windows [read directly] — [paper](https://arxiv.org/abs/2611.06043).
- CTC draft, then LLM check (IBM, 440M CTC encoder + 1B LLM): 5.58 vs 5.75 WER at about the same speed, or 4.4 times faster at 6.56 WER. No Korean; needs an encoder trained with CTC; speeds are batched on an H100 [author] — [2603.11243](https://arxiv.org/html/2603.11243v1).
- SpecASR uses a smaller recogniser as draft for an LLM recogniser [snippet] — [2507.18181](https://arxiv.org/html/2507.18181v1).

**Training the big model to know when to wait (last resort: finetuning)**
- R2T2 recipe: decode growing audio every 80 ms; label = longest earlier output that is a full prefix of the final output; train only the text decoder to emit that prefix or "Wait"; 1,500 h of audio, then reinforcement learning; encoder frozen. Error in Korean, never trained, fell from 40.66 to 7.52 at 160 ms, U=1. Average delay stays under 0.5 s at 80 ms, U=0 for English and Chinese; this excludes computing time [read directly] — [paper](https://arxiv.org/abs/2611.06043).
- Same paper: making an encoder causal costs a lot; it cites WhisperRT as worse than the intact encoder above roughly 300 ms chunks — [paper](https://arxiv.org/abs/2611.06043).
- "Dynamic lagging using stable-prefix training" does the same for simultaneous translation (cited by R2T2; not opened) — [2609.05799](https://arxiv.org/abs/2609.05799).

### Inferences
Ordered by expected value for effort. All are hypotheses to test.

1. **Different-model witness.** Run a small streaming model on the CPU. Confirm a word or sentence end on the big model's *second* matching decode only if the small model also heard the same last words; else wait for the third. Differs from the failed "2nd decode when confident" test: the evidence comes from another model, whose mistakes should be less correlated than the same model's own confidence. At a 0.5 s hop each skipped decode saves up to 0.5 s. Risk: weak conversational Korean (10 to 19 % CER) means the witness often disagrees, so the gain is partial. Offline check first: on saved audio, count how often the two agree at decode 2 and how often that text later changes.
2. **Time-based confirmation from the built-in timing heads.** Confirm a word when its aligned end lies at least X ms before the end of the audio, and require agreement only for words inside X. Differs from the failed "hold back the last 0.35 s": audio is not cropped and the decision is per word. It is a close relative, so expect overlap. Korean timing quality must be checked first.
3. **Denser hops with a cheaper decode.** Three matches at 0.25 s span 0.5 s instead of 1.0 s. Two ways to afford it: Nano for in-between decodes, or pre-fill verification on the 2B. Decodes closer together are less independent, so three matches at 0.25 s will be weaker evidence than three at 0.5 s. Beam 2 breaks the "identical output" guarantee; it holds for greedy.
4. **Batching several window offsets.** No source found that tests it. Shifted windows share the same model and most audio, so errors stay correlated.
5. **Encoder caching** is not free on the current recogniser: its card does not say attention is windowed. If each frame sees the whole window, old encoder output changes with new audio.

### Gaps
- No published use of AlignAtt, or of any commit rule other than VAD cutting, with Cohere Transcribe.
- No published test of cross-model agreement as a commit rule.
- Simul-Whisper gives its delay curve only as a figure; no exact values available.

## Can the end of a sentence be predicted sooner, in Korean, on CPU?

### Takeaway
Small detectors with Korean exist and are cheap enough for CPU, but most need silence first and predict the end of a *turn*, not of a sentence. For the ~1.4 s confirmation wait, a Korean text-based detector used as extra evidence is the easiest test. Independent results contradict the vendors' high accuracy.

### Cited Findings

| Detector | Input | Korean | Speed / size | Licence | Source |
|---|---|---|---|---|---|
| Smart Turn v3.x (Pipecat) | last 8 s of audio, after VAD hears silence | v3.0: 96.85 % on 890 samples, 1.12 % false positive, 2.02 % false negative [vendor, snippet] | 8M params, 8 MB int8; 10 ms on some CPUs, under 100 ms on most cloud ones | BSD-2 | [README](https://raw.githubusercontent.com/pipecat-ai/smart-turn/main/README.md), [v3 post](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/) |
| Namo Turn Detector v1 Korean | text | 97.30 % accuracy, precision 96.46, recall 98.19, 800+ utterances [vendor] | about 135 MB, under 14 ms (hardware not stated) | Apache 2.0 | [card](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Korean) |
| LiveKit text detector | text, up to 6 turns | true positive 99.3 %, true negative 94.5 % [vendor] | from Qwen2.5-0.5B, int8 CPU, under 500 MB RAM | **LiveKit Agents only** | [card](https://huggingface.co/livekit/turn-detector), [licence](https://huggingface.co/livekit/turn-detector/raw/main/LICENSE) |
| LiveKit audio detector v1.1-mini (Nov 2026) | audio | Korean among 14 languages [snippet]; 13-language mean 715 ms at 5 % false cutoffs, 492 ms at 10 % [vendor] | open weights, CPU | LiveKit Model License | [post](https://livekit.com/blog/turn-detector-v1-1), [docs](https://docs.livekit.io/agents/logic/turns/turn-detector) |
| ISSEN-EOT v1.2 | audio | 505 ms at 5 % cutoff [author] | 4.2B backbone, about 9 GB VRAM | Apache 2.0 | [card](https://huggingface.co/isseninc/issen-eot) |
| TEN Turn Detection | text | English and Chinese only [snippet] | - | open source | [Agora](https://www.agora.io/en/blog/making-voice-ai-agents-more-human-with-ten-vad-and-turn-detection) |
| Krisp turn-taking | audio | no Korean information found | 6.1M params, 65 MB [vendor, snippet] | commercial SDK | [Krisp](https://krisp.ai/blog/turn-taking-for-voice-ai/) |

- **Contested accuracy.** On 1,185 Chinese utterances streamed in 160 ms steps, most with pauses inside, Smart Turn v3.2 fired too early on 64.5 % and was right within 320 ms on 30.5 %; Silero with 640 ms silence fired early on 27.0 %. The authors' own Whisper-tiny version (same 8M size) got 12.3 % and 73.2 %; their Whisper-large 5.0 % and 86.7 %. The baselines were not retrained and the training data was the authors' own; no Korean; I found no released weights [author; read directly] — [Next-Turn](https://arxiv.org/abs/2606.18094).
- LiveKit's English benchmark: at 5 % false cutoffs, delay 810 ms LiveKit v1.1, 1384 ms Smart Turn v3.2, 1409 ms Deepgram Flux, 2000 ms Soniox [vendor-run]. Harness and data are Apache 2.0 and cover 14 languages — [eot-bench](https://github.com/livekit/eot-bench).
- True *anticipation*: a 25M-parameter model predicts the end up to 2.56 s ahead. In a dialogue system this cut mean delay from 1195 to 690 ms while wasting 28.4 % of computation on false starts. Trained on SpokenWOZ and Switchboard; turns under 2 s were left out of training; uses separate user and system audio — [2606.13450](https://arxiv.org/html/2606.13450).
- SpeculativeETD (ACL 2026): small on-device model plus a server model, with an open dataset; Korean coverage not confirmed [snippet] — [ACL](https://aclanthology.org/2026.acl-long.2094/).
- TEN VAD: Agora claims it beats Silero on its own test and that Silero lags several hundred ms at speech-to-silence changes [vendor, snippet] — [Agora](https://www.agora.io/en/blog/making-voice-ai-agents-more-human-with-ten-vad-and-turn-detection).
- Older research on punctuation-style look-ahead: Google studied how many words of look-ahead help a language model find sentence ends [snippet] — [2210.14446](https://export.arxiv.org/pdf/2210.14446); the E2E Segmenter puts boundary prediction in the recogniser [snippet] — [2204.10749](https://www.arxiv.org/pdf/2204.10749).
- KoSEnd: 3,000 Korean sentences rated for naturalness across 15 sentence-ending forms; text only, not an endpointing test [snippet] — [2507.03378](https://www.arxiv.org/pdf/2507.03378).

### Inferences
- **Cheapest test:** give the open sentence's text to Namo-Korean when the recogniser first shows a sentence end. Use "finished" plus a pause as extra evidence to confirm one decode earlier. Korean puts the verb ending last, so text carries a strong finish signal; but connective endings (-는데, -고) can also end a turn, so expect errors there.
- This judges only whether the sentence is *finished*, not whether its *words* are right. The earlier 2nd-decode test failed on word errors, so a turn detector alone probably will not fix that. Combine it with the different-model witness.
- Smart Turn is a poor fit as the only trigger: it needs silence, its input is a turn, it is not designed for very short clips ([README](https://raw.githubusercontent.com/pipecat-ai/smart-turn/main/README.md)), and the independent result is poor.
- Two people on one microphone breaks a common assumption: these tools expect one user, and turn end is not sentence end. A quick change of speaker leaves no silence.
- Anticipation is best spent on *starting* work early (translation request, later TTS), where a wrong guess costs only a discarded request. Requests before the cut already exist, so the gain is limited to the lines not yet ready at the cut.
- The Korean part of eot-bench is a ready-made test set for detectors.

### Gaps
- No independent Korean comparison of turn detectors found; LiveKit's per-language heatmap could not be read.
- No Korean study linking sentence endings, pause length and end prediction found.
- Kyutai's semantic VAD: no Korean evidence; its STT does not cover Korean.

## How do production systems decide that words are final?

### Takeaway
Vendors expose a delay limit and let the user choose; none found promises both the lowest delay and full accuracy. Speechmatics' published range is a useful yardstick: 0.7 to 1.5 s costs up to 5 % accuracy, 2 s about 1 %.

### Cited Findings
- Speechmatics: `max_delay` 0.7 to 4 s after a spoken word, default 4. Stated accuracy loss against batch: under 5 % at 0.7 to 1.5 s, about 1 % at 2 s, none at 4 s. Partials usually under 500 ms, 10 to 25 % less accurate, and their confidence values should not be relied on. `flexible` mode waits longer to finish numbers and dates [vendor] — [docs](https://docs.speechmatics.com/speech-to-text/realtime/output).
- AWS Transcribe: each word gets a `Stable` flag; stable words never change; low/medium/high trades accuracy for speed; only the last few words may change [vendor] — [docs](https://docs.aws.amazon.com/transcribe/latest/dg/streaming-partial-results.html).
- Soniox: endpointing from pauses, intonation and context. `max_endpoint_delay_ms` 500 to 3000, default 2000; sensitivity -1 to 1; latency level 0 to 3, where faster settings split more and slightly lower accuracy [vendor] — [docs](https://docs.soniox.com/stt/rt/endpoint-detection).
- Deepgram Flux: a separate *eager* end-of-turn event (threshold 0.3 to 0.9) and a "turn resumed" event to cancel work; the firm event defaults to 0.7 [snippet] — [feature overview](https://developers.deepgram.com/docs/flux/feature-overview).
- Origin of stability scores: McGraw and Gruenstein (2012) estimate, per word, the chance it never changes and show the longest prefix above a threshold (as described by R2T2) — [original](https://doi.org/10.21437/Interspeech.2012-301), [R2T2](https://arxiv.org/abs/2611.06043).
- "Hold-n" (never release the last n tokens) and LocalAgreement both come from the same 2020 paper — [Liu et al.](https://www.isca-archive.org/interspeech_2020/liu20s_interspeech.html), via [R2T2](https://arxiv.org/abs/2611.06043). In R2T2, holding one token cut total error by about a tenth and added a few tenths of a second.

### Inferences
- **A learned stability score is the clearest untested variant.** Existing logs of repeated decodes already contain labels: did this word survive to the end? A small classifier on CPU could use word age, distance from the audio end, model probability, whether it follows a Korean ending, whether a pause follows, and witness agreement. It replaces the fixed "three matches" with "wait only while the chance of change is above x %". It is not model finetuning. It extends the confidence-only rule that failed by adding several signals; with small sets, over-fitting is the main risk, so hold out whole scenes.
- The two-level event pattern (eager, then firm, with cancel) matches the existing early-draft design; irreversible output should follow only the firm event.

### Gaps
- Google Speech-to-Text's stability and endpoint-sensitivity documentation was not found.
- Vendors do not publish how stability is computed.

## Commercial streaming services with Korean (reference only)

### Takeaway
Reference prices run from about $0.12 to $1.02 per audio hour. Nearly all Korean accuracy claims come from vendors. Audio must stay local, so these serve only as a yardstick.

### Cited Findings

| Service | Korean | Delay | Price per hour | Source |
|---|---|---|---|---|
| Soniox stt-rt-v6 | yes; claims 1.25 % WER vs 1.71 Deepgram, 1.74 AssemblyAI [vendor, snippet] | no figure found; endpoint cap 0.5 to 3 s | $0.12; translation $0.18 or "included" (page inconsistent) | [pricing](https://soniox.com/pricing), [vs Deepgram](https://soniox.com/compare-stt/soniox-vs-deepgram/korean), [vs AssemblyAI](https://soniox.com/compare/soniox-vs-assemblyai/korean) |
| ElevenLabs Scribe v2 Realtime | FLEURS 10.92 WER [third party: Mistral] | about 150 ms claimed [vendor, snippet] | about $0.22 via reseller [snippet] | [Voxtral paper](https://arxiv.org/html/2602.11298v2), [ElevenLabs](https://elevenlabs.io/realtime-speech-to-text), [aggregator](https://www.getmaxim.ai/bifrost/llm-cost-calculator/model/scribe-v2-realtime) |
| OpenAI gpt-realtime-whisper | no figure found; older GPT-4o mini Transcribe 9.89 WER on FLEURS [third party: Mistral] | not found | $1.02 ($0.017/min) [snippet] | [OpenAI](https://developers.openai.com/api/docs/models/gpt-realtime-whisper), [Voxtral paper](https://arxiv.org/html/2602.11298v2) |
| Google Chirp 3 | ko-KR listed as GA, streaming supported [snippet] | not found | not confirmed | [docs](https://cloud.google.com/speech-to-text/v2/docs/chirp_3-model?authuser=7) |
| Deepgram Flux Multilingual | **not in the 10 launch languages** (Apr 2026) [snippet] | end of turn under 400 ms claimed | $0.47 [snippet] | [launch](https://deepgram.com/blog/introducing-flux-multilingual), [price](https://vercel.com/ai-gateway/models/deepgram/flux-general-multi) |
| RTZR (Return Zero) | Korean telephone-tuned `sommers_ko` [snippet] | not found | about $0.69, quoted by rival Soniox; streaming or batch not confirmed | [Pipecat docs](https://docs.pipecat.ai/api-reference/server/services/stt/rtzr), [Soniox Korea](https://soniox.com/korea) |
| NAVER CLOVA Speech | yes | not found | about $0.83, quoted by rival Soniox; streaming or batch not confirmed | [Soniox Korea](https://soniox.com/korea) |

- On FLEURS Korean WER in Mistral's test, even commercial realtime services scored about 10 to 11 %, against 15.74 for Voxtral at 480 ms — [paper](https://arxiv.org/html/2602.11298v2).
- Soniox also lists Korean CER of 4.3 (itself), 4.66 (RTZR) and 9.09 (CLOVA, copied from RTZR's page) [vendor, snippet] — [Soniox Korea](https://soniox.com/korea). A later read of that page did not show this table, so treat it as unconfirmed.

### Inferences
- Soniox's 1.25 % WER is about eight times lower than the 10 to 11 % commercial services reach on FLEURS in Mistral's test. The audio and scoring must differ greatly, so do not use it as a target.

### Gaps
- Not covered: Azure's Korean streaming figures, AssemblyAI's Korean price and delay, official RTZR and CLOVA pages. No independent 2026 Korean streaming benchmark across vendors found.

## What does not work or stays contested (summary)

### Takeaway
Read-speech scores and vendor turn-detection scores both over-promise for live conversation.

### Cited Findings
- FLEURS does not predict conversational Korean: Voxtral 5.77 on FLEURS vs 23.89 on clean conversation (CER) — [card](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b).
- Making an offline encoder causal loses a lot: 17.6 vs 7.6 WER — [Qwen3-ASR-causal](https://github.com/QuentinFuxa/Qwen3-ASR-causal).
- Decoding short chunks with an unadapted offline model fails: 21.01 vs 5.15 error at 160 ms; Korean 40.66 vs 4.22 — [R2T2](https://arxiv.org/abs/2611.06043).
- Smart Turn: 96.85 % on the [vendor's Korean set](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/) vs 64.5 % early firing on [pause-heavy Chinese](https://arxiv.org/abs/2606.18094). Languages, versions and test style differ.
- AlignAtt is not a clear win at the lowest delays: Canary lost on BLEU for En-De under 2 s — [paper](https://aclanthology.org/2026.iwslt-1.22.pdf).

### Inferences
Suggested order of small experiments, all without finetuning a speech model:
1. From saved decodes: how often does a word that matched twice change later, and what would a learned stability score or a time-from-end rule have saved?
2. On saved audio: run a CPU streaming model (original Nemotron 3.5; a Korean finetune for Korean) and measure agreement at decode 2 against later changes.
3. Check the built-in timing heads on Korean.
4. Score Namo-Korean on the project's own sentence ends.
5. Try Nano for in-between decodes only if 1 and 2 show that hop time, not word uncertainty, is the limit.

### Gaps
- None of these gains has been shown for Korean-English conversation on one microphone; savings are upper limits from arithmetic.
