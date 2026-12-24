# End-to-end and speech-LLM approaches to live speech translation (as of 25 December 2026)

Reading guide: "Cited Findings" are what the source states. "Inferences" are mine. "Gaps" are things I could not verify. Vendor = the maker reports it about its own product. Delay numbers from different papers use different definitions and must not be compared across tables.

**Short answer**
1. No end-to-end model found is a drop-in replacement on 6 GB. The one open model that does Korean<->English live (LIVoice-Simul-4B, December 2026) is 14 GB on disk, and its Korean first-audio delay is 4.4-4.7 s in its own paper.
2. Cascades still win or tie in the independent evidence. Speech LLMs have a real advantage in noise, and mixed results on names and mixed-language speech.
3. The most useful thing to borrow is not a model but a commit rule: AlignAtt, which commits a word according to where the decoder is "looking" in the audio. On meeting audio it cut the median wait from 1.74 s to 1.03 s versus agreement between two decodes, at slightly lower word error. The current recognizer is an encoder-decoder, the kind this rule was made for.
4. If finetuning is ever allowed, the closest recipe is R2T2: teach a recognizer a "wait" token from its own outputs (1,500 h, decoder only).

## 1. Which systems exist: languages, quality, delay, weights, size, licence

### Takeaway
Korean<->English live translation is now offered by at least three commercial models and one open-weight model. Only small or heavily compressed models could fit in 6 GB, and none of those is both proven for Korean and proven live.

### Cited Findings

**Open weights**

| Model | Korean? | Size | Licence | Live? | Source |
|---|---|---|---|---|---|
| LIVoice-Simul-4B (Tencent, Dec 2026) | yes: ko<->en, ko<->zh | 4.21B translator + 0.47B speech part, ~14 GB directory | Apache 2.0, gated download, "not intended for use within the European Union"; base-model licences also apply | yes, 1.92 s default step | [model card](https://huggingface.co/tencent/LIVoice-Simul-4B) |
| LIVoice-Simul-0.6B | no (zh<->en only) | 0.6B + ~0.1B | not stated in the paper | yes, 0.64 s step | [paper](https://arxiv.org/html/2612.26159) |
| Hibiki-Zero (Kyutai, Feb 2026) | no: fr/es/pt/de -> en | 3B | CC BY-NC-SA 4.0 | yes; one speaker, one language per session | [model card](https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16) |
| Hibiki (Kyutai, 2025) | no: fr -> en | 2B checkpoint | CC-BY | yes | [model card](https://huggingface.co/kyutai/hibiki-2b-pytorch-bf16) |
| SeamlessM4T v2 / SeamlessStreaming (Meta, 2023) | M4T: Korean speech in, text and speech out ([table](https://raw.githubusercontent.com/facebookresearch/seamless_communication/main/docs/m4t/README.md)) | 2.3B / 2.5B | CC-BY-NC 4.0 | Streaming version, ~2 s claimed by Meta | [README](https://raw.githubusercontent.com/facebookresearch/seamless_communication/main/README.md), [Meta blog](https://ai.meta.com/blog/seamless-communication/) |
| Gemma 4 E2B / E4B (Google) | the official guide has an English->Korean speech example | weights only, 4-bit: 2.9 GB / 4.5 GB | Gemma 4 licence, terms not checked | no; clips up to 30 s | [audio guide](https://ai.google.dev/gemma/docs/capabilities/audio), [memory table](https://gemma.ai/models/gemma-4/) |
| Voxtral Mini 4B Realtime (Mistral) | yes, 13 languages, but transcription only | ~3.4B + ~0.97B encoder | Apache 2.0 | yes, delay set between 80 ms and 2.4 s | [model card](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602), [vLLM recipe](https://recipes.vllm.ai/mistralai/Voxtral-Mini-4B-Realtime-2602) |
| SimulS2ST-Omni (CUHK-Shenzhen, EMNLP 2026) | no (en, zh) | built on Qwen2.5-Omni; size not found | Apache 2.0 | yes | [HF page](https://huggingface.co/HA-SA-ki/SimulS2ST-Omni) |
| StreamSpeech (ACL 2024) | no: fr/es/de -> en | not found | not checked | yes | [GitHub](https://github.com/ictnlp/StreamSpeech) |
| Canary-1B-v2 with AlignAtt (NVIDIA model, Charles Univ. policy) | not among the pairs tested; 25 source and 25 target languages | 1B | not checked | yes, by the policy | [paper](https://arxiv.org/pdf/2606.03948) |

- NVIDIA: the only open streaming model with Korean found is Nemotron 3.5 ASR Streaming 0.6B, which transcribes and does not translate — [model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). NVIDIA's own 2026 competition entry for live translation was a cascade (Parakeet recognizer + Qwen 3.5-based translator) and ranked first — [IWSLT 2026 findings](https://aclanthology.org/2026.iwslt-1.39.pdf).
- Google's personal-voice end-to-end model: ~2 s built-in look-ahead, five European languages with English in both directions, Hindi early. Google says the fixed look-ahead struggles when word order differs a lot from English, and Pixel uses a cascade to cover more languages. No weights are mentioned — [Google Research blog](https://www.research.google/blog/real-time-speech-to-speech-translation/).
- Seed LiveInterpret 2.0 (ByteDance, July 2025): only Chinese<->English evaluated — [report](https://arxiv.org/html/2507.17527v3).

**Commercial, through an API**

| Model | Korean? | Price | Text out? | Source |
|---|---|---|---|---|
| Gemini 4 Live Translate (announced 2 Dec 2026) | the live-translate guide lists Korean | ~$0.0368/min; free tier at no charge, but free-tier data is used to improve Google products | yes, input and output transcripts | [pricing](https://aistudio.google.com/docs/pricing), [guide](https://aistudio.google.com/docs/live-api/live-translate) |
| gpt-realtime-translate (OpenAI) | the official page does not list output languages; the LIVoice paper measured it into Korean | $0.034/min, no free tier | yes | [model page](https://developers.openai.com/api/docs/models/gpt-realtime-translate.md), [LIVoice paper](https://arxiv.org/html/2612.26159) |
| Qwen3.8-LiveTranslate-Flash-Realtime (Alibaba) | reported in both the text and the speech lists (seen in search results, not opened) | Singapore, per million tokens: $7.5 audio in, $20 text out, $30 audio out | yes, streamed text | [model page](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-livetranslate-flash-realtime), [Alibaba blog](https://www.alibabacloud.com/blog/qwen3-8-livetranslate-names-the-speaker--carries-the-meaning-_603581) |

**Korean numbers (FLEURS = read sentences, not conversation; speech output re-transcribed, then scored; from the LIVoice authors)** — [LIVoice paper](https://arxiv.org/html/2612.26159)

| Direction | System | First audio (s) | Finish after speaker ends (s) | COMET of re-transcribed speech |
|---|---|---|---|---|
| ko->en | LIVoice 4B | 4.41 | 2.32 | .825 |
| ko->en | Qwen3.8 | 6.43 | 4.00 | .858 |
| ko->en | GPT-Realtime-Translate | 7.24 | 6.66 | .801 |
| en->ko | LIVoice 4B | 4.72 | 5.35 | .864 |
| en->ko | Qwen3.8 | 5.42 | 6.76 | .879 |
| en->ko | GPT-Realtime-Translate | 5.15 | 6.50 | .667 |

- The LIVoice card warns that its local timing is not strictly equivalent to the timing of the API systems — [model card](https://huggingface.co/tencent/LIVoice-Simul-4B).
- Making LIVoice emit earlier (threshold 0.2) cut mean first-audio delay from 8.01 to 4.81 s across Japanese/Korean directions; COMET fell from .849 to .840. The authors say early commits can hurt when the verb or grammar marker comes late — [paper](https://arxiv.org/html/2612.26159).
- Google's own test (12 language pairs, 1,500 segments), as reported by a news site: start of translation / per-word delay / quality. Gemini 4: 1.83 s / 4.81 s / .64. Qwen 3.8: 3.41 / 6.96 / .66. GPT-Realtime-Translate: 2.72 / 4.43 / .53. Gemini 3.5: 3.20 / 4.00 / .54. So Gemini 4 starts sooner but lags more per word than its predecessor — [XenoSpectrum](https://xenospectrum.com/en/gemini-4-live-translation-latency/).

### Inferences
- **6 GB check.** LIVoice-4B does not fit as shipped. Dropping the speech part and storing the translator in 4-bit would be roughly 2.5 GB plus ~2 GB for its ~1B audio encoder in FP16, so text-only might squeeze in alone. I found no published test of that, and it cannot sit beside a 4.8 GB recognizer.
- Gemma 4 E2B in 4-bit (2.9 GB, before working memory) also cannot sit beside the recognizer. It could only replace it, or run on a CPU or another machine.
- The live models do not remove the Korean<->English delay. Their first audio at 4.4-7.2 s on whole read sentences reflects word order as much as engineering. These numbers include speech synthesis and use another definition, so they do not show that a 3.8 s cascade is faster.
- **Cheap, useful step:** run the existing benchmark audio through Gemini 4 Live Translate as an outside reference line. The free tier costs nothing; paid, $5 buys about 135 minutes. This sends audio out, so use only benchmark clips whose terms allow it, never live user audio.

### Gaps
- No independent, conflict-free comparison of the commercial models on Korean conversation. Search turned up tests by [LiveLingo](https://www.livelingo.io/research/benchmark-2026) (30 utterances) and [CROON](https://croon.tv/en/benchmark), both sellers of competing products.
- No memory figure published for LIVoice-Simul or Hibiki-Zero.
- SeamlessStreaming's Korean support in streaming mode, and its Korean quality, not verified.
- Phi multimodal, CosyVoice and Qwen-Omni were checked only as parts of other systems or benchmark entries, not as live Korean translators.

## 2. Cascade versus end-to-end: what the 2025-2026 evidence says

### Takeaway
Cascades remain the safer default. The gap is small for the best speech LLMs, which are stronger in noise. Almost none of this evidence includes Korean or real two-person conversation.

### Cited Findings
- **Largest independent test** (TACL 2026; 22 systems, 13 language pairs, 9 conditions): cascades "remain the most reliable overall"; the best speech LLMs match or beat them in several settings; models without an LLM lag behind both — [Hearing to Translate](https://arxiv.org/pdf/2512.16378).
- Details from its Table 2, best cascades against Qwen3-Omni and Voxtral — [same paper](https://arxiv.org/pdf/2512.16378):
  - Loss under babble noise, into other languages (lower is better): Qwen3-Omni 36.5, Voxtral 38.0, Whisper cascades 50-51.
  - Name accuracy: Qwen3-Omni 74.5%, best cascade 67.7%.
  - Loss from stuttered speech (lower is better): Voxtral 3.9, Whisper cascades 5.9-6.7, Qwen3-Omni 9.5.
  - Real mixed-language dialogue (Chinese-English): Voxtral 79.1, Whisper+Aya 78.8, Qwen3-Omni 70.3, so no clear winner.
  - Reason given for the noise result: recognizers invent text under noise and the translator, which cannot hear the audio, passes it on or makes it worse.
- **Live-translation competition, IWSLT 2026:** NVIDIA's cascade ranked first and was on the best quality-delay line for every language pair. Text calls the 1B Canary entry "the only end-to-end submission", yet also describes the CUHKSZ entry as an end-to-end agent and CPII-HK used Qwen3-Omni on audio directly, so the paper's own count is inconsistent — [findings](https://aclanthology.org/2026.iwslt-1.39.pdf).
- **Counter-example:** untrained Qwen3-Omni with a simple "stay k chunks behind" rule beat the organisers' cascade (Qwen3-ASR + small translator). en->de, low-delay: COMET .888 vs .766 at 1.98 vs 1.81 s. en->zh, high-delay: .767 vs .806, i.e. worse, but faster (2.50 vs 3.77 s) — [CPII-HK](https://aclanthology.org/2026.iwslt-1.27/). The findings paper says most entries beat that baseline, so it was weak.
- **Same-team comparison (KIT):** short clips .844 end-to-end vs .838 cascade; long recordings .751 vs .843 — [KIT IWSLT 2026](https://arxiv.org/html/2606.04730v1).
- **Speech-to-speech benchmark including Korean:** no design dominates; translation quality within a few points; Korean not broken out; delay not measured — [arXiv 2606.03241](https://arxiv.org/html/2606.03241v1).
- **Conversation with overlap:** COMUS (en<->zh, built on Qwen3-Omni) scored 31.6/27.1 speaker-attributed BLEU on overlapping speech against 10.7/11.4 for a separate-then-translate system. Training used ~26,000 h of synthetic dialogue. It handles the whole recording at once. A text-output Qwen3-Omni finetune scored ~3 points higher still — [COMUS](https://arxiv.org/html/2612.30247v1).

### Inferences
- The strongest argument for letting a model hear the audio again is noise, overlap and names, which match the known weak spots. It is not an argument for replacing the whole chain.
- Long sessions are where end-to-end models fall apart, and live conversation is a long session.

### Gaps
- No Korean conversational comparison of cascade and end-to-end was found.
- Qwen3-Omni in these tests is a 30B-class mixture model, far beyond 6 GB. Whether a 2-4B speech LLM keeps the noise advantage is not shown.

## 3. Hybrids: audio plus transcript, second opinion, draft plus correction

### Takeaway
Giving the translator both the transcript and the audio helps in the one controlled study found, but the gain over a plain cascade was small and needed training. Correcting a transcript from text alone does damage.

### Cited Findings
- **Audio + transcript in the prompt** (1.8B model, six European directions, average BLEU): audio only 31.1; audio + own transcript 32.6; with light finetuning 33.5; plain cascade 32.8; with a perfect transcript 35.3. Trained on thousands of hours with 32 A100 GPUs — [Chain-of-Thought Prompting for ST](https://arxiv.org/html/2409.11538).
- **Correction without audio is harmful:** a text-only corrector (Gemini 2.5 Flash on its own draft) broke 13-32% of transcripts that were already right; with audio, 1-3%. Prompts differed between conditions, so this bounds the effect rather than isolating it. Voxtral, which rarely edits, did not show the pattern — [arXiv 2610.30385](https://arxiv.org/abs/2610.30385).
- **Transcribe, then translate, in one model:** Google's Gemma audio guide gives this as the prompt pattern, with English->Korean as the example — [Gemma audio guide](https://ai.google.dev/gemma/docs/capabilities/audio).
- **Attention as the commit rule for the translator:** AlignAtt4LLM reads a local Gemma 4 E4B's attention to decide which translated words are already supported by heard words. No training. en->de low-delay: BLEU 28.8 vs 22.4 for the baseline at 2.00 vs 1.81 s. en->zh was worse than the baseline (36.0 vs 40.9). It needs access to model internals and per-language calibration, on an A40 — [paper](https://arxiv.org/html/2606.03967v1), [code](https://github.com/QuentinFuxa/AlignAtt4LLM).

### Inferences
- A hosted text translator gives no attention values, so AlignAtt4LLM cannot be used with the current API translator. It would need a local translator, which has no room on the GPU.
- **Possible hybrid worth a small offline test:** for lines already marked "unclear", or finished lines with names, ask a small audio model for a second transcript and use it only to confirm or flag, not to rewrite. This differs from the rejected re-decoding because a different model with different errors listens. It cannot run on the same 6 GB at the same time, so measure the possible gain offline first and drop the idea if it is small.
- An "end-to-end draft, cascade correction" design conflicts with irreversible output: a draft already shown cannot be corrected. It would only work as a hidden warm-up.

### Gaps
- No study found that compares audio-only, transcript-only and audio+transcript on the same modern LLM with COMET, or for Korean.
- No published system found that reuses a recognizer's encoder features for a second model in a live Korean setting.

## 4. How these systems learn when to speak, and what can be copied without big training

### Takeaway
Four families exist: marked-up timing data, reinforcement learning on quality and delay, self-made "stable prefix" labels, and rules that read a finished model's attention. Only the last needs no training, and it targets exactly the confirmation wait.

### Cited Findings

**A. No training: AlignAtt.** Stop writing at the first word whose attention falls too close to the end of the audio heard so far — [CUNI Canary paper](https://arxiv.org/pdf/2606.03948).
- On meeting audio (AMI, 48 minutes, Whisper small, compute time excluded) — [preprint, not peer-reviewed](https://doi.org/10.20944/preprints202610.0572.v1):

| Rule | Word error | Median wait | Slowest 10% |
|---|---|---|---|
| Agreement of 2 decodes | 27.2% | 1.74 s | 3.94 s |
| AlignAtt | 25.9% | 1.03 s | 1.54 s |

- Earlier Whisper work with 1 s chunks: added word error versus offline 1.46 vs 10.59 points (medium) and 2.34 vs 6.90 (large-v2), AlignAtt-style rule vs agreement. It also used a small trained detector for words cut in half — [Simul-Whisper](https://arxiv.org/html/2406.10052).
- Canary-1B with this rule beat the organisers' cascade on all quality scores in the high-delay class; in the low-delay class en->de BLEU was lower (20.7 vs 22.6) — [CUNI](https://arxiv.org/pdf/2606.03948).
- It needs attention values, which some fast runtimes hide — [CUNI IWSLT 2025](https://arxiv.org/html/2506.17077).

**B. Self-made stable-prefix labels (moderate finetuning).**
- **R2T2** (NetEase Youdao, Nov 2026): Qwen3-ASR-1.7B taught to output "Wait" when its own later output would change. 1,500 h of Chinese and English, audio encoder frozen, only the language decoder trained, then reinforcement learning. Never revises — [paper](https://arxiv.org/pdf/2611.06043).
  - Average error over 13 English/Chinese sets: 5.76% at 160 ms chunks with one token held back, versus 5.15% for the original model hearing everything.
  - Korean (not in its extra training), FLEURS character error: full audio 4.22%; original at 2 s chunks 6.20%; R2T2 at 160 ms 6.77-7.52%.
  - Mean lag below 0.5 s only in the 80 ms, nothing-held-back setting; compute time excluded.
  - ~2B parameters; code Apache 2.0, weights under NetEase's own licence; GGUF files and a llama.cpp route exist — [model card](https://huggingface.co/netease-youdao/Confucius4-R2T2).
- **Same idea for direct translation** (Microsoft authors, Oct 2026): Qwen2.5-Omni-7B with LoRA; labels come from comparing its translation of partial audio with that of the full audio, so no human translations are needed. English source only, read or prompted speech, spontaneous conversation untested. **Negative result that matters here:** without the training, the confidence rule was no better than waiting a fixed time (en->de area score 52.2 vs 54.0), and multi-turn decoding broke down — [paper](https://arxiv.org/pdf/2610.02612).
- **Same idea for the text translator in a cascade:** Qwen3-8B finetuned on stable prefixes; reports a better quality-delay balance for en->de/ja/zh — [arXiv 2609.05799](https://arxiv.org/abs/2609.05799) (abstract only read).

**C. Marked-up timing data.** An LLM splits each translation into interpreter-style phrases and marks the minimum source needed for each; forced alignment turns that into write/wait labels per 640 ms — [LIVoice](https://arxiv.org/html/2612.26159). Google also relies on forced alignment and discards clips that fail it — [Google](https://www.research.google/blog/real-time-speech-to-speech-translation/).

**D. Reinforcement learning.**
- Hibiki-Zero starts from sentence-level pairs with random silences, then rewards only BLEU measured at several moments, which favours being right early. No word alignment — [paper](https://arxiv.org/pdf/2602.11072). The balance cannot be adjusted at run time (same source).
- Seed LiveInterpret 2.0: average lag fell from 5.80 to 5.18 s (zh->en speech), first output from 4.26 to 2.71 s. Rewarding speed alone made the model drop content: ~35% shorter audio, BLEURT 56.4 -> 48.3 — [report](https://arxiv.org/html/2507.17527v3).

### Inferences
- **Best candidate to try: AlignAtt on the current recognizer.** A read-only look at the locally cached model config shows an encoder-decoder with an 8-layer decoder, plus a separate head with word-timestamp and word-boundary settings. So both the attention and a possible built-in word clock may be available. Whether they are exposed in the FP16, beam-2 setup is unchecked.
- **How it differs from what failed.** Confirming on the 2nd decode used the model's confidence. Holding back 0.35 s cut the same amount for every window. AlignAtt asks, word by word, where in the audio the word was heard, and can commit on the first decode when that place is safely in the past.
- **Expected size.** Three matching decodes at a 0.5 s step cost at least 1.0 s after the first correct one. A position rule could save part of that, perhaps 0.5-0.9 s; this is my estimate, not a measurement. The preprint compared against two agreeing decodes with a small model, so its gain may not carry over.
- **Known risk.** Attention shows that a word's sound has passed, not that later context will not change it. Korean endings and names could still flip. Combining it with one matching decode is the cautious version.
- **Cheap test, no live changes:** log, for every decode, each word's attention peak or timestamp and its distance from the end of audio. Then replay the logs and count, per distance threshold, how often an early commit would have differed from the final text. Apply the same held-out word-error bar that rejected the confidence rule.
- R2T2's *labels* can be copied without training: use "would this prefix have survived?" as ground truth to tune any commit rule, including the one above.
- For the translator, prompting alone for "translate only what is certain" is not supported by this evidence; the untrained versions did poorly.

### Gaps
- No published AlignAtt result for this recognizer or for Korean was found.
- R2T2's Korean result is on read speech only. Nothing on Korean conversation or noise.

## 5. Data and compute to train or finetune for Korean-English

### Takeaway
Training a live Korean-English model from scratch is out of reach for a student project. Adapting an existing recognizer's or translator's timing is plausible on rented hardware, but not on the 6 GB laptop or within a $5 budget.

### Cited Findings

| System | Data | Compute stated |
|---|---|---|
| Hibiki-Zero | ~40,000 h synthetic per source language, plus <200 h for finetuning ([paper](https://arxiv.org/pdf/2602.11072)) | 48 H100 ([card](https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16)) |
| Hibiki-Zero, adding Italian | 850 h; reached parity with Seamless on short clips, BLEU 32.1 vs 32.5 ([paper](https://arxiv.org/pdf/2602.11072)) | not found |
| LIVoice-Simul | ~191,000 h TTS, ~170,000 h speech-to-text, ~154,000 h speech-to-speech, ~16,000 h timing data ([paper](https://arxiv.org/html/2612.26159)) | not stated |
| SimulS2ST-Omni | ~2,000 h paired speech plus auxiliary tasks; claims to hold up with 90% less paired data ([abstract](https://arxiv.org/abs/2607.19810)) | not in abstract |
| R2T2 (recognition only) | 1,500 h, 600,000 clips, one epoch, decoder only ([paper](https://arxiv.org/pdf/2611.06043)) | not found |
| Stable-prefix Qwen2.5-Omni-7B | LibriSpeech 100+360 and Common Voice; LoRA rank 32; up to 6,000 updates ([paper](https://arxiv.org/pdf/2610.02612)) | not found |

**Korean-English data**
- kosp2e: 198 h Korean speech with English text, built from openly licensed corpora — [paper](https://arxiv.org/pdf/2107.02875).
- EnKoST-C: 559 h of English TED talks with Korean text — [ETRI Journal](https://onlinelibrary.wiley.com/doi/10.4218/etrij.2021-0336).
- Seoul National University corpus (2025): 4,000 h including 1,000 h of Korean audio, interpreted by 294 professionals into the other three languages (English, Spanish, Japanese) — [SNU](https://snu.elsevierpure.com/en/publications/a-domain-specific-multilingual-speech-translation-corpus-via-simu). Access terms not verified.

### Inferences
- The two public Korean-English sets together (~757 h, two different directions) are close to the 850 h that taught Hibiki-Zero Italian. But Italian is close to languages it already knew and shares English-like word order. Korean would very likely need more, and Hibiki-Zero only outputs English under a non-commercial licence.
- Most realistic finetuning, if it ever comes to that, in order: (1) teach the recognizer when to wait, R2T2-style, since labels come from its own output and need no translations; (2) stable-prefix finetuning of a small text translator; (3) LoRA on LIVoice-4B for Korean conversation. All need a rented GPU with far more than 6 GB.
- Both public sets are talks or prepared speech, not two people chatting in a cafe. That mismatch may matter more than the hours.

### Gaps
- No cost or GPU-hour figure published for any of the lightweight recipes, so I give no price estimate.
- No open recipe or checkpoint found that finetunes a live translator specifically for Korean-English conversation.

## 6. What did not work, or is contested

### Takeaway
Headline delays are the least trustworthy numbers in this field, and speed-only tuning reliably costs content.

### Cited Findings
- Starting sooner is not lagging less: Gemini 4 starts 1.37 s earlier than Gemini 3.5 but its per-word delay grew by 0.81 s — [XenoSpectrum](https://xenospectrum.com/en/gemini-4-live-translation-latency/).
- ByteDance advertises "3 seconds" ([blog](https://seed.bytedance.com/en/blog/seed-liveinterpret-2-0-released-an-end-to-end-simultaneous-interpretation-model-featuring-ultra-high-accuracy-close-to-human-interpreters-low-latency-of-3-seconds-and-real-time-voice-cloning)); its report gives 2.71 s to first output but 5.18 s average lag — [report](https://arxiv.org/html/2507.17527v3).
- Small does not mean fast: in IWSLT 2026 the 1B Canary entry had the largest added delay from computing, over 0.4 s — [findings](https://aclanthology.org/2026.iwslt-1.39.pdf).
- Waiting longer does not always help: the strongest IWSLT 2026 systems gained little from the slower class — [findings](https://aclanthology.org/2026.iwslt-1.39.pdf).
- Background documents helped one team by 2.75 COMET points on average, did almost nothing for NVIDIA, and slightly hurt CUHKSZ on en->zh — [findings](https://aclanthology.org/2026.iwslt-1.39.pdf).

### Inferences
- Report both first-output delay and lag per word (or per line end). Either one alone can be improved while the experience gets worse.

### Gaps
- Several sources were read through an automated page summary rather than line by line (LIVoice, Seed, COMUS, KIT, AlignAtt4LLM, Simul-Whisper, Google). Check exact table cells before quoting them in a formal report. The TACL, IWSLT findings, R2T2, stable-prefix, Hibiki-Zero, CPII-HK, Canary and AMI preprint figures were read from the extracted paper text.
