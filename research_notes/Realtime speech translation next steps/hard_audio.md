# Hard audio from one microphone: speakers, overlap, noise, echo, code-switching, invented text (as of December 2026)

How to read this. "Cited findings" are what a source states. "[snippet]" means I only saw the search-result extract, not the full page. Web pages were read through a summarising fetch tool, except three diarization papers and the HALAS paper, which I read as text. "Inferences" are mine. Nothing was run. DER = share of time with the wrong speaker, missed speech or false speech. tcpWER / cpWER = word error that also counts words given to the wrong speaker. RTF = processing time / audio time (below 1 is faster than real time).

**Ranked shortlist (inference, detail below)**

| # | Idea | Runs where | Why it could pay | Main risk |
|---|---|---|---|---|
| 1 | Speaker-change signal from FASTDIAR | CPU, 1 thread | Splits joined lines; may shorten the wait at turn changes; tells the translator who speaks | No Korean numbers; one speaker per frame |
| 2 | Pass the language only on audio under 4 s, taken from context | free | The recognizer's own card recommends it | Wrong language guess corrupts the line |
| 3 | Check each word against the recognizer's own timing (CTC) output | almost free | Targets invented words with no sound behind them | No direct published proof for this model |
| 4 | Small classifier on decoder internals for invented text | almost free | Beats log-probability clearly on Whisper | Needs labels; about 56-66 F1 only |
| 5 | Nemotron 3 Diarization at 0.32-1.04 s | GPU, 99M parameters | Best streaming accuracy, handles overlap and 8 speakers | Memory and CPU speed not published |
| 6 | Echo canceller with the TTS signal as reference, plus text match | CPU | Needed as soon as TTS plays aloud | No published effect on recognition |
| 7 | Target speaker extraction only when overlap is detected | CPU/GPU | Large gain on real overlap in one report | English only; extra recognizer passes |

## 1. Streaming speaker diarization, and using speaker changes for cutting, language and context

### Takeaway
Two 2026 releases change the picture. FASTDIAR (Microsoft, MIT) runs on one CPU thread at 0.96 s delay but cannot label overlap. Nemotron 3 Diarization (NVIDIA, 99M) is far more accurate and handles overlap, but only GPU speeds are published. No source gives a usable Korean conversation score.

### Cited Findings

**Comparison on one protocol** (FASTDIAR paper; no collar; overlap counted; RTF on one CPU thread) — [FASTDIAR](https://arxiv.org/pdf/2610.02941)

| System | Delay | CPU RTF | NOTSOFAR | VoxConverse | DIHARD3 | AMI | MSDWild | RAMC |
|---|---|---|---|---|---|---|---|---|
| diart | 1.00 s | 0.16 | 54.16 | 18.20 | 26.73 | 33.37 | 35.83 | 25.87 |
| LS-EEND | 1.00 s | 0.09 | 45.67 | 39.36 | 21.41 | 21.81 | 31.28 | 32.98 |
| Streaming Sortformer v2.1 | 1.04 s | **1.54** | 27.63 | 20.08 | 20.36 | 30.25 | 23.62 | 25.27 |
| FASTDIAR | 0.96 s | 0.19 | 39.63 | 15.07 | 32.57 | 33.36 | 32.61 | 21.61 |

- With overlap excluded, FASTDIAR leads on NOTSOFAR (21.58), VoxConverse (12.35) and RAMC (21.61), but it is last on DIHARD3 under both protocols. Its authors name overlap as the main limitation: one label per frame, so all overlap is a miss — [FASTDIAR](https://arxiv.org/pdf/2610.02941)
- FASTDIAR emits one speaker embedding every 80 ms from the past 2 s. Low similarity to the embedding 10 frames earlier signals "a speaker change, silence or noise". Sizes: 2.7M / 4.6M / 10.4M parameters at CPU RTF 0.05 / 0.09 / 0.19 — [FASTDIAR](https://arxiv.org/pdf/2610.02941)
- FASTDIAR code is MIT, with weights attached to the release and a `--device cpu` option (default step 320 ms). It pins torch 2.13.0. No separate weight licence is mentioned — [GitHub](https://github.com/microsoft/fastdiar)
- LS-EEND ships one model per corpus and falls behind outside its own corpora — [FASTDIAR](https://arxiv.org/pdf/2610.02941). Its own paper reports CALLHOME 12.11 and AMI 20.76 [snippet] — [LS-EEND](https://arxiv.org/abs/2410.06670)

**Nemotron 3 Diarization** (November 2026; 99M parameters, 8 speakers) — [paper](https://arxiv.org/pdf/2611.12246)

| DER, single far microphone | 0.32 s | 1.04 s | 30.4 s | Sortformer v2.1 at 1.04 s |
|---|---|---|---|---|
| AMI-SDM | 12.95 | 12.80 | 11.14 | 21.73 |
| NOTSOFAR single-channel | 14.53 | 12.77 | 11.00 | 31.81 |
| DIHARD III | 13.55 | 13.18 | 12.73 | 19.60 |

- Speed on an RTX PRO 5000 at batch 1: 38x real time at 1.04 s and 12.5x at 0.32 s, without compilation. Output has 10 ms resolution, which the authors say enables detection of short turns — [paper](https://arxiv.org/pdf/2611.12246)
- Licence OpenMDW 1.1, commercial use allowed. Named training languages are English, Mandarin, Hindi, Kannada, Telugu and Bengali plus unnamed "other languages"; Korean is not listed. Only NVIDIA GPUs are listed as supported — [model card](https://huggingface.co/nvidia/Nemotron-3-Diarization)
- Weak spots: at 0.32 s DIHARD DER is 9.69 for 1-4 speakers but 29.49 for 5-9; the speaker count is right in 55% of NOTSOFAR single-channel sessions, against 78% at 30.4 s — [model card](https://huggingface.co/nvidia/Nemotron-3-Diarization)

**Streaming Sortformer v2.1**
- 117M parameters, at most 4 speakers, NVIDIA Open Model License, trained mainly on English; the card warns of worse results on other languages — [model card](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)
- It sometimes marks everyone silent while one person is talking; this makes up 48.2% of missed speech time. A small add-on reader cuts DER by 4.08-4.64 points without retraining, for 0.48 s more delay — [readout mismatch paper](https://arxiv.org/pdf/2612.05889)

**Offline systems and Korean**
- A five-language benchmark (no Korean) puts pyannoteAI at 11.2% overall and DiariZen at 13.3%. On Japanese, Sortformer v2-stream got 12.7 against 28.8 for open pyannote 3.1. Missed speech was the main error for every model — [Benchmarking Diarization Models](https://arxiv.org/html/2509.26177v1)
- The only Korean score I found is toddler-caregiver home recordings: NeMo Sortformer at 33.04% DER [snippet] — [Korean toddler study](https://arxiv.org/pdf/2606.10213)

**Speaker changes used for translation**
- Adding a speaker-turn token to a joint recognition and translation model, then a cross-talk token, moved Fisher BLEU 45.0 -> 45.2 -> 46.8 and CALLHOME BLEU 16.6 -> 17.6 -> 17.9. Clean single-turn segments still scored higher: 49.1 and 20.1 — [STAC-ST](https://arxiv.org/html/2311.00697)
- Streaming speaker-change detection inside a translation model, 1 s chunks: F1 0.68 with a loose +/-2 s tolerance. Whisper-based offline baseline 0.76. No BLEU effect was measured — [Streaming SCD for ST](https://arxiv.org/html/2502.02683v1)
- A streaming recognizer with a per-frame speaker-change head reports F1 above 85% on broadcast data with no extra delay [snippet] — [Lightweight overlap transcription](https://arxiv.org/pdf/2506.20288)
- The CHiME baseline merges same-speaker segments under 0.5 s apart, because very short and very long segments both hurt recognition — [CHiME-7/8 review](https://arxiv.org/html/2507.18161v2)

### Inferences
- **Cutting lines.** Cut where the speaker changes, even without a sentence end. This attacks "several sentences in one line" and joined Chinese lines when the joined parts come from different people. It does nothing for one person's long run.
- **Delay.** Today a line waits about 1.8 s after the last word (0.4 + 1.4). A speaker label arrives after about 0.96 s. At a turn change, "someone else is now talking" could count as extra evidence that the previous sentence is over, so the ceiling is about 0.8 s, on those lines only. This differs from the failed "2nd matching decode" rule because the evidence comes from outside the recognizer. It must still pass the same held-out word-error check.
- **Language.** Keep a language history per speaker (person A mostly Korean, person B mostly English) and use it as a tie-breaker on short audio. Better than one global history when turns alternate.
- **Translator context.** Longer context already failed here. Marking the single previous turn as "same speaker" or "other speaker" is a different and nearly free test, relevant to Korean dropped subjects and politeness.
- **Which one.** Try FASTDIAR first because it leaves the GPU alone. Sortformer v2.1 is too slow on one CPU thread (1.54). Nemotron's weights alone would be about 0.2 GB at 16-bit (99M x 2 bytes); working memory is extra and unpublished.
- For cutting, score speaker-change precision and recall on your own scenes, not DER: a wrong cut costs more than a wrong name.

### Gaps
- No Korean adult-conversation score for any system. No CPU speed or total GPU memory for Nemotron 3; one low-quality blog claims CPU/ONNX support and I could not confirm it.
- No study found on speaker changes improving translation delay in a cascaded live system.

## 2. Overlapping speech from one microphone

### Takeaway
Overlap is still the hardest single-microphone case. What works is telling the recognizer who to listen to, with good speaker labels, rather than blind separation. Those systems are English-centred or offline. The cheap route is to run extraction only when overlap is detected.

### Cited Findings

**Recognizers steered by speaker labels**
- Speaker-label quality decides the outcome. Streaming Multitalker-Parakeet (1.12 s) on NOTSOFAR single-channel, tcpWER: 51.35 with Sortformer v2.1, 31.65 with Nemotron 3, 26.34 with perfect labels — [Nemotron 3 paper](https://arxiv.org/pdf/2611.12246)
- Offline DiCoW v3.3 on the same set: 18.95 with Nemotron 3 soft labels, 15.45 with perfect labels. The authors say this beats the CHiME-8 winner on pooled scoring — [Nemotron 3 paper](https://arxiv.org/pdf/2611.12246)
- Multitalker Parakeet has 600M parameters, needs one model instance per speaker, and is built on an English model and English data. AMI far-microphone cpWER 37.44 with the older Sortformer v2 — [model card](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1)
- SE-DiCoW (Whisper large-v3-turbo base) scores 18.5 on AMI-SDM and 26.1 on NOTSOFAR with real speaker labels, against 14.3 and 15.8 with perfect ones. It picks its voice sample from the whole recording — [SE-DiCoW](https://arxiv.org/html/2601.19194v1)

**Extraction in front of an ordinary recognizer**
- VoxLock (single author, not peer reviewed): 27M-parameter causal extractor that takes 3 s of the wanted voice from the call itself. On 400 AMI windows WER fell from 42.95% to 10.63%. On windows with only the wanted speaker it went 7.18 -> 7.49 (not significant); on a low-noise phone set it got worse, 3.82 -> 5.36. The 8-bit model uses 61% of one CPU thread at 80 ms chunks. Weights Apache-2.0; English-trained; the wrong voice sample gives 23.23% — [VoxLock](https://arxiv.org/html/2610.40727)
- REAL-T, built from real conversations, shows "significant performance degradation" of existing extraction models [snippet] — [REAL-T](https://www.isca-archive.org/interspeech_2025/li25da_interspeech.html)
- In the 2026 REAL-TSE challenge (Mandarin and English), baseline token error was 0.651-0.773. Strong entries came from realistic training data, not new architectures. No unprocessed-mixture score is given, so benefit over doing nothing cannot be read from it — [REAL-TSE](https://arxiv.org/html/2607.15198)

**Overlap-triggered second pass**
- Czech/Slovak debates: a 769-parameter overlap head on a frozen recognizer triggers a speaker-conditioned copy only during overlap. Overall WER 19.80 -> 11.75; overlap WER 68.00 -> 35.78; compute +44%. Trained on artificial mixtures, tested on ten hours — [Lightweight overlap transcription](https://arxiv.org/html/2506.20288)

### Inferences
- **Difference from what failed.** Overlap detection as a gate for dropping text was already tried without gain. Here it would trigger extra work: extract the main speaker, decode again, and keep the result only if it is more consistent. That is a new experiment.
- The gain in VoxLock comes from windows chosen for crosstalk and counts background words as errors. If both speakers must be translated, removing one is a loss. Expect much smaller gains on mixed scenes.
- Extraction shares the artefact risk of denoising (section 3), so mix the original back in and never apply it to single-speaker audio.
- A second recognizer pass competes with the 0.5 s decode loop. Measure GPU time before building.
- Honest fallback: mark overlapped lines as "unclear" and keep the louder speaker.

### Gaps
- No Korean result for any overlap method. MOUSSE builds artificial Korean and Korean-English mixtures, but it is separation data, not meetings [snippet] — [MOUSSE](https://arxiv.org/pdf/2611.19706)
- No test of any extractor in front of the recognizer used here.

## 3. Why denoising hurts recognizers, and what works instead

### Takeaway
The failed denoiser tests match the literature. The best-supported alternative without training is to mix the cleaned signal back into the original, weighted by the recognizer's own confidence. It costs two extra decodes and the gain over plain noisy audio is small for strong recognizers.

### Cited Findings
- Four recognizers under nine noise conditions: enhancement made every one worse, by 1.1 to 46.6 points. Whisper large-v3 at 10 dB background noise went from 8.82 to 25.83. Limits: one older enhancer (MetricGAN+), synthetic noise, English medical speech, and some inconsistent numbers in the text — [When De-noising Hurts](https://arxiv.org/html/2512.17562v1)
- SAM-Audio cleaning also raised WER and CER on Bengali and English, more so for larger Whisper models [snippet] — [SAM-Audio study](https://arxiv.org/abs/2603.04710)
- Confidence-weighted mixing needs no training: weight of the original = conf(noisy) / (conf(noisy) + conf(cleaned)) — [Intelligibility-guided observation addition](https://arxiv.org/html/2602.20967v1)

| CHiME-4 real recordings, WER | Whisper | Parakeet |
|---|---|---|
| Noisy original | 6.48 | 6.22 |
| Cleaned (GR-KAN MP-SENet) | 15.75 | 14.72 |
| Pick the more confident one | 7.55 | 6.07 |
| Mix by confidence | **5.86** | **5.55** |
| Cleaned (causal Demucs) | 29.65 | 27.58 |
| Mix by confidence, with Demucs | 6.60 | 6.10 |

- Source for the table: [same paper](https://arxiv.org/html/2602.20967v1). With the causal enhancer, mixing only matched the noisy original. Changing the weight frame by frame made results worse.
- **Contested:** on the easier VoiceBank-DEMAND set, the same cleaning did help (Whisper 3.12 -> 2.34) — [same paper](https://arxiv.org/html/2602.20967v1)
- A 2025 approach trains a small module to predict the mixing weight for a Whisper back-end [snippet] — [arXiv 2501.02452](https://web3.arxiv.org/pdf/2501.02452). A 2022 approach learns when to use the enhanced signal with a black-box recognizer [snippet] — [arXiv 2201.03881](https://arxiv.org/abs/2201.03881)
- In CHiME-8, adapting the recognizer to far-field, processed audio was judged critical — [NOTSOFAR summary](https://arxiv.org/html/2501.17304v2)

### Inferences
- Mixing back differs from "denoiser in front", which was the version ruled out. But the benefit nearly vanished with the causal enhancer, and a live system needs a causal one. Low priority.
- If tried, run it only on windows already marked "unclear", as a rescue decode. Then the extra decodes are rare.
- If finetuning is ever done, train the recognizer on noisy and far-field speech rather than adding a front end.

### Gaps
- No test of mixing back with the recognizer used here, in Korean, or in streaming use.

## 4. Korean-English code-switching and unannounced languages

### Takeaway
The recognizer's own card gives the most useful rule: automatic language choice is fine from 4 s up, and riskier below. Korean-English switching inside a sentence stays hard for general models; finetuning on real switched speech gave the largest published gain.

### Cited Findings
- Cohere Transcribe 2.0: on clips of 4 s or longer, automatic language matches the explicit setting. Under 4 s "error rates rise", mostly from writing a word or two in another language. Advice: "on clips under 4 s, pass the language when you know it" and "merge VAD segments shorter than 4 s" — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- The same card reports 7.05% WER on SwitchLingua (8 languages paired with English) and 2.28% Korean CER on FLEURS. The model does not return the language it chose — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- **Conflict:** Cohere's documentation says the model works best with one pre-specified language and does not detect it automatically [snippet] — [Cohere docs](https://docs.cohere.com/docs/transcribe). The page may describe the older release; I trust the 2.0 card.
- HiKE is a real Korean-English switching benchmark: 1,121 utterances, about 2.2 hours, 13 speakers. Mixed error rate: GPT-4o-transcribe 21.8, Whisper-Large 26.1, Whisper-Medium 31.3 — [HiKE](https://arxiv.org/html/2509.24613v4)
- Finetuning Whisper-Medium on real within-sentence switching cut that error 31.3 -> 9.0, but Korean-only CER rose by 2.6 points. Artificial between-sentence switching gave 22.1 with only +0.3 — [HiKE](https://arxiv.org/html/2509.24613v4)
- A detector without transcription reads language-specific dimensions in the Whisper-small encoder and flags two languages in one utterance: F1 0.798 across 14 language pairs — [arXiv 2610.18726](https://arxiv.org/abs/2610.18726)
- Language identification at 1 s or less is "far from satisfactory" [snippet] — [BERT-LID](https://arxiv.org/pdf/2203.00328). Errors lean toward the speaker's first language or a related one, e.g. Spanish-accented English labelled Catalan [snippet] — [accent-language confusion](https://arxiv.org/pdf/2610.09486)

### Inferences
- **Language only on short audio.** Forced language decoding was tried without gain. A clearly different version: force it only when the window holds under 4 s of speech, taking the language from that speaker's last confident line; otherwise leave it automatic.
- **Require evidence to switch.** For a new language, demand either 4 s of speech or two agreeing windows. For Latin-script languages, let the running conversation's language win unless the evidence is strong. I found no paper that measures this rule, so it needs its own test.
- **Script check.** Hangul, Latin and Chinese characters are free evidence. They separate Korean from English but not Spanish from Portuguese; there, run a text language identifier on the finished line.
- HiKE is a ready-made external test of the Korean-English weak spot. Its data licence was not stated on the page I read; check first.

### Gaps
- No streaming language-diarization system with Korean results. No accuracy table by duration (1 s / 3 s) for current identifiers. No Korean-only figure inside SwitchLingua.

## 5. Invented text, and echo of the device's own voice

### Takeaway
Log-probability is a weak detector of invented text; signals from inside the decoder are clearly better but still imperfect. The current recognizer already scores 0% on a non-speech test, so what remains is probably invention on unclear real speech. For TTS echo, use a canceller fed with the TTS signal, plus a text match.

### Cited Findings

**How much each signal helps** (Whisper large-v3, HALAS test set) — [From Text Metrics to Model Internals](https://arxiv.org/html/2606.23060)

| Signal, no reference transcript needed | F1 |
|---|---|
| Whisper log-prob + compression ratio + no-speech probability | 23.6 |
| Text features only | 37.7 |
| Cross-attention outputs | 63.6 |
| Self-attention outputs | 64.8 |
| Decoder MLP outputs | 66.1 |

- That paper is inconsistent about its best internal detector (F1 62.1 in one table, 65-66 in another), covers one model and one English dataset — [same paper](https://arxiv.org/html/2606.23060)
- Simple version: logistic regression on decoder states from layers 2, 13 and 23 at the end token gave F1 56.1 on HALAS and 77.3 on speech with added non-speech. It beat two LLM judges that were given the reference text — [HALAS](https://arxiv.org/pdf/2606.23048)
- **Blocklists.** On average the 10 most common phrases cover 55% of invented text and the top 30 cover 75%. Common ones: you, thank you, okay, good, yeah, yes — [HALAS](https://arxiv.org/pdf/2606.23048). These are also real short replies.
- The invented texts are often fluent and short, so text perplexity and length ratio barely help (AUC 0.62 or less) — [HALAS](https://arxiv.org/pdf/2606.23048)
- In a speech LLM (Voxtral-3B), attention "collapses to early audio frames" during invention, and about 100 attention heads are enough to detect it [snippet] — [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.2147.pdf)
- Attention features on two speech LLMs gave up to +0.23 PR-AUC over uncertainty methods [snippet] — [arXiv 2604.19565](https://arxiv.org/html/2604.19565v1)
- Speech and non-speech can be separated by a linear probe inside the decoder even when the model writes confident text [snippet] — [Beyond Transcription](https://arxiv.org/pdf/2508.15882)

**Non-speech tests**
- Cohere Transcribe 2.0 produced output on 0.00% of HushBench clips; the March 2026 release did on 48.71% — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- HushBench: Qwen3-ASR 1.7B 0.0%, Whisper large-v3 71%. Silero VAD in front helped weak models but raised WER for careful ones (Qwen3-ASR 1.7B 8.1 -> 10.1). Data is CC0 — [HushBench](https://huggingface.co/datasets/udgamlabs/hush-bench)
- Small sound classifiers exist: CED-Tiny has 5.5M parameters and is reported faster than MobileNets on one x86 CPU [snippet] — [CED](https://ar5iv.labs.arxiv.org/html/2308.11957)

**Timing heads**
- The recognizer has two small timing heads on its encoder (an 80 ms CTC head and a 10 ms boundary head) and supports standalone forced alignment. Word times need greedy or sampled decoding, and were evaluated only on English, French and Dutch — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- **Counter-evidence:** a separate wav2vec alignment score alone reached only 60.8 AUC on HALAS — [From Text Metrics to Model Internals](https://arxiv.org/html/2606.23060)

**Echo of the device's own voice**
- LocalVQE (Apache-2.0) echo-only model: 203K parameters, 16 ms latency, 1.29 ms per 16 ms step on one desktop CPU thread. It leaves background noise alone by design. All versions need the played-out signal as reference. The card says nothing about recognition accuracy — [LocalVQE](https://huggingface.co/LocalAI-io/LocalVQE/blob/main/README.md)
- EchoFree: 278K parameters, claimed comparable to DeepVQE-S [snippet] — [EchoFree](https://arxiv.org/html/2508.06271v1). DTLN-aec: about 1-3 ms per frame on CPU [snippet] — [DTLN-aec](https://arxiv.org/pdf/2010.14337)
- Deepgram's guide ranks the platform's own echo cancellation first, and suggests comparing transcripts with the text just spoken and dropping matches. It warns that strong suppression can remove the user's voice too [snippet] — [Deepgram](https://developers.deepgram.com/guides/deep-dives/audio-preprocessing-barge-in)

### Inferences
- **Difference from WPE.** WPE, which failed here, removes room reverberation without a reference. An echo canceller subtracts a known signal. They are different tools.
- **Order for echo.** (1) Headphones, or the phone's built-in cancellation. (2) Echo-only LocalVQE while TTS plays, bypassed otherwise. (3) Text match against recent TTS output; it is in the target language, so a line that closely repeats it is suspicious. (4) Fallback: ignore the microphone during playback, which loses speech.
- **Word check without a new model.** Score each committed word against the audio with the recognizer's own CTC head; flag words with almost no support. Weak evidence for alignment scores on their own, so use it as one input next to confidence. It needs one extra alignment pass, since beam 2 does not return word times.
- **Small classifier.** Log decoder states on the existing scenes, label invented lines, train a logistic regression. Six scenes may hold too few invented lines; HALAS can supply difficult audio but its states must be recomputed with this model.
- **Blocklist.** Never delete "yes" or "thank you" by text alone. Require a second signal, such as no CTC support or a non-speech sound label.
- A better noise gate has little left to win on pure non-speech, given the 0% result.

### Gaps
- No published detector for this recognizer, and no Korean list of invented phrases found.
- No measurement of any small echo canceller's effect on recognition, nor any echo test with synthetic speech.

## 6. Short utterances and backchannels ("네", "yeah", "uh-huh")

### Takeaway
Short turns fail for three separate reasons: too little audio to identify the language, deletion under overlap, and poor segment boundaries. I found no single published fix. Giving the recognizer more surrounding audio is the best-supported step.

### Cited Findings
- The recognizer's card advises merging segments shorter than 4 s and passing the language on short clips — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- On one AMI segment, 35.4 of 40.5 points of cpWER were deletions. Separation cut deletions to 19.0, yet very short utterances and backchannels stayed hard to recover [snippet] — [Listening to Multi-talker Conversations](https://arxiv.org/pdf/2402.08932)
- Machines confuse hesitations ("uh") with acknowledgements ("uh-huh"), which have different meanings; in one older system this was only about 0.2% absolute error [snippet] — [Human Parity](https://arxiv.org/pdf/1610.05256)
- In diarization, segments under 0.5 s cause less than 5% of errors; most misses are inexact start and end times — [Benchmarking Diarization Models](https://arxiv.org/html/2509.26177v1)
- Learning at 10 ms output resolution mattered for Nemotron 3: removing it raised DER by 2.03-2.27 points — [Nemotron 3 paper](https://arxiv.org/pdf/2611.12246)
- Transcripts alone cannot reliably tell speakers apart around "yeah" and "right"; sound is needed [snippet] — [ACL Industry 2026](https://aclanthology.org/2026.acl-industry.18.pdf)

### Inferences
- When a new utterance is under 4 s, keep the previous few seconds of audio in the window so the recognizer sees at least 4 s, and commit only the new words. The forced prefix already provides much of this; the case to check is the first decode after a reset at 800 ms of silence.
- Pure backchannels could skip the translation call: a small fixed Korean-English table ("네" -> "Yes") saves about 0.5 s and API cost. Risk: "네" can also mean "pardon?", so restrict it to clear cases.
- Report errors separately for utterances under 4 words; the average hides them.

### Gaps
- No Korean study of backchannel recognition or translation found.

## 7. Benchmarks and what the winners did

### Takeaway
The single-channel CHiME-8 winner combined careful speaker labelling, speaker-wise masking and a heavily adapted recognizer. By late 2026, better diarization plus a speaker-conditioned Whisper is reported to beat it. All of it is offline and heavy; the transferable lesson is to fix speaker labels and adapt the recognizer first.

### Cited Findings
- NOTSOFAR-1 single-channel, tcpWER: USTC-NERCSLIP 22.2, NPU-TEA 30.0, NJU-AALab 33.5, baseline 41.4 — [NOTSOFAR summary](https://arxiv.org/html/2501.17304v2)
- The winner used overlap detection, separation only on overlapped parts, a joint diarization-and-separation network, and a finetuned Whisper with WavLM features. The organisers suspect the recognizer work was the key driver, since its DER was not the best; no single-channel breakdown proves it — [NOTSOFAR summary](https://arxiv.org/html/2501.17304v2)
- Hardest conditions: transient noise and laughter for everyone; debate-style overlap especially for single-channel systems — [NOTSOFAR summary](https://arxiv.org/html/2501.17304v2)
- CHiME-7/8 review: speaker-counting errors spread through the whole chain, all top systems refined speaker activity per target speaker, and LLM post-processing gave only small gains for high cost — [CHiME-7/8 review](https://arxiv.org/html/2507.18161v2)
- Systems above 50% tcpWER were about as good as the best (around 11%) for meeting summaries — [CHiME-7/8 review](https://arxiv.org/html/2507.18161v2)

**Usable test sets**

| Set | Tests | Korean | Note |
|---|---|---|---|
| [HiKE](https://arxiv.org/html/2509.24613v4) | Korean-English switching | yes | 1,121 utterances; data licence not seen |
| [HushBench](https://huggingface.co/datasets/udgamlabs/hush-bench) | Invented text on non-speech | no | CC0 |
| [HALAS](https://arxiv.org/pdf/2606.23048) | Invented text on real speech | no | 3,611 files, chosen to be hard |
| [NOTSOFAR-1](https://arxiv.org/pdf/2401.08887) | Far-field meetings | no | Has a single-channel track |
| [REAL-T](https://real-tse.github.io) | Real overlap | no | Mandarin and English |

### Inferences
- The last CHiME-review point does not carry over to live translation, where each line is read once and cannot be averaged out.
- HushBench is probably saturated for this recognizer. HiKE and self-recorded Korean overlap clips would tell more.
- Published DER values depend on the reference labels: Sortformer v2.1 on NOTSOFAR single-channel at 1.04 s is 28.75 ([card](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)), 31.81 ([Nemotron paper](https://arxiv.org/pdf/2611.12246)) and 27.63 ([FASTDIAR](https://arxiv.org/pdf/2610.02941)). Do not mix tables.

### Gaps
- No public Korean conversation benchmark with overlap labels and published scores found. AI Hub hosts many Korean speech sets, but I did not check which have speaker times or what access requires.
- I read only the first part of the long CHiME review, so its sections on short utterances may hold more.
