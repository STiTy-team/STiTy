# Low-budget training options and data for a Korean-English live speech translator (December 2026)

Reading guide. "Cited findings" = what the source states. "Inferences" = my reasoning, not in any source. Items marked **[secondary]** were read only as a search summary or a third-party page, not the original.

**Short menu (ranking is my inference; the evidence is in the sections below)**

| # | What to train | Runs on | Data | Reported gain | Main doubt |
|---|---|---|---|---|---|
| A | Tiny "wait or commit" classifier on saved decodes (7 numbers in, 32 hidden units) | CPU | your own logged decodes + references | commit median 306 ms vs 860 ms at the same 6.5% WER | a plain confidence threshold got 312 ms, so the *trigger idea* wins, not the training |
| B | Sentence-end detector on audio (8M-parameter Whisper-tiny encoder) fused with pause length and text | one 6 GB GPU (done in a Dec 2026 paper) | Smart Turn data (CC BY 4.0, Korean included), eot-bench Korean | hundreds of ms at a fixed false-cut rate | gains partly fail to transfer to other recordings; needs a pause to look at |
| C | Swap test, no training: Confucius4-R2T2 (Qwen3-ASR-1.7B already trained to never revise) | inference only | none | English/Chinese error 5.76 vs 5.15 full-context, 160 ms chunks | Korean was not in its training; Korean CER 6.77-7.52 vs 4.22 full-context |
| D | Same recipe on Korean+English, decoder only | rented 24 GB GPU | self-labelled speech, no transcripts strictly needed | C's result, if it carries over | they used 1,500 h, full decoder, two stages |
| E | Code-switch fine-tune | rented GPU | glued FLEURS + Common Voice clips (free) or AI Hub 71260 | mixed error 31.3 -> 22.1 (glued) or 9.0 (natural) | Korean-only error rose .3 to 2.6 points |
| F | Reinforcement learning of read/write | 8x A100 to 24x H100 | large | +7 COMET at 1.5 s | out of budget as published |

## 1. Small trainable parts that leave the recognizer untouched

### Takeaway
This is the best-value area. A trigger that decides per word "commit now or wait for more audio" cut median delay by about two thirds at equal error in a September 2026 paper, using a network small enough for a CPU. But the same paper shows an untrained confidence threshold is almost as good, so tune the threshold first. For sentence ends, audio detectors have been trained on a single 6 GB laptop GPU.

### Cited Findings
**Commit-or-wait trigger ("Selective Lookahead", KU Leuven, 29 Sep 2026)** — all from [arXiv 2609.37611](https://arxiv.org/pdf/2609.37611)
- Setup: per token, the trigger either commits or waits for the next chunk and decodes again with more audio.
- Label: would waiting one chunk turn this token from wrong to right? Labels come automatically from pairs of saved decodes with less and more future audio.
- Model: 7 inputs -> 32 -> 1. Inputs: token score, its rank in the beam, score of the text so far, and the four best candidate scores.
- Result on LibriSpeech test-clean, 6.5% WER: median 306 ms (dynamic) vs 860 ms (always wait one chunk).
- **Contested value of learning:** at the same 6.5% WER, learned = 630/306 ms (mean/median), calibrated-confidence threshold = 644/312, raw top-1 probability = 688/320. ROC AUC .92 vs .90 for the score alone. The authors call the threshold "a practical fallback" that "works about as well".
- The most useful extra input was the margin between first and second candidate; beam rank added nothing.
- Waiting on a random 34% of tokens was worse than always waiting: selection matters.
- Out of domain (TED-LIUM 3) it reached 22.0% WER at 506 ms median. On WSJCAM0 it had a heavy slow tail (90th percentile about 3.4 s).
- Their streaming encoder was fine-tuned. Without that, WER was 12.8% instead of 7.3% with one chunk of lookahead. English only.

**Word stability predictor (MIT/Google, 2012)** — [McGraw & Gruenstein](https://sls.csail.mit.edu/archives/root/publications/2012/McGraw2-Interspeech12.pdf)
- Logistic regression estimates the chance that a word and everything before it will never change. Trained on 444,328 words taken from partial results.
- Best single input: *age* (how long the word has survived), better than the amount of audio after it.
- Adding posteriors, word identity and a search statistic helped on short voice searches; on longer dictation the gain fell "to almost nothing".
- It also requires stability to fall from left to right, to avoid flicker around the threshold.

**Encoder-side truncation detector (Simul-Whisper)** — [arXiv 2406.10052](https://arxiv.org/html/2406.10052v1)
- One linear layer + sigmoid on Whisper encoder output flags a word cut off by the end of the audio. Trained on 100 h of LibriSpeech, 10 epochs, one RTX 3090.
- Together with attention-guided stopping (no recognizer fine-tuning), average WER increase over offline at 1 s chunks: large-v2 2.34 vs 6.90 for LocalAgreement; medium 1.46 vs 10.59.
- The detector itself contributes less: without it, 3.65 (large-v2) and 2.83 (medium). No gain at the base size (7.68 vs 7.74).
- It lost to LocalAgreement in some cells (medium on Dutch, base on Portuguese). Korean not tested.

**Sentence/turn end detectors**
- **Trained on one 6 GB consumer GPU** (about 30 runs + 14 reruns): Whisper-tiny encoder on the last 8 s, fused with the Smart Turn score and pause length, then a small network. 29k-72k training checks per source — [arXiv 2612.17185, 10 Dec 2026](https://arxiv.org/pdf/2612.17185)
- Same paper, what failed: the benchmark gain over task-call data (+388 ms at a 5% false-cut budget) was not detectable on independent calls (-48 ms, interval -192 to 13). Casual and meeting training data trailed by 222-252 ms. Synthetic speech **hurt** the audio model. Synthetic text gave a small unconfirmed gain for the text model. Using only 25% of the source was not clearly worse. — [same](https://arxiv.org/pdf/2612.17185)
- Its text part was a Qwen3.5-0.8B LoRA predicting "end of turn"; the text models cost about 250 ms of GPU time per new word on an RTX 3060 — [same](https://arxiv.org/pdf/2612.17185)
- Smart Turn v3: 8M parameters, 8 MB int8 file, BSD-2 — [model card](https://huggingface.co/pipecat-ai/smart-turn-v3). 23 languages including Korean, as little as 10 ms on some CPUs, open training script, designed to run after a VAD finds silence — [repo](https://github.com/pipecat-ai/smart-turn)
- Smart Turn v3 on Korean: 96.85% accuracy, 890 samples, 1.12% false positive, 2.02% false negative (vendor's own test, original v3) — [Daily blog](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/)
- Contradicting signal: on natural Bangla podcasts it reached only 69.28% and missed 51.57% of real ends; a Bangla-trained version got 84.33% (319 test clips, one annotator). Training set 31,549 clips. — [arXiv 2609.29371](https://arxiv.org/pdf/2609.29371)
- In that study, trailing silence was at chance and four prosody numbers alone gave 50.78%; silence + prosody 63.32%. The author says the silence result is partly an artefact of how clips were cut — [same](https://arxiv.org/pdf/2609.29371)
- Next-Turn: train on "seconds until speech resumes", a label obtained from timestamps with no manual work. Accuracy within 320 ms +25.9 points over the strongest baseline, but baselines were not retrained; 1,177 h in-house Chinese, 8 GPUs — [arXiv 2606.18094](https://arxiv.org/pdf/2606.18094)

**Punctuation / segmentation head**
- NAVER/KAIST segmenter, 27.3M parameters vs 201M (SHAS) and 349M: consistently better translation BLEU; pre-training it to transcribe *with punctuation* helped — [arXiv 2406.10549](https://arxiv.org/pdf/2406.10549)
- Text-side streaming re-punctuation (Microsoft): segmentation F0.5 +13.9%, translation BLEU +.66 — [arXiv 2210.05756](https://arxiv.org/pdf/2210.05756)

**Confidence and hallucination**
- C-Whisper: frozen encoder, decoder trained one epoch to output a confidence per word. Word confidence AUC on FLEURS .735 (older module) -> .785 (tiny, 39M parameters) -> .828 (large). It scored an outside commercial recognizer too, but the tiny size lost to the baseline there. 1,700 h Common Voice English — [arXiv 2502.13446](https://arxiv.org/html/2502.13446v1)
- Hallucination detection, Whisper large-v3, 3,611 human-labelled clips: reference-free text features F1 37.7%; decoder probability-type features with logistic regression 23.6%; a small recurrent network over **middle decoder layers** 62.1-65.5% (the paper gives both), AUC up to 87.6% — [arXiv 2606.23060](https://arxiv.org/pdf/2606.23060)

**Learned commit for the translation side**
- Emit the next word only if its probability beats "stop" by a set margin. Prefix training from the model's own outputs (no transcripts, no human translations) improved the quality-delay curve on FLEURS and CoVoST 2 and cut calibration error 63-68% in one of two prompt formats, barely in the other. 7B model with LoRA; English to German/Japanese/Chinese, no Korean — [arXiv 2610.02612](https://arxiv.org/pdf/2610.02612)

### Inferences
- **Experiment A (cheapest).** For each word at its 1st and 2nd matching decode, log top-1 probability, top-1/top-2 margin, age, time from word end to audio end, and whether it later changed. Fit logistic regression, compare against a single threshold. CPU only.
- **How this differs from the ruled-out "confirm on the 2nd decode when confident":** (1) the label is "would waiting fix it", not "is it confident"; (2) margin and age are inputs; (3) it can also *delay* risky words past the 3rd decode, so error can be traded back rather than only spent. The September paper suggests the margin is worth only tens of ms over raw confidence, so expect a modest gain. If the threshold and the classifier give the same curve, stop there.
- A sentence-end head can help only the lines where the recognizer has already heard the last word. Smart Turn-style models need a pause; sentences that run on without one need the text or punctuation signal.
- An audio-only detector does not check that the *words* are right. It should lower the number of confirmations required, not replace confirmation.
- Smart Turn labels "turn ends", not "sentence ends". Mid-turn full stops would be labelled negative, so it needs relabelling for this use.
- Probing middle decoder layers needs hidden states already computed at inference; the extra GPU cost should be very small. Needs hallucination labels, which are the real cost.

### Gaps
- No Korean result found for any commit trigger, stability predictor, or punctuation head on encoder features.
- No published detector of any of these types for Cohere Transcribe.
- eot-bench Korean per-system numbers were not checked.

## 2. Adapting a recognizer

### Takeaway
Cohere Transcribe 2.0 is Apache 2.0 and officially trainable, but I found no published LoRA recipe or result for it. The strongest evidence for "make an offline model commit early" is now on Qwen3-ASR-1.7B, with ready weights to test before training anything. Forgetting is a real and measured cost.

### Cited Findings
**Cohere Transcribe 2.0**
- Licence Apache 2.0; the card points to the Transformers docs and to Axolotl for fine-tuning; no native streaming; error rises on clips under 4 s when the language is not given — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- Official training support: the model returns a loss when given labels. Training audio must be 30 s or less. The word-timestamp and word-boundary heads cannot be trained this way — [Transformers docs](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2)
- A 450M "Nano" sibling has the same features and beats the previous 2B release on average over 14 languages (vendor claim); 7.05% WER on the SwitchLingua code-switching set for the 2B — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)

**Turning an offline model into a stable streaming one**
- **Confucius4-R2T2** (NetEase Youdao, 4 Nov 2026): Qwen3-ASR-1.7B, encoder frozen, only the text decoder trained, on 1,500 h (600,000 clips, half Chinese, half English). Target text = the longest part of the transcript that never changes as audio grows, plus a "Wait" token. 90% of examples are audio cut short, 10% complete. One epoch supervised, then reinforcement learning (GRPO). LoRA was *not* used — [arXiv 2611.06043](https://arxiv.org/pdf/2611.06043)
- Result, 160 ms chunks, output never revised: average English/Chinese error 5.76, vs 5.15 full-context, 21.01 for the untrained model at the same setting, 5.25 for the untrained model at 2 s chunks — [same](https://arxiv.org/pdf/2611.06043)
- **Korean (FLEURS CER), not in its training:** full-context 4.22; untrained at 2 s 6.20; untrained at 160 ms 40.66; R2T2 6.77 or 7.52 depending on setting — [same, Table 8](https://arxiv.org/pdf/2611.06043)
- The authors say the effect of each reward part still needs controlled ablation; I found no separate score for the supervised stage — [same](https://arxiv.org/pdf/2611.06043)
- Weights are public under NetEase's own licence (free use; separate licence above 100M monthly users or RMB 1 billion revenue) — [licence](https://raw.githubusercontent.com/netease-youdao/Confucius4-R2T2/refs/heads/master/MODEL_LICENSE)
- Older support for prefix training: using each clip twice, whole and randomly cut, raised stability; without it models "hallucinate" the rest of a partial sentence — [arXiv 2101.09149](https://arxiv.org/pdf/2101.09149)
- Microsoft, speech translation, teacher-made prefix targets: +1.54 COMETKiwi for +.15 s delay, but on tens of thousands of hours — [arXiv 2607.13158](https://arxiv.org/pdf/2607.13158)

**What worked less well**
- CarelessWhisper (causal mask + LoRA): large-v2 at 300 ms, test-clean 5.29 vs 4.57 for the no-fine-tune Simul-Whisper and 2.70 offline. In French, German, Portuguese and Spanish it lost to plain LocalAgreement. One model per chunk size — [arXiv 2508.12301](https://arxiv.org/html/2508.12301v1)
- MFLA: LoRA had "limited effectiveness" on the encoder for streaming (1.18 points behind offline even with unlimited wait), and LocalAgreement beat simple wait-k on accuracy — [arXiv 2506.03722](https://arxiv.org/pdf/2506.03722)

**Plain Korean fine-tuning**
- TeamUNIVA Qwen3-ASR-1.7B: Korean CER 6.86% -> 5.37% overall; KsponSpeech 8.65 -> 6.70; phone calls 4.48 -> 2.93; FLEURS 1.42 -> 1.38; English LibriSpeech WER 2.50 -> 2.46. Apache 2.0; training hours and method not stated — [model card](https://huggingface.co/TeamUNIVA/qwen3_asr_1.7b_ko_beta)
- Qwen3-ASR has an official fine-tuning script; its README does not mention LoRA — [README](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md)
- Ready-made Korean streaming model: 174M-class Zipformer, about 6,500 h of AI Hub speech, KsponSpeech CER 8.26 at 320 ms and 7.53 at 1.28 s, Apache 2.0, runs on CPU, output without punctuation — [model card](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m)

**Code-switching**
- HiKE (1,121 clips, 2.2 h, 13 speakers). Whisper-medium after about 1 epoch on one A100 — [arXiv 2509.24613v4](https://arxiv.org/html/2509.24613v4):

| Training data | Mixed error (MER) | Korean CER | English WER |
|---|---|---|---|
| none | 31.3 | 3.4 | 4.6 |
| natural mixed speech (AI Hub) | 9.0 | 6.0 | 5.2 |
| glued FLEURS + Common Voice | 22.1 | 3.7 | 5.1 |
| both | 20.4 | 3.9 | 4.9 |

**Synthetic speech**
- Mandarin-English, Whisper-small: 100 h synthetic alone 19.0% vs 13.4% for 100 h real; 200 h synthetic about equal to real; best value at 2-3x the real amount, then flat — [arXiv 2601.00935](https://arxiv.org/pdf/2601.00935)

**Forgetting**
- Averaging weights of models fine-tuned from one parent kept old performance. But Whisper forgot more easily: trained on one full dataset and averaged, WER went to nearly 100%; they fell back to 10% of that data — [arXiv 2305.09681](https://arxiv.org/pdf/2305.09681)
- Decoder-specific tricks cut error on the original languages from 14.2% to 12.4% compared with replaying old data — [arXiv 2407.03645](https://arxiv.org/pdf/2407.03645)
- LoRA adapts well at first but still forgets when trained on languages in sequence (abstract only) — [arXiv 2603.06310](https://arxiv.org/html/2603.06310)

**Distillation**
- Distil-Whisper: 5.8x faster, 51% fewer parameters, within 1% WER, and used as a draft model gives 2x speed with identical output. Needed 21,170 h of machine-labelled speech; benefit slowed after about 3,500 h — [arXiv 2311.00430](https://arxiv.org/pdf/2311.00430)

### Inferences
- **First step is a test, not a training run:** feed the logged scenes to R2T2 and to unmodified Qwen3-ASR-1.7B at 2 s. If Korean quality on conversation is near the current recognizer, the 1.4 s confirmation wait could shrink sharply. The Korean FLEURS gap (4.22 -> 6.77) is a warning.
- **The same idea can move to Cohere without new transcripts.** Decode a clip at every 0.5 s cut, take the text that never changes as the target for each cut, train only the decoder. This is precisely the instability the 3-decode rule is guarding against. Untested on this model; the encoder also sees cut audio, which decoder training cannot repair.
- **6 GB training of the 2B model is not realistic as a whole** (it already takes about 4.8 GB for inference). A workaround is to save encoder outputs to disk and train a decoder LoRA alone. Unverified; storage for many hours at every cut may be the limit. A 24 GB rented card is simpler.
- Cohere already claims strong code-switching (7.05%), so option E may give far less than it did for Whisper-medium. Measure on HiKE first (free, small).
- For any fine-tune, hold out a "nothing broke" set: Korean-only, English-only, short utterances, silence. Blend the new weights back toward the original at several strengths and keep the best.
- Nano (450M) could serve as fast second listener, or free memory for another model. Its Korean conversational quality needs measuring.

### Gaps
- No published LoRA or fine-tuning result for Cohere Transcribe 2.0 was found. One user asked for training code on the earlier version — [discussions](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026/discussions)
- R2T2 GPU count and hours: not found in the paper. Memory use on 6 GB not checked.
- Nothing found on Canary or Parakeet fine-tuned for Korean.

## 3. Policy learning and cheap experiments on saved decodes

### Takeaway
Published reinforcement learning for read/write works, but at 8 to 24 data-centre GPUs. The affordable version is supervised labels made from saved decodes, replayed offline, with a policy of only a few numbers.

### Cited Findings
- HPO (CMU/NVIDIA): +7 COMET at 1.5 s delay over the strongest baseline. About 20 hours on three machines of 8 H100s. Key lesson: delay is easier to optimize than quality, so reward delay **only once quality passes a threshold** — [arXiv 2604.21045](https://arxiv.org/pdf/2604.21045)
- CRESiST (Nov 2026): one part samples read/write paths, an LLM scores them. LoRA rank 16, eight A100 80 GB, about 8 hours per stage — [arXiv 2611.06501](https://arxiv.org/pdf/2611.06501)
- Hibiki-Zero (Kyutai) uses sentence-level aligned data, then GRPO to cut delay **[secondary]** — [arXiv 2602.11072](https://arxiv.org/html/2602.11072)
- Supervised labels from paired saved decodes are enough to learn a commit trigger — [arXiv 2609.37611](https://arxiv.org/pdf/2609.37611)
- An oracle trigger that sees the answer reached 6.3% at 292 ms where the learned one had 6.5% at 442 ms (same rollback setting): the ceiling is measurable and was close — [same](https://arxiv.org/pdf/2609.37611)
- On selection bias: the 6 GB-GPU study fixed its decision rule in advance, scored at a fixed false-cut budget, resampled by conversation for intervals, and still saw its benchmark advantage vanish on independent calls. It warns that its best detector was chosen over about 40 evaluations on the same rows — [arXiv 2612.17185](https://arxiv.org/pdf/2612.17185)
- In that study, overall AUC did not always predict delay at the operating point: over late checks the correlation was only .40 and -.37 — [same](https://arxiv.org/pdf/2612.17185)

### Inferences
- **Build a replay simulator first.** Save every 0.5 s decode with probabilities and timings once; then any confirmation rule can be scored on CPU in seconds.
- **Its limit:** the current system feeds confirmed text back as a forced prefix, so a different commit changes later decodes. Replay is exact only up to the first difference. Use it to discard bad rules, then confirm survivors with real runs. Saving decodes without the prefix would only approximate the real system.
- **Compute the oracle first:** commit each word at the first decode after which it never changes. If that saves only 0.3 s, no policy is worth training.
- Bandits/online tuning are a poor fit: there is no live reward (no reference during use) and few sessions. Offline threshold search is the same idea without the risk.
- Against overfitting with six scenes: at most 2-4 tuned numbers; leave one scene out at a time; resample whole conversations, not words; write down the rule and the acceptance limit before looking at the test set; count how many variants were tried.
- Train on *public* speech (section 4) and keep the six scenes only for judging. Labels come for free from the recognizer's own later decodes, so thousands of clips are possible.

### Gaps
- I found no paper that replays logged decodes of a re-decoded offline model with a forced prefix, or that measures the replay error.
- No bandit study for speech translation thresholds was found (searched only lightly).

## 4. Data

### Takeaway
AI Hub has by far the best Korean material, including 14,000 h of Korean-English mixed speech, but every page checked says only Korean nationals may apply, and taking it abroad needs separate agreement. Without it, YODAS, Zeroth, FLEURS, HiKE and the Smart Turn set are enough for the small models in section 1.

### Cited Findings
**AI Hub rules** — [official policy](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)
- Users located abroad need a separate agreement with the builder and NIA. So does moving the data out of Korea ("국외 반출").
- No showing, giving, lending or selling to anyone not approved. For AI training only. Commercial use needs separate talks. NIA must be credited, in derived works too.
- Dataset pages additionally state "내국인만 데이터 신청이 가능합니다" (only Korean nationals can apply), e.g. [KsponSpeech page](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=123). Another paper describes the rule as Korean *residents* only — [WorldSpeech](https://arxiv.org/pdf/2605.09167); the HiKE paper says nationals — [HiKE](https://arxiv.org/html/2509.24613v4).

**AI Hub sets worth requesting** (all show the nationals-only line)

| Set | Size stated | Use |
|---|---|---|
| [71260 Korean-English mixed speech](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71260) | 14,013 h | code-switching |
| [71379 broadcast interpretation, Korean to English/Spanish/Russian](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71379) | about 600 h Korean speech, transcripts, translations, read translations | the only Korean-to-English *speech* translation set I confirmed |
| [71382 broadcast translation text](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71382) | 500k Korean-to-English and 150k English-to-Korean sentences planned | spoken-style text |
| [126 Korean-English translation](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=126) | 1.6M pairs, of which 400k colloquial + 100k dialogue | text translation |
| [71265 Korean-English text](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71265) | 1.5M each way, average 5 words | text translation, short sentences |
| [123 KsponSpeech](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=123) | 1,000 h spontaneous dialogue | conversation |
| [109 free conversation](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=109) / [130 everyday dialogue](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=130) | about 4,000 h each | far-field, noise, several speakers (130) |
| [538 OLKAVS (lip video + audio)](https://github.com/IIP-Sogang/olkavs-avspeech) | 1,150 h audio | under AI Hub terms; low priority for audio only |

- [71686 everyday conversation interpretation](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71686) (1,250 h) covers French, Spanish and Russian, **not English**.

**Open or easier sets**

| Set | Korean / English content | Licence and access |
|---|---|---|
| [YODAS](https://huggingface.co/datasets/espnet/yodas) | Korean 2,774 h with uploaded captions + about 17,670 h automatic captions (sum of the four listed parts) | CC BY 4.0 label, no gate; captions "not necessarily transcribed by a human" |
| [Zeroth-Korean](https://www.openslr.org/40/) | 51.6 h read speech, 105 speakers | CC BY 4.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Korean and English, parallel sentences, read | CC BY 4.0 |
| [HiKE](https://huggingface.co/datasets/thetaone-ai/HiKE) | 2.2 h Korean-English mixed | Apache 2.0; keep as a test |
| [Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset) | only about 200 h Korean in the original — [paper](https://arxiv.org/pdf/2407.05361) | gated; original part CC BY-NC, YODAS part CC BY |
| [ClovaCall](https://github.com/clovaai/ClovaCall) | Korean restaurant calls; README lists 125 h raw / 67 h clean | non-commercial research only; no modification, no redistribution |
| [WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech) | 1,454 h Korean, National Assembly — [paper](https://arxiv.org/pdf/2605.09167) | CC BY-NC 4.0; formal speech |
| [GigaSpeech](https://huggingface.co/datasets/speechcolab/gigaspeech) | English only | gated; non-commercial research and education |
| [AMI](https://huggingface.co/datasets/edinburghcstr/ami) | English meetings | CC BY 4.0 |
| [Smart Turn v3.1 train](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.1-train) | 270,429 clips, Korean and English included | CC BY 4.0, 37 GB |
| [eot-bench](https://huggingface.co/datasets/livekit/eot-bench-data) | 377 Korean turns, 400 English | CC BY 4.0; test only |

- In the part of Smart Turn's data that Hugging Face has summarized (38,637 clips), 1,196 are Korean and about 83% of all clips are synthetic — [statistics endpoint](https://datasets-server.huggingface.co/statistics?dataset=pipecat-ai/smart-turn-data-v3.1-train&config=default&split=train)
- CoVoST 2 is CC BY-NC 4.0 — [card](https://huggingface.co/datasets/facebook/covost2)

### Inferences
- **Uploading AI Hub audio to Kaggle, Colab, RunPod etc. may count as taking it abroad**, since servers are usually outside Korea. The policy does not define this and I found no official answer. Ask AI Hub in writing, or train only on a machine in Korea.
- A nationality condition applies to whoever applies; sharing the files with teammates who were not approved is not allowed by the policy text.
- An unofficial re-upload of KsponSpeech or AI Hub text on Hugging Face does not grant rights. Avoid.
- Whether a *model* trained on AI Hub data may be published is not clearly answered in what I read; third parties do publish such weights and tell users to check.
- For sections 1 and 3: 20-50 h of YODAS Korean + AMI + YODAS English, labelled by the recognizer's own full decode, is a clean, unrestricted start. Check a sample by ear: YouTube captions are noisy.
- Mixed-language training data can be made for free by gluing clips, as HiKE did. Real speakers mix inside a sentence, which glued data does not cover.

### Gaps
- FLEURS has no conversational speech. I found no open (non-AI Hub) Korean-English *conversational* speech translation set.
- CoVoST 2: from memory it has no Korean; not verified on an official page.
- Common Voice Korean size and current download conditions not checked. National Institute of Korean Language corpora not checked.
- Usage licence details inside each AI Hub download form were not visible without logging in.

## 5. Compute

### Takeaway
The section-1 models fit the laptop or free notebooks. A decoder fine-tune fits a rented 24 GB card for a few dollars. Government and academic programmes mostly exclude an individual undergraduate.

### Cited Findings
- **Colab free:** at most 12 hours per session, GPU access "heavily restricted", limits unpublished. The free student Pro plan was for US universities and is closed to new sign-ups — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- **Kaggle:** 12 h per GPU session; weekly quota shown only in the account, users commonly report about 30 h; T4/P100 class **[secondary]** — [GPUPerHour, checked 21 Sep 2026](https://gpuperhour.com/blog/free-cloud-gpus-and-credits). One summary says the P100 was retired on 15 Sep 2026; unconfirmed.
- **Modal:** $30 of compute per month on the free plan — [pricing](https://modal.com/pricing). Academic grants up to $10k, but **not for undergraduates** — [Modal academics](https://modal.com/academics)
- **Lightning:** T4 $.55/h, L4 $.79/h, interruptible up to 80% off, phone verification; the free monthly credit was unclear on the page — [pricing](https://lightning.ai/pricing)
- **RunPod:** A5000 (24 GB) $.27/h, RTX 3090 $.50, A40 $.59, L4 $.69, RTX 4090 $.89, A100 $2.09-2.19, H100 $2.89-4.39; page says no spot machines — [pricing](https://www.runpod.io/pricing)
- **Vast.ai:** RTX 3090 median about $.20/h and RTX 4090 about $.50/h in a November 2026 snapshot **[secondary]** — [Markaicode](https://markaicode.com/pricing/vast-ai-pricing/). Interruptible machines "50%+ cheaper" — [Vast.ai](https://vast.ai/pricing)
- **Hugging Face ZeroGPU:** 5 min/day free; for demos **[secondary]** — [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits). SageMaker Studio Lab is closed to new users **[secondary]** — [same](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- **Korean government (NIPA GPU programme 2026):** one project per professor's lab, minimum 2 servers (16 H200 or B200), applications 1 Apr - 30 Nov 2026, use until 31 Dec 2026 at the latest — [SNU notice](https://cse.snu.ac.kr/ko/community/notice/25036)
- Reported run sizes: 6 GB laptop GPU for about 44 turn-detector runs — [2612.17185](https://arxiv.org/pdf/2612.17185); one RTX 3090 for the truncation detector — [2406.10052](https://arxiv.org/html/2406.10052v1); one A100, about 1 epoch for code-switching — [HiKE](https://arxiv.org/html/2509.24613v4)

### Inferences

| Job | Where | Rough cost (my arithmetic from the prices above; hours are guesses) |
|---|---|---|
| Commit trigger, stability model | laptop CPU | $0; the decoding pass is the cost and competes with running experiments |
| Sentence-end detector (8M) | laptop GPU or Kaggle | $0 |
| Decoder LoRA, 20-50 h speech | A5000, 10-20 h | $3-6, plus storage |
| Full decoder training at R2T2 scale (1,500 h) | A100, days | about $50 per day; not justified before a small pilot |
| Reinforcement learning as published | 24 H100 x 20 h | about $1,400 at $2.89/h; no |

- The $5 project budget covers one small LoRA pilot at most, and only if no API money is needed.
- The 2026 NIPA window has closed; a 2027 round would need a professor as applicant. The 16-GPU minimum does not fit this project.
- A university lab GPU in Korea is the most valuable resource, because it also solves the AI Hub export question.

### Gaps
- No source gives measured GPU hours for a LoRA on Cohere Transcribe or Qwen3-ASR at 20-50 h of data. Run 100 steps and extrapolate before paying.
- Kaggle's official page did not render, so the quota is not confirmed from the source.
- Korean programmes other than NIPA (KISTI, university clusters, local government) were not checked.

## 6. Suggested order (inference)

### Takeaway
Measure the ceiling, then thresholds, then a tiny model, then a ready-made model, and only then fine-tune.

### Cited Findings
- The order follows the evidence that a threshold nearly equals a learned trigger — [2609.37611](https://arxiv.org/pdf/2609.37611), that detector gains may not transfer — [2612.17185](https://arxiv.org/pdf/2612.17185), and that ready stable-output weights exist — [2611.06043](https://arxiv.org/pdf/2611.06043).

### Inferences
1. Log all decodes with probabilities; compute the oracle delay. Stop here if the ceiling is small.
2. Offline: threshold on the top-1/top-2 margin and word age vs a small classifier, trained on public speech, judged once on held-out scenes.
3. Run Smart Turn v3 unchanged on those scenes: does it separate finished from unfinished sentences in Korean conversation?
4. Run R2T2 and Cohere Nano on the same scenes for Korean quality, delay and memory.
5. Only if 2-4 fall short: a small decoder-LoRA pilot with "text that never changes" targets, blended back toward the original weights and checked for forgetting.

### Gaps
- Steps 1-5 have not been tried on this exact combination in any source found.
