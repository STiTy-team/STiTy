# Simultaneous translation policies: when to commit, when to translate (to Dec 2026)

How to read this: "Cited Findings" are what sources state. "Inferences" are mine and untested. CU = delay without computing time, CA = delay with computing time. "XCOMET" and "COMET" scores from different papers are not comparable with each other or with ours. PDFs were read as extracted text; numbers that exist only in plots are listed as gaps.

**Shortlist (my ranking, for our system)**

| # | Idea | Attacks | Training | Extra GPU | Expected effect (inference) |
|---|---|---|---|---|---|
| 1 | Confirm words by WHERE they sit in the audio (the recognizer's own word-timing heads, or its cross-attention), not by three equal decodes | the ~1.4 s confirmation wait | none | about none | up to 0.5 s (confirm on 2nd decode) or 1.0 s (on 1st); accuracy unknown |
| 2 | Decode faster only while a finished sentence is waiting | same wait | none | compute only | 3 matches at 0.25-0.3 s steps saves ~0.6-0.75 s |
| 3 | Tolerant agreement: small differences do not reset the count | long-tail waits | none | none | cuts spikes, not the median |
| 4 | Append-only translation with forced target prefix and a logprob "write or wait" margin | delay of long sentences, multi-sentence lines | none | none (API) | first words out before the sentence ends |
| 5 | Interpreter-style prompt: cut into short sentences, keep source order | Korean<->English word order | none | none | lower delay; COMET may punish it |
| 6 | Vote over guessed sentence endings (TAF) | Korean verb-final wait | none | none; several API calls per step | research-grade, costs budget |
| 7 | OmniSTEval / LongYAAL as the second delay number | evaluation | none | none | comparable numbers, honest error bars |
| 8 | Stream-native recognizer or RL-trained speech LLM | everything | yes, or model swap | mostly > 6 GB | last resort |

## 1. What did IWSLT 2025 and 2026 systems do, and what won at low delay?

### Takeaway
2026's winner in every direction was NVIDIA NeMo: a recognizer trained for streaming plus a prompted LLM with plain longest-common-prefix agreement on the translation. In both years cascades were strong; attention-based commitment (AlignAtt) on offline models is the best-documented no-training route, but it did not win 2026.

### Cited Findings
**2026 setup**
- Unsegmented long audio, English->German/Chinese/Italian and Czech->English; low (~2 s) and high (~4 s) delay regimes set on the dev set by LongYAAL; XCOMET-XL is the primary quality metric — [Findings 2026](https://aclanthology.org/2026.iwslt-1.39.pdf). No Korean direction.
- NeMo "ranks first, demonstrating highly consistent performance"; it is on the quality-delay Pareto frontier in all pairs. Computing adds about 0.3 s on average between CU and CA — [Findings 2026](https://aclanthology.org/2026.iwslt-1.39.pdf)

Low-delay regime, English->German, ACL test set (Table 35, [Findings 2026](https://aclanthology.org/2026.iwslt-1.39.pdf)):

| System | How it commits | XCOMET-XL | LongYAAL CU [CA] s |
|---|---|---|---|
| NeMo | streaming-trained transducer + LLM, LCP on translation | 0.92 | 2.6 |
| CPII-HK | Qwen3-Omni, wait-k, multi-turn chat, no training | 0.87 | 2.9 |
| CUHKSZ | Qwen3-Omni-30B fine-tuned with a `<wait>` token | 0.86 | 2.0 |
| CUNI-Align | Qwen3-ASR + Gemma-4 E4B, AlignAtt on the LLM | 0.84 | 2.2 [2.4] |
| Pinch-AST | Qwen3-ASR + LoRA Qwen3.5-4B, character LCP | 0.81 | 2.4 |
| MLLP-VRAIN | Parakeet + Qwen 3.5, relaxed LCP | 0.80 | 2.6 |
| CUNI-Pocket | Canary 1B, AlignAtt, one model | 0.77 | 4.3 [4.7] |
| Baseline | | 0.76 | 2.6 [2.7] |

- **NeMo details.** The recognizer outputs a fixed central chunk plus a temporary transcript of the look-ahead audio; the temporary part goes to the LLM immediately and is replaced next step. The translation prefix kept is only what stayed unchanged across updates; everything is finalized at an end-of-utterance threshold (800 ms for Chinese, 1600 ms otherwise) — [NeMo paper](https://aclanthology.org/2026.iwslt-1.23.pdf)
- Swapping only the recognizer (same LLM, low delay, En->De): cache-aware streaming 7.89% WER / 89.70 COMET / 1.61 s; buffered offline Parakeet 8.59 / 90.69 / 1.83 s; streaming-trained unified model 6.51 / 91.36 / 1.85 s. With shorter look-ahead the buffered offline model collapsed to 17.52% WER while the unified one held 6.63% — [NeMo Table 1](https://aclanthology.org/2026.iwslt-1.23.pdf)
- LLM size, low delay En->De: Qwen3.5 4B 90.12, 9B 91.25, 27B 92.66 COMET — [NeMo Table 2](https://aclanthology.org/2026.iwslt-1.23.pdf)
- **MLLP-VRAIN**: "LACP" counts recognizer outputs as agreeing if they are within a small edit distance (threshold 2). "SLCP" also commits everything before a stable anchor word. On translation, SLCP cut delay by about 0.3-1 s but with "noticeable drops in XCOMET"; they submitted LACP for recognition and strict LCP for translation. fixed wait-k and hold-n were worse for recognition in preliminary tests — [MLLP paper](https://aclanthology.org/2026.iwslt-1.24.pdf)
- Same paper: a too-early full stop made the LLM stop emitting for the rest of the segment; allowing a rewrite of the last two tokens fixed it. Greedy decoding was kept because minimum-Bayes-risk decoding gave mixed results — [MLLP paper](https://aclanthology.org/2026.iwslt-1.24.pdf)
- **CUNI-Pocket**: AlignAtt on offline Canary-1B-v2 with forced decoder prefix. Needed a bug fix for cross-attention under beam search. Injecting both prefix and context "makes the model stall" — [CUNI Pocket](https://arxiv.org/html/2606.03948); code in [SimulStreaming, MIT](https://github.com/ufal/SimulStreaming)
- **Pinch-AST**: fine-tuned the translator on recognizer-like noise and on matched source/target prefixes, so it "learns to translate incomplete input into incomplete output"; +4.1/+5.7/+2.6 XCOMET over baseline on dev — [Pinch-AST](https://aclanthology.org/2026.iwslt-1.30.pdf)
- Extra context (paper PDFs) helped almost every submission — [Findings 2026](https://aclanthology.org/2026.iwslt-1.39.pdf)

**2025**
- Low delay: CMU (Qwen2.5-7B speech LLM, InfiniSST) led En->De (BLEU 22.63, 1.47 s [1.81 CA]) and En->Zh (43.26, 2.15 s [2.66]). OSU's cascade had slightly higher COMET in German (0.708 vs 0.697). High delay: CUNI's Whisper + AlignAtt -> EuroLLM + LocalAgreement led En->De with BLEU 35.25, COMET 0.790, 3.32 s — [Findings 2025](https://aclanthology.org/2025.iwslt-1.44.pdf)
- Human ratings (1-4) En->De: CUNI 3.72 at 3.32 s, UPV 3.63 at 2.90 s, CMU 3.39 at 1.47 s. In Czech->English a professional interpreter scored 3.51 at 4.16 s delay, CUNI 3.36 at 1.51 s — [Findings 2025, Tables 18-19](https://aclanthology.org/2025.iwslt-1.44.pdf)

### Inferences
- A ~3.8 s system with clearly better quality is not badly placed: human raters preferred the slower, better 2025 systems. (Caveat: talks, not two-way conversation, where delay hurts turn-taking.)
- The field's best low-delay quality comes from a recognizer trained to be stable on partial audio. Offline models with re-decoding lose most when look-ahead is short; our 3-match rule is paying for that.
- Domain matters: these are talks. No track tests café-style conversation or Korean.

### Gaps
- FBK did not appear as a simultaneous-track system in the 2026 submissions described; its 2026 contribution here is the DOA policy paper (section 2). NAIST appears in 2025, not in the 2026 system descriptions I read.
- NeMo submitted logs, so its CA delay is not reported.

## 2. Read/write policies: can attention or timing replace three repeated decodes?

### Takeaway
Yes in principle, and our recognizer already ships what is needed. The evidence is good for Whisper and Canary, absent for Cohere Transcribe and for Korean, and there is one serious documented failure mode (silence).

### Cited Findings
**AlignAtt and relatives**
- AlignAtt: stop writing at the first token whose strongest cross-attention falls on the last few audio frames. +2 BLEU and 0.5-0.8 s less delay than earlier policies on offline-trained models — [AlignAtt](https://arxiv.org/abs/2305.11408). EDAtt instead stops when attention mass on the last frames passes a threshold (as described in [Simul-Whisper](https://arxiv.org/pdf/2406.10052)).
- CUNI's tuned Whisper settings were 1.2-1.8 s chunks with a 25-35 frame margin — [CUNI 2025, Table 4](https://arxiv.org/pdf/2506.17077)
- **Simul-Whisper** (alignment heads + 240 ms margin + small word-truncation detector), 1 s chunks, large-v2 LibriSpeech test-clean WER: offline 3.79, LocalAgreement 7.91, proposed 3.89, without the detector 4.03. The detector is one linear layer trained on 100 h, on one RTX 3090 — [paper](https://arxiv.org/pdf/2406.10052), [code](https://github.com/backspacetg/simul_whisper)
- **Contested.** MFLA found LocalAgreement MORE accurate than wait-k: WER 7.06 vs 7.59/7.25/7.17 for wait-1/2/3, but slower: 1.65 s vs 0.93/1.17/1.41 s. It credits agreement with "implicit error correction". It also derives agreement delay as 1.5 x chunk + half a word, so it can only be cut by shortening the chunk (that model was fine-tuned) — [MFLA](https://arxiv.org/pdf/2506.03722)
- **Failure mode.** Prepending silence to FLEURS made AlignAtt fall from COMET 0.832 to 0.604 and fixed-wait from 0.820 to 0.509 on a speech LLM (En->Fr) — [Streaming ST with a SpeechLLM](https://arxiv.org/pdf/2605.14766)
- How far from the edge is safe: with Qwen3-ASR re-decoding the live tail, words at the very end had 17.1% reference error, 8.3% once 250 ms behind the edge, then flat — [AlignAtt4LLM, sec. 5.3](https://arxiv.org/pdf/2606.03967)

**What our recognizer exposes**
- Cohere Transcribe 2 has two small heads on the encoder that time words (80 ms CTC head and 10 ms boundary head), from the same encoder pass. It can also align a transcript you supply. Timing was evaluated only on English, French, Dutch. `generate` returns timing only with greedy or sampled decoding, not beams — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- In the config the CTC head reads encoder block 8 and the boundary head block 24, of 48; the decoder has 8 layers — [config.json](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/raw/main/config.json)
- The Transformers code has a separate `get_alignment_logits(encoder_outputs, input_features, ...)`, returns `cross_attentions`, and rejects `num_beams > 1` only inside `generate(..., return_alignment_logits=True)` — [source](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py)
- A 450M "Nano" sibling has the same heads: Korean CER 2.67 vs 2.28, English WER 3.95 vs 2.98 (FLEURS), but far-field WER 12.95 vs 8.13 and code-switching 14.91 vs 7.05 — [Nano card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

**Policies for LLM translators**
- **AlignAtt4LLM**: attention heads inside Gemma-4 E4B show which source word each target word depends on; write only if that word is already heard. Dev En->De 0.875 at 2.00 s [1.63 CA], against baseline 0.748 at 1.81 s; Chinese was not better than baseline. Needs a local LLM with access to attention; ran on one A40 — [paper](https://arxiv.org/pdf/2606.03967), [code, MIT](https://github.com/QuentinFuxa/AlignAtt4LLM)
- **DOA**: same idea for speech LLMs, training-free, averaging all heads and layers works; tested on Phi4-Multimodal and Qwen3-Omni on A40/L40S-class cards — [DOA](https://arxiv.org/abs/2605.31432)
- **Confidence margin** (Oct 2026): write only if the best non-stop token beats the stop token by a threshold. After prefix training it was the best control in multi-turn mode (En->De area-under-curve 66.4 vs 57.2 wait-k); on the UNtrained base model it was no better than wait-k (48.6 vs 49.7) — [Learning When to Commit](https://arxiv.org/pdf/2610.02612)
- **SSBD**: reuse the last draft as a speculative draft, with a mild bias to keep it: 1.3-1.7x faster, COMET 0.880 vs 0.882 at bias 0.2, erasure 1.72 -> 1.01. High bias (0.5) collapses to 0.742. Needs control of decoding — [SSBD](https://arxiv.org/pdf/2509.21740)

**Trained policies**
- HPO: reinforcement learning where the delay reward counts only if quality passes a bar; over +7 COMET at 1.5 s — [HPO](https://arxiv.org/abs/2604.21045), [code](https://github.com/owaski/HPO)
- CRESiST (NeurIPS 2026, Qwen2.5-Omni-7B, 400 ms steps): unsegmented ACL 60/60 En->De XCOMET-XXL 85.59 at 1.08 s vs 70.61 at 1.89 s for StreamAtt; authors note limited data and domain — [CRESiST](https://arxiv.org/abs/2611.06501)
- REINA: trains a policy from how much more the model would know with the full audio; up to 21% better trade-off, from 130k hours of data — [REINA](https://arxiv.org/abs/2508.04946). A follow-up reports such policies drift toward reading most of the audio before writing — [REINA-SAN/TAN](https://arxiv.org/abs/2604.09916)
- Microsoft reports that prefix-to-prefix training data alone, with no policy module, gives +1.54 COMETKiwi at +0.15 s on in-house conversational speech — [CSSEL-P2P](https://arxiv.org/abs/2607.13158)

### Inferences
**Idea 1: position-based confirmation (first to try).** Each tick, align the current hypothesis with the encoder states already computed. Confirm a word when (a) its end is at least M ms before the window edge, (b) the boundary head shows a closed word end, and (c) it matched in 1 or 2 decodes.
- *How it differs from what failed.* The rejected "2nd decode when confident" used token confidence, which can be high on a wrong cut-off word. This uses acoustic position. The rejected 0.35 s hold-back ADDED a margin on top of three matches; this would REPLACE matches with a margin.
- *Reason for doubt.* A sentence is already heard in full ~0.4 s after its last word, so its words are often past a 250 ms margin at the first decode. The remaining errors are then ones a margin cannot see, and three matches may really be buying error correction (MFLA's point). The word error rise in our 2nd-decode test fits that reading.
- *Cheap test first.* On saved audio, log per word: distance to the edge, boundary score, CTC score, cross-attention peak, and whether the 1st/2nd decode equalled the final text. If these features do not separate right from wrong words better than token confidence did, drop the idea without a live run.
- *Beam 2.* Call `get_alignment_logits` on the encoder output and align the beam winner separately. Check Korean timing by ear or on aligned data, since it was never evaluated.
- *Silence guard.* Only confirm words that align to VAD speech; test clips with long leading silence.

**Idea 2: adaptive tick.** Three matches at a 0.5 s step cost ~1.0 s after the first hearing by construction. Once a hypothesis ends in sentence punctuation, step at 0.25-0.3 s until confirmed. This differs from the rejected "agreement 2 with 1 s hop". Risk: closer decodes see nearly the same audio, so their agreement is weaker evidence. Depends on one decode taking well under 0.25 s on the laptop.

**Idea 3: tolerant agreement.** Compare after removing punctuation, case, spacing and (Korean) spacing variants, and let a one-character change in an EARLIER word not reset the count of later words. Check how many of the slow lines are caused by such resets before building it.

**Idea 4: Nano as an independent second listener.** Two different models agreeing once is stronger evidence than one model agreeing with itself. At 16-bit, 450M parameters are ~0.9 GB before overhead, which does not comfortably fit beside ~4.8 GB in 6 GB; CPU or a 4-bit build would be needed. Nano is much weaker in far-field and mixed-language speech.

**Not a fit now.** AlignAtt4LLM, DOA and SSBD need the translator's internals, so not an API model, and 6 GB is already used by the recognizer. HPO, CRESiST and REINA need training and larger GPUs.

### Gaps
- Found no published test of AlignAtt or timing-based commitment on Cohere Transcribe, nor of any such policy on Korean speech recognition.
- LACP vs strict LCP numbers for recognition are only in a plot.

## 3. Translating while the sentence is unfinished

### Takeaway
Three no-training options exist: forced-prefix append-only output, interpreter-style prompts, and voting over guessed endings. Evidence is nearly all English->X, so Korean->English, the hardest case because the verb comes last, is unproven.

### Cited Findings
- **Zero-shot prompting**: giving an off-the-shelf LLM the partial source, the partial translation and minimal background gives quality and delay competitive with some fine-tuned systems — [LLMs Are Zero-Shot Context-Aware Simultaneous Translators](https://arxiv.org/abs/2406.13476)
- **DeepSeek supports the mechanics**: `prefix: true` on the assistant message forces the answer to continue given text (beta endpoint), `logprobs` with up to 20 alternatives, 16 stop sequences, thinking can be disabled, cached tokens are reported — [API reference](https://api-docs.deepseek.com/api/create-chat-completion)
- **Interpreter actions**: letting the LLM cut sentences, drop fillers, summarize or use pronouns. Prompted Drop+Cut vs salami (minimal in-order chunks): En->Zh COMET 0.889 vs 0.871 and delay 2.12 vs 2.52 s; En->Ja 0.891 vs 0.885 and 2.61 vs 2.96 s; En->De 0.859 vs 0.853, delay equal. Clean text input on a small academic-talk set, not speech — [Redefining Machine SI, Table 2](https://arxiv.org/pdf/2601.11002)
- **TAF (anticipation)**: an LLM guesses several endings of the sentence, each is translated, and only the majority prefix is written. Up to +5 BLEU at a 3-word delay; longer context helps — [TAF](https://arxiv.org/abs/2410.22499), [code](https://github.com/owaski/TAF)
- **Monotonic references**: chunk-wise reordering to build training data covers English->Korean and predates LLMs — [Han et al.](https://arxiv.org/abs/2110.09646)
- **English->Korean streaming exists**: a trained speech LLM reached COMET comparable to its offline baseline at 1-2 s. Word-level alignment supervision was unreliable for this pair; phrase-level worked — [Streaming ST with a SpeechLLM](https://arxiv.org/pdf/2605.14766)
- **Punctuation with little look-ahead**: scoring "insert" vs "no insert" with a language model and 2 subword tokens of look-ahead gave macro F1 0.893 without fine-tuning, vs 0.566 for prompting — [Weighted Lookahead Scoring](https://arxiv.org/abs/2606.05179)
- **Predicting the end**: a specially trained recognizer estimated the end of an utterance up to 300 ms ahead — [Predictive ASR and EOU](https://arxiv.org/abs/2409.19990)
- **What fails**: re-translating partial input "can flicker or hallucinate" — [AlignAtt4LLM](https://arxiv.org/pdf/2606.03967)

### Inferences
**Idea A: append-only output inside a line.** For long sentences, send the confirmed source plus the already shown translation as a forced prefix, and append only what survives. Use the logprob margin (continue vs stop) as the gate. The untrained-model result above warns that this margin may be no better than a fixed wait, so compare the two. Drafting already exists; what is new is SHOWING text before the cut. Keep the full stop back until the source sentence is confirmed, because of the early-stop failure MLLP saw.

**Idea B: cut-and-keep-order prompt.** For lines over ~10-12 words or with several clauses, ask for short target sentences in source order. Korean connective endings (-고, -는데, -니까, -지만) are natural cut points, since the clause's own verb has been heard. This differs from cutting at 20 words: the cut is grammatical. It may also help the "several sentences in one line" weakness. Do not use Drop; filler removal already failed here and dropping content is unsafe.

**Idea C: direction-specific policy.** English->Korean can start with subject and topic but must hold the verb; Korean->English must usually wait for the verb. Expect append-only output to help English->Korean and multi-clause Korean, not short Korean sentences.

**Idea D: TAF by API.** 4-5 guesses and translations per step multiply calls; with ~$5 total, test offline on saved transcripts with a call cap. A cheaper version: ask in ONE call for the translation prefix that stays valid whatever comes next.

**Upper bound.** 56 of 81 lines already have their translation at the cut, so for ordinary short lines these ideas save little. The confirmation wait is the bigger target.

### Gaps
- No Korean->English LLM simultaneous benchmark found, and no test of clause-ending cuts with LLMs.
- Whether `prefix` and `logprobs` work together on the model we use is not documented; needs one cheap call.

## 4. Measuring delay and quality together

### Takeaway
Use LongYAAL through OmniSTEval alongside our own delay figure, report with and without computing time, and treat differences under ~0.3 s as noise unless repeated. COMET is biased against in-order translation.

### Cited Findings
- LongYAAL averages the delay of all output words on unsegmented audio except those written after the whole stream ends, after soft word-level re-alignment — [Better Late Than Never](https://arxiv.org/abs/2509.17349); [OmniSTEval, Apache-2.0](https://github.com/pe-trik/OmniSTEval)
- StreamLAAL (the 2024-25 metric) ranked long-form system pairs correctly only 82% of the time, blamed on its segmenter. LongYAAL, LongLAAL and LongDAL are best and within 1-2 points of each other. LongYAAL reaches 90% correct ranking at ~260 ms difference and near 100% at ~440 ms — [same paper](https://arxiv.org/pdf/2509.17349)
- On pre-cut clips up to 70% of words come out after the clip ends, so short-clip delay is misleading — [same paper](https://arxiv.org/pdf/2509.17349)
- Disagreement: MLLP argues averaging per sentence and counting from word starts distort LongYAAL (negative delays), and proposes a per-word average closer to what users feel — [MLLP](https://aclanthology.org/2026.iwslt-1.24.pdf)
- Dev-set delay did not hold on test sets: several 2026 systems were much slower there (NeMo En->Zh "low" 3.5 s dev, 4.2 s ACL, 9.5 s news) — [Findings 2026, Table 36](https://aclanthology.org/2026.iwslt-1.39.pdf)
- Quality can be gamed by alignment: gibberish such as "Yes, I understand" got near-perfect MetricX after mwerSegmenter forced a match — [HPO, Table 2](https://arxiv.org/pdf/2604.21045)
- COMET prefers offline word order. Simul-COMET (English-Japanese) is retrained to accept in-order translation and agrees better with interpreters — [paper](https://aclanthology.org/2026.findings-acl.2110.pdf), [code](https://github.com/kosuked/simul-comet)
- BLEU is unfair to humans: the professional interpreter scored 10.09 BLEU vs 21.94 for CUNI yet was rated higher — [Findings 2025, Table 18](https://aclanthology.org/2025.iwslt-1.44.pdf)

### Inferences
- Our 3.8-3.9 s and the ~2 s in papers are different quantities. Ours appears to run to finished lines; LongYAAL credits each word written early. Do not put them in one table until our logs go through OmniSTEval.
- For a system that shows whole lines, LongYAAL will reward append-only output (idea A) even when the END of the sentence is no earlier. Report both first-word and last-word delay.
- Judge ideas A and B with COMET plus a small human or LLM comparison, since COMET may show a false loss. Our repeat noise (~.01) is larger than many reported gains.
- Report the slow tail (90th percentile), not only the mean: agreement policies fail as spikes.

### Gaps
- No Korean version of Simul-COMET found.
- OmniSTEval's handling of Korean spacing was not checked.

## What did not work or is contested (summary)
- Relaxed agreement on the TRANSLATION side: faster, clear quality loss ([MLLP](https://aclanthology.org/2026.iwslt-1.24.pdf)).
- AlignAtt after long silence: collapses ([source](https://arxiv.org/pdf/2605.14766)).
- Agreement vs attention for accuracy: Simul-Whisper and MFLA point in opposite directions, with different baselines and one of them fine-tuned.
- Forced prefix plus context prompt in Canary: stalls ([CUNI Pocket](https://arxiv.org/html/2606.03948)).
- Offline recognizer with short look-ahead: large word error jump ([NeMo](https://aclanthology.org/2026.iwslt-1.23.pdf)).
- Confidence as a stop signal on untrained models: no better than fixed waiting ([source](https://arxiv.org/pdf/2610.02612)).
