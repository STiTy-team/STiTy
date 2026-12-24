# The listener's side of live speech translation: speech output, experience, interpreter practice, evaluation (December 2026)

Marks: **[F]** = read in the paper text, model card or page itself. **[S]** = seen only in a search summary or abstract; check before quoting. Everything under "Inferences" is this researcher's reasoning, not a source's claim. No model was run or downloaded.

## 1. Streaming speech synthesis for Korean and English

### Takeaway
With ~1.2 GB of GPU memory left, the realistic first choice is a small CPU model with Korean: Supertonic 3 (fast, but its project is now archived), with MeloTTS-Korean as the fallback. Several popular low-delay options have no Korean (Kokoro, Pocket TTS, Chatterbox Turbo). No source gives a Korean first-audio time on a laptop CPU; that must be measured.

### Cited Findings

| Model | Korean | Size / hardware | Speed as reported | Voice keeping | Licence |
|---|---|---|---|---|---|
| Supertonic 3 | yes, Korean CER 3.26 (v2: 3.65) | ~99M, ONNX, CPU | see below | no official open cloning pipeline | code MIT, weights OpenRAIL-M |
| MeloTTS-Korean | yes | CPU | card claims CPU real time [S] | fixed voices [S] | MIT |
| Qwen3-TTS 0.6B / 1.7B | yes, one native Korean voice (Sohee) | GPU | 97 ms first packet (vendor) | Base models clone | Apache-2.0 [S] |
| Fun-CosyVoice3 0.5B | yes [S] | GPU | ~150 ms (vendor) [S] | yes; speed by instruction [S] | mostly given as Apache-2.0; one guide says MIT [S] |
| VoxCPM2 | yes [S] | ~8 GB VRAM [S] | RTF ~0.30 on RTX 4090 [S] | yes | Apache-2.0 [S] |
| Chatterbox Multilingual | yes, 23 languages [S] | ~500M [S] | none found | yes; output watermarked [S] | MIT [S] |
| Chatterbox Turbo | **no**, English only [S] | 350M | vendor: 75 ms and "sub 200 ms" conflict [S] | yes | MIT [S] |
| Kokoro-82M | **no** | CPU possible | RTF ~0.64 on 4 server cores | no | not checked |
| Kyutai Pocket TTS | **no**: six European languages [S] | 100M, CPU | ~200 ms first chunk, ~6x real time on M4 [S] | yes [S] | code MIT [S]; weights not confirmed |
| VoXtream2 | **no** Korean results; trained on English | 462M, RTX 3090 | 74 ms first packet | yes | not stated on the page read |

- Supertonic 3 (released 2026-04-29): 31 languages, Korean CER 3.26, code MIT, weights OpenRAIL-M. The repository is archived: "Development and support have ended". No official open cloning pipeline [F] — [GitHub](https://github.com/supertone-inc/supertonic)
- Its Python package exposes `speed` from 0.7 to 2.0 (default 1.05) and a step count [F] — [PyPI](https://pypi.org/project/supertonic/)
- One third-party test on 4 Xeon cores: Supertonic 3 at 5 steps took 0.50 s for a tiny text and 0.96 s for a short one (mean RTF 0.24, predicted quality 4.32). At 2 steps it was about twice as fast but quality collapsed to 1.53. Kokoro ONNX took 0.76 s and 2.29 s [F] — [benchmark report](https://raw.githubusercontent.com/gauravvij/kokoro-tts-vs-supertonic-3-tts/main/results/benchmark_report.md)
- Kokoro's voice list has nine languages or variants, Korean not among them [F] — [VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/raw/main/VOICES.md)
- Pocket TTS languages: English, French, German, Portuguese, Italian, Spanish [S] — [GitHub](https://github.com/kyutai-labs/pocket-tts); ~200 ms first chunk [S] — [model card](https://huggingface.co/kyutai/pocket-tts)
- Qwen3-TTS: all released models list Korean; content-consistency WER for Korean 1.741 (0.6B-Base), but 3.053 for 0.6B-CustomVoice. The README shows no streaming example in the Python package, and says vLLM-Omni has offline inference only for now [F] — [README](https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/HEAD/README.md); licence and 97 ms / 101 ms [S] — [report](https://arxiv.org/html/2601.15621)
- A community port of Qwen3-TTS reports ~1.25 s mean time to first byte on full CPU [S] — [LunaVox](https://lux-luna.github.io/LunaVox/en/benchmark/windows_performance/)
- CosyVoice 3: bidirectional streaming, ~150 ms, speed and emotion instructions [S] — [GitHub](https://github.com/qwenaudio/cosyvoice)
- VoxCPM2: ~8 GB VRAM, RTF 0.30 on an RTX 4090 [S] — [model card](https://huggingface.co/openbmb/VoxCPM2)
- Chatterbox: Multilingual includes Korean, Turbo is English only [S] — [GitHub copy](https://github.com/AcamTech/chatterbox), [Turbo card](https://huggingface.co/ResembleAI/chatterbox-turbo)
- MeloTTS-Korean [S] — [model card](https://huggingface.co/myshell-ai/MeloTTS-Korean) (licence tag `mit` read directly [F])
- Desktop CPU comparison by a vendor that sells a competing engine (Ryzen 7 5700X): its own Orca 106 ms, Pocket-TTS 1,713 ms, Piper 1,720 ms, Supertonic 2 2,612 ms, Kokoro 3,658 ms, Chatterbox Turbo 48,281 ms. The clock starts at the language model's **first output token** [F] — [Picovoice](https://picovoice.ai/docs/benchmark/tts/)

### Inferences
- The Picovoice numbers look bad for sentence-input engines partly because the clock also covers waiting for enough text. They do not contradict Pocket TTS's own ~200 ms.
- Qwen3-TTS, CosyVoice 3, VoxCPM2 and Chatterbox Multilingual are unlikely to fit beside a recognizer using ~4.8 of 6 GB. On this laptop, TTS means CPU.
- For short conversational lines, a fast non-streaming model is nearly as good as a streaming one: if a line synthesizes in 0.3-1 s, first audio is that time. Splitting the line at the first clause gives earlier audio still.
- **Speculative synthesis**: synthesize the draft translation while the sentence is still unconfirmed, and discard the audio if the text changes. It costs only CPU time and could hide the entire TTS delay for lines whose translation is ready at the cut (56 of 81).
- Voice keeping is a poor early investment here: it needs a GPU model, raises consent questions, and one microphone gives mixed reference audio. Two clearly different stock voices capture part of the benefit (section 3).

### Gaps
- No Korean first-audio time on a laptop CPU for any model. Plan: 30 Korean and 30 English lines, median and 90th percentile, **with the recognizer running at the same time**.
- Piper's Korean support was not established. Orpheus was not researched. Kokoro, Pocket TTS and VoXtream2 weight licences were not confirmed.
- CosyVoice, VoxCPM2 and Chatterbox figures come from search summaries, some of copies rather than the original repositories.

## 2. Keeping up with the speaker

### Takeaway
Once output is spoken, delay is governed by how *long* the translation takes to say, not only when it starts. The strongest evidence: leading systems pile up delay on long speech when the target is longer than the source. Shorter translations and mild speed-up are the two levers; speaking early and repairing aloud has almost no listener evidence.

### Cited Findings
- **Delay accumulates.** On ~10-minute talks, Seed LiveInterpret 2.0 reached 7.9 s (En-De) and 9.4 s (En-Ja), against ~5.5-5.9 s on ~45 s clips. For En-Ja, where the target is longer than the source, the lag at the end exceeded 200 s; for En-Zh, where it is shorter, it stayed small [F] — [Xue et al., IWSLT 2026](https://aclanthology.org/2026.iwslt-1.3.pdf), [code](https://github.com/SakaiXue6666/Speech-to-Speech-Latency)
- **Speaking slightly faster helps.** Scaling durations to 0.95 or 0.90 offsets delay; combined with a fake "next word" so synthesis can start, latency fell 0.2-0.5 s without losing translation quality [F] — [Liu et al. 2021](https://arxiv.org/pdf/2110.08214)
- VoXtream2 changes speaking rate mid-utterance. Reliable up to about 5-6 syllables/s; English training only [F] — [paper](https://arxiv.org/html/2603.13518)
- **Global slowing misleads listeners.** People judged globally slowed speech clearer although it *increased* comprehension errors; targeted timing changes helped without being noticed [F, abstract] — [Tuttösí et al. 2026](https://arxiv.org/pdf/2603.30032)
- For fast synthetic speech, plain linear compression was more intelligible and better liked than a nonlinear version [S] — [Edinburgh 2014](https://www.cstr.ed.ac.uk/downloads/publications/2014/salb_IS14.pdf). A later study cites earlier work with the opposite preference [S] — [2019](https://www.arxiv.org/pdf/1901.07239). Contested.
- **Length variants.** A model that outputs short / normal / long translations and picks by predicted duration gained 0.34 (Spanish) and 0.65 (Korean) opinion points on synchrony, at comparable BLEU. This was video dubbing, not live conversation [F, abstract] — [Interspeech 2025](https://arxiv.org/pdf/2506.00740)
- **Omission.** Prompting an LLM to drop less important words gives shorter output with acceptable meaning by an entailment check, but standard quality metrics penalize it and standard delay metrics miss the gain. The authors propose Target-Duration Latency [F] — [Makinae et al. 2025](https://aclanthology.org/2025.findings-ijcnlp.138.pdf)
- **Interpreter actions in the prompt.** Cut sentence, drop, partly summarize, use pronouns. Drop+cut against plain chunking, delay and COMET: En-Zh 2.12 / 2.52 s and .889 / .871; En-Ja 2.61 / 2.96 s and .891 / .885; En-De no delay change (1.180 / 1.182 s) and .859 / .853 [F] — [Zhang et al. 2026](https://arxiv.org/pdf/2601.11002)
- **Pauses.** NaturalFlow cut long-form silence share from .17 to .13 and .26 to .21 at similar quality, but on short clips ASR-BLEU fell from 30.25 to 25.30 [F] — [paper](https://arxiv.org/pdf/2606.13121)
- **Adjustable delay.** DIAL-S2ST adds a delay dial to an end-to-end French-English model with 10 hours of source speech; its abstract and tables cover French to English only [F] — [paper](https://arxiv.org/pdf/2610.32214)
- **Google's production design** uses ~2 s of lookahead plus inference time and says earlier cascades had 4-5 s. The fixed lookahead does not yet adapt to languages with very different word order; the launch pairs are all European [F] — [Google Research](https://research.google/blog/real-time-speech-to-speech-translation/)
- **Early output with later correction.** Opportunistic decoding emits extra words and corrects them, with a revision rate under 8% for Chinese to English, and proposes a delay measure that counts revisions [F] — [Zheng et al. 2020](https://arxiv.org/pdf/2005.00675)
- **Anticipation by LLM (TAF).** Samples 10 continuations of the source, translates each, and emits what the majority agrees on. At least 6 BLEU better at ~2 words of delay, but 1,067 ms per step against 72 ms with a small MT model; 28% of reviewed instances showed new hallucinations. No Korean source tested [F] — [NAACL 2025](https://arxiv.org/html/2410.22499v2)
- **Fillers.** 54 students, delays 1.5 / 4 / 6.5 s: a spoken filler with gesture improved perceived response time at 4 and 6.5 s, an icon with sound did not, and neither improved engagement or competence ratings. Virtual agents, not translation [F] — [CUI 2025](https://arxiv.org/html/2507.22352v1). Earlier work found agents using fillers seemed less intelligent [S] — [cited here](https://arxiv.org/pdf/2508.11781)
- **Hearing itself.** Google's Textual Echo Cancellation removes the device's own speech using the TTS *text* [S] — [paper](https://arxiv.org/pdf/2008.06006). Practical advice is to use the platform's built-in echo canceller first, as aggressive suppression also removes the user [S] — [Deepgram](https://developers.deepgram.com/guides/deep-dives/audio-preprocessing-barge-in)

### Inferences (ideas, roughly by value for effort)
1. **Backlog-driven playback.** Track seconds of unspoken audio. Under ~1 s play at 1.0x; at 1-3 s play at ~1.1x; above 3 s ~1.2x and use the short translation. Thresholds are guesses to tune, not from a source.
2. **Two lengths in one request.** Ask the translator for a full version (screen) and a short one (speech). Costs a few output tokens and needs no training. It also tests omission without touching the on-screen score.
3. **Text early, voice late.** Show drafts on screen; speak only confirmed text. This avoids spoken repair altogether.
4. **Merge or drop when behind.** Skip speaking bare acknowledgements ("네", "yeah") when a backlog exists, still showing them.
5. **Spoken repair only for serious errors** (negation, number, name), as a short "correction:" line. No listener study found, so treat it as an experiment.
6. **Half-duplex as the fallback on a loudspeaker**: with one microphone the system can hear its own voice. Headphones avoid this; otherwise compare each recognized line with recently spoken TTS text and drop matches.
7. Fillers fit poorly: in translation a filler could be mistaken for something the speaker said.
8. TAF as published is a bad match for a small budget, since each step multiplies translation calls.

### Gaps
- No study found that measures listener comprehension against TTS speed (1.1x / 1.25x) for translated Korean or English.
- No study found of listeners hearing a machine retract something already spoken.

## 3. What professional interpreters do

### Takeaway
Interpreters run about 3 s behind from English into Korean, so a 3-4 s machine is near human delay for the hard direction. They cope by chunking, omitting and compressing, and long lag hurts their quality too. The transferable rules are about length and clause boundaries; guessing the Korean verb is risky even for trained people.

### Cited Findings
- English to Korean: mean ear-voice span ~3 s, from 814 sentences by eight professional interpreters; sentence length, speaking rate and pauses affect it. When the span grows, interpreters speed up their delivery [S] — [Lee 2002, Meta](https://www.erudit.org/en/revue/meta/2002/v47/n4/008039ar.pdf)
- Broadcast interpreting into Korean: long lag left following sentences without full coverage, and relatively short source sentences were omitted [S] — [Lee 2011, Meta](https://releve.erudit.org/fr/revues/meta/2011-v56-n1-meta1522519/1003514ar.pdf)
- Omission as a time-saving strategy in Korean-English and English-Korean, four interpreters at a real conference: some omissions "seemed to violate the principle of faithfulness" yet helped manage time and made output more relevant. The abstract gives no frequencies by direction [F, abstract] — [Lee 2013](https://journal.kci.go.kr/kats/archive/articleView?artiId=ART001752910)
- Korean predicates close the sentence and must be anticipated; 22 graduate students tended to predict only the auxiliary verb and then wait [S] — [Ko 2024](https://www.jbe-platform.com/content/journals/10.54754/incontext.v4i1.77)
- English-Japanese: more experienced interpreters had higher quality and better control of delay, and large delay degraded quality. Three interpreters analysed [F, abstract] — [NAIST-SIC](https://www.jstage.jst.go.jp/article/jnlp/31/3/31_868/_article)
- For distant pairs, interpreters translate chunk by chunk in source order; there is a written guideline and test set for English to Japanese [S] — [Word order study](https://ar5iv.labs.arxiv.org/html/2406.08940), [LLM-made corpus](https://arxiv.org/html/2404.12299v1)
- A Korean-English study concluded that different segmentation methods should be used depending on the source language [F] — [Koo et al. 2020](https://aclweb.org/anthology/2020.paclic-1.16.pdf)
- Russian-English corpus: direction was significantly tied to strategy only for chunking and omission [S] — [Dayter 2020](https://doi.org/10.7202%2F1077405ar)
- Self-repair is not always a fault; it can be a way to manage time and clarify [S] — [student interpreters study](https://ojs.nbu.bg/index.php/ESNBU/article/view/1132)

### Inferences: rules worth testing
| Interpreter habit | Machine version |
|---|---|
| Cut at clause joints | Korean: release a draft at connective endings (-고, -는데, -지만, -니까, -면) once the clause is confirmed. English: at "and / but / so / because" plus a new subject |
| Open neutrally | Start with the topic or time phrase, which seldom changes, before the verb is known |
| Shorten when behind | Short variant only when a backlog exists |
| Use pronouns for repeats | Allow it in the *spoken* variant, not on screen |
| Never guess polarity | Do not speak before the Korean ending that carries negation, tense or question |
| Different rules by direction | Separate commit rules for Korean and English sources |

- Clause release differs from the rejected "cut at 20 words": the trigger is grammatical, not a count. The risk is worse translation of dangling clauses, so test it on screen drafts first.
- Do not copy interpreters' habit of losing short sentences: short utterances are already a weak spot, and in conversation they often carry the answer.

### Gaps
- Érudit blocked automated reading, so the Lee papers are cited from search summaries.
- No Korean-to-English ear-voice span figure was found, and no numbers for how often anticipation fails.

## 4. User studies: delay, provisional text, confidence, layout, turn-taking

### Takeaway
Users call lag and overlap the biggest problem, yet no study gives a firm "acceptable delay" for translated conversation. Provisional text helps people who partly know the source language and does not clearly help others. Error highlights are the weakest form of confidence display.

### Cited Findings
- **Lag and overlap.** 47 listeners of translated meetings: 70.2% raised timing and overlap as breaking the flow. Listening with spatial audio gave an estimated 75.8% correct against 59.5% for ordinary two-ear mono. The abstract says comprehension "doubled", but it is the *odds* that doubled. The original voice was lowered 18 dB and some still found it loud. Similar voices for two speakers hurt attribution. Authors advise lowering the original, an original/translation slider, and contrasting, consistent voices. Scripted, simulated translation [F] — [Geleta et al. 2025](https://arxiv.org/pdf/2511.09525)
- **Provisional text.** German to Czech subtitles: people with advanced German answered .58 correctly with fast, changing text against .49 with slow, stable text (p<.01). For no or beginner German the difference was not significant (.34/.30, .33/.31). Layout results were tentative: two lines were more comfortable to watch, five were rated slightly better [F] — [Javorský et al. 2022](https://arxiv.org/html/2203.02458v2)
- **Flicker.** 123 participants: a vision-based flicker measure tracked viewers' experience, and stabilizing captions reduced distraction and fatigue. Same-language English captions [S] — [Google, CHI 2023](https://research.google/blog/modeling-and-improving-text-stability-in-live-captions/)
- Re-translating the whole prefix matches streaming models even with very few revisions allowed [S] — [Arivazhagan et al. 2020](https://arxiv.org/pdf/2004.03643)
- Vendor claim: 28 linguists, 5 platforms, "caption churn" 37.6% lower than Teams and 54.7% lower than Zoom. Weighting and sample sizes are not stated; treat as marketing [F] — [DeepL](https://www.deepl.com/en/blog/deepl-voice-slator-caption-churn)
- **Confidence display.** Four kinds of feedback for people who cannot read the target: explanations, back-translation and question-answer tables improved decisions; **error highlights did not**. Explicit feedback also raised over-reliance [S, abstract] — [Ki et al. 2025](https://arxiv.org/html/2505.24683v3)
- Physicians: quality scores improved reliance, but back-translation caught more clinically harmful errors [S] — [Mehandru et al.](https://ar5iv.labs.arxiv.org/html/2310.16924)
- **Ordinary conversation is fast.** Gaps between telephone turns average under 200 ms, with 95% under 1 s [S] — [Levow, CHI 1997 workshop](https://www.chi1997.chistatic.hosting.acm.org/program/pos_papers/sub-levow.html). Added delay makes people read silence as meaning and talk over each other [S] — [video-call study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7819463)
- **Usability is low overall.** Over 1,750 English-to-Portuguese one-to-one interactions, only about half rated usable, with gaps by accent (66% usable for US White speakers, 43% for Hindi speakers) [F] — [OUVIA 2026](https://arxiv.org/pdf/2606.06177)
- A conceptual paper names an "accuracy illusion": systems score well but fail in interaction through timing, hedging and repair. It reports no new data [F] — [Fantinuoli 2026](https://arxiv.org/html/2606.16009)
- Earbud reviews report noticeable delay disrupting conversation [S] — [Android Central](https://www.androidcentral.com/apps-software/ai/airpods-pro-3-vs-google-pixel-buds-pro-2-best-for-live-translate)

### Inferences
- **Make waiting legible.** Natural turn gaps are far below any translation delay, so silence will be misread. Show "heard, translating" at once, on *both* people's view, so the speaker knows to hold the turn.
- **Show the recognized source immediately.** People who partly know the source gain most from early text, which fits many Korean users of English. Offer "fast" and "steady" display modes instead of one compromise.
- **Two-tone text.** Grey for provisional, solid for confirmed, never changing solid text; keep the unchanged prefix fixed and hide the last word or two of a draft.
- **Replace or supplement the "unclear" mark** with a tap to see a back-translation, or a ready-made "Did you mean ...?" question to the speaker. This follows from the highlight finding, though that study used written text.
- **Spatial placement** needs headphones and speaker labels. Without reliable speaker labels, place original left and translation right, which is an untested variant.
- **Measure perceived and computed delay separately**: first useful text, final text, end of speech.

### Gaps
- No tested threshold for acceptable delay in face-to-face translated conversation, and none for Korean speakers.
- No study found on provisional *translated* text in two-way conversation; the evidence is lectures and videos.

## 5. Evaluation

### Takeaway
COMET is fine for spotting large differences and wrong for certifying small ones, misses tone and pragmatic failure in Korean, and penalizes useful shortening. On ~80 lines a .01 gain cannot be shown. The best additions are a question-answer check of key facts, a small blind human comparison, and strict test-set discipline.

### Cited Findings: how far to trust metrics
- **Simultaneous translation.** COMET correlated .80 with live human ratings on averaged document ratings (English-German, 5 systems), falling to .73 over all ratings. A translated reference works better than an interpreter's transcript; the authors warn about test-set size [F] — [Macháček et al. 2023](https://arxiv.org/pdf/2211.08633)
- **Chat.** Reference-based COMET-22 correlated best and gained nothing from context; reference-free COMET improved with it in out-of-English settings; few errors per sentence make systems hard to separate [S] — [chat study](https://arxiv.org/pdf/2403.08314.pdf)
- **Real use.** Rank correlation with user-rated usability: COMET .42, XCOMET-XL .49, human translation score .56, **questions about key facts .63**. The question score there relied on people. A COMET of ~.82 matched "usable" in that study [F] — [OUVIA](https://arxiv.org/pdf/2606.06177)
- **Korean conversation.** On film dialogue covering Korean, Arabic, Bengali and Indonesian, translations with perfect LLM-metric scores failed a checklist of meaning, purpose and social fit as often as the average one (16.6-17.5%). One holistic LLM question passed 94.4%, so splitting into criteria mattered. Human agreement was low (kappa .21) [F] — [Haznitrama & Oh 2026](https://arxiv.org/pdf/2609.19885)
- **The judge matters.** In that paper **DeepSeek V4 Pro tended to answer yes whatever was asked and was ruled out as a judge** (60.1-point polarity drop against 5.5 for Gemini 3.1 Pro), despite 77.2% agreement with people [F] — [same](https://arxiv.org/pdf/2609.19885)
- **Whole-document scoring in Korean.** 18,420 expert English-Korean ratings and 14 metrics scored coherent documents and scrambled mixtures of systems the same, though raters could identify the coherent one 87.3% of the time when asked [F] — [Kim et al. 2026](https://arxiv.org/pdf/2609.05949)
- **New domains.** On an unseen chemistry domain, metric agreement was .78-.83 (abstract; the body says .78-.87) against .96 between people [F] — [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1145.pdf)
- **COMET traps.** Empty lines score .335-.392; fully wrong-language output scores .536-.807, *above* random sentences in the right language (.435-.472). The same system moved from .796 to .837 between software versions. FP16 matches FP32; 8-bit is unreliable. Advice: set empty and wrong-language lines to 0 and report version and checkpoint [F] — [Zouhar et al. 2024](https://arxiv.org/html/2408.15366v1)
- **Question-based metrics.** AskQE beat other reference-free metrics on natural errors [S] — [AskQE](https://arxiv.org/pdf/2504.11582). TREQA reports instability from small numerical differences and badly formed questions [S] — [TREQA](https://arxiv.org/pdf/2504.07583)

### Cited Findings: live, speech-to-speech and statistics
- **Continuous rating** (press 0-3 while watching) can replace questionnaires only for raters with about B2 or better in the source language [F] — [Javorský et al. 2022](https://arxiv.org/html/2203.02458v2)
- **Speech output**: transcribe and time-align the output, match sentences with SEGALE (90.9% segmentation accuracy against 79.1% for SoftSegmenter), then compute delay and quality per sentence. Recognition errors on synthetic Japanese (~27% CER) distorted scores [F] — [Xue et al. 2026](https://aclanthology.org/2026.iwslt-1.3.pdf)
- IWSLT 2026 systems report LongYAAL with and without computing time [S] — [example](https://arxiv.org/pdf/2606.03967)
- **Power.** A typical 2,000-sentence MT test set has only ~75% power to detect 1 BLEU point; small tests also exaggerate the gains they do find [F] — [Card et al. 2020](https://arxiv.org/pdf/2010.06595)
- **Reused test sets.** Once decisions depend on held-out scores, the holdout guarantee is gone. Thresholdout answers from the training score unless the two differ noticeably, adding noise [S] — [Dwork et al.](https://arxiv.org/pdf/1506.02629), [Google summary](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/)

### Inferences: what small sets can show
This researcher's calculation: paired test, two-sided 5%, 80% power, lines treated as independent. The spread (standard deviation) of per-line differences is assumed; compute the real one from existing runs.

| Assumed spread | Lines for a .01 gain | .02 | .03 | .05 | Smallest gain visible with 81 lines |
|---|---|---|---|---|---|
| .08 | 502 | 126 | 56 | 20 | .025 |
| .12 | 1,130 | 283 | 126 | 45 | .037 |
| .16 | 2,009 | 502 | 223 | 80 | .050 |

- Lines inside a scene are related, so real requirements are higher.
- With 6 scenes, an exact sign-flip test over scenes cannot go below p = .031, and only if all six agree. With 10 scenes the floor is .002. **More scenes beat more lines per scene.**
- Trying 10 useless changes at the 5% level gives a 40% chance of at least one false win; 20 gives 64%.

### Inferences: proposed evaluation kit
1. **Key-fact questions.** Write 3-5 questions per scene once (who, when, how many, yes/no, what was agreed). A model answers from the translation alone; compare with fixed answers. Unlike COMET, it does not punish shortening. Include answers that should be "no" or "not stated" to expose a yes-biased judge.
2. **Error counts that matter**: flipped negation, wrong number, wrong name, lost short reply, wrong speech level. Counts per 100 lines are easy to explain.
3. **Blind side-by-side** by 3-5 bilingual students on ~50 lines where the two systems *differ*, audio available, order random. Analyse with a sign test.
4. **Quality at a deadline**: score what is on screen 1, 2, 3 and 4 s after the speaker finishes. This merges quality and delay in one curve and shows whether a delay cut matters.
5. **Repeat and average.** COMET moves ~.01 between repeats, so run each arm at least 3 times and pair by line. Cache translations when testing anything other than the translator.
6. **Resample scenes, then lines** for confidence intervals, and report the interval instead of a winner.
7. **Three-tier data**: tune on dev freely; look at a check set only for candidates that pass a pre-written rule, and log every look; keep a sealed set for one final run. Existing held-out data already used for decisions should be renamed "check".
8. **Declare a margin** for simplifications ("no worse than .02"), so removing a component can count as success.
9. **Do not use a DeepSeek model as judge of DeepSeek translations**: yes-bias was measured in V4 Pro (not in the Flash version used here), and self-preference is a known risk.
10. **Small live test**: 6-8 pairs, a task with a checkable result (book a table, agree on a time), two system versions in swapped order. Record success, time, requests to repeat, and overlaps. Good for finding problems, too small for proof.

### Cited Findings: open data
| Set | What | Licence | Fit |
|---|---|---|---|
| FLEURS | read sentences, parallel, Korean included [S] | CC-BY 4.0 — [card](https://huggingface.co/datasets/google/fleurs) | not conversation; good public anchor |
| kosp2e | Korean speech to English text, mostly read | varies by part; KSS and Covid-ED academic only; audio on request [S] — [GitHub](https://github.com/warnikchow/kosp2e) | weak for conversation |
| EnKoST-C | English TED talks to Korean, 559 h | free on a Korean government hub; terms not checked [S] — [DOAJ](https://doaj.org/article/933eb24927594c4eb7d328e86e0ea1bf) | long monologue |
| HiKE | 1,121 Korean-English mixed utterances, ~2.2 h | Apache-2.0 [S] — [card](https://huggingface.co/datasets/thetaone-ai/HiKE/tree/main), [paper](https://arxiv.org/html/2509.24613v3) | recognition only, but tests mixed speech |
| CS-FLEURS | mixed-language speech and translation | CC-BY-NC 4.0 [F, tag] — [paper](https://arxiv.org/pdf/2509.14161) | Korean coverage not confirmed |
| Checklist benchmark | 6,000 film-dialogue scenarios, Korean included, text only [F] | OpenSubtitles source is ODC-By 1.0 — [paper](https://arxiv.org/pdf/2609.19885) | tests the translator's tone; release location not checked |
| BSD | 955 Japanese-English business dialogues, text | CC BY-NC-SA [S] — [GitHub](https://www.github.com/tsuruoka-lab/BSD) | nearest verb-final dialogue substitute |

### Inferences: data
- No openly licensed Korean-English *spontaneous conversation* set with audio and translations was found. Building a small one is itself a contribution: 10-12 new scenes of 3-5 minutes, two consenting speakers, one microphone, human translations, never used for tuning.
- HiKE is a cheap probe for the known confusion between languages within one window.

### Gaps
- MetricX on Korean conversation: no study found.
- AI Hub usage and export terms were not confirmed; read each dataset's page before use. One third-party page says redistribution is not permitted [S] — [example](https://huggingface.co/datasets/SailAjou/S2ST-ko-hibiki)
- A 2026 study compares listener comprehension of human and AI interpreting (Matsushita), but its results could not be retrieved.
