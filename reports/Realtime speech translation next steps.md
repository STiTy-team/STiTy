# Shorten the wait, keep the words

**The best next step is a smarter rule for when a sentence counts as final, developed on saved decodes before any live run.** Quality is already ahead of the two shipped pipelines (word error .129 against .197 and .198). Delay is behind (3.8-3.9 s against about 3.0 s). The largest single piece of that delay is the roughly 1.4 s a sentence waits for confirmation after the recognizer has already heard all of it. Nothing found on the translation side is that large. Three routes attack the wait and need no training: ignore harmless differences when comparing decodes, add new kinds of evidence, and make each decode cheaper so decodes can come closer together. None of them is proven for Korean conversation or for this recognizer. No open end-to-end model found is a drop-in replacement on 6 GB, and cascades (separate recognizer and translator) still win or tie in independent tests. Two cheap side jobs are also worth doing now: check the recognizer's number format, which our own records flag as a possible accuracy loss, and build an evaluation that can see gains smaller than .03.

**How to read the labels.** *Vendor*: the maker's own claim. *Authors*: a paper's or project's own result, mostly preprints. *Independent*: measured by someone else. *Search excerpt*: the page was not opened. *Inference*: our reasoning, untested. *Ours*: from this repository's ledger and reports. Delay numbers from different sources use different definitions and cannot be compared.

**Result that arrived after this report was written.** Confirming a sentence end on its third matching hearing cut live delay from 3.79 to 3.38 s and looked clean on dev, but held-out word error was clearly worse (.2062 to .2080), so it was not merged (ledger 103). The baseline for path A is unchanged. It is the third early-cut rule to pass dev and fail held-out, so path A also needs dev recordings that show this kind of error. Where the text below calls this experiment pending, read this paragraph instead.

## Ranked ideas

Gains are upper limits from arithmetic unless a source is named. They do not add up. Stop conditions are proposals.

| # | Idea | Problem | Expected gain | Effort | Training? | Fits 6 GB? | Main risk | First cheap test, and when to stop |
|---|---|---|---|---|---|---|---|---|
| 1 | Replay tool: log every decode, score any confirmation rule on CPU | All of path A | None itself; makes the rest cheap. *Inference* | Low | No | Yes | Replay is exact only until a new rule changes the forced prefix | Reproduce the current rule's cuts exactly. Stop path A if a rule that only confirms never-changing text saves under 0.3 s |
| 2 | Check the recognizer's number format: BF16 or 4-bit instead of FP16 | Word error, memory | FP16 was .0033 WER worse than 4-bit in one run (*ours*). Cause unproven | Very low | No | Yes; 4-bit frees GB | The gap may not survive beam 2 and the 0.5 s step | Three dev runs: FP16, BF16, 4-bit. Stop if word error does not improve and speed drops |
| 3 | Ignore punctuation and capitals when matching decodes | Confirmation wait | Up to 0.5 s per avoided reset; share of lines unknown. *Inference* | Low | No | Yes | A wrong full stop cuts a line early | Replay: count waits caused only by marks. Stop if under 10% of lines |
| 4 | Confirm on several signals: word age, distance from the audio edge, first-to-second candidate margin, next word started | Confirmation wait | Up to 0.5 s on lines it accepts. *Inference* | Medium | A few numbers, CPU | Yes | Same word errors as the rejected second-hearing rule | Replay with one scene left out. Stop if no better than confidence alone |
| 5 | Cheaper decode, then shorter steps only while a finished sentence waits | Confirmation wait | Up to 0.5 s (0.25 s steps). *Inference* | Medium | No | Yes | Close decodes repeat the same mistake | Profile one decode. Stop if it cannot get under about 0.12 s |
| 6 | Local translator as outage fallback (Hy-MT2 or Hy-MT3, 1.8B) | Lines lost after 10 s offline | Keeps lines; costs about .02-.04 COMET (*ours*) | Low-medium | No | Only after #2 or on CPU | CPU speed: 5.0 s per line in our old setup | Cut the network for 30 s in a bench run. Stop if a line takes over 3 s |
| 7 | Better evaluation: key-fact questions, quality at a deadline, new sealed scenes | Small, noisy tests | Makes .02-.03 gains visible. *Inference* | Medium, human time | No | Yes | Writing questions takes care | Write questions for two dev scenes. Stop if known-good and known-bad outputs score alike |
| 8 | Speaker change as extra evidence, never as a hard cut | Joined lines, turn-change delay | Up to about 0.8 s, only at turn changes. *Inference* | Medium | No | Yes, CPU | No Korean scores | Score changes on dev scenes. Stop if precision is under 90% |
| 9 | A second, different recognizer as witness | Confirmation wait, invented words | Up to 0.5 s on lines where both agree. *Inference* | Medium | No | CPU, or after #2 | Weak on Korean conversation | Offline agreement at the second decode. Stop if under half of lines agree |
| 10 | Show unconfirmed text in grey | Felt delay | Removes the wait for early readers; metric unchanged. *Inference* | Medium | No | Yes | Flicker | **Owner's decision** (app change). Paper mock-up first |
| 11 | Check words against the recognizer's own sound-timing output | Invented words | Unknown | Low-medium | No | Yes | Weak evidence alone | Score known invented dev lines. Stop if no better than confidence |
| 12 | Names matched by sound; pass only 1-2 close hits | Proper names | Unknown for translation | Medium | No | Yes | False insertions | 20 names on dev. Stop on any harm to lines without names |
| 13 | "Rising intonation" tag for unclear Korean endings | Questions read as statements | Unknown | Low | No | Yes, CPU | Pitch is unreliable in noise | 30 hand-picked lines. Stop if the tag is wrong more than 1 in 5 |
| 14 | Speech output on CPU, with catch-up rules | No voice today | New feature | Medium | No | CPU | Device hears itself | **Owner's decision.** Time 60 lines while the recognizer runs |
| 15 | Swap test: Confucius4-R2T2, a recognizer trained never to revise | Whole confirmation wait | Large on delay, likely worse Korean | Medium | No | Alone, tight | Korean was not in its training | Dev scenes offline. Stop if Korean error is clearly above ours |
| 16 | Finetune our recognizer's text decoder to output only stable text | Same | Unknown for this model | High | Yes, rented GPU | No | Forgetting | Only if 3-5, 9 and 15 fail |

## Our own records already settle several popular ideas

The research notes were written from a short brief. The repository holds more, and it changes the ranking. Everything in this section is *ours* (`agent/ledger.jsonl`, `agent/HANDOFF.md`, `reports/index.md`).

**The ceiling is known.** Cutting a line the first time it is heard in full would move the northstar delay from 3.31 to 1.95 s. That is a floor, not a target, because first hearings are sometimes wrong. The number still missing is the safe ceiling: cut at the first decode after which the text never changes.

**Recognition is the main loss into English.** With perfect transcripts the same translator scores .845 on the long dev set; live it scores .798; with offline recognition .815. Prompt work on the translator cannot recover most of that gap.

**A possible accuracy bug is still open.** The recognizer's weights are published in BF16, a number format with a wider range than FP16. Our code still loads them in FP16. When this was noticed, FP16 was worse than the 4-bit version by .0033 word error (95% interval .0003 to .0085). The journal planned a BF16 run, and I found no record of one. The comparison also changed the quantization, so the format is a suspect, not a proven cause.

Several ideas in the notes were already tried here in some form:

| Idea in the notes | What we already know | What is still new |
|---|---|---|
| Give the translator its previous draft | About 1.0 s and 0.5 s faster on the long sets, but COMET fell on all four dev sets (-.007 to -.026) | A trained version only |
| Cut lines when the speaker changes | Faster and better language labels, but word error rose because the cut sliced the next speaker's first syllables | Using the change as evidence, not as a cut |
| Previous turn only for short lines | Tried on the local translator: no gain. A fragment rule is in the current pipeline | Little |
| Fix the speech level in the prompt | Already in; with the fragment rule, +.018 COMET held-out into Korean | Nothing |
| Cut and release at clauses | Exists as an optional profile: 0.47 and 0.22 s faster held-out, but it lost blind comparisons on long recordings (5 wins, 9 losses, 1 tie) | Better handling of short replies |
| Mix denoised audio back in | Error .240 against .243 for raw audio: no gain | Nothing worth doing |
| Smaller Nano recognizer as main model | Korean word error .04 to .09 higher than the 2B on dev items | A second-witness role only |
| Local 4B translators | None beat Hy-MT2 1.8B | Hy-MT3, released November 2026 |

## Path A: three ways to shorten the confirmation wait

Today three matching decodes, 0.5 s apart, confirm a word. That alone spans 1.0 s after the first correct hearing. In our code two decodes match only if their tokens are identical, so a changed comma or full stop resets the count.

**Tolerant matching is the smallest change.** In cohere-metal, a project streaming the small version of our recognizer, 1,427 of 1,985 late changes were punctuation or capitals, not words (*authors*) ([cohere-metal](https://github.com/BradleyFarquharson/cohere-metal#live-typing)). It settles a mark together with the word after it. The project sokuji compares text without case or punctuation and realigns after small rewrites such as "twenty five" to "25" ([sokuji code](https://github.com/kizuna-ai-lab/sokuji/blob/main/electron/engine/asr/commit.ts)); its licence is AGPL, so copy the idea, not the code. RealtimeSTT ignores one odd decode instead of resetting the count ([code](https://github.com/KoljaB/RealtimeSTT/blob/master/RealtimeSTT/core/realtime_text_stabilizer.py)). A line cut still needs a trustworthy sentence end, so words and marks need separate rules.

**Position in the audio is the best-documented alternative to repetition.** The method is called AlignAtt. It looks at which part of the audio the model attended to for each word, and holds only words too close to the edge. On meeting audio with a small Whisper model, the median wait was 1.03 s against 1.74 s for two matching decodes, at 25.9% against 27.2% word error (*preprint*, 48 minutes of audio) ([preprint](https://doi.org/10.20944/preprints202610.0572.v1)). It has worked on Canary, an encoder-decoder model built like ours, though results there were mixed at low delay ([Canary paper](https://aclanthology.org/2026.iwslt-1.22.pdf)). Our recognizer also has two small timing outputs that place words in the audio. They work only without beam search and were checked only on English, French and Dutch ([model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)). We already run them for trimming, so the plumbing exists.

There is a real reason for doubt. A sentence is first heard in full about 0.4 s after its last word. In one study, words more than 250 ms from the edge had already reached their normal error rate (*authors*) ([AlignAtt4LLM](https://arxiv.org/pdf/2606.03967)). So position will often say "safe" on the first hearing while the word is still wrong for other reasons. An earlier test here found a 0.35 s margin almost never fired under the old settings. Position should therefore be one signal among several, not the rule.

**A learned rule probably adds little over a good threshold.** A September 2026 paper decides word by word whether to commit or wait. It cut the median delay from 860 to 306 ms at the same 6.5% word error, on read English. A plain calibrated confidence threshold reached 312 ms (*authors, preprint*) ([Selective Lookahead](https://arxiv.org/pdf/2609.37611)). The most useful extra input was the margin between the best and second-best candidate. A 2012 study found that word age, meaning how long a word has survived, was the best single predictor of stability ([McGraw and Gruenstein](https://sls.csail.mit.edu/archives/root/publications/2012/McGraw2-Interspeech12.pdf)). What separates this from our rejected rule is the label ("would waiting fix it?"), the extra inputs, and the option to hold risky words *longer* than three hearings. That last part lets errors be bought back.

**Shorter steps work only if decodes get cheaper.** cohere-metal asks for 0.3 s of stable text and re-reads every 0.1 s, with almost no accuracy loss on clean read English (*authors*) ([cohere-metal](https://github.com/BradleyFarquharson/cohere-metal#live-typing)). Our screening used .48-.53 s of computing per second of audio at a 0.5 s step, so one step costs up to roughly 0.25 s (the figure covers the whole pipeline). Halving the step would fill the GPU. Our failed pause test also showed that two decodes of nearly the same audio agree on wrong words. Keep the three matches, require a minimum time span, and shorten the step only once a full sentence is waiting.

**A second witness is untested anywhere we looked.** Confirm on the second hearing only if a different model heard the same last words. Its mistakes should be less related than the same model's own confidence (*inference*). Candidates are in path C.

Sentence-end detectors are weaker help than their scores suggest. Namo has a Korean text model of about 135 MB and claims 97.3% accuracy (*vendor*) ([Namo](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Korean)). Smart Turn claims 96.85% on Korean (*vendor*) ([Daily](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/)), yet on real pauses an outside developer measured .58-.66, where .5 is a coin toss (*independent*, meetings and Japanese calls) ([sokuji note](https://github.com/kizuna-ai-lab/sokuji/blob/main/docs/superpowers/specs/2026-10-07-smart-turn-frontend-design.md)). These tools judge whether a sentence is *finished*, not whether its *words* are right, and word errors are what sank our second-hearing rule.

**Production systems make the same trade openly.** Speechmatics lets users set the limit: under 5% accuracy loss at 0.7-1.5 s, about 1% at 2 s, none at 4 s (*vendor*) ([Speechmatics](https://docs.speechmatics.com/speech-to-text/realtime/output)). Soniox combines pauses, intonation and context with a hard cap, 2 s by default (*vendor*) ([Soniox](https://docs.soniox.com/stt/rt/endpoint-detection)). A hard cap on waiting is worth copying for our slowest lines.

## Path B: free memory or decode faster

**Smaller weights look nearly free on published tests.** On 5,010 clips in seven European languages, the 2B model scored 4.98% word error at full precision, at 8-bit (2.15 GiB) and at a 5-bit setting (1.41 GiB), against 4.01 GiB for FP16 (*the converter's own test*) ([CrispASR card](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)). On 100 Korean clips, 8-bit scored 2.46% character error against 2.48% at full precision ([Korean card](https://huggingface.co/Jayl930/cohere-transcribe-2.0-transcribe2kr-GGUF)). In use, one person saw 3.1-3.2 GB at 8-bit ([issue 664](https://github.com/CrispStrobe/CrispASR/issues/664)); we use about 4.8 GB. **We do not need a new engine to start.** Our code already loads a 4-bit version, and in December it ran beside a local translator in about 2.7 GB together (*ours*).

**Speed is less certain.** On an RTX 3090 with the *small* model, custom code took 0.072 s per 20 s window with the forced prefix. From scratch it took 0.126 s, against 1.03 s in the standard Transformers library (*authors*) ([ctstream report](https://github.com/pepinu/cohere-transcribe-stream/blob/main/docs/REPORT.md)). There the text decoder, not the audio encoder, took most of the time. Our 2B encoder is much larger, so profile before choosing a fix. The options in order of effort:

1. Compiled decoding with a fixed-size cache, documented for this model ([Transformers docs](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2)).
2. Pass the previous text as a guess and let the model check it in one go. With greedy decoding (no beam search) the output is the same ([R2T2 paper](https://arxiv.org/abs/2611.06043)).
3. A quantized C++ engine such as [CrispASR](https://github.com/CrispStrobe/CrispASR). Whether it accepts our forced prefix is unverified, and the pipeline depends on that prefix.

Beam search is a conflict to settle on our own data. CrispASR found beam 4 worth only 0.04 points at 2.1-2.5 times the time. Our beam 2 test gained .0045 word error on the long dev set and fixed real names and homophones, but held-out gains were tiny. If dropping beam 2 pays for a shorter step, compare the two *as a pair*.

## Path C: other recognizers serve as witnesses, not replacements

| Model | Korean evidence | Use for us |
|---|---|---|
| Our Cohere 2B, offline | 2.28% character error on read speech (*vendor*) ([card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)) | Keep |
| Cohere Nano, 450M | 2.67% (*vendor*) ([card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)); clearly worse on our conversations | Witness. Its errors may be related, being the same family |
| Nemotron 3.5 streaming, 0.6B | 7.12-7.59% with language given (*vendor*) ([card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)); 19.1% on clean conversation (*competitor's test*) ([card](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b)) | Bilingual witness on CPU |
| Korean finetune of Nemotron | 10.2% clean conversation, 13.7% real noisy places (*authors*) ([card](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b)) | Better Korean witness; English unreported |
| Zipformer, 174M | 10.3% clean conversation (*competitor's test, same card*); 5-7% of real time on one CPU thread (*authors*) ([card](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m)) | Cheapest Korean-only witness |
| Confucius4-R2T2, about 2B | 6.77-7.52% live against 4.22% for its base offline (*authors*) ([paper](https://arxiv.org/pdf/2611.06043)) | Swap test only |

**R2T2 is the most interesting outside model.** It took an offline recognizer, froze the audio part, and taught the text part to say "Wait" whenever its own later output would change. On English and Chinese it loses only 0.6 points against hearing everything (5.76 against 5.15), at 160 ms steps. Korean was never trained, which explains the larger loss. It cannot sit beside our 2B model, and its weights carry NetEase's own [licence](https://raw.githubusercontent.com/netease-youdao/Confucius4-R2T2/refs/heads/master/MODEL_LICENSE).

**Read-speech scores do not predict conversation.** Voxtral Realtime had 5.77% on read Korean and 23.89% on clean conversation in the same test ([card](https://huggingface.co/TARARARAK/korean-noisy-streaming-asr-0.6b)). Judge every candidate on our dev scenes.

## Path D: translation has smaller gains left

56 of 81 lines already have their translation at the cut, and the other 25 wait about 0.5 s. That caps further prefetching at about 0.15 s per line on average (*inference*).

**An outage fallback is the clearest gap.** Hy-MT3-1.8B is a 1.35 GB file under Apache 2.0 ([files](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF)). Its maker scores it 70.6 against 83.7 for DeepSeek V4.1 Flash on one benchmark (*vendor*) ([report](https://arxiv.org/pdf/2611.27673)). No Korean-only score was found. We already have the older Hy-MT2 working and measured, so start there. Use it only when every provider fails, and mark those lines.

**Names deserve a gated test.** Apple cut name errors in speech recognition by up to 73.6% by passing the model only similar-sounding entries from a list (*authors*, voice assistant, not translation) ([Apple](https://arxiv.org/pdf/2409.15353)). Our full glossary in the prompt hurt. Sending at most two close hits leaves most prompts unchanged. COMET will not show the effect: English-to-Korean systems scored about .91-.92 COMET with only 33-48% of names right ([Team ACK](https://arxiv.org/pdf/2504.20451)).

**Korean questions partly live in the pitch.** Phrases with words like 누가 or 뭐 can be a statement or a question, separated only by intonation. On such cases, direct speech translation beat cascades by 12.9% ([EACL Findings 2024](https://arxiv.org/pdf/2402.00632)). A small pitch check at the line's end, passed on as a tag, is a cheap experiment. No source tests that fix.

**Extendable wording is a prompt-only idea.** DeepL says it predicts how a sentence may end and prefers wording that later words can extend (*vendor*) ([DeepL](https://www.deepl.com/ko/blog/translating-live-speech-with-deepl-voice)). For us it would apply to drafts only.

Three host-related cautions. Features documented by DeepSeek itself, such as forcing the start of a reply, may not exist at our OpenRouter hosts; support is unverified, and our prompt-level version already works. Do not move to GPT-OSS on fast chips for speed: human raters put it about 20 points below DeepSeek V4 *Pro* into Korean ([WMT26](https://aclanthology.org/2026.wmt-main.48.pdf)); our *Flash* model was not in that ranking. Logging the host and model version per run stays useful.

## Path E: hard audio and speakers

**Use speaker changes as a hint.** Our earlier test failed because it cut the audio about a second into the next speaker's turn. The new version never cuts audio. It tells the confirmation rule that the previous speaker has stopped, and it splits only between already confirmed words. FASTDIAR (Microsoft, MIT licence) runs on one CPU thread at 0.19 of real time with 0.96 s delay, but gives one speaker per moment, so it misses all overlap (*authors*) ([paper](https://arxiv.org/pdf/2610.02941)). NVIDIA's Nemotron 3 Diarization handles overlap and up to eight speakers from 0.32 s delay, but its card lists only NVIDIA GPUs and does not name Korean ([card](https://huggingface.co/nvidia/Nemotron-3-Diarization)). A language history per speaker is a natural add-on; in our simulation it raised correct language labels on noisy turns from 88.6% to 92.7%.

**Several sentences in one line.** SaT, a small text model, found Korean sentence ends with 100% precision and 87.5% recall on about 20 passages (*independent, tiny test*) ([sokuji benchmark](https://github.com/kizuna-ai-lab/sokuji/blob/main/docs/superpowers/notes/2026-09-14-asr-punctuation-benchmark.md)). Such models tend to see the end of any unfinished text as a sentence end, so use them only where later words are already visible.

**Invented words.** Confidence-type scores detect them poorly on Whisper (F1 23.6), while signals from inside the decoder reach about 62-66 (*authors*, one English set) ([paper](https://arxiv.org/html/2606.23060)). For us, a cheap first signal is whether the recognizer's own timing output supports the word. An alignment score alone was weak in the same paper, so combine it with confidence. Our model already stays silent on non-speech (0.00% output, *vendor*) ([card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)), so the remaining problem is unclear real speech.

**Short utterances.** The recognizer's card advises passing the language on clips under 4 s and merging short pieces ([card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)). We tested nearby versions: a confidence-based one failed held-out, and rehearing doubtful short first lines is in. The one untested piece is keeping a few seconds of earlier audio at the first decode after a silence reset.

**Overlap is the hardest case.** VoxLock, a small voice extractor, cut word error from 42.95% to 10.63% on windows chosen for crosstalk, but made clean phone audio worse (*single author, English, not reviewed*) ([VoxLock](https://arxiv.org/html/2610.40727)). It also counts the second speaker as noise, while we want both. Marking overlapped lines "unclear" is the honest fallback.

## Path F: speech output and user experience

*Everything here changes the server or app, so it needs the owner's decision. The paper mock-up and the offline timing test do not.*

**Showing provisional text attacks felt delay directly.** DeepL's interface sends final and tentative text separately ([DeepL API](https://developers.deepl.com/api-reference/voice/websocket-streaming.md)). In a subtitle study, viewers with advanced source-language skills answered .58 correctly with fast, changing text and .49 with slow, stable text; beginners showed no clear difference ([Javorský et al.](https://arxiv.org/html/2203.02458v2)). That fits Korean users who know some English. Google cut rewritten words from 2.1 to 0.1 per final word by hiding the last unstable words and favouring text already shown, at the same delay (*vendor*) ([Google](https://research.google/blog/stabilizing-live-speech-translation-in-google-translate/)). Use grey for provisional, solid for final, and never change solid text.

**Make waiting visible.** Gaps between turns in ordinary phone talk average under 200 ms (*search excerpt*) ([Levow](https://www.chi1997.chistatic.hosting.acm.org/program/pos_papers/sub-levow.html)), so people will read our silence as meaning. An instant "heard, translating" sign for both people is cheap. For doubtful lines, a tap-to-see back-translation looks better than a highlight: error highlights did not improve decisions in one study, while back-translation did (*search excerpt*) ([Ki et al.](https://arxiv.org/html/2505.24683v3)).

**Voice output means CPU.** Supertonic 3 supports Korean and runs on CPU, but its repository is archived ([GitHub](https://github.com/supertone-inc/supertonic)). One outside test took 0.96 s for a short text on four server cores (*independent*) ([benchmark](https://raw.githubusercontent.com/gauravvij/kokoro-tts-vs-supertonic-3-tts/main/results/benchmark_report.md)). MeloTTS-Korean is the backup ([card](https://huggingface.co/myshell-ai/MeloTTS-Korean)). No Korean laptop timing exists. Synthesizing the draft early and discarding it if the text changes could hide much of that time (*inference*).

Two problems must be designed in from day one. Voice falls behind: a leading system's lag passed 200 s by the end of ten-minute English-to-Japanese talks (*authors of an evaluation paper*) ([Xue et al.](https://aclanthology.org/2026.iwslt-1.3.pdf)). Palabra speeds speech up by 1.15-1.45 times as its queue grows, then drops the oldest audio (*vendor*) ([Palabra](https://platform.palabra.ai/docs/speech-to-speech/translation-settings-breakdown)). And the device hears itself: a Korean-English phone project reported zero echo loops after feeding silence to the recognizer during playback, with an exception for loud interruptions (*authors*) ([WIGVO](https://github.com/wigtn/wigvo)). Headphones avoid the problem.

## Path G: evaluation that can see small gains

**Our test is too small for the gains we chase.** With 81 lines, the smallest reliably visible COMET gain is about .025 to .05, depending on how much lines vary (*our calculation, assumed spread*). COMET also moves about .01 between repeats. Trying 20 useless changes at the usual 5% level gives a 64% chance of at least one false win.

**Add a measure closer to use.** In a study of over 1,750 real interactions, COMET's rank correlation with user-rated usability was .42; questions about key facts reached .63 ([OUVIA](https://arxiv.org/pdf/2606.06177)). Write three to five fixed questions per scene: who, when, how many, yes or no. Also count flipped negations, wrong numbers, wrong names and lost short replies. Do not let a DeepSeek model judge: V4 Pro tended to answer "yes" whatever was asked ([Haznitrama and Oh](https://arxiv.org/pdf/2609.19885)).

**Merge delay and quality.** Score what is on screen 1, 2, 3 and 4 s after the speaker stops. This one curve shows whether a delay cut matters. Keep LongYAAL, and add first-word delay, last-word delay and the slowest 10%. LongYAAL ranks systems correctly about 90% of the time at a 260 ms difference and nearly always at 440 ms ([paper](https://arxiv.org/pdf/2509.17349)). Our own repeats moved 0.4 s on one held-out direction, so repeat both sides.

**Protect held-out data.** The current set has been used twice for the second-hearing idea. Develop any new rule on dev data, write down the pass limit, and check held-out once. More scenes help more than more lines per scene. Useful public sets are [HiKE](https://huggingface.co/datasets/thetaone-ai/HiKE) (2.2 h of mixed Korean-English, recognition only) and [eot-bench](https://huggingface.co/datasets/livekit/eot-bench-data) (377 Korean turns).

An outside reference line is possible: Gemini's live translation lists Korean and has a free tier ([pricing](https://aistudio.google.com/docs/pricing)). This sends audio out and free-tier data may be used by Google, so it breaks the "audio stays local" rule and **needs the owner's decision**, even for benchmark clips.

## Path H: small trained parts first, finetuning last

**A commit classifier costs nothing.** Labels come free from the recognizer's own later decodes, so train on public speech and keep our scenes for judging. [YODAS](https://huggingface.co/datasets/espnet/yodas) (Korean, CC BY label, noisy captions), [Zeroth-Korean](https://www.openslr.org/40/) and [AMI](https://huggingface.co/datasets/edinburghcstr/ami) (English meetings) need no special permission. A sentence-end detector has been trained on a single 6 GB GPU, but its benchmark gain vanished on independent calls (*authors, preprint*) ([paper](https://arxiv.org/pdf/2612.17185)).

**If finetuning ever happens, copy the R2T2 idea.** Decode each clip at every cut, take the text that never changes as the target, and train only the text decoder. It needs no human transcripts. R2T2 used 1,500 hours; a pilot with 20-50 hours on a rented 24 GB card would cost roughly $3-6 at [current prices](https://www.runpod.io/pricing) (*inference; hours are guesses*), which is most of the whole budget. No published finetuning result for our recognizer was found. A known training bug in the older Cohere model in Transformers is a trap to check ([issue 46894](https://github.com/huggingface/transformers/issues/46894)).

**Forgetting is real.** Finetuning Whisper on natural mixed Korean-English cut mixed-speech error from 31.3 to 9.0, but raised Korean-only error from 3.4 to 6.0 ([HiKE paper](https://arxiv.org/html/2509.24613v4)).

**AI Hub has the best Korean data, with strings attached.** It lists 14,013 h of [mixed Korean-English speech](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71260). Dataset pages say only Korean nationals may apply, and [the policy](https://aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105) requires a separate agreement to take data abroad. Uploading it to a foreign cloud GPU may count as that, so ask first. A university GPU in Korea would avoid the question.

## Path I: bolder directions, and what is worth writing up

**Nobody appears to have published these.** The searches found no:

- position-based or multi-signal confirmation on Cohere Transcribe, or on any Korean recognizer;
- cross-model agreement used as a confirmation rule;
- measurement of how far replaying saved decodes drifts from a live run when confirmed text is fed back;
- open Korean-English *spontaneous conversation* set with audio and translations;
- tested limit for acceptable delay in face-to-face translated talk;
- handling of very short replies such as "네" by any vendor.

Absence from our searches is not proof, but it points to three realistic student contributions.

1. **A confirmation study.** Compare repetition, time span, position, margin and a second witness on the same Korean-English conversations, with one word-error budget. A negative result is still useful, and our ledger of rejected ideas is rare material.
2. **A small conversation test set.** Record 10-12 scenes of 3-5 minutes with consenting speakers, one microphone and human translations. It would also refill our sealed held-out data.
3. **Quality at a deadline** as a shared measure of speed and accuracy.

**More speculative ideas**, all *inference* unless linked:

- *Error budget.* Confirm safe lines early and hold lines with numbers, negation or names longer. Mistakes there cost most.
- *Direction-specific rules.* Korean puts the verb and negation last, English does not, so the two directions may deserve different waiting rules.
- *A rough early ear.* The recognizer's sound-timing output reads layer 8 of 48 ([config](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/raw/main/config.json)). A sixth of the encoder could run often, only to notice that a new word has started.
- *Two lengths per translation.* A full line for the screen and a short one for the voice, used only when the voice falls behind.
- *Ask the speaker.* When a line is unclear, offer a ready-made "Did you mean...?".
- *Guess the ending, never show it.* A published method translates several guessed endings and keeps the common part ([TAF](https://arxiv.org/abs/2410.22499)). It gains quality at low delay but 28% of reviewed cases showed new inventions ([full text](https://arxiv.org/html/2410.22499v2)). Use guesses only to prepare a request.

## What to skip, and where sources disagree

| Skip | Why |
|---|---|
| Replacing the cascade with an end-to-end model | The one open Korean-English live model is about 14 GB and starts speaking after 4.4-4.7 s in its own paper ([card](https://huggingface.co/tencent/LIVoice-Simul-4B), [paper](https://arxiv.org/html/2612.26159)). Cascades "remain the most reliable overall" (*independent*) ([TACL 2026](https://arxiv.org/pdf/2512.16378)) |
| Reinforcement learning for timing | Published runs used 8 to 24 data-centre GPUs ([HPO](https://arxiv.org/pdf/2604.21045), [CRESiST](https://arxiv.org/pdf/2611.06501)) |
| Attention-based rules inside the translator | They need model internals, which an API does not expose ([AlignAtt4LLM](https://arxiv.org/pdf/2606.03967)) |
| Relaxed matching on *translations* | About 0.3-1 s faster with noticeable quality loss ([MLLP](https://aclanthology.org/2026.iwslt-1.24.pdf)); our denser drafting changed meanings too |
| A separate text-correction step | Without audio it broke 13-32% of transcripts that were already right ([paper](https://arxiv.org/abs/2610.30385)) |
| Voice cloning | Needs GPU memory we lack, and consent |
| A third confidence limit for the second-hearing rule | Held-out data is used up for it |

| Disagreement | Our reading |
|---|---|
| Repetition against attention: Simul-Whisper found attention far more accurate at 1 s steps ([paper](https://arxiv.org/pdf/2406.10052)); MFLA found repetition more accurate than fixed waiting, but slower ([paper](https://arxiv.org/pdf/2506.03722)) | Different baselines, and MFLA's model was finetuned. Three matches may really buy error correction, so test on our data |
| Attention rules after long silence: quality collapsed from .832 to .604 in one speech model ([paper](https://arxiv.org/pdf/2605.14766)) | Only confirm words that fall on detected speech |
| Voice detector in front of our recognizer: word error rose from 4.98 to 5.23% ([CrispASR](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)) | European clips, offline. We use silence to end turns, so do not remove it, but check what audio it withholds |
| Is 3.8 s bad? Google's Meet team calls 2-3 s a sweet spot (*vendor*) ([Google](https://blog.google/products-and-platforms/products/workspace/google-meet-langauge-translation-ai/)); interpreters started after a median of 4.0 s in one Chinese-English study ([paper](https://arxiv.org/pdf/2611.28566)) | Within human range for talks. Conversation is less forgiving, and no study gives a limit |
| Same model, same Korean test: Nemotron scored 7.12% and 14.2% at the same setting ([NVIDIA](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), [KoASR](https://huggingface.co/minpeter/koasr-stream-0.6b)) | Scoring rules differ. Never mix tables |

## Suggested order of work

| Step | What | Needs | Decision at the end |
|---|---|---|---|
| 0 | Read the pending third-hearing result and fix the new baseline | Nothing new | Recompute how much wait is left |
| 1 | Extend `agent/wait_lab.py` into a replay tool. Log per decode: tokens, top-two scores, word times, step time | One logging pass over dev audio | Safe ceiling under 0.3 s: stop path A and go to steps 4-6 |
| 2 | Replay on CPU: tolerant matching, then time span, position, margin and age, each against confidence alone | CPU | Keep at most two rules with at most four tuned numbers |
| 3 | Recognizer format test: FP16, BF16, 4-bit; time encoder and decoder separately | GPU, dev only, $0 | Pick the format. Shorter steps only if a decode can reach about 0.12 s |
| 4 | Live dev run of the surviving rule, repeated on both sides, then **one** held-out check with the limit written first | GPU, small API cost | Merge or drop for good |
| 5 | Local translator for outages, using the freed memory | GPU | Merge if a 30 s outage loses no line |
| 6 | Key-fact questions, deadline curve, first new recorded scenes | People's time; can start today | New sealed test set |
| 7 | Second witness, speaker-change evidence, invented-word check, names | CPU, then GPU | One at a time, by the same rules |
| 8 | Owner decides on grey text and voice output | Owner | Then design path F |
| 9 | R2T2 swap test; only then a finetuning pilot | GPU, maybe rented | Last resort |

**Replay has one known limit.** Confirmed text is fed back into the next decode, so a rule that confirms earlier would have changed what came after. Use replay to throw out bad rules and rank the rest, never to claim a final gain.

## Conclusion

The common thread is evidence, not speed. Repeating the same model on nearly the same audio is a weak witness, which is why asking it more often or trusting its confidence kept costing words. The promising ideas each bring something the third hearing does not: where the sound sits, what a different ear heard, whether someone else has started talking. If none of them separates right words from wrong ones better than confidence does, the 1.4 s is the honest price of this recognizer, and showing provisional text becomes the better answer.

That outcome would also be worth reporting. The field tests on read speech and lectures, almost never on two people talking in Korean and English across one microphone.

*Evidence limits. Most sources were read through page summaries, so re-check a number on its page before formal citation. For this report I tried to re-open five pages. Three confirmed the figures used here: the CrispASR card, the ctstream report and the Cohere model card. The Selective Lookahead abstract confirmed 306 against 860 ms and that a simple threshold works, but not the 312 ms figure, which comes from the notes' full-text reading. The AlignAtt meeting-audio preprint could not be re-opened (the site blocked the request). No outside model was run, and nothing here has been tested on our audio unless marked "ours".*
