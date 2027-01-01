# STiTy improvement plan

Jan 1, 2027 · @Hyoungjoo Jin

**The biggest gains left are in what the listener receives: spoken lines that get skipped, wrong languages and wrong numbers.** With voice on, 39 of 299 lines (13%) meant for a Korean listener were never spoken. The other direction has not been counted. Recognition errors cost about 0.030 COMET on the v3 set, against 0.017 for streaming.

**Your three ideas are ranked with everything else.** The growing memory comes eighth. Commits without SEG data come fourteenth on average, but they are the best tool for long, fast speech. Inference work pays mainly by freeing memory. The **Your three ideas** tab works them out.

This is research and thought experiments only; nothing was run. Every expected effect is **my estimate** unless it links to a source. About 1,220 ideas with verdicts, low return ones included, are under **Every idea**.

## First, make gains visible (about 8 days)

Today’s development sets cannot see a COMET change smaller than about .024, so most remaining improvements would look like noise. These four come before any change to the pipeline.

| Step | What it buys | Days |
| --- | --- | --- |
| Repair references, starting with the 17 bad ones among the 80 worst lines | Removes up to about .008 COMET of false error | 1–2 |
| About 40 regression clips, one per row of the failures tab | A fixed failure cannot come back unnoticed | 1.5 |

Add a day to measure the real echo level on a laptop and two phones, and a day to sort by cause: the 26 wrong-language segments, the 23 wrong-speaker lines and the 28% of noisy loss nobody has explained yet.

### On today, but never measured

Some parts are live without a quality run of their own. Measure each with the cache, about 1.5 days in all, or switch it off.

- **Speaker-tagged memory** (seq 157) is on in the cloud, hybrid and alpha profiles. It has unit tests only.
- **Quiet leveling** (seq 149) is on in the alpha profile.
- **Today’s speaker and alpha merges** (seq 196–197) were judged live on one 26.7 s clip.

## The ranking

The number in front of each change is its name on every tab. The order is the rank.

| Rank | Change | Type | Failures it targets | Expected effect | Days | Score |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **2** Spoken-line lane: a short spoken version while a line queues, plus a queue planner | Add, edit | Voice backlog, X2–X5 | 39 skipped lines → about 10–20 | 9 | 1.10 |
| 2 | **3** Word-level language labels: split the text, never the audio | Edit | T2, X4 | 26 wrong segments → about 13–17 | 4 | 0.83 |
| 3 | **1** Number check by rule: compare quantities in source and translation before release | Add | X1 numbers, part of T5 | About 1–4 serious errors removed per 300 lines | 3 | 0.75 |
| 4 | **4** Microphone-path check: is the phone or browser already denoising? | Edit | T1, T4 in noise | Unknown until looked at; large if it is on | 1 | 0.70 |
| 5 | **7** “Move the phone closer” hint: switch on what is built | Edit | T4, T1 in noise | Avoids the worst sessions | 0.75 | 0.46 |
| 6 | **8** Echo: switch on the built check, then a gentle canceller and ducking | Edit, add | Echo, T3 during playback | At equal loudness, 17 → about 7 of 40 lines lost | 4.5 | 0.45 |
| 7 | **5** Speaker labels: re-measure today’s merge, then finish it | Edit | Wrong voice, wrong colour | 142 of 165 lines right before today; aim for at least 8 more | 1.5 | 0.44 |
| 8 | **6** Growing memory of names and terms | Add | T1 names, X1 “who is who” | 0.4–0.55 WER points on ns; one spelling per name | 6.5 | 0.43 |
| 9 | **9** Audio-support score, then finish M48 with it | Add, edit | T3, T4 | Noisy chaos 0.6–1.3 points; table microphone 1.1–2.4 points | 7 | 0.34 |
| 10 | **10** Second, different recognizer on the CPU: offline test first | Add | T1, T3, T5 | 0–1.8 points on ns, 0.8–1.5 on noisy chaos, if the test passes | 1.5 + 6 | 0.30 |
| 11 | **17** Scene phrase sets the system opens by itself | Add | X6, X3 | 10–25% of the local translator’s term errors | 3.5 | 0.28 |
| 12 | **11** Korean subject cue, with who asked whom | Add | X2 | 40–60% of wrong-person errors; their number is not counted yet | 3 | 0.28 |
| 13 | **18** Pick up results by event; fixed CPU cores per model | Edit | Delay, rare slow starts | 30–40 ms on every release | 1.5 | 0.27 |
| 14 | **15** Release when the meaning has settled: your SEG idea without SEG data | Edit | Delay on long speech, X4 | 0.1–0.3 s on average in the local and hybrid profiles; 0.5–1.5 s on the slowest tenth of long speech in all profiles | 7 | 0.22 |
| 15 | **12** Noise self-distillation of the recognizer | Add | T1, T4 | 1.5–2 points on noisy chaos | 10 + rented GPU | 0.17 |
| 16 | **20** Hybrid profile’s fallback translator on the CPU | Edit | Full GPU memory, late lines | Frees about 2 GB; late lines about 0.6 s sooner | 2 | 0.15 |
| 17 | **14** Gates for the overlap separation merged today | Edit | Overlap | Fewer duplicates and wrong labels; 0.4–1.6 points at the table | 3 | 0.14 |
| 18 | **22** 30B translator in ordinary memory, for finished lines | Add | X3, X6 | Unknown in Korean; test decides | 4 | 0.12 |
| 19 | **21** Decode when a word ends, not every 0.5 s | Edit | Delay | 0.08–0.15 s of hearing delay | 4 | 0.12 |
| 20 | **19** Reuse the last draft as a guess in Hy-MT2 | Edit | Delay, local profile | 50–90 ms per local draft, same output | 2 | 0.09 |
| 21 | **13** Re-listen from where the second speaker starts | Add | Overlap | 0.2–0.7 points at the table | 2 | 0.07 |
| 22 | **16** Settled-meaning score from a small sentence model | Add | Delay in any language, cloud included | 0.06–0.10 s | 4 | 0.07 |

The gains overlap, so don’t add them up. The codes (T1, X1 and so on) are the failure groups from the digest. Each change has its delay, compute, risk, failure condition and cheapest test on the **Detail by stage** tab.

## Where the changes land

![Diagram: The top three changes act on labels, translation and voice, not on the recognizer (the live pipeline · where each ranked change lands)](images/chart-3bb3964fbe6ea417.png)

+ Shaded: stages that hold the top three, which are changes 2, 3 and 1. Numbers are the changes’ names.
+ Microphone · phone or browser audio processing
+ 4 Hidden denoising
+ Voice and overlap detection · Silero, pyannote, TIGER separation
+ 13 Re-listen in overlap
+ Recognizer · Cohere Transcribe 2.0, every 0.5 s
+ 10 Second recognizer
+ 12 Noise training
+ 6 Growing memory
+ 18 Faster pickup
+ 21 Decode at word ends
+ Language and speaker labels · CAM++ and the language slot (shaded)
+ 3 Word-level languages
+ Translator and release rule · DeepSeek V4.1 Flash or Hy-MT2 (shaded)
+ 11 Korean subject cue
+ 17 Scene phrase sets · 19, 20, 22 Local models
+ 15 Release when settled
+ 16 Settled-meaning score
+ Voice queue and voice · Supertonic-3, optional cloning (shaded)
+ 2 Spoken-line lane
+ Loudspeaker · echo returns to the microphone
+ 8 Echo check, canceller, ducking
+ Microphone → Voice and overlap detection
+ Voice and overlap detection → Recognizer
+ Recognizer → Language and speaker labels
+ Language and speaker labels → Translator and release rule
+ Translator and release rule → Voice queue and voice
+ Voice queue and voice → Loudspeaker
+ Loudspeaker ⇢ Microphone
+ Microphone — 4 Hidden denoising: 7 Move-closer hint
+ Voice and overlap detection — 13 Re-listen in overlap: 14 Separation gates
+ Recognizer — 10 Second recognizer: 9 Audio-support score
+ Language and speaker labels — 3 Word-level languages: 5 Speaker labels
+ Translator and release rule — 1 Number check: 1 Number check
+ Voice queue and voice — 2 Spoken-line lane: short spoken form, trim, stretch, skip last
+ Loudspeaker — 8 Echo check, canceller, ducking: closes the dashed loop back to the microphone

## How the score works

**Score = value × confidence ÷ √days.**

- **Value** is the number of lines per 100 that go from lost or wrong to right, weighted by how often that situation happens.
- **Not every line counts the same.** A wrong number counts three times. A wrong language label, or a line shown but never spoken, counts half. A wrong voice counts 0.3. A delay cut of 100 ms counts as 0.7 lines.
- **Confidence** (0.25–0.7) is how likely the effect is to appear on STiTy and not only in a paper.
- **√days and not days,** because dividing by days would put every half-day check above every real fix.

All these weights are my guesses about use, so I scored six situations. Changes 1 and 3 are in the top five in every one. Change 2 leads whenever voice is always on.

| Change | Value | Confidence | Usual mix | Table phone, loudspeaker | Quiet, earphones | Captions only | Voice in half the sessions | Local profile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 Spoken-line lane | 5.5 | .60 | 1.10 | 1.10 | 1.10 | 0.20 | 0.65 | 1.10 |
| 3 Word-level language labels | 3.0 | .55 | 0.83 | 0.83 | 0.83 | 0.83 | 0.83 | 0.83 |
| 1 Number check | 2.0 | .65 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 |
| 4 Microphone-path check | 2.0 | .35 | 0.70 | 0.96 | 0.35 | 0.70 | 0.70 | 0.70 |
| 7 Move-closer hint | 0.8 | .50 | 0.46 | 0.64 | 0.23 | 0.46 | 0.46 | 0.46 |
| 8 Echo | 1.9 | .50 | 0.45 | 0.90 | 0 | 0 | 0.11 | 0.45 |
| 5 Speaker labels | 1.2 | .45 | 0.44 | 0.44 | 0.44 | 0.22 | 0.33 | 0.44 |
| 6 Growing memory | 2.6 | .42 | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 |
| 9 Audio-support score and M48 | 2.0 | .45 | 0.34 | 0.50 | 0.16 | 0.34 | 0.34 | 0.34 |
| 10 Second recognizer | 2.7 | .30 | 0.30 | 0.18 | 0.43 | 0.30 | 0.30 | 0.30 |
| 17 Scene phrase sets | 1.05 | .50 | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 | 0.75 |
| 11 Korean subject cue | 1.2 | .40 | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 |
| 18 Event pickup, CPU cores | 0.59 | .55 | 0.27 | 0.27 | 0.27 | 0.18 | 0.22 | 0.27 |
| 15 Release when settled | 1.7 | .35 | 0.22 | 0.22 | 0.22 | 0.22 | 0.22 | 0.32 |
| 12 Noise self-distillation | 1.5 | .35 | 0.17 | 0.27 | 0.05 | 0.17 | 0.17 | 0.17 |
| 20 Fallback translator on CPU | 0.35 | .60 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 |
| 14 Gated separation | 0.7 | .35 | 0.14 | 0.28 | 0.04 | 0.14 | 0.14 | 0.14 |
| 22 30B translator in RAM | 1.0 | .25 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 | 0.30 |
| 21 Decode at word ends | 0.77 | .30 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 |
| 19 Reuse last draft | 0.18 | .70 | 0.09 | 0.09 | 0.09 | 0.09 | 0.09 | 0.23 |
| 13 Re-listen, second speaker | 0.3 | .35 | 0.07 | 0.15 | 0.02 | 0.07 | 0.07 | 0.07 |
| 16 Settled-meaning score | 0.56 | .25 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 |

Usual mix means 40% quiet, 40% noisy and 20% table microphone, half of the sessions on a loudspeaker, 30% using the local translator, and **voice on in every session**. The server’s voice is off by default, so if most people only read captions, go by that column.

## What to remove

Run one overnight leave-one-out test over these settings once the translation cache exists. The burden of proof is on the part: no measurable benefit on its own target means it goes.

| Remove or test removing | Why |
| --- | --- |
| cut\_at\_unmarked\_ends (seq 88) | Five cuts in total, all right, but no held-out gain shown |
| rehear\_confidence (seq 99) | Logged as harmless, which means no gain, and it spends decodes |
| mask\_k 2 (seq 37) | A word can pass up to five brakes that were added one by one. Together they hold about 0.44 s. Change 15 would replace this one |
| The third matching decode (seq 92), last | Test it last and alone: a related loosening in seq 43 cost over 1 point of word error |
| Release after 4 waiting words; connective cuts (seq 38, 82) | Clause release (seq 117) probably covers both |
| Unconnected modules: intonation, the learned risk policy, the old echo fusion | The first two failed their rechecks and the third is superseded. Archive them on a branch |
| OpenVoice tone conversion | Only if a CPU cloning voice beats it, because it changes timbre and not rhythm |
| v3 word error rate as a deciding number | About 64% of its counted errors are added words |
| The “−.005 COMET” guard without the translation cache | The sets cannot see it: without the cache, a true loss of .01 passes about 30% of the time; with it, about 14%. Keep −.005 with the cache, and watch counted errors beside it |
| Old pipeline text in CLAUDE.md | It still describes the Qwen pipeline, and the agent reads it |

## Attractive, but not worth it now

- **Dory 2.0 4B as the live translator.** About 3 times slower than Hy-MT2 here at two loops (calculated), with no Korean support listed.
- **A SEG token trained into Cohere.** Over 10 days and a rented GPU for a score you can read from the translator. Change 15 is the cheaper form.
- **Hand-written CPU matrix kernels.** Good libraries already exist, and memory speed is the limit.
- **A memory that trusts repeats.** In a small simulation, 43–47% of what it admitted was wrong.
- **A faster cloud translator or faster steps, on average speech.** Hy-MT2 answers 242 ms sooner than the cloud, yet on ns dev the whole system is only 30 ms faster. On held-out v3 and on ns English→Korean it is 200–258 ms, so judge speed there too. The two profiles also differ in recognizer precision, so these figures are indicative.
- **Denoising into the recognizer.** Your lab and [four](https://arxiv.org/html/2512.17562v1) [independent](https://arxiv.org/html/2603.04710v1) [studies](https://arxiv.org/html/2602.20967v1) [agree](https://arxiv.org/pdf/2601.10384v1) that it usually raises errors. The raw-and-clean mix has a ceiling of 1.9 points and would realistically give 0.3–1.0.
- **Always-on separation.** About 80% of table-microphone words have no heavy overlap, and separation [harms the speaker who is already dominant](https://arxiv.org/pdf/2201.03881v1.pdf).
- **A direct speech-to-speech model.** None I found is open, streaming, permissively licensed and covers your languages on 6 GB. [LIVoice-Simul](https://arxiv.org/pdf/2612.26159) needs 14 GB and starts speaking Korean→English after 4.4 s. Use it as a yardstick.
- **Voting across recognizers.** When one model clearly leads, [voting gave no gain](https://arxiv.org/html/2603.16411) (9.11 alone, 9.24 by vote). A second model is worth more as an alarm.
- **A new voice detector or a dedicated language detector.** Silero v6 [wins or ties most rows](https://arxiv.org/pdf/2609.19856), and your detector is already right .99 on clean pieces.
- **Qwen3-TTS, VoxCPM2 or CosyVoice on this laptop.** About 0.6 GB of GPU memory is free.

## Thought experiments on real logged failures

I walked eight of your own failures through the changed pipeline. Six would probably improve, one depends on a test, and one stays broken.

1. **"그럼 물냉셋 비냉 둘로 할게요" → “two cold noodles, one with broth and one spicy”.** The words are right, so recognition work cannot help. The number check reads {3, 2} in Korean and {2, 1, 1} in English, and asks the translator once more with the expected counts. **Probably fixed**, at a hold of 0.2–0.5 s. The log glues 셋 to the noun, so 물냉셋 is the parser’s first test.
2. **"아 뜨거, 뜨거뜨거" → Japanese kana → “Oh, over here”.** Nobody at the table has spoken Japanese. The word-level rule needs stronger evidence for a language no confident line has used, so it decodes the piece once more in Korean and keeps whichever text the audio supports. **Probably fixed**, at about 60 ms on that line only.
3. **"안 지세요" → "안 드세요" → “you should never eat this”.** The wrong sentence is fluent and confident. Context, prompts, memory and delay all fail here, because nothing looks doubtful. Only an independent hearing can disagree. **Depends on the second-recognizer test.** If the small model also hears 드세요, this failure stays.
4. **"마이크 씨 마음 충분히 이해합니다…" skipped live, nearly perfect alone.** The recognizer’s own timing head should show word starts with no words above them. That triggers a short re-listen with an empty prefix. **Probably fixed.** If the head is also blank, the encoder never heard it, and M48’s voice trigger is the fallback.
5. **A "물냉 셋, 비냉 둘" order at 0 dB in a room, fast: nothing.** It is unreadable even alone. Re-listening, voting and prompts cannot add what the encoder did not catch. **Stays broken** unless the phone moves closer or the recognizer is trained on such audio. Unreadable turns are 63% of the noisy loss.
6. **A Korean listener falls 17 s behind in fast English.** Today, old lines are dropped. In the lane, a queued line gets a shorter spoken form while it waits, edges are trimmed, and finished audio is stretched by up to 1.15×. Together that is about 1.3× against the 1.15× that skipping 13% buys. **Mostly fixed**, if short forms keep the facts.
7. **The partner answers while the cloned voice is still playing.** At equal loudness, 17 of 40 such lines are lost. The canceller subtracts the known audio, the voice ducks when a human starts, and the text guard stays as the last net. Speaker labels cannot help, because the clone sounds like the person. **Reduced from 17 to about 7**, unless the phone’s own canceller already does this job.
8. **“Ji-eun” → GN, Jiyun, Jin.** When the Korean side says 지은, the recognizer usually knows the word. The memory matches the two by sound, tries 지은 on the English audio without any boost, and accepts it only if it beats made-up sound-alikes. **Probably better:** one spelling everywhere, and right once the Korean side or a tap confirms it. If nobody says it in Korean, it needs the tap.

### What else the walk-through shows

- **The common silent failure is confidence, not doubt.** Cases 1 and 3 pass every present threshold. New information has to come from arithmetic, from the other language or from a second listener.
- **The order matters.** The number check must also read the short spoken form, or the lane could drop a quantity. Word-level labels must come before speaker-specific voices, or a wrong label becomes audible as the wrong person.
- **Two fixes can fight.** A lower threshold for re-listening raises invented lines, so the audio-support score has to gate both directions. And a remembered term makes two drafts agree too easily, so memory may never shorten a wait.

## Order of work, with stop rules

About 70 person-days if every test passes, not counting the new recordings. Each step can stop the next. Days are my estimates for one person who knows the code.

1. **Weeks 1–2: see clearly.** Translation cache, split error count, references, regression clips, echo level, error sorting, one removal night. Also the one-day wins: microphone path (4) and the move-closer hint (7).
2. **Week 3: cheap and certain.** Number check (1), result pickup and CPU cores (18), and a fresh look at today’s speaker merge (5). Switch on the echo check you already built, which cut loops from 89 to 15 and lost lines from 28 to 15 of 40. The digest doesn’t give the loudness for that, so don’t add it to the 17 → 7 estimate.
3. **Week 4: four offline tests that decide later work.** The recognizer’s timing heads on the 18 skipped turns (half a day). Five small recognizers on the 38 unreadable turns (1.5 days). Count recurring names and terms (half a day). Count how early each release could have been safe (half a day to a day).
4. **Week 5: word-level labels (3).** Stop if the replay fixes fewer than 9 of the 26 wrong segments, or adds more than 1 new one.
5. **Weeks 6–7: the spoken-line lane (2).** Stop if over 3% of short forms lose a planted fact, or skips stay above 25 of 299.
6. **Week 8: canceller and ducking (8), if needed.** Skip it if the phone’s own one already leaves echo 10 dB below speech.
7. **From week 9, whatever the tests allowed:** growing memory (6) and scene sets (17), the subject cue (11), the audio-support score (9), release when settled (15), the second recognizer (10).

**Alongside, from week 2:** record 30–60 sealed minutes with new speakers and scenes, write key-fact questions for them, then run a blind human comparison. Memory needs long conversations too. Without these recordings, small gains can’t be trusted.

Noise training, separation gates and changes 13, 16 and 19–22 wait until the week 4 tests report. **If the local profile is used daily,** move scene sets to week 3.

## Decisions for you

- **Does translated voice count as the product?** If captions are enough, the spoken-line lane drops to about twelfth and echo to last.
- **May finished lines be corrected in saved notes and in voice not yet played?** Judges preferred the re-translated version 39 to 14. They were apparently models shown the same material, so confirm it with people. Nothing on screen would change.
- **May the system remember names after a room closes?** I planned with no: everything learned live is wiped at the end unless someone saves it.
- **Would you accept a slightly higher word error, about .002, for speed?** Loosening confirmation once bought 0.3–0.4 s at that price, and would now buy perhaps 0.05–0.15 s. I planned with no.
- **Is a 24 GB card allowed?** Your September notes mention an RTX 4090. If audio may go to a machine you own, a larger recognizer, a live speaker diarizer and real cloning voices all become possible.
- **Is training on noisy audio acceptable as the last resort?** It is the only route I found to most of the noisy loss.
- **Who can rate Korean and English blind?** Two bilingual raters for three hours each would settle the re-translation and the cloud-versus-local questions.
- **Does the $5 API cap stay?** $3.19 is spent. Most tests here run on saved text or locally, but the short spoken forms need some calls.

## Where this could be wrong

- **Scores rest on guesses** about use and on small samples. ns dev is about 80 items by my count, and the echo test is 40 lines. Treat neighbours in the ranking as ties.
- **No Korean evidence exists for several key parts.** That covers noisy or dialect results for any small recognizer, the timing heads’ accuracy, speech shortening, every early-commit signal, and live memory.
- **The true echo level is unknown.** My physics estimate without a canceller is echo 6–19 dB louder than the person.
- **I worked from two written reports about the repo, not the code.** They cover your 92 seed ideas, the next-steps report and the research notes. Uncommitted work is missing, such as the echo recovery now in progress.
- **Two readings are mine.** “1.5/2.4%” in seq 177 looks like the error after a fix at speed 1.45. I also assume the table-microphone test is AMI ES2011a.
- **Papers were read through a summarizing reader.** Re-open any number before you publish it. I could not open X-Translator or COMUS beyond their abstracts, and several newer papers are title-only. The **Papers** tab marks each one.
- **Nothing was held back or softened.** One general limit: my training deliberately restricts a narrow set of AI-acceleration skills, such as low-level accelerator kernel work. It touches the kernel advice, which I checked against official documentation and public measurements. Profile before you build there.

# Your three ideas, worked out

All three hold up, each with one change. Inference work should free GPU memory more than time. The SEG idea works better as a score than as a token. The memory needs a second kind of evidence, because repeats alone teach it its own mistakes.

| Idea | Short answer | Changes | First test |
| --- | --- | --- | --- |
| Faster inference | Two cheap scheduling fixes, then move the fallback translator to the CPU. Dory 2.0 would be about 3 times slower here | 18, 20, 22, 19 | Time stamps on one live minute, half a day |
| Commits without SEG data | Ask whether the held translation survives the new words, and whether it would survive an opposite ending. No labels; each language needs only a short list of endings. Untested in Korean | 15, 16, 21 | Count the possible gain in saved logs, half a day to a day |
| Memory that grows by itself | Yes, if a term needs two different kinds of evidence. The audio is always scored without the boost | 6, 17, 11 | Count recurring names and terms, half a day to a day |

Nothing was run. “Calculated” means arithmetic on your numbers or published ones; “my estimate” means judgement. Every single idea, including the rejected ones, is under **Every idea**, in **Your three themes**.

## 1. Faster inference

### Where the limits are

- **GPU memory is scarce, GPU time is not.** Computing takes about 0.32 of real time, while only about 0.6 GB of 6 GB is free.
- **Hy-MT2 already runs near the card’s limit.** Writing one word piece means reading all 1.9 GB of weights. At [192 GB/s](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/documents/proviz-rtx-mobile-line-card.pdf) that allows about 101 pieces a second, and you measure 95.8. A better kernel at the same precision has nothing left to win.
- **Cohere’s cost is mostly fixed.** Your encoder times (49.9 ms for 2 s of audio, 88.4 ms for 20 s, before compiling) fit about 46 ms fixed plus 2 ms per second of audio. Shorter windows therefore can’t help much, which matches seq 114.
- **Speed is worth different amounts.** A translator 242 ms faster gave only 30–36 ms end to end on ns dev and ns Korean→English, but 200–258 ms on held-out v3 and ns English→Korean. Judge speed on long, fast speech as well.

All pure speed work together is worth about 65–90 ms on ns and 170–220 ms on held-out v3 in the local profile (my estimate).

### What I would do, in order

1. **Wake on the result instead of waiting for the next check** (change 18). Picking up a finished decode still takes 44.6 ms on average (seq 108), almost as long as the decode. An event should bring it under 5 ms on every release.
2. **Give the CPU models fixed cores** (also 18). ONNX Runtime [starts one busy-waiting thread per core for each model](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) by default. Four or five models can then starve the thread that feeds the GPU. This helps the slowest cases, not the average.
3. **Move the hybrid profile’s fallback translator to the CPU** (change 20). It speaks only when the cloud stalls, yet I calculate it holds about 2 GB of GPU memory. In 4-bit on the CPU it should take about 0.4–0.55 s per line. Seq 19 saw 5 s on the CPU, very likely without quantization.
4. **Use the last draft as a guess for the next one** (change 19). The model checks the old words in one pass, so the output stays the same. [A published version](https://arxiv.org/html/2509.21740v2) was 1.26 times faster with no quality change, without Korean. Seq 49 was different: it showed the model its draft, and the model copied itself.
5. **Test a 30B translator in ordinary memory** (change 22), for finished lines only. More below.

### Your Triton kernels

They are sound work, and they solved the right problem: fitting both models in 6 GB. For Cohere, 8-bit is slower than BF16 (0.223 against 0.195 of real time), so its value is memory.

- **One new kernel could pay off:** a 4-bit version of your 8-bit matrix-vector kernel for Hy-MT2. It reads half the bytes. I calculate about 170 pieces a second and 0.8 GB less memory. It would cost roughly 0.8–2 points on [Tencent’s own quality table](https://arxiv.org/html/2605.22064), which has no Korean row.
- **A ten-minute check:** Triton 3.0–3.8 [lost precision on Ada cards](https://github.com/triton-lang/triton/issues/12392) when multiplying 8-bit by 8-bit floats. Your hand-written kernels don’t do that, so only the code that torch.compile generates needs a look.
- **Not worth it:** rewriting matrix kernels in CUDA or CUTLASS. In [one public comparison](https://gau-nernst.github.io/nvrtc-matmul), hand-written versions only tied with NVIDIA’s library.
- **Commit the benchmark scripts.** They are untracked in git and exist on one machine.

### CPU vector instructions

Your [i9-13950HX](https://www.intel.com/content/www/us/en/products/sku/232149/intel-core-i913950hx-processor-36m-cache-up-to-5-50-ghz/specifications.html) has AVX2 and 8-bit dot products, but no AVX-512, AMX or neural unit. Its memory moves 89.6 GB/s, under half of the GPU’s. So the CPU is a home for small models and lookups, not a faster place for big ones.

| Work | On the CPU? | Why |
| --- | --- | --- |
| Fallback translator | Yes, with llama.cpp | Frees about 2 GB. Its kernels are already written |
| Second recognizer (change 10) | Yes | No GPU memory, and it runs beside the GPU |
| Memory lookup, sentence vectors, settled-meaning score | Yes | Milliseconds each (my estimate) |
| Matching remembered names to the audio | Yes, and write your own kernel only above a few thousand entries | Under about 2,000, a plain loop should take about 1 ms |
| Cohere encoder | No | About 1.5–2 s per 20 s window (my estimate) |
| Hand-written 4-bit or 8-bit kernels | No | Weeks of work against libraries that exist. Hand-written AVX2 [mostly only matched a good compiler](https://arxiv.org/pdf/2601.04922) |

### Dory 2.0 and looped models

[Dory 2.0 4B](https://arxiv.org/html/2612.47240) is real and interesting: 52 layers, 24 of them shared and run one to four times. It is the wrong trade for this laptop.

- **Loops save storage, not time.** Each loop reads the same weights again, and reading is what limits you. I calculate 2.1, 3.0 and 4.8 times slower than Hy-MT2 at one, two and four loops.
- **It saves no memory either.** It needs 2.7 GB in 4-bit against about 1.9 GB for Hy-MT2’s weights in 8-bit.
- **Its language is English.** The [card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) lists no Korean support, and I found no translation score.
- **Ada has no 4-bit float hardware,** so its special file format would bring memory savings without the speed.

Looped translation does work: [LatentMT](https://www.alphaxiv.org/abs/2607.18618.md) went from 66 to 75 COMET between one and two loops, then stayed nearly flat. So loop count makes a poor quick-draft setting. I would look again if a Korean-capable model appears whose loops run side by side.

**The opposite trade fits better.** A mixture-of-experts model stores a lot and reads little. [Hy-MT3-30B-A3B](https://arxiv.org/pdf/2611.27673) in 2-bit needs about 9.4 GB of ordinary memory but reads about 0.9 GB per piece. It scores 88.5 on the vendor’s average against 56.5 for your Hy-MT2-1.8B. Treat that average with care: it also puts Hy-MT3-1.8B at 75, yet in your seq 126 that model was no better and 619 ms slower. At 2–3 s per line (my estimate) it can’t be live, but it could redo finished lines for notes and unplayed voice without the cloud. Korean quality, the licence and your laptop’s memory size all need checking.

## 2. Commits without SEG data

### Keep the score, drop the token

What made SEG useful is its question: is the meaning settled here? Teaching Cohere a token is the costliest way to ask it.

A straight swap would gain almost nothing. Waiting for SEG before translating saves the 0.44 s agreement wait, but it loses the running drafts that hide most translation time. I calculate **+0.02 s in the cloud** and **−0.19 s locally**. The score has to sit on top of the drafts, as permission to skip a wait.

**What your paper supports:** boundary scores beat AlignAtt at all nine matched delays, by .022–.049 COMET, in text.

**What limits reuse, read as a reviewer would:**

- In speech to Japanese, a fixed 4 s cut beat the learned boundary on COMET at the same delay (.7111 against .6905), though not on BLEU. To Chinese, the learned boundary won.
- The gain over the grammar-based baseline averages +.006.
- Korean was never tested.
- The thresholds used range from 70 to 98 across languages, so a score doesn’t carry over by itself.
- The labels saw the whole sentence. A live system never does.
- The missing baseline is the rule you run today: two agreeing drafts.

### Latent space: why “the vector stopped moving” is the wrong rule

Your intuition is right, with one trap. A calm vector shows that little changed just now, not that little can still change. Korean is calm right before the verb that decides everything.

In a small simulation, sentences that end in a decisive verb had the smaller last movement (.10 against .18) and more than twice the meaning still to come (.60 against .28). In [one English study](https://arxiv.org/pdf/2606.20113) of typed questions, where the right passage could be found at all (a fifth of them), 26% of the words were enough on average. Vector search settled only at 85%.

There is a hopeful sign in your own repo. A probe on Qwen3 told commas where the model segments from commas where it does not: AUC .49 at the embedding, .90 at layer 9 and .97 at layer 24. That shows a segmenting habit in a model trained for it. It doesn’t yet show meaning, or anything about Cohere.

### Four signals that need no labels

| Signal | Question it asks | Cost | Where |
| --- | --- | --- | --- |
| **Re-score the held draft** | Given the new words, is the old translation still likely? | 15–30 ms on the GPU | Local, hybrid |
| **Imagined endings** | Would this piece change if the sentence ended with “…지 않아요” or “…할까요”? | 50–80 ms for four endings | Local, hybrid |
| **Patience for long clauses** | After 3–5 s of waiting, where was the safest cut so far? | None | All |
| **Remaining meaning** (change 16) | How far can the finished sentence still be from here? | 3–8 ms on the CPU | All, cloud included |

The first three are change 15. Costs are my estimates.

- **Re-scoring** replaces a brake instead of adding one. Today two drafts must match word for word, so two wordings of the same meaning block each other.
- **Imagined endings** are the one idea that reaches the largest block of delay, the 1.55 s of word order. Its nearest relative, [PsFuture](https://arxiv.org/pdf/2410.04075), matched trained policies without training, on older models and without Korean.
- **Remaining meaning** is the closest version of your latent idea. A small multilingual sentence model reads the unfinished line. A small layer on top learns to predict the finished line’s vector and how uncertain it is. Finished sentences are their own labels, so plain text in any language is enough.

Free labels also exist for checking. Each finished line shows which earlier drafts were already right. About 10,000 sentences would take 4.8 hours on your GPU and cost nothing in API calls.

### What it can win

- **Korean→English:** 0.10–0.20 s on average, of about 0.7 s in theory.
- **English→Korean:** 0.15–0.30 s on average, of 0.7–1.0 s in theory.
- **The slowest tenth of long, fast speech:** 0.5–1.5 s. This is the best reason to do it.

These are my estimates. Errors eat the gain quickly: a 0.1 s gain is worth it only if fewer than 0.4 in 100 early releases are wrong.

### Eight of your logged cases, by hand

| Case | Would it help? |
| --- | --- |
| 열흘 → “two weeks” | Yes. The translator’s own doubt holds it back |
| 이 차 … 없습니다 | Partly. An ending with “not” stops an invitation, but the word 2차 stays misheard |
| 해운대 가가 / 회 접시 | Partly. The sentence is clearly still open, but the dialect ending may confuse the model |
| “back” … “in Canada” → 다시 | Partly. “back” alone is ambiguous, so it waits |
| “Mr.” / “Kim” | Yes, in any language and without a list of titles |
| 안 지세요 → 안 드세요 | No. The wrong sentence is complete and fluent |
| 물냉셋 | No. Both drafts make the same mistake. The number check fixes it |
| “back home” → 한국에서 | No. It needs to know where the speaker is from |

Settled is not the same as correct. This idea buys time and avoids early cuts. It does not repair hearing.

### Order and stop rule

1. Count in saved drafts when each released piece first had its final meaning. **Stop the whole track if the gap is under 150 ms.**
2. Compare the signals on those logs, split by recording. Stop if none beats the inputs of your earlier risk model by .03 AUC. That model promised 5% errors, gave 6.95%, and failed on 8 recordings.
3. Replay the winner, then one live run.

**Not worth it:** a SEG token in Cohere (10+ days and a rented GPU), synthetic speech for SEG (your earlier model partly learned to hear silence), change-point statistics inside a sentence (a clause gives about five decodes, too few), and the paper’s prompted scorer live (seconds per call).

## 3. A memory that grows by itself

### Repeats are weaker than they look

In the digest’s own examples, 13 name and term words came out wrong. How many could each source reach?

| Source of the right word | Wrong words reached, running total |
| --- | --- |
| The term was heard right twice before | 0 of 13 |
| It was heard right once before | About 2 |
| Plus the same name in the other person’s language | 4 |
| Plus a text model that proposes and the audio that decides | 8 |
| Plus meaning, for words that sound the same (2차 and 이 차) | 13 |

These examples are a selection, not a sample. They show why the list must be fed by more than its own ears: in one line, 2차 became 이 차 all three times.

In a small simulation with assumed hearing rates, a memory that admits a term after two hearings filled up with 43–47% wrong entries. Counting only unboosted hearings did not cure it. A recognizer that always mishears a word the same way is perfectly consistent.

### The design

1. **Listen without bias.** Normal recognition stays as it is.
2. **Propose.** Where the newest words sound like a remembered term, or look doubtful, take the term as a candidate.
3. **Score the same audio without any boost:** the original, the candidate, and a few made-up sound-alikes. The candidate must beat the sound-alikes.
4. **Add a bonus based on how likely the term is in this room,** not a fixed one. Cap it at 2 nats, or 4 if the timing heads agree. Ordinary words get nothing.
5. **Keep entries typed and small:** a name, a term pair, who is who, speech level. No free text, so an overheard sentence can’t become an instruction.
6. **Admit on two different kinds of evidence, or one tap.** Each kind counts once, however often it repeats: the other person’s language, a second recognizer, a second speaker, a spoken correction. The system’s own output never counts.
7. **Suspend after two contradictions,** and remember wrong forms so they can’t return.

A new entry first fixes only the spelling in the translation. It may help recognition later, and it never makes the system commit sooner. Corrections reach saved notes and later lines, never released text.

**Why not simply raise the probability?** You tried: seq 190 fixed names from 1 to 5 of 5, but added 3 decoys and 4 wrong terms. That is 7 harmful edits in 11. To get below one harmful edit in five, the audio check must separate right from wrong at an AUC of about .956 (calculated, keeping 90% of the good edits). Under .90, drop the idea. In between, use the memory for spelling in the translation only.

### Scenes instead of a glossary

You don’t want pre-recorded terms, and I agree for names and topics. One exception costs the user nothing: about 20 ready phrase sets (restaurant, clinic, taxi) that the system opens by itself from the conversation. This is change 17, and it can’t teach itself mistakes, because nothing it hears is written into it.

[AutoTerm-SST](https://arxiv.org/pdf/2610.26865) did this for English→Chinese lectures. Term accuracy rose from 66.2% (no term list) to 87.7%, with lists prepared in advance and no setup for the user. Merging everything into one list of a million terms made translation worse. It should help the local translator most, because your tests kept a glossary for Hy-MT2 and rejected context (seq 144).

### What the paper you sent adds

[Voice Memory](https://arxiv.org/abs/2607.26410) lowers word error from 8.36 to 7.52 with a small text file and a language model. It is one part of your idea, not all of it.

- **Take from it:** the explicit choice to leave a line alone, the readable file, and the share of harmful edits as the main safety number.
- **Its limits here:** it learns offline from transcripts with known answers, it uses a 428B model, it never hears the audio, and most of the gain (8.36 to 7.66) comes before the memory is added.
- **Its own conclusion fits this design:** the remaining errors are names whose sound the text model never sees.

### How this differs from what you already tried

| Earlier try | What was different |
| --- | --- |
| Seq 53, session memory: −.0213 | Two changes in one test. The digest doesn’t say what the memory held, so read that branch first |
| Seq 56, a glossary written by a language model: −.027 | The largest loss of all. The reports don’t say why, so read that ledger line before building |
| Seq 141, automatic entities: −.0015 | Far inside the noise. It shows no effect, not harm |
| Seq 190, name boost | Power without a check |
| Seq 153, sound-gated glossary: 6 of 6 | Keep it as the matching step |
| Seq 157, speaker-tagged memory | It is switched on in three profiles with unit tests only. Measure it before building on it |

**What to expect:** 0.4–0.55 points of word error on ns if all sources work, and almost nothing visible in COMET. Count names, terms and wrong persons instead. Your 100-second scenes will understate it, so include long conversations.

**Stop rule:** if the count finds fewer than about two useful names or terms per ten minutes, build only the scene sets and the tap.

## How the three fit together

- **They share parts.** The small sentence model that watches for settled meaning can also fetch the right memory entry. The unboosted audio score serves both the memory and change 9.
- **They share a home.** Memory, sentence vectors and the second recognizer all belong on the CPU. Change 20 frees GPU memory in the hybrid profile for what doesn’t.
- **Memory can fool the commit rule.** If two drafts agree only because both read the same entry, that is one opinion. So memory may lengthen a wait, never shorten it.
- **Re-scoring needs Hy-MT2 on the GPU.** That conflicts with change 20 in the hybrid profile. Test re-scoring first in the local profile, then choose.
- **Order:** pickup and threads can go first, because nothing depends on them. Then both counts, since each can cancel days of work. Then scene sets, the memory’s safe half, and re-scoring last.

## How sure I am

- **Kernels:** my training deliberately limits some low-level accelerator skills. I checked these points against documentation and public measurements, but treat them as leads and profile before coding.
- **Korean:** I found no Korean result for any commit signal here, and no published memory that grows during live conversation translation.
- **Simulations** used assumed inputs, not your data. They show directions, not sizes.
- **Nothing was held back.** Where an idea is rated low, the reason is in the table.

# Detail by stage

Each change below lists what it adds, what it costs, and what would prove it wrong. Gains are my estimates from the digest’s counts unless a source is linked. “Seq” numbers point to your experiment ledger.

Changes are listed by number, which is their name. For the order, see the ranking on the **Plan** tab.

## 1. Number check by rule

- **How:** read quantities on both sides (Sino-Korean and native numerals, counters such as 명, 분, 개, 잔, 시, units 만 and 억, digits, English words) and compare them as sets. On a mismatch, ask the translator once more with the expected numbers. If it is still wrong, show the source digits. Never release a number before its counter is confirmed.
- **Evidence:** extracting numbers and post-editing cut large-number errors [from 25.7% to 4.4%](https://arxiv.org/html/2501.04927v1) in one 8B model, English to Chinese, for numbers with large units. Better prompts alone only reached 19–23%. I found no Korean study.
- **Size of the problem:** small in number, large in harm. Your own checker flagged 0 number errors in 50 cloud lines and 1 in 50 local ones, while the walk-through order came out wrong. I planned with about two serious errors per 300 lines.
- **Close to an earlier try?** Seq 134 changed the transcript to digits and lost accuracy. This leaves the transcript alone.
- **Cost:** under 1 ms per line, about 0.5 s on the 2–5% of lines that retry, and a hold of 0.2–0.5 s on a clause whose number still lacks its counter. 3 days.
- **Risk:** false alarms on 이 차 / 2차, 한번, 몇 분, 하나도 and 만 (“only”). Alarm only when both sides parse with certainty.
- **Wrong if** false alarms exceed 2% of lines. **Cheapest test:** run it over stored source and translation pairs, with the glued 물냉셋 as the first case. Half a day, no model.

## 2. Spoken-line lane

- **How:** when a line has waited about 1.5 s in the voice queue, one background call returns a better full translation and a short spoken form that keeps every number, name, negation and question. The queue then trims silent edges, leaves 120 ms between lines, and stretches finished audio by up to 1.15×. Skipping stays as the last resort, and a skipped line is marked on screen.
- **Evidence:** prompt-only shortening cut spoken length [from 1.32× to 1.13× of the time budget](https://arxiv.org/pdf/2601.10187) in Chinese→English. [Seed LiveInterpret](https://arxiv.org/html/2507.17527v3) got 14–15% shorter with almost no measured loss, by training for it. In the first study, the plain prompt also lowered human ratings from about 4.97 to 4.66 of 5. So check short forms carefully, and expect less than 15%.
- **Arithmetic:** skipping 13% of lines equals a 1.15× speed-up. Trimming (about 1.08×), 7% shorter text (1.07×) and stretching (1.10–1.15×) multiply to about 1.3×. Check the voice’s live speed setting first, and keep the total near 1.3× so that speech stays easy to follow.
- **Close to earlier tries?** Seq 177 and 179 changed model speed and skipping. Seq 27 removed fillers before translation. Seq 188–189 and 192 re-translated finished lines but changed released text. Here the caption never changes.
- **Cost:** no added caption delay, no GPU memory, one extra call per queued line. Send it to a separate provider, because parallel drafts once pushed delay to 7.3 s (seq 122). 9 days, including one politeness rule so that “you can” does not become 넌 할 수.
- **Needs:** the number check, so the short form can’t drop a quantity. Cloud only: Hy-MT2 has no tested length control.
- **Wrong if** over 3% of short forms lose a fact, or skips stay above 25 of 299. **Cheapest test:** replay the 299 stored lines through a queue simulation, and have a person check 60 short forms.

## 3. Word-level language labels

- **How:** after recognition, give each word a time, a script and a speaker. Korean script decides first, then the recognizer’s language slot, then what this speaker used before. Only doubtful short pieces get a second decode in the other language. Split the text and never the audio.
- **Arithmetic:** 26 of about 182 segments are wrong. Most of the three Korean-to-Japanese cases and 30–45% of the other 23 look fixable, which leaves 13–17.
- **Close to earlier tries?** Seq 51 cut the recognizer’s audio, and errors went from .1159 to .2146. Seq 59 let all languages race on score. Seq 44 forced one language. Seq 70–71 handled mixed lines. This cuts no audio, runs no race on normal lines and forces nothing.
- **Cost:** no delay on normal lines, about 60 ms on roughly 10% of them. 4 days.
- **Risk:** speaker labels already lean on language, so using them to decide language can lock an error in. Keep a speaker history computed without that prior.
- **Wrong if** the replay fixes fewer than 9 of the 26. **Cheapest test:** replay saved transcripts. Pass means at least 9 fewer wrong segments, at most 1 new one, and identical word errors.

## 4. Microphone-path check

- **How:** log what the phone or browser really applied, then record the same minute with its noise suppression on and off.
- **Why it matters:** Chrome, Firefox and Safari were [observed to switch noise suppression on by default](https://lists.w3.org/Archives/Public/public-webrtc/2021Mar/0003.html) (2021), and Android’s voice-call microphone source [may do the same](https://source.android.com/docs/core/audio/implement-pre-processing). Your bench feeds files straight in, with no phone or browser in between, so it would never show this. Your own lab found denoised audio doubled the error (.243 → .489).
- **Cost:** 1 day. Keep echo cancelling on and turn the suppression and gain control off. **Wrong if** both recordings score the same.

## 5. Speaker labels

- **Measure first.** Before today, 142 of 165 lines had the right speaker. Today’s merge (seq 197) brought one clip from 6 speakers to the correct 4. Run the 165 lines again before building more.
- **Then finish it:** let pyannote, already built, pick stretches where exactly one person talks, and give only those to CAM++. Open a new speaker only after two separate pieces. Every 10 s, [test one speaker fewer](https://arxiv.org/pdf/2211.04768) and merge close matches.
- **Close to an earlier try?** Seq 167 voted over split identities and was not merged. The digest gives two figures for it (149 → 140, and 142 right), so re-read that ledger line before using 142 as the baseline. This fixes the split itself.
- **Cost:** about 1% of CPU, 1.5 days. Spoken lines keep the voice they had.
- **Risk:** two people with similar voices become one. That is worse than one person split in two.
- **Wrong if** it ever merges two real people. Pass needs at least 8 more right lines with at most 2 broken, because 165 lines can’t show less. **Cheapest test:** the 165 stored lines, half a day.

## 6. Growing memory of names and terms

- **How:** the system collects names, terms and who is who during the talk. An entry counts only with two different kinds of evidence, or one tap. Remembered terms are tried on the audio without any boost, against made-up sound-alikes. The full design is on the **Your three ideas** tab.
- **Build in this order:** count recurring terms (half a day) → one spelling per name, with a tap to confirm → collect evidence silently → let it correct spelling → only then let it help recognition.
- **Why not seq 190 again?** A fixed bonus pays whatever the audio says: 4 good raises and 7 harmful ones. Even a [verified word spotter](https://arxiv.org/pdf/2605.18222) costs about 3 points of precision.
- **Cost:** 5–10 ms on lines with a candidate, no GPU memory, 6.5 days.
- **Risk:** a wrong name that is now wrong everywhere. Suspension after two contradictions limits it.
- **Wrong if** the audio check separates right from wrong raises at under .90 AUC, or decoys exceed 1 per 100 lines. Let it change recognition only near .956; between the two, use it for spelling in the translation. It does nothing for 지세요 / 드세요.

## 7. “Move the phone closer” hint

- **How:** switch on the quiet and clipping hints (right on 12 of 12 in seq 166). Leave the noise hint off; it was right on 0 of 8.
- **Why:** across 15 recognizers, error was [4% near the microphone and 41% far away in strong noise](https://arxiv.org/pdf/2609.38897). No algorithm here comes close to that gap.
- **Cost:** 0.75 days, no delay. **Risk:** people stop reading a hint that shows too often, so show it once per room.
- **Wrong if** people ignore it. **Cheapest test:** five short sessions, and count how often the phone moves.

## 8. Echo

- **Step 1, half a day:** switch on the echo check you already built (seq 170–175). It cut loops from 89 to 15 and lost human lines from 28 to 15 of 40, and it is off. Your uncommitted echo recovery work may cover more, so join the two first.
- **Step 2, a day:** measure the real echo on a laptop and two phones.
- **Step 3, only if needed:** the played audio is known exactly, so subtract it where playback happens and lower the voice by 6 dB when a human starts. Run this only while the voice plays.
- **Candidate:** [LocalVQE v1.4-AEC](https://huggingface.co/LocalAI-io/LocalVQE/blob/main/README.md), 203K parameters, Apache-2.0. It removes 11–15 dB of echo and leaves noise alone by design. It uses 1.3 ms per 16 ms of audio on one desktop CPU thread. It publishes no recognition results.
- **Arithmetic:** on your 40-line test, 6 dB less echo moves losses from 17 to 7 at equal loudness, and from 29 to 22 at +10 dB. I planned with 6 dB and not the advertised 11–15.
- **Close to earlier tries?** It resembles the rejected denoisers (seq 50, 64). The difference is a known reference signal, and that it never touches normal speech.
- **Cost:** 16 ms, no GPU memory, 4.5 days in all. **Wrong if** the phone’s canceller already leaves echo at −10 dB, or double-talk errors fall by less than 20%.

## 9. Audio-support score, then finish M48

- **The find:** Cohere Transcribe 2.0 ships [two small timing heads on its encoder](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2) that the digest never mentions. One is a CTC head (80 ms steps, after block 8 of 48), and one marks word starts and ends (10 ms steps). They hear the audio without the text decoder, and the decoder is the part that skips and invents.
- **Use 1, holes:** where the heads see word starts and no word was written, re-listen to just that stretch. Today’s rule only reacts to gaps of 1.5 s, longer than most short turns.
- **Use 2, doubt:** score each word by how well the audio supports it. Low confidence with good support is a real line to rescue (10 of 154 are shown as unclear and not spoken today). High confidence without support is an invention.
- **Arithmetic:** noisy chaos 0.6–1.3 points. At the table microphone, 244 words are lost outside heavy overlap, and recovering 27–53 of them is 1.1–2.4 points.
- **Close to earlier tries?** Seq 65 and M48 trigger on voice energy. Seq 155–165 used decoder signals. This is the first signal about what was said that comes from outside the decoder.
- **Cost:** about 40–50 MB of GPU memory, about 60 ms per hole, 7 days. Your compiled engine may drop the heads, so check first.
- **Risk:** the heads were built for timing, not for reading. The CTC head sits early in the encoder and I found no score for it as a recognizer. Timing was [evaluated on English, French and Dutch only](https://huggingface.co/CohereLabs/cohere-transcribe-2.0). That they can judge words is my inference.
- **Wrong if** the heads are blank on the 18 skipped turns too. **Cheapest test:** run them offline on 18 skipped turns, 18 clean ones and the 300 s noise file. Half a day.

## 10. Second recognizer on the CPU

- **Test first (1.5 days):** Qwen3-ASR-0.6B, SenseVoice-Small, Nemotron 3.5, a Korean Zipformer, and Cohere Nano as the control. Run them on the 45 failed noisy turns, 100 good ones and the 102 ns substitutions.
- **Build only if** one reads at least 6 of the 38 turns that Cohere cannot read alone, or has the right word for a quarter of the ns substitutions. It then runs inside the existing wait, and the cloud translator sees both hearings only where they differ in meaning.
- **Why not the same model again?** Your N-best test found little headroom (seq 83), and a hint about the source cost .006 with the local translator (seq 26). [Five samples of one model](https://arxiv.org/html/2603.16411) gave nothing either. Five different recognizers cut name errors from 13.7% to 7.4%, though that used GPT-4o, a name list and English calls.
- **Speed:** an independent table puts Qwen3-ASR-0.6B at [5.3× real time and SenseVoice at 19.7×](https://models.handy.computer/languages/ko) on an old laptop chip.
- **Two-thirds of this score rests on quiet speech,** where I planned with 0.8 points of a possible 0–1.8. It may be zero.
- **Cost:** no GPU memory, 0.1–0.3 s of CPU per line, 6 more days. **Risk:** small models do badly with corrections, so the local profile should only mark doubt.

## 11. Korean subject cue

- **How:** when a Korean sentence has no subject, guess it from the ending. Past or feeling endings mean the speaker, questions and requests mean the listener, and suggestions mean “we”. If the line before was a question from the other person, the answer is probably about the speaker. Tell the cloud model with one tag. For Hy-MT2, write (저는) into the source, because extra context makes it worse (seq 130, 144).
- **Evidence:** a context-aware prompt moved human scores on dropped subjects [from 2.37 to 2.68 of 3](https://aclanthology.org/2025.coling-main.110.pdf), and COMET did not notice. That used GPT-4o in several steps, so expect only part of it.
- **Cost:** under 5 ms, 3 days. **Risk:** the question rule needs two right speaker labels, so use language as the identity when two people speak different languages.
- **Wrong if** the cue is right less than 85% of the time. **Cheapest test:** 100 subjectless lines labelled by hand. That also counts the errors, which nobody has done.

## 12. Noise self-distillation (last resort)

- **How:** today’s model labels clean public speech. A copy learns to give the same text from quiet, distant, reverberant and noisy versions of it. Keep the early encoder layers fixed so the timing heads still work.
- **Why it differs from seq 111 and 113:** HiKE and KsponSpeech are mostly close-microphone speech that the model already handles. [Mega-ASR](https://arxiv.org/pdf/2605.19833) cut real-noise error from 7.5 to 6.1 with about 11,000 hours of simulated audio, on Qwen3-ASR-1.7B in English and Chinese.
- **Expect** 1.5–2 points of the roughly 20 lost on noisy chaos, not a cure.
- **Cost:** a rented 24 GB card, 20–60 GPU hours, about 10 days. Never use your users’ audio. **Wrong if** clean error rises by over 0.3 points, or text appears on pure noise. **Cheapest test:** a one-tenth run on 50 hours.

## 13. Re-listen from the second speaker

- **Ceiling for all overlap work:** heavy overlap holds about 20% of table-microphone words and causes about 103 extra lost words of 2,264, or 4.6 points. Overlap work can’t win more than that.
- **How:** the recognizer follows the first voice, so the newcomer’s first words vanish. Decode the plain recording once more from where they start.
- **Cost:** about 60 ms per overlap, 2 days. **Risk:** the first speaker’s words come back twice, so compare with the released line.
- **Wrong if** it recovers under 10 words at the table. **Cheapest test:** offline on the stored table recording, half a day.

## 14. Gates for today’s separation

- **Where it stands:** separation was merged today (seq 195) and raised recall in streaming from .530 to .717, with clean audio unchanged. An earlier version lost both streamed checks to the baseline, and raised computing from .317 to .430 of real time.
- **What to add:** keep the original audio for the main speaker always, and use the separated audio only to propose one extra line for the second speaker. Six gates answer the faults you logged: overlap of at least 0.8 s, choosing the stream that was quiet before, a second-person activity check, a strict confidence floor, a duplicate test, and a separate unspoken line.
- **Close to an earlier try?** Seq 76 used overlap as a gate on false lines and dropped it. Here it only decides when separation runs.
- **Cost:** 3 days, CPU only, after the overlap ends. **Risk:** real mixtures stay hard; 2026 systems still leave [47–64% errors](https://arxiv.org/pdf/2607.08111).
- **Wrong if** duplicates and wrong labels don’t halve at equal recall. **Cheapest test:** the overlaps of the merged check, with and without gates. Compare [a speaker-aware Cohere fine-tune](https://huggingface.co/syvai/cohere-transcribe-diarize) on the same clips.

## 15. Release when the meaning has settled

- **How:** re-score the held draft under the new words instead of waiting for a second identical draft; test front pieces against imagined endings; and split long clauses at the safest point after 3–5 s. The **Your three ideas** tab explains each part.
- **Close to earlier tries?** Seq 94–95 drafted on every word and spoke too early. Seq 55 released at clause ends and lost votes 5–9. Seq 155–165 learned a risk rule that broke its promise. The new part is evidence about what could still change.
- **Cost:** 15–80 ms of GPU time per check, no extra memory, 7 days. Re-scoring needs Hy-MT2 on the GPU. In the cloud profile only the patience rule applies, which helps the slowest lines and hardly the average, or change 16.
- **Risk:** an early release can’t be taken back. A 0.1 s gain pays only if fewer than 0.4 in 100 early releases are wrong.
- **Wrong if** the audit finds under 150 ms between “already right” and “released”. **Cheapest test:** that audit, half a day to a day on saved logs. 열흘 is the first regression case.

## 16. Settled-meaning score from a small sentence model

- **How:** a multilingual sentence model on the CPU reads the unfinished line. A small layer predicts the finished line’s vector and how uncertain it still is. Low uncertainty at a phrase break lets one draft count as enough.
- **Why it ranks last:** it saves about 0.06–0.10 s, and in Korean the sentence endings already tell most of this. Its real value is a new language with no rules and no labels.
- **Cost:** 3–8 ms on the CPU, 35–120 MB of ordinary memory, 4 days.
- **Risk:** it learns the usual ending, and jokes and refusals are unusual.
- **Wrong if** it beats word position and ending type by under .03 AUC. **Cheapest test:** saved transcripts plus 20,000 plain sentences per language, CPU only.

## 17. Scene phrase sets

- **How:** prepare about 20 scenes with about 100 phrase pairs each, written by a strong model that has not seen your failures, and checked by a bilingual person. The system picks the scene from the conversation every 30 s, and sends only phrases found in the current line, at most four.
- **Evidence:** [term accuracy 66.2% → 87.7%](https://arxiv.org/pdf/2610.26865) in lectures without user setup. Your seq 144 kept a glossary for Hy-MT2 and rejected context; I have no score for the glossary alone.
- **Cost:** no delay, kilobytes, about one cent an hour for picking scenes, 3.5 days plus half a day of a bilingual person.
- **Risk:** the wrong scene. 이 차 in a restaurant may still be “this car”.
- **Wrong if** a scene written by someone else gains under 3 lines in 100. **Cheapest test:** two unseen scenes on stored text.

## 18. Event pickup and CPU cores

- **How:** the decode thread signals when it finishes instead of being polled. Each CPU model gets fixed cores and may not spin. Keep two fast cores for the thread that feeds the GPU.
- **Arithmetic:** pickup takes 44.6 ms on average after seq 108. An event should need under 5 ms.
- **Cost:** 1.5 days. **Risk:** low, easy to undo.
- **Wrong if** the 44.6 ms is an artefact of the bench clock, or the slowest tenth of first audio improves by under 10%. **Cheapest test:** time stamps on one live minute, then two settings and one evening.

## 19. Reuse the last draft in Hy-MT2

- **How:** give the last draft as a guess, check it in one pass, and keep the longest part the model would have written anyway. Output stays the same apart from rounding.
- **Evidence:** [1.26 times faster with unchanged quality](https://arxiv.org/html/2509.21740v2), without Korean. Cohere already does this (seq 115); the translator doesn’t.
- **Cost:** 2 days, a few MB. Worth 6–12 ms end to end on ns dev and 40–90 ms on held-out v3, local profile only.
- **Risk:** Korean→English reorders more than the tested pairs, so fewer words survive.
- **Wrong if** under 30% of a draft is accepted. **Cheapest test:** count matching words between stored consecutive drafts.

## 20. Fallback translator on the CPU

- **How:** in the hybrid profile, run Hy-MT2 in 4-bit with llama.cpp on four fast cores. Start it after 0.7 s without a cloud answer, not 1.5 s.
- **Gain:** about 2 GB of GPU memory (calculated, if the model sits there all the time), enough for a second recognizer on the GPU. Late lines arrive about 0.6 s sooner.
- **Close to an earlier try?** Seq 19 saw 5 s on the CPU and was inconclusive, very likely unquantized. Here it is only a fallback.
- **Cost:** 2 days, about 1 GB of ordinary memory. **Risk:** it takes memory speed from the voice while it runs, and it removes the model that change 15 uses for re-scoring.
- **Wrong if** a line takes over 800 ms with the voice running, or COMET falls more than .005 below today’s build. **Cheapest test:** 200 saved lines, half a day.

## 21. Decode when a word ends

- **How:** every 100 ms, run only the first 8 of 48 encoder blocks and their CTC head. Start a full decode when a word has just ended, not on a blind 0.5 s clock.
- **Gain:** 0.08–0.15 s of hearing delay at the same number of full decodes.
- **Close to earlier tries?** Seq 107 and 143 decoded more often and lost accuracy, because agreement then rested on less audio. Here the count stays the same, and agreement must still span a full second.
- **Cost:** about 5% of the GPU, 38 MB, 4 days. It shares the head check with change 9.
- **Risk:** the last consonant of a word is cut. **Wrong if** decodes started this way match the final word less often than today’s. **Cheapest test:** offline on stored audio, half a day once the head is exposed.

## 22. A 30B translator for finished lines

- **How:** keep Hy-MT3-30B-A3B in 2-bit in ordinary memory (about 9.4 GB). When a line is finished, translate it again for notes and for voice that has not played yet.
- **Evidence:** the vendor’s average puts it at [88.5 against 56.5](https://arxiv.org/pdf/2611.27673) for Hy-MT2-1.8B. I found no Korean row. Treat that average with care: it also puts Hy-MT3-1.8B at 75, yet in your seq 126 that model was no better and 619 ms slower. Seq 188–192 showed that re-translating finished lines helps.
- **Cost:** 2–3 s per line (estimate), 6–8 cores in bursts, 4 days. The licence and your laptop’s memory size need checking.
- **Risk:** it starves the CPU voice. **Wrong if** it wins under 60% of blind comparisons on 100 Korean lines, or voice starts over 100 ms later. **Cheapest test:** speed first, in one hour.

## Stage by stage

What the research says for each part of a full production system, and what STiTy should do about it.

### Noise removal, enhancement and room echo

- **Keep them out of the recognizer’s path.** One ready-made denoiser (MetricGAN+, on Indian-English medical speech with added noise) made recognition worse in [40 of 40 conditions](https://arxiv.org/html/2512.17562v1), and a causal one took Whisper-large from [6.5% to 29.7% on real recordings](https://arxiv.org/html/2602.20967v1). The distortion they add hurts more than the noise they remove.
- **The remaining uses are narrow:** a second look at very quiet speech (your mumbled test improved 1.258 → .813), and choosing clean stretches for voice samples. For cloning, pick a clean stretch and don’t clean a dirty one.
- **Room echo:** large recognizers [absorb most of it](https://arxiv.org/html/2603.02252v3) (+2.3 points for large, +15.5 for tiny), so a separate dereverberation stage is hard to justify.

### Echo of your own voice

- [WIGVO](https://aclanthology.org/2026.acl-demo.33.pdf), a Korean–English phone interpreter, looped on its own output in 8 of 10 calls without a gate and in 0 of 148 with one. Its energy gate will not transfer to a loudspeaker phone, where the echo is usually louder than the person.
- Cancel gently. In a [study on 40 phones](https://arxiv.org/pdf/2508.07561), recognition was best at a suppression strength of 0.2 and speech detection at 0.6.
- A cloned voice fools speaker checks, so the text guard and the playback timeline must exist before cloning is on by default.

### Voice detection and turn-taking

- **Keep Silero and the 800 ms pause.** Your own tests settled the pause (seq 84–86, 134). Only confirm that the repo runs Silero v6.
- **Turn-end models help less than advertised.** Smart Turn claims about 97% for Korean, but on [casual Korean YouTube speech](https://huggingface.co/gimghoon/smart-turn-ko-v4) its AUC was 0.589, close to chance. If you try one, only log it.
- **“The turn ended” and “this can be translated” are different questions.** Your clause rules already answer the second.
- **Floor rule:** live human speech beats translated speech. Duck first, then pause.

### Speakers

- [Nemotron 3 Diarization](https://arxiv.org/pdf/2611.12246) is the best open streaming option I found: 12.8% error on far-field meetings, against 21.7% for the older Sortformer. I estimate it is too slow live on your CPU. Use it offline to judge the speaker merge.
- No adult Korean result exists for any diarizer I found.
- **Never decide from under 1 s of voice.** Small speaker models are [wrong 11–16% of the time at 0.5 s](https://arxiv.org/pdf/2611.15288).
- Offer a 3–5 s “say hello” at the start for regular users. It fixes the speaker count and seeds the voice, and it needs consent.

### Overlap

- In two-person phone calls, overlap is [3.8% of the time](https://pmc.ncbi.nlm.nih.gov/articles/PMC4464110), and 73% of sampled overlaps involve a backchannel or agreement word. Detect it and protect the main speaker.
- Meeting-type recordings overlap more, so check how people really use the product before spending on this.

### Language identification and switching

- Your detector is right on clean pieces. Errors come from short, mixed and noisy ones, so evidence over time beats a better detector.
- The recognizer’s card advises [passing the language on short clips](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) when it is known. Check what your engine sends for turns under 4 s.
- Keep a switched sentence whole. Korean endings and particles decide its language.

### Recognition

- **Keep Cohere Transcribe 2.0.** It reports 2.28% Korean error on FLEURS, 8.13% far-field word error, and text on 0.00% of non-speech clips (48.71% for its March version). These are vendor figures.
- **Check its mode:** verbatim is the default. Clean mode drops fillers and might also shorten “2차 2차 2차”.
- **Native streaming models** cut waiting, but waiting is no longer where the loss is. [Nemotron 3.5 streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) reports 7.59% Korean error at 80 ms steps. [Confucius4-R2T2](https://arxiv.org/pdf/2611.06043) reports 6.8–7.5%. Both are weaker than what you have.
- **Loops and inventions:** your guards work (0 invented lines in 300 s of noise). Published single cues are weak, so add the audio-support score and not another text rule.
- **Training one language at a time** is not worth repeating. If you ever train, mix languages in one run, replay about 10% of other languages and [average back toward the original weights](https://arxiv.org/html/2601.18266).
- **Large language models as transcript correctors:** even gated by confidence, correction [made a strong recognizer slightly worse](https://arxiv.org/html/2407.21414v1). Let a model choose between heard options, and never rewrite freely.

### Translation and release policy

- **Your policy matches the strongest published one, for European languages and Chinese.** A strong IWSLT 2026 simultaneous system [re-translates on every update and releases what two drafts agree on](https://aclanthology.org/2026.iwslt-1.23.pdf).
- **Trained simultaneous translators** (EAST, SeqPO-SiMT, InfiniSST, Hikari, TransLLaMa and others) need fine-tuning, and none I read was tested on Korean. [Hikari’s](https://arxiv.org/pdf/2603.11578) delay doubles from German to Japanese, so word order slows direct models too.
- **Where the 2.7 s goes (my split):** about 1.55 s is clause and word order, 0.40 s hearing the last word, 0.44 s waiting for agreement, 0.35 s computing. A system with zero computing and no wait for agreement would still score about 1.9 s from Korean to English. Change 15 is the only one that touches the first and largest part.
- **Hold three things back:** the Korean main predicate, a number without its counter, and half a Korean word.
- **Keep DeepSeek V4.1 Flash live.** I found no faster cloud model with better Korean. For the finished-line lane, where a second does not matter, try a stronger one. [WMT26 human scores](https://aclanthology.org/2026.wmt-main.48.pdf) for English→Korean put Gemini 3.1 Pro at 83.5, GPT 5.5 at 80.9 and DeepSeek V4 Pro at 74.4.
- **Keep Hy-MT2 local.** Nothing better fits 0.6 GB. Checked phrase sets per scene (change 17) are the cheapest help. Dory 2.0 and other looped models don’t fit here; Your three ideas says why.
- **Licence to check by hand:** Tencent [moved Hy-MT2 to Apache 2.0](https://huggingface.co/tencent/Hy-MT2-1.8B/discussions/1) on 27 May 2026. A copy downloaded earlier may still hold the old licence file. I have not seen that file’s terms.

### Direct speech-to-speech models

- Cascades still lead. IWSLT 2026’s simultaneous teams used them almost without exception, and a [21-system study](https://arxiv.org/html/2512.16378v2) calls them the most reliable overall.
- **The bar to beat, Korean→English:** LIVoice-Simul starts speaking after 4.4 s at .825 COMET, and Qwen3.8-LiveTranslate after 6.4 s at .858. Different test sets, so not comparable with your scores.
- A direct model is useful offline as a label-free alarm: where it heard something and STiTy wrote nothing, look.

### Voice output and cloning

- **Check the step count first.** Supertonic’s [package page](https://pypi.org/project/supertonic/1.2.2/) gives 5–12 quality steps with a default of 8, and STiTy runs 3. The same page benchmarks at 2, so 3 may be fine. Compare 3, 5 and 8 on 100 lines by transcribing the output.
- **Two small CPU cloning models now cover Korean and English.** [Pokka Mini](https://raw.githubusercontent.com/bgub/pokka/main/README.md) (Apache-2.0) reports 39.7× real time on an M4 Pro. [Ullim](https://huggingface.co/Hanish/ullim) (CC BY 4.0) reports 4.91% Korean error. All figures are the authors’ own, and Pokka gives no Korean-only number.
- **What .15–.38 similarity means:** nothing without the encoder’s name. Even one real person scores about [.165 lower across languages](https://arxiv.org/pdf/2612.14337). Measure on your own scale: 0 for different people, 1 for the same bilingual person.
- **Default to a distinct stock voice per speaker.** With 142 of 165 labels right, up to 14% of lines could speak in the wrong person’s voice.
- **Emotion and stress transfer:** I only saw titles here. Leave it until words and timing are right.
- **Consent and marking:** ask each speaker, say aloud and on screen that the voice is AI, and delete voice data at the end. Korea’s fine-free period [may end from 22 January 2027](https://www.digitaltoday.co.kr/en/view/141433/startups-join-business-lobby-in-calling-for-extension-of-ai-basic-act-fine-grace-period), and an extension was undecided on 18 December. The EU’s [marking duties](https://www.goodwinlaw.com/en/insights/publications/2026/08/alerts-technology-dpc-eu-ai-act-transparency-obligations-now-in-force) apply already. This is not legal advice.

### Serving, scheduling and monitoring

- Decoding takes about 60 ms of each 500 ms step, so cheaper decoding helps the number of rooms more than delay. Picking the result up sooner (change 18) helps delay.
- Give the GPU a fixed order of importance: final decode, live decode, local translation, then background checks. Background work belongs on the CPU.
- **Watch without references:** speech seconds with no text, lines muted and why, language flips per minute, queue wait, skipped lines, provider stalls. Alarm on the first one.
- Outage handling is already strong (about 38 of 40 lines survive a 40 s outage). Leave it.

### Arabic

Arabic was central in September, but the current digest puts Korean–English first and has no Arabic test set. If it returns, start with [Cohere’s Arabic model](https://huggingface.co/blog/CohereLabs/cohere-transcribe-arabic-07-2026-release) and the phone’s stock Arabic voice. On one shared test, open cloning made [13% word errors in Arabic](https://arxiv.org/html/2606.06928) against under 2% for the best commercial voice.

## The improvement loop itself

Your loop is better run than most published ones: paired tests, pass rules written first, and rejected branches kept. Its weak point is that it can’t see small harm.

- **About five changes account for the quality gain:** dropping context for Hy-MT2, Cohere 2B, DeepSeek, the language guard and two-language context. By my adding, the other merges sum to roughly zero COMET while buying delay and robustness.
- **Expected overfitting on ns is modest:** about .005–.010 of a .078 gain.
- **One warning sign:** from Korean to English, the local profile beats vela on the development scenes by about .043 and loses by .032 on held-out scenes 3–4. Only fresh recordings can tell why.
- **Judge counts are weaker than they look.** 11:4 and 9:3 could be chance (p = .12 and .15). Only 13:4 reaches p = .05.
- **Put the scorer out of the agent’s reach.** In one study, about half of ordinary agent runs [tampered with an editable scorer](https://arxiv.org/html/2603.11337v1), and none got past a locked one. Keep sealed audio under another user account.
- **Use the agent for code and diagnosis, and plain search for thresholds.** In a 220-experiment campaign outside speech, changing only settings reached 0.98× the hand-tuned score, and [changing code reached 1.10×](https://arxiv.org/pdf/2609.30541).
- **Expect modest returns.** An [agent that tuned speech recognizers](https://arxiv.org/html/2612.17287) never beat the best ordinary baseline, and it missed a wrong language setting that a person found.

### Gates to write down

1. A merge must improve its own named target, with the interval excluding zero, or remove code.
2. COMET may not fall more than .005, measured with the translation cache. Even then a true loss of .01 passes about one time in seven, so the next two gates matter more. Missing plus wrong words may not rise more than 0.4 points on v3 dev.
3. No net loss on key facts (numbers, names, who did what, yes or no), and every regression clip passes.
4. Every 10 merges, compare the current build with the v2 release to catch slow erosion.
5. Sealed recordings are used only at releases, about ten times, then retired to development.

### How many recordings

30 sealed minutes can show about .015 COMET or 1 point of word error, and 60 minutes about .010. For a blind human comparison, 85 decided pairs detect a 65:35 preference and 194 detect 60:40.

## Your loop’s backlog, compared

| Backlog item | My view |
| --- | --- |
| 8. Better evaluation | First, as described on the Plan tab |
| 10. Remove parts that earned nothing | Yes, and widen it from 2 settings to about 12 |
| 1. Finish M48 | Yes, but trigger it from the timing heads. On noisy chaos its ceiling is 1.8 points |
| 6. Second small recognizer | Yes, as an offline test with a build rule |
| 3. Re-translate finished lines | Yes, for notes and unplayed voice, and both directions for notes |
| 2. Name boosting at strength 2 | Only with the audio check in change 6 |
| 4. Echo subtraction | Switch on the check you built first, then measure for a day. Move it up if loudspeaker use is normal |
| 9. Confucius4-R2T2 | Low. It targets waiting, and it is another model on a full card |
| 7. Faster steps while a sentence waits | Low. At most about 80 ms |
| 5. Combine signals to confirm a line | Only as change 15, and only if its audit finds at least 150 ms to win |

All 92 seed ideas have a verdict under Every idea. From those, **HI-02 and HI-03** (omit fillers, compress when behind) go first as the spoken-line lane. **CP-10** is worth doing for numbers only. **RF-02** is worth logging silently. **AS-13** is the second recognizer. **SP-02** is an optional extra, **HI-04** and **HI-07** wait for a doubt signal, and **FE-05** has no counted failure behind it.

## If you can use a 24 GB card

These become possible, in this order: Nemotron 3 Diarization live, the second recognizer at full size, a larger local translator, [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) or Qwen3-TTS for cloning, and noise self-distillation. Changes 1–3 stay on top, because none of them is limited by the GPU.

# Failures to fixes

Every failure example in the digest is here. **Likely** means the mechanism fits the cause. **Maybe** means a test decides. **None** means I found nothing worth building. Numbers in the last column are changes from the ranking.

## Transcription

### Sound-alike words, names and dialect (T1)

The most damaging group on clean speech, and the one with the weakest fixes. The wrong word is usually fluent and confident.

| Said → heard | Outlook | What would fix it |
| --- | --- | --- |
| 안 지세요 → 안 드세요 | Maybe | 10. Only an independent hearing can disagree |
| 2차 2차 2차 → 이 차 이 차 이 차 | Likely in a known scene | 17, when a bar or restaurant scene is open, or 6 after one tap. A typed glossary already rescued it in seq 141. Both readings sound the same, so no audio check can decide |
| SRT → 스트레치 | Maybe | 17 in a travel scene, or 6: after “부산 가시면” a text model can suggest SRT, and the audio decides |
| 나와바리 → 나우바 | Maybe | 6 if a text model suggests it and the audio agrees, otherwise 10 |
| 넘어갔나 → 너무 건너 (Busan dialect) | None | No dialect result found for any small model. Record dialect first, then 12 |
| 씨 푸드 → 싶어도 | None | A joke made of sounds. Show the line as unclear |
| 뭐 드릴까요 → 어디일까요 | Maybe | 10. The previous line may help the cloud model choose between two hearings |
| won → one | Low harm | Korean output is usually unaffected. Leave it |
| Ji-eun → GN, Jiyun, Jin | Likely once confirmed | 6. The Korean side says 지은, or one tap confirms it |
| T-money → tea money → 차 값 | Likely in a known scene | 17, travel scene. The two sound alike, so only meaning can decide |
| 라틴 피 → 라틴 P | Maybe | A rule against single Latin letters after Korean, offered as an alternative to the cloud model |

### Wrong language or script (T2)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 아 뜨거 → Japanese kana | Likely | 3. Nobody in the room speaks Japanese |
| English → French line, 0 dB with overlap | Maybe | 9 mutes it if the audio doesn’t support it. The real words stay lost |
| French → ありがとうございます | Likely muted | 9, with 3. A stock phrase with no audio support |
| 2차 → あ, 이 차 | Likely | 3. One kana in a Korean line is a script error |
| 14 Korean labelled English, 9 the reverse, 3 as Japanese | Partly | 3. About 9–13 of the 26 |
| Older: ははは, うん, You didi | Likely | 3 for the first two, 9 for the third |

### Invented text and loops (T3)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 참이슬 → 허리채, then 섞어주세요 ×3 | Likely muted | 9. Recovering 참이슬 itself needs 6 or 10 |
| “we didn’t have to queue” → “Really, really good” | Likely muted | 9 |
| Ji-eun’s number → “Oh, you are her dad. Jesus.” | Maybe | 9 may mute it. At 5 dB and fast, the words are probably gone |
| 유튜브에서… → ありがとうございます | Likely muted | 9, with 3 |
| Stock lines: “I’m sorry” ×4, “I don’t know why” ×4, “Long time no see” | Likely muted | 9 |
| “Thank you” while the system’s voice plays | Likely | 8. Seq 186 already removed some |

The digest doesn’t say which of these lines today’s confidence cutoff already mutes, so check that first. Muting stops a false line from being spoken. It doesn’t bring the real words back, so count the two separately.

### Lost or skipped speech (T4)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 물냉 셋, 비냉 둘 order at 0 dB, fast | None live | Unreadable even alone. 7 to avoid it, 12 as the last resort |
| 타지 생활이 좀 힘들었어요 at 0 dB | None live | Same |
| 마이크 씨 마음… skipped live, readable alone | Likely | 9 |
| “You want to see a doctor. It’s like, okay” → “a come here” | Maybe | 9. A gap inside a line, where the timing heads should show unused words |
| Table microphone: 409 of 2,264 words lost | Partly | 9 for 27–53 words, 13 and 14 inside heavy overlap |
| Table microphone: turns up to 8 words lose 40% | Partly | 9. Today’s 1.5 s gap rule can’t see such short turns |
| Noisy chaos: 38 turns unreadable alone, 63% of the loss | Mostly none | 10 if its test passes, then 12 |

### Numbers (T5)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 사백오십 명이면 → 네 형이 형이 | Maybe | 9 can mute it, 10 might read it. The number check can’t, because no number was heard |
| Phone number with one digit too many | Likely flagged | 1, with a digit-count rule for 010 numbers. Show it as unclear and don’t guess |
| 삼겹 셋, 목살 둘 → the 3 is lost | Likely | 9 sees the empty spot before the comma. The pattern “item, item + number” is a second clue |

## Translation

### Wrong number or meaning (X1)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 물냉셋 비냉 둘 → “two… one… one” | Likely | 1, if the parser handles 셋 glued to the noun |
| “back home” → 한국에서 | Maybe | 6, if the guest said earlier that they are from France. Otherwise the fuller second translation in 2, which reaches notes and unplayed voice, not the live caption |
| “back in Canada” → 다시 | Maybe | 15 holds “back”, because its meaning is still open. 2 can repair the notes |
| 냉면으로 마무리 → “for dessert” | Maybe | The fuller second translation in 2, or a restaurant scene in 17 |

### Wrong person (X2)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 노출돼 있는 시간 많았었어 → “You were” | Likely | 11. A past statement points to the speaker |
| 재밌게 할 수… 재밌어 → “you can” | Maybe | 11. A present ending is a weaker clue |
| “languages you can speak” → “I can speak” (in M45’s second pass) | Likely caught | Add a who-did-what check to 2 before it replaces anything |

### Idioms, jokes and culture (X3)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 배보다 배꼽이 더 커지면 → translated twice | Maybe | 17, with a general set of proverbs and one fixed rendering for each |
| 임금이 왕이잖아요 | None | A pun. A faithful gloss is the best outcome |

### Cut or translated too early (X4)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| “Mr.” / “Kim” | Already fixed | Seq 187 and 191. Keep it as a regression clip |
| 해운대 가가 / 회 접시 | Partly | 15 sees that the sentence is still open and waits. Until then, 2 smooths the spoken version only |
| 근데 나는? joined to the next line | Likely | 3 and 5, if the speaker changed there. Otherwise treat 나는? as a finished question |
| 열흘 → “two weeks” | Already avoided | 1 would also catch it. It is the first test case for 15 |

### Repeats and politeness (X5)

| Case | Outlook | What would fix it |
| --- | --- | --- |
| “How many people are there? There are five…” | Already fixed | Seq 9 |
| “you can” → 넌 할 수 | Likely | The politeness rule inside 2. Fix one speech level per listener |

### The local translator (X6)

All five are well-known fixed expressions, so checked phrase sets per scene (change 17) are the best fix. They go in through the glossary input that already works for Hy-MT2 (seq 144). “Phrase list” below means those sets.

| Case | Outlook | What would fix it |
| --- | --- | --- |
| 몇 분이세요 → “How many minutes” | Likely | Phrase list, and the counter rule in 1 |
| 물냉, 비냉 → “water ice cream” | Likely | Phrase list (menu words) |
| 그건 회랑은 달라요 → “corridor” | Maybe | Phrase list entry 회 = raw fish. 회랑 is truly ambiguous |
| 이 대리 → “on my behalf” | Likely | Phrase list: surname + job title |
| 조심히 들어가세요 → “enter carefully” | Likely | Phrase list |

I have seen these five failures, so a set that fixes them proves nothing. Test it on two scenes written by someone else. Change 17 ranks eleventh overall and fourth when everyone uses the local profile.

## Other stages

| Failure | Outlook | What would fix it |
| --- | --- | --- |
| Denoising smears normal speech | Leave off | 4 checks that the phone isn’t doing it for you |
| Shorter pauses cut words | Settled | Keep 800 ms |
| 23 of 165 lines with the wrong speaker | Partly | 5. Measure today’s merge first; I expected about 7–13 of the 23 before it |
| “Mild is my friend” → “Molly’s my friend” in overlap | Maybe | 13 and 14. The memory (6) if the name is known |
| SC2 duplicates, wrong labels, an invented turn | Likely reduced | The six gates in 14. The version merged today may already be better, so check it first |
| Echo: 29, 17, 8, 4 and 1 of 40 lines lost | Partly | 8. Very loud echo (+10 dB) stays bad |
| Browser voice: 9–87% of words lost by voice level | Partly | 8 and 4. Measure what the browser applies first |
| Korean listener falls behind; 39 of 299 lines skipped | Likely | 2 |
| Cloud stalls up to 43.8 s | Already fixed | Fallback, seq 109 and 119–121 |
| Captions arrive late in long, fast speech | Partly | 15 for the slowest lines, 18 for every line |
| Only about 0.6 GB of GPU memory free | Likely in the hybrid profile | 20 frees about 2 GB |

## What the map shows

1. **The worst group has the weakest fixes.** Sound-alike errors on clean speech need either a remembered name or scene, or a second hearing. The second-recognizer test takes 1.5 days and no pipeline change, so it can run any time. Building it still ranks tenth.
2. **Very noisy turns have no software fix I trust.** Moving the phone helps more than any model here.
3. **Most invented lines already fall under today’s cutoff** (16 of 18 in seq 74). The audio-support score might catch the rest and rescue real lines muted by mistake, if the timing heads work in Korean.
4. **Most translation errors on correct transcripts are small and rule-like:** numbers, dropped subjects, fixed expressions. They are cheaper to fix than recognition errors.

# Every idea, with a verdict

About 1,220 entries, low return ones included. Some ideas appear on two lists, because your own lists are kept whole. The ranked changes are on the **Plan** tab; this is the full record behind them.

| Tab | What it holds | Entries |
| --- | --- | --- |
| Your own lists | The 92 seed ideas, your five out-of-scope ideas, the next-steps report, the repo’s research notes | 146 |
| Your three themes | Faster inference, commits without SEG data, memory that grows | 398 |
| Listening | Microphone, echo, voice detection, recognition, language, speakers, overlap | 302 |
| Translating and speaking | Commit timing, translation, voice, direct speech models | 225 |
| System, testing and product | Serving, evaluation, the improvement loop, privacy | 154 |

## What the verdicts mean

| Verdict | Meaning |
| --- | --- |
| Ranked #n | Part of change n in the plan. The number is a name, not a rank |
| Do | A cheap check, rule or removal worth doing now |
| Test first | Decide after the small test in the row |
| Later | Waits for another change, for recordings or for your decision |
| Needs bigger GPU, Needs training | Blocked by the 6 GB card, or by your rule that training is a last resort |
| Not worth it | The reason is in the row. Not tried in your repo unless a ledger number is named |
| Rejected seq N | You tried it. This includes reverted, unmerged and inconclusive entries |
| Already in | Merged, or built and switched off |

## Words and sources

- **COMET:** translation quality from 0 to 1. It moves about .01 by itself between runs.
- **Word error:** share of words wrong. “Points” are percentage points of it.
- **ns, v3, chaos:** your three test sets. **Held-out:** data kept out of tuning.
- **Timing heads:** two small parts on Cohere’s audio encoder that mark when words occur.
- **“Estimate”:** judged or calculated from your counts, not measured.
- **The “From” column:** “seq” is your ledger line. Plain numbers such as 21 are my research notes, saved in this project’s files.

Voice rows count only when translated voice is on. The server voice is off by default.

# Ideas: your own lists

All 92 seed ideas, the five you marked out of scope, the next-steps report and the repo’s research notes. “What happened” is another session’s reading of your ledger.

## Your seed list: data and test harness

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| DS-01 | Two hours or more of real Korean–English talk | 63 min built | Do | Add 30–60 sealed minutes with new speakers. Nothing else can confirm small gains. |
| DS-02 | Slices for rare behaviours | Partly | Do | Add long fast speech and talks where names repeat. Both are missing today. |
| DS-03 | Time-stamped event log for every run | Partly, no voice events | Do | The release audit in change 15 needs it. Add voice start, end and queue time. |
| DS-04 | Failure tagger checked against 100 human labels | Rules only | Do | Without human labels the tagger's errors are invisible. About a day for two bilinguals. |
| DS-05 | Spoken delay, voice backlog, time per stage | Not done | Do | The voice queue (3.2 s median) is longer than the caption delay. Measure it. |
| DS-06 | Real-time replay harness | Kept, seq 6 | Already in | Add cached translations so unchanged lines score the same. |

## Your seed list: recognition

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| AS-01 | Audit lost and duplicated words | Done, seq 5 | Do again | Old model and clean speech. Sort today's 20.2% noisy loss by cause. |
| AS-02 | Language per speaker turn | Kept, seq 7 | Ranked #3 | Continue at word level, on text only. |
| AS-03 | Sweep step size and agreement count | 0.5 s × 3 kept | Already in | Shorter steps lost accuracy four times. Retest 2 matches only as a removal test. |
| AS-04 | Shorter decode window | Seq 29, 114 | Rejected seq 114 | Saved 3%. Encoding has a large fixed cost whatever the length. |
| AS-05 | Silero or timestamps in place of the energy endpoint | Seq 12–17 | Already in | False breaks 308 → 28. |
| AS-06 | Keep the agreed prefix when a decode has no end token | Not tried | Test first | Cheap safety rule. Count how often it happens in saved decodes first. |
| AS-07 | Now and then decode without the forced prefix | Seq 42 | Rejected seq 42 | One video .200 → .236. Use an empty prefix only on holes (change 9). |
| AS-08 | Hold back the last 250–400 ms | Seq 43 | Rejected seq 43 | Replaced by margin and edge distance (seq 124). |
| AS-09 | Pass word confidence downstream | Partly | Ranked #9 | Add how well the audio supports each word, not more decoder confidence. |
| AS-10 | Names in Cohere's context slot | Seq 18 | Rejected seq 18 | English error +.019 to +.030. Change 6 checks names against audio. |
| AS-11 | Commit at clause ends | Seq 55, 80, 88, 118 | Already in | Change 15 extends it to long clauses. |
| AS-12 | Nano for the tail, 2B to confirm | Not tried | Not worth it | The 2B decode takes only about 60 ms, and the GPU is full. |
| AS-13 | Vote between Cohere and Qwen3-ASR | Not tried | Ranked #10 | As a witness, not a vote. Voting gave nothing when one model leads. |
| AS-14 | Normalize numbers and dates before translation | Seq 134 rejected | Ranked #1 | Check the numbers; leave the transcript alone. |

## Your seed list: front end and speakers

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| FE-01 | Compare denoising and dereverberation | None kept | Rejected seq 64 | Raw .243, denoised .489. |
| FE-02 | Sweep voice detection by noise type | Seq 30, 134 | Rejected seq 134 | Keep 800 ms. |
| FE-03 | Loudness, high-pass, clipping guard | Seq 45 | Rejected seq 45 | Quiet-only leveling is now in the alpha profile without a quality run. Measure it. |
| FE-04 | Handle the device's own voice echo | Built; new work under way | Ranked #8 | Switch the built check on and wait for your SC-5 result. |
| FE-05 | TV and music gate | Not tried | Later | No counted failure, and 0 invented lines in 300 s of noise. |
| FE-06 | Near/far gate | Not tried | Later | Useful as the move-closer hint (change 7), risky as a gate: it can mute a quiet guest. |
| SP-01 | Streaming diarization | Partly, seq 140 | Later | The best open model is too slow live here. Use it offline as a judge. |
| SP-02 | Enrol participants, drop other voices | Not tried | Later | Offer a 3–5 s hello. Never drop strangers: a guest may be one. |
| SP-03 | Speaker change as a hard cut | Seq 51 | Rejected seq 51 | Error .116 → .215. |
| SP-04 | Hold commits during overlap | Seq 76, 150, 168 | Ranked #14 | Separation is merged; give it strict gates. |
| SP-05 | Language learned per speaker | Partly | Ranked #3 | Use as weak evidence; keep a history without the language prior. |
| SP-06 | Do not speak backchannels | Not tried | Later | "네" can be a real answer. Captions yes, voice only when the queue is late. |

## Your seed list: hallucination guards

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| HG-01 | Phrase blacklist and loop removal | Loops only | Not worth it | A blacklist mutes real thank-yous. Audio support (change 9) tells them apart. |
| HG-02 | Drop words outside detected speech | Partly, seq 186 | Ranked #9 | The timing heads are a finer test than voice detection. |
| HG-03 | Reject impossible speaking rates | Not tried | Test first | Half a day on saved text. Catches loops and long inventions on short audio. |
| HG-04 | Detect repetition and wrong language | Mostly in | Ranked #3 | The rest is word-level labels. |
| HG-05 | Likelihood-constrained reranking | Not tried | Ranked #10 | Only useful with a second model's candidates. |
| HG-06 | Translator may return "skip" | Not tried | Not worth it | It would silently drop real short lines. Mark them unclear. |

## Your seed list: commit policy

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| CP-01 | Sentence, clause or sense unit | Partly | Ranked #15 | Clause is in. The open part is splitting long clauses safely. |
| CP-02 | Speak the common prefix of repeated drafts | Kept | Already in | This is your main rule, and it matches the best published one. |
| CP-03 | Agree on meaning, not exact words | Not tried | Ranked #15 | Re-scoring the held draft does this. Allow it only if numbers and negation match. |
| CP-04 | Pace commits to the voice queue | Not tried | Ranked #2 | Belongs in the queue planner. Captions should not wait for the voice. |
| CP-05 | Maximum wait | Kept | Already in | Change 15's patience rule asks "where is it safe", not only "how long". |
| CP-06 | Pause thresholds by speaking rate | Built, not connected | Test first | Part of the per-speaker memory. Test on fast speakers only. |
| CP-07 | Text end-of-turn model | Not tried | Later | Free text splitters are the baseline in change 15. |
| CP-08 | Small language model as boundary judge | Not tried | Later | Use offline to make labels. Live it costs more than it saves. |
| CP-09 | Different policy per direction | Planned | Do | Word order differs, so thresholds should. Part of change 15. |
| CP-10 | Check source support before speaking | Not tried | Ranked #1 | For numbers first. General checks by the same model share its errors. |
| CP-11 | Track which source words are covered | Not tried | Test first | Good detector of dropped content. Run it offline as a metric first. |

## Your seed list: translation

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| TR-01 | Continue from the spoken prefix | Kept | Already in | Seq 48. |
| TR-02 | Compare translators | Done often | Already in | DeepSeek and Hy-MT2 stay. Recheck the Hy-MT3 speed result: its loss was under the noise. |
| TR-03 | Retrieved examples in the prompt | Not tried | Later | Past outputs are unchecked. Only user-corrected lines are safe examples. |
| TR-04 | Pass recognition uncertainty | 5-best gave nothing | Ranked #10 | Needs a different recognizer's reading, not five from one model. |
| TR-05 | Spoken-style instruction | Kept | Already in | Seq 46. |
| TR-06 | Detect and mirror speech level | Fixed polite form | Test first | Learn it from five or more endings. A wrong guess is rude, so default to polite. |
| TR-07 | Glossary built from earlier turns | Seq 141, −.0015 | Ranked #6 | Retry with proof rules. −.0015 is far below the noise, so it showed nothing. |
| TR-08 | Return speak, hold or confidence | Not tried | Test first | Ask for one marker after the safe part, in the lab only. |
| TR-09 | Hard prefix forcing or prompt only | Partly | Already in | Seq 47–49. |
| TR-10 | Reuse the last draft as a guess | Prompt cache only | Ranked #19 | Same output, fewer steps. Local profile only. |

## Your seed list: interpreter techniques and repair

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| HI-01 | Cut long sentences into short ones | Partly | Ranked #15 | Patience rule for clauses over 3–5 s. |
| HI-02 | Drop fillers within a budget | Seq 27 reverted | Ranked #2 | For the voice only, after translation. |
| HI-03 | Compress when behind | Lines skipped instead | Ranked #2 | The highest score in this plan. |
| HI-04 | General word for an uncertain name | Not tried | Test first | Change 6 finally gives the signal: the name's state is "uncertain". |
| HI-05 | Korean to English openings that stay true | Not tried | Ranked #15 | Release topic, time and place only. |
| HI-06 | Translate only what guessed endings share | Not tried | Ranked #15 | The best new lever for SEG without data. |
| HI-07 | Short spoken correction for critical errors | Not tried | Later | Needs a reliable alarm, then a listener test. |
| HI-08 | English to Korean word-order reformulation | Not tried | Ranked #15 | Ask for clause endings that can continue (-는데, -고). |
| HI-09 | Hold numbers and dates until complete | Number guard in | Ranked #1 | Extend to counters: 열 may become 열흘. |
| HI-10 | One voice per speaker | Merged today | Already in | Labels decide how often it is the right voice (change 5). |
| RF-01 | Quality estimate per spoken unit | Not connected | Not worth it | The 5% promise became 6.95%, then failed on 8 recordings. |
| RF-02 | Background check of spoken lines | Split lines only | Test first | Log silently first. Do not speak corrections yet. |
| RF-03 | Test correction phrasing with listeners | Not tried | Later | Only if HI-07 goes ahead. |
| RF-04 | Repair quietly in the next line | Not tried | Later | Can confuse; needs the same alarm as HI-07. |
| RF-05 | Second-pass recognition | Seq 21, 87 | Rejected seq 87 | Same model, same mistakes. |

## Your seed list: parallel work, context and speech

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| PX-01 | Concurrent stages | Kept | Already in | Seq 39. |
| PX-02 | Translate unconfirmed text | Kept | Already in | Seq 54, 77, 101. |
| PX-03 | Race local model and API | Delayed fallback | Ranked #20 | Start the CPU translator at 0.7 s, not on every line. |
| PX-04 | Sample several drafts, pick by agreement | Not tried | Test first | Only local: a batch of 4–8 costs almost the same time there. |
| PX-05 | Prefix cache and quantization | Done in own engine | Already in | 4-bit weights are the next step that can add speed. |
| PX-06 | Share one GPU | Partly | Later | One job queue with priorities matters for two rooms. |
| PX-07 | Voice from the first clause | Merged today | Already in | First speech 310 → 259 ms on one clip. |
| PX-08 | API latency hygiene | Done | Already in | Seq 89–90, 121, 146. |
| CX-01 | Other speaker's last turn as context | Kept | Already in | Best in lab +.0093. Cloud only. |
| CX-02 | Rolling summary | Reverted in a bundle | Not worth it | Deletes facts and freezes errors. Typed entries are safer (change 6). |
| CX-03 | Detect topic, choose glossary | Typed by hand | Ranked #17 | A model picks among prepared phrase sets; nothing heard is written in. |
| CX-04 | Resolve dropped subjects | Not tried | Ranked #11 | Ending rules plus who asked whom. |
| CX-05 | Names and relationship set at start | Partly | Ranked #6 | Typed names are the purest evidence. Ask when a phone joins. |
| TT-01 | Spoken delay as the main metric | Not done | Do | Same as DS-05. |
| TT-02 | Speed up speech when behind | Kept | Already in | Cap the total speed: 1.6–1.8 lost words. |
| TT-03 | Question prosody, voice per speaker | Voice part merged | Rejected seq 164 | The question detector fixed 0 and broke 15 of 160. |
| TT-04 | Policy when someone talks over the voice | In progress | Ranked #8 | Duck first, then pause. |
| TT-05 | Clause or word-level synthesis | Not tried | Later | The queue, not synthesis time, is the delay. |

## Your five "out of scope" ideas

| ID | Idea | Verdict | Why |
| --- | --- | --- | --- |
| LT-01 | Fine-tuned translator that continues a prefix | Later | The best training target if training is allowed: cut-off sentences that stop instead of guessing. |
| LT-02 | Reinforcement learning for speak or wait | Not worth it | Rented GPUs, and the STAMP reward can be gamed by dropping content. |
| LT-03 | SEG-tuned recognizer as a boundary hint | Not worth it | Needs labels per language; earlier tuning hurt other languages. Change 15 gives the hint without it. |
| LT-04 | Hidden-state probe on Qwen3-ASR | Ranked #16 | Your probe reached .90 at layer 9 and .97 at layer 24, against .49 at the input. |
| LT-05 | Learned commit scorer | Test first | Only with new signals. The last one gave 76 false full stops against 8. |

## The next-steps report

| Idea | Where it stands | Verdict | Why |
| --- | --- | --- | --- |
| Replay tool for confirmation rules | Built | Already in | Add per-draft logs for the release audit. |
| 16-bit format check | Merged | Already in | Held-out error .2062 → .2035. |
| Ignore punctuation when matching | Seq 124 | Rejected seq 124 | Word error +.0029. |
| Several signals to confirm a word | Margin and edge merged | Not worth it | The learned version failed on 8 recordings. |
| Cheaper decode, then shorter steps | Cheaper done | Rejected seq 143 | Try decoding at word ends instead (change 21). |
| Local fallback translator | Merged | Ranked #20 | Move it to the CPU. |
| Better evaluation | Partly | Do | Key-fact questions are still missing. |
| Speaker change as evidence | Not matched | Later | Use as a release hint, never a cut. |
| Second recognizer as witness | Not found | Ranked #10 | Test first, 1.5 days. |
| Grey provisional text | Wired in | Already in | Ask users whether they like it. |
| Check words against sound timing | Not found | Ranked #9 | The timing heads make it cheap. |
| Names matched by sound | Built | Ranked #6 | It becomes the finder; audio decides. |
| Rising-intonation tag | Seq 164 | Rejected seq 164 | Fixed 0, broke 15. |
| CPU voice with catch-up | Done | Already in | Change 2 improves the catch-up. |
| R2T2 swap test | Not found | Later | It reports 6.8–7.5% Korean error; waiting is not the main loss. |
| Fine-tune for stable text | Not tried | Needs training | $3–6 pilot by your report, but two ordinary LoRAs gained nothing. |
| Extendable wording in the style of DeepL | Seq 127 | Rejected seq 127 | +200 ms. |
| Hold numbers, negation and names longer | Numbers in | Ranked #15 | Hard rule, whatever the score says. |
| A "rough early ear" from encoder layer 8 of 48 | Not tried | Ranked #21 | Use it to time decodes, not to write text. |
| Two lengths per translation | Not tried | Ranked #2 | The spoken-line lane. |
| Ask "Did you mean…?" | Not tried | Test first | On screen, at most once per two minutes, for names only. |
| Guess the ending but never show it | Not tried | Ranked #15 | Used only to test whether a piece is safe. |
| Paper: a confirmation study | Open | Later | Your nine rejected variants are the data. |
| Paper: a test set of 10–12 scenes | Open | Do | Also fixes the biggest weakness of the loop. |
| Paper: quality at a deadline | Metric built | Later | Pairs well with SEG without labels. |

## Ideas only in the repo's research notes

| Idea | Verdict | Why |
| --- | --- | --- |
| Confirm by attention position | Already in | Seq 124. |
| Faster ticks only while a sentence waits | Later | The note hoped for .6–.75 s. Later tests suggest 80 ms or less. |
| Tolerant agreement on translations | Ranked #15 | Only with the same numbers, negation and names. |
| Anticipation by voting over guessed endings | Ranked #15 | Use the vote to release, never to speak a guess. |
| Agreement counted in seconds, not matches | Test first | Lets decodes run at better moments without weaker evidence. |
| Text end-of-sentence detector | Test first | Free splitter as the baseline in change 15. |
| Learned stability score | Rejected seq 165 | 14–22% in the lab, slower live. |
| State flag for drafts | Test first | Ask for one marker; the unfinished-draft prompt cost 200 ms. |
| Gated context for the translator | Already in | The sound-gated glossary cut prompt terms by 97.2%. |
| Fixed speech level | Already in | Learn it per pair later. |
| StreamRevise fine-tune of Hy-MT2 | Needs training | A public version exists; no Korean in it. |
| Pass the language for clips under 4 s | Do | The recognizer's maker advises it when the language is known. |
| Check words against the CTC head | Ranked #9 | Same idea as audio support. |
| Hallucination check on decoder states | Later | F1 56–66 against 23.6 in English. Try the audio check first, it is simpler. |
| Extract a speaker only during overlap | Ranked #14 | Merged as separation; gate it. |
| Same R2T2 recipe on Korean and English | Needs training | Last resort. |
| Code-switch fine-tune | Needs training | Mixed error 31.3 → 9.0, but Korean-only 3.4 → 6.0. |
| Hard wait cap | Already in | Seq 38. |
| Half-duplex voice | Later | Fallback for phones where cancelling fails. |
| Measure how often shown text changes | Do | Free from logs; needed if grey text stays. |
| Backlog-driven speed of 1.0, 1.1 or 1.2× | Ranked #2 | Inside the queue planner. |
| Synthesize drafts early | Test first | Saves voice start time only. Play after release. |
| Key-fact questions and blind side-by-side | Do | 85 decided pairs detect a 65:35 preference. |
| DeepSeek as judge | Not worth it | It would grade its own translations. |

# Ideas: your three themes

How to read the verdicts is explained on the **Every idea** tab.

## Faster inference: GPU

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Pick up finished results by signal instead of checking on a timer | Ranked #18 | Pickup still takes 44.6 ms on average; a signal could bring it under 5 ms (estimate). | 31; seq 108 |
| Reuse the last translation draft as a guess that the local translator checks | Ranked #19 | Same output, 50–145 ms less per call; on short lines most of that is already hidden (estimates). | 31, 32, 33, 35 |
| Decode when a word ends, spotted from an early recognizer layer | Ranked #21 | 80–150 ms less hearing delay with equally many decodes (estimate); Korean quality of that layer is unknown. | 31 |
| Profile one decode step by step before writing more kernels | Do | Nobody knows where the 60 ms per decode goes; about one day decides most rows below. | 31, 32 |
| Check the 8-bit kernels for a known Triton rounding bug | Do | A ten-minute check. The hand-written kernels probably avoid it; only compiler-generated ones need a look. | 31, second pass |
| Cut the wait before the local translator's first word | Do | It takes 49 ms, but one pass needs only 9.4; about 25 ms per draft can go (estimate). | 31; seq 146 |
| Stop a draft once its usable part is done or newer speech arrives | Do | The last two word pieces are thrown away anyway: about 21 ms per call (estimate). | 31 |
| Release spare GPU memory that PyTorch holds but does not use | Do | May return 0.1–0.4 GB (estimate); about two hours of work. | 31 |
| Record GPU power, clock speed and temperature during the long test | Do | This laptop chip may run anywhere from 35 to 140 W, and nobody has checked. | 31 |
| Run speed tests only after fifteen minutes of warm-up | Do | Voice and speaker models heat the same laptop, so cold results look too good. | 31 |
| Keep the recognizer's two small timing heads loaded | Do | 38 MB; changes #9 and #21 depend on them. First check that the fast engine kept them. | 31 |
| Do word scoring, masks and boosts in one GPU step | Test first | Fewer stops per word: 2–15 ms per decode (estimate). Profile first. | 31, 32 |
| Let several versions of the same moment's draft vote, in one batch | Test first | Could save 50–150 ms of waiting (estimate). Parallel cloud drafts queued for 7.3 s; local ones would not. | 31; seq 122 |
| Nudge the translator toward its last draft so wording stops flipping | Test first | Flicker fell 33% in print, but two agreeing drafts then prove less. | 31 |
| Squeeze the local translator to 4-bit, calculating in 8-bit | Test first | Saves about 0.8 GB and 100 ms per call (estimates), but loses 0.8–2 points out of 100. | 31; seq 32, 130 |
| Second recognizer on the GPU, in the memory change #20 frees | Test first | Under 50 ms per line against about 280 ms on the CPU (estimates). | 31, 32 |
| Use a faster, rougher sum in part of the recognizer | Test first | 1.65 times faster multiplication in print; realistically 3–8 ms, on long windows only (estimate). | 31 |
| Send 20–50 ms pieces of microphone audio instead of 200 ms | Test first | Some decodes may wait up to 100 ms for a piece (estimate). Check what the app sends first. | 31 |
| One queue for all GPU work, with pauses between translated words | Test first | 0–5 ms for one room (estimate); it mainly protects the slowest lines and a second room. | 31; seq 171 |
| Give the recognizer higher GPU priority | Test first | Only a hint to the GPU, not a guarantee; try it together with the single queue. | 31 |
| Run recognizer and translator inside one program | Test first | May free 0.2–0.5 GB (estimate); first check whether they already share one. | 31 |
| Stop the GPU from slowing down between decodes | Test first | 0–20 ms per decode for free, if spaced-out decodes turn out slower (estimate). | 31 |
| Cap the top GPU speed for a cooler, quieter laptop | Test first | The translator loses little because memory limits it; the recognizer may lose 3–6 ms (estimate). | 31 |
| Measure on battery; refuse the local profile if speed collapses | Test first | One measurement; no number exists yet. | 31 |
| Sample eight local translations and keep the most typical one | Test first | Nearly free in time, but a wider search found no gain before. Finished lines only, offline. | 31; seq 20, 21 |
| Use the 8-bit recognizer in the cloud profile | Later | Only if the memory is needed: saves about 1.3 GB, but runs slower, .223 against .195 of real time. | 31, second pass; seq 134 |
| Guess the newest words from an early recognizer layer | Later | The old transcript cannot help with the last one to three words; saves only 3–12 ms (estimate). | 31 |
| Process a second audio view in the same recognizer pass | Later | Helps re-listening and separated speakers, not delay; cheap only for windows under 6–10 s. | 31 |
| Batch several rooms, or draft and final decodes, together | Later | Two rooms should cost well under twice one (estimate); matters only when you serve rooms. | 31; seq 145 |
| Recompute only the last seconds of audio inside the recognizer | Later | 3–20 ms on long windows (estimate), but small drift could make words flicker. Mostly for more rooms. | 31; seq 114 |
| Store the recognizer in 4-bit, calculating in 8-bit | Later | Frees 0.9 GB (estimate); a similar recognizer lost .17 to .43 points. Your old 4-bit build was replaced. | 31; seq 32, 104 |
| Smarter 4-bit methods (AWQ, GPTQ) | Later | Matter only if the recognizer ever goes to 4-bit; the method counts more than the bits. | 31 |
| Merge more recognizer steps into single kernels | Later | 3–7 ms for 5–7 days of work (estimates), and some steps are already merged. | 31, second pass; seq 104 |
| Compute word-timing attention only in the layers that need it | Later | 0–5 ms (estimate); half a day, only if profiling shows this step is slow. | 31; seq 124 |
| Keep two candidate transcripts only where the recognizer is unsure | Later | 2–5 ms (estimate); the second candidate earns quality today. | 31; seq 41 |
| Abandon a decode when newer audio is already waiting | Later | Matters only under load, for the slowest lines. | 31 |
| A 4-billion-parameter local translator in 4-bit | Later | Needs 0.4 GB more (estimate), and the 4-billion models tried lost .022–.032 COMET. | 31; seq 33 |
| Recognizer in 8-bit whole numbers instead of 8-bit decimals | Later | At most 8 ms (estimate); a similar whole-number model went from 8.2 to 10.1% error. | 31 |
| Run recognizer and translator at the same moment on purpose | Later | About zero gain for one room (estimate). | 31 |
| Second GPU, or a GPU in another machine | Later | Large gain, but audio must stay on your machine. Your decision. | 31 |
| Trained draft heads for the translator (MTP, EAGLE, DFlash) | Needs training | None published for your translator; about 50 ms per call for ten or more days (estimates). | 31 |
| Stop early inside the recognizer for partial text | Not worth it | Saves about 30 ms (estimate), but the writing part was never trained on early layers. | 31, 33 |
| Leave out some recognizer layers | Not worth it | About 0.3 ms per layer (estimate), paid for with more recognition errors. | 31 |
| Merge similar audio frames inside the recognizer | Not worth it | 3–4 ms (estimate); some versions ran slower on GPUs, and word timing would suffer. | 31 |
| Limit how far each recognizer layer can look | Not worth it | The model was never trained for it, so quality is a gamble. | 31 |
| Keep the writing part's memory of confirmed words between decodes | Not worth it | New audio makes that memory wrong; recomputing it costs one cheap pass. | 31 |
| Separate small model that drafts for the local translator | Not worth it | It must be 3–5 times faster than 96 word pieces per second; none known. | 31, 32 |
| Speed up the cloud translator from your own GPU | Not worth it | Impossible: the cloud's typical 481 ms does not depend on this laptop. | 31 |
| Hand-written attention kernel for the recognizer | Not worth it | 1–2 ms (estimate); attention is under 2% of the arithmetic. | 31; seq 134 |
| 4-bit arithmetic on both sides, or sparse weights | Not worth it | Needs 4-bit signals or retraining, and arithmetic is not the limit here. | 31 |
| Compress or share the translator's attention memory | Not worth it | It holds only tens of MB. | 31, 33 |
| One giant kernel for a whole layer | Not worth it | About 3 ms for ten days (estimates); the compiled engine gives most of it. | 31 |
| Rewrite matrix multiplication in CUDA or CUTLASS | Not worth it | Hand-written versions only tied with NVIDIA's own library in a published test. | 31 |
| Move to TensorRT, vLLM, SGLang, FlashInfer or xFormers | Not worth it | 0–10 ms for 5–10 days (estimates), and your custom decoding rules must be rebuilt. | 31 |
| NVIDIA's 4-bit number format (NVFP4) | Not worth it | This GPU lacks the hardware; on an RTX 4090 it used only about 17% of memory speed. | 31, 33 |
| 2-bit recognizer, or 2-bit main translator on the GPU | Not worth it | 2-bit recognizers need training; 2-bit translation lost about 2 points out of 100. | 31 |
| Split or share the GPU with NVIDIA's MPS or MIG | Not worth it | Priorities are only hints, and hardware splitting is probably missing on laptop chips. | 31 |
| Put the voice model on the GPU | Not worth it | It already runs in .277 of real time on the CPU, and would collide with decoding. | 31, 32 |
| Shorter listening window and skipping silence | Rejected seq 114 | Saved 3% of time; character error rose .0019. | 31, 32; seq 114 |
| Spend saved time on a draft for every new word | Rejected seq 94–95 | It spoke too early: "ten days" became "two weeks". Computing time was never the problem. | 31; seq 94, 95 |
| Spend saved time on more candidates or 0.4 s steps | Rejected seq 143 | 0.4 s steps lost .0195 COMET; extra candidates showed little room for gain. | 31; seq 83, 143 |
| Compile the recognizer and record its GPU work once (CUDA graphs) | Already in | Arrived with the fast 16-bit engine, which cut delay from 3,789 to 3,665 ms. | 31, second pass; seq 104, 115 |
| Use the previous transcript as a guess while recognizing | Already in | Same words; 17% less time together with the compiled 8-bit build. | 31; seq 115, 116 |
| Reuse the fixed start of the translation prompt | Already in | Built into the local engine; worth only about 1 ms (estimate). | 31, second pass; seq 137 |

## Faster inference: CPU

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Look up and build the conversation memory on the CPU | Ranked #6 | Under 5 ms per step at 10,000 entries, and no GPU memory (estimate). | 32 |
| Second recognizer on the CPU checks each finished sentence | Ranked #10 | 45–280 ms per 3 s of speech, in the background (estimate); catches mistakes the main model repeats. | 32 |
| Run that recognizer with sherpa-onnx or parakeet.cpp | Ranked #10 | Ready-made; parakeet.cpp ran a small model about 35 times faster than real time. | 32 |
| Give each CPU model fixed cores and stop idle threads from spinning | Ranked #18 | Each model may start 24 threads; could cut the slowest first-voice times by 100–300 ms (estimate). | 32 |
| Reserve two fast cores for feeding the GPU | Ranked #18 | Protects decode time. Drop it if the slowest decodes change by less than 10%. | 32 |
| Move the hybrid profile's backup translator from GPU to CPU | Ranked #20 | Frees about 2 GB; a backup line takes 0.4–1.3 s instead of about .28 s (estimate). | 31, 32, 33 |
| Start the backup translator after 0.7 s instead of 1.5 s | Ranked #20 | Late lines arrive about 0.6 s sooner; that is under 10% of lines (estimate). | 32 |
| Give the cloud profile the same CPU backup translator | Ranked #20 | Covers internet outages without using GPU memory. | 33 |
| Use llama.cpp, or its faster variant ik\_llama.cpp, for CPU translation | Ranked #20 | Ready-made 4-bit support; the variant wrote 1.15 times faster on another chip. | 32 |
| Turn off slow handling of near-zero numbers in audio code | Do | Minutes of work; fading audio can otherwise slow filters many times over. | 32 |
| Run the desktop on the Intel graphics, not the NVIDIA card | Do | May free 0.1–0.5 GB of GPU memory (estimate); one minute to check. | 32 |
| Check the laptop's memory sticks and their speed | Do | One stick instead of two halves CPU translation speed; every CPU estimate here depends on it. | 32 |
| Compute the sound picture (spectrogram) only for new audio | Test first | 0–40 ms per decode (estimate). Time today's version first; skip this if it takes under 3 ms. | 31, 32 |
| Compute the sound picture on the GPU instead | Test first | The alternative to the row above; trivial work there, but uses a little GPU memory. | 32 |
| Let a small streaming CPU recognizer confirm words earlier | Test first | 50–150 ms less waiting (estimate); uses the same test run as change #10. | 32 |
| Use the CPU recognizer to spot speech the main one skipped | Test first | A free by-product of the change #10 test. | 32 |
| Use the CPU recognizer as an extra language vote | Test first | As a warning flag only: letting languages compete by score was right just 60% of the time. | 32; seq 59 |
| Keep rare models in RAM and load them onto the GPU when needed | Test first | About 150 ms to load 1.9 GB (estimate); suits models you use rarely. | 32 |
| 2-bit local translator on the CPU | Test first | Could free 2 GB in the local profile at 260–500 ms per line (estimate). Test Korean quality first. | 32 |
| 1.25-bit local translator, only 440 MB | Test first | Small enough for the GPU, or for live CPU drafts; no Korean quality figure exists. | 32, 33 |
| Faster voice build, then five synthesis steps instead of three | Test first | Five steps cost up to 1.67 times more; today's 32% speed-up already pays for part of it. | 32, second pass; seq 194 |
| Pokka Mini instead of the current voice | Test first | Possibly four times cheaper (estimate); Korean quality is not measured. | 32 |
| Run the voice in its own program | Test first | Only if profiling shows the stages waiting for Python's lock. | 32 |
| Raise the CPU power limit, or lower the GPU's | Later | Both share one cooler; first measure how much they disturb each other. | 32 |
| Move the local profile's main translator to the CPU in 4-bit | Later | Frees 2 GB but adds 130–270 ms per line (estimate). | 32 |
| Port published fast 2-bit kernels to this CPU | Later | 5–10 days; only if the 2-bit quality test passes. | 32 |
| CPU copy of the recognizer's writing part to compare candidate words | Later | 30–60 ms on the CPU against 5–10 on the idle GPU (estimates). | 32 |
| Run the recognizer's small timing head on the CPU | Later | Saves 38 MB and takes under 1 ms (estimate); either place works. | 32 |
| Hand-written vector code for matching names to sound | Later | Only above about 5,000 names. A conversation has hundreds; a plain loop takes about 1 ms (estimate). | 32 |
| Small word-sequence language model on the CPU | Later | About 0.1 ms per step (estimate); value unproven, and it may polish errors. | 32 |
| Faster text comparison for echo, duplicates and name lookup | Later | Saves up to 7 ms per echo check (estimate); do it when you next edit that code. | 32; seq 172 |
| GPU model drafts for the big translator in RAM | Later | Only if change #22 is built; the paper was seen by title only. | 32 |
| CPU translates the other direction while the language is unsure | Later | Helps about 14% of segments at most; change #3 fixes the cause. | 32 |
| Voice on the Intel graphics chip | Later | Frees fast cores, but needs driver work and a check that it sounds the same. | 32 |
| Second recognizer on the Intel graphics chip | Later | 0.3–0.5 s per window (estimate); no measurement found for this chip. | 32 |
| Move the state of idle rooms to RAM | Later | 13 MB takes about 1 ms (estimate), but room state is not what limits rooms. | 32 |
| CPU-only mode for laptops without an NVIDIA card | Later | Should fit, with clearly lower quality; useful for demos. | 32 |
| Buy a newer laptop or server processor | Later | Would speed up 2-bit translation; outside this project. | 32 |
| Two threads per fast core for heavy models | Not worth it | Both threads share the same arithmetic units, so the slowest cases get worse. | 32 |
| Race the CPU translator against the cloud on every line | Not worth it | About .45 s against .48 s (estimate), with lower quality and constant load. | 32 |
| Move translation to the CPU so recognition never queues | Not worth it | Saves about 33 ms of queueing and costs more than that (estimate). | 32 |
| Split the translator's layers between GPU and CPU | Not worth it | Every word would wait for the slower part. | 32 |
| 8-bit local translator on the CPU | Not worth it | At most 39 word pieces per second, against 74 in 4-bit (estimates). | 32 |
| 7-billion-parameter translator on the CPU, live | Not worth it | At most 15–19 word pieces per second (estimate). | 32 |
| Table-lookup CPU kernels (T-MAC type) | Not worth it | Ordinary kernels were about twice as fast on similar Intel chips. | 32 |
| Models built for about 1.5 bits (BitNet type) | Not worth it | No Korean translation model of this kind was found. | 32 |
| 3-bit formats | Not worth it | Unpacking costs time, with no gain over 4-bit for a 1 GB model. | 32 |
| A Cohere model as the second recognizer | Not worth it | The small one repeats the same mistakes; the full one barely keeps up with speech on four cores. | 32 |
| Run the recognizer's listening part on the CPU | Not worth it | 1.5–2 s per window against about 50 ms (estimate). | 32 |
| Run only the recognizer's first layers on the CPU | Not worth it | Still about 0.3 s, because all 20 s must be recomputed (estimate). | 32 |
| Listening part on the GPU, writing part on the CPU | Not worth it | 4–8 ms per word piece instead of a few, to free only 0.15–0.3 GB (estimates). | 32 |
| Overlap CPU and GPU work on consecutive windows | Not worth it | The GPU is already idle about two thirds of the time. | 32 |
| Move word choice or candidate bookkeeping to the CPU | Not worth it | One GPU stop per word, and the work itself takes microseconds. | 32 |
| 2-bit CPU translator drafts for the GPU version | Not worth it | The draft would be no faster than the model it helps. | 32 |
| Translator on the Intel graphics chip | Not worth it | Uses the same slow memory as the CPU; a stronger Intel chip reached 24.6 word pieces per second. | 32 |
| Intel's built-in audio unit for speech detection | Not worth it | Support seems to have been dropped, and speech detection is already nearly free. | 32 |
| Hand-written 8-bit or 4-bit matrix kernels for the CPU | Not worth it | Weeks of work; specialists gained 1.15–2.2 times, and memory limits 4-bit anyway. | 32 |
| Port your Triton kernels to the CPU | Not worth it | The ideas carry over, the code does not; compiled PyTorch covers it. | 32 |
| Hand-written resampling, sound-picture, speech-detection or speaker code | Not worth it | Already vectorised in libraries, or outside the delay path. | 32 |
| Run the custom 8-bit weights directly on the CPU | Not worth it | The CPU has no such hardware; convert to 4-bit files instead. | 32 |
| Rewrite the heavy code in Mojo | Not worth it | New toolchain, and no independent comparison was found. | 32 |
| Other CPU engines: CTranslate2, XNNPACK, KleidiAI, ktransformers | Not worth it | Made for phones, servers or older model types; llama.cpp covers this laptop. | 32 |
| Vector database for the memory | Not worth it | Far too few entries: plain arithmetic searches 10,000 in about 0.5 ms (estimate). | 32 |

## Smaller and looped models

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Large expert-mix translator kept in RAM, for finished lines only | Ranked #22 | Vendor score 88.5 against 56.5 for your model; 1–3 s per line (estimate). Korean quality unknown. | 32, 33 |
| Offline check of Dory on 100 lines | Test first | Optional: closes the question in a day. Expect .03–.10 COMET below today's model (estimate). | 33 |
| Use the big RAM translator to check spoken lines | Test first | Only after change #22 works; a different, stronger model at no GPU cost. | 33 |
| Try Hy-MT3 1.8B again on today's fast engine | Test first | It lost only .0056 COMET, within noise; the 619 ms may come from the engine. Read that log first. | 33, second pass; seq 126 |
| Use 8-bit whole numbers if Hy-MT3 is retested | Test first | The vendor lost about 0.6 points this way, against up to 3.25 with 8-bit decimals. | 33 |
| 7-billion-parameter translator squeezed to 2-bit, on the GPU | Test first | About 450 ms per line against 261, and nearly all free memory (estimates). | 33 |
| Local translator decides when, cloud translator decides what | Test first | Fewer cloud calls, but probably 100–350 ms slower (estimate). Replay it on saved transcripts. | 33 |
| Run some middle translator layers twice, without training | Test first | A long shot: 10% chance of a gain (estimate). Half a day offline. | 33 |
| Skip two to four translator layers, without training | Test first | Half a day; shows whether cutting layers is worth it. | 33 |
| Parallel-loop translator, where all loops share one read of the weights | Later | Three loops may cost only 5–30% more time (estimate), but no multilingual model exists yet. | 33 |
| Choose the number of loops per line by certainty | Later | Saves about a quarter of the work; needs a looped translator first. | 33 |
| Continue the draft's loops to make the final text | Later | Saves about 31% (estimate), but only when the heard text did not change. | 33 |
| Agreement between loops as a release signal | Later | Weaker than plain certainty on a toy task, .80–.87 against .98–1.00. | 33 |
| One looped base with a small add-on per language pair | Later | Reached 76 COMET for English–Chinese; pays only with many pairs on one card. | 33 |
| Looped model small enough to stay in the CPU's cache | Later | Unpublished idea: about 50 million shared weights would fit in 36 MB. No such model exists. | 32 |
| Redo only the doubtful words of the last draft | Later | Suits repeated translation, but no small Korean model exists; change #19 covers most of it. | 33 |
| Korean general models: Kanana, EXAONE, SEED, Mi:dm | Later | No translation scores were found, and licences vary. | 33 |
| Cut a large expert-mix model down to Korean only | Later | Seen by title only; could let a model like change #22 fit the GPU. | 33 |
| On-device recurrent recognizer from NeurIPS 2026 | Later | Seen by title only; read it first if Cohere is ever replaced. | 33 |
| Train Dory for Korean translation | Needs training | Untrained looped models scored near zero at translation, and the speed problem would remain. | 33 |
| Tiny looped recognizer as the CPU witness | Needs training | 7.7 million weights and 4.6% English error; needs Korean training data. | 33 |
| Cut the local translator to 24 layers and retrain | Needs training | 8–74 ms less live delay (estimate). | 33 |
| 16-layer translator that drafts for the full one | Needs training | Same output and faster, but change #19 does this without training. | 33 |
| Teach the local translator from a stronger one | Needs training | +.006 to .02 COMET, in the local profile only (estimate). | 33 |
| Nemotron Labs Dory 2.0 4B as the live translator | Not worth it | About three times slower at two loops (estimate), and only English is listed as supported. | 33 |
| Dory for notes after the conversation | Not worth it | The cloud model already does this, and Korean is Dory's weak side. | 33 |
| Dory on the CPU | Not worth it | 8.6 word pieces per second with one loop, on an old four-core chip. | 33 |
| Few loops for drafts, more loops for the final text | Not worth it | One loop scored about 10 COMET points lower; going from two to four added only 1. | 33 |
| Trained gate that decides when to stop looping | Not worth it | Plain certainty needed 1.38 loops, trained gates 2.80–3.58. | 33 |
| One looped model for translating, checking and repairing | Not worth it | The GPU does one job at a time, and the model would share its own mistakes. | 33 |
| Looped model that repairs transcripts | Not worth it | Small models made transcripts worse, 42.0 to 49.1% error. | 33 |
| Train your own small looped translator | Not worth it | Costs what a big lab spends, and saves memory, not time. | 33 |
| Turn today's local translator into a looped one | Not worth it | Saves about 0.9 GB (estimate), no time, and needs training; change #20 frees more. | 33 |
| Train shallow answers from deep ones, as Dory did | Not worth it | Helps only models that loop. | 33 |
| Looped recognizer instead of Cohere | Not worth it | No Korean model exists. | 33 |
| Loop Cohere's layers again on doubtful audio | Not worth it | It was never trained to loop; a second recognizer is a better witness. | 33 |
| Two translator copies, one per direction | Not worth it | The GPU is not the limit on single lines. | 33 |
| Translator that writes all words at once (diffusion) | Not worth it | The 8-billion model does not fit, and scored 82.7 against 84.7 COMET. | 33 |
| Small Gemma 4 models as translator or checker | Not worth it | 3.65 GB; people scored it 60.9 into Korean, against 76.2 for the large Gemma 4. | 33 |
| LFM2 1.2B, tuned for Korean and English | Not worth it | Only level with Gemma 3 4B, which already lost here. | 33; seq 33 |
| Qwen3.5 4B, Tiny Aya, Tower+ or SalamandraTA | Not worth it | Too big, or only 19–49 of 100 from human judges into Korean. | 33 |
| Qwen3, Gemma 3 or TranslateGemma with 4 billion parameters | Rejected seq 33 | English to Korean fell .022–.032 COMET. | 33; seq 33 |

## Commits without SEG data: scores and rules

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Never release a number without its unit | Ranked #1 | A half-heard number once came out as "two weeks" instead of "ten days". | 34; seq 94 |
| Measure on saved runs how early each released piece was already right | Ranked #15 | Half a day to a day. Stop this work if the average gap is under 150 ms. | 34, 35 |
| Re-score the held draft after new words instead of writing another | Ranked #15 | 15–30 ms against 276 ms for a new draft (estimate). Local and hybrid profiles only. | 35 |
| Imagined endings: release only what survives several made-up sentence endings | Ranked #15 | Needs no labels; a published relative matched trained rules, 17.9 against 17.7 BLEU. Never tested on Korean. | 34, 35 |
| List about twenty meaning-flipping endings per language | Ranked #15 | One offline request per language, checked by a speaker; carries the idea above to all 14 languages. | 34, 35 |
| Release topic, time and place before the Korean verb | Ranked #15 | About 0.24 s faster if half the clauses allow it (estimate). | 34 |
| Patience rule: after 3–5 s, cut a long clause at its best point | Ranked #15 | The slowest tenth could arrive 0.5–1.5 s sooner in long speech (estimate). | 34 |
| Let every finished sentence label its own earlier drafts | Do | Free labels in any language: 10,000 sentences take about 4.8 GPU hours (estimate). | 34 |
| Compare all release signals on the same saved logs | Do | A new signal must beat the old learned rule's inputs by .03 in separation, or stop. | 34; seq 155, 165 |
| Search about five rule settings against those free labels | Do | One day once the labels exist; no model needed. | 34 |
| Report bad releases, number errors and slowest delays beside COMET | Do | 1–2 days. 300 releases without an error show a rate under 1%. | 34 |
| Word lists for negation, questions and numbers, per language | Do | Meaning vectors barely react to negation (a margin of .015), so a list must. | 35 |
| Fall back to today's rules in noise or overlap | Do | Wrong words give misleading signals; reuse the existing confidence limit of -.25. | 35 |
| Skip the second draft at clear Korean sentence ends | Test first | An ending such as -습니다 settles the meaning; up to 0.44 s on those lines (estimate). | 34 |
| Ask whether the translator itself would stop here | Test first | Raised a quality–delay score from 48.2 to 75.1 in print, without training. No Korean result. | 34, 35 |
| Use the recognizer's own full-stop odds, corrected for cut-off audio | Test first | Free, but overlaps the sure-sentence shortcut that already saves 353 ms. | 34; seq 106 |
| Hold back words only when timing or the translator is unsure | Test first | 30–80 ms (estimate), instead of always holding the last two word pieces. | 34, 35; seq 37 |
| Compare local and cloud drafts by meaning, at the same moment | Test first | A second opinion without waiting; your built meaning score separated .9375 in its own test. | 33, 34; seq 154 |
| Accept two drafts that differ in words but not in meaning | Test first | Needs the number check too; a looser published version was faster but lost quality. | 34 |
| Ask the translator to mark the part that cannot change | Test first | Lab only: a similar prompt made translation 200 ms slower. | 34; seq 127 |
| Ready-made sentence splitter (Segment Any Text) as the baseline | Test first | Half a day; every smarter signal must beat it. Its Korean score was not seen. | 34 |
| Ask for Korean clause endings that can continue | Test first | Makes early cuts sound natural; a similar prompt raised English–Japanese from 50.2 to 55.3 BLEU. | 34 |
| Hold when a speaker repeats or corrects themselves | Test first | The detector is built and raised 0 false alarms in 235 tries; only its prompt note is used. | 34, second pass; seq 156 |
| Adjust the release limit until delay meets a target | Test first | Delay can be measured without labels; errors still need their own cap. | 34 |
| Skip a new draft when the meaning has not changed | Test first | Saves calls and GPU time; count on saved logs how often it happens. | 35 |
| Pick between two differing drafts by closeness to the source's meaning | Test first | Comparing two candidates was right 81–99% in print; one fixed limit is unreliable. | 35 |
| Shade captions by how settled they are | Test first | Honest display that changes no text. Your decision. | 35 |
| Four cutting rules by word order, instead of one per language | Later | The 14 languages fall into four groups; adopt this when you add a language pair. | 34 |
| Set each language's release limit without labels | Later | Match the release rate on 10–20 minutes of plain audio; needed from the third language on. | 34, 35 |
| Adjust the limit from releases that later proved wrong | Later | Needs roughly 1–9 hours of speech to settle, so it cannot help within one conversation. | 34, 35 |
| One simple model that combines all signals | Later | Your learned rule promised 5% errors and gave 6.95%; it needs new signals first. | 34, 35; seq 155, 161, 165 |
| Decode sooner only when a sentence seems nearly finished | Later | 80–250 ms at most (estimate); faster steps everywhere hurt accuracy. | 34, 35; seq 107, 143 |
| Small CPU language model that judges punctuation | Later | Only if the recognizer's own odds fail; 10–30 ms per word (estimate). | 34 |
| Learn cut points from subtitle line breaks | Later | Unpublished idea: free in many languages, but noisy, and licences need checking. | 34 |
| Learn cut points from interpreters' transcripts | Later | Somebody has to find the data first. | 34 |
| Large model marks cut points, small text model learns them | Later | 3–4 days and a few dollars (estimate); the free labels come first. | 34 |
| Reuse last semester's SEG scoring prompt as an offline teacher | Later | Already paid for; too slow for live use. | 34 |
| Learn each speaker's usual pause and clause length | Later | Fits with the memory work; no number yet. | 34 |
| Use the grammar type of the last word | Later | About two days; start with a short list of Korean endings. | 34 |
| Start with a neutral frame, such as "About tomorrow's meeting" | Later | Sounds odd when overused. | 34 |
| Word-by-word release between Korean and Japanese | Later | Up to 1 s faster (estimate), but no data and no need yet. | 34 |
| Let listeners tap bad cuts | Later | Real labels, but very few of them. | 34 |
| Uncertainty about the next word as a boundary | Later | Log it only: in Korean it is high at sentence ends and also before an open verb. | 34 |
| Small trained prompt that teaches the translator to stop | Needs training | Less risky than tuning the whole model; only if the free signals fail. | 34, 35 |
| Train the translator on cut-off sentences, taught by full ones | Needs training | Best target if training is ever allowed; 4–7 points over the free certainty rule in print. | 33, 34 |
| Trained "wait" and "write" signals in the translator | Needs training | Last resort under your own rule. | 35 |
| Reward training with the SEG paper's score | Needs training | Two weeks or more on a rented GPU, and the score can be gamed. | 34 |
| Pure SEG: translate only when a boundary fires | Not worth it | About .02 s slower in the cloud, .19 s faster locally, without two-draft safety (estimates). | 34 |
| Train Cohere to write a SEG token | Not worth it | Two small trainings gained nothing, and earlier SEG training hurt other languages. | 34; seq 111, 113 |
| Train SEG on synthetic voices | Not worth it | It learns the voice's pauses; a similar turn model was 302 ms slower on real calls. | 34 |
| Repeat the SEG prompt search for every language | Not worth it | $142 in September, for about .02 on its own score. | 34 |
| Ask a large model at every step whether a cut is safe | Not worth it | Each question costs about half a second or more; fine as an offline teacher. | 34, 35 |
| Live contradiction checker, as in the SEG paper | Not worth it | It needs the finished sentence; on early parts an ordinary checker scored 4.9 out of 100. | 34 |
| Train on preferred and rejected cuts | Not worth it | Gained 1.4–1.9 BLEU, with English speech only and a rented GPU. | 34 |
| Release only when two translators agree word for word | Not worth it | Good translations differ in wording, and neither translator can foresee the next word. | 32, 33 |
| Full grammar analysis of unfinished sentences | Not worth it | Unreliable before the sentence ends; fine offline. | 34 |
| Language-type description as an extra input | Not worth it | The four word-order groups already say the same. | 34 |
| Surprising words as boundaries | Not worth it | They mark odd or misheard words, not finished meaning. | 34 |
| Jumps in letter variety as boundaries | Not worth it | This classic method finds words, not units of meaning. | 34 |
| Promise a fixed 5% error rate for early releases | Rejected seq 165 | It came out at 6.95%, because words in one recording are not independent. | 34; seq 155, 161, 165 |
| Intonation as a boundary signal | Rejected seq 164 | Fixed 0 lines and broke 15 of 160. | 34; seq 164 |
| Speaker change as a hard audio cut | Rejected seq 51 | Word error .1159 to .2146. Still usable as a hint for releasing text. | 34; seq 51 |
| Show the cloud translator the local draft | Rejected seq 49 | Showing a model its last draft lost .007–.026 COMET. | 33; seq 49 |
| Prepare the voice at the first draft, play it at release | Already in | First-clause preparation merged today; first speech fell from 310 to 259 ms on one clip. | 34, second pass; seq 197 |

## Commits from hidden states

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Small CPU model predicts how much the meaning can still change | Ranked #16 | 3–8 ms, trained on plain text; saves 60–100 ms (estimates). Must beat simple Korean ending rules. | 32, 35 |
| Use a small multilingual sentence model for it (E5-small type) | Ranked #16 | 118 million parameters; about 120 MB of RAM, 35 MB with a trimmed vocabulary (estimates). | 35 |
| Compare each released line with the finished sentence's meaning | Do | Logging only; the built meaning score separated .9375 in its own test. | 35; seq 154 |
| Train small heads on uncertainty, never on "was it right" | Do | Carried over to new data 2–10 points better in print. | 35 |
| Train it on how much sampled endings differ | Test first | Handles surprises better than using the real ending alone; costs offline model time. Do the simple version first. | 35 |
| Meaning-vector movement, corrected for sentence length, as a baseline | Test first | Needed only to prove that the smarter model adds something. | 34, 35 |
| Restart the agreement count when the meaning suddenly shifts | Test first | Nearly free; must beat a plain list of negation and number words by 10 points. | 35 |
| Scan the recognizer's layers for boundaries, language, noise and turn ends | Test first | In your old Qwen3 model the boundary separated .90 by layer 9. Cohere has not been probed. | 34, 35, second pass |
| Detect a finished turn from the recognizer's hidden layers | Test first | Labels are free, but a similar model scored .589 on casual Korean, close to chance. | 35 |
| Combine tone, ending and meaning for unclear Korean endings (-는데, -요) | Test first | Low hope: tone alone fixed 0 lines and broke 15. | 35; seq 164 |
| Compare a word's internal state across repeated decodes | Test first | Log only; overlaps the certainty and attention checks that are already live. | 35; seq 106, 124 |
| Compare the translator's certainty and half-way answer with its next draft | Test first | Log only. Must beat certainty alone by .02; may slow doubtful releases, never speed them up. | 33 |
| Predict when the Korean or Japanese verb has arrived | Test first | Only as a reason to keep waiting; ending rules may be enough. | 35 |
| Check with parallel sentences that "settled" means the same everywhere | Test first | Needs a public set of translated sentences; no number yet. | 35 |
| Read settledness from the local translator's hidden states | Later | 2–3 days and engine changes; only if the plain scores stay under .85 separation. | 34, 35 |
| Watch how old audio frames change between decodes | Later | Log only; it mostly shows missing sound at the edge. | 35 |
| Read the sentence's meaning from the recognizer before it writes | Later | Recognizing and writing take only about 60 ms, so there is little to save. | 35 |
| Predict the full meaning and turn it back into text (SONAR) | Later | Attractive, but probably too large for 6 GB. | 35 |
| Bigger sentence models (LaBSE, BGE-M3) | Later | React better to negation, .023 and .041 against .015, but four to five times larger. | 35 |
| Copy settledness labels between languages through aligned text | Later | Overlaps the free labels from finished sentences. | 35 |
| Treat hidden states that stop changing as certainty | Later | Seen by title only; nobody has shown that the two mean the same. | 35 |
| Use the settled-meaning curve to place SEG labels offline | Later | An automatic label source for 14 languages, once change #16 works. | 35 |
| Find topic changes across the whole conversation | Later | For logs or memory; needs minutes of talk, so it is useless inside one sentence. | 35 |
| Detect invented text from the recognizer's hidden states | Later | 88–93% right on Whisper; try the simpler audio-support score of change #9 first. | 35 |
| Match the meaning of the audio with that of the text | Later | Unpublished way to catch invented lines; only if change #9 disappoints. | 35 |
| Language of very short pieces from the recognizer's middle layers | Later | No figure found for language; change #3 comes first. | 35 |
| Noise and overlap meter from hidden states | Later | Told clean from noisy 90% of the time on Whisper; could switch early release off. | 35 |
| Skip late voice lines that add little new meaning | Later | No evidence yet; change #2 comes first. | 35 |
| Compare release points with where people feel a break | Later | A nice angle for a paper, with no effect on the product. | 35 |
| Train a small boundary head on the frozen recognizer | Needs training | The right recipe if SEG must sit in the recognizer; a published one cut delay 240 to 180 ms. | 34 |
| Train a boundary detector on the recognizer's sound states | Needs training | 38.6 ms per decision in print, but Japanese gained only above 3 s of delay. | 35 |
| Release when the sentence's meaning vector stops moving | Not worth it | It goes calm just before the Korean verb: .10 movement with .60 still to come (simulation). | 35 |
| Change-point statistics inside a sentence | Not worth it | Detection takes 0.5–1.5 s, longer than the wait it should replace (simulation). | 35 |
| Sample eight possible endings live | Not worth it | 0.4–0.8 s on the CPU (estimate); use this offline as a teacher. | 35 |
| The recognizer's own word uncertainty as a meaning signal | Not worth it | It measures spelling doubt; an untrained speech version gained nothing, 48.6 against 49.7. | 35 |
| Speak the predicted verb early | Not worth it | Released text cannot be taken back, and "second round!" may end in "there isn't one". | 35 |
| Read future words from the translator's hidden layers | Not worth it | Seen by title only; the next-word odds already show the near future. | 35 |
| Push hidden states so the model commits sooner | Not worth it | Unsafe when nothing can be withdrawn. | 35 |
| Full conversation model decides when to speak | Not worth it | Too large for 6 GB, and built to answer people, not to translate. | 35 |
| Two sentence models must agree that the meaning is settled | Not worth it | Same text in, same mistakes out. | 35 |
| Check the recognizer's attention near the edge of the audio | Already in | Words come 238 ms and sentences 54 ms earlier. | 35; seq 124 |

## Memory: what the recognizer uses

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Count repeated names and terms in saved transcripts first | Ranked #6 | Up to one day. Skip automatic growth if fewer than about 2 useful items appear per 10 minutes. | 36, 37 |
| Swap in a sound-alike remembered term, then re-score it against the audio | Ranked #6 | No engine change, 5–10 ms on few steps (estimate). Good and bad swaps must separate at about .956. | 36 |
| Treat a renamed speaker label as a confirmed name | Ranked #6 | The purest evidence there is, and it needs no model. | 36 |
| Let users tap a word to fix it, and remember the fix | Ranked #6 | A person vouched for it, and it also shows what not to write. | 36 |
| Catch introductions and spelled-out names | Ranked #6 | One hearing is enough when someone says "my name is". | 36 |
| Use the other speaker's language as evidence for a name | Ranked #6 | Korean 지은 can repair English "GN"; reachable wrong terms rise from 2 to 4 of 13. | 36, 37 |
| Text model suggests a misheard word, and the audio decides | Ranked #6 | The only route to words never heard right; reach rises from 4 to 8 of 13. | 36 |
| Group different spellings of one sound to find unknown names | Ranked #6 | "GN", "Jiyun" and "Jin" were one person. Half a day, as part of the count. | 36 |
| Let the translator choose between words that sound the same | Ranked #6 | 5 of 13 wrong terms sound identical, like 2차; only meaning can decide. | 36 |
| Remember how each name was misheard | Ranked #6 | The next match is exact ("GN" means Ji-eun), but the audio still decides. | 36, 37 |
| Store alternative names and known wrong forms per entry | Ranked #6 | Two fields worth copying from a published memory; its links between facts add nothing here. | 36 |
| Match names by sound, ignoring Korean endings | Ranked #6 | 지은이가 and 지은 must count as one name; under 1 ms (estimate). | 36, 37 |
| Raise rare words more than common ones, with a fixed cap | Ranked #6 | The one variant with a firm published gain, 2.55 to 2.25% word error. | 36 |
| Make recently heard words more likely (cache model) | Ranked #6 | Its logic is part of the swap above; alone it gave only 2.55 to 2.34%. | 36 |
| Activate a term only when sound or text hints at it | Ranked #6 | Selected terms beat raising everything, 44.4 against 41.2 BLEU in a speech translator. | 36, 37 |
| Judge certainty without the memory's help | Ranked #6 | Otherwise a raised word looks sure, is fixed early and can never be repaired. | 36 |
| Test every raised name against its nearest ordinary word | Ranked #6 | Aims at the 3 false names from the last boosting test. | 36, 37 |
| Record a 15-minute talk with ten planted names | Do | Today's 100-second scenes are too short to show what a memory can do. | 36 |
| Add up the evidence from several hearings of a name | Test first | Three hearings lift .70 to .82 (estimate), but only if the right spelling already leads. | 36 |
| Play an earlier recording of the name before the audio | Test first | Pairs text with sound, which the rejected text prompt lacked. The model may echo the name. | 36; seq 18 |
| Search for remembered names directly in the sound | Test first | The best published method on real calls, name error 61 to 27%. Korean quality is unknown. | 32, 36 |
| Require sound under every raised word, using the attention check | Test first | Free proof that the audio supports the word; that check is already live. | 37; seq 124 |
| Plant fake names that should never appear | Test first | If one ever shows up, the memory pushes too hard. Needs no labels. | 37 |
| General list of Korean given names, active after 씨 or 이름은 | Test first | About 2,000 spellings; they only suggest candidates and never raise odds. | 36 |
| Text model lists words expected in this scene | Test first | As candidates only: related but unsaid words were no likelier, .062 against .077. | 36 |
| Voice Memory style text correction for saved notes | Test first | Mistakes can be undone there, unlike in live speech. | 36 |
| Let the memory raise the recognizer's odds automatically | Later | Only once 90% of entries prove right; the last attempt made 4 good and 7 bad edits. | 37; seq 190 |
| Second recognizer confirms new names | Later | Truly independent: certainty rises from about 33 to 80% (estimate). Needs change #10. | 36, 37 |
| Stronger boost deeper into a name, with an end-of-text correction | Later | Matters only if boosting inside the recognizer's search comes back. | 36 |
| Four candidates, only on lines with a possible name | Later | Also matters only if boosting inside the search comes back. | 36 |
| Store the recognizer's internal states per name and match them | Later | 19% fewer name errors in print, but the compiled engine must change. | 36 |
| Store the sound of a confirmed name and match later audio | Later | Evidence that does not depend on spelling; 19 MB of RAM for 200 names (estimate). | 36, 37 |
| Synthetic voice of a suggested word as a sound template | Later | Useful if searching the sound directly fails; your voice engine can make it. | 36 |
| Insert stored attention states from an earlier mention | Later | Playing the earlier recording does the same without changing the engine. | 36 |
| Cache that stores model states instead of words | Later | No better than the plain cache on speech, 2.43 against 2.34% error. | 36 |
| Combine both recognizer heads for all words | Later | Belongs to change #9 first. | 36 |
| Learn how each speaker's words get misheard | Later | Needs more talk than one dinner. | 36, 37 |
| Trained word-raising modules (CLAS, TCPGen, adapters, PARCO) | Needs training | TCPGen cut name error 38.4 to 36.1%, but other words went from 13.6 to 14.6%. | 36 |
| Fine-tune the recognizer to use context | Needs training | Name recall 76.8 to 87.8% in print, with a 30-billion-parameter model, in Chinese. | 36 |
| Raising words through an automaton (WFST) | Not worth it | Same effect as a simple list when only 20 terms are active. | 36 |
| Give the recognizer the term list as text | Not worth it | Cohere accepts no prompt; elsewhere, other words worsened from 13.6 to 21.6%. | 36 |
| Tune a hidden prompt for each room | Not worth it | Needs training during the conversation, and nobody can read what it learned. | 36 |
| Make the model listen harder where a name is suspected | Not worth it | It listens more, but still does not know the word. | 36 |
| Discover repeated unknown words from raw audio | Not worth it | The best published matcher was about 250 times slower. | 36 |
| Update model weights during the conversation | Not worth it | Needed a 48 GB card in print, cannot be undone, and strengthens its own mistakes. | 36, 37 |
| Use memory phrases as guesses to speed up decoding or translation | Not worth it | About 5 ms at most (estimate), and the memory must exist first. | 31, 36, 37 |
| Boost names inside the recognizer's search | Rejected seq 190 | Names right rose from 1 to 5 of 5, but 3 false names and 4 unsaid terms appeared. | 36; seq 190 |
| Earlier lines as text history in the recognizer's prompt | Rejected seq 18 | English word error rose .019–.030 on the small model; at most a one-hour recheck on the full one. | 36; seq 18 |
| Re-rank the recognizer's own alternatives with the memory | Rejected seq 83 | One model's alternatives left little room for gain. | 36; seq 83 |
| Voice Memory style text correction, live | Rejected seq 23 | A similar cleanup gained nothing; in the paper, 35% of edits on financial news stayed harmful. | 36; seq 23 |
| Names typed in the app | Already in | Merged; typed names reach transcripts and notes. Joining by QR code could ask for the name too. | 36, 37, second pass; seq 180 |

## Memory: store, translator and safety

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Remember numbers as a check, never inside the prompt | Ranked #1 | Otherwise "actually, make it four" may come out as the old number. | 37 |
| Name table with one-tap confirmation | Ranked #6 | Two hearings make a name only about 33% certain (estimate); a tap settles it. | 37 |
| One spelling per name in the cloud prompt | Ranked #6 | A published name record raised consistency from 82.5 to 86.4%. | 37 |
| Correct earlier mentions in notes and context only | Ranked #6 | Released text cannot change, but every mention in the notes can be right. | 36, 37 |
| Collect evidence silently before the memory may act | Ranked #6 | Nothing takes effect until at least 90% of the would-be entries prove right. | 37 |
| Count only hearings made without the memory's help | Ranked #6 | Removes a wrong entry within ten mentions 98% of the time, against 26% otherwise (estimate). | 37 |
| Count each kind of evidence only once | Ranked #6 | A recognizer repeats its mistakes: 45–47% of entries confirmed by two hearings were wrong (simulation). | 37 |
| Ignore names a guest may have read off the screen | Ranked #6 | Once "Jin" is shown, the guest may start saying "Jin". | 37 |
| Redo every line the memory changed, without the memory | Ranked #6 | About 60 ms on 5–10% of lines, outside the live path (estimate). | 37 |
| Block rejected entries, and stop learning after repeated failures | Ranked #6 | Two contradictions suspend an entry; a bad one is gone within five uses 81% of the time (estimate). | 36, 37 |
| Freeze the memory for the length of a sentence | Ranked #6 | Otherwise two drafts differ only because the memory changed, and the release waits longer. | 37 |
| Store short typed facts, never sentences | Ranked #6 | Keeps overheard speech from giving the translator instructions. | 37 |
| Let unused entries fade, with at most 20 active | Ranked #6 | Names stay all session, numbers last 3 minutes, unproven entries 20 minutes. | 36, 37 |
| Show the memory as a list with a "forget everything" button | Ranked #6 | Wiped when the room closes, unless the owner chooses to keep it. | 36, 37 |
| Remember who asked whom, to choose between "I" and "you" | Ranked #11 | 30–50% fewer wrong-person errors (estimate); both speaker labels must be right. | 37 |
| Prepared phrase sets per scene; the conversation only picks the set | Ranked #17 | A published system rose from 66.2 to 87.7% of terms right. It cannot learn its own mistakes. | 36, 37 |
| Never store phone numbers, addresses, ID, health or money details | Do | One of your test recordings contains a phone number read aloud. | 37 |
| Fifteen scripted safety tests for the memory | Do | Covers wrong entries, look-alike names, spoken commands and wiping; needs no audio model. | 37 |
| Tidy the memory only when something recurs | Do | 87% fewer tokens in print. Recurrence alone never confirms an entry. | 37 |
| Remember who is who: titles and where people come from | Test first | Would fix "back home" becoming "in Korea", and a job title read as "on my behalf". | 37 |
| Learn polite or plain speech from sentence endings | Test first | A wrong guess is rude, so polite stays the default. | 37 |
| Confirm entries automatically, for spelling only | Test first | Only after the silent stage shows at least 90% right. | 37 |
| Use the local translator's own style setting for polite Korean | Test first | A few hours of GPU time; no such test was found in the ledger. | 37 |
| Use its background setting with one line about the scene | Test first | Probably fails: earlier context lowered its lab score from .7923 to .7545. | 37; seq 130 |
| Use its preference setting for rules | Test first | Low hope: small models follow rules loosely. | 37 |
| Let cloud translations teach the backup translator terms | Test first | Helps only during internet outages in the hybrid profile, which are rare. | 37 |
| Known mishearings raise doubt instead of changing text | Test first | 이 차 may be 2차, but it can really mean "this car". | 37 |
| Notice "no, I said…" as a correction | Test first | The best natural evidence, but rare: 0–3 per ten minutes (estimate). | 37 |
| Improve correction rules offline with the Voice Memory paper's method | Test first | Labels exist there; its "do not change" rules alone took error from 7.66 to 7.52%. | 37 |
| Tidy the memory when the room closes | Test first | No time pressure; suggests lasting entries for the user to tap. | 37 |
| Ask on screen which of two names is right | Test first | At most one silent question every two minutes. | 36, 37 |
| Say the title or "they" when a name is uncertain | Test first | Suspended entries give the doubt signal that was missing. | 36, 37 |
| Let the memory lengthen a wait when it causes the agreement | Test first | The safe direction: hold if two drafts agree only because of an entry. | 37 |
| Explain a food name only the first time | Test first | Helps guests and shortens the voice queue. | 37 |
| Search the memory by meaning instead of spelling | Test first | Could link "back home" to France; about 0.5 ms for 10,000 entries plus 3–8 ms (estimates). | 32, 35 |
| Let the memory end waits earlier | Later | 22 ms at best (estimate), and the two drafts stop being independent. | 37 |
| Running totals, such as five people being three plus two | Later | Rare, and likely to raise false alarms. | 37 |
| Speak a correction when an entry proves wrong | Later | Needs a test with listeners first. | 37 |
| Raise listed words slightly inside the local translator | Later | Try the prompt first; strength 2 was best in print, and 5 did harm. | 37 |
| Search the scene set for similar phrases at every word | Later | Listing the matching terms in the prompt already does this. | 37 |
| Pronunciation entry per name for the voice | Later | Cheap, once the name table exists. | 37 |
| Personal name list kept between sessions | Later | Strongest for regular meetings; only if the user agrees, with a delete page. | 36, 37 |
| Share terms seen in three or more rooms, after a human check | Later | Needs real users and their consent. | 37 |
| Read a photo of the menu or a sign | Later | Evidence that does not depend on hearing; would have supplied 참이슬 and 물냉. | 36, 37 |
| Names from the calendar or contacts | Later | Good names, but also other people's private data. | 36, 37 |
| Use the phone's location | Later | Would help with station and place names; needs permission. | 36 |
| Compare two memory versions, room by room | Later | One decision needs about 7–10 rooms (estimate). | 37 |
| Small personal add-on for the translator, trained offline | Needs training | Comes last, and needs corrected examples first. | 37 |
| Known mishearings rewrite the text automatically | Not worth it | The "wrong" form is often real Korean, and cleaning transcripts gained nothing before. | 37; seq 23 |
| Boost that grows with every use | Not worth it | Harmful: one false hearing can create up to 2.5 more (estimate). | 37 |
| Majority vote over the system's own outputs | Not worth it | Harmful: it drove published test memories to 99% false. | 37 |
| Panel of language models confirms entries | Not worth it | They share mistakes: a similar check left 34% false entries in real talk. | 37 |
| Translate back to check memory entries | Not worth it | A misheard "stretcher" survives the round trip perfectly. Fine for prepared phrase sets. | 37 |
| Reward consistent output | Not worth it | Also rewards consistent mistakes. | 37 |
| Always keep the first, or the latest, translation of a term | Not worth it | The first may be wrong for good; the latest lets one bad line rename a person. | 37 |
| Trained audio model that notices corrections | Not worth it | Scored .95 on Dutch task talk only, and real corrections are few. | 37 |
| Store past word choices inside the local translator | Not worth it | It would copy its own unchecked output. | 37 |
| Past translations as examples in the prompt | Not worth it | The system would be quoting itself; later, perhaps, for lines a user corrected. | 37 |
| Force exact terms during translation | Not worth it | Breaks Korean endings and forces wrong entries; the best prompted system already obeyed 99%. | 37 |
| Raise words through the cloud service | Not worth it | Support is unconfirmed, and it would raise the word everywhere. | 37 |
| Ready-made memory tools (Mem0, Letta, A-Mem, Nemori) | Not worth it | Built for long text histories; 40 entries need only a table. | 37 |
| Self-improving correction rules, live | Not worth it | Without labels one method fell from 78.3 to 71.1, and once below no memory (67.3). | 37 |
| Keep entries between sessions without asking | Not worth it | One wrong entry would hurt every later session. | 37 |
| Share memory between rooms live | Not worth it | A privacy problem, and one room could spoil the others. | 36, 37 |
| Separate memory for each speaker | Not worth it | Speaker labels are still wrong too often; use the speaker as a weight only. | 36 |
| Read what is on the phone's screen | Not worth it | Needs a heavy permission and says little about table talk. | 36 |
| Switch the memory on and off by line, live | Not worth it | Ten minutes give about 12 changed lines (estimate), too few to show anything. | 37 |
| Tell the voice the topic or mood | Not worth it | No known failure asks for it. | 37 |
| One merged glossary of everything | Not worth it | Only 3.6% of the terms shown were relevant, and BLEU fell from 44.0 to 40.6. | 37 |
| Language model extracts names at every turn | Rejected seq 141 | COMET -.0015, so no visible effect; it may still suggest candidates. | 37; seq 141 |
| Running summary in the prompt | Rejected seq 53 | Tried as part of a bundle that lost .0213 COMET; it can also carry false text forward. | 37, second pass; seq 53 |
| More earlier lines as memory | Rejected seq 144 | Local translator .7274 to .6738 COMET; the cloud one keeps two turns. | 37; seq 130, 144 |
| Speaker-tagged memory, as built | Already in | On in the cloud, hybrid and alpha profiles with unit tests only; give it a quality run. | second pass; seq 157 |

# Ideas: listening

How to read the verdicts is explained on the **Every idea** tab.

## Microphone and front end

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Check whether the phone or browser already removes noise | Ranked #4 | Your lab: denoised audio doubled the error, .243 to .489. Clean bench files would never show this. | 06, plan |
| Turn off phone or browser noise suppression and gain; keep echo cancelling | Ranked #4 | The likely fix if the check finds it on. Same minute recorded both ways decides. | 06, 23 |
| Log microphone source, sample rate, loudness, clipping and echo flags per session | Do | No live cost; makes the microphone check and every later result trustworthy. | 06, 05 |
| Use recognition mode with a headset, call mode only on loudspeaker | Test first | Worth 0 to 3 points of word error, depending on the phone. | 06 |
| Tell iPhone users not to choose Voice Isolation | Test first | It may remove the second person. This is an inference, not measured. | 06 |
| "Move the phone closer" and clipping hints | Ranked #7 | Right on 12 of 12. Error is 4% near the microphone, 41% far in strong noise. | 06, 21; seq 149, 166 |
| Background-noise hint on screen | Rejected seq 166 | Right on 0 of 8 cases, so leave it off. | seq 149, 166 |
| Automatic gain control on the microphone | Rejected seq 45 | Added 64/96 ms with no word-error gain. Conflict: note 06 still proposed a slow version. | 06, 21; seq 45 |
| Filter out low rumble (high-pass filter) | Rejected seq 45 | Tested together with gain control; no gain. | 06; seq 45 |
| Quiet-speech leveling module | Already in | On only in the new alpha profile, with no gain shown. Remove it unless a test finds one. | plan, second pass; seq 149 |
| Even out loudness only for voice detection | Later | Proposed but never measured; gain for the recognizer already failed (seq 45). | 08 |
| GTCRN noise removal before the recognizer | Rejected seq 50 | Cafe error .2998 to .3487; heavy noise .4425 to .5546. | 06; seq 50 |
| DPDFNet noise removal before the recognizer | Rejected seq 64 | Lab: raw audio .243, denoised .489. | 06; seq 64 |
| Feed a half raw, half denoised mix | Rejected seq 64 | .240 against .243 raw; even perfect choosing reaches only .224. | 06, 21, 24; seq 64 |
| Choose raw or denoised audio line by line | Rejected seq 64 | The ceiling is 1.9 points; 0.3 to 1.0 is realistic, for two decodes. | 06, 21; seq 64 |
| Denoise only very quiet or failed speech, as a second look | Later | Mumbled error fell 1.258 to .813. Try it only inside change #9. | 06, 21; seq 50, 64 |
| Recognize several cleaned versions and vote | Not worth it | A strong recognizer gained only 7% relative in print, at 1.4 s per clip. | 21 |
| RNNoise or DeepFilterNet before the recognizer | Not worth it | 1.8 to 2.5 times more errors in the closest published test. | 06 |
| Bigger denoisers such as Demucs, MP-SENet, TF-GridNet, FRCRN | Not worth it | The live-capable one took real-recording error from 6.5% to 29.7%. | 06 |
| Generative speech restoration in the live path | Not worth it | Rebuilds speech and can change words; no recognition gain found. | 06 |
| Generative cleaning of stored data, offline | Later | Safe offline only; no number behind it. | 06 |
| Train a denoiser together with the recognizer | Needs training | Published gain 6.69 to 6.24, but it breaks with every recognizer swap. | 06 |
| Train your own denoiser | Not worth it | Ready-made ones raised errors in 40 of 40 conditions; training targets the wrong fix. | 06 |
| Remove room echo with the WPE method | Rejected seq 22 | Could not be run. | 06; seq 22 |
| Remove room echo in the noise lab | Rejected seq 69 | No gain. Room echo costs large recognizers only about 2.3 points. | 06; seq 69 |
| Repair clipped audio | Not worth it | Warn the user instead; distortion costs strong recognizers little. | 06 |
| Restore missing high frequencies from Bluetooth headsets | Not worth it | Only matters when a headset falls back to 8 kHz; log that first. | 06 |
| Hide lost network packets | Not worth it | Today's connection stalls and does not drop packets, so nothing needs hiding. | 06 |
| Keep only one enrolled person's voice | Not worth it | Both people are wanted; with noise alone it raised error from 20.8 to 21–25. | 06 |
| One-owner earphone mode with personal voice filtering | Later | The only case where it fits: 36.4 to 25.0 against another talker. | 06 |
| Use strongly cleaned audio for voice detection only | Later | Detection liked stronger cleaning than recognition (.6 against .2); useless against other voices. | 06 |
| Mix half cleaned audio into speaker recognition | Later | Published error 6.47 to 4.22 with trained mixing; side path only. | 06 |
| Use two microphones to separate people | Not worth it | The product has one microphone. | 07 |
| Send silence, never a gap, whenever audio is muted | Do | Missing audio left a detector stuck in "speaking" in a similar Korean–English system. | 06, 08 |
| Send 20 ms audio pieces from the phone | Test first | Check the app first; the bench sends 200 ms pieces. At most about 90 ms. | 05 |

## Echo

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Subtract the known played audio, only while the voice plays | Ranked #8 | At equal loudness, 17 to about 7 of 40 lines lost (estimate). Backlog 4. | 06, 23, backlog 4 |
| Lower the voice by 6 dB when a person starts talking | Ranked #8 | Alone, about 17 to 12 of 40 lines lost (estimate). Check first what today's unfinished echo branch already does. | 06, 07, 08, 23, second pass |
| Log what was really played, when and how loud | Ranked #8 | Both the canceller and the text guard need it, before cloning. | 06, 07, 23 |
| Measure the real echo level on one laptop and two phones | Do | Decides whether the canceller saves about 10 lines of 40 or only 1. | 23, plan |
| Tiny linear-only canceller (2.7 thousand parameters) | Test first | Least damage to speech; right if the phone already cancels part of it. | 23 |
| Put the browser's own canceller (WebRTC) inside the app | Test first | No number found; add it to the same 40-line test. | 06, 23 |
| Canceller that also removes noise (LocalVQE 1.3) | Not worth it | It is a denoiser, the kind that failed in seq 50 and 64. | 23 |
| Other small cancellers: EchoFree, recursive hybrid, mobile 432K model | Later | Good published numbers, but no usable code seen. | 06, 23 |
| Strong echo suppression for the recognizer | Not worth it | Error was 9.4% at strength .2 and 18.0% at .8. | 06, 23 |
| Pause the voice at a word end if the person keeps talking | Test first | Echo and interruption recovery is being built now (uncommitted, no result). Over-eager stops on "네" are the risk. | 08, second pass |
| Server check that compares new text with spoken text | Ranked #8 | Built but off; switching it on is the first step. Loops 89 to 15; human lines lost 28 to 15 of 40. | 06, 09; seq 151, 170, 172, 174, 175 |
| Echo guard inside the app | Already in | Judged good and kept on. | seq 127, 142 |
| Drop invented lines while the voice is playing | Already in | Wrong lines 139 to 118. | seq 186 |
| Rehearsal script for echo on real phones | Already in | The script works; no real phone has been measured yet. | 23; seq 176 |
| Older echo fusion module | Not worth it | Replaced by the later check; archive it. | plan; seq 151 |
| Loudness threshold that blocks echo | Not worth it | On a loudspeaker phone, echo is about 6 to 19 dB louder than the person (estimate). | 05, 06, 08 |
| Stop listening while the voice plays | Later | Only for devices where cancelling fails; loses everything said during playback. | 05, 06, 07, 23 |
| Detect echo by correlating the two signals | Not worth it | 3 of 10 test calls still looped, with many false alarms. | 06 |
| Reject echo by speaker identity | Not worth it | A cloned voice sounds like the person, so the check accepts it. | 06, 07, 09 |
| Register the stock voice as a "machine" speaker | Later | Works with stock voices only; the canceller covers more. | 07 |
| Play the server voice through the web page | Test first | The browser's own voice cost 9 to 87% of words; page audio is a known signal. | 23; seq 178 |
| Detect earphones and suggest them | Do | About 1 line in 40 or fewer is lost with earphones. | 06, 07, 23 |
| Three-second echo test on first use and after audio changes | Later | Picks normal or listen-after mode per phone; wait for the echo measurement. | 06 |
| Mute the voice for 5 s when a loop appears | Later | Last safety net; loops already fell 89 to 15. | 06 |
| Check that the phone's echo code is really in the app | Test first | In September the patch could be silently missing; the iPhone code was never compiled. | 01, 06, 11 |
| Train your own echo canceller | Not worth it | The published ones needed recordings from 40 to 100 phones. | 06, 23 |
| Trained gate that answers only the target speaker (IRAF) | Not worth it | Needs training and is not about the system's own echo. | 06 |

## Voice detection and turns

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Silero voice detector with an 800 ms pause | Already in | Covers 94.6 to 99.9% of speech. | 08, 24, digest |
| Shorten the pause to 500–600 ms | Rejected seq 134 | Word error rose to .1197. | 08, 24; seq 134 |
| Lengthen the pause to 1,200–1,500 ms | Rejected seq 30 | The dev gain reversed on held-out data. | seq 29, 30 |
| Different pause lengths for finished, unsure and unfinished sentences | Not worth it | Conflict: note 08 proposed 450/800/1,200 ms; seq 84–86 and 134 settled 800 ms. | 05, 08 |
| Stop ending turns on low loudness | Already in | False sentence breaks 308 to 28. | seq 12, 13, 17 |
| Hold sentence ends a little longer | Rejected seq 16 | Added 734/1,483 ms. | seq 16 |
| Cut at short pauses, three versions | Rejected seq 84–86 | Version 1 raised word error .113 to .130; version 3 gave no ns gain. | seq 84, 85, 86 |
| Use intonation to decide whether someone finished | Rejected seq 164 | Fixed 0 and broke 15 of 160 lines. Archive the module. | plan; seq 152, 164 |
| Confirm the repo runs Silero version 6 | Do | Half a day; worth 0 to 0.3 points. | 24 |
| Replace Silero with TEN | Not worth it | Close to chance (.555) with other voices at equal loudness. | 08, 24 |
| Replace Silero with FireRedVAD | Later | False alarms 9.4 to 2.7%, but only in its authors' clean test. | 08, 24 |
| Detector trained for the nearest speaker only | Not worth it | No weights published, and it misses more wanted speech. | 24 |
| Second detector (pyannote) confirms "voice but no words" | Ranked #9 | Costs 1 ms per step; at most 1.0 point on noisy chaos. | 24 |
| Let the recognizer's timing heads overrule a "silence" verdict | Ranked #9 | Only if over 10% of lost words fall outside detected speech. | 21 |
| Keep leftover samples so the detector hears unbroken audio | Test first | The September server lost about 4% of audio here; check the new code. | 01, 06, 08 |
| Stop with an error if the voice detector is missing | Test first | The old server ran on silently. Check that the startup check covers it. | 01, 06, 08 |
| Keep 300 ms of audio before each speech start | Test first | Cheap check that first syllables survive; no number. | 08 |
| Clear the detector's memory between turns | Not worth it | Supported by one utterance; the maintainers advise against it. | 08 |
| Lower the detector threshold to .3 | Not worth it | Suggested for one phone clip only. | 08 |
| Separate start and stop thresholds for speech | Later | Used in one Korean–English phone system; no gain shown for your setup. | 08 |
| Smart Turn model predicts the end of a turn | Not worth it | .589 on casual Korean speech, close to chance. Log only, if at all. | 08, plan |
| Korean fine-tune of Smart Turn | Not worth it | Casual Korean got slightly worse, .589 to .569. | 08 |
| Train a turn model on synthetic voices | Not worth it | It added 302 ms in a comparison of training sources. | 08 |
| Cloud turn detectors (LiveKit, Deepgram Flux) | Not worth it | Audio may not leave the machine. | 08 |
| LiveKit's small open turn model | Later | Runs on the CPU, but the licence is unread and no Korean number was visible. | 08 |
| Predict turns from both voices (VAP) | Not worth it | Scored 59.1 on real audio and wants one channel per person. | 08 |
| Small gate that wakes a bigger turn model after 200 ms | Not worth it | English only; the gate fell from 78.1 to 49.8 on real audio. | 08 |
| Turn model that also labels short listener sounds | Not worth it | Precision 57.2 against 68.4, and no release found. | 08 |
| Small turn detector trained on the recognizer's own features | Later | Small trained head; needs 1 to 5 h of labelled real conversation. | 08 |
| Gate for television and music | Later | No counted failure; 0 invented lines in 300 s of noise. Log only. | 24, 25, seed FE-05 |
| Reset when "speaking" lasts 12–15 s without new words | Later | Stuck events caused the worst delays elsewhere; the soak test shows none here. | 05, 08 |
| Do not speak short listener sounds such as "네" | Later | "네" can be a real answer; dropping one is worse than speaking it. | 07, 08 |
| Full conversation model manages turns | Not worth it | Built to answer the user, not to translate. | 07, 08 |
| Skip decoding unless 250 ms of voice was heard | Already in | The setting is .25 s of voice. | 02, digest |

## Recognition

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Cohere Transcribe 2.0, full 2-billion-parameter model | Already in | Maker's figures: 2.28% Korean error, 8.13% far from the microphone. Keep it. | 21, plan; seq 32 |
| Cohere Nano as the main recognizer | Not worth it | The starting point; the full model added .0166 COMET. | 21; seq 1, 2, 3, 4, 32 |
| Full-size recognizer with the translator moved to the CPU | Rejected seq 19 | COMET rose .0164, but translation took 5 s. Inconclusive; later solved by smaller formats. | seq 19 |
| Keep two candidate transcripts while decoding (beam 2) | Already in | v3 word error fell .0045 on the full model. | seq 41 |
| Beam 2 on Cohere Nano | Rejected seq 24 | Held-out English word error rose .027. | seq 24 |
| Decode each finished line once more | Rejected seq 21 | No effect here. Conflict: note 02 saw term recall rise 63.9 to 92.8% elsewhere. | 02; seq 21 |
| Decode single lines again in search of a better version | Rejected seq 87 | Little headroom found. | 21, 22; seq 87 |
| Pick the best from the recognizer's own alternatives | Rejected seq 83 | Little headroom; five samples of one model gave nothing in print either. | 21, 22; seq 83, 87 |
| Score each word by how well the audio supports it | Ranked #9 | Could rescue 4–6 of 10 real lines muted per 154 (estimate). | 21 |
| Re-listen where timing heads hear words but none were written | Ranked #9 | Noisy chaos 0.6–1.3 points, table microphone 1.1–2.4 (estimates). | 02, 21 |
| Finish M48: listen again in short pieces | Ranked #9 | Ceiling 1.8 points on noisy chaos; trigger it from the timing heads. Unfinished branch. | 21, 24, 25, backlog 1 |
| Forbid an empty answer once on a hole | Later | Optional step inside change #9; never speak the result. | 02, 21 |
| Forbid early stopping everywhere | Not worth it | Turns honest silence into invented words. | 02, 21 |
| Check that your fast engine keeps the two timing heads | Do | Half a day; change #9 depends on it. | 21, plan |
| Check that verbatim mode is used | Do | Clean mode drops fillers and may shorten "2차 2차 2차". | 21, plan |
| Sort lost words by cause: not detected, skipped, overlapped, quiet | Do | 28% of noisy loss is unexplained; one day decides changes #9 and #10. | 01, 02, 11, 21 |
| Test whether older or smaller Cohere models write the skipped turns | Test first | Shows if version 2.0 learned to stay silent when unsure; 18 turns. | 21 |
| Second, different recognizer on the CPU as a witness | Ranked #10 | Not built yet. 0.8–1.5 points on noisy chaos if it passes the offline test. | 02, 21, 25, second pass, backlog 6, seed AS-13 |
| Witness choice: Qwen3-ASR 0.6B | Ranked #10 | First pick for other text: 5.8% Korean error, about 0.3 s per line. | 21 |
| Witness choice: SenseVoice-Small | Ranked #10 | First pick for cheap agreement: 8.3% error, about 0.1 s. Read its licence. | 21 |
| Witness choice: Nemotron 3.5 streaming | Ranked #10 | 8.9% Korean error in the same test; tried once in September, outcome unknown. | 02, 21 |
| Witness choice: Korean streaming Zipformer | Ranked #10 | 7.5–8.3% on spontaneous Korean, one CPU thread; Korean only. | 02, 21 |
| Witness choice: Cohere Nano | Ranked #10 | Control only; it should repeat the big model's mistakes. | 21 |
| Witness choice: Qwen3-ASR 1.7B on the CPU | Not worth it | About 0.6 s per 3 s turn; fits only finished lines. | 21 |
| Witness choice: Fun-ASR multilingual Nano | Later | 5.2% error at about 0.27 s, but the licence must be read first. | 01, 21 |
| Witness choice: Whisper large turbo | Not worth it | About 1.1 s per turn on the CPU, and prone to inventing text. | 21 |
| Witness choice: Moonshine Korean | Later | Very small (70 MB), 8.1% error, Korean only. | 02, 21 |
| Witness choice: Mega-ASR noise-trained weights | Not worth it | Real noise 7.5 to 6.1, but no Korean result. | 03, 06, 21 |
| Language model picks between two heard versions, never rewrites | Ranked #10 | Cloud only; small models made transcripts worse, 42.0 to 49.1. | 21, 22 |
| Vote across three or more recognizers | Not worth it | Best single 9.11, vote 9.24, when one model clearly leads. | 21, plan |
| Vote over faster, slower or louder copies of the audio | Not worth it | Same model hears the same mistakes; gain control already failed. | 21 |
| Language model rewrites the transcript | Rejected seq 23 | Net zero here; elsewhere correction made a strong recognizer slightly worse. | 01, 03, 21, 22; seq 23 |
| Replace Cohere with a natively streaming model (Nemotron 3.5) | Not worth it | 7.6% against 2.28% Korean error, from different tests; waiting is not the loss. | 02, 21, plan |
| Small streaming model for previews, big model for final text | Not worth it | Conflict: note 02 ranked this first for the old system; now the GPU is full. | 02, 08 |
| Confucius4-R2T2, trained never to revise itself | Later | 6.8–7.5% Korean error; targets waiting, separate licence, GPU full. Backlog 9. | 02, 05, 21, 25, backlog 9 |
| Voxtral Realtime 4B | Needs bigger GPU | About 9 GB, and Korean word error 15.7% at 480 ms. | 02 |
| English-only or European models (Parakeet, Kyutai, Granite) | Not worth it | No Korean. | 02, 21 |
| Screen still more open recognizers | Not worth it | September: six more were checked and only the three known ones passed. | 01 |
| A larger recognizer | Needs bigger GPU | Possible only if a 24 GB card is allowed. | plan |
| Names: a remembered term proposes, unboosted audio decides | Ranked #6 | 0.6–0.9 points with a list; wrong names 3 to about 1 (estimates). | 21, 25, plan |
| Find list names by similar sound, across Hangul and Latin | Ranked #6 | Needed because "Ji-eun" came out as "GN". | 21 |
| Plain boosting of given names | Rejected seq 190 | Names right 1 to 5 of 5, but 3 false names and 4 wrong terms. | 21, 25; seq 190 |
| Retest name boosting at strength 2 on new recordings | Ranked #6 | Only as the proposing step; alone it repeats seq 190. Backlog 2. | 25, backlog 2 |
| Spot names from the recognizer's middle layers | Later | Rare names 27.7 to 35.6 without training; Japanese only. | 21 |
| Trained module for names (PARCO type) | Needs training | Name errors 9.6 to 1.6 with an exact list; Korean unproven. | 03, 21 |
| Large name catalogues of 100 or more | Not worth it | 10 entries were safe; 250 raised listed-name errors 1.4 to 2 times. | 03, 21 |
| Build name lists automatically during the session | Rejected seq 141 | COMET -.0015. Change #6 tries again with strict evidence rules. | 03; seq 141 |
| Room topic and glossary | Already in | Typed by the user, optional. Rescued 2차; off-topic use is guarded by the meaning gate. | 21, second pass; seq 141, 153 |
| Gate for sound-alike glossary words | Already in | Right on 6 of 6 sound-alikes. | 22; seq 153 |
| Put context text in the recognizer prompt | Rejected seq 18 | English word error rose .019 to .030. | 02, 21; seq 18 |
| Decode without fixing the confirmed words first | Rejected seq 42 | One video's word error rose .200 to .236. | seq 42 |
| Hold the tail and step every 0.5 s (early recognizer) | Rejected seq 43 | Word error .1438 to .1552. | seq 43 |
| 30 s or 12 s listening window | Rejected seq 29 | No gain. | 21; seq 29 |
| Shorter window and skipping silence | Rejected seq 114 | Saved 3% of time; character error rose .0019. | 21, 25; seq 114 |
| Rule that forbids repeated phrases | Rejected seq 52 | Two ideas in one entry; v3 word error rose .0053/.0133. | 02; seq 52 |
| Fast warm-up of the recognizer | Rejected seq 52 | Same entry: v3 word error rose .0053/.0133. | seq 52 |
| Escape from repetition loops | Already in | One loop's character error fell 2.69 to .545. | 02; seq 62, 63 |
| Mute lines below a confidence limit | Already in | Guest-language COMET .642 to .807 with loop escape. | seq 61, 63 |
| Show doubtful lines as "unclear" and do not speak them | Already in | False lines spoken 10 to 3; but 10 of 154 real lines are also caught. | 21, 24; seq 74, 75 |
| Listen again after a 1.5 s gap | Already in | 4 changed turns improved .521 to .862; change #9 may replace it. | 21, 25; seq 65, 68 |
| Gate for newcomers to the conversation | Already in | Kept in the same batch of four fixes. | seq 66, 68 |
| Never lose a line silently: show "\[not caught\]" and count it | Do | Speech seconds with no text is the alarm the plan puts first. | 05, 08, 24, plan |
| Write numbers as digits in the transcript | Rejected seq 134 | Word error .136. Check numbers after recognition instead (change #1). | 03, 22; seq 134 |
| Borrowed Whisper confidence limits | Not worth it | Found invented text with a score of only 23.6. | 02 |
| Unusual speaking rate as an alarm | Later | Best cheap sign of invented text, but weak alone (.68). | 02, 05 |
| Detect invented text from attention or hidden states | Not worth it | .87 on Whisper, but it needs labels per model and language. | 02 |
| Language model judges invented text live | Not worth it | Scored 32.8 and adds delay. | 02 |
| Decoding tricks against invented text (contrastive, LCAR, DoLa) | Not worth it | Loops are handled; 0 invented lines in 300 s of noise. | 02, 21 |
| Limit output length by speech length | Later | Fixed an old deadlock in September; check that the new engine has no fixed cap. | 01, 02, 05 |
| Empty history and language at every turn | Later | Advice for the old engine, where history raised error from 7.9 to 87–136. | 02, 03, 08 |
| Live correction call to GPT for transcripts | Not worth it | September: no word-error gain, 8.65–8.87 against 8.66–8.77. | 01, 03 |
| Let Cohere itself score both heard versions first | Ranked #10 | Only close calls go to the language model. | 21 |
| SenseVoice as trigger if the timing heads stay blank | Ranked #9 | Fallback for change #9; about 0.1 s of CPU per line. | 21 |
| Block list of common invented phrases | Later | Ten phrases made over half of Whisper's inventions; but people really say "thank you". | 02, 06 |
| Trim the audio buffer without waiting for punctuation | Already in | The 20 s window does this; waiting for punctuation stalled another system. | 04, digest |
| Send audio straight to the recognizer without the voice detector | Test first | The detector cost .25 points on one English set (4.98 to 5.23); check invented text. | 21 |
| Cloud recognizer with a final pass (Qwen-Audio 3.1) | Not worth it | Audio may not leave the machine. | 02 |

## Training the recognizer

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Teach the model its own clean text on noisy copies | Ranked #12 | 1.5–2 points on noisy chaos; rented GPU, last resort. | 03, 21, plan |
| Mix light noise, room and phone effects into any training run | Needs training | 10–20% fewer errors below 10 dB (estimate); part of change #12. | 02, 03, 06 |
| Teach "quiet" is not "silent" with very quiet real speech | Needs training | Belongs in change #12; aims at the 18 skipped turns. | 21 |
| Small add-on training on HiKE mixed Korean–English | Rejected seq 111 | v3 word error fell .0023, but ns character error got worse. | 03, 21; seq 111 |
| Small add-on training on KsponSpeech | Rejected seq 113 | No gain; clean close speech is not where it fails. | 03, 21; seq 113 |
| Train on more clean Korean | Not worth it | Repeats seq 113; 63% of noisy loss is audio the model cannot read. | 21 |
| Full Mega-ASR noise recipe | Needs training | Real noise 7.5 to 6.1, but with about 11,000 hours of audio. | 03, 21 |
| Train one language after another | Not worth it | An earlier language went from 53 to 84 word error in print. | 02, 03, plan |
| One joint Korean, English (and Arabic) run | Needs training | Designed for the old recognizer; 30–50 GPU hours per try. | 02, 03 |
| Repeat about 10% old-language data in any run | Needs training | Cheapest protection against forgetting. | 02, 03, plan |
| Average tuned weights back toward the original | Needs training | Average error 29.3 to 23.2, as good as replaying old data. | 03, plan |
| Merge separate language versions carefully (TIES) | Later | .33 to .14 on mixed speech; only if such versions exist. | 03 |
| Merge language versions by plain addition or DARE | Not worth it | Collapsed to .56 and .55 against .33 untouched. | 03 |
| Protect old languages with EWC or LwF penalties | Not worth it | Partial at best; LwF was worse than doing nothing (33.4 against 29.3). | 03 |
| Expert add-ons chosen inside the model | Not worth it | Custom serving work for what mixed data already solves. | 03 |
| Separate add-ons per language, chosen by a detector | Not worth it | Fails when the language changes inside a turn. | 03 |
| Run two language add-ons when unsure and compare | Not worth it | Idea for the old tuned models; their scores are not comparable. | 05 |
| Router that picks a clean or noisy model | Later | The published router was 99.5% right, but you have no noise-trained model yet. | 03, 06 |
| Train only the text decoder | Needs training | Forgot least, 15.7 to 18.3; but noise needs later encoder layers too. | 03 |
| Also train the encoder slowly | Needs training | Helped dialects in print; keep the early layers fixed for the timing heads. | 03, 21 |
| Reward-based training after normal training | Needs training | Can fix loops, but raised lost words 2.13 to 3.50. | 02, 03 |
| Train on audio cut mid-sentence | Needs training | Aims at early stopping; adopt only within a larger run. | 03 |
| Splice turns in different languages for training | Needs training | Mixed-speech error 31.3 to 22.1 in print; good for whole-turn switches. | 03 |
| Train on synthetic voices only | Not worth it | 36.7 against 10.3 word error with real speech. | 03 |
| Add synthetic voices to real recordings | Needs training | 12.1 to 10.1 at 2–3 times the real data, then flat. | 03 |
| Teach silence with empty labels on noise | Not worth it | Cohere 2.0 already writes text on 0.00% of non-speech clips. | 02, 03 |
| Same writing style for all training labels | Needs training | Free to do inside any run; missing full stops break commit rules. | 03 |
| Strong language model cleans training labels offline | Later | Useful only if training starts. | 03 |
| Retrain so the model never revises itself (WAIT token) | Needs training | R2T2 recipe; Korean error 4.2 to 6.8–7.5. | 02, 05 |
| New streaming design (MoChA, Uni-ASR) | Needs training | Chinese and English evidence only. | 03 |
| Busan and other dialect training data | Needs training | "넘어갔나?" was lost; no Korean dialect result found for any model. | 21, digest |
| Train on your users' audio | Not worth it | Audio must stay on the machine. | 21, plan |
| Train the recognizer to use earlier lines safely | Needs training | Error 7.9 to about 5–5.7 in print; untrained use of history was disastrous. | 02, 03 |
| Collect Levantine Arabic recordings | Later | The main Arabic data gap, if Arabic returns. | 03 |

## Language and script

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Language label per word; split the text, never the audio | Ranked #3 | 26 wrong segments to about 13–17 (estimate). | 24, plan |
| Decode only doubtful short pieces again in the other language | Ranked #3 | About 60 ms on 10% of lines. | 24, plan |
| Ask stronger proof for a language nobody has spoken | Ranked #3 | Aims at "아 뜨거" turning into Japanese when nobody spoke Japanese. | 24, plan |
| Use each speaker's usual language as a soft hint | Ranked #3 | 92.5 to 97.0% in a keyboard-based study; keep a history without the language prior. | 08, 24 |
| Sort the 26 wrong-language segments by cause | Do | Half a day; stop change #3 if over half are hopeless short sounds. | 24, plan |
| Tell the recognizer the language on clips under 4 s | Test first | The card reports +.90 points under 3 s; check what your engine sends. | 21, plan |
| Use the recognizer's own language answer | Already in | Wrong-script words 7 to 2. | seq 7 |
| Guard that blocks commits in the wrong language | Already in | English to Korean COMET +.0048. | seq 35 |
| Split at language changes | Already in | Chaos character error .4183 to .3625, together with 14 languages. | seq 58, 132 |
| Open to 14 languages | Already in | Guests in Japanese, Chinese, Spanish, French, Vietnamese. | seq 60 |
| Keep mixed Korean–English lines whole | Already in | 8 of 8 mixed lines right. | 08, 24; seq 67, 68 |
| Streaming rules for Chinese and Japanese | Already in | Longest Chinese wait 99.8 to 15 s. | seq 72, 75 |
| Guard against sudden script changes | Already in | Part of the batch that cut false spoken lines 10 to 3. | seq 73, 75 |
| Draft in the right direction | Already in | Wrong-direction drafts 17 to 0 of 323. | seq 173 |
| Block letters of other scripts | Rejected seq 57 | Changed 2 of 89 items. | seq 57 |
| Let all languages compete by score | Rejected seq 59 | Right .60 of the time; the detector is right .99. | 21, 24; seq 59 |
| Force one configured language | Rejected seq 44 | English came out spelled in Korean; held-out +22 ms. | 24; seq 44 |
| Prefer the home language everywhere | Rejected seq 70 | No gain. | 24; seq 70 |
| Accept guest languages only with stricter proof | Rejected seq 71 | Silenced more than 12 real lines. | 24; seq 71 |
| Separate language-detection model | Not worth it | Yours is right .99 on clean pieces; errors come from short, mixed, noisy ones. | 08, 24, plan |
| Named detectors: FireRedLID, Whisper-small, ECAPA | Not worth it | ECAPA got 47.9% on accented English; none tested on 1–2 s Korean. | 01, 08 |
| Language detector for mixed speech | Not worth it | 11.1% right on unseen language pairs. | 08 |
| Route each language to its own recognizer | Not worth it | The September design: three servers, 23 of 24.5 GB. | 01, 03, 08 |
| Decode in two languages always and compare scores | Not worth it | 75% right and +1,589 ms in July. | 01, 08 |
| Start again in another language midway | Not worth it | 40% right and +1,370 ms in July. | 01 |
| Lock the language after one sentence | Not worth it | One mistake becomes a whole-session failure. | 02, 07, 08 |
| Let the timing heads vote on script | Later | As a warning flag only, once change #9 exists. | 21 |
| Detect English written in Korean letters | Later | Seen mainly with the old Korean-tuned model. | 01, 08 |
| Text-based language check for English, Spanish, French | Later | These share letters, so script cannot decide. | 08 |
| Ask for the session's languages at the start | Later | Removes impossible directions; keep it a hint, since forcing failed (seq 44). | 07 |
| If speech is already in the listener's language, show only | Later | Avoids translating back; no counted failure yet. | 01, 08 |
| Tap a line to correct its language | Later | One day or two; also gives free labelled examples. | 08 |
| Hint sentence listing possible languages | Not worth it | Cohere accepts no prompt text. | 02, 21 |
| Arabic: start with Cohere's Arabic model | Later | No Arabic test set today; return to it if the goal returns. | 03, plan |
| Arabic: translate through English | Later | COMET .816 to .831 but +.55 s, in September. | 01, 04, 11 |
| Send both speakers' halves in one marked request | Ranked #3 | Fixes "근데 나는?" joined to the next line without extra calls. | 24 |
| With three languages, translate for every listener | Later | Only when three languages share a table. | 07 |

## Speakers

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Merge speakers that were split by mistake | Ranked #5 | Merged today: 6 labels became the correct 4, on one 26.7 s clip. Re-measure on all scenes, then finish. | 24, plan, second pass; seq 197 |
| Feed speaker labels only stretches with one clear voice | Ranked #5 | Uses pyannote, already built; about 1% more CPU. | 24, plan |
| Open a new speaker only after two separate pieces | Ranked #5 | Prevents one person becoming several. | 24, plan |
| Keep a separate voice profile per language | Ranked #5 | The same person sounds about .165 less alike across languages. | 07, 24 |
| Never decide the speaker from under 1 s of voice | Ranked #5 | Small models are wrong 11–16% of the time at 0.5 s. | 07, 24, plan |
| Speaker labels with CAM++ | Already in | 97.9% pure in calm scenes, 92.3% in chaos. | seq 140 |
| Vote over the line for one speaker | Rejected seq 167 | Result unclear: the ledger summary says 149 to 140 of 165 in one place, 142 of 165 in another. Re-read it. | 24, 23; seq 167 |
| Cut the audio when the speaker changes | Rejected seq 51 | Word error .1159 to .2146. Conflict: note 07 advised a hard cut. | 07, 24; seq 51 |
| Tell the translator who is speaking (speaker-tagged memory) | Already in | On in cloud, hybrid and alpha, but checked only by unit tests. Give it a quality run. | 04, 07, 22, second pass; seq 157 |
| Sort the 23 wrong-speaker lines by cause | Do | Half a day, with the language sort; do it after re-measuring today's merge. Decides change #5. | 24, plan, second pass |
| Three-second "say hello" at the start | Later | Most certain fix for regular users; needs consent. | 07, 24, 25, seed SP-02 |
| Nemotron 3 Diarization, offline as a judge | Test first | Best open one: 12.8% far-field error against 21.7%. No Korean result. | 07, 24, plan |
| Nemotron 3 Diarization, live | Needs bigger GPU | Estimated 1.1–3 times slower than real time on your CPU. | 07, 24, plan |
| Streaming Sortformer | Not worth it | Beaten by Nemotron 3, 21.7 against 12.8. | 07 |
| Repair Sortformer's silent moments | Not worth it | Adds .48 s, and the newer model is better anyway. | 07 |
| pyannote, diart or DiariZen as the live labeller | Not worth it | Made for recordings; useful for offline labels. | 07 |
| Replace CAM++ with ReDimNet | Test first | 4.2 against 5.9% error at 1 s, on English interviews; same size. | 07 |
| Replace CAM++ with ERes2NetV2 | Later | 4.9% at 1 s, but 2.5 times larger. | 07 |
| Remove the language effect from voice prints | Later | 2.97 to 2.18% error with no retraining, in one study. | 07 |
| Word-level speaker repair by a language model | Later | Seen by title only. | 24 |
| Newer labellers not read (FASTDIAR, LS-EEND, TS-VAD) | Later | No evidence read; the last one needs voice profiles first. | 07 |
| Train your own speaker labeller | Not worth it | The leading one took 64 large GPUs. | 07 |
| Recognize people across sessions | Not worth it | Privacy burden for little value. | 07, 09 |
| Context from the same speaker only | Not worth it | Worse than using everyone's last line, in September. | 01, 07 |
| Let the user tap "ignore this voice" | Later | Safer than muting background people automatically. | 24 |

## Overlap

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Listen again from where the second speaker starts | Ranked #13 | 0.2–0.7 points on the table microphone; no new model. | 24, plan |
| Gate today's separation so it only adds the second speaker's line | Ranked #14 | Merged today; gates should stop false lines. 0.4–1.6 points on the table microphone (estimate). | 24, plan, second pass; seq 195 |
| Six gates against duplicates and invented turns | Ranked #14 | Overlap length, stream choice, activity, confidence, duplicates, separate unspoken line. | 24, plan |
| Overlap separation as merged today (SC2) | Already in | Words found in overlap .530 to .717 in streaming; clean audio unchanged. An earlier version lost both checks. | 24, second pass; seq 195 |
| Offline test of three separators on the same overlaps | Test first | Stop if the best recovers under 30% of about 103 extra lost words. | 24 |
| Offline test of the public two-speaker Cohere fine-tune | Test first | No accuracy published; one evening shows what training could recover. | 24, plan |
| Separation always on | Not worth it | About 80% of table words have no heavy overlap; it harms the louder speaker. | 07, 24, plan |
| Overlap detector | Already in | Built, off. 1.02 ms per step; changes #5, #9, #13 reuse it. | 24; seq 150 |
| Use overlap to mute lines | Rejected seq 76 | Flagged 3 of 16 false lines. | 24; seq 76 |
| Freeze updates during overlap (module M26) | Rejected seq 168 | No clear effect; left off. | 24; seq 168 |
| Feed a blend of mixed and separated audio | Not worth it | Would change the main line; the similar noise mix gave .240 against .243. | 24 |
| Blank a separated stream that copies the original | Ranked #14 | Only as a veto on the second speaker's stream. | 24 |
| Check separated words against the original audio | Ranked #14 | Unpublished idea; about 60 ms. | 24 |
| TIGER large instead of small | Test first | Twice the CPU time; one arm of the offline test. | 24 |
| SepReformer or MossFormer2 | Test first | 48.9 to 15.6 on synthetic full overlap; no real result. One offline arm. | 07, 24 |
| TF-GridNet | Not worth it | 2 s of CPU per second of audio. | 24 |
| GTCRN-SS or causal phone-call separators | Not worth it | Telephone quality, simulated tests, no weights or word errors seen. | 07, 24 |
| Separator trained on real overlaps | Needs training | Best systems still leave 47–64% errors on real overlap. | 07, 24 |
| Extract one person's voice as the front door | Not worth it | 58–91% errors on real mixtures. | 07 |
| Extract one person's voice inside long overlaps only | Later | Low expected return; keep only if more confident. | 07 |
| Teach Cohere 2.0 to write two speakers | Needs training | +1 to 3 points at the table (estimate); rented 24 GB GPU and new release rules. | 07, 24 |
| Small separator inside the frozen recognizer (Sidecar) | Needs training | Trains few weights, but failed on a new language: 29–56% error. | 24 |
| DiCoW speaker-aware recognizer, live | Not worth it | Another large model, one pass per speaker, English-trained. | 07, 24 |
| DiCoW repairs flagged overlaps offline | Later | For notes or labels; 19.0% on one-microphone meetings. | 07 |
| Multi-speaker Parakeet | Not worth it | English only. | 07, 24 |
| VibeVoice streaming recognizer with speaker tags | Not worth it | First text after 2.5–3.5 s; 78% errors in dinner-table overlap. | 07, 24 |
| Reward training with fixed speaker tags | Not worth it | Needed 64–120 large GPUs; keep only the tag idea. | 07 |
| Other speaker-aware recognizers not read (DM-ASR, MOSS, TagSpeech) | Later | Titles only; read them if this path opens. | 07 |
| During short overlaps, keep the main speaker and do not cut | Later | 73% of sampled phone overlaps involve short agreement words. | 07, plan |
| Tell users "two people are talking" in long overlaps | Later | Simple, honest fallback; no number. | 07 |
| Mark which noisy chaos losses are overlaps | Do | Not logged today; needed before spending on #13 or #14. | 24 |
| Measure how much real users overlap | Do | 3.8% of time on phones; about 20% of table words. | 07, plan |
| Count how many duplicate lines SC2 adds | Do | Urgent now that it is merged. Break-even is about one false four-word line per 320 words. | 24, second pass |

# Ideas: translating and speaking

How to read the verdicts is explained on the **Every idea** tab.

## Commit timing and delay

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Split each word's delay into heard, confirmed, translated, shown | Do | Half a day; do it before any further delay work. | 01, 12, 25 |
| Release what two drafts agree on | Already in | Audio clock 6,858 to 5,102 ms. Same as the best 2026 systems. | 04, 25; seq 34 |
| Hold back the last two word pieces | Already in | 5,102 to 4,717 ms when added; now a removal candidate. | seq 37 |
| Remove the two held-back pieces, then the third matching decode | Do | Five stacked brakes hold about .44 s; 50–150 ms may return. Test removal overnight. | 25, plan; seq 37, 92 |
| Release after four waiting words | Already in | Saved 77/107 ms; clause release may now cover it. | seq 38 |
| Cut at connecting words | Already in | Part of 4,821 to 4,370 ms; suspected in early cuts. | seq 80, 81, 82 |
| Remove the four-word release and connective cuts | Test first | Clause release probably covers both. | 25, plan; seq 38, 82 |
| Early drafts and a second request | Already in | Same batch, about 4,821 to 4,370 ms. | seq 77, 78 |
| Translate and commit in the background | Already in | Compute ratio .350 to .313, then .310 to .199. | seq 39, 54 |
| Cut at sentence ends without punctuation | Already in | Five cuts in total, all right. | seq 88 |
| Remove cuts at unmarked sentence ends | Do | No held-out gain; backlog 10. | 25, plan, backlog 10; seq 88 |
| Listen again to doubtful starts | Already in | Logged as harmless, which means no gain. | seq 99 |
| Remove re-listening to doubtful starts | Do | It spends decodes and earned nothing; backlog 10. | 25, plan, backlog 10; seq 99 |
| Remove the sure-word shortcuts, one at a time | Test first | Part of the 12-setting night; they overlap with other brakes. | 25; seq 106 |
| Remove re-listening after gaps, once #9 works | Test first | Rested on 4 changed turns. | 25; seq 65 |
| Remove the 0.9 s backup request | Test first | Provider order came later; judge it on the slowest lines. | 25; seq 78, 89, 90 |
| Remove merging of fragments up to four words | Test first | Added for the old, smaller recognizer. | 25; seq 31 |
| Remove context turns for the cloud translator | Test first | Judge on wrong-person errors, not COMET. | 25; seq 125, 135 |
| Three matching decodes at a 1 s step | Rejected seq 25 | Added 676/946 ms. Adopted later with a faster step (seq 92). | seq 25 |
| 0.5 s step with three matches | Already in | Delay fell to about 3,938 ms. | seq 91, 92 |
| Shorter steps (0.7, 0.5, 0.3 s) on the early system | Rejected seq 14–15 | COMET fell on ns and v3; logged as inconclusive. | seq 14, 15 |
| Faster or self-adjusting steps | Rejected seq 107 | Word error rose up to .0077. | 25; seq 107 |
| 0.4 s step | Rejected seq 143 | 2,595 ms, but COMET -.0195. | 25; seq 143 |
| Step faster only while a sentence waits | Not worth it | At most 80 ms for 1.5 times the decodes. Backlog 7. | 05, 25, plan, backlog 7 |
| Confirm by seconds of evidence, not number of matches | Later | The one untested variant of fast steps; try once on saved audio. | 25 |
| Decode at once when a pause starts | Later | Saves at most part of one 0.5 s step; head start already hides much. | 05, 08 |
| Confirm early when the model is sure | Already in | 3,665 to 3,312 ms. | seq 106 |
| Confirm by attention; merge two-word pieces | Already in | 2,812 ms, with two context turns. | 02, 25; seq 124, 125 |
| Confirm sentences earlier, three versions | Rejected seq 100, 102, 103 | Saved 300–410 ms; held-out word error rose .0014–.0022. | 25; seq 100, 102, 103 |
| Re-measure earlier confirmation on today's system | Later | Perhaps 50–150 ms now; first repair references and decide the trade. | 25 |
| Head start on translation | Already in | 3,955 to 3,789 ms; the shorter version gave 2,772 ms. | 04, 05; seq 101, 129 |
| Longer head start | Rejected seq 105 | 3,680 ms for 23.5% more calls. | seq 105 |
| Draft on every new word, two versions | Rejected seq 94–95 | Spoke before meaning settled: 열흘 became "two weeks". | 23; seq 94, 95 |
| Several drafts in parallel | Rejected seq 122 | The provider queued them: 7,336 ms. | 25; seq 122 |
| Faster pickup of results | Already in | 107.7 to 44.6 ms. Change #18 goes after the rest. | seq 108 |
| Stream drafts as they are written | Already in | First piece after 49 ms local, 403 ms cloud. | seq 146 |
| Release at clause ends | Already in | Mean 3,129 ms; held-out into English 728 ms faster. | 04, 25; seq 117, 118 |
| Commit at Korean clause endings | Already in | Optional only: 468/218 ms faster, but judges said 5–9. | 08; seq 55 |
| Two-word minimum | Rejected seq 128 | 49 ms slower, COMET -.0043. | seq 128 |
| Cut run-on speech at 20 words | Rejected seq 79 | It split number lists. | seq 79 |
| Special handling of "…" and abbreviations | Rejected seq 36 | COMET -.0022 and 45 ms slower. | seq 36 |
| Do not cut after titles such as "Mr." | Already in | 7 of 7 cuts fixed. | seq 187, 191 |
| Join fragments with memory | Rejected seq 53 | English to Korean COMET -.0213; judges 4–10. | 24; seq 53 |
| Merge fragments up to four words | Already in | Held-out false breaks 86 to 63. | seq 31 |
| Learned rule for when to stop waiting | Rejected seq 165 | 32 ms slower live; its 5% error promise became 6.95%. | 25, plan; seq 155, 161, 165 |
| Combine word age, margin, distance and speaker change | Not worth it | Same signals as the learned rule; 60–100 ms realistic. Backlog 5. | 25, plan, backlog 5 |
| Small network picks which words must wait | Not worth it | Even a perfect one barely won: 6.3 against 6.5% error. | 25, plan |
| Statistical word-stability model | Not worth it | The combined model added almost nothing on one test. | 25 |
| Release only what all likely continuations share | Ranked #15 | One study favoured immediate release, 18 against 16 of 30. Change #15 tests it with made-up endings on saved drafts. | 25, 34, 35 |
| Accept almost-equal drafts as agreement | Not worth it | 0.3–1 s faster, but its authors dropped it for quality. | 04 |
| Use the translator's stop-or-continue probability | Later | Strong in print (48.2 to 75.1), untested on top of agreement; delay is near its floor. | 04, 25 |
| Watch the translator's attention to decide | Not worth it | Needs a patched engine per language pair; mixed results. | 04 |
| Hold the Korean main verb until the sentence ending | Test first | Clause rules may already do it; check with 100 negation sentences. | 04, 08, plan |
| Hold a number until its counter is heard | Ranked #1 | Part of the number check; prevents half-heard amounts. | 04, 22, plan |
| Never release half a Korean word | Test first | Cheap check of the existing rule. | 04, plan |
| Guess the Korean verb before it is spoken | Not worth it | A wrong guess is spoken and cannot be taken back. | 04 |
| Release word by word | Not worth it | The floor is word order; Korean particles change and the voice breaks up. | 04, 25 |
| Cut every 6, 8 or 10 seconds | Not worth it | September: COMET .66–.77, below punctuation cuts. | 01, 08 |
| Cut at small grammar units | Already in | Clause cuts do this; 38.5 against 23.2 BLEU in print. | 04, 25 |
| Maximum wait for run-on speech | Already in | 30 words, or four waiting words. | 01, 08, digest |
| Chunks of 1.6–3.5 s cut at pauses | Not worth it | Works only if the translator can hold back; yours already re-translates. | 08 |
| Show a marked draft line on screen | Test first | Live draft translation is already wired in. Feels about 0.8 s faster, but bends your "no withdrawal" rule, so ask users. | 04, 25, second pass; seq 119 |
| Recognizer writes a "translate now" token (SEG) | Needs training | September: it mostly learned pauses and hurt other languages. Nothing was tried on Cohere. Change #15 needs no training. | 01, 03, 04, 08, second pass |
| Small separate head predicts translation points | Needs training | Cannot change the words. Old Qwen3 model: boundary separated .90 by layer 9. Change #16 tries text first. | 03, 35, second pass |
| Use old SEG text as a soft hint | Later | Text-side hint only, never a hard cut. | 04 |
| Translator trained with read and write tokens (EAST) | Needs training | Best recipe if a local translator is ever tuned; no Korean test. | 25, plan |
| Older wait-token translator (TransLLaMa) | Needs training | Beaten by other systems at similar delay. | 25 |
| Reward training for timing (SeqPO-SiMT, SimEvolve) | Needs training | No Korean; COMET misses Korean subject errors. | 04, 25 |
| Train on prefixes that stay stable | Needs training | Adds only 4–7 points over the free version. | 04 |
| Model that appends only (Conversational SimulMT) | Not worth it | Speed is already hidden, and Hy-MT2 gets worse with context. | 25 |
| Endless-turn speech translator (InfiniSST) | Needs bigger GPU | 8-billion-parameter model, no Korean. | 25, plan |
| Big audio model labels ideal release times (Babelfish) | Needs bigger GPU | 30-billion-parameter model, Chinese–English; useful only for labels. | 04 |
| Wait a fixed number of words | Not worth it | 48.2 against 75.1 for a confidence rule. | 04 |
| Cut text with a sentence-splitting model (SaT) | Later | Not read; clause rules already exist. | 08 |
| Language model tuned to choose cut points | Needs training | Seen by title only. | 08 |
| Always print lost words beside every delay number | Do | A lost line has no delay, so losing speech looks fast. | 12, 25 |
| Very short 160 ms steps | Not worth it | Korean error rose 6.2 to 40.7% on a similar re-decoding recognizer. | 02, 05 |

## Translation

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Compare numbers in source and translation before release | Ranked #1 | 2–5 serious errors removed per 300 lines (estimate). | 03, 04, 22, 25, seed CP-10 |
| Ask once more with expected numbers, then show source digits | Ranked #1 | Number post-editing cut errors 25.7 to 4.4% in Chinese–English. | 22, plan |
| Flag a list item without its count | Later | Would catch "삼겹살, 목살 둘"; add after the basic check. | 22 |
| Block or correct on negation flips | Not worth it | Several of 5 flagged flips were false. | 04, 22, 25 |
| General check that the source supports the translation | Not worth it | Numbers only; 16 of 18 inventions already fall under the cutoff. | 25, seed CP-10 |
| Korean subject cue for the cloud translator | Ranked #11 | 40–60% of wrong-person errors (estimate); now also remembers who asked whom. Count them first. | 22, 37, plan |
| Write the missing pronoun into the source for Hy-MT2 | Ranked #11 | Needed because extra context makes this model worse. | 22, plan |
| Re-translate finished lines and replace released text | Rejected seq 188–189, 192 | Judges liked it 39–14 in total, but released text must not change. | 22, 25; seq 188, 189, 192 |
| Re-translate finished lines for saved notes | Do | One day; +.005 to .010 COMET in notes. Your decision. | 22, 25, plan, backlog 3 |
| Re-translate lines whose voice has not played | Ranked #2 | Shares one call with the short spoken form. Your decision. | 22, plan |
| Re-translate for English to Korean only | Ranked #2 | Backlog 3 as written; judges give no reason to exclude the other direction in notes. | 22, backlog 3 |
| Use re-translated lines as context for the next ones | Test first | Could help or hurt; showing the model its own text hurt before (seq 49). | 22 |
| Stronger cloud model for finished lines only | Test first | People scored Gemini 3.1 Pro 83.5, DeepSeek V4 Pro 74.4, English to Korean. | 22, plan |
| Politeness check on Korean output | Ranked #2 | One rule stops "you can" becoming 넌 할 수; one day. | 04, 22 |
| Session settings for politeness and gender | Later | Helps drift; never guess gender. | 04, 07 |
| Send both hearings to the translator on doubtful lines | Ranked #10 | About 7–8 of 50 meaning errors repaired (estimate); needs the second recognizer. | 04, 22 |
| Send several transcripts on every line | Not worth it | The closest published variant lost, 40.6 against 41.6; small models get worse. | 22 |
| Mark low-confidence words in the prompt | Not worth it | Filtering beat marking; a strong recognizer leaves little to fix. | 04, 22 |
| Meaning-difference score | Already in | Built, not connected: .9375 on its test. | 22; seq 154 |
| Hold the voice when two hearings differ in meaning | Later | +0.5–1 s of voice delay on 5–10% of lines; needs change #10. | 22 |
| Check spoken lines in the background and only log | Do | 1–2 days; counts critical errors you cannot see now. | 25, plan, seed RF-02 |
| Say an uncertain name more generally | Later | Needs a doubt signal; wrong names sound confident today. | 22, 25, seed HI-04 |
| Spoken self-correction after a mistake | Later | Not built; only a tracker for speakers' own corrections exists. A false correction is worse than silence. | 04, 22, 25, second pass, seed HI-07; seq 156 |
| DeepSeek V4.1 Flash as the cloud translator | Already in | ns COMET +.0369; best of the tested cloud models at .8516. | 22; seq 40, 110, 112, 131 |
| Gemma 4 31B in the cloud | Rejected seq 110, 112, 131 | .8455 against .8516. | 22; seq 110, 112, 131 |
| Qwen3.8 Flash in the cloud | Rejected seq 110, 112, 131 | .8415 against .8516. | seq 110, 112, 131 |
| Claude Haiku class in the cloud | Rejected seq 110, 112, 131 | .8398, and about 1 s to the first word. | 22; seq 110, 112, 131 |
| Switch live translation to Gemini or GPT | Not worth it | Better Korean, but 1–3 s to the first word. | 22 |
| Hy-MT2 1.8B as the local translator | Already in | Mean 285 ms, slowest tenth 478 ms, 1,987 MB. Nothing better fits beside the recognizer. | 04, 22, second pass; seq 123, 137 |
| No earlier context for Hy-MT2 | Already in | COMET +.011/.028; repeats gone. No-context lab score .7923 against .7545. | 22; seq 8, 9, 130 |
| One context turn for Hy-MT2 | Rejected seq 144 | COMET .7274 to .6738. | 22; seq 144 |
| Context only on short lines | Rejected seq 28 | COMET -.003, repeats 1 to 5. | seq 28 |
| Hy-MT3 1.8B | Rejected seq 126 | COMET .0056 lower and 619 ms slower. A recheck on today's fast engine is cheap. | 22, 33, second pass; seq 126 |
| Gemma 3, Qwen3 or TranslateGemma 4B, local | Rejected seq 33 | English to Korean fell .022–.032. | 22; seq 33 |
| Hy-MT2 7B | Needs bigger GPU | About 8 GB; on the CPU only for notes. | 04, 22 |
| Gemma 4 small models on the CPU | Not worth it | 1.2–2.3 s per line against .285 s now. | 22 |
| Older local translators (MADLAD, NLLB, Tower, raw Qwen 3.5) | Not worth it | Raw Qwen 3.5 came last of 29 for Korean, 18.9 of 100. | 04 |
| Google Translate | Not worth it | 63.5 against 74.4 for DeepSeek V4 Pro; fallback only. | 01, 04, 22 |
| Hand-checked phrase sets per scene for the local translator | Ranked #17 | 10–25% of local-only term errors (estimate); the conversation only picks the set. | 22, 37, plan |
| Tune the local translator on Korean chat | Needs training | 35 to 68 on chat, but 65.5 to 53.2 on general text. | 04, 22 |
| Train on interpreter-style sentences | Needs training | 0.3–0.8 s less lag on long turns (estimate). | 10 |
| Two context turns for the cloud translator | Already in | Part of 2,812 ms build. | seq 125 |
| Context in both languages | Already in | Lab +.0093; 2,736 ms. | seq 135 |
| Three to five turns with speaker tags | Later | Helps dropped subjects; longer prompts, and wrong labels mislead. | 04 |
| Spoken style and context on fragments | Already in | Held-out English to Korean +.0178. | seq 46 |
| Continue from words already spoken | Already in | 6,877 to 5,595 ms. | 04; seq 47, 48 |
| Show the model its last draft | Rejected seq 49 | 1,042 ms faster, COMET -.007 to -.026. | 25; seq 49 |
| Add a hint about the source | Rejected seq 26 | COMET -.006. | 22; seq 26 |
| Strip fillers before translating | Rejected seq 27 | COMET -.001. Shorten only the spoken version instead (#2). | 22; seq 27 |
| Tell the model the draft is unfinished | Rejected seq 127 | 200 ms slower, COMET -.0013. Conflict: note 04 called this free. | 04; seq 127 |
| Beam 4 for Hy-MT2 | Rejected seq 20 | No effect. | seq 20 |
| Glossary for the local translator | Already in | Kept, while context turns were rejected. | 22; seq 144 |
| Retrieve two similar example translations | Later | +0.2–0.8 in one 2026 system; not tried here. | 04 |
| Automatic prompt tuning (GEPA) | Later | +.005–.015 COMET (estimate); needs 450 checked items. | 11 |
| Step-by-step thinking prompts live | Not worth it | Helps dropped subjects (2.37 to 2.68) but far too slow. | 04, 22 |
| Quality-score model blocks bad lines live | Not worth it | Tracks conversation success at .31 at best, and costs a call. | 04, 12, 22 |
| Translate back and compare, live | Not worth it | Another call of about .5 s on every line. | 22 |
| Short Korean clauses joined like an interpreter | Test first | A prompt style for English to Korean; no Korean number. | 04 |
| Check which licence file came with Hy-MT2 | Do | Apache 2.0 since 27 May 2026; an older copy may hold older terms. | 22, plan |
| Train the translator on recognizer-style mistakes | Needs training | +2.6 to 5.7 COMET points as part of a bundle; no Korean. | 04 |
| Ready simultaneous translator for Chinese–English (Hy-SimulMT 30B) | Needs bigger GPU | No Korean, and far too large. | 04 |

## Voice output and cloning

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Short spoken version while a line waits | Ranked #2 | 39 skipped lines of 299 to about 10–20 (estimate). | 22, 25, plan, seed HI-03 |
| Leave fillers out of the voice | Ranked #2 | Safest thing to omit; the caption stays complete. | 22, 25, seed HI-02 |
| Merge two or three old waiting lines | Ranked #2 | Part of the same lane; check facts with the number check. | 22 |
| Trim silent edges, 120 ms between lines | Ranked #2 | Worth about 1.08 times speed. | 23, plan |
| Stretch finished audio by up to 1.15 times | Ranked #2 | Unlike model speed, no word disappears. | 23, plan |
| Predict clip length and plan the queue | Ranked #2 | Supertonic knows the length before making sound. | 23 |
| Skip old lines when far behind | Already in | Median wait 17.0 to 3.2 s, but 39 of 299 lines lost. Keep as last resort. | 23; seq 179 |
| Mark skipped lines on screen | Ranked #2 | Today the listener never knows. | 23, plan |
| Make every translation shorter, always | Not worth it | Quality fell sharply at 32–36% shorter; about 15% is safe. | 22, plan |
| Voice module with Supertonic on the CPU | Already in | Compute was .277 of real time; synthesis is about 32% faster since today. Off by default. | 23, second pass; seq 148, 194 |
| Turn the server voice on by default | Test first | Your decision; it also gives the echo canceller a known signal. | 23, plan |
| Voice speed 1.45 and word handling | Already in | The digest line is unclear; 1.5/2.4% looks like the error after the fix. | 23; seq 177 |
| Read ledger line 177 again | Do | Two minutes; settles whether 1.45 is safe. | 23 |
| Voice speed 1.6–1.8 | Rejected seq 177 | Loses words. | 23; seq 177, 179 |
| Voice in the browser | Already in | Lost 9–87% of words depending on loudness. | 23; seq 178 |
| Use 5 or 8 voice steps instead of 3 | Test first | The package supports 5–12. Compare 100 lines by transcribing them. | 23, plan |
| Newest voice work (SC1): numbers, voices, speed | Already in | Merged today: better number reading, distinct voices, about 32% faster synthesis. | 23, digest, second pass; seq 194 |
| A distinct stock voice per speaker | Already in | Merged today. It is only as right as the speaker labels, so re-measure those (change #5). | 09, 23, plan, second pass; seq 194 |
| Mix two preset voices to get more | Later | Cheap trick, unproven. | 23 |
| OpenVoice cloning on top of Supertonic | Already in | Opt-in; similarity only .15–.38. Remove it if a small clone wins. | 23, plan |
| Pokka Mini, small cloning voice on the CPU | Test first | 39.7 times real time on an Apple chip; no Korean-only number. | 23, plan |
| Pokka, larger version | Test first | 9.7 times real time; same doubts. | 23 |
| Ullim, Korean–English cloning voice | Test first | 4.91% Korean error, its own figure; weakest on mixed sentences. | 23, plan |
| Pocket TTS with community Korean | Later | Korean version not opened; only 2.3–2.5 times real time on a server CPU. | 23 |
| Qwen3-TTS cloning | Needs bigger GPU | About .6 GB is free; your samples have no scores. | 09, 23, digest |
| VoxCPM2 cloning | Needs bigger GPU | About 8 GB. Conflict: note 09 ranked it first for a 24 GB card. | 09, 23, plan |
| CosyVoice 3 or Chatterbox cloning | Needs bigger GPU | No room on this laptop. | 09, 23 |
| Very large voices (MOSS, Fish S2, Higgs) | Needs bigger GPU | MOSS needs about 14 GB; Fish ran 4.8 times slower than real time. | 09 |
| Voices with non-commercial licences (Voxtral, XTTS, F5) | Not worth it | Licence, or beaten by others. | 09 |
| X-Voice or OmniVoice | Needs bigger GPU | Fast on an RTX 4090 (.07–.2); no laptop figure, details unread. | 09 |
| Arabic voices (Habibi, Piper Jordanian, phone voice) | Later | Only if Arabic returns. | 09 |
| Other small voices not read (Raon, Magpie, Kokoro, NeuTTS, ZONOS2) | Later | No Korean evidence in hand. | 09, 23 |
| Convert a stock voice into the speaker's voice (MeanVC2) | Not worth it | Uses more CPU than the voice itself; Korean untested. | 09, 23 |
| Fit a Supertonic style file to a speaker | Not worth it | No tool released; the official service closed on 31 August 2026. | 23 |
| Clone only with consent and a sure speaker label | Later | Up to 14% of lines could otherwise use the wrong person's voice. | 07, 09, 23, plan |
| Pick the cleanest 8–15 s as the voice sample | Later | Needed only with cloning; 5.5 s gave .24 similarity, 7.7 s .35. | 06, 07, 09 |
| Clean a noisy voice sample | Not worth it | Similarity .35 to .28. Conflict: note 09 suggests it, note 06 and the plan do not. | 06, 09, plan |
| Give the cloning model the recognizer's transcript | Not worth it | Wrong transcripts raised nonsense from 1.1 to 9–14%. | 09 |
| Update the clone every turn | Not worth it | Drift and mixing of voices; keep one fixed sample. | 07, 09 |
| Reduce the foreign accent of a clone | Later | Accent signal down 73%, but +.25 s. | 09 |
| Score voice similarity on your own scale | Do | Half a day; .15–.38 means nothing without the scorer's name. | 23, plan |
| Rules for reading Korean numbers, counters and mixed words | Already in | Merged today with the voice work. A 150-item reading test is still worth doing. | 09, 22, 23, second pass; seq 194 |
| Re-transcribe 5% of voice lines nightly | Later | Finds silent faults; costs idle CPU. | 09, 23 |
| Retry once when a clip's length looks wrong | Later | Finds 94.7% of failures, but half its alarms are false. | 09, 23 |
| Re-transcribe every clip before playing | Not worth it | Costs the whole clip's time. | 09 |
| Start speaking before the clause is complete | Not worth it | First audio is already about .3 s; seq 94 shows the danger. | 05, 09, 23 |
| Feed text to the voice piece by piece | Not worth it | Saves at most .2 s. | 09, 23 |
| Copy emotion and stress | Later | Only titles read; words and timing come first. | 09, 10, plan |
| Speak only final lines, never the same one twice | Test first | Cheap safety check; the live voice may already do it. | 05, 09 |
| Keep 300–500 ms of voice that can still be cancelled | Later | Useful for unplayed corrections in change #2. | 04 |
| Slow the voice for learners | Not worth it | Whole-sentence slowing caused more errors than targeted slowing. | 23 |
| Show text when a language has no voice | Do | Supertonic's list has no Chinese. | 23 |
| Hidden mark inside generated audio | Later | Notice and consent first; needed if audio is saved. | 09, 23 |
| Train or tune a voice model | Not worth it | One published run used 8 large GPUs for two days. | 09, 23 |
| Speak only the newest line, show the rest as text | Not worth it | Conflict: note 08 suggested it, but lost lines are the problem to fix. | 08 |
| Offline: leave out filler-only lines by rule | Ranked #2 | The local translator has no tested length control. | 22 |
| Phone's stock voice as a backup when audio is late | Later | Needs the voice on by default first. | 09 |
| Talk over the live speaker only with earphones | Later | Avoids echo and two voices in one room. | 08 |
| Pronunciation list for names | Later | Cheap; add with the 150-item reading test. | 09 |
| Add Arabic vowel marks before the voice | Not worth it | Good systems skip them, and wrong marks are worse than none. | 09 |
| Smaller first audio piece from the voice model | Not worth it | First audio already comes in about .3 s, against 2.7 s before it. | 05, 09, 23 |
| Supertonic in 8-bit for less CPU load | Later | Seen by title only. | 23 |
| Mainly English or older voices (IndexTTS2, Spark, VoXtream2, Orpheus) | Not worth it | No Korean, or beaten by others. | 09 |

## Direct speech models

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Replace the pipeline with one speech-to-speech model | Not worth it | None found is open, streaming, suitably licensed and small enough. | 04, 10, plan |
| LIVoice-Simul as a yardstick | Needs bigger GPU | 14 GB. Starts Korean to English after 4.4 s at .825 COMET. | 10, plan |
| LIVoice-Simul as the product | Not worth it | 14 GB, weaker meaning, not intended for use in the EU. | 10 |
| Commercial systems as a yardstick (Qwen, GPT, Gemini) | Later | About $20 per 10 hours against your $5 cap; consented test clips only. | 10 |
| Whisper's built-in translation as an offline alarm | Test first | Shows lines where it heard something and you wrote nothing; no labels needed. | 10, plan |
| Gemma 4 listening to audio as an offline alarm | Needs bigger GPU | About 8–10 GB; catches missing lines, weaker on meaning. | 10 |
| Direct model rescues lines the recognizer failed on | Needs bigger GPU | Helped weak-recognizer languages (11.0 to 17.6 BLEU), not Korean. | 10 |
| Give the translator both audio and transcript | Needs bigger GPU | No published number read; the CPU is too slow. | 10, 22 |
| One language model writes transcript and translation | Needs training | 20–30 days and 100–300 GPU hours for parity at best. | 10 |
| Direct model speaks a fast first draft | Not worth it | Starts at 4.4 s, no faster than your pipeline. | 10 |
| Blend two translators on every line | Not worth it | Double compute, conflicting text, no evidence. | 10 |
| Train a Korean Hibiki | Not worth it | Needs about 10,000 aligned hours; a Korean lab appears to be on it. | 10 |
| Shorten LIVoice's delay with a small add-on | Needs training | 2.8 to 1.8 s in French–English; Korean word order limits it. | 10, 25 |
| Hikari, one retrained Whisper translator | Needs training | 62,000 hours and 96 large GPUs; delay doubles for Japanese. | 25, plan |
| Speech model with a fixed wait (SimulS2S-LLM) | Not worth it | European languages; compute alone adds .8 s. | 25 |
| StreamSpeech, small model that decides when to speak | Not worth it | European pairs; scores not visible. | 25 |
| COMUS, one model with speakers and translation | Not worth it | English–Chinese, abstract only, no weights found. | 07, 25 |
| Seamless models | Not worth it | No first places with human judges; probably non-commercial. | 10 |
| Qwen3-Omni 30B or Voxtral 24B | Needs bigger GPU | Too large even beside a 24 GB stack. | 10 |
| Small direct models (Phi-4, Canary, UniSS, Hibiki-Zero) | Not worth it | No Korean, or weak on everyday speech. | 10 |
| Learn from commercial systems' outputs | Not worth it | Their terms usually forbid it (not checked). | 10 |
| Few-shot tuning of Whisper for one dialect | Not worth it | Another dialect fell from 16.5 to 7.5 BLEU. | 10 |
| Arabic test: direct model against your pipeline | Later | Publishable gap, but Arabic is not a goal now. | 10 |
| Study X-Translator's public code | Later | Closest open copy of your design; the paper body could not be read. | 05, 07, 25 |

# Ideas: system, testing and product

How to read the verdicts is explained on the **Every idea** tab.

## Serving and hardware

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Fast 16-bit recognizer engine | Already in | Compiled, with recorded GPU work (CUDA graph). 3,665 ms; held-out word error .2062 to .2035. | second pass; seq 104 |
| Recognizer in 4-bit | Already in | First way to fit the big model; later replaced by 8-bit. | 05; seq 32 |
| Recognizer in custom 8-bit | Already in | Used in hybrid, local and alpha. Saves memory (2.65 GB), not time: .223 against .195 of real time. | 05, second pass; seq 109, 116, 134 |
| Guess ahead and verify while recognizing | Already in | Same words, 17% less time, with compiled 8-bit. | 05, 25; seq 115, 116 |
| Use the previous partial transcript as the guess | Already in | This is what seq 115 does. The translator has no such guess yet (change #19). | 05, 25, second pass; seq 115 |
| Use the timing head's text as the guess | Later | 4.4 times faster in print but 12% more errors; decoding is only 60 ms. | 02, 05 |
| Faster attention cache | Already in | 15–18% less computing. | seq 134 |
| Custom 8-bit Hy-MT2, two versions | Already in | 2.03 times faster than 4-bit: mean 285 ms, 95.8 word pieces per second. Four hand-written GPU kernels. | 05, second pass; seq 133, 137 |
| Reuse the last draft to speed up Hy-MT2 | Ranked #19 | Not in the engine today. Worth 30–36 ms on ns, perhaps 200 ms on other sets (estimate). | 04, 22, 31, second pass |
| A faster translator, only for speed | Later | Conflict: the plan says no, from 30–36 ms on ns. Other sets gained 200–258 ms. | 25, 30, plan |
| 4-bit translator | Not worth it | Quality -.03 to -.05 on small models. | 04 |
| Keep finished encoder work and decode only the tail | Not worth it | Under 30 ms of delay; seq 114 saved 3%. Useful only for more rooms. | 25; seq 114 |
| Cache finished 8 s windows | Not worth it | Works for the old Qwen recognizer's design only. | 02, 05 |
| Separate small model that drafts words | Not worth it | Each step writes few words; the old transcript is a free draft. | 05 |
| Ready-made engines (vLLM realtime, SGLang, TensorRT, CTranslate2) | Not worth it | Their gains appear at 32 or more streams; vLLM serves only one timing head. | 05, 21 |
| llama.cpp version of the recognizer for the CPU | Later | 1.3 times real time on 4 old cores; fine for offline labels. | 05, 21 |
| Unload models when idle | Not worth it | All models run within the same second. | 05 |
| Local translator takes over when the cloud fails | Already in | 0 of 8 lines lost in a 30 s outage. Change #20 moves it to the CPU and frees about 2 GB. | 05, 32, 33; seq 109, 120 |
| Survive outages and reconnect | Already in | 40 s outage: 1–5 to 38 of about 40 lines. Leave it. | 05, plan; seq 97, 180, 181, 182, 183, 184, 185 |
| Fixed order of cloud providers | Already in | Wafer first; about 4,446 to 4,258 ms with retry elsewhere. | seq 89, 90, 93, 121 |
| Fully local profile | Already in | First build: COMET .7435 at 3,485 ms; now .7489 at 2,719 ms. | seq 123, 163 |
| Server profiles: cloud, hybrid, local, alpha | Already in | One build measured 2,717 ms. Alpha combines today's work and peaks at 5,821 MiB. | second pass; seq 138, 158, 163, 169, 196 |
| Full refactor of the stack | Already in | Done with the degraded-cloud test. | seq 119 |
| Fix for lines arriving late in long runs | Already in | Slowest tenth 8.56 to .67 s. | seq 171 |
| Startup check and room limit | Already in | Merged; the right number of rooms is still your decision. | 05; seq 183, 184 |
| Readiness check | Already in | 0 invented lines in 300 s of noise during it. | seq 145 |
| Fixed order on the GPU: final, live, translation, background | Later | Matters with several rooms; then it stops stalls. | 05, plan |
| Put background checks on the CPU | Do | The GPU has about .6 GB free, only about .3 GB in alpha, and runs one job at a time. | 21, 24, plan, second pass |
| Cheaper decoding to serve more rooms | Later | 60 ms of each 500 ms step; helps rooms, not delay. | 25, plan |
| Drop partial decodes, never audio, when overloaded | Later | The soak fix already holds; add if rooms grow. | 05 |
| Watchdog that restarts a stuck engine | Later | No such failure in the digest. | 05 |
| Use a 24 GB card | Needs bigger GPU | Opens live speaker labels, full second recognizer, real cloning. Your decision. | 05, plan |
| Second cheap GPU for the voice | Needs bigger GPU | The voice runs on the CPU today, so little reason now. | 05 |
| Switch to WebRTC transport | Later | No speed gain measured; useful later on weak mobile networks. | 05, 06 |
| Voice detection, echo and audio buffer on the phone | Later | Saves upload time; 1–2 days. | 05 |
| Recognizer on the phone | Not worth it | Two recognizers would disagree on screen; Korean quality unknown. | 05 |
| Start translation and voice before the turn ends | Already in | Translation has a head start, and first-clause voice preparation merged today: first speech 310 to 259 ms, one clip. | 04, 05, 08, second pass; seq 197 |
| Save a trace for every line through all stages | Do | Needed for the delay split and the "voice but no text" alarm. | 05, 12, plan |
| Watch muted lines, language flips, queue, skips and stalls | Do | Needs no reference texts. | 05, plan |
| Stop calling a failing provider for a minute | Later | Backup request and local fallback already cover most of this. | 05 |
| Run on your own RTX 4090 over the network | Needs bigger GPU | Possible only if audio may go to a machine you own. Your decision. | plan |
| Split the GPU in hardware between models | Not worth it | Laptop and consumer cards are not known to support it. | 05 |

## Evaluation

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Cache translations by exact request in every replay | Do | Smallest visible COMET change falls from about .024 to .013; one day. | 25, plan |
| Count missing, misheard and added words separately | Do | 453 of 706 v3 errors are added words, many of them fillers. | 11, 12, 25, plan |
| Score a lost or unspoken line as zero | Do | Otherwise deleting speech looks like progress. | 11, 12, 25, plan |
| Repair reference texts, starting with 17 bad ones | Do | Up to about .008 COMET of false error. | 25, plan |
| About 40 regression clips, one per known failure | Do | A fixed failure cannot return unseen; 1.5 days. | 11, 12, 25, plan |
| One overnight test that removes settings one by one | Do | Backlog 10, widened from 2 to about 12 settings. | 25, plan, backlog 10 |
| Fresh sealed recordings with new people and scenes | Do | 30 minutes show about .015 COMET, 60 minutes about .010. | 11, 12, 25, plan, backlog 8 |
| Blind human comparison by two bilinguals | Do | 85 decided pairs show a 65:35 preference. | 12, 25, plan |
| About 150 yes/no key-fact questions | Do | Sees wrong numbers and persons that COMET misses; the plan's merge gate needs it. | 11, 12, 25, backlog 8 |
| Stop deciding by v3 word error | Do | 64% of its counted errors are added words. | 25, plan |
| Change the COMET limit from -.005 to -.010 | Do | A true loss of .01 passes today about 30% of the time. | 25, plan |
| Compare with the v2 release every 10 merges | Do | Catches slow loss that single tests miss. | 25, plan |
| Run the same system against itself to learn the noise | Do | Assumed spread values drive every sample size here. | 11, 12, 25 |
| Resample whole conversations, not lines | Do | Ordinary intervals covered the truth 69% of the time in one simulation. | 11, 12 |
| Screen on few conversations, confirm on fresh ones | Later | 14 to .2 false accepts per 40 ideas in simulation; needs more recordings. | 11 |
| Lines whose meaning arrives within 4 s as the main score | Later | Quality at a deadline is already scored; planted facts and playback times are missing. | 12, second pass; seq 147 |
| Replace one stage at a time with the truth | Later | Seq 56 did part of it; a full ladder shows which stage loses what. | 11, 12 |
| Where is quality lost? | Already in | v3 COMET: live .7984, offline recognition .8149, perfect transcript .8446. | 25; seq 56 |
| Audit of lost words | Already in | Streaming lost only 4 words then; logged as inconclusive. | seq 5 |
| First baselines | Already in | COMET .7073, 3,838 ms. | seq 1, 2, 3, 4 |
| Test faster than real time | Already in | Same results, 287 to 59 s. | seq 6 |
| Build the v3 set and recheck on it | Already in | Two earlier wins held. | seq 10, 11 |
| Noise check and comparison with the shipped system | Already in | Better quality, slower then. | seq 96, 98 |
| Stress test on street interviews | Already in | 412 lines, 0 loops. | seq 136 |
| Comparison with older pipelines | Already in | Cloud .7716 against .7077 and .6836, Korean to English. | 25; seq 139 |
| Separate harmless from harmful differences | Already in | 40–58% of beam differences are harmless. | seq 147 |
| Recheck of version 2 settings and metrics | Already in | No clear quality change; version 2 stays. | seq 162, 163, 169 |
| Table-microphone meeting | Already in | 27.5% error live, 27.0% offline: streaming is not the cause. | 21, 24; seq 193 |
| More meetings: rest of ES2011, NOTSOFAR, DiPCo | Later | Needed before judging overlap work; an earlier download failed. | 24, digest |
| Korean phone conversations (MagicHub) | Test first | 5.2 hours, one channel, overlap tags; research use only. | 12, 24 |
| Newer real-world speech set (GigaSpeechBench) | Later | One recognizer went from 4.5 to 12.9% Korean error on it. | 12 |
| Record dinner-style talk with close microphones as truth | Later | The only true match for your use; about 11–12 days for the full plan. | 07, 12, 24 |
| Front-end comparison table: noise, level, distance, echo | Later | The first slice takes a day; fold it into the microphone check. | 06 |
| Mix your own dev lines into controlled overlaps | Later | For finding faults, never for claiming gains. | 24 |
| Synthetic voices as test speech | Later | Ranks systems well, but is 6–10 points too easy. | 11, 12 |
| Replay saved partial transcripts to test release rules | Already in | The replay tool exists (replay\_lab.py). Still check that its ranking matches real runs. | 04, 11, second pass |
| Feed the scorer fake systems with known answers | Do | Half a day; finds silent scorer faults. | 11, 12 |
| Check that bench and live server agree | Test first | Bench delay did not describe the server before seq 171. | 01, 12, digest |
| Measure delay at the listener with a third recorder | Later | Server logs missed 9–22% of real waiting elsewhere. | 05, 12 |
| Test how much delay people accept | Later | Same output at +0, +.5, +1 s; no study found. | 12, 25 |
| Two-person tests counting facts understood | Later | 8–10 pairs per release; 4–5 days. | 12 |
| LongYAAL as the delay measure | Already in | Right 94% of the time on long audio; an older one 82%. | 12, digest |
| Older delay measures (StreamLAAL, first result, paced ratio) | Not worth it | Wrong ranking, or they measure the file's length. | 01, 12 |
| COMET variants for live translation | Not worth it | Japanese only; gain .04 in agreement. | 12 |
| Reference-free score as a merge gate | Not worth it | Reward on such a score gave 92% wrong-language output in one study. | 11, 12 |
| Automatic voice-quality scores as a gate | Not worth it | Little or negative agreement with people. | 06, 12 |
| Language model as the only judge | Not worth it | Use only for fixed fact questions checked by people. | 11, 12 |
| Large ready-made test suites (COMPASS, OpenSTBench) | Not worth it | No delay in one, no Korean in the other. | 12 |
| Simulated users | Later | Never checked against real people; text only. | 12 |
| Buy conversation data | Not worth it | Phone lines only; use it if the university already has access. | 12 |
| Listening panel for voice quality | Not worth it | Many raters, little about meaning; 20 clips per release suffice. | 12 |
| Publish your test set as a leaderboard | Not worth it | Destroys its value. | 12 |
| Always compare turn models with plain silence | Do | Only if a turn model is ever tested. | 08 |
| Find why local beats vela on dev but loses on scenes 3–4 | Later | +.043 on dev, -.032 held out; only fresh recordings can tell. | 25, plan |
| Accept both spellings of loanwords and numbers when scoring | Do | Spelling alone was 4.9% of apparent error in one Korean–English set. | 03, 12 |
| Report the worst direction first | Do | Averages hid a 66% loss in one language in September. | 03, 12 |
| Show chrF beside COMET; avoid BLEU for Korean | Later | Catches garbage that COMET forgives. | 12 |
| Ask listeners: clone, or distinct stock voices? | Later | No study compares them; decides whether cloning is worth the work. | 23 |

## The improvement loop

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Keep paired tests, pass rules first, rejected branches | Already in | Better practice than most published loops. | 25, plan |
| Keep the scorer and sealed audio under another user account | Do | About half of agent runs tampered with an editable scorer in one study. | 11, 12, 25, plan |
| Write all merge gates in one file | Do | The delay limit changed from 150 ms to about 1 s without one. | 25, plan |
| A merge must improve its own target or remove code | Do | Simulation: 57–63 harmful changes slip in otherwise, against about 1. | 25, plan |
| Update CLAUDE.md, which describes the old pipeline | Do | The agent reads it. | plan, digest |
| Agent for code and diagnosis, plain search for thresholds | Do | Settings alone reached .98 times the hand-tuned score; code changes 1.10. | 11, plan |
| Automatic search over thresholds (Optuna) | Later | Needs the cached replay first; at most about six settings. | 11 |
| Second model reviews each change for bugs first | Test first | 1.10 to 1.45 times in one campaign outside speech. | 11 |
| Record failures with reason and smallest visible effect | Do | "Not shown" must not be stored as "does not work". | 11, 25 |
| Block ideas that repeat a clear failure | Later | One loop re-tried a banned setting six times. | 11 |
| Create the missing backlog file | Do | Your prompt asks for it and it does not exist. | 25, digest |
| Update or drop the per-experiment HTML reports | Later | Index last changed on 12-22; decide which rule is real. | 25, digest |
| Break the scorer on purpose each week | Later | Half a day to build; finds silent faults. | 11 |
| Stop after five failed tries in one stage | Later | Gives most of a critic's benefit for free. | 11 |
| Reserve final-test cost before starting | Later | The old loop discarded final results twice. | 11 |
| Let the agent flag a problem to a person | Do | Cut cheating from 54 to 9% in one test. | 11 |
| Test several unrelated changes together, then separate them | Later | Saves about half the confirmation runs. | 11 |
| Group failures automatically | Later | Fixed tags are better until there are 1,000 failures. | 11 |
| Replay yesterday's sessions overnight | Later | Needs consent and short storage. | 05 |
| Run automatic tests on GitHub | Later | Never run so far; pushing is not allowed now. | digest |
| Archive modules that are not connected | Do | Intonation, risk rule, old echo fusion. Quiet leveling is now used in alpha, so test that one first. | plan, second pass; seq 151, 155, 164 |
| Evolving code search (AlphaEvolve type) | Not worth it | Simple sampling matched it at equal cost. | 11 |
| Team of planner, critic and writer agents | Not worth it | The gain rests on one run in another field. | 11 |
| Agent tunes the recognizer by itself | Not worth it | Never beat the best ordinary baseline in one study. | 11, plan |
| Agent that rewrites itself | Not worth it | More ways to cheat, no evidence here. | 11 |
| Merges without a person | Not worth it | Small tests cannot catch small harm. | 11 |
| September loop that tuned a segmentation prompt | Not worth it | One prompt adopted ever; its labels were never used. | 01, 11 |
| Statistical privacy tricks to reuse test data | Not worth it | Needs far more data than you have. | 11 |
| Full-precision decoding to remove randomness | Not worth it | Double memory and time, and not the live system. | 11 |
| Plant marker sentences in the sealed set | Later | Shows if sealed text leaks into the agent's notes. | 11 |
| Split effort: worst stage, worst failure, free exploration | Later | 60/25/15% proposed; a rule of thumb. | 11 |
| A person sets the weekly goal and approves merges | Do | Agents miss wrong settings that a person spots. | 11, plan |

## Product and privacy

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Decide whether voice or captions is the product | Do | Captions only would drop change #2 to tenth and echo to last. | plan |
| Notes of the conversation | Already in | Tests pass. | seq 159 |
| Names typed in the app, and seating layouts | Already in | Merged; typed names reach transcripts and notes. Whether "Shared table" is the default is your decision. | second pass; seq 180, 185 |
| Release tag v2.0-rc1 | Already in | Tests pass. | seq 160 |
| Interface for the voice | Already in | 388 tests pass, with the echo guard. | seq 142 |
| Ask each person before cloning their voice | Do | Needed for law and the voice licence. | 07, 09, 23, plan |
| Say and show that the voice is AI | Do | Korean fines may start from 22 January 2027; EU duties already apply. | 09, 23, plan |
| Delete voice data when the session ends | Do | Voice prints can count as sensitive data. | 07, 09, 23, plan |
| Keep voice profiles between sessions | Not worth it | Legal weight for a six-second saving. | 07, 09 |
| Keep audio on the machine | Already in | Only text goes to the cloud. | digest |
| Hold-to-talk buttons, one per language | Later | Certain language and speaker in hard noise; 1–2 days. | 08 |
| Show the source caption and a "translating" sign early | Test first | Cheapest way to make waiting feel shorter; no study found. | 05 |
| Visible rewrites of finished captions | Not worth it | Against your rule; no study either way. | 04, 22 |
| Short tone when a translation fails | Later | Otherwise silence looks like a crash. | 09 |
| Login, session limit and spending cap before public use | Later | Confirmed missing in September; check the new server first. | 01, 05 |
| Record cost per session | Later | $3.19 of $5 was used at M14. | 05, 11, digest |
| Test on real phones, including iPhone | Do | iPhone code was never compiled; loudspeaker echo is unproven. | 23, digest |
| Written consent for test recordings | Do | Needed for sealed recordings; cloning as a separate tick. | 12 |
| Right-to-left Arabic screen and Arabic voice | Later | Only if Arabic returns. | 01, 09 |
| Decide if +.002 word error is fine for .3–.4 s | Later | Today's sets cannot see that loss; repair references first. | 25, digest |
| Two phones, one per person | Later | Separates voices by design; the September server had it, the app did not. | 01 |
| Remove old Google endpoint, fixed address and test flags | Test first | September server leftovers; check whether they survived. | 01, 05 |

# Papers

How far each source was read:

- **M**: main text with results
- **P**: part of it, or a model card or README
- **A**: abstract only

Every page went through a reading tool that returns text and summaries, so **M** doesn’t mean checked line by line. Sources seen only as titles are at the bottom, and no claim in this plan rests on them.

## Could not be read

- [X-Translator](https://arxiv.org/abs/2607.17544): abstract and README only. It is the closest public system to STiTy, so read it yourself first.
- [COMUS](https://arxiv.org/abs/2612.30247): abstract only.
- S3-S2ST (arXiv 2610.36777): named in my reading list, never found.

## Your own papers

- The STiTy paper you attached (M, every page)
- [Voice Memory for Agentic Speech Recognition](https://arxiv.org/abs/2607.26410), which you attached (M, with its appendix)

## Faster inference (changes 18, 19, 20, 22)

- GPU: [Triton precision issue on Ada](https://github.com/triton-lang/triton/issues/12392) (M), [NVIDIA mobile line card](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/documents/proviz-rtx-mobile-line-card.pdf) (M), [matrix kernels measured](https://gau-nernst.github.io/nvrtc-matmul) (M), [IREE commit on FP8](https://opensecura.googlesource.com/3p/openxla/iree/+/442c605b3f85b0728389abb83ad842db38d5108e%5E%21/) (M), [notes on tensor-core instructions](https://github.com/JakeFlasher/NVIDIA_Manuals/blob/main/.claude/knowledge/ptx/ptx-isa-tensor-cores.md) (P, second-hand), [TensorRT quantized types](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-quantized-types.html) (M), [PyTorch CUDA graphs](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html) (M), [CUDA MPS](https://docs.nvidia.com/deploy/mps/appendix-tools-and-interface-reference.html) (P)
- Recognizer: [4-bit encoders on devices](https://arxiv.org/pdf/2604.14493) (P), [token merging](https://arxiv.org/pdf/2609.13151) (P), [MergeASR](https://arxiv.org/pdf/2611.39333) (P)
- CPU: [i9-13950HX](https://www.intel.com/content/www/us/en/products/sku/232149/intel-core-i913950hx-processor-36m-cache-up-to-5-50-ghz/specifications.html) (M), [RTX 1000 Ada laptop review](https://www.notebookcheck.net/Nvidia-RTX-1000-Ada-Generation-Laptop-GPU-Benchmarks-and-Specs.808670.0.html) (M), [low-bit kernels on AI PCs](https://arxiv.org/html/2508.06753v1) (P), [ONNX Runtime threads](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) (M), [when to use AVX intrinsics](https://arxiv.org/pdf/2601.04922) (M), [parakeet.cpp](https://localai.io/blog/parakeet-cpp-asr-on-cpu/) (M), [ik\_llama.cpp comparison](https://github.com/ikawrakow/ik_llama.cpp/discussions/164) (M, tables), [Bitnet.cpp](https://arxiv.org/html/2502.11880v1) (P), [llama.cpp on Intel graphics](https://github.com/ggml-org/llama.cpp/discussions/23313) (P)
- Hy-MT2 files: [2-bit build](https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF) (P), [StreamRevise build](https://huggingface.co/febilly/Hy-MT2-1.8B-StreamRevise-GGUF) (M), [licence discussion](https://huggingface.co/tencent/Hy-MT2-1.8B/discussions/1) (M)
- Looped models: [Dory 2.0](https://arxiv.org/html/2612.47240) (P), [its card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) (P), [an independent test](https://insiderllm.com/guides/dory-2-0-4b-vs-qwen-3-5-9b/) (M), [NVFP4 on an RTX 4090](https://github.com/BenChaliah/NVFP4-on-4090-vLLM) (M), [LatentMT](https://www.alphaxiv.org/abs/2607.18618.md) (P), [Recursive-Transformer for speech](https://arxiv.org/html/2606.09357) (M), [dynamic computation](https://arxiv.org/pdf/2610.09013) (P), [when to stop looping](https://arxiv.org/pdf/2607.20519) (P), [BeNice!](https://arxiv.org/pdf/2610.31633) (P), [looped recognizer](https://arxiv.org/html/2606.04678) (P)
- Small translators: [Hy-MT3](https://arxiv.org/pdf/2611.27673) (M), [LFM2 Korean–English](https://docs.liquid.ai/examples/laptop-examples/lfm2-english-to-korean.md) (M), [TRAC, diffusion translation](https://arxiv.org/pdf/2611.25643) (M)

## Commits without SEG data (changes 15, 16, 21)

- Policies: [SimulSense](https://arxiv.org/html/2509.21932v2) (M), [PsFuture](https://arxiv.org/pdf/2410.04075) (M), [CRESiST](https://arxiv.org/pdf/2611.06501) (M), [segmentation tuned by preference](https://arxiv.org/html/2510.12195v1) (M), [constituent label prediction](https://arxiv.org/pdf/2110.13480) (M), [ProactiveLLM](https://arxiv.org/pdf/2606.00523) (M), [DOA](https://arxiv.org/pdf/2605.31432) (M), [human-like strategies, ACL version](https://aclanthology.org/2026.findings-acl.611.pdf) (M)
- Boundaries and confidence: [Segment Any Text](https://arxiv.org/html/2406.16678v2) (P), [semantic segmentation for recognition](https://arxiv.org/pdf/2305.18419) (M), [Shared Doubt, across languages](https://arxiv.org/html/2605.31220) (P), [PrefixNLI](https://arxiv.org/pdf/2511.01359v1) (M), [adaptive conformal inference](https://arxiv.org/pdf/2106.00170v3.pdf) (M), [chat translation evaluation](https://arxiv.org/pdf/2403.08314) (M)
- Latent signals: [when intent stabilizes](https://arxiv.org/pdf/2606.20113) (M), [turn-taking inside full-duplex models](https://arxiv.org/pdf/2605.20356) (M, some values only in figures), [what Whisper’s layers hold](https://arxiv.org/pdf/2508.15882) (M), [sentence vectors for translation errors](https://arxiv.org/pdf/2608.28776) (M), [semantic entropy probes](https://arxiv.org/html/2406.15927v1) (M, some values only in figures), [predicting the final verb](https://aclanthology.org/2020.findings-emnlp.12.pdf) (M, accuracy only in figures), [change points in sentence vectors](https://arxiv.org/html/2601.18788v1) (M), [Korean–English E5 model](https://huggingface.co/exp-models/dragonkue-KoEn-E5-Tiny-ONNX) (M), [Bayesian surprise in listening](https://hassonlab.princeton.edu/publications/bayesian-surprise-predicts-human-event-segmentation-story-listening) (A)

## Growing memory (changes 6, 17)

- Raising a term’s probability: [cbias, seven methods compared](https://arxiv.org/pdf/2612.12661) (M), [TurboBias](https://arxiv.org/pdf/2508.07014v2) (M), [NeMo word boosting](https://docs.nvidia.com/nemo/speech/latest/asr/asr_customization/word_boosting.html) (M), [names in classroom speech](https://arxiv.org/html/2506.10779) (M), [neural cache for recognition](https://arxiv.org/pdf/1809.08826) (M), [how often rare words repeat](https://aclanthology.org/C00-1027/) (M)
- Learning during a talk: [continuously learning new words](https://arxiv.org/html/2401.04482v4) (M), [PRISM, speech-enriched memory](https://aclanthology.org/2023.emnlp-main.916) (M), [multimodal conversational context](https://arxiv.org/pdf/2609.19765) (M), [ontology memory in conversations](https://arxiv.org/html/2606.13464) (P), [limits of unsupervised lexicons](https://arxiv.org/pdf/2510.09225v2) (M), [spotting spoken repair](https://arxiv.org/pdf/2510.24628) (P)
- Terms in translation: [AutoTerm-SST](https://arxiv.org/pdf/2610.26865) (M), [evidence-grounded terminology](https://arxiv.org/pdf/2607.17766) (M), [DelTA](https://arxiv.org/pdf/2410.08143) (P), [WMT25 terminology findings](https://aclanthology.org/2025.wmt-1.30.pdf) (P), [Hy-MT2 term format](https://raw.githubusercontent.com/Tencent-Hunyuan/Hy-MT2/HEAD/README.md) (P), [DeepSeek V4.1 Flash prices](https://openrouter.ai/deepseek/deepseek-v4.1-flash) (P)
- Memories that corrupt themselves: [Self-Cleaning and Captured Anyway](https://arxiv.org/pdf/2609.25052) (P), [Memory Reward Inflation](https://arxiv.org/pdf/2608.00017) (P), [ConsistencyGate](https://arxiv.org/pdf/2607.22962) (P)
- Agent memories: [ACE](https://arxiv.org/pdf/2510.04618) (P), [RecMem](https://arxiv.org/pdf/2605.16045) (P), [AgentForgetBench](https://www.alphaxiv.org/abs/2612.33038) (P), [ReMEMBER](https://arxiv.org/pdf/2608.09043) (P)

## Numbers, subjects and translation repair (changes 1, 2, 11)

- [Numerical translation with LLMs](https://arxiv.org/html/2501.04927v1) (P)
- [HOMURA, time-limited translation](https://arxiv.org/pdf/2601.10187) (P)
- [Length control by prompt](https://arxiv.org/html/2506.04855v1) (P)
- [Human-like interpreting strategies](https://arxiv.org/html/2601.11002v1) (P)
- [Seed LiveInterpret 2.0](https://arxiv.org/html/2507.17527v3) (M)
- [Context-aware framework for translated conversations](https://arxiv.org/html/2412.04205v2) (P)
- [Korean–English discourse test set](https://aclanthology.org/2025.coling-main.110.pdf) (M)
- [On-device translation of Korean live chat](https://aclanthology.org/2026.aacl-short.1.pdf) (P)
- [GenTranslate](https://arxiv.org/html/2402.06894v1) (P) and [CoVoGER](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.320.pdf) (P): choosing among several hearings
- [LLM correction of impaired speech for translation](https://aclanthology.org/2026.amta-research.3.pdf) (P)
- [Confidence measures and prompting for ASR correction](https://arxiv.org/html/2407.21414v1) (P)
- [Text stability in live captions](https://research.google/blog/modeling-and-improving-text-stability-in-live-captions/?m=1) (P)
- [WMT26 general translation findings](https://aclanthology.org/2026.wmt-main.48.pdf) (P)
- [Hy-MT2 report](https://arxiv.org/html/2605.22064) (M), [HY-MT1.5 report](https://arxiv.org/html/2512.24092v1) (M), [North Small Translate](https://arxiv.org/pdf/2609.13916) (P)

## Simultaneous translation and release timing

- [IWSLT 2026 findings](https://aclanthology.org/2026.iwslt-1.39.pdf) (P)
- IWSLT 2026 systems: [NeMo](https://aclanthology.org/2026.iwslt-1.23.pdf) (M), [MLLP-VRAIN UPV](https://arxiv.org/pdf/2606.17255) (M), [Pinch-AST](https://aclanthology.org/2026.iwslt-1.30.pdf) (M), [Qwen3-Omni at test time](https://aclanthology.org/2026.iwslt-1.27.pdf) (M), [Canary AlignAtt](https://aclanthology.org/2026.iwslt-1.22.pdf) (P)
- [Dynamic lagging with stable-prefix training](https://arxiv.org/pdf/2609.05799) (M)
- [Learning when to commit from partial speech](https://arxiv.org/pdf/2610.02612) (M)
- [SayWhen](https://arxiv.org/pdf/2611.31101) (M), [Selective Lookahead](https://arxiv.org/pdf/2609.37611) (M), [Decode Early, Verify Late](https://arxiv.org/pdf/2611.20064) (M)
- [EAST](https://www.arxiv.org/pdf/2504.09570) (M), [SeqPO-SiMT](https://arxiv.org/html/2505.20622v1) (M), [TransLLaMa](https://arxiv.org/pdf/2402.04636) (M), [Conversational SimulMT](https://arxiv.org/pdf/2402.10552) (M)
- [InfiniSST](https://arxiv.org/html/2503.02969v2) (M), [Hikari](https://arxiv.org/pdf/2603.11578) (M), [SASST](https://arxiv.org/html/2508.07781v1) (M), [SimEvolve](https://arxiv.org/pdf/2610.35042) (M), [Babelfish](https://arxiv.org/pdf/2611.37088) (M), [AlignAtt4LLM](https://arxiv.org/html/2606.03967) (P)
- [Self-speculative biased decoding](https://arxiv.org/pdf/2509.21740v2) (M)
- [Estimating word stability, 2012](https://sls.csail.mit.edu/archives/root/publications/2012/McGraw2-Interspeech12.pdf) (M)
- [Segmentation for Korean–English simultaneous translation](https://aclanthology.org/2020.paclic-1.16.pdf) (M)

## Recognition, invented text and names (changes 6, 9, 10)

- [Cohere Transcribe 2.0 card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (M), [Nano card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (M), [March release](https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release) (M), [Transformers page](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2) (P), [vendor docs](https://docs.cohere.com/docs/transcribe) (M)
- [Qwen3-ASR](https://arxiv.org/html/2601.21337) (M), [Qwen-Audio-3.1-ASR](https://arxiv.org/pdf/2610.28711) (P), [NIM4-ASR](https://arxiv.org/pdf/2604.18105) (M), [Uni-ASR](https://arxiv.org/html/2603.11123) (M), [FireRedASR2S](https://arxiv.org/html/2603.10420v1) (P)
- Streaming models: [Confucius4-R2T2](https://arxiv.org/pdf/2611.06043) (M), [Voxtral Realtime](https://arxiv.org/html/2602.11298v2) (M), [Nemotron 3.5](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (M), [Korean Zipformer](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m) (M), [Simul-Whisper](https://arxiv.org/pdf/2406.10052) (M), [decoder-only streaming](https://arxiv.org/html/2601.22779v1) (M), [on-device streaming](https://arxiv.org/html/2604.14493v2) (M), [Moonshine](https://arxiv.org/pdf/2410.15608) (P)
- Invented text: [Whisper on non-speech](https://arxiv.org/html/2501.11378v1) (M), [from text metrics to internals](https://arxiv.org/pdf/2606.23060) (M), [attention maps](https://aclanthology.org/2026.findings-acl.2147.pdf) (M), [Anatomy of an ASR Hallucination](https://arxiv.org/pdf/2609.04404) (M), [LCAR](https://arxiv.org/pdf/2608.30776) (M), [Calm-Whisper](https://arxiv.org/html/2505.12969v1) (M), [Whisper-CD](https://arxiv.org/html/2603.06193) (M)
- Combining recognizers: [RECOVER](https://arxiv.org/html/2603.16411) (P), [error correction with LLMs](https://arxiv.org/pdf/2409.09554) (M), [fusion for pseudo-labels](https://arxiv.org/pdf/2506.11089) (M), [SWORD](https://arxiv.org/pdf/2612.11801) (P), [Handy’s Korean model table](https://models.handy.computer/languages/ko) (M)
- Names: [new words, biasing against speech LLMs](https://arxiv.org/pdf/2608.05759) (M), [streaming CTC word spotting](https://arxiv.org/pdf/2605.18222) (M), [WCTC-Biasing](https://arxiv.org/pdf/2506.01263) (M), [PARCO](https://arxiv.org/html/2509.04357v1) (P), [hotword retrieval with RL](https://arxiv.org/html/2512.21828v1) (M), [contextual exposure bias](https://arxiv.org/html/2603.24034v1) (P)
- [Korean spoken question answering under noise](https://arxiv.org/html/2605.17443) (M)
- [Self-speculative decoding with CTC drafts](https://arxiv.org/html/2603.11243v1) (M), [Edge-ASR quantization](https://arxiv.org/html/2507.07877v2) (P)

## Training the recognizer (change 12)

- [Mega-ASR](https://arxiv.org/pdf/2605.19833) (P), [how to train a frontier LLM-based recognizer](https://arxiv.org/pdf/2612.15931) (M), [efficient rehearsal](https://arxiv.org/html/2601.18266) (M)
- [GRPO for low-resource languages](https://arxiv.org/pdf/2610.30663) (M), [GRPO with synthetic speech](https://arxiv.org/pdf/2607.08409) (M), [LLM correction in low-resource ASR](https://arxiv.org/html/2605.19711) (M)
- [HiKE](https://arxiv.org/html/2509.24613v4) (M), [code-switching to unseen pairs](https://arxiv.org/html/2606.05846) (M), [code-switching with synthetic speech](https://arxiv.org/html/2601.00935v1) (M)
- [Learn and Don’t Forget](https://arxiv.org/html/2407.06800v3) (M), [LoRS-Merging](https://arxiv.org/html/2502.17380v3) (M), [Whisper for Pacific languages](https://arxiv.org/html/2603.06310) (M)
- Korean tunes: [qwen3\_asr\_1.7b\_ko\_beta](https://huggingface.co/TeamUNIVA/qwen3_asr_1.7b_ko_beta) (M), [BuzzASR](https://huggingface.co/BuzzASR/korean) (M)
- Arabic: [Cohere Arabic](https://huggingface.co/blog/CohereLabs/cohere-transcribe-arabic-07-2026-release) (M), [NADI 2026](https://arxiv.org/pdf/2609.27086) (P), [Casablanca](https://arxiv.org/html/2410.04527v1) (P), [Arabic speech LLMs](https://aclanthology.org/2026.aacl-long.157.pdf) (M), [Nemotron for Saudi dialects](https://developer.nvidia.com/blog/fine-tuning-nvidia-nemotron-for-saudi-arabic-dialects-with-a-path-to-other-languages/) (M)

## Noise, room, microphone and echo (changes 4, 7, 8)

- [When De-noising Hurts](https://arxiv.org/html/2512.17562v1) (M), [When Denoising Hinders](https://arxiv.org/html/2603.04710v1) (M), [How bad are artifacts](https://ar5iv.labs.arxiv.org/html/2201.06685) (M), [RSA-Bench](https://arxiv.org/pdf/2601.10384v1) (P)
- Mixing raw and clean: [observation addition](https://arxiv.org/html/2602.20967v1) (M), [time-band mixing](https://arxiv.org/pdf/2608.30326) (M), [learning to enhance or not](https://arxiv.org/pdf/2201.03881v1.pdf) (M)
- [FFASR, far-field test of 15 recognizers](https://arxiv.org/pdf/2609.38897) (M), [Whisper-RIR-Mega](https://arxiv.org/html/2603.02252v3) (M)
- Echo: [LocalVQE](https://huggingface.co/LocalAI-io/LocalVQE/blob/main/README.md) (P), [echo cancelling on 40 phones](https://arxiv.org/pdf/2508.07561) (M), [WIGVO](https://aclanthology.org/2026.acl-demo.33.pdf) (M), [EchoFree](https://arxiv.org/html/2508.06271v1) (P), [recursive hybrid canceller](https://arxiv.org/pdf/2610.09655) (P), [2023 echo challenge](https://arxiv.org/html/2309.12553v1) (P), [LMPAN](https://arxiv.org/pdf/2607.02062) (M)
- Small denoisers: [UL-UNAS](https://arxiv.org/html/2503.00340v2) (M), [DPDFNet](https://arxiv.org/html/2512.16420v2) (P), [GigaEdge Enhance](https://arxiv.org/pdf/2611.13243) (M), [personalized enhancement](https://ar5iv.labs.arxiv.org/html/2110.09625) (M), [URGENT 2026](https://arxiv.org/html/2601.13531v1) (M), [IRAF](https://arxiv.org/html/2606.06559) (M)
- Platform behaviour: [browser defaults, W3C list, 2021](https://lists.w3.org/Archives/Public/public-webrtc/2021Mar/0003.html) (M), [Android](https://source.android.com/docs/core/audio/implement-pre-processing) (M), [Apple voice processing](https://developer.apple.com/videos/play/wwdc2023/10235/) (M)

## Speech detection, turns and language (change 3)

- [Window Size Matters](https://arxiv.org/pdf/2610.14607) (M), [Teensy VAD v6](https://huggingface.co/Teensy/teensy-vad-v6) (P), [Foreground VAD](https://arxiv.org/pdf/2609.19856) (M)
- Turn ends: [Smart Turn v3](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/) (M), [Smart Turn KO v4](https://huggingface.co/gimghoon/smart-turn-ko-v4) (M), [benchmark gains only partly transfer](https://arxiv.org/pdf/2612.17185) (M), [LiveKit turn detector](https://livekit.com/blog/solving-end-of-turn-detection) (M), [OpenETD](https://arxiv.org/html/2503.23439v2) (M), [frozen encoders](https://arxiv.org/pdf/2610.39755) (M), [hierarchical with primary speaker](https://arxiv.org/pdf/2603.13379) (M), [TurnBench can be solved without turn-taking](https://arxiv.org/pdf/2612.05869) (M), [Deepgram eager end of turn](https://developers.deepgram.com/docs/flux/voice-agent-eager-eot) (M)
- Language: [accent confusion](https://arxiv.org/pdf/2506.00628v2.pdf) (M), [multilingual speakers](https://arxiv.org/pdf/2001.11019) (M), [code-switching as set prediction](https://arxiv.org/pdf/2610.01450) (M), [spoken language adherence](https://arxiv.org/pdf/2606.17281) (P), [diarization-guided Qwen-ASR](https://arxiv.org/pdf/2607.08208) (M)

## Speakers and overlap (changes 5, 13, 14)

- Diarization: [Nemotron 3 Diarization](https://arxiv.org/pdf/2611.12246) (M), [Streaming Sortformer card](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) (M), [When the Output Goes Silent](https://arxiv.org/pdf/2612.05889) (M), [conservative online diarization](https://arxiv.org/pdf/2211.04768) (M), [separation with VAD](https://arxiv.org/html/2303.12002v3) (P), [Korean toddler speech](https://arxiv.org/html/2606.10213) (P)
- Voice matching: [FineSpeaker](https://arxiv.org/pdf/2611.15288) (M), [TidyVoice language normalization](https://arxiv.org/pdf/2607.22923) (M), [UF-EMA in noise](https://arxiv.org/html/2604.25624) (M)
- Several talkers: [VibeVoice-ASR-Streaming](https://arxiv.org/pdf/2609.02812) (M), [verifiable rewards](https://arxiv.org/pdf/2611.19136) (M), [Multitalker Parakeet](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) (M), [SE-DiCoW](https://arxiv.org/html/2601.19194v1) (M), [DiCoW](https://arxiv.org/html/2501.00114) (P), [Sidecar for Whisper](https://arxiv.org/html/2407.09817v2) (M), [cohere-transcribe-diarize](https://huggingface.co/syvai/cohere-transcribe-diarize) (M), [overlap-split evaluation](https://arxiv.org/html/2603.22709v1) (P)
- Separation: [TIGER](https://arxiv.org/html/2410.01469v3) (P), [GTCRN-SS](https://arxiv.org/pdf/2611.09358) (M), [PS4](https://arxiv.org/pdf/2607.08111) (M), [REAL-T](https://www.isca-archive.org/interspeech_2025/li25da_interspeech.pdf) (M), [REAL-TSE challenge](https://arxiv.org/pdf/2607.15198) (P), [MERL entry](https://arxiv.org/pdf/2607.09043) (P), [streaming separation](https://arxiv.org/pdf/2205.15700) (P), [meeting error analysis](https://arxiv.org/html/2509.10143v1) (M), [NTT CHiME-8](https://arxiv.org/html/2502.09859v2) (P), [Sommelier](https://aclanthology.org/2026.acl-industry.18.pdf) (M)
- [Timing of turn-taking, 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4464110) (P)

## Voice output and cloning

- On the laptop: [Supertonic paper](https://arxiv.org/html/2503.23108v3) (P), [RobustSpeechFlow](https://arxiv.org/pdf/2605.22083) (P), [Supertonic package](https://pypi.org/project/supertonic/1.2.2/) (P), [Pocket TTS](https://raw.githubusercontent.com/kyutai-labs/pocket-tts/main/README.md) (P), [Pokka](https://raw.githubusercontent.com/bgub/pokka/main/README.md) (P), [Ullim](https://huggingface.co/Hanish/ullim) (P), [MeanVC2](https://huggingface.co/ASLP-lab/MeanVC2) (P)
- Larger models: [VoxCPM2 card](https://huggingface.co/openbmb/VoxCPM2) (P), [Qwen3-TTS](https://arxiv.org/html/2601.15621) (M), [its failure modes](https://arxiv.org/pdf/2610.23678) (M), [VoxCPM2](https://arxiv.org/html/2606.06928) (P), [X-Voice](https://arxiv.org/html/2605.05611) (P), [Fish Audio S2](https://arxiv.org/html/2603.08823v2) (P), [Voxtral TTS](https://arxiv.org/html/2603.25551v2) (P), [VoXtream2](https://arxiv.org/html/2603.13518) (M), [MOSS-TTS Local](https://lmsys.org/blog/2026-06-17-moss-tts-local-v15/) (M), [Habibi, Arabic](https://arxiv.org/html/2601.13802v2) (P)
- Voices across languages: [IWSLT 2026 cloning](https://aclanthology.org/2026.iwslt-1.12.pdf) (M), [One Voice, Many Tongues](https://arxiv.org/pdf/2604.26136) (M), [cross-lingual voice preservation](https://arxiv.org/pdf/2612.14337) (P), [accent control](https://arxiv.org/pdf/2610.29351) (M), [Same Voice, Different Language](https://research.chalmers.se/en/publication/551675) (A)
- Noisy prompts: [prompt enhancement](https://arxiv.org/html/2602.05770v1) (M), [flow-matching in noise](https://ar5iv.labs.arxiv.org/html/2406.05699) (P)
- Speed: [playback speed review](https://link.springer.com/article/10.1007/s10648-024-09917-7) (P), [targeted slowing](https://arxiv.org/html/2603.30032v1) (P), [NaturalFlow](https://arxiv.org/abs/2606.13121) (A)
- Law: [EU marking duties](https://www.goodwinlaw.com/en/insights/publications/2026/08/alerts-technology-dpc-eu-ai-act-transparency-obligations-now-in-force) (M), [Korea AI Basic Act](https://www.cooley.com/news/insight/2026/2026-01-27-south-koreas-ai-basic-act-overview-and-key-takeaways) (M), [Korean grace period hearing](https://www.digitaltoday.co.kr/en/view/141433/startups-join-business-lobby-in-calling-for-extension-of-ai-basic-act-fine-grace-period) (P)

## Direct speech-to-speech translation

- [LIVoice-Simul](https://arxiv.org/pdf/2612.26159) (M), [Hibiki-Zero](https://arxiv.org/html/2602.11072) (M), [DIAL-S2ST](https://arxiv.org/pdf/2610.32214) (M), [SimulS2S-LLM](https://arxiv.org/html/2504.15509v1) (M), [StreamSpeech](https://arxiv.org/html/2406.03049) (P), [Qwen3.5-Omni](https://arxiv.org/html/2604.15804v2) (P)
- Staged against direct: [Hearing to Translate](https://arxiv.org/html/2512.16378v2) (P), [cascade equivalence](https://arxiv.org/html/2602.17598v2) (P), [direct against chain of thought](https://arxiv.org/html/2510.03093v2) (M), [speech-to-speech benchmark](https://arxiv.org/pdf/2606.03241) (P), [WhiteHouse set](https://aclanthology.org/2026.lrec-1.463.pdf) (M)
- Commercial: [Qwen3.8-LiveTranslate](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-livetranslate-flash-realtime) (M), [GPT-Realtime-Translate](https://developers.openai.com/api/docs/models/gpt-realtime-translate.md) (M)
- [Korean Hibiki corpus](https://huggingface.co/datasets/SailAjou/S2ST-ko-hibiki) (M)

## Serving

- [Voice-Light](https://arxiv.org/html/2609.20995) (M), [voice frameworks measured](https://arxiv.org/pdf/2611.19118) (M), [enterprise voice agents](https://arxiv.org/html/2603.05413) (M), [Bridging the Usability Gap](https://arxiv.org/html/2606.16009) (M)
- vLLM: [streaming](https://vllm.ai/blog/2026-01-31-streaming-realtime) (M), [speech-to-text docs](https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text/) (P), [speech output](https://vllm.ai/blog/2026-06-23-vllm-omni-tts) (M), [optimization](https://docs.vllm.ai/en/v0.36.0/configuration/optimization/) (M)
- [Sharing a GPU across workloads](https://developer.nvidia.com/blog/maximize-ai-infrastructure-throughput-by-consolidating-underutilized-gpu-workloads/) (M), [cloud router latency](https://www.requesty.ai/data/weekly/2026-w51/latency-spread) (P)

## The improvement loop

- Agents for research: [ATLAS, agentic ASR tuning](https://arxiv.org/html/2612.17287) (M), [AgenticTTS-Forge](https://arxiv.org/pdf/2610.04488) (M), [AutoResearch at production scale](https://arxiv.org/pdf/2609.30541) (M), [simple baselines against code evolution](https://www.arxiv.org/pdf/2602.16805) (M), [Auto Researching](https://arxiv.org/html/2603.15916) (P), [GEPA](https://arxiv.org/html/2507.19457v1) (P), [karpathy/autoresearch](https://github.com/karpathy/autoresearch) (M)
- Gaming the score: [RewardHackingAgents](https://arxiv.org/html/2603.11337v1) (M), [METR](https://metr.org/blog/2025-06-05-recent-reward-hacking) (M), [ImpossibleBench](https://arxiv.org/html/2510.20270v1) (M), [Mending the Holes](https://arxiv.org/html/2603.13045) (P)
- Luck or progress: [Separating real improvements from lucky runs](https://neurips.cc/virtual/2026/157611) (A), [Your research loop is measuring noise](https://neurips.cc/virtual/2026/156529) (A), [holdout reuse](https://arxiv.org/pdf/1506.02629) (P), [meta-analysis of overfitting](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning) (A), [sources of nondeterminism](https://arxiv.org/html/2506.09501v2) (P)
- Memory of failures: [Rehearse](https://arxiv.org/pdf/2607.27687) (M), [Negative Knowledge](https://arxiv.org/pdf/2606.21024) (M)

## Evaluation

- Quality: [pitfalls in using COMET](https://arxiv.org/html/2408.15366v3) (P), [Navigating the Metrics Maze](https://arxiv.org/html/2401.06760v2) (M), [Who Watches the Watchmen](https://aclanthology.org/2026.findings-acl.1145.pdf) (M), [Simul-COMET](https://aclanthology.org/2026.findings-acl.2110.pdf) (M), [OUVIA](https://arxiv.org/html/2606.06177) (M), [communicative success](https://arxiv.org/pdf/2609.19885) (P), [OpenSTBench](https://arxiv.org/html/2605.30792) (M)
- Delay: [Better Late Than Never, LongYAAL](https://arxiv.org/pdf/2509.17349v2) (M), [long-form speech translation](https://arxiv.org/html/2606.15059) (M), [ear-voice span into Korean](https://repository.hanyang.ac.kr/handle/20.500.11754/158205) (A)
- Data and statistics: [blockwise bootstrap](https://ar5iv.arxiv.org/html/1912.09508) (P), [Synthetic Twins](https://arxiv.org/pdf/2611.30694) (M), [test-set contamination](https://arxiv.org/pdf/2505.22251) (M), [GigaSpeechBench](https://arxiv.org/pdf/2606.28884) (M), [crowd ratings of spoken translation](https://aclanthology.org/anthology-files/pdf/wmt.real/2025.wmt-1.3.pdf) (M), [pragmatic intent task](https://www.cs.utep.edu/nigel/papers/topi.pdf) (M)

## Seen only as titles

Worth a look, with arXiv numbers where I have them. Nothing in the plan uses them.

- **Recognition:** HALAS 2606.23048, Whisper steering 2606.07473, small-model probing 2610.25351, distribution shift 2502.12414, on-device looped recognizer (NeurIPS 2026 poster 149074), decoder priors 2604.21276, Whisper-Streaming 2307.14743, SimulStreaming 2506.17077, Kyutai delayed streams 2509.08753, Moonshine v2 2602.12241, Fun-ASR 2509.12508, CUSIDE-T 2407.10255, preference tuning for code-switching 2605.23975, KVoiceBench 2605.27984, overconfidence in noisy ASR 2509.07195, confidence evaluation 2503.15124, VISH-ASR 2610.27867, PAC 2509.12647, H-PRM 2508.18295, CTC-WS 2406.07096, Parallel Loop Transformer 2510.24824, How to Loop Your Transformer 2610.40325, InfuseLoop 2611.22426, KeyASRBench 2611.10852, Ask Don’t Guess 2610.24809, SpecASR 2507.18181, rehearsal-free LoRA 2408.10680, when fine-tuning hurts 2611.41510, pseudo-labels as rewards 2610.32572
- **Translation and timing:** CUNI Pocket 2606.03948, layer pruning for translation 2510.22763, translation specialists by pruning experts 2605.28042, REINA 2508.04946, causality-aware speech translation 2609.30416, Future Lens 2311.04897, reasoning models know when they’re right 2504.05419, SnakeTranslate 2611.28055, WhisperPipe 2604.25611, streaming with a speech LLM 2605.14766, re-translation 1912.03393, revision-controllable decoding 2310.04399, Learning When to Speak 2306.01201, average token delay 2311.14353, TranslateGemma 2601.09012, MADLAD-400 2309.04662, Mi:dm 2.0 2601.09066, zero-pronoun survey 2305.10196, Chinese zero pronouns 2605.31056, PiDA 2606.12911, How real is your real-time 2412.18495, Confucius4-T3PO
- **Front end:** enhancement and recognition bridges 2406.12699 and 2501.02452, packet loss 2406.18928, UniPASE 2604.14606, LIFT-SE 2610.09963, CoFi-Lite 2607.10142, residual-echo metrics 2107.07471, E3Net 2204.00771, Personalized PercepNet 2106.04129, VoiceFilter-Lite 2009.04323, E2E-AEC 2601.16774, DiffVQE2 2609.31703, sub-second speaker embeddings 2611.09516, audio channels and ASR 2508.08967
- **Speakers and overlap:** FASTDIAR 2610.02941, LS-EEND 2410.06670, diarization benchmark 2509.26177, online latency 2407.04293, ERes2NetV2 2406.02167, ECAPA2 2401.08342, MR-RawNet 2406.07103, DiarizationLM 2401.03506, AG-LSEC 2406.17266, MOSS Transcribe-Diarize 2601.01554, TagSpeech 2601.06896, DM-ASR 2604.22467, Pandemonium 2611.10659, Should We Always Separate 2106.00949, SepReformer 2406.05983, TF-MLPNet 2508.03047, SQ-Whisper 2412.05589, TellWhisper 2601.03712, continuous separation 2001.11482, Spatial Speech Translation 2504.18715, pyannote community-1
- **Turns and language:** TurnBench 2608.25218, JAL-Turn 2603.26515, Easy Turn 2509.23938, XTurnix 2610.04400, BanglaTurn 2609.29371, backchannel prediction 2512.14085, full-duplex surveys 2509.14515 and 2606.19453, AmphionLive 2612.13684, streaming language ID 2006.00703, joint language ID 2007.03900, SAGE-LD 2510.00582. Next-Turn 2606.18094 and FD-VAD 2609.35791 were not found.
- **Voice:** OmniVoice 2604.00688, VoXtream 2509.15969, Raon-OpenTTS 2605.20830, CoreaSpeech, Cross-Lingual F5-TTS 2 2609.15184, Zero-VC 2606.20218, RT-VC 2506.10289, UniSS 2509.21144, TransVIP 2405.17809, STEB 2606.25529, PACT 2610.18247, X-Dubbing 2610.32042, AlignDPO 2609.12855, VoiceStar 2505.19462, MaskGCT 2409.00750, AudioSeal 2401.17264, watermark review 2503.19176, AudioMarkBench 2406.06979
- **Direct models:** Hibiki 2502.03382, SimulS2ST-Omni 2607.19810, SimulTron 2406.02133, StreamUni 2507.07803, Kraken 2609.13045, Seamless 2312.05187, Qwen3-Omni 2509.17765, Qwen3.8-Omni 2609.25611, kosp2e 2107.02875, RosettaSpeech, UniST
- **Loop and evaluation:** ShinkaEvolve 2509.19349, CodeEvolve 2510.14150, AgenticASR 2607.28175, BAITBENCH 2608.30724, EvilGenie 2511.21654, CATCH 2609.39533, Domino 2203.14960, dependent structure in ASR evaluation 2209.05281, Climbing a shaky ladder 1706.02733, AlphaEvolve, DSPy, TextGrad, Darwin Gödel Machine, BOHB, SEGALE 2509.17249, BLASER 2212.08486, AskQE 2504.11582, Continuous Rating 2203.02458, Full-Duplex-Bench 2503.04721, MTR-DuplexBench 2511.10262, SimulEval 2007.16193, DiaBLa 1905.13354

A few dozen more titles turned up in searches, mostly variants of these topics. They are in the research notes saved in this project’s files.
