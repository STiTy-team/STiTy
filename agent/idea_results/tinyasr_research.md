# TinyASR: research and test

**Result: not for the live system now. Its 4 MB language model is worth one test (TA-1).** The recognizer is good for its size, and on clean talks in one language close to Cohere. It missed every mark as a helper for Cohere. What to do with it is in the plan, chapter "TinyASR".

## Facts

Read on 1 January 2027: code at commit `82df8aa`, model repository at `688bb32`. The project changes daily.

### What you remembered, checked

| You said | Verdict | What is true |
|---|---|---|
| Name "TinyASR" | Right | [github.com/dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) |
| By Telegram | Right, with a detail | Models under [TelegramMessenger](https://huggingface.co/TelegramMessenger/TinyASR); the code sits in the personal account of a Telegram developer |
| 34 MB | Right per language pack | 38 packs of about 30 to 38 MB for 75 languages and variants. Not one 34 MB model for all. Korean: 37.8 MB to download, 42 MB unpacked |
| CPU only | Right | No GPU code at all |
| Rust | Right | One crate, about 17,000 lines, no outside libraries. Apps use it through a C interface |
| Its own language model (LID) | Right | "TinyLID", 4.4 MB, 78 languages, usable alone |
| WebAssembly | Right | Ready-made builds of about 0.9 MB |
| SIMD (several numbers per CPU instruction) | Right | AVX, AVX2, AVX-512 on PCs, NEON and newer on ARM, SIMD128 in browsers. The best one is chosen while running |

### Korean and English

- **Korean exists**, as its own pack. **No pack holds Korean and English together**, and one recognition runs in one language. Mixed talk needs two packs (80 MB) plus a decision which one to believe.
- Published Korean letter errors (the authors' own benchmark page), lower is better:

| Set | TinyASR | Cohere 2B | SenseVoice Small | Whisper Turbo | Apple Speech | Google ML Kit basic |
|---|---|---|---|---|---|---|
| FLEURS, 382 clips | 5.5% | 4.0% | 8.5% | 5.1% | 5.3% | 8.2% |
| Common Voice, 339 | 5.1% | 4.9% | 10.3% | 6.6% | 6.4% | 11.9% |
| Zeroth, 400 | 5.7% | 4.8% | 2.3% | 4.5% | 6.1% | 8.5% |

- Published English word errors:

| Set | TinyASR | Cohere 2B | Apple Speech | Whisper Turbo |
|---|---|---|---|---|
| FLEURS, 400 | 7.8% | 3.3% | 7.4% | 4.7% |
| Common Voice 17, 400 | 13.5% | 4.6% | 11.7% | 10.4% |
| AMI meetings, 399 | 27.7% | 12.3% | 20.6% | 23.3% |

- All of this is read speech except AMI. We found no published Korean number for casual talk.
- Independent: [Artificial Analysis](https://artificialanalysis.ai/speech-to-text/non-streaming) gives 7.3% on English, place 68 of 72 ([report](https://alphasignal.ai/news/telegram-s-tinyasr-beats-whisper-on-clean-speech-but-crashes-on-earnings-calls)). The Open ASR Leaderboard put it 91st of 91 for short English and 24th of 83 for several languages on 28 December ([report](https://traictory.com/news/2026-12-28-telegram-tiny-asr)).
- **The Korean pack has no end-of-turn part.** Only two packs do (English-Russian-Ukrainian and English-Spanish-Italian-Portuguese). In Korean a sentence ends after 1.6 s of silence.
- **The interface gives no confidence.** The number exists inside; [issue 16](https://github.com/dkaraush/tinyasr/issues/16) and pull request 24 ask for it.
- It can be given names to listen for. No sound or music classifier is included.

### Licence

- Code and models are **Apache-2.0 since 29 December 2026**, GPL-3.0 before. Older articles are out of date. Fine for a student project, an app and a later product, with the licence text included.
- The separate older repository `dkaraush/tinylid` is archived and still GPL-3.0. Use the copy inside `tinyasr`.
- Trained mostly on YODAS, a set of YouTube speech under Creative Commons attribution. [Issue 126](https://github.com/dkaraush/tinyasr/issues/126) asks who to credit for Korean; we saw no answer.

### The language model alone

- It is the listening half of Whisper tiny, trained further. It reads the first 30 s and gives a probability for 78 languages and "other".
- Its [archived page](https://github.com/dkaraush/tinylid) publishes averages for an earlier version with 58 languages. For the 16 best covered: 54% right at 0.5 s, 76% at 1 s, 91% at 2 s, 97% at 5 s (FLEURS). Korean is not listed separately, and the current model has no published numbers that we found.

### Speed and risks

- Claimed: about 48 times faster than real time on a Galaxy Z Fold7 and 155 times on an M5 Pro. Independent phone reports give 7 to 10 times on an older Snapdragon 680 with 165 to 250 MB of memory.
- **It is two months old.** 13 commits on 1 January alone, no releases, no automatic checks in the repository.
- [Issue 176](https://github.com/dkaraush/tinyasr/issues/176) (open): a crafted model file can write outside its memory in TinyLID, an internal error ends the whole app, long silence piles up memory (about 230 MB an hour). Reported from reading, not from running.
- [Issue 107](https://github.com/dkaraush/tinyasr/issues/107): file mode can lose speech after a pause or when the sound starts in mid-word.
- [Issue 29](https://github.com/dkaraush/tinyasr/issues/29): writes thank-you phrases on silence in a few languages; Korean and English are reported clean.
- Official: C interface and WebAssembly only. Python, Swift and React Native wrappers come from volunteers.

### Other small models

| Model | Korean | Licence | Remark |
|---|---|---|---|
| SenseVoice Small | yes, Korean and English in one model | own FunASR licence | 230 MB. Also marks laughter, applause and music. Tested here before (ledger 213, 214) |
| sherpa-onnx streaming Zipformer, Korean | Korean only | Apache-2.0 | 127 MB. Trained on casual speech (KsponSpeech) |
| Moonshine, Korean | old tiny and base only | non-commercial community licence | not streaming |
| Whisper tiny | weak | Apache-2.0 | 19% letter errors on FLEURS |
| SpeechBrain language model (ECAPA) | yes | Apache-2.0 | 84 MB, 107 languages |
| Apple SpeechTranscriber | yes, iOS 26 | part of iOS | nothing to ship; about equal in Korean, slightly better in English |
| Android's own recognizer | not confirmed for offline Korean | part of Android | differs per phone maker |

## Our test

CPU only, 1 or 2 threads at low priority on a laptop that was busy with other work (i9-13950HX). Marks 1 to 8 were written before measuring, mark 9 before its own test. Dev recordings only: northstar scenes 1, 2, 5, 6, the chaos dev set, V3 dev (four talks, clean and with café noise as loud as the speech). Nothing left the computer.

TinyASR was told the right language. Cohere's text comes from our full live system, SenseVoice and TinyASR heard each turn alone.

### Letter errors per turn

| Set | Turns | Cohere | SenseVoice | TinyASR |
|---|---|---|---|---|
| northstar Korean | 50 | 9.9% | 19.1% | 13.3% |
| northstar English | 39 | 8.6% | 16.8% | 20.1% |
| calm Korean | 67 | 10.8% | 19.0% | 13.4% |
| calm English | 55 | 5.3% | 8.2% | 10.5% |
| chaos Korean | 67 | 31.2% | 47.3% | 45.3% |
| chaos English | 55 | 16.8% | 25.1% | 31.6% |
| V3 Korean | 147 | 11.3% | 12.5% | 17.7% |
| V3 English | 272 | 4.9% | 5.8% | 8.1% |
| V3 Korean, café | 147 | 14.9% | 26.5% | 24.5% |
| V3 English, café | 272 | 8.2% | 16.6% | 21.0% |
| All | 1,171 | 9.6% | 15.5% | 17.9% |

### Whole recordings, TinyASR in its live mode

Added afterwards, because cutting turns out seemed unfair to it. It was. All turns of a talk joined, one language per talk:

| Talk | Cohere | TinyASR per turn | TinyASR live |
|---|---|---|---|
| V3 Korean 1 | 13.2% | 20.1% | 12.7% |
| V3 Korean 2 | 9.4% | 14.6% | 9.4% |
| V3 English 1 | 6.4% | 8.5% | 9.0% |
| V3 English 2 | 3.6% | 6.8% | 5.3% |
| V3 Korean 1, café | 15.2% | 23.7% | 19.0% |
| V3 English 1, café | 9.3% | 20.5% | 19.8% |

These are talks from YouTube, and TinyASR was trained on YouTube sound. It may have heard parts before.

### The other marks

- **Sign of doubt:** how well a score puts wrong lines below right ones (1 is perfect). northstar and chaos, 274 lines, 31 wrong: Cohere's confidence .944, with TinyASR .951, range of the gain -.056 to +.076. V3, 706 lines, 18 wrong: .948 and .940, range -.015 to -.001.
- **Repairs:** right word for 22 of 140 words Cohere got wrong on northstar; 1 of 36 and 0 of 19 failed turns.
- **First correct letters, TinyASR minus Cohere, middle value:** northstar Korean +0.26 s (30 turns), English +0.01 s (30), V3 Korean +0.30 s (127), English +0.10 s (242). TinyASR's computing time is included, Cohere's is not, which favours Cohere a little.
- **Sounds:** 320 clips (40 each of laughing, coughing, sneezing, sipping, knocking, glass, clapping, typing). Text in 11: sneezing 6, laughing 3, coughing 1, sipping 1. Either pack counted. Songs not tested.
- **Real lines it misses:** of 1,116 lines Cohere reads, it was silent on 21. V3 clean 1 of 417, café 16 of 402, of which under 1.5 s 7 of 43.
- **Korean or English, best of the two:** over 2 s 973 of 984, 1 to 2 s 128 of 138, under 1 s 58 of 74. Café noise, 1 to 2 s: 49 of 58. From only the first second of a longer turn: 82% northstar and chaos, 97% V3, 92% V3 café.
- **Our guest clips:** 51 of 58 turns in Japanese, Chinese, French, Spanish or Vietnamese named right.
- **Early lines:** 1,446 saved early lines of our system, 330 in a wrong language, 147 of them in a third language. "Sure" means 90% between Korean and English: 105 repaired, 8 of 1,116 right ones spoiled. Part of the 330 is the end of the previous speaker's sentence, which is not a real fault.
- **Languages Cohere can't write:** 30 read FLEURS clips each, whole clip, at least 60% sure: Uzbek 30, Thai 28, Indonesian 28, Mongolian 28, Russian 26, Hindi 21. None of 150 clips in Japanese, Chinese, French, Spanish and Vietnamese was marked. The limit of 60% was picked on the same data; at 50% it is 170 of 180 marked with 5 false alarms, at 75% 142 with 1.
- **Choosing the language by which pack is surer:** 91% over 2 s (982 turns), 83% for 1 to 2 s, 75% under 1 s.
- **Speed, one thread:** a 9-minute talk in 20 to 30 s. Live mode 0.88 of real time on one thread, about 0.45 on two. Memory 173 MB (Korean) and 201 MB (English). Language model 7 ms for 1 s of sound, about 50 ms for a turn. WebAssembly under Node, one thread, file mode: 0.26 of real time, 0.12 with the newer instruction set.
- **References:** in 50 of 630 clean turns TinyASR and Cohere differ by at most 10% from each other and both by at least 15% from the reference. SenseVoice finds 30, 18 of them the same.

Material: `/mnt/T7/skkai/scratch/tinyasr/` (`PASS_MARK.md`, `scripts/`, `out/`). The list for TA-3: `python3 -I scripts/refs.py`.

## Not verified

- Anything on a phone, and their speed claims. Our live mode was far slower than the claims suggest, on a busy laptop.
- Whether V3 was in the training data.
- How the real system reacts to Thai or Russian today. That is the first test of TA-1.
- The security report in issue 176, and the licence terms of SenseVoice and of every Korean training source.
- Offline Korean in Android's own recognizer, and the accuracy of the sherpa-onnx Korean model.
- Artificial Analysis and Open ASR Leaderboard numbers come from news reports, not from the tables themselves.
- The project's own unit tests were read, not run.
