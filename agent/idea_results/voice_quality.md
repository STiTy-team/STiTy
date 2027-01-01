# What a listener mishears, and the repair

**Result: two changes kept. Misheard words fall by about three quarters, the first sound comes about 40 ms later. Nobody has listened: this was judged by two recognizers, not by ears.**

1. **4 synthesis steps instead of 3.** Three steps are too few for this voice model. They garble words and overdrive the sound.
2. **Money, dates, times, phone numbers, units, Korean counts and letters are written out as words** before the voice reads them (`core/components/tts/spoken_text.py`).

**Later the same night (ledger 277 and 279):** the user found the 4-step voice robotic. Four full steps and a fifth without its second half sound much better to them, come a third closer to the 16-step voice and cost about 15 ms per clip. That is the voice now.

## How it was measured

The real voice process, clause splitting, 24 kHz, the default voice and four voices learned from dev speakers. 335 lines: 250 real ones from the ALPHA4 dev runs, 85 hard ones I wrote. 220 lines to work on, 115 held back until the code was fixed.

A word counts as **misheard when both recognizers (SenseVoice Small and TinyASR) get it wrong in the same recording**. Normal speed (1.15) was recorded three times, the fastest (1.45) twice, because every synthesis starts from fresh noise.

| Misheard words per 1,000 | Today: 3 steps | 4 steps | 4 steps and new text |
|---|---|---|---|
| Work lines, speed 1.15 | 87 | 36 | **19** |
| Work lines, speed 1.45 | 127 | 51 | **36** |
| Held back, speed 1.15 | 121 | 48 | **32** |
| Held back, speed 1.45 | 150 | 65 | **46** |
| Held back, both speeds, against today | | -58% (-68 to -48) | **-72% (-80 to -63)** |
| Lines of 1 to 3 words, held back, both speeds | 271 | 136 | **47** |

Examples at 3 steps: "Then it's not our company" was heard as "Not accompany", 급하면 119에 전화하세요 as 그렇다면.

## Steps

| | 3 | 4 | 5 | 8 |
|---|---|---|---|---|
| Misheard against 3 steps, work lines | | -55% | -56% | -64% |
| The same, held back | | -59% | -61% | -64% |
| Computing per second of sound, slow cores | 0.32 s | 0.40 s | 0.48 s | 0.73 s |
| First sound later, slow cores, half / 9 of 10 clauses | | 163 / 251 ms | 328 / 510 ms | 813 / 1,225 ms |
| **First sound later, live (estimate)** | | **40 / 62 ms** | 81 / 126 ms | 200 / 310 ms |

One recording per speed here, 8 steps at 1.15 only.

- 4 steps give nearly all of the gain of 5 (difference -1% and -4%, not clear of chance).
- I was only allowed the slow cores. The live estimate uses the live medians from going from 5 steps to 3, 316 to 235 ms, so about 40 ms a step.
- **The pass mark is met at the median and missed for the longest first clauses** (62 instead of 50 ms). I kept 4 steps because more than half of the faults disappear. Please check the live `tts_first_chunk`.

## Text repairs

Same 4 steps, only the lines whose text changed:

| | Old text | New text |
|---|---|---|
| Work, 45 lines, 1.15 / 1.45 | 105 / 134 | 26 / 49 |
| Held back, 21 lines, 1.15 / 1.45 | 112 / 144 | 15 / 23 |
| 47 lines from FLEURS, which I did not write, 1.15 | 34 | 26 (-23%, -46 to +5) |

**On FLEURS the direction is right but not clear of chance.** News sentences hold mostly years and counts, which the voice already read fairly well. The large gain is on prices, times, phone numbers and units.

| Written | Was heard as | Now read as |
|---|---|---|
| 5km, 10 min | 5 PM, ten men | 5 kilometers, 10 minutes |
| $12.50 | 12 to 50s | twelve dollars and fifty cents |
| 010-9876-5432 | 연868876 543 | 공일공, 구팔칠육, 오사삼이 |
| 11:05 | 10일 오후 | 열한 시 5분 |
| 27살 | 십칠 살 | 스물일곱 살 |
| API, AI | 에이피의, 에이가 | 에이피아이, 에이아이 |

Preparing the text takes 0.04 ms. All other lines reach the model unchanged.

## Sound checks, 2,115 clauses each

| | 3 steps | Now |
|---|---|---|
| Clipped clauses | 431 (20%) | 28 (1.3%) |
| Silent clauses | 1 ("Two.") | 0 |
| Largest loudness gap between voices | 3.9 dB | 2.7 dB |
| Wrong language (TinyASR's language model, clips over 1.5 s) | 55 of 830 | 3 of 832, all Korean lines with English words |
| Jumps at clause borders | 1 | 2 |

Endings are not cut: in 50 raw clips at least 0.47 s of silence followed the last sound. I built a loudness leveller, then removed it, because the fourth step brings the gap under the 3 dB mark.

## Tried and rejected

- **A second-order solver or uneven steps, both with 4 steps:** 3 to 4 times as many misheard words as today. The model only works with even steps.
- **Shorter silence around the speech:** the speech itself gets squeezed.
- **Language tags around English words in Korean lines:** whole phrases vanish. Reading such lines without a language looked better on 11 lines but not clearly.

**Worth knowing for later.** Each step computes the voice twice, with and without the text, and mixes the two. Leaving out the second half in the last steps costs a third as much. Three full steps and one cheap one: -50% against 3 steps, for about 14 ms instead of 40. Two full and three cheap: -42% for no extra time. Both are single recordings on the work lines at 1.15. It needs a converted copy of the model file (`scripts/cut.py` in the scratch folder), so I did not add it.

## What still goes wrong

- English names and phrases in Korean lines ("Comprehensive Input", "Emma Whitfield").
- Korean dishes and places in English lines (tteokbokki, Euljiro), and single Korean words in them.
- "St.", "10/3" and phone numbers with a wrong digit count have no rule.
- "Um" and "uh" are often lost. That may be the recognizers.
- A long sentence without punctuation is cut between words, and each part ends like a finished sentence. The recognizers cannot judge that.

## Please listen to these

`/mnt/T7/skkai/scratch/voice-quality/listen/`. Each file plays the old voice, a pause, then the new one. For files 1 to 8 the old one is the worst of three recordings.

| File | Why |
|---|---|
| `01_h058.wav` | 119: digits, and the whole line was lost before |
| `02_h055.wav` | 11:05: is the Korean time natural? |
| `03_h057.wav` | Phone number: pace and pauses between the groups |
| `04_h048.wav` | 1억 2,500만 원: same text, so this shows the fourth step alone |
| `05_r213.wav` | A plain Korean line that was garbled |
| `06_r038.wav` | A plain English line that was garbled |
| `07_r099.wav` | "Soju, Chamisul?": short, with Korean names |
| `08_h026.wav` | Korean dishes in English: still poor, is it understandable? |
| `09_r149.wav` | Fastest speed, long, English words in Korean |
| `10_h043.wav` | Fastest speed, no punctuation: do the cuts sound wrong? |

## Limits

- Both recognizers can miss the same thing, or guess a word from its neighbours. Tone, accent and naturalness were not measured.
- I wrote the hard lines and the rules, so the held-back hard lines are easier than real surprises.
- The pass mark asked for three recordings everywhere. The fastest speed has two, 5 and 8 steps have one per speed.
- Live speed on the fast cores and a real phone were not tested.

Material: `/mnt/T7/skkai/scratch/voice-quality/` (pass mark, scripts, `final.txt`).

## Measured after the merge (normal cores, a benchmark running beside it)

60 first clauses of northstar translations: 3 steps 236 ms, 4 steps 299 ms at the median; the extra time is 62 ms at the median and 90 ms for the slowest 5%. **The 50 ms mark is missed.** 6 or 8 threads save about 10 ms and threads that stay awake are slower. The fourth step stays, because it removes most misheard words.
