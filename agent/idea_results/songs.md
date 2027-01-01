# Songs nearby: sung lines are marked and not spoken (F11-f, FI-M5, FI-O2)

**Result: built. Every mark written beforehand is met, on tuning and on unseen sound.** A 6 MB sound classifier on the CPU tells sung
lines from spoken ones, also from speech with music behind it. In a replay of the two street-music recordings, lines read aloud
went from 23 of 38 to 1. What is missing is a run with the real recognizer on the GPU.

## What it does

- Every finished line is judged by its own sound: the last 3 to 5 s up to its end. Score = chance of "Singing" minus chance of "Speech".
- Above -0.15 the line counts as sung and is handled like an "unclear" line: shown, translated, marked, not read aloud. No text is deleted.
- After a sung line, the next line is still translated live on screen, but no part of it is read aloud before it is finished. Without this, 9
  pieces of the 38 lines were already out before the line could be judged.
- The score of each line is in the recording's `events.jsonl` and `lines.jsonl` and in the bench records (`singing`).
- No switch. Missing or broken model: one warning, everything works as before. `make server-check` shows the download command.

Model: CED-tiny, int8 ONNX from k2-fsa (sherpa-onnx), original weights and code by RicherMans/Xiaomi under Apache 2.0. The k2-fsa copy names no
licence of its own.

## Marks and results

Written in `/mnt/T7/skkai/scratch/songs/PASS_MARK.md` before measuring. Model, window and limit were chosen on the tuning part only.

| | Mark | Tuning | Unseen |
|---|---|---|---|
| Sung lines marked: street recordings | 70% | 20 of 21 | **17 of 17** |
| Songs with a band, direct | 70% | 93% of 352 | **90% of 280** |
| Songs with a band, through a simulated room | 70% | 81% of 352 | **78% of 280** |
| Without a band: children's songs, trained singers (ko, en, ja) | 70% | 99 to 100% | **100% of 665** |
| Spoken lines marked, northstar + chaos + V3 dev | 1 in 200 | 4 of 1,138 (1 in 285) | no unseen part |
| Field dev recordings tagged music | 1 in 50 | 0 of 65 | no unseen part |
| Talk over songs with vocals, 0 to 15 dB | 1 in 50 | 11 of 800 | **4 of 800** |
| Talk over instrumental music, 0 to 15 dB | 1 in 50 | 3 of 800 | **13 of 800** |
| Computing per line, 2 threads, busy machine | 30 ms | | median 13, 95% 20 ms |
| Delay of the line | 50 ms | | the same 20 ms |
| Memory | 100 MB | | 56 MB |

Not judged, only reported:

- All other field dev recordings: 3 of 644 and 1 of 756 lines. No situation reaches 1 in 50 in the unseen half. Lyrics read aloud as text: 0 of 150.
- Humming: 37 of 40.
- Music louder than the talker (-5 dB): 19 to 23% of spoken lines are marked over vocals, 7 to 10% over instruments. At equal loudness 1.5 to 5%.
- First sung line right after talk: 58 to 62% with a band, 85 to 95% without. First spoken line right after a song: 1 to 2% wrongly marked.
- The four marked talk lines: one over music in a podcast, and three very short ones ("Thank you.", "お!", "아, 싶어도 아하.") where the
  classifier hears neither speech nor song.

## Replay of saved sessions

Recorded recognizer output through the real translation processor with a fake translator, with and without the score.

| | Lines | Read aloud before | After |
|---|---|---|---|
| Two street-music recordings | 38 | 23 | 1 |
| Background talk in the silent set | 45 | 24 | 24 |
| northstar / V3 / chaos dev | 178 / 504 / 456 | 174 / 499 / 425 | 174 / 499 / 423 |

The word times are not saved in the runs, so line starts and ends were estimated from the saved live lines. The real ones will differ by some tenths of a second.

## What else was tried (tuning part, each at its own best limit)

| | Weakest song group found | |
|---|---|---|
| Recognizer's own confidence, today's limit | 37% of the street lines | also marks 1.6 to 9% of talk |
| Steady pitch, no model | 0 to 5% of the street lines | a band hides the pitch |
| EfficientAT mn02, mn04, mn10, dymn04, best of 1, 3 and 5 s | 48%, 76%, 82%, 53% | needs 5 s, 32 kHz sound and its own code |
| CED-mini at 3 s | 91% | CED-tiny at 3 s: 89%. Twice the time for no clear gain |
| CED-tiny with other lengths (1 to 5 s) | 65 to 95% | shorter marks more talk, longer misses the first sung line after talk |

YAMNet, PANNs and BEATs were not run: CED-tiny already passed, and they are weaker or much larger.

## What was not checked

- No run with the real recognizer, and no phone in a real room: room, loudspeaker and distance are simulated.
- Only two street recordings. Rap was not counted apart.
- A sung line can still create a speaker, teach a speaker's voice, enter the translator's context or make a new language trusted (F11-b, FA-16, open).
- A line that starts as talk and turns into a song, or the other way round, gets one mark.

## GPU run to confirm

`northstar-field_open-en_silentlong`, then `_devlong`, `northstar-chaos_open-en_devlong` and `northstar-v3_ko+en-en_devlong` with the alpha pipeline,
`STITY_BENCH_PACE=fast`. Expected: at least 70% of the lines in `7yDCjR_oRTI` and `HPmA3Trkq-M` marked and almost nothing spoken from them; at most
1 in 200 lines newly marked elsewhere; text and translations unchanged.

Scripts and sounds: `/mnt/T7/skkai/scratch/songs/` (`build.py`, `trans.py`, `score2.py`, `ship.py`, `replay.py`).
