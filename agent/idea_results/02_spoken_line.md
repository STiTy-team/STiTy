# Idea 2: a shorter spoken wording for lines that wait

**Result: merged, on in the alpha profile (`shorten_waiting_lines: true` under `tts`).** The screen keeps the full translation. Only the voice uses the shorter Korean wording.

How it works: when Korean lines queue up for the voice, the app asks the server for a shorter wording of a waiting line and waits at most 0.8 s for it before the audio is requested. The cloud translator writes it. `is_safe` in `core/components/translation/spoken_form.py` refuses it if a number, unit, negation, question, day part or their order changed, and then the full line is spoken.

| Check | Mark | Result |
|---|---|---|
| Korean lines skipped in a replayed voice queue (456 lines) | 8.4% or less, from 13.8% | 7.2% when the answer takes 0.5 s, 7.9% at 1.0 s |
| Short lines that lose or change a fact, blind judges | 3% or less | 2 of 304; the checks were tightened after that |
| Live alpha server, 150 s of northstar in real time | half of the lines of 12+ letters, 80% within 0.8 s, all spoken | 10 of 17, 9 of 10, 10 of 10; median 0.40 s; no changed fact among the ten |

## Catch-up speed

The app speaks at 1.15× to 1.45× depending on how many entries wait (`computeSpeechRate` in `speech-player.ts`). Waiting lines of one speaker are joined into one entry, so with a single speaker the speed stays at 1.15×: all 423 spoken lines in the replay. Replays with the short wordings, skipped lines of 456:

| Speed | Skipped | Median wait |
|---|---|---|
| As in the app | 33 (7.2%) | 2.5 s |
| Counting the joined lines, each line at the speed of its arrival, which is how audio is prepared ahead | 33 (7.2%) | 2.2 s |
| Counting the joined lines, speed set when the line starts | 26 (5.7%) | 2.3 s |
| The same with a 0.12 s pause between lines | 21 (4.6%) | 2.1 s |

The app now does the last row. Joined lines count one by one, prepared audio is made faster in the app without changing its pitch (`hurry-audio.ts`), and the pause is 0.12 s.

| Check | Mark | Result |
|---|---|---|
| Skipped lines in the replay | 6.2% or less | 4.6% |
| Letter errors when the recognizer reads the faster speech, against speech made at 1.45× | at most 1 point more | Korean 5.4% against 8.6%, English 4.2% against 4.0%; with noise 10.0 against 12.6 and 9.2 against 8.8 |
| Echoes of faster speech still recognised as echo | 98% | 90 of 90; the app tells the server where it cut (`hurried`) |
| Time to speed up 3 s of audio on a phone without a compiler | 150 ms | 88 ms |

61 of 435 spoken lines reach 1.45×. No person has judged yet whether that is pleasant to follow.

Limits: Korean only. The queue was simulated with real clip lengths; no one has listened to it in a real conversation. In the live test the backup translator did not fit on the GPU, because the desktop used 1.4 GB.

Material: `/mnt/T7/skkai/scratch/idea2/`.
