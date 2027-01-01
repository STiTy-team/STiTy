# Idea 2: a shorter spoken wording for lines that wait

**Result: merged, on in the alpha profile (`shorten_waiting_lines: true` under `tts`).** The screen keeps the full translation. Only the voice uses the shorter Korean wording.

How it works: when Korean lines queue up for the voice, the app asks the server for a shorter wording of a waiting line and waits at most 0.8 s for it before the audio is requested. The cloud translator writes it. `is_safe` in `core/components/translation/spoken_form.py` refuses it if a number, unit, negation, question, day part or their order changed, and then the full line is spoken.

| Check | Mark | Result |
|---|---|---|
| Korean lines skipped in a replayed voice queue (456 lines) | 8.4% or less, from 13.8% | 7.2% when the answer takes 0.5 s, 7.9% at 1.0 s |
| Short lines that lose or change a fact, blind judges | 3% or less | 2 of 304; the checks were tightened after that |
| Live alpha server, 150 s of northstar in real time | half of the lines of 12+ letters, 80% within 0.8 s, all spoken | 10 of 17, 9 of 10, 10 of 10; median 0.40 s; no changed fact among the ten |

Limits: Korean only. The queue was simulated with real clip lengths; no one has listened to it in a real conversation. In the live test the backup translator did not fit on the GPU, because the desktop used 1.4 GB.

Material: `/mnt/T7/skkai/scratch/idea2/`.
