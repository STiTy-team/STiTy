# Working with northstar-field

`northstar-field` is the main dataset for finding failures, testing ideas and catching regressions (user, 2027-01-01).
130 Creative Commons YouTube recordings, about 2 minutes each, tagged with the situation they were chosen for.

| Config (`configs/datasets/`, `en` or `ko` target) | Use |
|---|---|
| `northstar-field_open-{en,ko}_devlong` | Main run. 80 recordings, each one live session, 2.6 h of audio |
| `northstar-field_open-{en,ko}_dev` | One sentence at a time, only the 798 trusted references. Quick text screening |
| `northstar-field_open-{en,ko}_silentlong` | 12 recordings of noise, background chatter and songs. Any caption is invented |
| `northstar-field_open-{en,ko}_sealedlong` | 38 recordings from other channels. Releases only, numbers only |

## The loop

1. **Baseline.** Run the current mainline on `_devlong` and `_silentlong` with `STITY_BENCH_PACE=fast agent/bench_local.sh`.
   Check the cost first: `agent/spend.py`.
2. **Read by situation.** `bench/.venv/bin/python agent/field/report.py <dataset dir> <run dir>` splits missing, misheard,
   added and invented text and COMET by situation, then lists the worst recordings. Do not rank ideas by the bench's own
   headline CER and COMET here: they weigh every language mix equally, so a few Vietnamese lines count as much as all Korean.
3. **Find the cause.** Take the worst situation. Read the output of its worst dev recordings next to the references, name the
   failure in plain words, count how often it happens across dev, and check `agent/ledger.jsonl` for earlier attempts.
4. **Idea.** One change per experiment. Write down before the run which situation should improve, by how much, and what must
   not get worse. If nothing in the ideas file fits the failure, think of a new approach.
5. **Recheck.** Run base and candidate on the same commit, then `report.py <dataset dir> <base run> <candidate run>`. Keep a
   change only if its situation improves and no other situation, `_silentlong`, `northstar_ko+en-en_dev` or `northstar-v3`
   dev gets worse. A situation has 1 to 16 recordings, so one of them can swing it: look at the recordings, and compare whole
   recordings when you compute an interval.
6. **Record** the result by situation in the ledger, kept or not. Then take the next worst situation.

## Situations

Recordings in dev, recordings sealed, and trusted dev sentences. A recording carries one tag but usually contains more.

| `stress` tag | Dev | Sealed | Trusted | What to look for |
|---|---|---|---|---|
| `third-language` | 16 | 8 | 164 | ja, zh, es, fr, vi; wrong language or script, languages changing mid-talk |
| `accent` | 15 | 6 | 123 | non-native English and Korean, sound-alike words |
| `numbers` | 7 | 3 | 69 | prices, amounts, bargaining |
| `ko-en-switch` | 6 | 3 | 36 | Korean and English in one talk, wrong direction, English words in Korean |
| `older-dialect` | 6 | 2 | 57 | older speakers, regional speech |
| `overlap` | 6 | 3 | 74 | talking over each other, quick turns, short replies |
| `wind-traffic` | 6 | 2 | 72 | outdoors, vehicles, station |
| `children` | 4 | 3 | 32 | children's voices |
| `music` | 4 | 0 | 42 | talk over or between music |
| `phone-line` | 4 | 2 | 48 | calls and online meetings |
| `shouting` | 2 | 1 | 21 | sport, raised voices |
| `emotion`, `hall-echo`, `laughter`, `long-fast` | 1 each | 0, 1, 1, 0 | 27, 19, 5, 9 | anecdotes only, too few to decide on |
| `far-mic` | 0 | 3 | 0 | classroom, sealed only |

Each manifest line also has `setting` (place) and `quality`; `sources.jsonl` has the title, channel, licence, languages and
number of language changes of each recording.

## How far to trust the references

No person has listened to these recordings. Whisper large-v3-turbo and Qwen3-ASR-1.7B wrote each turn down separately, and a
Claude reviewer without any project context settled the differences and translated into English and Korean. Cohere, DeepSeek
and Hy-MT2 had no part in it, so the references do not favour our pipeline.

| `quality` | Dev | Sealed | Meaning |
|---|---|---|---|
| `human` | 10 | 51 | matches the uploader's subtitles |
| `agreed` | 743 | 257 | both recognizers heard it, the reviewer was sure |
| `judged` | 45 | 37 | the recognizers differed, the reviewer was sure |
| `unsure` | 667 | 321 | best guess; can be wrong |

- `_dev` leaves `unsure` out. `_devlong` and `_sealedlong` include it, so **their error rates have a high floor: compare two
  runs, never quote the absolute number.**
- Trusted sentences are the easier ones. In hard situations most failures sit in `unsure` lines. Before you call one of our
  outputs wrong, check whether it is a better reading than the reference.
- 286 turns nobody could make out and 44 in other languages (dev and sealed together) have no reference but are still in the audio. A correct caption
  there counts as added text.
- There are no speaker labels and no word timings. Use `northstar-260928` for both.
- Situation tags come from titles and the search that found the recording, not from listening.

## What it does not contain

STiTy's own voice coming back into the microphone, a phone in a pocket or bag, Bluetooth or network faults, whispering,
private conversations between friends who forget the microphone. These need our own recordings.

## Rules

- Never open the sealed transcripts, outputs or translations. They are in `northstar-field-sealed` and also, next to the dev
  ones, in the build folder `/mnt/T7/skkai/scratch/field/work`: stay out of that folder. `report.py` prints no sealed
  recordings.
- Audio stays on this machine: no audio to outside services and no upload. The licence is CC BY: name the source in
  `sources.jsonl` if anything is ever shown outside the team.
- Never use these recordings for training or for prompts and glossaries.
- A corrected reference goes into the build, then rebuild and raise `meta.version`. Scores from different versions do not
  compare.

Build, in `agent/field/`: `search.py` and `shortlist.tsv`, `fetch.py` (licence checked per video), `split.py` (sealed part drawn
by channel before any transcript existed), `cut_turns.py`, `hear_all.sh`, `make_review.py`, `assign.py`, `REVIEW.md`,
`check_review.py`, `build.py`.
