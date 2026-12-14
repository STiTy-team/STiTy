# Datasets the agent uses (read this first)

All sets live in `$STITY_DATA_ROOT` = `~/Desktop/skkai/datasets` (local clone of STiTy-team/datasets; the
northstar-v3 directory and its `recipes.yml` line are local only, never committed or pushed there).

| Set | What it is for | Size | References | Licence | Held out |
|---|---|---|---|---|---|
| `northstar-260928` | The team's acted Korean–English business dinner, 5 speakers, code-switching inside scenes | 6 scenes, ~10 min, 120 items | written from the recording, word alignments | team recording | scenes 3-4, **contaminated** (AS-02); use v3 test instead |
| `northstar-v3` | Real conversations from YouTube: street interviews, small-group talk, two-person podcasts | 8 videos (one excerpt each), 63 min of audio, 852 items | human subtitles in both languages (see below), word alignments | 4 standard-licence videos (team allowed internal research), 4 CC-BY | 4 videos (`_test`, `_testlong`) |

## northstar-v3 (DS-01, 2026-12-15)

One group = one excerpt of one video (dev excerpts ~9 min, test ~7 min, cut at sentence boundaries from
90 s in). Items are subtitle sentences (cues merged up to sentence-final punctuation, a 1 s pause or 12 s),
padded up to 0.3 s into the silence around them.

| Video | Channel | Setting | Spoken | Split | Audio | Items |
|---|---|---|---|---|---|---|
| iYlfxC9AubA | Sean Pablo | street interview, foreigners in Seoul | en | dev | 9.0 min | 137 |
| K4arBf38sHs | Sean Pablo | street interview | en | dev | 8.8 min | 157 |
| 8oL03cm1kMc | Didi's Korean Culture Podcast | two-person podcast, host + American guest speaking Korean | ko | dev | 9.0 min | 63 |
| Ux-TMWnmntM | Didi's Korean Culture Podcast | two-person podcast, host + Korean teacher | ko | dev | 8.8 min | 84 |
| 2VYaFU_jUQk | Talk To Me In Korean | small group in a room | en | test | 6.9 min | 120 |
| Fa9WJMrQLvw | JOLLY | British schoolboys, small group | en | test | 6.9 min | 150 |
| UTWFBdPI6m4 | Didi's Korean Culture Podcast | host + her mother | ko | test | 6.9 min | 69 |
| hawZXivP9aE | Didi's Korean Culture Podcast | host + guest Eldo | ko | test | 7.0 min | 72 |

Dev: 441 items (294 en, 147 ko), 35.4 min audio, 34.0 min inside items. Test: 411 items (269 en, 142 ko),
27.7 min audio. Item length mean 2.6-8.5 s per video, max 12.3 s; longest transcript 41 words.

**Reference quality.** Every video has uploader-made (human) Korean and English subtitle tracks; YouTube's
automatic captions were never used. In each video one track writes down what is said and the other
translates it, so translations are human. The spoken track was chosen per sentence by comparing an
offline Cohere Nano decode of the span with both tracks (the decode only picks the track; its text is never
a reference). Sync against that decode: median character similarity 0.85-1.00 per video, under 3% of
items below 0.3. The subtitles are lightly cleaned, not verbatim: fillers (uh, 뭐) and some repeats are
left out, so WER has a floor of a few points from the references themselves. 12 short backchannels the
decode could not read (wrong script) took their video's language; 1 sentence with no usable text was
dropped (its audio stays in the longform stream). 2 test items (Fa9WJMrQLvw_0083, hawZXivP9aE_0071)
have no English subtitle: they count for WER only, and bench therefore skips those two videos in the
en-target **longform** translation scores (`_testlong` en COMET covers 2VYaFU_jUQk and UTWFBdPI6m4).

**What v3 does not have.** No video switches language inside the conversation (each is all-en or all-ko
speech; code-switching stays northstar-260928's job). No music beds were checked by ear; none showed up
in the decode similarity. Korean speech comes from one channel (Didi), different guests on each side.

**Configs** (`configs/datasets/`, force-added): `northstar-v3_ko+en-en_{dev,test}` (item level),
`_{devlong,testlong}` (one session per video), and the same with `ko+en-ko` for a Korean target (en→ko on
the English videos). Rebuild: `agent/ds01/` (`get.sh`, `set_clips.py`, `build.sh`, `write_configs.py`),
tools `agent/yt_fetch.sh` and `agent/templates/convert.py`; sources and terms in
`northstar-v3/sources.jsonl`. Audio stays on this machine.

**Mainline baseline on v3 dev** (`asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0`, fast pacing, agent/main
`c2044923`): items WER 0.145 (en 0.089, ko 0.201), COMET ko-en 0.762 [0.745, 0.778] on 147 sentences;
longform WER 0.150, COMET 0.764 [0.745, 0.781], lang_detect 0.985. Runs
`agent/runs/1215-001956-DS-01-base-v3dev-fast`, `agent/runs/1215-003342-DS-01-base-v3devlong-fast`.

Used by: DS-01 (baseline). Next experiments screen on v3 dev and confirm on v3 test.
