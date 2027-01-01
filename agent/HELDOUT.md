# Held-out splits (do not read transcripts, translations or failure lists while designing a fix)

| Dataset | Held-out | Dev | How |
|---|---|---|---|
| northstar-field (2027-01-01) | the whole set `northstar-field-sealed`, 38 recordings — `northstar-field_open-*_sealedlong` | `northstar-field`, 80 recordings — `_dev`, `_devlong`; `northstar-field-silent` is dev too | by channel, seed 20270101, before any transcript existed (`agent/field/split.json`) |
| northstar-260928 | scene3, scene4 (contaminated 2026-12-14 by AS-02 failure reading; replace with v3 held-out videos) (31 items, 2.5 min) — `northstar_ko+en-*_test` | scene1, scene2, scene5, scene6 (89 items) — `_dev`; fixed screening sample of 30 — `_dev30` | by scene, seed 20261214, ids in `agent/splits_northstar.json` |
| northstar-v3 (clean held-out, 2026-12-15) | 2VYaFU_jUQk (TTMIK), Fa9WJMrQLvw (JOLLY), UTWFBdPI6m4 (Didi + mom), hawZXivP9aE (Didi + Eldo) — `northstar-v3_ko+en-*_test`, `_testlong` | iYlfxC9AubA, K4arBf38sHs (Sean Pablo), 8oL03cm1kMc (Didi + John), Ux-TMWnmntM (Didi + 태웅) — `_dev`, `_devlong` | by channel, by hand before conversion (agent/ds01/split.json); Didi hosts on both sides with different guests |

scene1 and scene2 were kept out of the held-out draw because ns_001, ns_002 (scene1) and ns_030
(scene2) were read during the T0 smoke test, before the split existed. The running full 120-item
baseline (`v0-full`) contains scenes 3 and 4: its failure lists are filtered to dev ids before reading.

northstar-v3 is the clean held-out set from 2026-12-15 on (it replaces scenes 3-4 for every new T3 check).
What was seen of its test videos: during candidate vetting (DS-01), about 13 subtitle lines of 2VYaFU_jUQk
and Fa9WJMrQLvw and 3 sentence pairs of each were read to check the tracks were human and in sync; for
UTWFBdPI6m4 and hawZXivP9aE nothing but titles. The hygiene check printed numbers only for test videos.
No system output on test videos has been read.

2026-12-23: while checking the v3 manifest format, `head` printed the reference transcript and translation of the first three
items of 2VYaFU_jUQk (0000-0002, test). No system output was seen; no change is designed from them.

2026-12-28: while checking the v3 manifest format again, a sub-agent printed the first three lines and part of a fourth
of 2VYaFU_jUQk (test). No system output was seen; no change is designed from them.

northstar-field-sealed: run it only for a release candidate that already passed dev, and read only the table of
`agent/field/report.py`. Its drafts also lie in `/mnt/T7/skkai/scratch/field/work`, so nobody opens that folder. What was seen
while building it: titles, channels, and for each recording the number of turns, the recognized languages and how far the two
recognizers agreed. Reviewers without project context read the transcripts; they returned only counts.
