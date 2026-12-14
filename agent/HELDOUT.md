# Held-out splits (do not read transcripts, translations or failure lists while designing a fix)

| Dataset | Held-out | Dev | How |
|---|---|---|---|
| northstar-260928 | scene3, scene4 (contaminated 2026-12-14 by AS-02 failure reading; replace with v3 held-out videos) (31 items, 2.5 min) — `northstar_ko+en-*_test` | scene1, scene2, scene5, scene6 (89 items) — `_dev`; fixed screening sample of 30 — `_dev30` | by scene, seed 20261214, ids in `agent/splits_northstar.json` |

scene1 and scene2 were kept out of the held-out draw because ns_001, ns_002 (scene1) and ns_030
(scene2) were read during the T0 smoke test, before the split existed. The running full 120-item
baseline (`v0-full`) contains scenes 3 and 4: its failure lists are filtered to dev ids before reading.
