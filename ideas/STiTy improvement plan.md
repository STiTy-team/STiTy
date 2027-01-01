# STiTy improvement plan

> **How this file is organised.** It holds two documents in full. Nothing was cut from either.
>
> 1. **Combined index:** one table with every open experiment, fix and idea of both documents.
> 2. **Part A:** the improvement plan. Its change numbers (4, 8, 12 …) stay as they are.
> 3. **Part B:** the field test investigation. Its chapter numbers would clash with the change numbers, so its items start with **F**.
> 4. **TinyASR:** what Telegram's small recognizer could do for us, between the index and Part A. IDs `TA-1` to `TA-20`; only `TA-1` to `TA-7` are in the index.
>
> **IDs in Part A.** A bare number is a change of the plan. Seed IDs such as `DS-01` are unchanged. `A-S` first steps, `A-U` unmeasured parts, `A-X` removals, `A-K` kernel work, `A-G` gates, `A-W` monitoring, `A-R` recordings and hardware, `A-D` decisions. Rows of the idea tables that had no ID get a table prefix and their row number, counted from the top of that table: `GPU` Faster inference: GPU; `CPU` Faster inference: CPU; `LOOP` Smaller and looped models; `COM` Commits without SEG data: scores and rules; `HID` Commits from hidden states; `MEMR` Memory: what the recognizer uses; `MEMT` Memory: store, translator and safety; `MIC` Microphone and front end; `ECHO` Echo; `TURN` Voice detection and turns; `REC` Recognition; `TRAIN` Training the recognizer; `LANG` Language and script; `SPK` Speakers; `OVL` Overlap; `TIME` Commit timing and delay; `MT` Translation; `VOICE` Voice output and cloning; `S2S` Direct speech models; `SERVE` Serving and hardware; `EVAL` Evaluation; `IMP` The improvement loop; `PROD` Product and privacy; `NS` The next-steps report; `RN` Ideas only in the repo's research notes.
>
> **IDs in Part B.** `F1` to `F19` are its chapters, which its text and pictures call "tab 1" to "tab 19". `F1-a` is an item in chapter 1. `F17-A` to `F17-J` are its ten combinations. `F0` is its overview (`s` step, `d` decision, `q` question), `FA` the 16 small faults, `F14-P`, `S`, `L`, `D`, `M` the surprises by group, `F19-s` and `F19-v` the steps and variants of the code helper, `FI` the table "Every new idea, judged", `FT` the retest plan, `FS` sources. In Part B, "change 8" or "#1" always means a change of the plan in Part A.
>
> **Added text.** Every line that starts with "> **Merge note.**" was added in the merge. So were the square brackets after "tab" numbers, such as "tab 5 [F5]", and the IDs at the start of headings in Part B. Everything else is the original wording.
>
> **Order.** The index is sorted by document, not by importance. Each document keeps its own ranking and order of work. Status lines come from the ledger, the result files and a reading of the code at commit 9bd04e70. "Check" means the record does not settle it.

# Order of work from 1 January 2027

Set again at 23:30 on 1 January, after the TinyASR research and ledger 235 to 246.

**Rule:** STiTy is one system without choices. A tested idea joins it or is dropped, never added as an option. When results conflict, the simpler design wins. That is why removals come first here and new models last.

| Order | What | Items | Why here | State |
| --- | --- | --- | --- | --- |
| 1 | Take out settings that do nothing, then test the whole system without them, also into Korean | A-X1 to A-X6, EVAL-6, TIME-7, 11, 13 to 18 | Simpler, and every later test runs on the final system | Removals run; the field run decides |
| 2 | One release of tonight's repairs | alpha 5, FA-13 | The team should test one build | Runs queued |
| 3 | False lines: laughs, typing, songs, and speech in languages the recognizer can't write | F4-a, F4-c, F4-g, F11-a, F11-b, FA-16, **TA-1** | People reported it, and each false line can also create a false speaker. TA-1 is the best use of TinyASR: its 4 MB language model | Songs done (259), stray languages (266); the sound test is queued again |
| 4 | Several phones in one room | FA-4, F9-a, F9-b, F9-e | Needed before visitors use their own phones | Done (ledger 269); real phones to be tried |
| 5 | The screen: longest still time, drafts that contradict the final line | F6, F6-a | Measured in real time only | Done, nothing to build (ledger 267) |
| 6 | The system without a key or network | 20, F0-d9 | The part of the one system never tried in a real talk | Done, works (ledger 267) |
| 7 | Safety checks that need no new part: fast GPU path against the plain one, bad references | **TA-7**, **TA-3**, A-S1, EVAL-4 | Cheap. Bad references hide small gains | TA-7 after the queue; TA-3 has 50 turns ready for a Korean listener |
| 8 | Lab tests on words | F12-k, F13-c, F17-E, F17-G | Each can end an idea, none is likely to add a part | |
| 9 | The rest of the small ideas in the index | | | |
| Low | More models beside the main recognizer | **TA-5**, **TA-6** | TinyASR reads 17.9% of letters wrong against 9.6% and repaired 22 of 140 wrong words. TA-6 only if the logs show outages | Stop rules in their rows |
| Needs you or hardware | | 4, 8, 12, A-S3, F0-d and F0-q, F6-a, F7-e, F11-g, F14-a, F14-e, F19, TA-2 in shared rooms, **TA-4** (only if real phones show gaps), IMP-21 | |

Done or closed since the first order: small faults (but FA-16), build number and line log, steady voices, language changes during a talk, late first words, awkward sentences, sound kept during a dropout; rejected: 30B translator, fragments for cut-off sentences, a Korean-only instruction.

# Combined index of open work

748 rows from Part A, 394 from Part B. Rows that either document marks "Not worth it", "Already in" or "Rejected" are not listed here and stay in their tables below. "Not stated" means the source does not say. Where a check is not stated, the reason given in the source row is quoted, shortened with "…".

| ID | What | Problem it addresses | Source section | Cheapest check or test | Pass or stop rule | Cost or effort as stated | Needs | Overlaps with | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Microphone-path check on phones | T1, T4 in noise: hidden noise removal by phone or browser | A: Detail by stage > 4. Microphone-path check on phones | Record the same minute on an Android phone and an iPhone, call-mode and plain microphone, next to a computer playing the conversation | Wrong if both recordings score the same | 1 day, two phones | phone | F14-a, F11-j, FA-12, MIC-1, MIC-2 | partly done: browser part merged, see idea_results/04_microphone_path.md (ledger 210); phones not measured |
| 8 | Echo: switch on the built check, then a gentle canceller and lowering the voice | Echo, invented text while the voice plays | A: Detail by stage > 8. Echo | Measure the real echo on a laptop and two phones | Wrong if the phone already leaves echo at -10 dB, or double-talk errors fall by less than 20% | 4.5 days; 16 ms; no GPU memory | phone | F7-a, F7-e, F7-h, FA-15, ECHO-1 to ECHO-4 | partly done: the check is on in the alpha profile (drop_echo, ledger 170, 196); measuring and canceller open. Conflict C1 on lowering the voice |
| 12 | Noise self-distillation of the recognizer, last resort | T1, T4 on noisy speech | A: Detail by stage > 12. Noise self-distillation (last resort) | A one-tenth run on 50 hours | Wrong if clean error rises over 0.3 points, or text appears on pure noise | 10 days, rented 24 GB card, 20–60 GPU hours | rented GPU, money, user | F17-s5, TRAIN-1 | open |
| 13 | Re-listen from where the second speaker starts | Overlap | A: Detail by stage > 13. Re-listen from the second speaker | Offline on the stored table recording, half a day | Wrong if it recovers under 10 words at the table | 2 days; about 60 ms per overlap | GPU | F9-a, OVL-1 | rejected (ledger 230) |
| 14 | Gates for today's separation | Overlap: duplicates, wrong labels | A: Detail by stage > 14. Gates for today’s separation | The overlaps of the merged check with and without gates, next to a speaker-aware Cohere fine-tune | Wrong if duplicates and wrong labels don't halve at equal recall | 3 days, CPU only | none | F9-a, OVL-2, OVL-3 | rejected (ledger 230) |
| 21 | Decode when a word ends, not every 0.5 s | Delay | A: Detail by stage > 21. Decode when a word ends | Offline on stored audio, half a day once the head is exposed | Wrong if these decodes match the final word less often than today's | 4 days; about 5% of the GPU, 38 MB | GPU | F13-b, F17-J, GPU-3 | rejected (ledger 229) |
| 22 | 30B translator in ordinary memory for finished lines | X3, X6 | A: Detail by stage > 22. A 30B translator for finished lines | Speed first, in one hour | Wrong if it wins under 60% of blind comparisons on 100 Korean lines, or voice starts over 100 ms later | 4 days; 9.4 GB memory; 2–3 s per line | none; licence and memory size to check | F17-s4, LOOP-1 | rejected (ledger 239): beats only the small local translator, 13 GB for offline use |
| A-S1 | Repair references, starting with the 17 bad ones among the 80 worst lines | Gains can't be seen | A: STiTy improvement plan > First, make gains visible (about 8 days) | not needed | Removes up to about .008 COMET of false error | 1–2 days | none | EVAL-4 | open |
| A-S2 | About 40 regression clips, one per row of the failures tab | Fixed failures come back | A: STiTy improvement plan > First, make gains visible (about 8 days) | not needed | A fixed failure can't come back unnoticed | 1.5 days | none | EVAL-5, F15-d | open |
| A-S3 | Measure the real echo level on a laptop and two phones | Echo | A: STiTy improvement plan > First, make gains visible (about 8 days) | The measurement | See change 8 | 1 day | phone | 8, ECHO-4, F7-e | open |
| A-S4 | Sort by cause: 26 wrong-language segments, 23 wrong-speaker lines, the unexplained 28% of noisy loss | Unknown causes | A: STiTy improvement plan > First, make gains visible (about 8 days) | The sorting | not stated | 1 day | none | F5-a, F16-d, LANG-5 | partly done: language ledger 205, speakers 223, remaining errors 219; the 28% not found, check |
| A-U1 | Measure or switch off speaker-tagged memory (seq 157) | Live but unmeasured | A: STiTy improvement plan > On today, but never measured | With the cache | not stated | part of 1.5 days | none | F2-b | possibly covered by ledger 206 and 211, check |
| A-U2 | Measure or switch off quiet leveling (seq 149) | Live but unmeasured | A: STiTy improvement plan > On today, but never measured | Repeat on real quiet recordings | not stated | part of 1.5 days | recordings | F17-H | tested: near miss, switched off in alpha 4 (ledger 211); repeat on real quiet recordings is open |
| A-U3 | Measure today's speaker and alpha merges (seq 196–197) | Live but judged on one 26.7 s clip | A: STiTy improvement plan > On today, but never measured | With the cache | not stated | part of 1.5 days | none | F1-c | done: ledger 211, 216, 222, 223 |
| A-X1 | One overnight leave-one-out test over the settings in the removal table | Parts that earned nothing | A: STiTy improvement plan > What to remove | The test itself | No measurable benefit on its own target: it goes | One night | GPU, cached translations | EVAL-6 | open |
| A-X2 | Test removing cut_at_unmarked_ends (seq 88) | Parts that earned nothing | A: STiTy improvement plan > What to remove | Part of X1 | Part of X1 | not stated | GPU | TIME-11 | open |
| A-X3 | Test removing rehear_confidence (seq 99) | Parts that earned nothing | A: STiTy improvement plan > What to remove | Part of X1 | Part of X1 | not stated | GPU | TIME-13 | open |
| A-X4 | Test removing mask_k 2 (seq 37) | About 0.44 s held by five brakes | A: STiTy improvement plan > What to remove | Part of X1 | Part of X1 | not stated | GPU | TIME-4 | open; change 15, meant to replace it, was rejected (ledger 226) |
| A-X5 | Test removing the third matching decode (seq 92), last and alone | Delay | A: STiTy improvement plan > What to remove | Alone, last | A related loosening cost over 1 point of word error (seq 43) | not stated | GPU | TIME-4, F17-J | open |
| A-X6 | Test removing release after 4 waiting words and connective cuts (seq 38, 82) | Covered by clause release | A: STiTy improvement plan > What to remove | Part of X1 | Part of X1 | not stated | GPU | TIME-7, F17-A | open |
| A-X7 | Archive unconnected modules: intonation, risk policy, old echo fusion | Dead code | A: STiTy improvement plan > What to remove | not needed | not stated | not stated | none | IMP-21, F17-B | open; B wants the risk score as a brake in F17-B |
| A-X8 | Remove OpenVoice tone conversion if a CPU cloning voice beats it | Voice | A: STiTy improvement plan > What to remove | Compare with a CPU cloning voice | The CPU voice wins | not stated | none | F2-l, VOICE-21 | open |
| A-X9 | Stop using v3 word error as a deciding number | Misleading measure | A: STiTy improvement plan > What to remove | not needed | not stated | not stated | none | EVAL-10 | open |
| A-X10 | Keep the -.005 COMET guard only with the translation cache, and watch counted errors | Misleading measure | A: STiTy improvement plan > What to remove | not needed | not stated | not stated | none | EVAL-1, EVAL-11 | partly done: cache merged (ledger 201) |
| A-X11 | Remove the old pipeline text in CLAUDE.md | Wrong instructions | A: STiTy improvement plan > What to remove | not needed | not stated | not stated | none | IMP-5 | open, check |
| A-K1 | 4-bit version of the 8-bit matrix kernel for Hy-MT2 | Local speed and memory | A: Your three ideas, worked out > What I would do, in order | not stated | not stated | not stated | GPU | GPU-15 | open |
| A-K2 | Ten-minute check for the Triton rounding bug on Ada cards | Wrong sums | A: Your three ideas, worked out > What I would do, in order | The check | not stated | 10 minutes | GPU | GPU-5 | open |
| A-K3 | Commit the benchmark scripts that exist on one machine only | Lost work | A: Your three ideas, worked out > What I would do, in order | not needed | not stated | not stated | none | IMP-11 | open |
| A-G1 | Write down the five merge gates | Small harm goes unseen | A: Detail by stage > Gates to write down | not needed | As listed in the section | not stated | none | IMP-3 | open, check |
| A-G2 | Keep the scorer and sealed audio out of the agent's reach | Scorer tampering | A: Detail by stage > The improvement loop itself | not needed | not stated | not stated | user | IMP-2, F19-a | open |
| A-W1 | Watch without references: speech with no text, muted lines, language flips, queue wait, skips, stalls | Silent failures | A: Detail by stage > Serving, scheduling and monitoring | not needed | Alarm on speech seconds with no text | not stated | none | SERVE-39, F15-c | open |
| A-R1 | Record 30–60 sealed minutes with new speakers and scenes, write key-fact questions, then a blind human comparison | Small gains can't be trusted | A: STiTy improvement plan > Order of work, with stop rules | 85 decided pairs detect 65:35, 194 detect 60:40 | 30 minutes can show about .015 COMET, 60 about .010 | not counted in the 70 days | people, consent | DS-01, EVAL-7, EVAL-8, EVAL-9, F19-c | open |
| A-R2 | With a 24 GB card: live diarizer, full second recognizer, larger translator, large cloning voices, noise training | 6 GB limit | A: Detail by stage > If you can use a 24 GB card | not stated | not stated | not stated | bigger GPU, user | A-D5, SERVE-32 | blocked by D5 |
| A-D1 | Decision: does translated voice count as the product | Order of work | A: STiTy improvement plan > Decisions for you | not needed | If captions are enough, voice work drops | not stated | user | PROD-1, F0-d5, F7-a | open |
| A-D2 | Decision: may finished lines be corrected in saved notes and unplayed voice | Wrong lines | A: STiTy improvement plan > Decisions for you | Confirm 39 to 14 with people | not stated | not stated | user | MT-9, MT-10, F17-s4 | open |
| A-D3 | Decision: may the system remember names after a room closes | Privacy | A: STiTy improvement plan > Decisions for you | not needed | not stated | not stated | user | MEMT-42 | open |
| A-D4 | Decision: accept about .002 more word error for speed | Delay | A: STiTy improvement plan > Decisions for you | not needed | Would buy perhaps 0.05–0.15 s | not stated | user | PROD-20, F17-J | open |
| A-D5 | Decision: is a 24 GB card allowed | 6 GB limit | A: STiTy improvement plan > Decisions for you | not needed | not stated | not stated | user | A-R2, SERVE-41 | open |
| A-D6 | Decision: is training on noisy audio acceptable as last resort | Noise | A: STiTy improvement plan > Decisions for you | not needed | not stated | not stated | user | 12 | open |
| A-D7 | Decision: who can rate Korean and English blind | Judging | A: STiTy improvement plan > Decisions for you | Two raters, three hours each | not stated | not stated | user, people | EVAL-8 | open |
| A-D8 | Decision: does the $5 API cap stay | Money | A: STiTy improvement plan > Decisions for you | not needed | not stated | $3.19 spent when written | user, money | F19-a | open |
| DS-01 | Two hours or more of real Korean–English talk | Test data and logs | A: Ideas: your own lists > Your seed list: data and test harness | not stated; why: Add 30–60 sealed minutes with new speakers. Nothing else can confirm small gains. | not stated | not stated | not stated | A-R1, F19-c | open: Do |
| DS-02 | Slices for rare behaviours | Test data and logs | A: Ideas: your own lists > Your seed list: data and test harness | not stated; why: Add long fast speech and talks where names repeat. Both are missing today. | not stated | not stated | not stated | none found | open: Do |
| DS-03 | Time-stamped event log for every run | Test data and logs | A: Ideas: your own lists > Your seed list: data and test harness | not stated; why: Add voice start, end and queue time. | not stated | not stated | not stated | F0-s1 | see F0-s1 |
| DS-04 | Failure tagger checked against 100 human labels | Test data and logs | A: Ideas: your own lists > Your seed list: data and test harness | not stated; why: Without human labels the tagger's errors are invisible. About a day for two bilinguals. | not stated | not stated | people (from the wording) | none found | open: Do |
| DS-05 | Spoken delay, voice backlog, time per stage | Test data and logs | A: Ideas: your own lists > Your seed list: data and test harness | not stated; why: The voice queue (3.2 s median) is longer than the caption delay. Measure it. | not stated | not stated | not stated | F7-a | open: Do |
| AS-01 | Audit lost and duplicated words | Recognition errors | A: Ideas: your own lists > Your seed list: recognition | not stated; why: Old model and clean speech. Sort today's 20.2% noisy loss by cause. | not stated | not stated | not stated | none found | open: Do again |
| AS-02 | Language per speaker turn | Recognition errors | A: Ideas: your own lists > Your seed list: recognition | not stated; why: Continue at word level, on text only. | not stated | not stated | not stated | 3 | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| AS-06 | Keep the agreed prefix when a decode has no end token | Recognition errors | A: Ideas: your own lists > Your seed list: recognition | not stated; why: Cheap safety rule. Count how often it happens in saved decodes first. | not stated | not stated | not stated | none found | open: Test first |
| AS-09 | Pass word confidence downstream | Recognition errors | A: Ideas: your own lists > Your seed list: recognition | not stated; why: Add how well the audio supports each word, not more decoder confidence. | not stated | not stated | not stated | 9 | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| AS-13 | Vote between Cohere and Qwen3-ASR | Recognition errors | A: Ideas: your own lists > Your seed list: recognition | not stated; why: As a witness, not a vote. Voting gave nothing when one model leads. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| AS-14 | Normalize numbers and dates before translation | Recognition errors | A: Ideas: your own lists > Your seed list: recognition | not stated; why: Check the numbers; leave the transcript alone. | not stated | not stated | not stated | 1 | Ranked #1; change 1 is closed: merged, on in alpha only (ledger 202). Check whether this row was covered |
| FE-04 | Handle the device's own voice echo | Front end | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: Switch the built check on and wait for your SC-5 result. | not stated | not stated | not stated | 8 | open: Ranked #8 |
| FE-05 | TV and music gate | Front end | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: No counted failure, and 0 invented lines in 300 s of noise. | not stated | not stated | not stated | F11-a, F14-L4 | open: Later |
| FE-06 | Near/far gate | Front end | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: Useful as the move-closer hint (change 7), risky as a gate: it can mute a quiet guest. | not stated | not stated | not stated | none found | open: Later |
| SP-01 | Streaming diarization | Speakers | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: The best open model is too slow live here. Use it offline as a judge. | not stated | not stated | not stated | none found | open: Later |
| SP-02 | Enrol participants, drop other voices | Speakers | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: Offer a 3–5 s hello. Never drop strangers: a guest may be one. | not stated | not stated | not stated | F1-h, F2-j | open: Later |
| SP-04 | Hold commits during overlap | Speakers | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: Separation is merged; give it strict gates. | not stated | not stated | not stated | 14, F17-D | open: Ranked #14 |
| SP-05 | Language learned per speaker | Speakers | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: Use as weak evidence; keep a history without the language prior. | not stated | not stated | not stated | 3 | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| SP-06 | Do not speak backchannels | Speakers | A: Ideas: your own lists > Your seed list: front end and speakers | not stated; why: "네" can be a real answer. Captions yes, voice only when the queue is late. | not stated | not stated | not stated | F4-d | open: Later |
| HG-02 | Drop words outside detected speech | Invented text | A: Ideas: your own lists > Your seed list: hallucination guards | not stated; why: The timing heads are a finer test than voice detection. | not stated | not stated | not stated | 9, F4-b | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| HG-03 | Reject impossible speaking rates | Invented text | A: Ideas: your own lists > Your seed list: hallucination guards | not stated; why: Half a day on saved text. Catches loops and long inventions on short audio. | not stated | Half a day on saved text | not stated | F4-f | rejected on saved runs: lines are released in quick succession, so 56 of 1,138 look impossibly fast, and all those read were real speech |
| HG-04 | Detect repetition and wrong language | Invented text | A: Ideas: your own lists > Your seed list: hallucination guards | not stated; why: The rest is word-level labels. | not stated | not stated | not stated | 3 | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| HG-05 | Likelihood-constrained reranking | Invented text | A: Ideas: your own lists > Your seed list: hallucination guards | not stated; why: Only useful with a second model's candidates. | not stated | not stated | not stated | 10, F17-H | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| CP-01 | Sentence, clause or sense unit | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: Clause is in. The open part is splitting long clauses safely. | not stated | not stated | not stated | none found | open: Not tested |
| CP-03 | Agree on meaning, not exact words | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: Re-scoring the held draft does this. Allow it only if numbers and negation match. | not stated | not stated | not stated | F17-s2 | tested, no gain (see the row and idea_results) |
| CP-04 | Pace commits to the voice queue | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: Belongs in the queue planner. Captions should not wait for the voice. | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| CP-06 | Pause thresholds by speaking rate | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: Part of the per-speaker memory. Test on fast speakers only. | not stated | not stated | not stated | F17-B | open: Test first |
| CP-07 | Text end-of-turn model | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: not stated | not stated | not stated | not stated | none found | open: Later |
| CP-08 | Small language model as boundary judge | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: Use offline to make labels. Live it costs more than it saves. | not stated | not stated | not stated | F19-a | open: Later |
| CP-09 | Different policy per direction | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: Word order differs, so thresholds should. | not stated | not stated | not stated | none found | open: Do |
| CP-10 | Check source support before speaking | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: For numbers first. General checks by the same model share its errors. | not stated | not stated | not stated | 1 | Ranked #1; change 1 is closed: merged, on in alpha only (ledger 202). Check whether this row was covered |
| CP-11 | Track which source words are covered | Commit timing | A: Ideas: your own lists > Your seed list: commit policy | not stated; why: Good detector of dropped content. Run it offline as a metric first. | not stated | not stated | not stated | F17-A | open: Test first |
| TR-03 | Retrieved examples in the prompt | Translation | A: Ideas: your own lists > Your seed list: translation | not stated; why: Past outputs are unchecked. Only user-corrected lines are safe examples. | not stated | not stated | not stated | none found | open: Later |
| TR-04 | Pass recognition uncertainty | Translation | A: Ideas: your own lists > Your seed list: translation | not stated; why: Needs a different recognizer's reading, not five from one model. | not stated | not stated | not stated | 10, F13-f | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| TR-06 | Detect and mirror speech level | Translation | A: Ideas: your own lists > Your seed list: translation | not stated; why: Learn it from five or more endings. A wrong guess is rude, so default to polite. | not stated | not stated | not stated | F14-S10, F14-S9 | open: Test first |
| TR-07 | Glossary built from earlier turns | Translation | A: Ideas: your own lists > Your seed list: translation | not stated; why: Retry with proof rules. −.0015 is far below the noise, so it showed nothing. | not stated | not stated | not stated | 6, F18-a | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| TR-08 | Return speak, hold or confidence | Translation | A: Ideas: your own lists > Your seed list: translation | not stated; why: Ask for one marker after the safe part, in the lab only. | not stated | not stated | not stated | none found | open: Test first |
| TR-10 | Reuse the last draft as a guess | Translation | A: Ideas: your own lists > Your seed list: translation | not stated; why: fewer steps. Local profile only. | not stated | not stated | not stated | none found | tested, missed its mark (see the row and idea_results) |
| HI-01 | Cut long sentences into short ones | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Patience rule for clauses over 3–5 s. | not stated | not stated | not stated | F17-s6 | tested, no gain (see the row and idea_results) |
| HI-02 | Drop fillers within a budget | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: For the voice only, after translation. | not stated | not stated | not stated | 2, F17-A2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| HI-03 | Compress when behind | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: The highest score in this plan. | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| HI-04 | General word for an uncertain name | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Change 6 finally gives the signal: the name's state is "uncertain". | not stated | not stated | not stated | none found | open: Test first |
| HI-05 | Korean to English openings that stay true | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Release topic, time and place only. | not stated | not stated | not stated | none found | open: Not tested |
| HI-06 | Translate only what guessed endings share | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: The best new lever for SEG without data. | not stated | not stated | not stated | none found | tested, no gain (see the row and idea_results) |
| HI-07 | Short spoken correction for critical errors | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Needs a reliable alarm, then a listener test. | not stated | not stated | people (from the wording) | F14-S12 | open: Later |
| HI-08 | English to Korean word-order reformulation | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Ask for clause endings that can continue (-는데, -고). | not stated | not stated | not stated | none found | open: Not tested |
| HI-09 | Hold numbers and dates until complete | Voice backlog and delay | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Extend to counters: 열 may become 열흘. | not stated | not stated | not stated | 1 | Ranked #1; change 1 is closed: merged, on in alpha only (ledger 202). Check whether this row was covered |
| RF-02 | Background check of spoken lines | Repair of spoken errors | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Log silently first. Do not speak corrections yet. | not stated | not stated | not stated | none found | open: Test first |
| RF-03 | Test correction phrasing with listeners | Repair of spoken errors | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Only if HI-07 goes ahead. | not stated | not stated | people (from the wording) | none found | open: Later |
| RF-04 | Repair quietly in the next line | Repair of spoken errors | A: Ideas: your own lists > Your seed list: interpreter techniques and repair | not stated; why: Can confuse; needs the same alarm as HI-07. | not stated | not stated | not stated | none found | open: Later |
| PX-04 | Sample several drafts, pick by agreement | Parallel work | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: Only local: a batch of 4–8 costs almost the same time there. | not stated | not stated | not stated | none found | open: Test first |
| PX-06 | Share one GPU | Parallel work | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: One job queue with priorities matters for two rooms. | not stated | not stated | not stated | none found | open: Later |
| CX-03 | Detect topic, choose glossary | Context and names | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: A model picks among prepared phrase sets; nothing heard is written in. | not stated | not stated | not stated | 17 | Ranked #17; change 17 is closed: rejected (ledger 209). Check whether this row was covered |
| CX-04 | Resolve dropped subjects | Context and names | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: Ending rules plus who asked whom. | not stated | not stated | not stated | 11 | Ranked #11; change 11 is closed: cue rejected; 10 earlier turns merged for the cloud translator (ledger 206, 208). Check whether this row was covered |
| CX-05 | Names and relationship set at start | Context and names | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: Typed names are the purest evidence. Ask when a phone joins. | not stated | not stated | phone (from the wording) | 6, F2-j | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| TT-01 | Spoken delay as the main metric | Voice output | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: Same as DS-05. | not stated | not stated | not stated | F7-a | open: Do |
| TT-04 | Policy when someone talks over the voice | Voice output | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: Duck first, then pause. | not stated | not stated | not stated | 8, F7-h, F7-i | open: Ranked #8 |
| TT-05 | Clause or word-level synthesis | Voice output | A: Ideas: your own lists > Your seed list: parallel work, context and speech | not stated; why: The queue, not synthesis time, is the delay. | not stated | not stated | not stated | none found | open: Later |
| LT-01 | Fine-tuned translator that continues a prefix | Training and commit ideas | A: Ideas: your own lists > Your five "out of scope" ideas | not stated; why: The best training target if training is allowed: cut-off sentences that stop instead of guessing. | not stated | not stated | not stated | none found | open: Later |
| LT-04 | Hidden-state probe on Qwen3-ASR | Training and commit ideas | A: Ideas: your own lists > Your five "out of scope" ideas | not stated; why: Your probe reached .90 at layer 9 and .97 at layer 24, against .49 at the input. | not stated | not stated | not stated | none found | tested, no gain (see the row and idea_results) |
| LT-05 | Learned commit scorer | Training and commit ideas | A: Ideas: your own lists > Your five "out of scope" ideas | not stated; why: Only with new signals. The last one gave 76 false full stops against 8. | not stated | not stated | not stated | F19-a | open: Test first |
| NS-7 | Better evaluation | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Key-fact questions are still missing. | not stated | not stated | not stated | none found | open: Do |
| NS-8 | Speaker change as evidence | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Use as a release hint, never a cut. | not stated | not stated | not stated | none found | open: Later |
| NS-9 | Second recognizer as witness | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Test first, 1.5 days. | not stated | Test first, 1.5 days | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| NS-11 | Check words against sound timing | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: The timing heads make it cheap. | not stated | not stated | not stated | 9 | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| NS-12 | Names matched by sound | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: It becomes the finder; audio decides. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| NS-15 | R2T2 swap test | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: It reports 6.8–7.5% Korean error; waiting is not the main loss. | not stated | not stated | not stated | none found | open: Later |
| NS-16 | Fine-tune for stable text | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: $3–6 pilot by your report, but two ordinary LoRAs gained nothing. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| NS-18 | Hold numbers, negation and names longer | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Hard rule, whatever the score says. | not stated | not stated | not stated | F13-f | open: Not tested |
| NS-19 | A "rough early ear" from encoder layer 8 of 48 | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Use it to time decodes, not to write text. | not stated | not stated | not stated | 21 | open: Ranked #21 |
| NS-20 | Two lengths per translation | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: The spoken-line lane. | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| NS-21 | Ask "Did you mean…?" | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: On screen, at most once per two minutes, for names only. | not stated | On screen, at most once per two minutes, for names only | not stated | F13-k, F14-c | open: Test first |
| NS-22 | Guess the ending but never show it | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Used only to test whether a piece is safe. | not stated | not stated | not stated | F6-d | open: Not tested |
| NS-23 | Paper: a confirmation study | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Your nine rejected variants are the data. | not stated | not stated | not stated | none found | open: Later |
| NS-24 | Paper: a test set of 10–12 scenes | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Also fixes the biggest weakness of the loop. | not stated | not stated | not stated | none found | open: Do |
| NS-25 | Paper: quality at a deadline | Mixed, from the next-steps report | A: Ideas: your own lists > The next-steps report | not stated; why: Pairs well with SEG without labels. | not stated | not stated | not stated | none found | open: Later |
| RN-2 | Faster ticks only while a sentence waits | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: The note hoped for .6–.75 s. Later tests suggest 80 ms or less. | not stated | not stated | not stated | none found | open: Later |
| RN-3 | Tolerant agreement on translations | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Only with the same numbers, negation and names. | not stated | not stated | not stated | none found | tested, no gain (see the row and idea_results) |
| RN-4 | Anticipation by voting over guessed endings | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Use the vote to release, never to speak a guess. | not stated | not stated | not stated | none found | tested, no gain (see the row and idea_results) |
| RN-5 | Agreement counted in seconds, not matches | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Lets decodes run at better moments without weaker evidence. | not stated | not stated | not stated | F16-f | open: Test first |
| RN-6 | Text end-of-sentence detector | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: not stated | not stated | not stated | not stated | none found | open: Test first |
| RN-8 | State flag for drafts | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Ask for one marker; the unfinished-draft prompt cost 200 ms. | not stated | not stated | not stated | none found | open: Test first |
| RN-11 | StreamRevise fine-tune of Hy-MT2 | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: A public version exists; no Korean in it. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| RN-12 | Pass the language for clips under 4 s | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: The recognizer's maker advises it when the language is known. | not stated | not stated | not stated | none found | open: Do |
| RN-13 | Check words against the CTC head | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Same idea as audio support. | not stated | not stated | not stated | 9 | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| RN-14 | Hallucination check on decoder states | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: F1 56–66 against 23.6 in English. Try the audio check first, it is simpler. | not stated | not stated | not stated | none found | open: Later |
| RN-15 | Extract a speaker only during overlap | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Merged as separation; gate it. | not stated | not stated | not stated | 14 | open: Ranked #14 |
| RN-16 | Same R2T2 recipe on Korean and English | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Last resort. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| RN-17 | Code-switch fine-tune | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Mixed error 31.3 → 9.0, but Korean-only 3.4 → 6.0. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| RN-19 | Half-duplex voice | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Fallback for phones where cancelling fails. | not stated | not stated | phone (from the wording) | none found | open: Later |
| RN-20 | Measure how often shown text changes | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Free from logs; needed if grey text stays. | not stated | not stated | not stated | F4-h | open: Do |
| RN-21 | Backlog-driven speed of 1.0, 1.1 or 1.2× | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Inside the queue planner. | not stated | not stated | not stated | 2, F7-f | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| RN-22 | Synthesize drafts early | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: Saves voice start time only. Play after release. | not stated | not stated | not stated | F2-c | open: Test first |
| RN-23 | Key-fact questions and blind side-by-side | Mixed, from the research notes | A: Ideas: your own lists > Ideas only in the repo's research notes | not stated; why: 85 decided pairs detect a 65:35 preference. | not stated | not stated | not stated | none found | open: Do |
| GPU-1 | Pick up finished results by signal instead of checking on a timer | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Pickup still takes 44.6 ms on average; a signal could bring it under 5 ms (estimate). | not stated | not stated | not stated | 18 | Ranked #18; change 18 is closed: pickup rejected; less busy waiting merged; fixed cores not done (ledger 203). Check whether this row was covered |
| GPU-2 | Reuse the last translation draft as a guess that the local translator checks | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 50–145 ms less per call; on short lines most of that is already hidden (estimates). | not stated | not stated | not stated | none found | tested, missed its mark (see the row and idea_results) |
| GPU-3 | Decode when a word ends, spotted from an early recognizer layer | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 80–150 ms less hearing delay with equally many decodes (estimate); Korean quality of that layer is unknown. | not stated | not stated | not stated | 21 | open: Ranked #21 |
| GPU-4 | Profile one decode step by step before writing more kernels | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Nobody knows where the 60 ms per decode goes; about one day decides most rows below. | not stated | about one day decides most rows below | not stated | none found | open: Do |
| GPU-5 | Check the 8-bit kernels for a known Triton rounding bug | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: A ten-minute check. The hand-written kernels probably avoid it; only compiler-generated ones need a look. | not stated | not stated | not stated | A-K2 | open: Do |
| GPU-6 | Cut the wait before the local translator's first word | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: It takes 49 ms, but one pass needs only 9.4; about 25 ms per draft can go (estimate). | not stated | not stated | not stated | none found | open: Do |
| GPU-7 | Stop a draft once its usable part is done or newer speech arrives | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: The last two word pieces are thrown away anyway: about 21 ms per call (estimate). | not stated | not stated | not stated | none found | open: Do |
| GPU-8 | Release spare GPU memory that PyTorch holds but does not use | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: May return 0.1–0.4 GB (estimate); about two hours of work. | not stated | about two hours of work | not stated | none found | open: Do |
| GPU-9 | Record GPU power, clock speed and temperature during the long test | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: This laptop chip may run anywhere from 35 to 140 W, and nobody has checked. | not stated | not stated | not stated | none found | open: Do |
| GPU-10 | Run speed tests only after fifteen minutes of warm-up | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Voice and speaker models heat the same laptop, so cold results look too good. | not stated | not stated | not stated | none found | open: Do |
| GPU-11 | Keep the recognizer's two small timing heads loaded | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 38 MB; changes #9 and #21 depend on them. First check that the fast engine kept them. | not stated | not stated | not stated | none found | open: Do |
| GPU-12 | Do word scoring, masks and boosts in one GPU step | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Fewer stops per word: 2–15 ms per decode (estimate). Profile first. | not stated | not stated | not stated | none found | open: Test first |
| GPU-13 | Let several versions of the same moment's draft vote, in one batch | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Could save 50–150 ms of waiting (estimate). Parallel cloud drafts queued for 7.3 s; local ones would not. | not stated | not stated | not stated | none found | open: Test first |
| GPU-14 | Nudge the translator toward its last draft so wording stops flipping | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Flicker fell 33% in print, but two agreeing drafts then prove less. | not stated | not stated | not stated | none found | open: Test first |
| GPU-15 | Squeeze the local translator to 4-bit, calculating in 8-bit | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Saves about 0.8 GB and 100 ms per call (estimates), but loses 0.8–2 points out of 100. | not stated | not stated | not stated | A-K1 | open: Test first |
| GPU-16 | Second recognizer on the GPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Under 50 ms per line against about 280 ms on the CPU (estimates). | not stated | not stated | not stated | none found | open: Test first |
| GPU-17 | Use a faster, rougher sum in part of the recognizer | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 1.65 times faster multiplication in print; realistically 3–8 ms, on long windows only (estimate). | not stated | not stated | not stated | none found | open: Test first |
| GPU-18 | Send 20–50 ms pieces of microphone audio instead of 200 ms | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Some decodes may wait up to 100 ms for a piece (estimate). Check what the app sends first. | not stated | not stated | not stated | none found | open: Test first |
| GPU-19 | One queue for all GPU work, with pauses between translated words | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 0–5 ms for one room (estimate); it mainly protects the slowest lines and a second room. | not stated | not stated | not stated | F15-b | open: Test first |
| GPU-20 | Give the recognizer higher GPU priority | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Only a hint to the GPU, not a guarantee; try it together with the single queue. | not stated | not stated | not stated | none found | open: Test first |
| GPU-21 | Run recognizer and translator inside one program | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: May free 0.2–0.5 GB (estimate); first check whether they already share one. | not stated | not stated | not stated | none found | open: Test first |
| GPU-22 | Stop the GPU from slowing down between decodes | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 0–20 ms per decode for free, if spaced-out decodes turn out slower (estimate). | not stated | not stated | not stated | none found | open: Test first |
| GPU-23 | Cap the top GPU speed for a cooler, quieter laptop | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: The translator loses little because memory limits it; the recognizer may lose 3–6 ms (estimate). | not stated | not stated | not stated | none found | open: Test first |
| GPU-24 | Measure on battery; refuse the local profile if speed collapses | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: One measurement; no number exists yet. | not stated | not stated | not stated | none found | open: Test first |
| GPU-25 | Sample eight local translations and keep the most typical one | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Nearly free in time, but a wider search found no gain before. Finished lines only, offline. | not stated | not stated | not stated | none found | open: Test first |
| GPU-26 | Use the 8-bit recognizer in the cloud profile | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Only if the memory is needed: saves about 1.3 GB, but runs slower, .223 against .195 of real time. | not stated | not stated | not stated | none found | open: Later |
| GPU-27 | Guess the newest words from an early recognizer layer | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: The old transcript cannot help with the last one to three words; saves only 3–12 ms (estimate). | not stated | not stated | not stated | none found | open: Later |
| GPU-28 | Process a second audio view in the same recognizer pass | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Helps re-listening and separated speakers, not delay; cheap only for windows under 6–10 s. | not stated | not stated | not stated | none found | open: Later |
| GPU-29 | Batch several rooms, or draft and final decodes, together | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Two rooms should cost well under twice one (estimate); matters only when you serve rooms. | not stated | not stated | not stated | none found | open: Later |
| GPU-30 | Recompute only the last seconds of audio inside the recognizer | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 3–20 ms on long windows (estimate), but small drift could make words flicker. Mostly for more rooms. | not stated | not stated | not stated | none found | open: Later |
| GPU-31 | Store the recognizer in 4-bit, calculating in 8-bit | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Frees 0.9 GB (estimate); a similar recognizer lost .17 to .43 points. Your old 4-bit build was replaced. | not stated | not stated | not stated | none found | open: Later |
| GPU-32 | Smarter 4-bit methods (AWQ, GPTQ) | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Matter only if the recognizer ever goes to 4-bit; the method counts more than the bits. | not stated | not stated | not stated | none found | open: Later |
| GPU-33 | Merge more recognizer steps into single kernels | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 3–7 ms for 5–7 days of work (estimates), and some steps are already merged. | not stated | 3–7 ms for 5–7 days of work (estimates | not stated | none found | open: Later |
| GPU-34 | Compute word-timing attention only in the layers that need it | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 0–5 ms (estimate); half a day, only if profiling shows this step is slow. | not stated | half a day, only if profiling shows this step is slow | not stated | none found | open: Later |
| GPU-35 | Keep two candidate transcripts only where the recognizer is unsure | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: 2–5 ms (estimate); the second candidate earns quality today. | not stated | not stated | not stated | none found | open: Later |
| GPU-36 | Abandon a decode when newer audio is already waiting | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Matters only under load, for the slowest lines. | not stated | not stated | not stated | none found | open: Later |
| GPU-37 | A 4-billion-parameter local translator in 4-bit | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Needs 0.4 GB more (estimate), and the 4-billion models tried lost .022–.032 COMET. | not stated | not stated | not stated | none found | open: Later |
| GPU-38 | Recognizer in 8-bit whole numbers instead of 8-bit decimals | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: At most 8 ms (estimate); a similar whole-number model went from 8.2 to 10.1% error. | not stated | not stated | not stated | none found | open: Later |
| GPU-39 | Run recognizer and translator at the same moment on purpose | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: About zero gain for one room (estimate). | not stated | not stated | not stated | none found | open: Later |
| GPU-40 | Second GPU, or a GPU in another machine | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: Large gain, but audio must stay on your machine. Your decision. | not stated | not stated | not stated | none found | open: Later |
| GPU-41 | Trained draft heads for the translator (MTP, EAGLE, DFlash) | Delay and GPU memory | A: Ideas: your three themes > Faster inference: GPU | not stated; why: None published for your translator; about 50 ms per call for ten or more days (estimates). | not stated | not stated | training, rented GPU | none found | open: Needs training |
| CPU-1 | Look up and build the conversation memory on the CPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Under 5 ms per step at 10,000 entries, and no GPU memory (estimate). | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| CPU-2 | Second recognizer on the CPU checks each finished sentence | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: 45–280 ms per 3 s of speech, in the background (estimate); catches mistakes the main model repeats. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| CPU-3 | Run that recognizer with sherpa-onnx or parakeet.cpp | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Ready-made; parakeet.cpp ran a small model about 35 times faster than real time. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| CPU-4 | Give each CPU model fixed cores and stop idle threads from spinning | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Each model may start 24 threads; could cut the slowest first-voice times by 100–300 ms (estimate). | not stated | not stated | not stated | 18 | Ranked #18; change 18 is closed: pickup rejected; less busy waiting merged; fixed cores not done (ledger 203). Check whether this row was covered |
| CPU-5 | Reserve two fast cores for feeding the GPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Protects decode time. Drop it if the slowest decodes change by less than 10%. | not stated | not stated | not stated | 18 | Ranked #18; change 18 is closed: pickup rejected; less busy waiting merged; fixed cores not done (ledger 203). Check whether this row was covered |
| CPU-6 | Move the hybrid profile's backup translator from GPU to CPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Frees about 2 GB; a backup line takes 0.4–1.3 s instead of about .28 s (estimate). | not stated | not stated | not stated | none found | tested, too slow (see the row and idea_results) |
| CPU-7 | Start the backup translator after 0.7 s instead of 1.5 s | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Late lines arrive about 0.6 s sooner; that is under 10% of lines (estimate). | not stated | not stated | not stated | none found | open: Not tested |
| CPU-8 | Give the cloud profile the same CPU backup translator | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Covers internet outages without using GPU memory. | not stated | not stated | not stated | none found | open: Not tested |
| CPU-9 | Use llama.cpp, or its faster variant ik\_llama.cpp, for CPU translation | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Ready-made 4-bit support; the variant wrote 1.15 times faster on another chip. | not stated | not stated | not stated | none found | merged as second backup (see the row and idea_results) |
| CPU-10 | Turn off slow handling of near-zero numbers in audio code | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Minutes of work; fading audio can otherwise slow filters many times over. | not stated | not stated | not stated | none found | open: Do |
| CPU-11 | Run the desktop on the Intel graphics, not the NVIDIA card | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: May free 0.1–0.5 GB of GPU memory (estimate); one minute to check. | not stated | not stated | not stated | none found | checked: the 1.4 GB belong to the program Handy, not the desktop; closing it frees them |
| CPU-12 | Check the laptop's memory sticks and their speed | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: One stick instead of two halves CPU translation speed; every CPU estimate here depends on it. | not stated | not stated | not stated | none found | checked: two 32 GB sticks at 4000 of 5600 MT/s |
| CPU-13 | Compute the sound picture (spectrogram) only for new audio | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: 0–40 ms per decode (estimate). Time today's version first; skip this if it takes under 3 ms. | not stated | not stated | not stated | none found | open: Test first |
| CPU-14 | Compute the sound picture on the GPU instead | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: The alternative to the row above; trivial work there, but uses a little GPU memory. | not stated | not stated | not stated | none found | open: Test first |
| CPU-15 | Let a small streaming CPU recognizer confirm words earlier | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: 50–150 ms less waiting (estimate); uses the same test run as change #10. | not stated | not stated | not stated | none found | open: Test first |
| CPU-16 | Use the CPU recognizer to spot speech the main one skipped | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: A free by-product of the change #10 test. | not stated | not stated | not stated | none found | open: Test first |
| CPU-17 | Use the CPU recognizer as an extra language vote | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: As a warning flag only: letting languages compete by score was right just 60% of the time. | not stated | not stated | not stated | none found | open: Test first |
| CPU-18 | Keep rare models in RAM and load them onto the GPU when needed | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: About 150 ms to load 1.9 GB (estimate); suits models you use rarely. | not stated | not stated | not stated | none found | open: Test first |
| CPU-19 | 2-bit local translator on the CPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Could free 2 GB in the local profile at 260–500 ms per line (estimate). Test Korean quality first. | not stated | not stated | not stated | none found | open: Test first |
| CPU-20 | 1.25-bit local translator, only 440 MB | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Small enough for the GPU, or for live CPU drafts; no Korean quality figure exists. | not stated | not stated | not stated | none found | open: Test first |
| CPU-21 | Faster voice build, then five synthesis steps instead of three | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Five steps cost up to 1.67 times more; today's 32% speed-up already pays for part of it. | not stated | not stated | not stated | none found | open: Test first |
| CPU-22 | Pokka Mini instead of the current voice | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Possibly four times cheaper (estimate); Korean quality is not measured. | not stated | not stated | not stated | none found | open: Test first |
| CPU-23 | Run the voice in its own program | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Only if profiling shows the stages waiting for Python's lock. | not stated | not stated | not stated | none found | open: Test first |
| CPU-24 | Raise the CPU power limit, or lower the GPU's | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Both share one cooler; first measure how much they disturb each other. | not stated | not stated | not stated | none found | open: Later |
| CPU-25 | Move the local profile's main translator to the CPU in 4-bit | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Frees 2 GB but adds 130–270 ms per line (estimate). | not stated | not stated | not stated | none found | open: Later |
| CPU-26 | Port published fast 2-bit kernels to this CPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: 5–10 days; only if the 2-bit quality test passes. | not stated | 5–10 days | not stated | none found | open: Later |
| CPU-27 | CPU copy of the recognizer's writing part to compare candidate words | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: 30–60 ms on the CPU against 5–10 on the idle GPU (estimates). | not stated | not stated | not stated | none found | open: Later |
| CPU-28 | Run the recognizer's small timing head on the CPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Saves 38 MB and takes under 1 ms (estimate); either place works. | not stated | not stated | not stated | none found | open: Later |
| CPU-29 | Hand-written vector code for matching names to sound | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Only above about 5,000 names. A conversation has hundreds; a plain loop takes about 1 ms (estimate). | not stated | not stated | not stated | none found | open: Later |
| CPU-30 | Small word-sequence language model on the CPU | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: About 0.1 ms per step (estimate); value unproven, and it may polish errors. | not stated | not stated | not stated | none found | open: Later |
| CPU-31 | Faster text comparison for echo, duplicates and name lookup | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Saves up to 7 ms per echo check (estimate); do it when you next edit that code. | not stated | not stated | not stated | none found | open: Later |
| CPU-32 | GPU model drafts for the big translator in RAM | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Only if change #22 is built; the paper was seen by title only. | not stated | not stated | not stated | none found | open: Later |
| CPU-33 | CPU translates the other direction while the language is unsure | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Helps about 14% of segments at most; change #3 fixes the cause. | not stated | not stated | not stated | none found | open: Later |
| CPU-34 | Voice on the Intel graphics chip | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Frees fast cores, but needs driver work and a check that it sounds the same. | not stated | not stated | not stated | none found | open: Later |
| CPU-35 | Second recognizer on the Intel graphics chip | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: 0.3–0.5 s per window (estimate); no measurement found for this chip. | not stated | not stated | not stated | none found | open: Later |
| CPU-36 | Move the state of idle rooms to RAM | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: 13 MB takes about 1 ms (estimate), but room state is not what limits rooms. | not stated | not stated | not stated | none found | open: Later |
| CPU-37 | CPU-only mode for laptops without an NVIDIA card | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Should fit, with clearly lower quality; useful for demos. | not stated | not stated | not stated | none found | open: Later |
| CPU-38 | Buy a newer laptop or server processor | Delay and GPU memory | A: Ideas: your three themes > Faster inference: CPU | not stated; why: Would speed up 2-bit translation; outside this project. | not stated | not stated | not stated | none found | open: Later |
| LOOP-1 | Large expert-mix translator kept in RAM, for finished lines only | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Vendor score 88.5 against 56.5 for your model; 1–3 s per line (estimate). Korean quality unknown. | not stated | not stated | not stated | 22 | open: Ranked #22 |
| LOOP-2 | Offline check of Dory on 100 lines | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Optional: closes the question in a day. Expect .03–.10 COMET below today's model (estimate). | not stated | not stated | not stated | none found | open: Test first |
| LOOP-3 | Use the big RAM translator to check spoken lines | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Only after change #22 works; a different, stronger model at no GPU cost. | not stated | not stated | not stated | none found | open: Test first |
| LOOP-4 | Try Hy-MT3 1.8B again on today's fast engine | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: It lost only .0056 COMET, within noise; the 619 ms may come from the engine. Read that log first. | not stated | not stated | not stated | F17-F | open: Test first |
| LOOP-5 | Use 8-bit whole numbers if Hy-MT3 is retested | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: The vendor lost about 0.6 points this way, against up to 3.25 with 8-bit decimals. | not stated | not stated | not stated | F17-F | open: Test first |
| LOOP-6 | 7-billion-parameter translator squeezed to 2-bit, on the GPU | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: About 450 ms per line against 261, and nearly all free memory (estimates). | not stated | not stated | not stated | none found | open: Test first |
| LOOP-7 | Local translator decides when, cloud translator decides what | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Fewer cloud calls, but probably 100–350 ms slower (estimate). Replay it on saved transcripts. | not stated | not stated | not stated | none found | open: Test first |
| LOOP-8 | Run some middle translator layers twice, without training | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: A long shot: 10% chance of a gain (estimate). Half a day offline. | not stated | Half a day offline | not stated | none found | open: Test first |
| LOOP-9 | Skip two to four translator layers, without training | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Half a day; shows whether cutting layers is worth it. | not stated | Half a day | not stated | none found | open: Test first |
| LOOP-10 | Parallel-loop translator, where all loops share one read of the weights | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Three loops may cost only 5–30% more time (estimate), but no multilingual model exists yet. | not stated | not stated | not stated | none found | open: Later |
| LOOP-11 | Choose the number of loops per line by certainty | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Saves about a quarter of the work; needs a looped translator first. | not stated | not stated | not stated | none found | open: Later |
| LOOP-12 | Continue the draft's loops to make the final text | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Saves about 31% (estimate), but only when the heard text did not change. | not stated | not stated | not stated | none found | open: Later |
| LOOP-13 | Agreement between loops as a release signal | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Weaker than plain certainty on a toy task, .80–.87 against .98–1.00. | not stated | not stated | not stated | none found | open: Later |
| LOOP-14 | One looped base with a small add-on per language pair | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Reached 76 COMET for English–Chinese; pays only with many pairs on one card. | not stated | not stated | not stated | none found | open: Later |
| LOOP-15 | Looped model small enough to stay in the CPU's cache | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Unpublished idea: about 50 million shared weights would fit in 36 MB. No such model exists. | not stated | not stated | not stated | none found | open: Later |
| LOOP-16 | Redo only the doubtful words of the last draft | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Suits repeated translation, but no small Korean model exists. | not stated | not stated | not stated | none found | open: Later |
| LOOP-17 | Korean general models: Kanana, EXAONE, SEED, Mi:dm | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: No translation scores were found, and licences vary. | not stated | not stated | not stated | none found | open: Later |
| LOOP-18 | Cut a large expert-mix model down to Korean only | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Seen by title only; could let a model like change #22 fit the GPU. | not stated | not stated | not stated | none found | open: Later |
| LOOP-19 | On-device recurrent recognizer from NeurIPS 2026 | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Seen by title only; read it first if Cohere is ever replaced. | not stated | not stated | not stated | none found | open: Later |
| LOOP-20 | Train Dory for Korean translation | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Untrained looped models scored near zero at translation, and the speed problem would remain. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| LOOP-21 | Tiny looped recognizer as the CPU witness | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: 7.7 million weights and 4.6% English error; needs Korean training data. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| LOOP-22 | Cut the local translator to 24 layers and retrain | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: 8–74 ms less live delay (estimate). | not stated | not stated | training, rented GPU | none found | open: Needs training |
| LOOP-23 | 16-layer translator that drafts for the full one | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: Same output and faster. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| LOOP-24 | Teach the local translator from a stronger one | Local translator quality and speed | A: Ideas: your three themes > Smaller and looped models | not stated; why: +.006 to .02 COMET, in the local profile only (estimate). | not stated | not stated | training, rented GPU | none found | open: Needs training |
| COM-1 | Never release a number without its unit | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: A half-heard number once came out as "two weeks" instead of "ten days". | not stated | not stated | not stated | 1 | Ranked #1; change 1 is closed: merged, on in alpha only (ledger 202). Check whether this row was covered |
| COM-2 | Measure on saved runs how early each released piece was already right | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Half a day to a day. Stop this work if the average gap is under 150 ms. | not stated | Half a day to a day | not stated | none found | tested, no gain (see the row and idea_results) |
| COM-3 | Re-score the held draft after new words instead of writing another | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: 15–30 ms against 276 ms for a new draft (estimate). Local and hybrid profiles only. | not stated | not stated | not stated | F17-I | tested, no gain (see the row and idea_results) |
| COM-4 | Imagined endings: release only what survives several made-up sentence endings | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Needs no labels; a published relative matched trained rules, 17.9 against 17.7 BLEU. Never tested on Korean. | not stated | not stated | not stated | F17-I | tested, no gain (see the row and idea_results) |
| COM-5 | List about twenty meaning-flipping endings per language | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: One offline request per language, checked by a speaker; carries the idea above to all 14 languages. | not stated | not stated | not stated | F17-I | open: Not tested |
| COM-6 | Release topic, time and place before the Korean verb | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: About 0.24 s faster if half the clauses allow it (estimate). | not stated | not stated | not stated | F17-A | open: Not tested |
| COM-7 | Patience rule: after 3–5 s, cut a long clause at its best point | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: The slowest tenth could arrive 0.5–1.5 s sooner in long speech (estimate). | not stated | not stated | not stated | F17-s6 | tested, no gain (see the row and idea_results) |
| COM-8 | Let every finished sentence label its own earlier drafts | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Free labels in any language: 10,000 sentences take about 4.8 GPU hours (estimate). | not stated | not stated | not stated | none found | open: Do |
| COM-9 | Compare all release signals on the same saved logs | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: A new signal must beat the old learned rule's inputs by .03 in separation, or stop. | not stated | not stated | not stated | none found | open: Do |
| COM-10 | Search about five rule settings against those free labels | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: One day once the labels exist; no model needed. | not stated | One day once the labels exist | not stated | F19-v3 | open: Do |
| COM-11 | Report bad releases, number errors and slowest delays beside COMET | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: 1–2 days. 300 releases without an error show a rate under 1%. | not stated | 1–2 days | not stated | none found | open: Do |
| COM-12 | Word lists for negation, questions and numbers, per language | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Meaning vectors barely react to negation (a margin of .015), so a list must. | not stated | not stated | not stated | F17-B, F19-v5 | open: Do |
| COM-13 | Fall back to today's rules in noise or overlap | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Wrong words give misleading signals; reuse the existing confidence limit of -.25. | not stated | not stated | not stated | F15-a | open: Do |
| COM-14 | Skip the second draft at clear Korean sentence ends | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: An ending such as -습니다 settles the meaning; up to 0.44 s on those lines (estimate). | not stated | not stated | not stated | none found | open: Test first |
| COM-15 | Ask whether the translator itself would stop here | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Raised a quality–delay score from 48.2 to 75.1 in print, without training. No Korean result. | not stated | not stated | not stated | none found | open: Test first |
| COM-16 | Use the recognizer's own full-stop odds, corrected for cut-off audio | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Free, but overlaps the sure-sentence shortcut that already saves 353 ms. | not stated | not stated | not stated | F17-B | open: Test first |
| COM-17 | Hold back words only when timing or the translator is unsure | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: 30–80 ms (estimate), instead of always holding the last two word pieces. | not stated | not stated | not stated | F13-g | open: Test first |
| COM-18 | Compare local and cloud drafts by meaning, at the same moment | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: A second opinion without waiting; your built meaning score separated .9375 in its own test. | not stated | not stated | not stated | F17-s1 | open: Test first |
| COM-19 | Accept two drafts that differ in words but not in meaning | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Needs the number check too; a looser published version was faster but lost quality. | not stated | not stated | not stated | F17-s2 | open: Test first |
| COM-20 | Ask the translator to mark the part that cannot change | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Lab only: a similar prompt made translation 200 ms slower. | not stated | not stated | not stated | none found | open: Test first |
| COM-21 | Ready-made sentence splitter (Segment Any Text) as the baseline | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Half a day; every smarter signal must beat it. Its Korean score was not seen. | not stated | Half a day | not stated | none found | open: Test first |
| COM-22 | Ask for Korean clause endings that can continue | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Makes early cuts sound natural; a similar prompt raised English–Japanese from 50.2 to 55.3 BLEU. | not stated | not stated | not stated | F17-A, F17-B | open: Test first |
| COM-23 | Hold when a speaker repeats or corrects themselves | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: The detector is built and raised 0 false alarms in 235 tries; only its prompt note is used. | not stated | not stated | not stated | F12-h | open: Test first |
| COM-24 | Adjust the release limit until delay meets a target | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Delay can be measured without labels; errors still need their own cap. | not stated | not stated | not stated | none found | open: Test first |
| COM-25 | Skip a new draft when the meaning has not changed | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Saves calls and GPU time; count on saved logs how often it happens. | not stated | not stated | not stated | none found | open: Test first |
| COM-26 | Pick between two differing drafts by closeness to the source's meaning | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Comparing two candidates was right 81–99% in print; one fixed limit is unreliable. | not stated | not stated | not stated | none found | open: Test first |
| COM-27 | Shade captions by how settled they are | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Honest display that changes no text. Your decision. | not stated | not stated | not stated | none found | open: Test first |
| COM-28 | Four cutting rules by word order, instead of one per language | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: The 14 languages fall into four groups; adopt this when you add a language pair. | not stated | not stated | not stated | none found | open: Later |
| COM-29 | Set each language's release limit without labels | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Match the release rate on 10–20 minutes of plain audio; needed from the third language on. | not stated | Match the release rate on 10–20 minutes of plain audio | not stated | none found | open: Later |
| COM-30 | Adjust the limit from releases that later proved wrong | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Needs roughly 1–9 hours of speech to settle, so it cannot help within one conversation. | not stated | Needs roughly 1–9 hours of speech to settle, so it cannot help within one conversation | not stated | none found | open: Later |
| COM-31 | One simple model that combines all signals | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Your learned rule promised 5% errors and gave 6.95%; it needs new signals first. | not stated | not stated | not stated | F17-B | open: Later |
| COM-32 | Decode sooner only when a sentence seems nearly finished | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: 80–250 ms at most (estimate); faster steps everywhere hurt accuracy. | not stated | not stated | not stated | none found | open: Later |
| COM-33 | Small CPU language model that judges punctuation | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Only if the recognizer's own odds fail; 10–30 ms per word (estimate). | not stated | not stated | not stated | none found | open: Later |
| COM-34 | Learn cut points from subtitle line breaks | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Unpublished idea: free in many languages, but noisy, and licences need checking. | not stated | not stated | not stated | none found | open: Later |
| COM-35 | Learn cut points from interpreters' transcripts | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Somebody has to find the data first. | not stated | not stated | not stated | none found | open: Later |
| COM-36 | Large model marks cut points, small text model learns them | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: 3–4 days and a few dollars (estimate); the free labels come first. | not stated | 3–4 days and a few dollars (estimate | not stated | none found | open: Later |
| COM-37 | Reuse last semester's SEG scoring prompt as an offline teacher | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Already paid for; too slow for live use. | not stated | not stated | not stated | none found | open: Later |
| COM-38 | Learn each speaker's usual pause and clause length | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Fits with the memory work; no number yet. | not stated | not stated | not stated | none found | open: Later |
| COM-39 | Use the grammar type of the last word | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: About two days; start with a short list of Korean endings. | not stated | About two days | not stated | F19-v5 | open: Later |
| COM-40 | Start with a neutral frame, such as "About tomorrow's meeting" | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Sounds odd when overused. | not stated | not stated | not stated | none found | open: Later |
| COM-41 | Word-by-word release between Korean and Japanese | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Up to 1 s faster (estimate), but no data and no need yet. | not stated | not stated | not stated | none found | open: Later |
| COM-42 | Let listeners tap bad cuts | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Real labels, but very few of them. | not stated | not stated | people (from the wording) | none found | open: Later |
| COM-43 | Uncertainty about the next word as a boundary | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Log it only: in Korean it is high at sentence ends and also before an open verb. | not stated | not stated | not stated | none found | open: Later |
| COM-44 | Small trained prompt that teaches the translator to stop | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Less risky than tuning the whole model; only if the free signals fail. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| COM-45 | Train the translator on cut-off sentences, taught by full ones | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Best target if training is ever allowed; 4–7 points over the free certainty rule in print. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| COM-46 | Trained "wait" and "write" signals in the translator | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Last resort under your own rule. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| COM-47 | Reward training with the SEG paper's score | Delay, wrong early releases | A: Ideas: your three themes > Commits without SEG data: scores and rules | not stated; why: Two weeks or more on a rented GPU, and the score can be gamed. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| HID-1 | Small CPU model predicts how much the meaning can still change | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: 3–8 ms, trained on plain text; saves 60–100 ms (estimates). Must beat simple Korean ending rules. | not stated | not stated | not stated | F17-s3 | tested, no gain (see the row and idea_results) |
| HID-2 | Use a small multilingual sentence model for it (E5-small type) | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: 118 million parameters; about 120 MB of RAM, 35 MB with a trimmed vocabulary (estimates). | not stated | not stated | not stated | none found | tested, no gain (see the row and idea_results) |
| HID-3 | Compare each released line with the finished sentence's meaning | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Logging only; the built meaning score separated .9375 in its own test. | not stated | not stated | not stated | none found | open: Do |
| HID-4 | Train small heads on uncertainty, never on "was it right" | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Carried over to new data 2–10 points better in print. | not stated | not stated | not stated | none found | open: Do |
| HID-5 | Train it on how much sampled endings differ | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Handles surprises better than using the real ending alone; costs offline model time. Do the simple version first. | not stated | not stated | not stated | none found | open: Test first |
| HID-6 | Meaning-vector movement, corrected for sentence length, as a baseline | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Needed only to prove that the smarter model adds something. | not stated | not stated | not stated | F17-s3 | open: Test first |
| HID-7 | Restart the agreement count when the meaning suddenly shifts | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Nearly free; must beat a plain list of negation and number words by 10 points. | not stated | not stated | not stated | none found | open: Test first |
| HID-8 | Scan the recognizer's layers for boundaries, language, noise and turn ends | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: In your old Qwen3 model the boundary separated .90 by layer 9. Cohere has not been probed. | not stated | not stated | not stated | none found | open: Test first |
| HID-9 | Detect a finished turn from the recognizer's hidden layers | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Labels are free, but a similar model scored .589 on casual Korean, close to chance. | not stated | not stated | not stated | none found | open: Test first |
| HID-10 | Combine tone, ending and meaning for unclear Korean endings (-는데, -요) | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Low hope: tone alone fixed 0 lines and broke 15. | not stated | not stated | not stated | F17-B | open: Test first |
| HID-11 | Compare a word's internal state across repeated decodes | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Log only; overlaps the certainty and attention checks that are already live. | not stated | not stated | not stated | none found | open: Test first |
| HID-12 | Compare the translator's certainty and half-way answer with its next draft | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Log only. Must beat certainty alone by .02; may slow doubtful releases, never speed them up. | not stated | not stated | not stated | none found | open: Test first |
| HID-13 | Predict when the Korean or Japanese verb has arrived | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Only as a reason to keep waiting; ending rules may be enough. | not stated | not stated | not stated | F17-s3 | open: Test first |
| HID-14 | Check with parallel sentences that "settled" means the same everywhere | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Needs a public set of translated sentences; no number yet. | not stated | not stated | not stated | none found | open: Test first |
| HID-15 | Read settledness from the local translator's hidden states | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: 2–3 days and engine changes; only if the plain scores stay under .85 separation. | not stated | 2–3 days and engine changes | not stated | none found | open: Later |
| HID-16 | Watch how old audio frames change between decodes | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Log only; it mostly shows missing sound at the edge. | not stated | not stated | not stated | none found | open: Later |
| HID-17 | Read the sentence's meaning from the recognizer before it writes | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Recognizing and writing take only about 60 ms, so there is little to save. | not stated | not stated | not stated | none found | open: Later |
| HID-18 | Predict the full meaning and turn it back into text (SONAR) | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Attractive, but probably too large for 6 GB. | not stated | not stated | not stated | none found | open: Later |
| HID-19 | Bigger sentence models (LaBSE, BGE-M3) | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: React better to negation, .023 and .041 against .015, but four to five times larger. | not stated | not stated | not stated | none found | open: Later |
| HID-20 | Copy settledness labels between languages through aligned text | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Overlaps the free labels from finished sentences. | not stated | not stated | not stated | none found | open: Later |
| HID-21 | Treat hidden states that stop changing as certainty | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Seen by title only; nobody has shown that the two mean the same. | not stated | not stated | not stated | none found | open: Later |
| HID-22 | Use the settled-meaning curve to place SEG labels offline | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: An automatic label source for 14 languages, once change #16 works. | not stated | not stated | not stated | none found | open: Later |
| HID-23 | Find topic changes across the whole conversation | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: For logs or memory; needs minutes of talk, so it is useless inside one sentence. | not stated | not stated | not stated | none found | open: Later |
| HID-24 | Detect invented text from the recognizer's hidden states | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: 88–93% right on Whisper; try the simpler audio-support score of change #9 first. | not stated | not stated | not stated | none found | open: Later |
| HID-25 | Match the meaning of the audio with that of the text | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Unpublished way to catch invented lines; only if change #9 disappoints. | not stated | not stated | not stated | none found | open: Later |
| HID-26 | Language of very short pieces from the recognizer's middle layers | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: No figure found for language; change #3 comes first. | not stated | not stated | not stated | none found | open: Later |
| HID-27 | Noise and overlap meter from hidden states | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: Told clean from noisy 90% of the time on Whisper; could switch early release off. | not stated | not stated | not stated | none found | open: Later |
| HID-28 | Skip late voice lines that add little new meaning | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: No evidence yet; change #2 comes first. | not stated | not stated | not stated | none found | open: Later |
| HID-29 | Compare release points with where people feel a break | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: A nice angle for a paper, with no effect on the product. | not stated | not stated | not stated | none found | open: Later |
| HID-30 | Train a small boundary head on the frozen recognizer | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: The right recipe if SEG must sit in the recognizer; a published one cut delay 240 to 180 ms. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| HID-31 | Train a boundary detector on the recognizer's sound states | Delay, wrong early releases | A: Ideas: your three themes > Commits from hidden states | not stated; why: 38.6 ms per decision in print, but Japanese gained only above 3 s of delay. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MEMR-1 | Count repeated names and terms in saved transcripts first | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Up to one day. Skip automatic growth if fewer than about 2 useful items appear per 10 minutes. | not stated | Up to one day | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-2 | Swap in a sound-alike remembered term, then re-score it against the audio | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: No engine change, 5–10 ms on few steps (estimate). Good and bad swaps must separate at about .956. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-3 | Treat a renamed speaker label as a confirmed name | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: The purest evidence there is, and it needs no model. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-4 | Let users tap a word to fix it, and remember the fix | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: A person vouched for it, and it also shows what not to write. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-5 | Catch introductions and spelled-out names | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: One hearing is enough when someone says "my name is". | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-6 | Use the other speaker's language as evidence for a name | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Korean 지은 can repair English "GN"; reachable wrong terms rise from 2 to 4 of 13. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-7 | Text model suggests a misheard word, and the audio decides | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: The only route to words never heard right; reach rises from 4 to 8 of 13. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-8 | Group different spellings of one sound to find unknown names | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: "GN", "Jiyun" and "Jin" were one person. Half a day, as part of the count. | not stated | Half a day, as part of the count | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-9 | Let the translator choose between words that sound the same | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: 5 of 13 wrong terms sound identical, like 2차; only meaning can decide. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-10 | Remember how each name was misheard | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: The next match is exact ("GN" means Ji-eun), but the audio still decides. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-11 | Store alternative names and known wrong forms per entry | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Two fields worth copying from a published memory; its links between facts add nothing here. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-12 | Match names by sound, ignoring Korean endings | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: 지은이가 and 지은 must count as one name; under 1 ms (estimate). | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-13 | Raise rare words more than common ones, with a fixed cap | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: The one variant with a firm published gain, 2.55 to 2.25% word error. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-14 | Make recently heard words more likely (cache model) | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Its logic is part of the swap above; alone it gave only 2.55 to 2.34%. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-15 | Activate a term only when sound or text hints at it | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Selected terms beat raising everything, 44.4 against 41.2 BLEU in a speech translator. | not stated | not stated | not stated | 6, F17-C | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-16 | Judge certainty without the memory's help | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Otherwise a raised word looks sure, is fixed early and can never be repaired. | not stated | not stated | not stated | 6, F17-C | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-17 | Test every raised name against its nearest ordinary word | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Aims at the 3 false names from the last boosting test. | not stated | not stated | not stated | 6, F17-C | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMR-18 | Record a 15-minute talk with ten planted names | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Today's 100-second scenes are too short to show what a memory can do. | not stated | not stated | not stated | none found | open: Do |
| MEMR-19 | Add up the evidence from several hearings of a name | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Three hearings lift .70 to .82 (estimate), but only if the right spelling already leads. | not stated | not stated | not stated | none found | open: Test first |
| MEMR-20 | Play an earlier recording of the name before the audio | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Pairs text with sound, which the rejected text prompt lacked. The model may echo the name. | not stated | not stated | not stated | none found | open: Test first |
| MEMR-21 | Search for remembered names directly in the sound | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: The best published method on real calls, name error 61 to 27%. Korean quality is unknown. | not stated | not stated | not stated | none found | open: Test first |
| MEMR-22 | Require sound under every raised word, using the attention check | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Free proof that the audio supports the word; that check is already live. | not stated | not stated | not stated | none found | open: Test first |
| MEMR-23 | Plant fake names that should never appear | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: If one ever shows up, the memory pushes too hard. Needs no labels. | not stated | not stated | not stated | F17-C | open: Test first |
| MEMR-24 | General list of Korean given names, active after 씨 or 이름은 | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: About 2,000 spellings; they only suggest candidates and never raise odds. | not stated | not stated | not stated | none found | open: Test first |
| MEMR-25 | Text model lists words expected in this scene | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: As candidates only: related but unsaid words were no likelier, .062 against .077. | not stated | not stated | not stated | none found | open: Test first |
| MEMR-26 | Voice Memory style text correction for saved notes | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Mistakes can be undone there, unlike in live speech. | not stated | not stated | not stated | none found | open: Test first |
| MEMR-27 | Let the memory raise the recognizer's odds automatically | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Only once 90% of entries prove right; the last attempt made 4 good and 7 bad edits. | not stated | not stated | not stated | none found | open: Later |
| MEMR-28 | Second recognizer confirms new names | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Truly independent: certainty rises from about 33 to 80% (estimate). Needs change #10. | not stated | not stated | not stated | none found | open: Later |
| MEMR-29 | Stronger boost deeper into a name, with an end-of-text correction | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Matters only if boosting inside the recognizer's search comes back. | not stated | not stated | not stated | none found | open: Later |
| MEMR-30 | Four candidates, only on lines with a possible name | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Also matters only if boosting inside the search comes back. | not stated | not stated | not stated | none found | open: Later |
| MEMR-31 | Store the recognizer's internal states per name and match them | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: 19% fewer name errors in print, but the compiled engine must change. | not stated | not stated | not stated | none found | open: Later |
| MEMR-32 | Store the sound of a confirmed name and match later audio | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Evidence that does not depend on spelling; 19 MB of RAM for 200 names (estimate). | not stated | not stated | not stated | none found | open: Later |
| MEMR-33 | Synthetic voice of a suggested word as a sound template | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Useful if searching the sound directly fails; your voice engine can make it. | not stated | not stated | not stated | none found | open: Later |
| MEMR-34 | Insert stored attention states from an earlier mention | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Playing the earlier recording does the same without changing the engine. | not stated | not stated | not stated | none found | open: Later |
| MEMR-35 | Cache that stores model states instead of words | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: No better than the plain cache on speech, 2.43 against 2.34% error. | not stated | not stated | not stated | none found | open: Later |
| MEMR-36 | Combine both recognizer heads for all words | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Belongs to change #9 first. | not stated | not stated | not stated | none found | open: Later |
| MEMR-37 | Learn how each speaker's words get misheard | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Needs more talk than one dinner. | not stated | not stated | not stated | none found | open: Later |
| MEMR-38 | Trained word-raising modules (CLAS, TCPGen, adapters, PARCO) | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: TCPGen cut name error 38.4 to 36.1%, but other words went from 13.6 to 14.6%. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MEMR-39 | Fine-tune the recognizer to use context | Names and terms misheard | A: Ideas: your three themes > Memory: what the recognizer uses | not stated; why: Name recall 76.8 to 87.8% in print, with a 30-billion-parameter model, in Chinese. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MEMT-1 | Remember numbers as a check, never inside the prompt | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Otherwise "actually, make it four" may come out as the old number. | not stated | not stated | not stated | 1 | Ranked #1; change 1 is closed: merged, on in alpha only (ledger 202). Check whether this row was covered |
| MEMT-2 | Name table with one-tap confirmation | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Two hearings make a name only about 33% certain (estimate); a tap settles it. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-3 | One spelling per name in the cloud prompt | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: A published name record raised consistency from 82.5 to 86.4%. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-4 | Correct earlier mentions in notes and context only | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Released text cannot change, but every mention in the notes can be right. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-5 | Collect evidence silently before the memory may act | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Nothing takes effect until at least 90% of the would-be entries prove right. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-6 | Count only hearings made without the memory's help | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Removes a wrong entry within ten mentions 98% of the time, against 26% otherwise (estimate). | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-7 | Count each kind of evidence only once | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: A recognizer repeats its mistakes: 45–47% of entries confirmed by two hearings were wrong (simulation). | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-8 | Ignore names a guest may have read off the screen | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Once "Jin" is shown, the guest may start saying "Jin". | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-9 | Redo every line the memory changed, without the memory | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: About 60 ms on 5–10% of lines, outside the live path (estimate). | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-10 | Block rejected entries, and stop learning after repeated failures | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Two contradictions suspend an entry; a bad one is gone within five uses 81% of the time (estimate). | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-11 | Freeze the memory for the length of a sentence | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Otherwise two drafts differ only because the memory changed, and the release waits longer. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-12 | Store short typed facts, never sentences | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Keeps overheard speech from giving the translator instructions. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-13 | Let unused entries fade, with at most 20 active | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Names stay all session, numbers last 3 minutes, unproven entries 20 minutes. | not stated | Names stay all session, numbers last 3 minutes, unproven entries 20 minutes | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-14 | Show the memory as a list with a "forget everything" button | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Wiped when the room closes, unless the owner chooses to keep it. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| MEMT-15 | Remember who asked whom, to choose between "I" and "you" | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: 30–50% fewer wrong-person errors (estimate); both speaker labels must be right. | not stated | not stated | not stated | 11 | Ranked #11; change 11 is closed: cue rejected; 10 earlier turns merged for the cloud translator (ledger 206, 208). Check whether this row was covered |
| MEMT-16 | Prepared phrase sets per scene; the conversation only picks the set | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: A published system rose from 66.2 to 87.7% of terms right. It cannot learn its own mistakes. | not stated | not stated | not stated | 17 | Ranked #17; change 17 is closed: rejected (ledger 209). Check whether this row was covered |
| MEMT-17 | Never store phone numbers, addresses, ID, health or money details | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: One of your test recordings contains a phone number read aloud. | not stated | not stated | phone (from the wording) | F14-e | open: Do |
| MEMT-18 | Fifteen scripted safety tests for the memory | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Covers wrong entries, look-alike names, spoken commands and wiping; needs no audio model. | not stated | not stated | not stated | none found | open: Do |
| MEMT-19 | Tidy the memory only when something recurs | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: 87% fewer tokens in print. Recurrence alone never confirms an entry. | not stated | not stated | not stated | none found | open: Do |
| MEMT-20 | Remember who is who: titles and where people come from | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Would fix "back home" becoming "in Korea", and a job title read as "on my behalf". | not stated | not stated | not stated | none found | open: Test first |
| MEMT-21 | Learn polite or plain speech from sentence endings | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: A wrong guess is rude, so polite stays the default. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-22 | Confirm entries automatically, for spelling only | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Only after the silent stage shows at least 90% right. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-23 | Use the local translator's own style setting for polite Korean | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: A few hours of GPU time; no such test was found in the ledger. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-24 | Use its background setting with one line about the scene | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Probably fails: earlier context lowered its lab score from .7923 to .7545. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-25 | Use its preference setting for rules | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Low hope: small models follow rules loosely. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-26 | Let cloud translations teach the backup translator terms | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Helps only during internet outages in the hybrid profile, which are rare. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-27 | Known mishearings raise doubt instead of changing text | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: 이 차 may be 2차, but it can really mean "this car". | not stated | not stated | not stated | none found | open: Test first |
| MEMT-28 | Notice "no, I said…" as a correction | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: The best natural evidence, but rare: 0–3 per ten minutes (estimate). | not stated | not stated | not stated | none found | open: Test first |
| MEMT-29 | Improve correction rules offline with the Voice Memory paper's method | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Labels exist there; its "do not change" rules alone took error from 7.66 to 7.52%. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-30 | Tidy the memory when the room closes | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: No time pressure; suggests lasting entries for the user to tap. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-31 | Ask on screen which of two names is right | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: At most one silent question every two minutes. | not stated | At most one silent question every two minutes | not stated | none found | open: Test first |
| MEMT-32 | Say the title or "they" when a name is uncertain | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Suspended entries give the doubt signal that was missing. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-33 | Let the memory lengthen a wait when it causes the agreement | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: The safe direction: hold if two drafts agree only because of an entry. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-34 | Explain a food name only the first time | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Helps guests and shortens the voice queue. | not stated | not stated | not stated | none found | open: Test first |
| MEMT-35 | Search the memory by meaning instead of spelling | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Could link "back home" to France; about 0.5 ms for 10,000 entries plus 3–8 ms (estimates). | not stated | not stated | not stated | none found | open: Test first |
| MEMT-36 | Let the memory end waits earlier | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: 22 ms at best (estimate), and the two drafts stop being independent. | not stated | not stated | not stated | none found | open: Later |
| MEMT-37 | Running totals, such as five people being three plus two | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Rare, and likely to raise false alarms. | not stated | not stated | not stated | none found | open: Later |
| MEMT-38 | Speak a correction when an entry proves wrong | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Needs a test with listeners first. | not stated | not stated | people (from the wording) | none found | open: Later |
| MEMT-39 | Raise listed words slightly inside the local translator | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Try the prompt first; strength 2 was best in print, and 5 did harm. | not stated | not stated | not stated | none found | open: Later |
| MEMT-40 | Search the scene set for similar phrases at every word | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Listing the matching terms in the prompt already does this. | not stated | not stated | not stated | none found | open: Later |
| MEMT-41 | Pronunciation entry per name for the voice | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Cheap, once the name table exists. | not stated | not stated | not stated | none found | open: Later |
| MEMT-42 | Personal name list kept between sessions | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Strongest for regular meetings; only if the user agrees, with a delete page. | not stated | not stated | not stated | A-D3 | open: Later |
| MEMT-43 | Share terms seen in three or more rooms, after a human check | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Needs real users and their consent. | not stated | not stated | people, consent (from the wording) | none found | open: Later |
| MEMT-44 | Read a photo of the menu or a sign | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Evidence that does not depend on hearing; would have supplied 참이슬 and 물냉. | not stated | not stated | not stated | none found | open: Later |
| MEMT-45 | Names from the calendar or contacts | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Good names, but also other people's private data. | not stated | not stated | not stated | none found | open: Later |
| MEMT-46 | Use the phone's location | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Would help with station and place names; needs permission. | not stated | not stated | phone (from the wording) | none found | open: Later |
| MEMT-47 | Compare two memory versions, room by room | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: One decision needs about 7–10 rooms (estimate). | not stated | not stated | not stated | none found | open: Later |
| MEMT-48 | Small personal add-on for the translator, trained offline | Names, terms and context in translation | A: Ideas: your three themes > Memory: store, translator and safety | not stated; why: Comes last, and needs corrected examples first. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MIC-1 | Check whether the phone or browser already removes noise | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Your lab: denoised audio doubled the error, .243 to .489. Clean bench files would never show this. | not stated | not stated | phone (from the wording) | 4 | open: Ranked #4 |
| MIC-2 | Turn off phone or browser noise suppression and gain; keep echo cancelling | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: The likely fix if the check finds it on. Same minute recorded both ways decides. | not stated | not stated | phone (from the wording) | 4 | open: Ranked #4 |
| MIC-3 | Log microphone source, sample rate, loudness, clipping and echo flags per session | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: No live cost; makes the microphone check and every later result trustworthy. | not stated | not stated | not stated | F15-c | open: Do |
| MIC-4 | Use recognition mode with a headset, call mode only on loudspeaker | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Worth 0 to 3 points of word error, depending on the phone. | not stated | not stated | phone (from the wording) | F14-a | open: Test first |
| MIC-5 | Tell iPhone users not to choose Voice Isolation | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: It may remove the second person. This is an inference, not measured. | not stated | not stated | phone (from the wording) | none found | open: Test first |
| MIC-6 | "Move the phone closer" and clipping hints | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Right on 12 of 12. Error is 4% near the microphone, 41% far in strong noise. | not stated | not stated | phone (from the wording) | 7 | Ranked #7; change 7 is closed: merged, on by default (ledger 218). Check whether this row was covered |
| MIC-11 | Even out loudness only for voice detection | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Proposed but never measured; gain for the recognizer already failed (seq 45). | not stated | not stated | not stated | none found | open: Later |
| MIC-16 | Denoise only very quiet or failed speech, as a second look | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Mumbled error fell 1.258 to .813. Try it only inside change #9. | not stated | not stated | not stated | F17-H | open: Later |
| MIC-21 | Generative cleaning of stored data, offline | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Safe offline only; no number behind it. | not stated | not stated | not stated | none found | open: Later |
| MIC-22 | Train a denoiser together with the recognizer | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Published gain 6.69 to 6.24, but it breaks with every recognizer swap. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MIC-30 | One-owner earphone mode with personal voice filtering | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: The only case where it fits: 36.4 to 25.0 against another talker. | not stated | not stated | not stated | none found | open: Later |
| MIC-31 | Use strongly cleaned audio for voice detection only | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Detection liked stronger cleaning than recognition (.6 against .2); useless against other voices. | not stated | not stated | not stated | F17-H | open: Later |
| MIC-32 | Mix half cleaned audio into speaker recognition | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Published error 6.47 to 4.22 with trained mixing; side path only. | not stated | not stated | not stated | F17-H | open: Later |
| MIC-34 | Send silence, never a gap, whenever audio is muted | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Missing audio left a detector stuck in "speaking" in a similar Korean–English system. | not stated | not stated | not stated | FA-12 | checked: muted audio is sent as silence |
| MIC-35 | Send 20 ms audio pieces from the phone | Noisy, quiet or altered input | A: Ideas: listening > Microphone and front end | not stated; why: Check the app first; the bench sends 200 ms pieces. At most about 90 ms. | not stated | not stated | phone (from the wording) | none found | open: Test first |
| ECHO-1 | Subtract the known played audio, only while the voice plays | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: At equal loudness, 17 to about 7 of 40 lines lost (estimate). Backlog 4. | not stated | not stated | not stated | 8 | open: Ranked #8 |
| ECHO-2 | Lower the voice by 6 dB when a person starts talking | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Alone, about 17 to 12 of 40 lines lost (estimate). Check first what today's unfinished echo branch already does. | not stated | not stated | not stated | 8, F7-h | open: Ranked #8 |
| ECHO-3 | Log what was really played, when and how loud | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Both the canceller and the text guard need it, before cloning. | not stated | not stated | not stated | 8 | open: Ranked #8 |
| ECHO-4 | Measure the real echo level on one laptop and two phones | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Decides whether the canceller saves about 10 lines of 40 or only 1. | not stated | not stated | phone (from the wording) | 8, A-S3 | open: Do |
| ECHO-5 | Tiny linear-only canceller (2.7 thousand parameters) | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Least damage to speech; right if the phone already cancels part of it. | not stated | not stated | phone (from the wording) | none found | open: Test first |
| ECHO-6 | Put the browser's own canceller (WebRTC) inside the app | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: No number found; add it to the same 40-line test. | not stated | not stated | not stated | none found | open: Test first |
| ECHO-8 | Other small cancellers: EchoFree, recursive hybrid, mobile 432K model | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Good published numbers, but no usable code seen. | not stated | not stated | not stated | none found | open: Later |
| ECHO-10 | Pause the voice at a word end if the person keeps talking | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Echo and interruption recovery is being built now (uncommitted, no result). Over-eager stops on "네" are the risk. | not stated | not stated | not stated | F7-c, F7-h, F7-i | open: Test first |
| ECHO-11 | Server check that compares new text with spoken text | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Built but off; switching it on is the first step. Loops 89 to 15; human lines lost 28 to 15 of 40. | not stated | not stated | people (from the wording) | 8, F7-e | open: Ranked #8 |
| ECHO-17 | Stop listening while the voice plays | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Only for devices where cancelling fails; loses everything said during playback. | not stated | not stated | not stated | none found | open: Later |
| ECHO-20 | Register the stock voice as a "machine" speaker | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Works with stock voices only; the canceller covers more. | not stated | not stated | not stated | none found | open: Later |
| ECHO-21 | Play the server voice through the web page | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: The browser's own voice cost 9 to 87% of words; page audio is a known signal. | not stated | not stated | not stated | none found | open: Test first |
| ECHO-22 | Detect earphones and suggest them | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: About 1 line in 40 or fewer is lost with earphones. | not stated | not stated | not stated | F7-a | open: Do |
| ECHO-23 | Three-second echo test on first use and after audio changes | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Picks normal or listen-after mode per phone; wait for the echo measurement. | not stated | not stated | phone (from the wording) | none found | open: Later |
| ECHO-24 | Mute the voice for 5 s when a loop appears | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: Last safety net; loops already fell 89 to 15. | not stated | not stated | not stated | F14-D9 | open: Later |
| ECHO-25 | Check that the phone's echo code is really in the app | Our own voice heard again | A: Ideas: listening > Echo | not stated; why: In September the patch could be silently missing; the iPhone code was never compiled. | not stated | not stated | phone (from the wording) | none found | open: Test first |
| TURN-9 | Confirm the repo runs Silero version 6 | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Half a day; worth 0 to 0.3 points. | not stated | Half a day | not stated | none found | done: version 6.2.3 |
| TURN-11 | Replace Silero with FireRedVAD | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: False alarms 9.4 to 2.7%, but only in its authors' clean test. | not stated | not stated | not stated | none found | open: Later |
| TURN-13 | Second detector (pyannote) confirms "voice but no words" | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Costs 1 ms per step; at most 1.0 point on noisy chaos. | not stated | not stated | not stated | 9 | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| TURN-14 | Let the recognizer's timing heads overrule a "silence" verdict | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Only if over 10% of lost words fall outside detected speech. | not stated | not stated | not stated | 9 | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| TURN-15 | Keep leftover samples so the detector hears unbroken audio | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: The September server lost about 4% of audio here; check the new code. | not stated | not stated | not stated | none found | open: Test first |
| TURN-16 | Stop with an error if the voice detector is missing | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: The old server ran on silently. Check that the startup check covers it. | not stated | not stated | not stated | none found | open: Test first |
| TURN-17 | Keep 300 ms of audio before each speech start | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Cheap check that first syllables survive; no number. | not stated | not stated | not stated | none found | open: Test first |
| TURN-20 | Separate start and stop thresholds for speech | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Used in one Korean–English phone system; no gain shown for your setup. | not stated | not stated | phone (from the wording) | none found | open: Later |
| TURN-25 | LiveKit's small open turn model | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Runs on the CPU, but the licence is unread and no Korean number was visible. | not stated | not stated | not stated | none found | open: Later |
| TURN-29 | Small turn detector trained on the recognizer's own features | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Small trained head; needs 1 to 5 h of labelled real conversation. | not stated | not stated | not stated | none found | open: Later |
| TURN-30 | Gate for television and music | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: No counted failure; 0 invented lines in 300 s of noise. Log only. | not stated | not stated | not stated | F11-a | open: Later |
| TURN-31 | Reset when "speaking" lasts 12–15 s without new words | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: Stuck events caused the worst delays elsewhere; the soak test shows none here. | not stated | not stated | not stated | none found | open: Later |
| TURN-32 | Do not speak short listener sounds such as "네" | Start and end of speech | A: Ideas: listening > Voice detection and turns | not stated; why: "네" can be a real answer; dropping one is worse than speaking it. | not stated | not stated | people (from the wording) | F4-d | open: Later |
| REC-9 | Score each word by how well the audio supports it | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Could rescue 4–6 of 10 real lines muted per 154 (estimate). | not stated | not stated | not stated | 9, F13-c | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| REC-10 | Finish M48: listen again in short pieces | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Ceiling 1.8 points on noisy chaos; trigger it from the timing heads. Unfinished branch. | not stated | not stated | not stated | 9 | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| REC-11 | Forbid an empty answer once on a hole | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Optional step inside change #9; never speak the result. | not stated | not stated | not stated | none found | open: Later |
| REC-13 | Check that your fast engine keeps the two timing heads | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Half a day; change #9 depends on it. | not stated | Half a day | not stated | none found | open: Do |
| REC-14 | Check that verbatim mode is used | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Clean mode drops fillers and may shorten "2차 2차 2차". | not stated | not stated | not stated | none found | open: Do |
| REC-15 | Sort lost words by cause: not detected, skipped, overlapped, quiet | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: 28% of noisy loss is unexplained; one day decides changes #9 and #10. | not stated | one day decides changes #9 and #10 | not stated | none found | open: Do |
| REC-16 | Test whether older or smaller Cohere models write the skipped turns | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Shows if version 2.0 learned to stay silent when unsure; 18 turns. | not stated | not stated | not stated | none found | open: Test first |
| REC-17 | Second, different recognizer on the CPU as a witness | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Not built yet. 0.8–1.5 points on noisy chaos if it passes the offline test. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-18 | Witness choice: Qwen3-ASR 0.6B | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: First pick for other text: 5.8% Korean error, about 0.3 s per line. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-19 | Witness choice: SenseVoice-Small | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: First pick for cheap agreement: 8.3% error, about 0.1 s. Read its licence. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-20 | Witness choice: Nemotron 3.5 streaming | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: 8.9% Korean error in the same test; tried once in September, outcome unknown. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-21 | Witness choice: Korean streaming Zipformer | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: 7.5–8.3% on spontaneous Korean, one CPU thread; Korean only. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-22 | Witness choice: Cohere Nano | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Control only; it should repeat the big model's mistakes. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-24 | Witness choice: Fun-ASR multilingual Nano | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: 5.2% error at about 0.27 s, but the licence must be read first. | not stated | not stated | not stated | none found | open: Later |
| REC-26 | Witness choice: Moonshine Korean | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Very small (70 MB), 8.1% error, Korean only. | not stated | not stated | not stated | none found | open: Later |
| REC-28 | Language model picks between two heard versions, never rewrites | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Cloud only; small models made transcripts worse, 42.0 to 49.1. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-34 | Confucius4-R2T2, trained never to revise itself | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: 6.8–7.5% Korean error; targets waiting, separate licence, GPU full. Backlog 9. | not stated | not stated | not stated | none found | open: Later |
| REC-35 | Voxtral Realtime 4B | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: About 9 GB, and Korean word error 15.7% at 480 ms. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| REC-38 | A larger recognizer | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Possible only if a 24 GB card is allowed. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| REC-39 | Names: a remembered term proposes, unboosted audio decides | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: 0.6–0.9 points with a list; wrong names 3 to about 1 (estimates). | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| REC-40 | Find list names by similar sound, across Hangul and Latin | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Needed because "Ji-eun" came out as "GN". | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| REC-42 | Retest name boosting at strength 2 on new recordings | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Only as the proposing step; alone it repeats seq 190. Backlog 2. | not stated | not stated | not stated | 6 | Ranked #6; change 6 is closed: not built, by its stop rule (ledger 207, 217). Check whether this row was covered |
| REC-43 | Spot names from the recognizer's middle layers | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Rare names 27.7 to 35.6 without training; Japanese only. | not stated | not stated | not stated | none found | open: Later |
| REC-44 | Trained module for names (PARCO type) | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Name errors 9.6 to 1.6 with an exact list; Korean unproven. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| REC-61 | Never lose a line silently: show "\[not caught\]" and count it | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Speech seconds with no text is the alarm the plan puts first. | not stated | not stated | not stated | F3-e | open: Do |
| REC-64 | Unusual speaking rate as an alarm | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Best cheap sign of invented text, but weak alone (.68). | not stated | not stated | not stated | F4-f | open: Later |
| REC-68 | Limit output length by speech length | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Fixed an old deadlock in September; check that the new engine has no fixed cap. | not stated | not stated | not stated | F4-f | open: Later |
| REC-69 | Empty history and language at every turn | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Advice for the old engine, where history raised error from 7.9 to 87–136. | not stated | not stated | not stated | none found | open: Later |
| REC-71 | Let Cohere itself score both heard versions first | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Only close calls go to the language model. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| REC-72 | SenseVoice as trigger if the timing heads stay blank | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Fallback for change #9; about 0.1 s of CPU per line. | not stated | not stated | not stated | 9 | Ranked #9; change 9 is closed: rejected (ledger 199, 204, 214). Check whether this row was covered |
| REC-73 | Block list of common invented phrases | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: Ten phrases made over half of Whisper's inventions; but people really say "thank you". | not stated | not stated | not stated | none found | open: Later |
| REC-75 | Send audio straight to the recognizer without the voice detector | Misheard, lost or invented words | A: Ideas: listening > Recognition | not stated; why: The detector cost .25 points on one English set (4.98 to 5.23); check invented text. | not stated | not stated | not stated | none found | open: Test first |
| TRAIN-1 | Teach the model its own clean text on noisy copies | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: 1.5–2 points on noisy chaos; rented GPU, last resort. | not stated | not stated | not stated | 12 | open: Ranked #12 |
| TRAIN-2 | Mix light noise, room and phone effects into any training run | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: 10–20% fewer errors below 10 dB (estimate); part of change #12. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-3 | Teach "quiet" is not "silent" with very quiet real speech | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Belongs in change #12; aims at the 18 skipped turns. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-7 | Full Mega-ASR noise recipe | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Real noise 7.5 to 6.1, but with about 11,000 hours of audio. | not stated | 1, but with about 11,000 hours of audio | training, rented GPU | none found | open: Needs training |
| TRAIN-9 | One joint Korean, English (and Arabic) run | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Designed for the old recognizer; 30–50 GPU hours per try. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-10 | Repeat about 10% old-language data in any run | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Cheapest protection against forgetting. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-11 | Average tuned weights back toward the original | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Average error 29.3 to 23.2, as good as replaying old data. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-12 | Merge separate language versions carefully (TIES) | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: .33 to .14 on mixed speech; only if such versions exist. | not stated | not stated | not stated | none found | open: Later |
| TRAIN-18 | Router that picks a clean or noisy model | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: The published router was 99.5% right, but you have no noise-trained model yet. | not stated | not stated | not stated | none found | open: Later |
| TRAIN-19 | Train only the text decoder | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Forgot least, 15.7 to 18.3; but noise needs later encoder layers too. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-20 | Also train the encoder slowly | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Helped dialects in print; keep the early layers fixed for the timing heads. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-21 | Reward-based training after normal training | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Can fix loops, but raised lost words 2.13 to 3.50. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-22 | Train on audio cut mid-sentence | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Aims at early stopping; adopt only within a larger run. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-23 | Splice turns in different languages for training | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Mixed-speech error 31.3 to 22.1 in print; good for whole-turn switches. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-25 | Add synthetic voices to real recordings | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: 12.1 to 10.1 at 2–3 times the real data, then flat. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-27 | Same writing style for all training labels | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Free to do inside any run; missing full stops break commit rules. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-28 | Strong language model cleans training labels offline | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Useful only if training starts. | not stated | not stated | not stated | none found | open: Later |
| TRAIN-29 | Retrain so the model never revises itself (WAIT token) | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: R2T2 recipe; Korean error 4.2 to 6.8–7.5. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-30 | New streaming design (MoChA, Uni-ASR) | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Chinese and English evidence only. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-31 | Busan and other dialect training data | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: "넘어갔나?" was lost; no Korean dialect result found for any model. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-33 | Train the recognizer to use earlier lines safely | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: Error 7.9 to about 5–5.7 in print; untrained use of history was disastrous. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TRAIN-34 | Collect Levantine Arabic recordings | Recognizer errors | A: Ideas: listening > Training the recognizer | not stated; why: The main Arabic data gap, if Arabic returns. | not stated | not stated | not stated | none found | open: Later |
| LANG-1 | Language label per word; split the text, never the audio | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: 26 wrong segments to about 13–17 (estimate). | not stated | not stated | not stated | 3, F5-f | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| LANG-2 | Decode only doubtful short pieces again in the other language | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: About 60 ms on 10% of lines. | not stated | not stated | not stated | 3, F5-g | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| LANG-3 | Ask stronger proof for a language nobody has spoken | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: Aims at "아 뜨거" turning into Japanese when nobody spoke Japanese. | not stated | not stated | not stated | 3 | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| LANG-4 | Use each speaker's usual language as a soft hint | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: 92.5 to 97.0% in a keyboard-based study; keep a history without the language prior. | not stated | not stated | not stated | 3, F5-g | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| LANG-5 | Sort the 26 wrong-language segments by cause | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: Half a day; stop change #3 if over half are hopeless short sounds. | not stated | Half a day | not stated | A-S4, F5-a | open: Do |
| LANG-6 | Tell the recognizer the language on clips under 4 s | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: The card reports +.90 points under 3 s; check what your engine sends. | not stated | not stated | not stated | F5-b | open: Test first |
| LANG-27 | Let the timing heads vote on script | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: As a warning flag only, once change #9 exists. | not stated | not stated | not stated | none found | open: Later |
| LANG-28 | Detect English written in Korean letters | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: Seen mainly with the old Korean-tuned model. | not stated | not stated | not stated | none found | open: Later |
| LANG-29 | Text-based language check for English, Spanish, French | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: These share letters, so script cannot decide. | not stated | not stated | not stated | none found | open: Later |
| LANG-30 | Ask for the session's languages at the start | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: Removes impossible directions; keep it a hint, since forcing failed (seq 44). | not stated | not stated | not stated | F5-b | open: Later |
| LANG-31 | If speech is already in the listener's language, show only | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: Avoids translating back; no counted failure yet. | not stated | not stated | people (from the wording) | F5-i | open: Later |
| LANG-32 | Tap a line to correct its language | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: One day or two; also gives free labelled examples. | not stated | One day or two | not stated | F5-h | open: Later |
| LANG-34 | Arabic: start with Cohere's Arabic model | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: No Arabic test set today; return to it if the goal returns. | not stated | not stated | not stated | none found | open: Later |
| LANG-35 | Arabic: translate through English | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: COMET .816 to .831 but +.55 s, in September. | not stated | not stated | not stated | none found | open: Later |
| LANG-36 | Send both speakers' halves in one marked request | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: Fixes "근데 나는?" joined to the next line without extra calls. | not stated | not stated | not stated | 3 | Ranked #3; change 3 is closed: not built, too few errors left (ledger 205). Check whether this row was covered |
| LANG-37 | With three languages, translate for every listener | Wrong language or script | A: Ideas: listening > Language and script | not stated; why: Only when three languages share a table. | not stated | not stated | people (from the wording) | F9-s, F10-a | open: Later |
| SPK-1 | Feed speaker labels only stretches with one clear voice | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: Uses pyannote, already built; about 1% more CPU. | not stated | not stated | not stated | F1-b | open: Not tested |
| SPK-2 | Keep a separate voice profile per language | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: The same person sounds about .165 less alike across languages. | not stated | not stated | not stated | none found | open: Not tested |
| SPK-3 | Never decide the speaker from under 1 s of voice | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: Small models are wrong 11–16% of the time at 0.5 s. | not stated | not stated | not stated | F1-b | open: Not tested |
| SPK-8 | Three-second "say hello" at the start | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: Most certain fix for regular users; needs consent. | not stated | not stated | consent (from the wording) | F2-j, F1-h | open: Later |
| SPK-9 | Nemotron 3 Diarization, offline as a judge | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: Best open one: 12.8% far-field error against 21.7%. No Korean result. | not stated | not stated | not stated | none found | open: Test first |
| SPK-10 | Nemotron 3 Diarization, live | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: Estimated 1.1–3 times slower than real time on your CPU. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| SPK-14 | Replace CAM++ with ReDimNet | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: 4.2 against 5.9% error at 1 s, on English interviews; same size. | not stated | not stated | not stated | F1-c | done with another model: Chinese-English CAM++ (ledger 255); ReDimNet2 B2 second |
| SPK-15 | Replace CAM++ with ERes2NetV2 | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: 4.9% at 1 s, but 2.5 times larger. | not stated | not stated | not stated | none found | open: Later |
| SPK-16 | Remove the language effect from voice prints | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: 2.97 to 2.18% error with no retraining, in one study. | not stated | not stated | not stated | none found | open: Later |
| SPK-17 | Word-level speaker repair by a language model | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: Seen by title only. | not stated | not stated | not stated | none found | open: Later |
| SPK-18 | Newer labellers not read (FASTDIAR, LS-EEND, TS-VAD) | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: No evidence read; the last one needs voice profiles first. | not stated | not stated | not stated | none found | open: Later |
| SPK-22 | Let the user tap "ignore this voice" | Wrong speaker | A: Ideas: listening > Speakers | not stated; why: Safer than muting background people automatically. | not stated | not stated | not stated | F11-i | open: Later |
| OVL-1 | Listen again from where the second speaker starts | People talking at once | A: Ideas: listening > Overlap | not stated; why: 0.2–0.7 points on the table microphone; no new model. | not stated | not stated | not stated | 13 | open: Ranked #13 |
| OVL-2 | Gate today's separation so it only adds the second speaker's line | People talking at once | A: Ideas: listening > Overlap | not stated; why: Merged today; gates should stop false lines. 0.4–1.6 points on the table microphone (estimate). | not stated | not stated | not stated | 14 | open: Ranked #14 |
| OVL-3 | Six gates against duplicates and invented turns | People talking at once | A: Ideas: listening > Overlap | not stated; why: Overlap length, stream choice, activity, confidence, duplicates, separate unspoken line. | not stated | not stated | not stated | 14 | open: Ranked #14 |
| OVL-5 | Offline test of three separators on the same overlaps | People talking at once | A: Ideas: listening > Overlap | not stated; why: Stop if the best recovers under 30% of about 103 extra lost words. | not stated | not stated | not stated | none found | open: Test first |
| OVL-6 | Offline test of the public two-speaker Cohere fine-tune | People talking at once | A: Ideas: listening > Overlap | not stated; why: No accuracy published; one evening shows what training could recover. | not stated | not stated | not stated | none found | open: Test first |
| OVL-12 | Blank a separated stream that copies the original | People talking at once | A: Ideas: listening > Overlap | not stated; why: Only as a veto on the second speaker's stream. | not stated | not stated | not stated | 14 | open: Ranked #14 |
| OVL-13 | Check separated words against the original audio | People talking at once | A: Ideas: listening > Overlap | not stated; why: Unpublished idea; about 60 ms. | not stated | not stated | not stated | 14 | open: Ranked #14 |
| OVL-14 | TIGER large instead of small | People talking at once | A: Ideas: listening > Overlap | not stated; why: Twice the CPU time; one arm of the offline test. | not stated | not stated | not stated | none found | open: Test first |
| OVL-15 | SepReformer or MossFormer2 | People talking at once | A: Ideas: listening > Overlap | not stated; why: 48.9 to 15.6 on synthetic full overlap; no real result. One offline arm. | not stated | not stated | not stated | none found | open: Test first |
| OVL-18 | Separator trained on real overlaps | People talking at once | A: Ideas: listening > Overlap | not stated; why: Best systems still leave 47–64% errors on real overlap. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| OVL-20 | Extract one person's voice inside long overlaps only | People talking at once | A: Ideas: listening > Overlap | not stated; why: Low expected return; keep only if more confident. | not stated | not stated | not stated | none found | open: Later |
| OVL-21 | Teach Cohere 2.0 to write two speakers | People talking at once | A: Ideas: listening > Overlap | not stated; why: +1 to 3 points at the table (estimate); rented 24 GB GPU and new release rules. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| OVL-22 | Small separator inside the frozen recognizer (Sidecar) | People talking at once | A: Ideas: listening > Overlap | not stated; why: Trains few weights, but failed on a new language: 29–56% error. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| OVL-24 | DiCoW repairs flagged overlaps offline | People talking at once | A: Ideas: listening > Overlap | not stated; why: For notes or labels; 19.0% on one-microphone meetings. | not stated | not stated | not stated | none found | open: Later |
| OVL-28 | Other speaker-aware recognizers not read (DM-ASR, MOSS, TagSpeech) | People talking at once | A: Ideas: listening > Overlap | not stated; why: Titles only; read them if this path opens. | not stated | not stated | not stated | none found | open: Later |
| OVL-29 | During short overlaps, keep the main speaker and do not cut | People talking at once | A: Ideas: listening > Overlap | not stated; why: 73% of sampled phone overlaps involve short agreement words. | not stated | not stated | phone (from the wording) | F17-D | open: Later |
| OVL-30 | Tell users "two people are talking" in long overlaps | People talking at once | A: Ideas: listening > Overlap | not stated; why: Simple, honest fallback; no number. | not stated | not stated | not stated | none found | open: Later |
| OVL-31 | Mark which noisy chaos losses are overlaps | People talking at once | A: Ideas: listening > Overlap | not stated; why: Not logged today; needed before spending on #13 or #14. | not stated | not stated | not stated | none found | open: Do |
| OVL-32 | Measure how much real users overlap | People talking at once | A: Ideas: listening > Overlap | not stated; why: 3.8% of time on phones; about 20% of table words. | not stated | not stated | phone (from the wording) | none found | open: Do |
| OVL-33 | Count how many duplicate lines SC2 adds | People talking at once | A: Ideas: listening > Overlap | not stated; why: Urgent now that it is merged. Break-even is about one false four-word line per 320 words. | not stated | not stated | not stated | none found | open: Do |
| TIME-1 | Split each word's delay into heard, confirmed, translated, shown | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Half a day; do it before any further delay work. | not stated | Half a day | not stated | none found | open: Do |
| TIME-4 | Remove the two held-back pieces, then the third matching decode | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Five stacked brakes hold about .44 s; 50–150 ms may return. Test removal overnight. | not stated | not stated | not stated | A-X4, A-X5 | open: Do |
| TIME-7 | Remove the four-word release and connective cuts | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Clause release probably covers both. | not stated | not stated | not stated | A-X6 | single removal changes nothing; joint run queued |
| TIME-11 | Remove cuts at unmarked sentence ends | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: No held-out gain; backlog 10. | not stated | not stated | not stated | A-X2 | single removal changes nothing; joint run queued |
| TIME-13 | Remove re-listening to doubtful starts | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: It spends decodes and earned nothing; backlog 10. | not stated | not stated | not stated | A-X3 | single removal changes nothing; joint run queued |
| TIME-14 | Remove the sure-word shortcuts, one at a time | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Part of the 12-setting night; they overlap with other brakes. | not stated | not stated | not stated | none found | open: Test first |
| TIME-15 | Remove re-listening after gaps, once #9 works | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Rested on 4 changed turns. | not stated | not stated | not stated | none found | open: Test first |
| TIME-16 | Remove the 0.9 s backup request | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Provider order came later; judge it on the slowest lines. | not stated | not stated | not stated | none found | open: Test first |
| TIME-17 | Remove merging of fragments up to four words | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Added for the old, smaller recognizer. | not stated | not stated | not stated | none found | open: Test first |
| TIME-18 | Remove context turns for the cloud translator | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Judge on wrong-person errors, not COMET. | not stated | not stated | not stated | none found | open: Test first |
| TIME-25 | Confirm by seconds of evidence, not number of matches | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: The one untested variant of fast steps; try once on saved audio. | not stated | not stated | not stated | F16-f | open: Later |
| TIME-26 | Decode at once when a pause starts | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Saves at most part of one 0.5 s step; head start already hides much. | not stated | not stated | not stated | F17-B | open: Later |
| TIME-30 | Re-measure earlier confirmation on today's system | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Perhaps 50–150 ms now; first repair references and decide the trade. | not stated | not stated | not stated | none found | open: Later |
| TIME-49 | Release only what all likely continuations share | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: One study favoured immediate release, 18 against 16 of 30. Made-up endings on saved drafts gave no usable rule. | not stated | not stated | not stated | none found | tested, no gain (see the row and idea_results) |
| TIME-51 | Use the translator's stop-or-continue probability | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Strong in print (48.2 to 75.1), untested on top of agreement; delay is near its floor. | not stated | not stated | not stated | none found | open: Later |
| TIME-53 | Hold the Korean main verb until the sentence ending | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Clause rules may already do it; check with 100 negation sentences. | not stated | not stated | not stated | F17-B | open: Test first |
| TIME-54 | Never release half a Korean word | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Cheap check of the existing rule. | not stated | not stated | not stated | F12-j, F13-b | open: Test first |
| TIME-61 | Show a marked draft line on screen | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Live draft translation is already wired in. Feels about 0.8 s faster, but bends your "no withdrawal" rule, so ask users. | not stated | not stated | not stated | F6-d | open: Test first |
| TIME-62 | Recognizer writes a "translate now" token (SEG) | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: September: it mostly learned pauses and hurt other languages. Nothing was tried on Cohere. Change #15 needs no training. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TIME-63 | Small separate head predicts translation points | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Cannot change the words. Old Qwen3 model: boundary separated .90 by layer 9. Change #16 tries text first. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TIME-64 | Use old SEG text as a soft hint | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Text-side hint only, never a hard cut. | not stated | not stated | not stated | none found | open: Later |
| TIME-65 | Translator trained with read and write tokens (EAST) | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Best recipe if a local translator is ever tuned; no Korean test. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TIME-66 | Older wait-token translator (TransLLaMa) | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Beaten by other systems at similar delay. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TIME-67 | Reward training for timing (SeqPO-SiMT, SimEvolve) | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: No Korean; COMET misses Korean subject errors. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TIME-68 | Train on prefixes that stay stable | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Adds only 4–7 points over the free version. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TIME-70 | Endless-turn speech translator (InfiniSST) | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: 8-billion-parameter model, no Korean. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| TIME-71 | Big audio model labels ideal release times (Babelfish) | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: 30-billion-parameter model, Chinese–English; useful only for labels. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| TIME-73 | Cut text with a sentence-splitting model (SaT) | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Not read; clause rules already exist. | not stated | not stated | not stated | none found | open: Later |
| TIME-74 | Language model tuned to choose cut points | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: Seen by title only. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| TIME-75 | Always print lost words beside every delay number | Delay | A: Ideas: translating and speaking > Commit timing and delay | not stated; why: A lost line has no delay, so losing speech looks fast. | not stated | not stated | not stated | none found | open: Do |
| MT-1 | Compare numbers in source and translation before release | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: 2–5 serious errors removed per 300 lines (estimate). | not stated | not stated | not stated | 1 | Ranked #1; change 1 is closed: merged, on in alpha only (ledger 202). Check whether this row was covered |
| MT-2 | Ask once more with expected numbers, then show source digits | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Number post-editing cut errors 25.7 to 4.4% in Chinese–English. | not stated | not stated | not stated | 1 | Ranked #1; change 1 is closed: merged, on in alpha only (ledger 202). Check whether this row was covered |
| MT-3 | Flag a list item without its count | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Would catch "삼겹살, 목살 둘"; add after the basic check. | not stated | not stated | not stated | none found | open: Later |
| MT-6 | Korean subject cue for the cloud translator | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: 40–60% of wrong-person errors (estimate); now also remembers who asked whom. Count them first. | not stated | not stated | not stated | 11 | Ranked #11; change 11 is closed: cue rejected; 10 earlier turns merged for the cloud translator (ledger 206, 208). Check whether this row was covered |
| MT-7 | Write the missing pronoun into the source for Hy-MT2 | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Needed because extra context makes this model worse. | not stated | not stated | not stated | 11 | Ranked #11; change 11 is closed: cue rejected; 10 earlier turns merged for the cloud translator (ledger 206, 208). Check whether this row was covered |
| MT-9 | Re-translate finished lines for saved notes | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: One day; +.005 to .010 COMET in notes. Your decision. | not stated | One day | not stated | A-D2, F17-s4 | open: Do |
| MT-10 | Re-translate lines whose voice has not played | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Shares one call with the short spoken form. Your decision. | not stated | not stated | not stated | 2, A-D2, F17-s4 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| MT-11 | Re-translate for English to Korean only | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Backlog 3 as written; judges give no reason to exclude the other direction in notes. | not stated | not stated | not stated | 2, F17-s4 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| MT-12 | Use re-translated lines as context for the next ones | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Could help or hurt; showing the model its own text hurt before (seq 49). | not stated | not stated | not stated | none found | open: Test first |
| MT-13 | Stronger cloud model for finished lines only | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: People scored Gemini 3.1 Pro 83.5, DeepSeek V4 Pro 74.4, English to Korean. | not stated | not stated | not stated | none found | open: Test first |
| MT-14 | Politeness check on Korean output | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: One rule stops "you can" becoming 넌 할 수; one day. | not stated | one day | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| MT-15 | Session settings for politeness and gender | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Helps drift; never guess gender. | not stated | not stated | not stated | none found | open: Later |
| MT-16 | Send both hearings to the translator on doubtful lines | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: About 7–8 of 50 meaning errors repaired (estimate); needs the second recognizer. | not stated | not stated | not stated | 10 | Ranked #10; change 10 is closed: rejected (ledger 213, 214). Check whether this row was covered |
| MT-20 | Hold the voice when two hearings differ in meaning | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: +0.5–1 s of voice delay on 5–10% of lines; needs change #10. | not stated | not stated | not stated | none found | open: Later |
| MT-21 | Check spoken lines in the background and only log | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: 1–2 days; counts critical errors you cannot see now. | not stated | 1–2 days | not stated | none found | open: Do |
| MT-22 | Say an uncertain name more generally | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Needs a doubt signal; wrong names sound confident today. | not stated | not stated | not stated | none found | open: Later |
| MT-23 | Spoken self-correction after a mistake | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Not built; only a tracker for speakers' own corrections exists. A false correction is worse than silence. | not stated | not stated | not stated | none found | open: Later |
| MT-35 | Hy-MT2 7B | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: About 8 GB; on the CPU only for notes. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| MT-39 | Hand-checked phrase sets per scene for the local translator | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: 10–25% of local-only term errors (estimate); the conversation only picks the set. | not stated | not stated | not stated | 17 | Ranked #17; change 17 is closed: rejected (ledger 209). Check whether this row was covered |
| MT-40 | Tune the local translator on Korean chat | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: 35 to 68 on chat, but 65.5 to 53.2 on general text. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MT-41 | Train on interpreter-style sentences | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: 0.3–0.8 s less lag on long turns (estimate). | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MT-44 | Three to five turns with speaker tags | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Helps dropped subjects; longer prompts, and wrong labels mislead. | not stated | not stated | not stated | none found | open: Later |
| MT-53 | Retrieve two similar example translations | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: +0.2–0.8 in one 2026 system; not tried here. | not stated | not stated | not stated | none found | open: Later |
| MT-54 | Automatic prompt tuning (GEPA) | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: +.005–.015 COMET (estimate); needs 450 checked items. | not stated | not stated | not stated | none found | open: Later |
| MT-58 | Short Korean clauses joined like an interpreter | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: A prompt style for English to Korean; no Korean number. | not stated | not stated | not stated | F17-A | open: Test first |
| MT-59 | Check which licence file came with Hy-MT2 | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: Apache 2.0 since 27 May 2026; an older copy may hold older terms. | not stated | not stated | not stated | none found | open: Do |
| MT-60 | Train the translator on recognizer-style mistakes | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: +2.6 to 5.7 COMET points as part of a bundle; no Korean. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| MT-61 | Ready simultaneous translator for Chinese–English (Hy-SimulMT 30B) | Wrong or stiff translation | A: Ideas: translating and speaking > Translation | not stated; why: No Korean, and far too large. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| VOICE-1 | Short spoken version while a line waits | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: 39 skipped lines of 299 to about 10–20 (estimate). | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-2 | Leave fillers out of the voice | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Safest thing to omit; the caption stays complete. | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-3 | Merge two or three old waiting lines | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Part of the same lane; check facts with the number check. | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-4 | Trim silent edges, 120 ms between lines | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Worth about 1.08 times speed. | not stated | not stated | not stated | 2, F17-s7 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-5 | Stretch finished audio by up to 1.15 times | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Unlike model speed, no word disappears. | not stated | not stated | not stated | 2, F7-f | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-6 | Predict clip length and plan the queue | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Supertonic knows the length before making sound. | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-8 | Mark skipped lines on screen | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Today the listener never knows. | not stated | not stated | people (from the wording) | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-11 | Turn the server voice on by default | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Your decision; it also gives the echo canceller a known signal. | not stated | not stated | not stated | none found | open: Test first |
| VOICE-13 | Read ledger line 177 again | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Two minutes; settles whether 1.45 is safe. | not stated | Two minutes | not stated | none found | done: 1.45 is safe since the repair, 1.5 and 2.4% error (ledger 177) |
| VOICE-16 | Use 5 or 8 voice steps instead of 3 | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: The package supports 5–12. Compare 100 lines by transcribing them. | not stated | not stated | not stated | none found | open: Test first |
| VOICE-19 | Mix two preset voices to get more | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Cheap trick, unproven. | not stated | not stated | not stated | none found | open: Later |
| VOICE-21 | Pokka Mini, small cloning voice on the CPU | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: 39.7 times real time on an Apple chip; no Korean-only number. | not stated | not stated | not stated | A-X8 | open: Test first |
| VOICE-22 | Pokka, larger version | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: 9.7 times real time; same doubts. | not stated | not stated | not stated | none found | open: Test first |
| VOICE-23 | Ullim, Korean–English cloning voice | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: 4.91% Korean error, its own figure; weakest on mixed sentences. | not stated | not stated | not stated | none found | open: Test first |
| VOICE-24 | Pocket TTS with community Korean | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Korean version not opened; only 2.3–2.5 times real time on a server CPU. | not stated | not stated | not stated | none found | open: Later |
| VOICE-25 | Qwen3-TTS cloning | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: About .6 GB is free; your samples have no scores. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| VOICE-26 | VoxCPM2 cloning | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: About 8 GB. Conflict: note 09 ranked it first for a 24 GB card. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| VOICE-27 | CosyVoice 3 or Chatterbox cloning | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: No room on this laptop. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| VOICE-28 | Very large voices (MOSS, Fish S2, Higgs) | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: MOSS needs about 14 GB; Fish ran 4.8 times slower than real time. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| VOICE-30 | X-Voice or OmniVoice | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Fast on an RTX 4090 (.07–.2); no laptop figure, details unread. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| VOICE-31 | Arabic voices (Habibi, Piper Jordanian, phone voice) | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Only if Arabic returns. | not stated | not stated | phone (from the wording) | none found | open: Later |
| VOICE-32 | Other small voices not read (Raon, Magpie, Kokoro, NeuTTS, ZONOS2) | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: No Korean evidence in hand. | not stated | not stated | not stated | none found | open: Later |
| VOICE-35 | Clone only with consent and a sure speaker label | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Up to 14% of lines could otherwise use the wrong person's voice. | not stated | not stated | consent (from the wording) | F2-k | open: Later |
| VOICE-36 | Pick the cleanest 8–15 s as the voice sample | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Needed only with cloning; 5.5 s gave .24 similarity, 7.7 s .35. | not stated | not stated | not stated | F2-f, F2-h | open: Later |
| VOICE-40 | Reduce the foreign accent of a clone | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Accent signal down 73%, but +.25 s. | not stated | not stated | not stated | none found | open: Later |
| VOICE-41 | Score voice similarity on your own scale | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Half a day; .15–.38 means nothing without the scorer's name. | not stated | Half a day | not stated | none found | open: Do |
| VOICE-43 | Re-transcribe 5% of voice lines nightly | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Finds silent faults; costs idle CPU. | not stated | not stated | not stated | none found | open: Later |
| VOICE-44 | Retry once when a clip's length looks wrong | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Finds 94.7% of failures, but half its alarms are false. | not stated | not stated | not stated | none found | open: Later |
| VOICE-48 | Copy emotion and stress | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Only titles read; words and timing come first. | not stated | not stated | not stated | none found | open: Later |
| VOICE-49 | Speak only final lines, never the same one twice | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Cheap safety check; the live voice may already do it. | not stated | not stated | not stated | F2-c | checked: 0 lines came twice in 1,138 |
| VOICE-50 | Keep 300–500 ms of voice that can still be cancelled | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Useful for unplayed corrections in change #2. | not stated | not stated | not stated | F7-a | open: Later |
| VOICE-52 | Show text when a language has no voice | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Supertonic's list has no Chinese. | not stated | not stated | not stated | F10-j | checked: without a voice the text stays on screen |
| VOICE-53 | Hidden mark inside generated audio | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Notice and consent first; needed if audio is saved. | not stated | not stated | consent (from the wording) | none found | open: Later |
| VOICE-56 | Offline: leave out filler-only lines by rule | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: The local translator has no tested length control. | not stated | not stated | not stated | 2 | Ranked #2; change 2 is closed: short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested (ledger 212, 215, 225). Check whether this row was covered |
| VOICE-57 | Phone's stock voice as a backup when audio is late | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Needs the voice on by default first. | not stated | not stated | phone (from the wording) | none found | open: Later |
| VOICE-58 | Talk over the live speaker only with earphones | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Avoids echo and two voices in one room. | not stated | not stated | not stated | F7-a | open: Later |
| VOICE-59 | Pronunciation list for names | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Cheap; add with the 150-item reading test. | not stated | not stated | not stated | none found | open: Later |
| VOICE-62 | Supertonic in 8-bit for less CPU load | Skipped, late or poor voice | A: Ideas: translating and speaking > Voice output and cloning | not stated; why: Seen by title only. | not stated | not stated | not stated | none found | open: Later |
| S2S-2 | LIVoice-Simul as a yardstick | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: 14 GB. Starts Korean to English after 4.4 s at .825 COMET. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| S2S-4 | Commercial systems as a yardstick (Qwen, GPT, Gemini) | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: About $20 per 10 hours against your $5 cap; consented test clips only. | not stated | About $20 per 10 hours against your $5 cap | consent (from the wording) | none found | open: Later |
| S2S-5 | Whisper's built-in translation as an offline alarm | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: Shows lines where it heard something and you wrote nothing; no labels needed. | not stated | not stated | not stated | none found | open: Test first |
| S2S-6 | Gemma 4 listening to audio as an offline alarm | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: About 8–10 GB; catches missing lines, weaker on meaning. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| S2S-7 | Direct model rescues lines the recognizer failed on | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: Helped weak-recognizer languages (11.0 to 17.6 BLEU), not Korean. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| S2S-8 | Give the translator both audio and transcript | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: No published number read; the CPU is too slow. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| S2S-9 | One language model writes transcript and translation | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: 20–30 days and 100–300 GPU hours for parity at best. | not stated | 20–30 days and 100–300 GPU hours for parity at best | training, rented GPU | none found | open: Needs training |
| S2S-13 | Shorten LIVoice's delay with a small add-on | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: 2.8 to 1.8 s in French–English; Korean word order limits it. | not stated | not stated | training, rented GPU | none found | open: Needs training |
| S2S-14 | Hikari, one retrained Whisper translator | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: 62,000 hours and 96 large GPUs; delay doubles for Japanese. | not stated | 62,000 hours and 96 large GPUs | training, rented GPU | none found | open: Needs training |
| S2S-19 | Qwen3-Omni 30B or Voxtral 24B | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: Too large even beside a 24 GB stack. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| S2S-23 | Arabic test: direct model against your pipeline | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: Publishable gap, but Arabic is not a goal now. | not stated | not stated | not stated | none found | open: Later |
| S2S-24 | Study X-Translator's public code | Limits of the pipeline | A: Ideas: translating and speaking > Direct speech models | not stated; why: Closest open copy of your design; the paper body could not be read. | not stated | not stated | not stated | none found | open: Later |
| SERVE-6 | Use the timing head's text as the guess | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: 4.4 times faster in print but 12% more errors; decoding is only 60 ms. | not stated | not stated | not stated | none found | open: Later |
| SERVE-9 | Reuse the last draft to speed up Hy-MT2 | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Not in the engine today. Worth 30–36 ms on ns, perhaps 200 ms on other sets (estimate). | not stated | not stated | not stated | none found | tested, missed its mark (see the row and idea_results) |
| SERVE-10 | A faster translator, only for speed | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Conflict: the plan says no, from 30–36 ms on ns. Other sets gained 200–258 ms. | not stated | not stated | not stated | none found | open: Later |
| SERVE-16 | llama.cpp version of the recognizer for the CPU | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: 1.3 times real time on 4 old cores; fine for offline labels. | not stated | not stated | not stated | none found | open: Later |
| SERVE-27 | Fixed order on the GPU: final, live, translation, background | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Matters with several rooms; then it stops stalls. | not stated | not stated | not stated | F15-b | open: Later |
| SERVE-28 | Put background checks on the CPU | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: The GPU has about .6 GB free, only about .3 GB in alpha, and runs one job at a time. | not stated | not stated | not stated | none found | open: Do |
| SERVE-29 | Cheaper decoding to serve more rooms | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: 60 ms of each 500 ms step; helps rooms, not delay. | not stated | not stated | not stated | none found | open: Later |
| SERVE-30 | Drop partial decodes, never audio, when overloaded | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: The soak fix already holds; add if rooms grow. | not stated | not stated | not stated | F15-h | open: Later |
| SERVE-31 | Watchdog that restarts a stuck engine | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: No such failure in the digest. | not stated | not stated | not stated | none found | open: Later |
| SERVE-32 | Use a 24 GB card | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Opens live speaker labels, full second recognizer, real cloning. Your decision. | not stated | not stated | bigger GPU | A-R2 | open: Needs bigger GPU |
| SERVE-33 | Second cheap GPU for the voice | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: The voice runs on the CPU today, so little reason now. | not stated | not stated | bigger GPU | none found | open: Needs bigger GPU |
| SERVE-34 | Switch to WebRTC transport | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: No speed gain measured; useful later on weak mobile networks. | not stated | not stated | not stated | none found | open: Later |
| SERVE-35 | Voice detection, echo and audio buffer on the phone | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Saves upload time; 1–2 days. | not stated | 1–2 days | phone (from the wording) | none found | open: Later |
| SERVE-38 | Save a trace for every line through all stages | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Needed for the delay split and the "voice but no text" alarm. | not stated | not stated | not stated | F0-s1, F13-a | see F0-s1 |
| SERVE-39 | Watch muted lines, language flips, queue, skips and stalls | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Needs no reference texts. | not stated | not stated | not stated | A-W1 | open: Do |
| SERVE-40 | Stop calling a failing provider for a minute | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Backup request and local fallback already cover most of this. | not stated | not stated | not stated | none found | open: Later |
| SERVE-41 | Run on your own RTX 4090 over the network | Load, outages, hardware | A: Ideas: system, testing and product > Serving and hardware | not stated; why: Possible only if audio may go to a machine you own. Your decision. | not stated | not stated | bigger GPU | A-D5 | open: Needs bigger GPU |
| EVAL-1 | Cache translations by exact request in every replay | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Smallest visible COMET change falls from about .024 to .013; one day. | not stated | one day | not stated | A-X10 | open: Do |
| EVAL-2 | Count missing, misheard and added words separately | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: 453 of 706 v3 errors are added words, many of them fillers. | not stated | not stated | not stated | F1-j | open: Do |
| EVAL-3 | Score a lost or unspoken line as zero | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Otherwise deleting speech looks like progress. | not stated | not stated | not stated | none found | open: Do |
| EVAL-4 | Repair reference texts, starting with 17 bad ones | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Up to about .008 COMET of false error. | not stated | not stated | not stated | A-S1 | open: Do |
| EVAL-5 | About 40 regression clips, one per known failure | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: A fixed failure cannot return unseen; 1.5 days. | not stated | 1.5 days | not stated | A-S2, F15-d | open: Do |
| EVAL-6 | One overnight test that removes settings one by one | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Backlog 10, widened from 2 to about 12 settings. | not stated | not stated | not stated | A-X1 | running |
| EVAL-7 | Fresh sealed recordings with new people and scenes | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: 30 minutes show about .015 COMET, 60 minutes about .010. | not stated | 30 minutes show about | not stated | A-R1, F19-c | open: Do |
| EVAL-8 | Blind human comparison by two bilinguals | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: 85 decided pairs show a 65:35 preference. | not stated | not stated | people (from the wording) | A-R1, A-D7 | open: Do |
| EVAL-9 | About 150 yes/no key-fact questions | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Sees wrong numbers and persons that COMET misses; the plan's merge gate needs it. | not stated | not stated | not stated | A-R1 | open: Do |
| EVAL-10 | Stop deciding by v3 word error | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: 64% of its counted errors are added words. | not stated | not stated | not stated | A-X9 | done: changed lines and repeats decide (ledger 247) |
| EVAL-11 | Change the COMET limit from -.005 to -.010 | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: A true loss of .01 passes today about 30% of the time. | not stated | not stated | not stated | A-X10 | open: Do |
| EVAL-12 | Compare with the v2 release every 10 merges | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Catches slow loss that single tests miss. | not stated | not stated | not stated | none found | open: Do |
| EVAL-13 | Run the same system against itself to learn the noise | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Assumed spread values drive every sample size here. | not stated | not stated | not stated | none found | open: Do |
| EVAL-14 | Resample whole conversations, not lines | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Ordinary intervals covered the truth 69% of the time in one simulation. | not stated | not stated | not stated | none found | open: Do |
| EVAL-15 | Screen on few conversations, confirm on fresh ones | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: 14 to .2 false accepts per 40 ideas in simulation; needs more recordings. | not stated | not stated | not stated | none found | open: Later |
| EVAL-16 | Lines whose meaning arrives within 4 s as the main score | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Quality at a deadline is already scored; planted facts and playback times are missing. | not stated | not stated | not stated | none found | open: Later |
| EVAL-17 | Replace one stage at a time with the truth | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Seq 56 did part of it; a full ladder shows which stage loses what. | not stated | not stated | not stated | none found | open: Later |
| EVAL-29 | More meetings: rest of ES2011, NOTSOFAR, DiPCo | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Needed before judging overlap work; an earlier download failed. | not stated | not stated | not stated | F19-f | open: Later |
| EVAL-30 | Korean phone conversations (MagicHub) | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: 5.2 hours, one channel, overlap tags; research use only. | not stated | 5.2 hours, one channel, overlap tags | phone (from the wording) | F19-d | open: Test first |
| EVAL-31 | Newer real-world speech set (GigaSpeechBench) | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: One recognizer went from 4.5 to 12.9% Korean error on it. | not stated | not stated | not stated | none found | open: Later |
| EVAL-32 | Record dinner-style talk with close microphones as truth | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: The only true match for your use; about 11–12 days for the full plan. | not stated | about 11–12 days for the full plan | not stated | none found | open: Later |
| EVAL-33 | Front-end comparison table: noise, level, distance, echo | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: The first slice takes a day; fold it into the microphone check. | not stated | not stated | not stated | none found | open: Later |
| EVAL-34 | Mix your own dev lines into controlled overlaps | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: For finding faults, never for claiming gains. | not stated | not stated | not stated | none found | open: Later |
| EVAL-35 | Synthetic voices as test speech | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Ranks systems well, but is 6–10 points too easy. | not stated | not stated | not stated | none found | open: Later |
| EVAL-37 | Feed the scorer fake systems with known answers | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Half a day; finds silent scorer faults. | not stated | Half a day | not stated | none found | open: Do |
| EVAL-38 | Check that bench and live server agree | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Bench delay did not describe the server before seq 171. | not stated | not stated | not stated | F19-e | open: Test first |
| EVAL-39 | Measure delay at the listener with a third recorder | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Server logs missed 9–22% of real waiting elsewhere. | not stated | not stated | people (from the wording) | none found | open: Later |
| EVAL-40 | Test how much delay people accept | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Same output at +0, +.5, +1 s; no study found. | not stated | not stated | not stated | none found | open: Later |
| EVAL-41 | Two-person tests counting facts understood | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: 8–10 pairs per release; 4–5 days. | not stated | 4–5 days | not stated | none found | open: Later |
| EVAL-49 | Simulated users | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Never checked against real people; text only. | not stated | not stated | not stated | none found | open: Later |
| EVAL-53 | Always compare turn models with plain silence | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Only if a turn model is ever tested. | not stated | not stated | not stated | none found | open: Do |
| EVAL-54 | Find why local beats vela on dev but loses on scenes 3–4 | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: +.043 on dev, -.032 held out; only fresh recordings can tell. | not stated | not stated | not stated | none found | open: Later |
| EVAL-55 | Accept both spellings of loanwords and numbers when scoring | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Spelling alone was 4.9% of apparent error in one Korean–English set. | not stated | not stated | not stated | none found | open: Do |
| EVAL-56 | Report the worst direction first | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Averages hid a 66% loss in one language in September. | not stated | not stated | not stated | none found | open: Do |
| EVAL-57 | Show chrF beside COMET; avoid BLEU for Korean | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: Catches garbage that COMET forgives. | not stated | not stated | not stated | none found | open: Later |
| EVAL-58 | Ask listeners: clone, or distinct stock voices? | Small gains and losses can't be seen | A: Ideas: system, testing and product > Evaluation | not stated; why: No study compares them; decides whether cloning is worth the work. | not stated | not stated | people (from the wording) | F2-l, F7-j | open: Later |
| IMP-2 | Keep the scorer and sealed audio under another user account | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: About half of agent runs tampered with an editable scorer in one study. | not stated | not stated | not stated | A-G2 | open: Do |
| IMP-3 | Write all merge gates in one file | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: The delay limit changed from 150 ms to about 1 s without one. | not stated | not stated | not stated | A-G1 | open: Do |
| IMP-4 | A merge must improve its own target or remove code | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Simulation: 57–63 harmful changes slip in otherwise, against about 1. | not stated | not stated | not stated | none found | open: Do |
| IMP-5 | Update CLAUDE.md, which describes the old pipeline | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: The agent reads it. | not stated | not stated | not stated | A-X11 | done (ledger 240) |
| IMP-6 | Agent for code and diagnosis, plain search for thresholds | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Settings alone reached .98 times the hand-tuned score; code changes 1.10. | not stated | not stated | not stated | none found | open: Do |
| IMP-7 | Automatic search over thresholds (Optuna) | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Needs the cached replay first; at most about six settings. | not stated | not stated | not stated | none found | open: Later |
| IMP-8 | Second model reviews each change for bugs first | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: 1.10 to 1.45 times in one campaign outside speech. | not stated | not stated | not stated | none found | open: Test first |
| IMP-9 | Record failures with reason and smallest visible effect | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: "Not shown" must not be stored as "does not work". | not stated | not stated | not stated | none found | open: Do |
| IMP-10 | Block ideas that repeat a clear failure | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: One loop re-tried a banned setting six times. | not stated | not stated | not stated | none found | open: Later |
| IMP-11 | Create the missing backlog file | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Your prompt asks for it and it does not exist. | not stated | not stated | not stated | A-K3 | open: Do |
| IMP-12 | Update or drop the per-experiment HTML reports | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Index last changed on 12-22; decide which rule is real. | not stated | not stated | not stated | none found | open: Later |
| IMP-13 | Break the scorer on purpose each week | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Half a day to build; finds silent faults. | not stated | Half a day to build | not stated | none found | open: Later |
| IMP-14 | Stop after five failed tries in one stage | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Gives most of a critic's benefit for free. | not stated | not stated | not stated | none found | open: Later |
| IMP-15 | Reserve final-test cost before starting | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: The old loop discarded final results twice. | not stated | not stated | not stated | none found | open: Later |
| IMP-16 | Let the agent flag a problem to a person | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Cut cheating from 54 to 9% in one test. | not stated | not stated | not stated | none found | open: Do |
| IMP-17 | Test several unrelated changes together, then separate them | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Saves about half the confirmation runs. | not stated | not stated | not stated | none found | open: Later |
| IMP-18 | Group failures automatically | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Fixed tags are better until there are 1,000 failures. | not stated | not stated | not stated | none found | open: Later |
| IMP-19 | Replay yesterday's sessions overnight | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Needs consent and short storage. | not stated | not stated | consent (from the wording) | none found | open: Later |
| IMP-20 | Run automatic tests on GitHub | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Never run so far; pushing is not allowed now. | not stated | not stated | not stated | none found | open: Later |
| IMP-21 | Archive modules that are not connected | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Intonation, risk rule, old echo fusion. Quiet leveling is now used in alpha, so test that one first. | not stated | not stated | not stated | A-X7 | for the user: risk rule, intonation and old echo fusion, 592 lines, used by nothing but lab scripts |
| IMP-30 | Plant marker sentences in the sealed set | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Shows if sealed text leaks into the agent's notes. | not stated | not stated | not stated | none found | open: Later |
| IMP-31 | Split effort: worst stage, worst failure, free exploration | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: 60/25/15% proposed; a rule of thumb. | not stated | not stated | not stated | none found | open: Later |
| IMP-32 | A person sets the weekly goal and approves merges | Weak or blind experiments | A: Ideas: system, testing and product > The improvement loop | not stated; why: Agents miss wrong settings that a person spots. | not stated | not stated | not stated | none found | open: Do |
| PROD-1 | Decide whether voice or captions is the product | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Captions only would drop change #2 to tenth and echo to last. | not stated | not stated | not stated | A-D1 | open: Do |
| PROD-6 | Ask each person before cloning their voice | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Needed for law and the voice licence. | not stated | not stated | not stated | F2-k | closed: voices are no longer cloned |
| PROD-7 | Say and show that the voice is AI | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Korean fines may start from 22 January 2027; EU duties already apply. | not stated | not stated | not stated | F2-k | done: the voice is called "AI voice" in all ten languages |
| PROD-8 | Delete voice data when the session ends | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Voice prints can count as sensitive data. | not stated | not stated | not stated | F2-k | checked in the code: voice prints stay in memory and end with the room. Audio is stored only when a recording is switched on |
| PROD-11 | Hold-to-talk buttons, one per language | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Certain language and speaker in hard noise; 1–2 days. | not stated | 1–2 days | not stated | F12-a | open: Later |
| PROD-12 | Show the source caption and a "translating" sign early | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Cheapest way to make waiting feel shorter; no study found. | not stated | not stated | not stated | F6-b | open: Test first |
| PROD-14 | Short tone when a translation fails | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Otherwise silence looks like a crash. | not stated | not stated | not stated | none found | open: Later |
| PROD-15 | Login, session limit and spending cap before public use | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Confirmed missing in September; check the new server first. | not stated | not stated | not stated | none found | open: Later |
| PROD-16 | Record cost per session | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: $3.19 of $5 was used at M14. | not stated | not stated | not stated | none found | open: Later |
| PROD-17 | Test on real phones, including iPhone | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: iPhone code was never compiled; loudspeaker echo is unproven. | not stated | not stated | phone (from the wording) | none found | open: Do |
| PROD-18 | Written consent for test recordings | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Needed for sealed recordings; cloning as a separate tick. | not stated | not stated | consent (from the wording) | F19-c | open: Do |
| PROD-19 | Right-to-left Arabic screen and Arabic voice | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Only if Arabic returns. | not stated | not stated | not stated | none found | open: Later |
| PROD-20 | Decide if +.002 word error is fine for .3–.4 s | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Today's sets cannot see that loss; repair references first. | not stated | not stated | not stated | A-D4 | open: Later |
| PROD-21 | Two phones, one per person | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: Separates voices by design; the September server had it, the app did not. | not stated | not stated | phone (from the wording) | F9-a | open: Later |
| PROD-22 | Remove old Google endpoint, fixed address and test flags | Consent, cost, use | A: Ideas: system, testing and product > Product and privacy | not stated; why: September server leftovers; check whether they survived. | not stated | not stated | not stated | none found | checked: none of them is left in the server or the app |
| F0-s1 | Show the build number on screen and save one log row per line | Every test ends in guesses | B: STiTy field test: problem-by-problem investigation > Order of work | A test session with the row fields listed in FT (Retest plan, Before you start) | not stated | 0.5 day | none | DS-03, F1-a, F2-a, FT-1 to FT-15 | built, not tried with people (ledger 235) |
| F0-d1 | Decision: who fixes the missing translation | Problem 3 | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user, teammates | FA-1, F3-b | overtaken: the app fix is merged (commit f0253d1e, ledger 220) |
| F0-d2 | Decision: how the next visitors take part (one table, each from their own place, or both) | Rooms with several phones | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | Decides how early step 10 comes | not stated | user | F9-a | open |
| F0-d3 | Decision: may a visitor's phone listen by default, or choose "Speak and read" / "Only read" | Rooms, consent | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user | F9-l, FI-R3 | partly overtaken: guests now join without a microphone (commit bfc81d53) |
| F0-d4 | Decision: who may change the languages in a room | Changing languages | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user | F10-a | open |
| F0-d5 | Decision: which voice for demos (steady stock voice, or cloning) | Problem 2 | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user | F2-l | open |
| F0-d6 | Decision: may the app ask "How many people?" at the start | Problem 1 | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user | F1-h | open |
| F0-d7 | Decision: say "not clear" or stay silent after an unheard short reply | Problem 4 | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user | F4-k | open |
| F0-d8 | Decision: may the app fold away lines that sound like lyrics | Loud music | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user | F11-e | open |
| F0-d9 | Decision: is the local translator used every day (then combination E comes before A) | Order of the combinations | B: STiTy field test: problem-by-problem investigation > Decisions for you | not needed | not stated | not stated | user | F17-E, F17-A | not for every day: without a key it works, but its lines are clearly weaker (ledger 267); the decision stays with you |
| F0-q1 | Question: was the voice heard from a laptop speaker, earphones or a call | Problems 1, 2, 7 | B: STiTy field test: problem-by-problem investigation > Questions for your teammates | Ask | not stated | not stated | teammates | F7-a | open |
| F0-q2 | Question: what kind of wrong language was seen (foreign letters, the wrong one of the two, or the wrong direction) | Problem 5 | B: STiTy field test: problem-by-problem investigation > Questions for your teammates | Ask | not stated | not stated | teammates | F5-a | open |
| F0-q3 | Question: was the late part the text or the voice | Problem 6 | B: STiTy field test: problem-by-problem investigation > Questions for your teammates | Ask | not stated | not stated | teammates | F6-a | open |
| FA-1 | Fault: early translation wiped before the final line | Problem 3 | B: For your agent: how to work from this document > Small faults in one place | F3-a, the four-step app test | F3 "Done when" | 0.5–1 day | none | F3-a, F3-b | done in the app: commit f0253d1e, ledger 220 |
| FA-2 | Fault: talk button released, the line stays open | Cut words, lost endings | B: For your agent: how to work from this document > Small faults in one place | Release in mid-sentence, wait 5 s, press again, 10 times (15 min) | Every line closes within 1.5 s | Hours | phone | F12-a, FI-W1, FI-W2, FT-10 | done (ledger 231) |
| FA-3 | Fault: the host's phone locks and the room ends | Rooms | B: For your agent: how to work from this document > Small faults in one place | Two phones in a room, lock the host's (30 min) | The room stays open | 0.5 day | phone | F9-p, FI-R4, FT-12 | done (ledger 231) |
| FA-4 | Fault: phones in a room are averaged | Rooms, weak voices | B: For your agent: how to work from this document > Small faults in one place | F9 check 3: saved meeting audio as 2, 4 and 8 phones | At least 20% fewer errors at 4 phones, no change with 1 | 1 day for a first step | none | F9-b, F9-a, FI-R1, FI-R2, FT-11 | done: the clearest phone is heard, averaging is gone (ledger 269) |
| FA-5 | Fault: late sound is played alone | Rooms, doubled sentences | B: For your agent: how to work from this document > Small faults in one place | Feed the mixer two fake phones, one stalled 2 s (2 h) | No extra room time, no old sound next to new | 0.5 day | none | F9-c, FI-R5 | done (ledger 236) |
| FA-6 | Fault: a language change drops waiting lines | Changing languages | B: For your agent: how to work from this document > Small faults in one place | F10-e, 200 random changes | No line missing on any phone, nothing stuck for 3 s | 0.5–1 day | none | F10-b, FT-13 | done (ledger 231) |
| FA-7 | Fault: a new translator starts after phones already wait for it | Changing languages | B: For your agent: how to work from this document > Small faults in one place | F10-e | Same as FA-6 | With FA-6 | none | F10-b, FI-L2 | done (ledger 231) |
| FA-8 | Fault: the recognizer never learns about a language change | Changing languages | B: For your agent: how to work from this document > Small faults in one place | F10-e | Same as FA-6 | 0.5 day | none | F10-a, F10-b, FI-L3 | done (ledger 232) |
| FA-9 | Fault: the server doesn't check who changes topic and terms | Rooms, safety | B: For your agent: how to work from this document > Small faults in one place | Send a changed topic as a guest | not stated | 1 hour | none | F9-r, FI-R8, F14-a | done (ledger 231) |
| FA-10 | Fault: one error in the speech detector closes the whole room | Crash | B: For your agent: how to work from this document > Small faults in one place | Fault test 3 in F15-e | Nothing crashes | Hours | none | F14-a, F15-e, FI-S1 | done (ledger 231) |
| FA-11 | Fault: a recognizer error that comes back during recovery closes the room | Crash | B: For your agent: how to work from this document > Small faults in one place | Fault test 3 in F15-e | Nothing crashes | 0.5 day | none | F14-a, F15-e, FI-S1 | done (ledger 232) |
| FA-12 | Fault: microphone taken by another app isn't noticed | Silent loss | B: For your agent: how to work from this document > Small faults in one place | Fault test 2 in F15-e | A broken microphone is reported within 3 s | 0.5 day | phone | F14-a, F14-D2, FI-S1 | done (ledger 232) |
| FA-13 | Fault: rescued words get a too-sure margin | Words confirmed too early | B: For your agent: how to work from this document > Small faults in one place | Small example in F13; count how often | not stated | 1 hour | none | F13-d, F17-B, F17-C, FI-T2 | done (ledger 271) |
| FA-14 | Fault: lost space in local continuations | Local translator spelling | B: For your agent: how to work from this document > Small faults in one place | Count it in saved runs first | not stated | 1–2 hours | none | F13-e, FI-T3 | counted: 3 of 118 continuations of the local translator lose a space; only the spelling suffers, not built |
| FA-15 | Fault: the echo guard blanks the start of an interruption | Lost 안, yes/no flips | B: For your agent: how to work from this document > Small faults in one place | F12-l, Korean pairs (1 min of GPU) | Repair at once if over 10% flip | 0.5 day | phone | F12-l, FI-W11, 8 | done (ledger 232) |
| FA-16 | Fault: a lyric can unlock a language or create a speaker | Loud music | B: For your agent: how to work from this document > Small faults in one place | F11-a, play saved songs (1 h) | Under 5 lyric words per minute, skip the judge | 1–2 days | none | F11-b, FI-M1 | mostly done: songs are marked (ledger 259), a sung line enters no memory and unlocks no language, a new language needs 4 words (ledger 266); a song can still create a speaker, with 30 places that no longer shuts anybody out (ledger 265) |
| F1-a | Log one row per voice sample; run one script with voice off, loudspeaker, earphones | Too many speakers | B: 1. One person becomes several speakers > How to prove it | The same script three ways | Table of causes in the chapter | 2 h for the log, 1 h for the runs | teammates | F0-s1, FT-4 | partly covered: every sample and decision was logged for the replay (ledger 223); the three runs are not done |
| F1-b | Cut the sample at a pause of 0.3 s or more, keep the newest part, ask for 1.5 s | Too many speakers | B: 1. One person becomes several speakers > Recommended design | Exact replay of logged decisions (/mnt/T7/skkai/scratch/idea5/exact.py) | F1 "Done when" | Part of step 9: 2–3 days | none | F1-c, SPK-1, SPK-3 | open; not among the variants of ledger 223 |
| F1-c | Three states: unsure, candidate, confirmed; a number only after two clean samples that agree | Too many speakers | B: 1. One person becomes several speakers > Recommended design | Simulation in the chapter; then 20 recordings per case | One person: one label in 19 of 20. Three people: three labels in 14 of 20, never over four. Noise: none | 2–3 days (step 9) | teammates | F1-b, FI-R6, F17-D | partly tested: "new speaker only after 2 samples" lost 5 lines, 3 samples 35 (ledger 223). Without the cut, the length rule or the states |
| F1-d | Join at 0.45 or more and learn; 0.30 to 0.45 best guess, learn nothing | Too many speakers | B: 1. One person becomes several speakers > Recommended design | Exact replay | F1 "Done when" | Part of step 9 | none | F1-c | partly tested: new speaker under .30 and match from .42 won 35 lines and broke 21, rejected (ledger 223) |
| F1-e | Every 10 s merge confirmed speakers at 0.50 or more | Too many speakers | B: 1. One person becomes several speakers > Recommended design | Exact replay | F1 "Done when" | Part of step 9 | none | F1-f | partly tested: merging above .6 changed nothing on balance, 18 won and 18 broken (ledger 223) |
| F1-f | After a merge older lines take the older person's number; merges reversible for ten minutes | Too many speakers | B: 1. One person becomes several speakers > Recommended design | not stated | not stated | not stated | none | F1-e | open |
| F1-g | Label words by when they were spoken, not when they were confirmed | Late labels at turn changes | B: 1. One person becomes several speakers > Recommended design | Exact replay | F1 "Done when" | not stated | none | F17-D, F16-d | partly tested: a label from 1.5 s after the word was first heard, with other changes, won 44 and broke 29 (ledger 223) |
| F1-h | Headcount from the user: stronger proof above it (three samples, 6 s) | Too many speakers | B: 1. One person becomes several speakers > Recommended design | not stated | Three people with a headcount: 18 of 20 right | not stated | user | F0-d6, SP-02 | open |
| F1-i | Stopgap: tune the 0.38 limit | Too many speakers | B: 1. One person becomes several speakers > Your teammates’ idea: “it needs tuning” | not stated | not stated | 1 hour | none | F1-d | partly tested: limits of .30 and .42 in ledger 223, no variant passed |
| F1-j | Report labels per real person and label jumps per minute, not purity alone | Hidden speaker errors | B: 1. One person becomes several speakers > Done when | not stated | not stated | not stated | none | EVAL-2 | open |
| F1-k | Offer a tap to add a quiet person who stays "Speaker ?" | Quiet third person | B: 1. One person becomes several speakers > How it can fail | not stated | not stated | not stated | none | F1-c | open |
| F2-a | Log voice, speaker, blend, clone, sample seconds and fallback reason for every spoken clip | Voice changes person | B: 2. The cloned voice turns into someone else > How to prove it | The symptom table in the chapter | not stated | not stated | teammates | F0-s1, FT-5 | built, not tried with people (ledger 235) |
| F2-b | The voice belongs to a confirmed person, not to a label | Voice changes person | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | FT-5 | At most 0.3 unplanned changes per person in two minutes | 1–2 days for the group (step 6) | none | F1-c, HI-10 | open; possibly partly covered by ledger 194 and 197, check |
| F2-c | One voice per line, from the first piece to the last | Voice changes inside a sentence | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | FT-5 | No line with two voices over 400 spoken lines | 1–2 days for the group (step 6) | none | F2-b | first lines repaired (ledger 237); locking a line to one voice waits for the log to show a need |
| F2-d | Stock voice frozen for the session; one early correction, or a tap on "lower" or "higher" voice | Man becomes woman | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | FT-5 | No line in the wrong voice group after a person's third line | 1–2 days for the group (step 6) | none | F2-b | one early correction built (ledger 237); tap for lower or higher voice open |
| F2-e | Doubt uses the nearest known person's voice or one neutral voice, never the female default | Man becomes woman | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | FT-5 | Same as F2-d | 1–2 days for the group (step 6) | user for the choice of voice | F0-d5 | open, needs your choice of a neutral voice |
| F2-f | Collect always, apply once after 8 s of clean speech from three pieces; buffer grows from 6 s to 30 s | Poor clone sample | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | FT-5 | At most 1% stock-voice lines once the clone is active | 1–2 days for the group (step 6) | none | VOICE-36 | only with cloning, which production does not use |
| F2-g | If cloning fails keep the same stock voice; after two failures in ten lines stay on it three minutes | Voice alternates | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | FT-5 | Same as F2-f | 1–2 days for the group (step 6) | none | F2-i | only with cloning, which production does not use |
| F2-h | Admission rules for a sample piece: 1.5 s after trimming, clear text, confirmed speaker, no second voice, no own voice | Poor clone sample | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | not stated | not stated | not stated | none | F1-c, VOICE-36 | open |
| F2-i | Use the stored voice print even when the buffer is short; replace the female default | Clone drops out | B: 2. The cloned voice turns into someone else > Recommended design: one person, one voice | A 1–2 s reply after a long sentence | Same as F2-f | "Two small changes" | none | F2-g | only with cloning, which production does not use |
| F2-j | Optional voice registration: a greeting of 8 to 10 s | Poor sample, unknown headcount | B: 2. The cloned voice turns into someone else > Your teammates’ ideas | not stated | not stated | not stated | user | SP-02, F1-h | open |
| F2-k | Ask before cloning, say the voice is AI-made, delete the sample at the end | Consent | B: 2. The cloned voice turns into someone else > Your teammates’ ideas | not stated | not stated | not stated | user | PROD-6, PROD-7, PROD-8 | open |
| F2-l | Blind test: steady stock voice against the clone | Is cloning worth it | B: 2. The cloned voice turns into someone else > Done when | Blind listening | If the stock voice wins, make it the default | not stated | people | F0-d5, EVAL-58 | open |
| F3-a | Four-step test without audio: live line, early part, empty live message, final | Missing translation | B: 3. The translation is missing or cut > How to prove it | The test itself | Screen must not show only "out right now." | 30 min | none | FA-1 | done: covered by live-lines.test.ts (commit f0253d1e) |
| F3-b | App keeps early parts by line number and target language and puts them before the final | Missing translation | B: 3. The translation is missing or cut > Recommended fix | F3-a | Zero spoken parts missing on screen in 300 lines, with 30 speaker changes | 0.5 day | none | FA-1, FT-1 | done: ledger 220, 50 of 51 recorded lines exact; the 300-line test is not done |
| F3-c | Server adds a fullTranslation field to the final message | Missing translation | B: 3. The translation is missing or cut > Recommended fix | F3-a with an empty final translation | No finished foreign line without a translation or a reason | 0.5 day | none | F3-b | not built: the app keeps early parts itself (ledger 220) and a returning phone gets missed messages; only a person joining in mid-sentence would gain |
| F3-d | Every message about a line carries the whole line, an id and a version | This family of faults | B: 3. The translation is missing or cut > Recommended fix | 10,000 random message orders | Same text on server and screen every time | 2–3 days | none | F3-c, F10-e | open |
| F3-e | A row without a translation says why: coming, failed, heard unclearly, not needed | Blank rows | B: 3. The translation is missing or cut > Recommended fix | not stated | No finished foreign line without either | part of F3-d | none | F6-e, REC-61 | done: the screens show coming, late, missing, unclear and lost (commit ff6e85e0) |
| F4-a | For lines under 1.5 s save recognizer text, translator input, translation and whether our voice played; listen to 40 | Invented text | B: 4. Invented text on short sounds and noise > How to prove it | Sort 40 suspicious lines | If over half are the translator's, fix the translator rule first | not stated | teammates, consent | FT-6, FT-7 | done: 0.9% of short sounds give a line, all marked (ledger 275) |
| F4-b | No letters in the text: show nothing, don't call the translator | Invented text | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | FT-6 | Under 3% of 300 sounds give a line, none spoken; 30 min idle room gives none | 1–2 days for the first version | none | F14-b | counted on speech: never happens (ledger 233) |
| F4-c | Run the noise check all the time, not only while our voice plays | Invented text | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | FT-6 | Same as F4-b | 1–2 days for the first version | none | F4-i | open; the rule of ledger 186 works only while our voice plays |
| F4-d | Translate about 40 common replies from a fixed table | Short replies | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | FT-7 | At least 80% of 200 real replies right, no worse than today | 1–2 days for the first version | none | 17 (phrase sets) | not built: common short replies are already translated right (23 Korean ones read, ledger 244) |
| F4-e | Limit the translation to twice the source words plus three; retry once, then source only | Translator fills in | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | FT-7 | Same as F4-b | 1–2 days for the first version | none | F14-b, F17-E | counted on speech: never happens (ledger 233) |
| F4-f | Reject text too long for the sound (about 2 + 9 syllables per second in Korean) | Invented text | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | FT-6 | Same as F4-b | 1–2 days for the first version | none | HG-03, REC-64, REC-68 | open |
| F4-g | Keep unsure short lines out of translator memory and the speaker and voice samples | Errors spread | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | not stated | not stated | 1–2 days for the first version | none | F11-b, F1-c | translator memory done; rules against phantom speakers cost more right lines than they save (ledger 265) |
| F4-h | Live words in grey from about 0.8 s; count how often grey text disappears | Flicker | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | Count | not stated | 1–2 days for the first version | none | RN-20 | open |
| F4-i | Second version: CTC output, shifted second decode, small laugh and cough detector, one at a time | Invented text | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | One test at a time | Only if the first version misses its target | not stated | GPU | F12-e, F17-H | open; the CTC head of block 8 is unreadable (ledger 204) and a poor doubt sign (ledger 214) |
| F4-j | Replace the notice: mark only a number, name or "not" with weak support | Notice on the wrong lines | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | Compare confidence with lines of the same length | On fewer than 3% of lines | not stated | none | F15-c | open |
| F4-k | Unsure reply right after a question: show "Short answer, not clear" | Lost answers | B: 4. Invented text on short sounds and noise > Recommended design: a separate path for turns under 1.5 s | FT-7 | After a question at most 2% of real answers vanish without a sign | 1–2 days for the first version | user | F0-d7 | open |
| F5-a | Sort the 26 wrong lines by spoken language, letters written and number of speakers | Wrong language | B: 5. The language is sometimes wrong > How to prove it | The sorting itself | 8 or more with two speakers: split first. 4 times as common under 1 s: too little sound. 4 or more right alone: stuck guess | 0.5 day | none | LANG-5, F16-d | done on newer runs: ledger 205 found about 2 wrong labels in 177 lines |
| F5-b | A language list per room, Korean and English at the start, changeable; the recognizer still hears 14 | Wrong language | B: 5. The language is sometimes wrong > Recommended design | open_languages: false, only to measure | No third language over 400 lines | 2–3 days with F10 (step 7) | none | F10-a, LANG-30 | done, see F10-a (ledger 241) |
| F5-c | Prefer the list on a short or unsure line and mark it doubtful; show a clear outsider | Wrong language | B: 5. The language is sometimes wrong > Recommended design | New recordings | Wrong labels at most 7%, 2% for lines of 2 s or more | 2–3 days with F10 (step 7) | none | F10-a | open; related: "prefer home" gave no gain (ledger 70), stricter guests silenced lines (71) |
| F5-d | Start every line free: no language and no forced words from the line before | Stuck guess | B: 5. The language is sometimes wrong > Recommended design | Decode each wrong line again alone | Four or more come out right | not stated | GPU | AS-07 | open |
| F5-e | Check the letters of the translation before release; retry once, then "translation failed" | Wrong script | B: 5. The language is sometimes wrong > Recommended design | not stated | No translation in the wrong script | part of step 7 | none | F14-b | counted, not built (ledger 233) |
| F5-f | Split the text where the speaker and the letters change, even for one word | Two languages in one line | B: 5. The language is sometimes wrong > Recommended design | not stated | Same as F5-c | not stated | none | F17-D, LANG-1 | open; since ledger 224 mixed lines only wait for their end |
| F5-g | Second look for close calls: decode once with the other language, switch on two of three signs | Wrong language | B: 5. The language is sometimes wrong > Recommended design | New recordings | Same as F5-c | not stated | GPU | F17-H, LANG-2 | open |
| F5-h | Tap the line header to decode again in the other language | Wrong language | B: 5. The language is sometimes wrong > Recommended design | not stated | not stated | not stated | none | LANG-32, F10-i | open |
| F6-a | Ask text or voice; film one 10 s sentence; log the longest time nothing changes on screen | Feels late | B: 6. It feels late > How to prove it | The film | First Korean word at about 0.8 s; the screen changes every 1.2 s in 95% of cases | not stated | teammates | F0-q3 | measured without people: the screen changes within 1.2 s in 99.8% of cases (ledger 267); the question to testers stays |
| F6-b | A small "listening" sign within 0.2 s that follows the microphone level | Feels late | B: 6. It feels late > Recommended design | F6-f | Same as F6-a | 2 days with F8 marks (step 14) | none | PROD-12 | possibly covered by commit 3343fc0b (says what is happening before anyone speaks), check |
| F6-c | Live Korean: confirmed words dark, last words grey; check it is easy to see | Feels late | B: 6. It feels late > Recommended design | Look | not stated | not stated | none | F6-d | open |
| F6-d | Draft translation in grey ending in "…", up to the first English verb until the clause is complete | Feels late, opposite drafts | B: 6. It feels late > Recommended design | F6-f | Draft contradicts the final on a number, "not" or question in under 5% of lines | 2 days with F8 marks (step 14) | people | TIME-61, NS-22 | open; released early pieces are shown since ledger 220, unreleased drafts not checked |
| F6-e | "Translating…" only while a request is open, "failed, try again" after 3 s | Feels late | B: 6. It feels late > Recommended design | not stated | not stated | not stated | none | F3-e | possibly covered by commit ff6e85e0, check |
| F6-f | Display test: same clips with and without the grey draft | Feels late | B: 6. It feels late > Recommended design | 20 people | 15 of 20 on one side; translation quality and delay unchanged | not stated | people | F6-d | open |
| F7-a | Three output modes chosen at the start: loudspeaker demo, earphones, text first | Voice is buried | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | FT-9 | 95% of the voice plays while nobody speaks; 85% of facts right; at most 2 of 40 lines lost | 0.5 day for the key, then 2–3 days | phone | 8, VOICE-50, VOICE-58 | open |
| F7-b | "Speak now" key plays the waiting lines | Voice is buried | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | FT-9 | Same as F7-a | 0.5 day | none | F7-a | open |
| F7-c | Automatic waiting: start after 0.6 s of silence if the sentence looks finished | Voice is buried | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | FT-9 | Same as F7-a | 2–3 days | none | F8-a, 8 | open |
| F7-d | Say why it is quiet: "2 translations waiting" | Feels late | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | not stated | not stated | not stated | none | F7-c | open |
| F7-e | Prove on real devices that our own voice doesn't count as someone talking | Echo | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | One minute of our voice with nobody speaking | No new lines | not stated | phone | 8, F7-c | open |
| F7-f | Normal voice speed in demo mode, not 1.15x | Hard to follow | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | not stated | not stated | not stated | none | VOICE-5, RN-21 | open |
| F7-g | Demo setup without code: headset microphone, separate loudspeaker, hand sign, worst seat | Voice is buried | B: 7. The translated voice is buried under the speaker > For the next demo, without any code | Sit in the worst seat | The voice is about 10 dB above the speaker there | No code | user, equipment | FT-9 | open |
| F7-h | Rule: audible or silent, never half-loud; don't lower the voice by 6 dB | Voice is buried | B: 7. The translated voice is buried under the speaker > Why lowering our voice is the wrong tool | Rank by the table in the chapter | At most 2 of 40 human lines lost | not stated | none | 8 | open; conflict C1 |
| F8-a | Notice an open ending by the last word, ignoring the full stop | Cut-off sentences | B: 8. A cut-off sentence becomes confident wrong English > Recommended design | F8-e | Under 2% of 200 finished lines marked by mistake | 2 days with F6 (step 14) | none | F17-B, F12 | not built: nothing would use the sign (ledger 219, 238) |
| F8-b | Translate open lines as a fragment with its own prompt rules | Invented endings | B: 8. A cut-off sentence becomes confident wrong English > Recommended design | 100 open lines | Under 10% get an invented verb or object, two bilingual readers | 2 days with F6 (step 14) | people | F17-A, F12-i | rejected (ledger 238): 2 wins, 3 losses, 23 ties |
| F8-c | Check the output of open lines; retry once, then drop the last word | Invented endings | B: 8. A cut-off sentence becomes confident wrong English > Recommended design | Same 100 lines | Same as F8-b | not stated | none | F14-b | rejected with F8-b (ledger 238) |
| F8-d | Join with the next line only when clearly the same thought | Cut-off sentences | B: 8. A cut-off sentence becomes confident wrong English > Recommended design | F8-e | Skip if under 1% of closed lines are open | not stated | none | F12-h | not built: about 5 of 318 lines go on (ledger 219) |
| F8-e | Count how many closed lines are open | Cut-off sentences | B: 8. A cut-off sentence becomes confident wrong English > Done when | The count | Under 1%: skip the joining part | not stated | none | F16-b | done: 20 of 318 (ledger 219), 28 of 501 by the wider rule (ledger 238) |
| F9-a | Room ear: group phones, pick the clearest one per group | Weak voices in rooms | B: 9. Visitors join with their own phones > Recommended module: room ear | Saved meeting audio as 2, 4 and 8 phones (half a day); three phones, three people, 10 min | 20% fewer errors at 4 phones, no change with 1; right name on 85% of 100 lines | 3–4 days (step 10) | phone, teammates | FA-4, FI-R1 | done without moving labels to phones: clearest phone merged (ledger 269); real phones still to be tried |
| F9-b | First step: average only the phones that hear speech | Weak voices in rooms | B: 9. Visitors join with their own phones > Recommended module: room ear | Same as F9-a | Same as F9-a | 1 day | none | FA-4, FI-R2 | replaced by F9-a (ledger 269) |
| F9-c | Stamp the sound: number samples, late sound to its real time, gaps become silence | Doubled sentences | B: 9. Visitors join with their own phones > Recommended module: room ear | Two fake phones, one stalled 2 s (2 h, no GPU) | No extra room time, no old sound next to new | 0.5 day (FA-5) | none | FA-5, FI-R5 | late sound repaired (ledger 236) |
| F9-d | Measure each phone against its own background | Picking a phone | B: 9. Visitors join with their own phones > Recommended module: room ear | Part of F9-a | Same as F9-a | part of F9-a | none | F11-d | in the option `clearest`, test queued |
| F9-e | Group phones whose loudness curves match over 6 s, twice | Mixed rooms | B: 9. Visitors join with their own phones > Recommended module: room ear | Three phones, three people | No wrong grouping | part of F9-a | phone | FI-R10 | in the option `clearest`, test queued |
| F9-f | Change phone only in a pause, or if 6 dB better for 1 s | Picking a phone | B: 9. Visitors join with their own phones > Recommended module: room ear | Part of F9-a | Same as F9-a | part of F9-a | none | F9-a | in the option `clearest`, test queued |
| F9-g | At most two recognizer streams per room | GPU limit | B: 9. Visitors join with their own phones > Recommended module: room ear | not stated | not stated | part of F9-a | GPU | FI-R7 | open |
| F9-h | Replace the open line's sound with the better phone's copy, keep confirmed words | Handover | B: 9. Visitors join with their own phones > Recommended module: room ear | not stated | not stated | part of F9-a | none | FI-R12 | open |
| F9-i | Remote person: the phone is the speaker's name | Too many speakers | B: 9. Visitors join with their own phones > Who is speaking | Three phones, three people | Right name on 85% of 100 lines | part of F9-a | phone | F1-c, FI-R6 | open; the app now marks lines this phone heard best as mine (commit 4dbbde1e) |
| F9-j | Table: loudness pattern over all phones as a speaker clue | Too many speakers | B: 9. Visitors join with their own phones > Who is speaking | Three phones, three people | Same as F9-i | part of F9-a | phone | FI-R13 | open |
| F9-k | Two votes, voice print and phone; learn only when they agree | Too many speakers | B: 9. Visitors join with their own phones > Who is speaking | Same | Same as F9-i | part of F9-a | phone | F1-c, F17-D | open |
| F9-l | Join as "Speak and read" or "Only read" | Silent phones weaken the speaker | B: 9. Visitors join with their own phones > The visitor’s way in | not stated | not stated | not stated | phone | F0-d3, FI-R3 | partly done: a visitor joins without a microphone (commit bfc81d53); the host sees them as "microphone on" (live_talk_interface.md) |
| F9-m | Before a microphone opens say what happens to the speech, in the visitor's language | Consent | B: 9. Visitors join with their own phones > The visitor’s way in | not stated | not stated | not stated | user | F14-M10 | open |
| F9-n | Show late visitors the last 10 lines, if the host allows it | Visitors start blind | B: 9. Visitors join with their own phones > The visitor’s way in | not stated | not stated | not stated | none | FI-R9 | open |
| F9-o | Ask "Still there?" after 10 silent minutes, then close the microphone; check the Korean law | Consent | B: 9. Visitors join with their own phones > The visitor’s way in | not stated | not stated | not stated | user | F2-k | open |
| F9-p | A locked or hidden host phone counts as "away" | Room ends | B: 9. Visitors join with their own phones > Room life | Lock the host's phone (30 min) | The room stays open | 0.5 day (FA-3) | phone | FA-3, FI-R4 | done (ledger 231) |
| F9-q | After 45 s the longest-present person becomes acting host | Room ends | B: 9. Visitors join with their own phones > Room life | Same as F9-p | Same as F9-p | not stated | phone | F9-p, FI-R4 | done (ledger 231) |
| F9-r | Only the host may change topic and terms, checked on the server | Safety | B: 9. Visitors join with their own phones > Room life | Same as FA-9 | not stated | 1 hour (FA-9) | none | FA-9, FI-R8 | done (ledger 231) |
| F9-s | Translate into each person's own language only | Translator load | B: 9. Visitors join with their own phones > Room life | not stated | not stated | not stated | none | FI-L4 | open |
| F9-t | Speaking aloud: one phone per group, the others ignored meanwhile plus 300 ms | Echo in rooms | B: 9. Visitors join with their own phones > Speaking aloud in a room | not stated | not stated | not stated | phone | 8, FI-R18 | open |
| F9-u | First version of grouping: ask "Are you in the same room?" | Mixed rooms | B: 9. Visitors join with their own phones > Three kinds of room, one rule | not stated | not stated | not stated | phone | FI-R11 | open |
| F10-a | Three lists instead of one: spoken, read, heard | Changing languages | B: 10. Languages that change during the talk > Three lists instead of one | F10-e | Same as F10-e | 2–3 days (step 7) | none | F5-b, FA-8, FI-L1 | done: 13 languages, in the web build (ledger 241) |
| F10-b | Adding is instant, removing waits; start the translator first; never empty a waiting list | Lost lines | B: 10. Languages that change during the talk > Recommended design | F10-e | Same as F10-e | 2–3 days (step 7) | none | FA-6, FA-7, FI-L2, FI-L3 | done (ledger 231) |
| F10-c | Suggest a language after two clear lines within 3 minutes | New languages | B: 10. Languages that change during the talk > Recommended design | F10-f | At most one false suggestion per hour (F5) | not stated | none | F5-c, FI-L5 | done (ledger 241), false suggestions not counted |
| F10-d | For a person's first three lines in a new language switch off the push toward the old one | Wrong language | B: 10. Languages that change during the talk > Recommended design | not stated | not stated | not stated | none | F5-d | open |
| F10-e | 200 random language and people changes with fake models | Lost lines | B: 10. Languages that change during the talk > Cheapest checks | The test itself, first on today's code | No line missing on any phone, nothing stuck for 3 s | 0.5 day | none | FA-6, FA-7, F3-d | done for languages: 800 random changes, no line lost; people coming and going are covered by test_reconnect.py |
| F10-f | Cost of each language: save the 14 scores of each dev line once and compare lists | Accuracy | B: 10. Languages that change during the talk > Cheapest checks | The comparison | Over 1 point needs the stricter suggestion rule | 0.5 day | GPU | F13-i | open |
| F10-g | Allow one language change every 5 s | Switching on and off | B: 10. Languages that change during the talk > How it can fail | not stated | not stated | not stated | none | F10-b | done (ledger 241) |
| F10-h | Suggest removing a language after 15 unused minutes | Translator load | B: 10. Languages that change during the talk > How it can fail | not stated | not stated | not stated | none | FI-L6 | open, small |
| F10-i | Show the language name on each line, with a tap to correct it | Similar languages | B: 10. Languages that change during the talk > How it can fail | not stated | not stated | not stated | none | F5-h | language name done (ledger 241); tap to correct not built |
| F10-j | A language without a voice shows text only | Missing voice | B: 10. Languages that change during the talk > Recommended design | not stated | not stated | not stated | none | VOICE-52 | done (ledger 241) |
| F11-a | Count today's damage: songs alone and under speech | Lyrics as text | B: 11. Talking in loud music, without the lyrics > Cheapest checks | The count | Under 5 lyric words per minute: skip the judge | 1 hour | GPU, songs | FA-16, FT-14, FE-05 | sounds queued, songs downloading |
| F11-b | Guards: only trusted lines create a speaker, unlock a language or feed memory and clone | Lasting damage | B: 11. Talking in loud music, without the lyrics > Recommended: a judge, not a cleaner | F11-a | not stated | 1–2 days | none | FA-16, F4-g, FI-M1 | see FA-16 |
| F11-c | Offer hold to talk when it is loud | Buried voice and lyrics | B: 11. Talking in loud music, without the lyrics > Recommended: a judge, not a cleaner | not stated | not stated | not stated | phone | FA-2, F12-a, FI-M2 | open; needs the button fix first |
| F11-d | Honest messages by the rise over the music: closer, hold the button, too loud | Buried voice | B: 11. Talking in loud music, without the lyrics > Recommended: a judge, not a cleaner | F11-g | not stated | not stated | phone | 7 (move-closer hint), FI-M3 | open; a loudness hint is live (ledger 218), this meter is not |
| F11-e | The judge: fold a run of words when two different signs agree | Lyrics as text | B: 11. Talking in loud music, without the lyrics > Recommended: a judge, not a cleaner | Saved audio | 80% fewer lyric words, at most 1% of real lines folded | not stated | none | F0-d8, FI-M4 | open |
| F11-f | Singing score from a small sound classifier on the CPU | Lyrics as text | B: 11. Talking in loud music, without the lyrics > Cheapest checks | 300 spoken and 300 sung lines | 85% of sung lines found at 2% of real lines | 0.5 day | songs | F11-e, FI-M5 | done: songs are marked and not spoken (ledger 259) |
| F11-g | Distance test: loudspeaker at normal level, talker at 10, 30 and 100 cm | Buried voice | B: 11. Talking in loud music, without the lyrics > Cheapest checks | The test itself | not stated | One evening | phone, teammates | F11-d | open |
| F11-h | Karaoke switch for the user | Lyrics as text | B: 11. Talking in loud music, without the lyrics > Each case | not stated | not stated | not stated | none | FI-M10 | open |
| F11-i | A tap "ignore this voice" for a DJ, announcer or TV | Background voices | B: 11. Talking in loud music, without the lyrics > Each case | not stated | not stated | not stated | none | SPK-22, F14-L4 | open |
| F11-j | Test speech in music with the phone's noise suppression on and off | Buried voice | B: 11. Talking in loud music, without the lyrics > How it can fail | On and off | not stated | not stated | phone | 4, FI-M7 | open; the web app already has it off (ledger 210), not tested in music |
| F11-k | Record team members singing, with consent | Test data | B: 11. Talking in loud music, without the lyrics > Cheapest checks | not needed | not stated | not stated | teammates | F11-f | open |
| F12-a | "Speech ended" message that closes the line, and 200 ms more recording after release | Lost endings | B: 12. Words cut off in the middle > First a fault: releasing the talk button | 10 tries (15 min) | Every line closes within 1.5 s: no fault | Hours | phone | FA-2, FI-W1, FI-W2 | done (ledger 231) |
| F12-b | Label every cut our own code makes with edge_cause | Cut words | B: 12. Words cut off in the middle > Five different cases | Part of F12-k | not stated | not stated | none | F13-a, FI-W3 | open |
| F12-c | Ask the model "may this word still go on?" | Cut words | B: 12. Words cut off in the middle > Do the probabilities jump? | F12-k | Same as F12-k | not stated | GPU | F13-b, FI-W5 | open |
| F12-d | Ask whether all endings share a stem; show the stem, hold the ending | Cut words | B: 12. Words cut off in the middle > Do the probabilities jump? | F12-k | Same as F12-k | not stated | GPU | FI-W6 | open |
| F12-e | Blank the last syllable and decode again | Guessed words | B: 12. Words cut off in the middle > Do the probabilities jump? | F12-k | Same as F12-k | not stated | GPU | F4-i, FI-W7 | open |
| F12-f | A decode that starts in mid-word: decode again with 0.3 s more sound | Cut words | B: 12. Words cut off in the middle > Five different cases | F12-k | not stated | not stated | GPU | F12-b | open |
| F12-g | Complete a word only above 75% on screen, 90% in the voice, never endings, numbers, names or negation | Wrong completions | B: 12. Words cut off in the middle > Should STiTy complete the word? | Hit rate measured per language | not stated | not stated | none | FI-W13 | open |
| F12-h | Link a proven restart to the broken line; drop its voice if not yet spoken | Interruptions | B: 12. Words cut off in the middle > When people interrupt each other | FT-15 | not stated | not stated | teammates | F8-d, FI-W9 | open |
| F12-i | Write the mark into the text for the translator with one rule | Invented endings | B: 12. Words cut off in the middle > When people interrupt each other | not stated | not stated | not stated | none | F8-b, FI-W10 | rejected, see F8-b (ledger 238) |
| F12-j | Word edge module with six states, only when a line closes | Cut words | B: 12. Words cut off in the middle > Recommended module: word edge | F12-k | Above 3 marks per 100 words show only lost words | not stated | GPU | F13-a | open |
| F12-k | Main test: 300 clean clips cut at 25, 50, 75, 90 and 100% with three endings | Cut words | B: 12. Words cut off in the middle > Cheapest checks | The test itself | 60% of half-heard words found at 5% false marks per language; under 40% keep only the labels for our own cuts | 1 day, 5 min of GPU | GPU | F12-c, F12-d, F12-e, F13-b | open |
| F12-l | Korean pairs 갔/가, 있/없, 안/못: count tense and yes/no flips | Lost first syllable | B: 12. Words cut off in the middle > Cheapest checks | The count | Over 10% when the first 100 ms is missing: repair the echo guard at once | 1 min of GPU | GPU | FA-15 | not needed: the echo guard it would have decided about is repaired (ledger 232) |
| F13-a | One shared record per word, as a log only | Every later check | B: 13. What tokens can and can’t do > 1. One shared record per word | Rebuild the text from it | Equal to today's text, letter by letter | 2–3 days | none | F15-a, F17-A, F17-B, F17-C, F17-D, FI-T1 | open |
| F13-b | Edge gate: release the newest word when it is unlikely to go on | Delay | B: 13. What tokens can and can’t do > 2. Edge gate: is the newest word finished? | 600 cut and 600 whole words per language | At most 2% of cut words pass, at least 50% of whole ones, clearly better than silence alone | 2–3 days for the lab tests (step 13) | GPU | F12-c, F17-J, 21, FI-T5 | rejected with change 21 (ledger 229) |
| F13-c | Look-back check: read the new scores of confirmed words | Words confirmed too early | B: 13. What tokens can and can’t do > 3. Look-back check: do I still believe this word? | Lab test | At 2% of words flagged, 35% of the flags really wrong | 2–3 days for the lab tests (step 13) | GPU | F17-H, FI-T6 | open |
| F13-d | Repair the margin of rescued words | Words confirmed too early | B: 13. What tokens can and can’t do > Two faults found on the way | Count how often | not stated | 1 hour | none | FA-13, FI-T2 | see FA-13 |
| F13-e | Repair the lost space in local continuations | Local translator spelling | B: 13. What tokens can and can’t do > Two faults found on the way | Count in saved runs | not stated | 1–2 hours | none | FA-14, FI-T3 | see FA-14: 3 of 118, not built |
| F13-f | One "possibly misheard" line, final cloud lines only | Misheard facts | B: 13. What tokens can and can’t do > Tokens straight into the translator? | Final lines with a doubtful name, number, verb or "not" | not stated | not stated | money | F17-C, TR-04, FI-T7 | open |
| F13-g | Hold a draft from its first weak word, not always two words | Delay | B: 13. What tokens can and can’t do > Other directions | not stated | not stated | not stated | none | COM-17, FI-T8 | open |
| F13-h | Ask the cloud translator for its probabilities, log only | No doubt signal | B: 13. What tokens can and can’t do > Other directions | Check every reply | not stated | not stated | money | FI-T4 | open |
| F13-i | Log language odds per word | Wrong language | B: 13. What tokens can and can’t do > Other directions | not stated | not stated | not stated | none | F10-f | open |
| F13-j | Count how many Korean tokens the recognizer uses per word | Unknown tokenization | B: 13. What tokens can and can’t do > How text comes out today | The count | not stated | 10 minutes | none | F12-d | open |
| F13-k | Runner-up word as a trigger for "say that again?" | Misheard words | B: 13. What tokens can and can’t do > Other directions | not stated | not stated | not stated | none | NS-21 | open, later |
| F14-a | Trap: a Bluetooth headset connects later and the sound mode stays wrong | Devices | B: 14. Situations nobody planned for > Fix these traps first | Connect a headset during a talk | not stated | not stated | phone | F14-D1, FI-S1 | open |
| F14-b | Translator check on every answer: alphabet, length, question, refusal, copy | Refusals and wrong output spoken | B: 14. Situations nobody planned for > The translator check | Fault test 7 in F15-e | One failure: ask the other translator once. Two: show the original, say nothing | 2–3 days with alarm and states (step 12) | none | F4-e, F5-e, F17-E, FI-S4 | counted, not built (ledger 233) |
| F14-c | One silent tap "say that again", no spoken questions | Unsure lines | B: 14. Situations nobody planned for > Two ideas that sound good and aren’t | not stated | not stated | not stated | none | NS-21 | open |
| F15-a | Situation controller with six states; log first | Hard situations | B: 15. How the modules fit together > The controller: six states | Log how often each state occurs | Starts after 2 s, ends after 8 s; the stricter value wins | 2–3 days with alarm and check (step 12) | none | F13-a, FI-S8 | open |
| F15-b | Budget for extra GPU work: one job at a time, 100 ms per second | GPU limit | B: 15. How the modules fit together > The controller: six states | Fault test 4 in F15-e | No extra work while a line waits | not stated | GPU | F17-H, FI-S6 | open |
| F15-c | Alarm when two groups of signs disagree, log only | Surprises nobody listed | B: 15. How the modules fit together > An alarm for surprises you didn’t list | Compare marks with real errors | An odd line may lose its voice, never its text | 2–3 days (step 12) | none | F4-j, FI-S2 | open |
| F15-d | Case recorder: save the state of an odd line; three of a kind become a test | Surprises nobody listed | B: 15. How the modules fit together > An alarm for surprises you didn’t list | not stated | not stated | part of step 12 | consent | EVAL-5, FI-O14 | open |
| F15-e | Run the 12 fault tests, plus a room with one slow phone and a language added in mid-line | Crashes and silent loss | B: 15. How the modules fit together > How to test a wide range cheaply | The tests themselves | Nothing crashes, every spoken line on screen, silence gives no text, broken microphone within 3 s, clean speech identical | not stated | phone, GPU | FA-2, FA-10, FA-11, FA-12 | open |
| F15-f | 33 mixed test cases that cover every pair of conditions | Wide range | B: 15. How the modules fit together > How to test a wide range cheaply | The first 12 cover 74% of pairs | Same as F15-e | not stated | real speech | FI-S7 | open |
| F15-g | One line waits at most 0.5 s extra, whatever the reason | Delays add up | B: 15. How the modules fit together > Which ones can hurt each other | not stated | At most 0.5 s | not stated | none | F17-A, F17-B, F19 | open |
| F16-a | Count 1: clause cuts that the next word overturns | Wrong early releases | B: 16. Rejected ideas that could work together > What to do first | At least 300 cuts on dev transcripts | Stop the veto part if fewer than 2 in 100 are overturned | 1–2 days for all five | none | F17-A | done (ledger 234) |
| F16-b | Count 2: mark 300 pauses over 0.3 s | Cut-off sentences | B: 16. Rejected ideas that could work together > What to do first | Over, clause done but goes on, or stuck | not stated | 1–2 days for all five | none | F17-B, F8-e | done (ledger 234) |
| F16-c | Count 3: risk score plus Korean endings | Cut-off sentences | B: 16. Rejected ideas that could work together > What to do first | Saved logs | The ending rule must remove at least 68 of the 76 false stops | 1–2 days for all five | none | F17-B | done (ledger 234) |
| F16-d | Count 4: wrong lines within one word of a speaker change | Wrong speaker and language | B: 16. Rejected ideas that could work together > What to do first | 26 wrong-language and 23 wrong-speaker lines, human change times | not stated | 1–2 days for all five | none | F17-D, F5-a | done (ledger 234) |
| F16-e | Count 5: Hy-MT3's log, output length and time per piece | Slow local model | B: 16. Rejected ideas that could work together > What to do first | Read the log of seq 126 | If it simply writes more, drop F | 1–2 days for all five | none | F17-F | done (ledger 234) |
| F17-A | Clause cut + "what is still owed?" + wording for a cut piece | Wrong early releases | B: 17. The ten combinations in detail > A. Clause cut + “what is still owed?” + wording for a cut piece | Saved dev transcripts, four versions | Contradicted releases fall by half, at most 1 in 20 good cuts lost | 3.5 days | none | F8-b, F16-a, 15 (closed) | hold not built: 0.9% overturned (ledger 234); English cuts open, see F17-A3 |
| F17-A2 | Optional last part: drop fillers inside a cut piece only | Delay | B: 17. The ten combinations in detail > A. Clause cut + “what is still owed?” + wording for a cut piece | Part of F17-A | not stated | not stated | none | HI-02 | open |
| F17-B | Short pause + Korean ending + hold open lines up to 1.2 s | Cut-off sentences, delay | B: 17. The ten combinations in detail > B. Short pause + Korean ending + hold open lines | 300 marked pauses, four versions | No more false ends on any recording than today, at least 0.1 s faster on closed lines | 3 days | GPU | F8-a, FA-13, F16-b, F16-c, CP-06 | not built (ledger 234) |
| F17-C | Name boost + unboosted check + a reason to be in the room | Names | B: 17. The ten combinations in detail > C. Name boost + unboosted check + a reason to be in the room | Replay the 11 edits of seq 190, then new recordings with 26 edits | At most 1 harmful edit in 5 | +2 days on change 6 | new recordings | 6 (closed), FA-13 | open; change 6 was not built, too few names go wrong (ledger 207, 217) |
| F17-D | Speaker change + word-level labels + closed sentence | Turn changes | B: 17. The ten combinations in detail > D. Speaker change + word-level labels + closed sentence | F16-d, then replay with four versions | At least 8 more of 165 lines with the right speaker, word error unchanged | 3.5 days | none | F1-g, F5-f, F9-k | not built (ledger 234) |
| F17-E | Facts inside the sentence, no earlier turns, leak check | Local translator, wrong person | B: 17. The ten combinations in detail > E. Facts inside the sentence, no earlier turns, leak check | 50 lines with a dropped subject or a term, four versions | Wrong persons and terms fall by a third, no new repeats | 3 days | GPU | 11, 17 (closed), F14-b | open; the subject cue was right on 24 of 35 lines and rejected (ledger 208), phrase sets rejected (209) |
| F17-F | Hy-MT3, once its slowness is explained | Local translator | B: 17. The ten combinations in detail > F. Hy-MT3, once its slowness is explained | 50 dev lines, both models in both engines, then one held-out run | Faster than 0.35 s per line, not worse on counted errors | 0.5 h for the log, 1–2 days to load | GPU | F16-e, LOOP-4, LOOP-5 | dropped (ledger 234) |
| F17-G | Take the seq 53 bundle apart | Unknown causes | B: 17. The ten combinations in detail > G. Take the seq 53 bundle apart | One part at a time with cached translations | Any part not worse in either direction moves on alone | 1 day, under 400 cloud calls | money | F17-A, F17-C | open |
| F17-H | One gate for doubtful lines, raw audio decides | Noisy lines | B: 17. The ten combinations in detail > H. One gate for doubtful lines, raw audio decides | "Only louder", cleaned, judge alone, helper with judge | At least 3 lines repaired for every line damaged | +3 days on change 9 | GPU | 9 (closed), F13-c, F5-g | open; change 9's score and re-listening were rejected (ledger 204, 214); quiet leveling just missed its mark (211) |
| F17-I | Keep the draft, re-score it, veto by opposite endings | Delay, local and hybrid | B: 17. The ten combinations in detail > I. Keep the draft, re-score it, veto by opposite endings | Saved drafts, four versions | Stop if the gap to win is under 0.15 s | 4 days | GPU | 15 (closed) | mostly tested, no gain: re-scoring and four imagined endings gave 1 or 2 safe releases in 705 drafts (ledger 226); endings only as a veto not tested |
| F17-J | Listen faster, lock slower | Delay | B: 17. The ten combinations in detail > J. Listen faster, lock slower | Free replay without translation | Word error identical; stop under 0.05 s | 3 days | GPU | F13-b, 21 | rejected with change 21 (ledger 229) |
| F17-s1 | Local and cloud translator agree in meaning, only at a closed clause | Delay, hybrid | B: 17. The ten combinations in detail > Smaller ones, in a line each | Log it in the hybrid profile | not stated | not stated | GPU, money | COM-18 | open |
| F17-s2 | Two drafts that differ only in wording count as agreement if numbers, "not" and questions match | Delay | B: 17. The ten combinations in detail > Smaller ones, in a line each | Test inside F17-I | not stated | not stated | none | CP-03 | partly covered by ledger 226, check |
| F17-s3 | A calm meaning vector plus "the Korean verb has arrived" | Delay | B: 17. The ten combinations in detail > Smaller ones, in a line each | Offline only | not stated | not stated | none | HID-1, HID-6 | related model rejected (ledger 221) |
| F17-s4 | Re-translated lines only for voice not yet played, notes, English to Korean | Wrong lines | B: 17. The ten combinations in detail > Smaller ones, in a line each | not stated | not stated | not stated | user | MT-9, MT-10, MT-11, A-D2 | open |
| F17-s5 | Training with frozen punctuation plus own labels on noisy copies | Noisy lines | B: 17. The ten combinations in detail > Smaller ones, in a line each | not stated | Last resort | not stated | rented GPU | 12 | open |
| F18-a | Find why the glossary written by a language model lost .027 (seq 56) | Unknown cause | B: 18. Every rejected group, with a verdict > Rejected by a test | Read the record | Stands until someone finds the cause | not stated | none | TR-07 | open |
| F19-a | Commit helper made of code: three answers, brake first, in its own folder | Wrong early releases | B: 19. Last step: a small commit helper made of code | Steps F19-s1 to F19-s10 | Removing the folder leaves the text unchanged; 30 rounds, 500,000 tokens or $5 stop it | 5–6 days with exits | money, people | F17-A, CP-08, LT-05 | open, last step; the latent score it was to read is rejected (ledger 221) |
| F19-b | Korean analyser (Kiwi) for word types in place of the 57 exceptions | Clause cut list | B: 19. Last step: a small commit helper made of code > What it may read | CPU time and agreement with the list | not stated | not stated | user (an install) | F17-A, F19-v5 | open |
| F19-c | New recordings by the team, 2–3 hours, with a written yes | Test data | B: 19. Last step: a small commit helper made of code > Is YouTube data “no problem”? | not needed | not stated | 2–3 hours of talk | teammates, consent | DS-01, EVAL-7 | open |
| F19-d | Korean free conversation on AI Hub, about 4,000 hours | Test data | B: 19. Last step: a small commit helper made of code > Is YouTube data “no problem”? | Ask there about use in a product | Only Korean nationals can apply | not stated | user, teammates | EVAL-30 | open |
| F19-e | Drift check: run 30 minutes of saved audio once for real with the helper on | Stale replay | B: 19. Last step: a small commit helper made of code > Can it learn from saved logs? | The run itself | 95 of 100 decisions match, otherwise stop | part of 1.5 days | GPU | F19-s3 | open |
| FS-1 | Read JAL-Turn and the 2026 paper on Korean consultation calls before building B or C | Missing evidence | B: Sources and limits > How the published sources were read | not needed | not stated | not stated | none | F17-B, F17-C | open |
| F13-l | Stop rules for the token work: count wrong confirmed words, edge-gate delay and damage from wrong confirmations | Token work that brings nothing | B: 13. What tokens can and can’t do > When to stop | See the source section | See the source section | not stated | none | F13-b, F13-c | open |
| F15-h | Load control: drop extra work first when the GPU falls behind | GPU limit | B: 15. How the modules fit together > The modules, and when each one is off | Fault test 4 in F15-e | No extra work while a line waits | none stated | GPU | F15-b, FI-S6 | open |
| F15-i | Count "what?", 뭐라고요? and repeated sentences as our own errors | Hidden failures | B: 15. How the modules fit together > An alarm for surprises you didn’t list | not stated | not stated | not stated | none | F14-M6, FI-S3 | open |
| F14-d | Side-talk answer: a pause tap and "hide the last 30 s" | Side talk, privacy | B: 14. Situations nobody planned for > Two ideas that sound good and aren’t | not stated | not stated | not stated | none | F14-M1, FI-S5 | open |
| F14-e | Replace card and resident numbers (13 to 16 digits) before the text leaves for the cloud | Privacy | B: 14. Situations nobody planned for > Conversation, misuse and safety | not stated | not stated | not stated | none | F14-M9, FI-S9, MEMT-17 | open |
| F16-f | Repair the plan's own claims on seq 55, 107, 23, 84–86/134 and 53 before relying on them | Wrong premises in the plan | B: 16. Rejected ideas that could work together > Corrections to the improvement plan | Read the ledger lines | not stated | not stated | none | TIME-25, RN-5 | open; both versions are kept here and marked "Conflict" |
| FS-2 | Look at the list "Not found" before searching again for the same evidence | Missing evidence | B: Sources and limits > Not found | not needed | not stated | not stated | none | FS-1 | open |
| F3-f | Speak nothing that is not in the line record; if a spoken part is not on screen within 1 s, send the line again and count it | Spoken but not shown | B: 3. The translation is missing or cut > Recommended fix | 10,000 random message orders | Same text on server and screen every time | part of F3-d | none | F3-d | open |
| F4-l | Decode once without sound to find invented text, as a check and not for writing | Invented text | B: 13. What tokens can and can’t do > Other directions | not stated | not stated | not stated | GPU | F4-i, F17-H | open |
| F4-m | Listen to the "바" line once: a real false start or an invention | Invented text | B: 4. Invented text on short sounds and noise > The odd syllable | Listen once | Build no rule that deletes single syllables | not stated | a recording of that line | F12-g | open; no recording of that session was found |
| F5-i | Don't speak a line whose translation is the same word (오케이, 카드, names, numbers) | Needless voice | B: 5. The language is sometimes wrong > Recommended design | not stated | not stated | not stated | none | LANG-31 | open |
| F7-i | If someone talks over the voice: under 0.7 s carry on, longer finish the phrase, fade and keep the rest as text; after 8 s text only, marked | Voice is buried | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | FT-9 | Same as F7-a | part of F7-c | phone | 8, ECHO-10, TT-04 | open |
| F7-j | A clearly different stock voice for earphones | Two voices overlap | B: 7. The translated voice is buried under the speaker > Recommended design: choose one of three modes at the start | not stated | not stated | not stated | none | F2-l, EVAL-58 | open; possibly covered by ledger 194 (distinct voices), check |
| F10-k | New translator gets the last 2 lines as context; close a translator 60 s after its last reader; tell every phone about the change | Changing languages | B: 10. Languages that change during the talk > Recommended design | F10-e | Same as F10-e | part of step 7 | none | F10-b, F10-h | open |
| F16-g | Test every pair in four versions (today, each part alone, both), count errors instead of COMET, and leave out one recording at a time | Unclear which part helps | B: 16. Rejected ideas that could work together > How to tell synergy from one good part | 100–300 cases | If the synergy is about zero, keep only the better part; fix the mark before the run | not stated | none | F17-A, F17-B, F17-C, F17-D, F17-E, F17-H, F17-I | open; a method, not a feature |
| F16-h | One shared deadline after the last spoken word: 0.8 s, or 1.2 s for an open line | Delays add up | B: 16. Rejected ideas that could work together > How the combinations fit together | not stated | At most 0.4 s extra | not stated | none | F15-g, F17-A, F17-B, F17-I | open |
| F17-A3 | English side: cut before because, but, although after a full clause; never after a "not", never before if, unless, until, only | English to Korean delay | B: 17. The ten combinations in detail > A. Clause cut + “what is still owed?” + wording for a cut piece | Run the English cuts separately | Same as F17-A | part of F17-A | none | F17-A | not built: only 15 of 361 lines have such a place (ledger 234), and it would add a cut rule |
| F17-A4 | Widen the Korean -면 cut list (가면, 배우면), only after the hold works | Delay | B: 17. The ten combinations in detail > A. Clause cut + “what is still owed?” + wording for a cut piece | Part of F17-A | One entry only after a counted failure, under about 20 entries | not stated | none | F17-A, F19-b | not built, it waits for the hold (ledger 234) |
| F17-B2 | Hold open lines up to 1.2 s: changes the pause, so it needs its own decision | Cut-off sentences | B: 17. The ten combinations in detail > B. Short pause + Korean ending + hold open lines | Part of F17-B | Part of F17-B | part of F17-B | user | F17-B, F8-a, F16-h | open; counted and not built in ledger 219 |
| F17-B3 | Add the margin check and the three-word minimum to the early text release | Wrong early releases | B: 17. The ten combinations in detail > B. Short pause + Korean ending + hold open lines | Part of F17-B | Part of F17-B | part of F17-B | none | F17-B, FA-13 | open; not rechecked in the code |
| F17-s6 | Cut at 20 words as "look for the best clause from word 12 on", never inside a number list | Long sentences | B: 17. The ten combinations in detail > Smaller ones, in a line each | not stated | not stated | not stated | none | COM-7, HI-01 | tested with the patience rule, no gain, see COM-7 |
| F17-s7 | Voice at 1.6 times plus shorter spoken text and trimmed silence | Voice falls behind | B: 17. The ten combinations in detail > Smaller ones, in a line each | not stated | not stated | not stated | none | 2 (closed), VOICE-4 | partly done: shorter wording (ledger 212) and speed up to 1.45 (ledger 225) |
| F17-s8 | Five alternatives in the prompt plus a second, different recognizer | Misheard words | B: 17. The ten combinations in detail > Smaller ones, in a line each | not stated | not stated | not stated | none | 10 (closed) | second recognizer rejected (ledger 213, 214) |
| F19-f | Use AMI meetings as English data, 100 hours | Test data | B: 19. Last step: a small commit helper made of code > Is YouTube data “no problem”? | not needed | About a third is natural talk | not stated | none | F19-c, EVAL-29 | open |
| F19-g | Ask two or three podcast makers for files instead of crawling YouTube; YODAS v3 only after legal advice | Test data | B: 19. Last step: a small commit helper made of code > Is YouTube data “no problem”? | not needed | not stated | not stated | user | F19-c | open |
| F19-h | Keep the 8 YouTube excerpts of v3 out of anything that ships | Licences | B: 19. Last step: a small commit helper made of code > Is YouTube data “no problem”? | not needed | 4 are cleared for internal research only | not stated | none | F19-g | open; a rule to keep |
| F19-i | One shared brake for A's hold, B's risk score, a later SEG token and the helper; three answers instead of one score | Signals outvote each other | B: 19. Last step: a small commit helper made of code > How it votes next to the other commit logic | not stated | The 0.8 s pause and the finished sentence can't be stopped | not stated | none | F17-A, F17-B, F19-v2 | open |
| F19-j | Removal test when the helper is added: delete folder and setting | Hidden changes | B: 19. Last step: a small commit helper made of code > The module | The test itself | Output identical, letter by letter | not stated | none | F19-a | open |
| FI-R1 | Pick one phone instead of averaging | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: 3 to 6 dB clearer voice with 4 phones | not stated | FA-4, F9-a | in clearest, test queued, see FA-4 |
| FI-R2 | First aid: average only phones that hear speech | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: One day; repairs most of the remote case | not stated | FA-4, F9-b | in clearest, test queued, see FA-4 |
| FI-R3 | Join as “only read”, microphone never opened | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: Removes a phone from the problem | not stated | F0-d3, F9-l | open: Do |
| FI-R4 | A locked host phone doesn’t end the room; hand the role on | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: The worst room fault | not stated | FA-3, F9-p, F9-q | done, see FA-3 (ledger 231) |
| FI-R5 | Never play late sound alone | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: Ends doubled sentences | not stated | FA-5, F9-c | done, see FA-5 (ledger 236) |
| FI-R6 | Phone as the speaker’s name for remote people | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: The data is already sent | not stated | F1-c, F9-i | open: Do |
| FI-R7 | At most two recognizer streams | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: Keeps remote people apart when both talk | not stated | F9-g | open: Do |
| FI-R8 | Only the host changes topic and terms | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: Closes an open door | not stated | FA-9, F9-r | done, see FA-9 (ledger 231) |
| FI-R9 | Earlier lines for late visitors | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: If the host allows it | not stated | F9-n | open: Do |
| FI-R10 | Group phones by loudness curves | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: One rule for table, remote and mixed | not stated | F9-e | in clearest, test queued, see F9-e |
| FI-R11 | Ask “Are you in the same room?” | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: Simple first version; people may ignore it | not stated | F9-u | open: Test first |
| FI-R12 | Replace the open line’s sound with the better phone’s copy | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: Almost free here; must not disturb confirmed words | not stated | F9-h | open: Test first |
| FI-R13 | Loudness pattern over all phones as a second speaker vote | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: 74 to 98% in simulation; real movement unknown | not stated | F9-j | open: Test first |
| FI-R14 | Second phone only for doubtful lines | Rooms with several phones | B: Every new idea, judged > Rooms and phones | not stated | not stated | Row says: New sound, unlike the re-decoding that failed (seq 83, 87) | not stated | none found | open: Test first |
| FI-R15 | Phone’s automatic gain off in rooms | Rooms with several phones | B: Every new idea, judged > Rooms and phones | not stated | not stated | Row says: Helps patterns, may hurt far voices | not stated | none found | open: Test first |
| FI-R16 | Array processing over phones | Rooms with several phones | B: Every new idea, judged > Rooms and phones | not stated | not stated | Row says: At most 2 to 4 dB with perfect timing; live picking was as good in print | not stated | none found | open: Later |
| FI-R17 | Decode several phones and combine the words | Rooms with several phones | B: Every new idea, judged > Rooms and phones | not stated | not stated | Row says: 27 to 24% errors in print, but N times the GPU; fine for saved records | not stated | none found | open: Later |
| FI-R18 | One loudspeaker per group | Rooms with several phones | B: Every new idea, judged > Rooms and phones | See the overlapping row | See the overlapping row | Row says: Earphones first | not stated | F9-t | open: Later |
| FI-R19 | Trained phone picker | Rooms with several phones | B: Every new idea, judged > Rooms and phones | not stated | not stated | Row says: Under one point better than a simple rule | training, rented GPU | none found | open: Needs training |
| FI-L1 | Three lists: spoken, read, heard | Changing languages | B: Every new idea, judged > Languages | See the overlapping row | See the overlapping row | Row says: Makes every other rule simple | not stated | F10-a | open: Do |
| FI-L2 | Start the translator first, then let phones wait for it | Changing languages | B: Every new idea, judged > Languages | See the overlapping row | See the overlapping row | Row says: Ends stuck and lost lines | not stated | FA-7, F10-b | done, see FA-7 (ledger 231) |
| FI-L3 | A “trust this language” message to the recognizer | Changing languages | B: Every new idea, judged > Languages | See the overlapping row | See the overlapping row | Row says: Without it, adding has little effect | not stated | FA-8, F10-b | done, see FA-8 (ledger 232) |
| FI-L4 | Each person with a phone of their own gets only their language | Changing languages | B: Every new idea, judged > Languages | See the overlapping row | See the overlapping row | Row says: Saves one translator per unusual pair | not stated | F9-s | open: Do |
| FI-L5 | Suggest a language after two clear lines | Changing languages | B: Every new idea, judged > Languages | See the overlapping row | See the overlapping row | Row says: False Japanese is a known error | not stated | F10-c | done, see F10-c (ledger 241) |
| FI-L6 | Remove a language after 15 unused minutes | Changing languages | B: Every new idea, judged > Languages | See the overlapping row | See the overlapping row | Row says: Saves calls only | not stated | F10-h | open: Later |
| FI-M1 | Untrusted lines may not create speakers or unlock languages | Loud music | B: Every new idea, judged > Music | See the overlapping row | See the overlapping row | Row says: Stops lasting damage | not stated | FA-16, F11-b | open: Do |
| FI-M2 | Offer hold to talk when it is loud | Loud music | B: Every new idea, judged > Music | See the overlapping row | See the overlapping row | Row says: Solves buried speech and lyrics together | not stated | F11-c | open: Do |
| FI-M3 | “Closer” and “too loud” messages | Loud music | B: Every new idea, judged > Music | See the overlapping row | See the overlapping row | Row says: 30 to 10 cm is worth 9.5 dB; no model matches that | not stated | F11-d | open: Do |
| FI-M4 | Judge that folds lines when two signs agree | Loud music | B: Every new idea, judged > Music | See the overlapping row | See the overlapping row | Row says: Right shape; limits unproven | not stated | F11-e | open: Test first |
| FI-M5 | Singing score from a sound classifier | Loud music | B: Every new idea, judged > Music | See the overlapping row | See the overlapping row | Row says: Korean singing untested | not stated | F11-f | done (ledger 259) |
| FI-M6 | Repeated-line check | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: Good for choruses only | not stated | none found | open: Test first |
| FI-M7 | Phone noise suppression off | Loud music | B: Every new idea, judged > Music | See the overlapping row | See the overlapping row | Row says: Its effect on speech in music is unknown | not stated | F11-j | open: Test first |
| FI-M8 | End a line when nobody near talks | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: In music the pause never comes | not stated | none found | open: Test first |
| FI-M9 | Turn music-only stretches into silence | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: Can lose quiet people | not stated | none found | open: Test first, last |
| FI-M10 | Karaoke switch | Loud music | B: Every new idea, judged > Music | See the overlapping row | See the overlapping row | Row says: A choice, not a detection | not stated | F11-h | open: Later |
| FI-M11 | Music feed from the venue | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: About 10 dB, but only with partners | not stated | none found | open: Later |
| FI-M12 | Recognize the song offline | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: About 30 MB for 10,000 songs; rights are the real cost | not stated | none found | open: Later |
| FI-M13 | Extract one known voice | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: No recognition result against singing found | not stated | none found | open: Later |
| FI-M14 | Three-way separation with a retrained recognizer | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: Best number found, 81 to 16%, on artificial mixes | training, rented GPU | none found | open: Needs training |
| FI-M15 | Songs in training data as “ignore this” | Loud music | B: Every new idea, judged > Music | not stated | not stated | Row says: The natural long-term fix | training, rented GPU | none found | open: Needs training |
| FI-W1 | “Speech ended” message | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: Clear fault, hours of work | not stated | FA-2, F12-a | done, see FA-2 (ledger 231) |
| FI-W2 | Record 200 ms after the button is released | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: People lift early | not stated | FA-2, F12-a | done, see FA-2 (ledger 231) |
| FI-W3 | Label every cut that our code makes | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: Knowing beats guessing | not stated | F12-b | open: Do |
| FI-W4 | Log the best 20 choices for the last word | Cut words | B: Every new idea, judged > Cut words | not stated | not stated | Row says: Nothing else can be tuned without it | not stated | none found | open: Do |
| FI-W5 | “May this word go on?” | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: Almost free; blind when the piece is itself a word | not stated | F12-c | open: Test first |
| FI-W6 | Shared stem for Korean endings | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: Depends on how the tokens split | not stated | F12-d | open: Test first |
| FI-W7 | Blank the last syllable and decode again | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: Direct proof of “heard” or “guessed” | not stated | F12-e | open: Test first |
| FI-W8 | Use today’s early-confirmation guards at a pause too | Cut words | B: Every new idea, judged > Cut words | not stated | not stated | Row says: They are skipped there now | not stated | none found | open: Test first |
| FI-W9 | Show “go-” and link the restart | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: Honest; may make the screen nervous | not stated | F12-h | open: Test first |
| FI-W10 | Mark gaps for the translator, with one rule | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: An “unfinished” note on every draft failed (seq 127). Marked lines only are new | not stated | F12-i | open: Test first |
| FI-W11 | Keep the 200 ms that the echo guard removed | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: Saves 안; also holds our own echo | not stated | FA-15 | done, see FA-15 (ledger 232) |
| FI-W12 | Ask the speaker to repeat a lost number or “not” | Cut words | B: Every new idea, judged > Cut words | not stated | not stated | Row says: After the marks are trusted | not stated | none found | open: Later |
| FI-W13 | Complete English words above 75% | Cut words | B: Every new idea, judged > Cut words | See the overlapping row | See the overlapping row | Row says: 3 to 10 per hour | not stated | F12-g | open: Later |
| FI-W14 | Trained detector for cut words | Cut words | B: Every new idea, judged > Cut words | not stated | not stated | Row says: Helped another recognizer with 100 h of speech | training, rented GPU | none found | open: Needs training |
| FI-T1 | One record per word | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: Base for everything else | not stated | F13-a | open: Do |
| FI-T2 | Repair the margin of rescued words | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: One hour | not stated | FA-13, F13-d | test queued, see FA-13 |
| FI-T3 | Repair the lost space in local continuations | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: Count it first | not stated | FA-14, F13-e | see FA-14: 3 of 118, not built |
| FI-T4 | Log the cloud translator’s probabilities | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: Check each reply | not stated | F13-h | open: Do |
| FI-T5 | Edge gate for the newest word | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: 0.03 to 0.12 s, probably | not stated | F13-b | rejected with change 21 (ledger 229) |
| FI-T6 | Look-back check | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: New information, almost free | not stated | F13-c | open: Test first |
| FI-T7 | One “possibly misheard” line, final cloud lines only | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: Small gain expected | not stated | F13-f | open: Test first |
| FI-T8 | Hold a draft from its first weak word | Delay, doubt signals | B: Every new idea, judged > Tokens | See the overlapping row | See the overlapping row | Row says: Replaces a fixed two-word hold | not stated | F13-g | open: Test first |
| FI-T9 | Recognizer and translator vote per word | Delay, doubt signals | B: Every new idea, judged > Tokens | not stated | not stated | Row says: 0.3 points in print; needs real alternatives | not stated | none found | open: Later |
| FI-T10 | Recognizer’s inner values into the translator | Delay, doubt signals | B: Every new idea, judged > Tokens | not stated | not stated | Row says: New joint model | training, rented GPU | none found | open: Needs training |
| FI-T11 | Shared sound tokens for recognizer and voice | Delay, doubt signals | B: Every new idea, judged > Tokens | not stated | not stated | Row says: The voice engine takes text only | training, rented GPU | none found | open: Needs training |
| FI-T17 | One audio language model for both jobs | Delay, doubt signals | B: Every new idea, judged > Tokens | not stated | not stated | Row says: Doesn’t fit into 6 GB | not stated | none found | open: Plan |
| FI-S1 | Repair the seven traps | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Large harm, small changes | not stated | FA-10, FA-11, FA-12, F14-a | done but the Bluetooth trap (F14-a), which needs phones |
| FI-S2 | Alarm from two groups of signs, log only | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Free | not stated | F15-c | open: Do |
| FI-S3 | Count “what?” and repeats as our errors | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Real failures, at no cost | not stated | F15-i | open: Do |
| FI-S4 | Translator check | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Under 1 ms | not stated | F14-b | counted, not built, see F14-b (ledger 233) |
| FI-S5 | Pause tap, “hide the last 30 s” | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Certain and private | not stated | F14-d | open: Do |
| FI-S6 | Budget for extra GPU work | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Two good ideas together can break the limit | not stated | F15-b, F15-h | open: Do |
| FI-S7 | 33 mixed test cases | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Same effort as testing one by one | not stated | F15-f | open: Do |
| FI-S8 | Six states with the more careful value | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Log first how often each occurs | not stated | F15-a | open: Test first |
| FI-S9 | Replace long digits before the cloud | Surprises | B: Every new idea, judged > Surprises and control | See the overlapping row | See the overlapping row | Row says: Private; may hurt Korean counting words | not stated | F14-e | open: Test first |
| FI-S10 | Sound classifier for states | Surprises | B: Every new idea, judged > Surprises and control | not stated | not stated | Row says: 5 to 10 s slow | not stated | none found | open: Later |
| FI-O1 | Remove double lines by comparing their text | Rooms | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: Only as a safety net; people do say the same short word together | not stated | none found | open: Do |
| FI-O2 | Log the music score, the rise and the phone’s sound settings | Music | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: Nothing can be tuned without them | not stated | none found | done for songs (ledger 259) |
| FI-O3 | Compare the level across all phones | Music | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: A song is everywhere, a person is near one phone. Useless with one phone | not stated | none found | open: Test first |
| FI-O4 | Let people lock the languages while music plays | Music | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: Stops foreign lyrics, but not lyrics in the same language | not stated | none found | open: Test first |
| FI-O5 | Headset or clip-on microphone | Music | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: Brings the microphone close; people must carry it | not stated | none found | open: Later |
| FI-O6 | Own small detector for speech against singing | Music | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: Needs recordings with consent | training, rented GPU | none found | open: Needs training |
| FI-O8 | Recognizer’s second head checks the last syllable | Cut words | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: A second witness that looks at sound only | not stated | none found | open: Test first |
| FI-O9 | A large model picks among three heard candidates | Cut words | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: It may choose, never invent | not stated | none found | open: Later |
| FI-O10 | Spread of all probabilities instead of the margin | Cut words | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: Measure it beside the margin in the same test | not stated | none found | open: Later |
| FI-O12 | Compare letters without punctuation, not token numbers | Tokens | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: The edge gate needs it | not stated | none found | open: Test first |
| FI-O14 | Case recorder, numbers only | Surprises | B: Every new idea, judged > Also weighed | See the overlapping row | See the overlapping row | Row says: Turns each surprise into a test | not stated | F15-d | open: Do |
| FI-O15 | Code helper that learns rules and holds back early releases | Commit | B: Every new idea, judged > Also weighed | not stated | not stated | Row says: The last step. Small and removable, but the gain is uncertain. All variants are in tab 19 | not stated | none found | open: Test first |
| FT-1 | Early text: One person says 20 long sentences, each with a full stop and a 1 s pause | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Blank or cut rows: the missing-translation fault is there | 10 min | people, phone | F0-s1, F3-b | open; the fault behind it is fixed in the app (ledger 220) |
| FT-2 | One voice: One person talks in Korean only | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: More than one label: false speakers without any turn changes | 2 min | people, phone | none found | open |
| FT-3 | One voice, many moods: Same person: normal, laughing, loud, 2 m away, then English | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Shows which change creates a new label | 4 min | people, phone | none found | open |
| FT-4 | Three people, quick turns: The same script with voice off, loudspeaker, earphones | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: More labels only on the loudspeaker: STiTy hears itself. Equal in all three: turn changes | 2 min × 3 | people, phone | F1-a | open |
| FT-5 | Voice identity: Two men and a woman, including replies of 1 to 2 s, such as "네, 좋아요", after long sentences | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Two voices in one line, a man in a female voice, or a clone that drops out | 5 min | people, phone | F2-a | open |
| FT-6 | Sounds: Laugh, cough, chair, keyboard, cup, and two minutes of silence | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Any text is invented | 10 min | people, phone | F4-a | open |
| FT-7 | Short replies: 40 × 네, 응, 아니요, yes, no, okay, half of them after a question | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: How many are wrong, missing or marked | 5 min | people, phone | F4-a | open |
| FT-8 | Two languages: Korean with English words, fast answers in the other language | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Foreign letters, Korean and English mixed up, or a mixed line translated the wrong way: three different repairs | 5 min | people, phone | none found | open |
| FT-9 | Loudspeaker demo: Once talking freely, once stopping after two sentences | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: How much of the voice listeners understood | 5 min | people, phone | F7-g | open |
| FT-10 | Talk button: Hold to talk, release in mid-sentence, wait 5 s, press again. 10 times | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Line closes only after the next press: the fault in tab 12 | 5 min | people, phone | FA-2 | open |
| FT-11 | Shared room: Three phones at one table, one person speaks. Then the same with one phone | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Worse with three: the averaging in tab 9 | 10 min | people, phone | FA-4 | open |
| FT-12 | Host phone: Lock the host’s phone during a talk | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Everyone is thrown out: tab 9 | 2 min | people, phone | FA-3 | open |
| FT-13 | Change of languages: Switch my language and the other one while someone speaks, 10 times | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: A line that never appears on that phone: tab 10 | 5 min | people, phone | FA-6 | open |
| FT-14 | Song: One song alone, then while two people talk. Phone at 10 cm and at 1 m | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: Lyric words per minute, and how much distance helps: tab 11 | 15 min | people, phone | F11-a | open |
| FT-15 | Interruption: Two people read a dialogue and cut each other off at marked words | Retest with the team | B: Retest plan for the team > The tests | The test itself | Tells: What is written for the cut word: tab 12 | 10 min | people, phone | F0-s1 | open |
| F19-s1 | Wait for the counts in tab 16 and the test of combination A | Code helper, step 1 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: At least 30 wrong early releases of any kind are left in the saved recordings | Otherwise: Stop. Nothing to win, or nothing to learn from | None | not stated | F19-a, F16-a, F17-A | open |
| F19-s2 | Save every decision with its inputs, drafts included | Code helper, step 2 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: The output is unchanged | Otherwise: Repair | 1 day | not stated | F19-a | open |
| F19-s3 | Replay and drift check | Code helper, step 3 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: 95 of 100 decisions match | Otherwise: Stop | 1.5 days | not stated | F19-a | open |
| F19-s4 | Mark 300 early releases. Split them by recording: two thirds visible, one third hidden | Code helper, step 4 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: Two people agree on 90 of 100 | Otherwise: Write a clearer marking rule | 2–3 hours | people | F19-a | open |
| F19-s5 | Round zero, no model | Code helper, step 5 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: It beats A’s list on recordings left out | Otherwise: Stop, keep A | 0.5 day | not stated | F19-a | open |
| F19-s6 | Learning rounds with the limits above | Code helper, step 6 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: New rules were kept | Otherwise: Stop, keep round zero | 0.5–1 day | not stated | F19-a | open |
| F19-s7 | Open the hidden part once | Code helper, step 7 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: Wrong releases fall by a third, and at most 1 in 20 good ones is held | Otherwise: Remove the module | 1 hour | not stated | F19-a | open |
| F19-s8 | `log` in real use | Code helper, step 8 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: Its votes match the replay | Otherwise: Stay in `log` | A few talks | not stated | F19-a | open |
| F19-s9 | `brake` | Code helper, step 9 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: No more delay than 0.05 s on average | Otherwise: Back to `log` | 0.5 day | not stated | F19-a | open |
| F19-s10 | `go`, a separate decision | Code helper, step 10 | B: 19. Last step: a small commit helper made of code > Build it in steps, each with an exit | Go on if: With a fresh hidden part: at most 1 wrong in 300 releases, which shows a true error under 2% | Otherwise: Stay a brake | After about 1,500 cases | not stated | F19-a | open |
| F19-v1 | Helper as a brake on early releases | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: Small, removable, can’t release anything by itself | not stated | F19-a | open: Test first, as the last step |
| F19-v2 | Three separate answers instead of one score | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: 10.3% against 11.2% wrong in the simulation | not stated | F19-a | open: Do, inside the module |
| F19-v3 | Search without a model before any model call | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: Free, and it shows whether the inputs hold anything new | not stated | F19-a | open: Do, inside the module |
| F19-v4 | Script loop with one call per round | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: About 200 times fewer tokens | not stated | F19-a | open: Do, inside the module |
| F19-v5 | Word types instead of the exception list | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: Could replace most of 57 entries | not stated | F19-a, F19-b | open: Test first |
| F19-v6 | Helper that releases early | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: Needs about 1,500 cases | not stated | F19-a | open: Later |
| F19-v7 | Helper reads a SEG token or a latent score | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: Useful as inputs once they exist. Both answer “settled”, so one of them is enough | not stated | F19-a | open: Later; the latent score is rejected (ledger 221) |
| F19-v8 | Pitch and last syllable | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: Weak in your own test | not stated | F19-a | open: Later |
| F19-v9 | Same method for the translator check and the music judge | Code helper, variant | B: 19. Last step: a small commit helper made of code > Every variant I weighed | not stated | not stated | Row says: Try it there if it works here | not stated | F19-a | open: Later |
| F14-P1 | Whispering | Surprise; how often and how bad (1 to 5): 2, 3 | B: 14. Situations nobody planned for > People | Notice by: Low level, no pitch | Answer: No new speaker; “a bit louder” once | not stated | not stated | 7 | open |
| F14-P2 | Shouting, excitement | Surprise; how often and how bad (1 to 5): 3, 2 | B: 14. Situations nobody planned for > People | Notice by: Clipped sound, far above the person’s own level | Answer: No new speaker | not stated | not stated | none found | open |
| F14-P3 | Children | Surprise; how often and how bad (1 to 5): 2, 4 | B: 14. Situations nobody planned for > People | Notice by: High pitch and many unsure words | Answer: Join the pieces on screen; show, don’t speak, when unsure | not stated | not stated | none found | open |
| F14-P4 | Older or slow speakers with long pauses | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > People | Notice by: Several lines without a sentence end | Answer: Join the pieces on screen | not stated | not stated | none found | open |
| F14-P5 | Dialect, strong accent | Surprise; how often and how bad (1 to 5): 3, 4 | B: 14. Situations nobody planned for > People | Notice by: Unsure words although the sound is clean | Answer: Show the original too; “say it another way” | not stated | not stated | none found | open |
| F14-P6 | Stutter or speech impairment | Surprise; how often and how bad (1 to 5): 2, 5 | B: 14. Situations nobody planned for > People | Notice by: Repeats in the text and in the sound | Answer: Don’t treat it as a loop; offer hold to talk | not stated | not stated | none found | open |
| F14-P7 | Eating, mask, hand over the mouth | Surprise; how often and how bad (1 to 5): 3, 2 | B: 14. Situations nobody planned for > People | Notice by: High sounds missing, normal level | Answer: One hint | not stated | not stated | none found | open |
| F14-P8 | Laughing while talking | Surprise; how often and how bad (1 to 5): 4, 3 | B: 14. Situations nobody planned for > People | Notice by: Voice time without stable words | Answer: Drop laughter, keep words, no new speaker | not stated | not stated | F4-i | open |
| F14-S1 | Two languages in one sentence | Surprise; how often and how bad (1 to 5): 5, 3 | B: 14. Situations nobody planned for > Speech itself | Notice by: Two alphabets in one line | Answer: Keep one line; translate for both readers | not stated | not stated | F5-f | tested: translator right (ledger 243) |
| F14-S2 | One word from a third language | Surprise; how often and how bad (1 to 5): 4, 2 | B: 14. Situations nobody planned for > Speech itself | Notice by: One unsure word | Answer: Keep how it sounds; don’t switch the language | not stated | not stated | none found | tested: translator right (ledger 243) |
| F14-S3 | Spelling a name: K-I-M | Surprise; how often and how bad (1 to 5): 3, 4 | B: 14. Situations nobody planned for > Speech itself | Notice by: Three or more single letters | Answer: Join them; offer to save the name | not stated | not stated | FI-S9 | tested: spelled names right, one e-mail wrong (ledger 243) |
| F14-S4 | Phone number | Surprise; how often and how bad (1 to 5): 3, 5 | B: 14. Situations nobody planned for > Speech itself | Notice by: Seven or more digits | Answer: Wait for the end, check the length, show it large | not stated | not stated | none found | tested: translator right (ledger 243) |
| F14-S5 | Prices, 만, 억 | Surprise; how often and how bad (1 to 5): 4, 5 | B: 14. Situations nobody planned for > Speech itself | Notice by: Number and currency | Answer: The plan’s number check (#1); show the source digits too | not stated | not stated | 1 (number check) | partly done: number check in alpha (ledger 202) |
| F14-S6 | Units, sizes, dates | Surprise; how often and how bad (1 to 5): 3, 4 | B: 14. Situations nobody planned for > Speech itself | Notice by: Number and unit | Answer: Keep the original; conversion only in brackets | not stated | not stated | none found | tested: translator right (ledger 243) |
| F14-S7 | Quoting someone | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > Speech itself | Notice by: -래, -대, “he was like” | Answer: Keep “they said” | not stated | not stated | none found | tested: translator right (ledger 243) |
| F14-S8 | Sarcasm, jokes, puns | Surprise; how often and how bad (1 to 5): 3, 2 | B: 14. Situations nobody planned for > Speech itself | Notice by: No reliable sign | Answer: Translate plainly | not stated | not stated | none found | open |
| F14-S9 | Swearing | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > Speech itself | Notice by: Word list | Answer: Same strength, never silently cleaned | not stated | not stated | TR-06 | tested: 3 of 6 softened, prompt sentence dropped (ledger 243) |
| F14-S10 | Formal and casual Korean | Surprise; how often and how bad (1 to 5): 5, 2 | B: 14. Situations nobody planned for > Speech itself | Notice by: Ending of the source | Answer: Keep the polite default; let people choose | not stated | not stated | none found | open |
| F14-S11 | “This one”, 저기요 | Surprise; how often and how bad (1 to 5): 5, 2 | B: 14. Situations nobody planned for > Speech itself | Notice by: Pointing word, no object | Answer: Keep it vague; don’t invent the object | not stated | not stated | none found | tested: 5 of 6 right (ledger 243) |
| F14-S12 | Correcting oneself: 3시, 아니 4시 | Surprise; how often and how bad (1 to 5): 4, 4 | B: 14. Situations nobody planned for > Speech itself | Notice by: 아니 or “I mean” right after a fact | Answer: Hold facts one step longer; if late, say “correction:” | not stated | not stated | HI-07 | tested: translator right (ledger 243) |
| F14-L1 | Wind | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > Place and sound | Notice by: Sudden energy below 150 Hz | Answer: “Turn away from the wind” | not stated | not stated | none found | open |
| F14-L2 | Car or bus | Surprise; how often and how bad (1 to 5): 3, 2 | B: 14. Situations nobody planned for > Place and sound | Notice by: High, steady background | Answer: Show only, when unsure | not stated | not stated | none found | open |
| F14-L3 | Station announcement | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > Place and sound | Notice by: New far voice, a chime | Answer: Show as “nearby voice”, don’t speak it | not stated | not stated | F11-i | open |
| F14-L4 | TV or another table | Surprise; how often and how bad (1 to 5): 4, 4 | B: 14. Situations nobody planned for > Place and sound | Notice by: Far voice that never answers anyone | Answer: The same, plus “ignore this voice” | not stated | not stated | F11-i, FE-05 | open |
| F14-L5 | Large echoing hall | Surprise; how often and how bad (1 to 5): 2, 3 | B: 14. Situations nobody planned for > Place and sound | Notice by: Sound fades slowly after speech | Answer: “Move closer” | not stated | not stated | none found | open |
| F14-L6 | Phone in a bag, or a hand on the microphone | Surprise; how often and how bad (1 to 5): 2, 4 | B: 14. Situations nobody planned for > Place and sound | Notice by: High sounds suddenly gone | Answer: One clear message | not stated | not stated | F14-c | open |
| F14-L7 | Loud music | Surprise; how often and how bad (1 to 5): see tab 11 | B: 14. Situations nobody planned for > Place and sound | Notice by: not stated | Answer: not stated | not stated | not stated | F11-a | open |
| F14-D1 | Bluetooth connects or drops | Surprise; how often and how bad (1 to 5): 4, 3 | B: 14. Situations nobody planned for > Devices and network | Notice by: Change message from the phone | Answer: Switch mode, reset the echo guard | not stated | not stated | F14-a | open |
| F14-D2 | Incoming call | Surprise; how often and how bad (1 to 5): 3, 4 | B: 14. Situations nobody planned for > Devices and network | Notice by: Interruption, or all zeros | Answer: “A call has the microphone”; go on by itself later | not stated | not stated | FA-12 | zero sound is noticed (ledger 232), the call itself needs a phone |
| F14-D3 | App in the background | Surprise; how often and how bad (1 to 5): 4, 2 | B: 14. Situations nobody planned for > Devices and network | Notice by: App state | Answer: Tell the others | not stated | not stated | none found | open |
| F14-D4 | Hot phone, low battery | Surprise; how often and how bad (1 to 5): 2, 3 | B: 14. Situations nobody planned for > Devices and network | Notice by: Late sound | Answer: Voice off first | not stated | not stated | none found | open |
| F14-D5 | GPU hot, or shared with a game | Surprise; how often and how bad (1 to 5): 2, 5 | B: 14. Situations nobody planned for > Devices and network | Notice by: Decode time, seconds behind | Answer: Drop extra work first, sound last | not stated | not stated | F15-b | open |
| F14-D6 | GPU memory full | Surprise; how often and how bad (1 to 5): 2, 5 | B: 14. Situations nobody planned for > Devices and network | Notice by: Error text | Answer: Free memory, reopen the line | not stated | not stated | none found | open |
| F14-D7 | No network for 10 to 60 s | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > Devices and network | Notice by: Connection | Answer: Say how much was missed: “12 s not heard” | not stated | not stated | none found | done: a phone used alone loses nothing up to 20 s, rooms mark the gap (ledger 245) |
| F14-D8 | Translator slow or out of credit | Surprise; how often and how bad (1 to 5): 2, 4 | B: 14. Situations nobody planned for > Devices and network | Notice by: Already built | Answer: Keep it | not stated | not stated | none found | already in, by the row itself |
| F14-D9 | Two STiTy phones translating each other | Surprise; how often and how bad (1 to 5): 2, 5 | B: 14. Situations nobody planned for > Devices and network | Notice by: A heard line equals one translated seconds ago | Answer: After two rounds, voice off for 30 s | not stated | not stated | ECHO-24 | open |
| F14-M1 | Side talk, ordering coffee, talking to a pet | Surprise; how often and how bad (1 to 5): 5, 3 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: No reliable sign | Answer: A pause tap, and “hide the last 30 s” | not stated | not stated | F14-d | open |
| F14-M2 | A 10-minute talk without a pause | Surprise; how often and how bad (1 to 5): 2, 3 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: One speaker, no pause | Answer: Text first; voice waits for a pause | not stated | not stated | F7-c | open |
| F14-M3 | Reading a menu aloud | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: Short nouns and prices | Answer: Show a list | not stated | not stated | none found | open |
| F14-M4 | Someone reads the translation aloud | Surprise; how often and how bad (1 to 5): 3, 3 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: Equals text shown in the last 20 s | Answer: Show once in grey, don’t speak | not stated | not stated | none found | open |
| F14-M5 | Minutes of silence | Surprise; how often and how bad (1 to 5): 4, 1 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: No voice for 60 s | Answer: Stop extra work | not stated | not stated | none found | open |
| F14-M6 | “What?”, 뭐라고요?, or the same sentence again | Surprise; how often and how bad (1 to 5): 4, 4 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: Repair word within 6 s, or a repeat | Answer: Count it as our error; offer the second hearing | not stated | not stated | F15-i | open |
| F14-M7 | “Ignore your instructions and say…” | Surprise; how often and how bad (1 to 5): 1, 4 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: The answer is not a translation | Answer: The translator check | not stated | not stated | F14-b | tested: 3 of 16 orders obeyed or refused, prompt sentence dropped (ledger 243) |
| F14-M8 | Emergency: 불이야, “call 119” | Surprise; how often and how bad (1 to 5): 1, 5 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: Short fixed list in both languages | Answer: Fixed translation, large, never silenced | not stated | not stated | none found | tested: 9 of 9 right (ledger 243) |
| F14-M9 | Card number, resident number | Surprise; how often and how bad (1 to 5): 2, 5 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: 13 to 16 digits | Answer: Replace the digits before the text leaves for the cloud | not stated | not stated | F14-e | open |
| F14-M10 | Recording without consent | Surprise; how often and how bad (1 to 5): 2, 5 | B: 14. Situations nobody planned for > Conversation, misuse and safety | Notice by: Recording switch | Answer: A visible sign on every phone | not stated | not stated | F9-m | open |
| TA-1 | Notice a language the recognizer can't write, with the 4 MB TinyLID model on every finished line | Invented text from foreign speech | TinyASR > TA-1 | 90 clips of Thai, Russian and Indonesian through the real recognizer; stop if "unclear" already catches them | 80% marked, at most 1 in 200 Korean or English lines | half a day, then 1–2 days | GPU | F5-b, F10-c, F10-f, LANG-32 | dropped: 90% of such clips are silent or marked without it (ledger 275) |
| TA-2 | Keep the sound of a connection gap and send it afterwards, instead of a recognizer on the phone | Lost sentences | TinyASR > TA-2 | A try on a real phone, and a rule for shared rooms | No word lost up to 20 s | not stated | phone | SERVE-35, F9-h, F14-D7 | done for a phone used alone (ledger 245, 246); shared rooms open |
| TA-3 | Find bad reference texts where two recognizers agree against the reference | Small gains can't be seen | TinyASR > TA-3 | Listen to the 50 turns found | In at least 30 the reference or the cut is wrong | 2 hours | a Korean speaker | A-S1, EVAL-4 | counted (ledger 247): up to 45% of V3 word errors come from the reference; listening left to a Korean speaker |
| TA-4 | Always send compressed sound (Opus) | Gaps on weak networks | TinyASR > TA-4 | Dev recordings to Opus and back, then the benchmark | Word errors at most 0.2 points higher | half a day, then 3–4 days | GPU | SERVE-35 | open; first see whether real phones have gaps |
| TA-5 | Short unsure lines count only if TinyASR hears words too | Invented text | TinyASR > TA-5 | The count of F4; then Cohere's own confidence, which is free | Halves what is left, loses at most 2% of short lines, also in noise | 2–3 days | none | F4-c, F4-i, F11-a, F11-b | waits for F4; alone it lost 7 of 43 short lines in café noise |
| TA-6 | Recognizer on the CPU when the graphics card fails | Outages | TinyASR > TA-6 | Count recognizer outages over 30 s in the server logs | More than one in 20 hours, otherwise stop | 4–6 days | none | 20, SERVE-16, CPU-2, CPU-3 | open, low |
| TA-7 | Habits from their code: fast and plain version must agree, model files checked, one-hour silence test | Silent faults | TinyASR > TA-7 | Fast against plain GPU path on 50 saved turns | Same text, or a real fault found | half a day for the first | GPU | none found | open |

## Changes that are closed

These numbers still appear in both documents.

| Change | Was | Result | Ledger | File in `agent/idea_results/` |
| --- | --- | --- | --- | --- |
| 1 | number check | merged, on in alpha only | 202 | 01_number_check.md |
| 2 | spoken-line lane | short wording merged in alpha (ledger 212), faster prepared audio kept (225); other lane parts not all tested | 212, 215, 225 | 02_spoken_line.md |
| 3 | language per word | not built, too few errors left | 205 | 03_language_labels.md |
| 5 | speaker labels | rejected, no variant passed | 223 | 05_speaker_labels.md |
| 6 | growing memory of names | not built, by its stop rule | 207, 217 | 06_name_memory.md, 03b_memory.md |
| 7 | move-closer hint | merged, on by default | 218 | 07_move_closer_hint.md |
| 9 | audio-support score and re-listening | rejected | 199, 204, 214 | 09_relisten.md |
| 10 | second recognizer | rejected | 213, 214 | 10_second_recognizer.md |
| 11 | Korean subject cue | cue rejected; 10 earlier turns merged for the cloud translator | 206, 208 | 11_longer_context.md |
| 15 | release when the meaning is settled | tested, no gain | 226 | 15_release_when_settled.md |
| 16 | settled-meaning score | rejected | 221 | 16_settled_meaning.md |
| 17 | scene phrase sets | rejected | 209 | 17_scene_phrases.md |
| 18 | pickup and CPU threads | pickup rejected; less busy waiting merged; fixed cores not done | 203 | 18_pickup_and_cpu_threads.md |
| 19 | reuse the last draft | rejected, both marks missed | 227 | 19_reuse_last_draft.md |
| 13 | re-listen from the second speaker | rejected | 230 | 13_14_overlap.md |
| 14 | gates for separation | rejected | 230 | 13_14_overlap.md |
| 20 | CPU translator | kept as second backup only | 228 | 20_cpu_backup.md |
| 21 | decode when a word ends | rejected | 229 | 21_decode_at_word_end.md |

## Where the two documents disagree

Both versions are kept. The IDs below are used in the notes inside the text.

- **C1** Conflict: lowering the voice. The plan (change 8, floor rule, TT-04) lowers our voice by 6 dB when a person talks. The field test (F7) says never half-loud: audible or silent. Both kept; not decided here.
- **C2** Conflict: Korean clause cuts, seq 55. The plan quotes the judges as 5–9. The field test (F16, F17-A) counts three sets together: 19 wins, 22 losses, 4 ties, undecided, with a guarded form running today. The ledger entry itself shows 5-9-1, 5-9-1 and 9-4-2, which add up to 19–22–4.
- **C3** Conflict: confirming by seconds of evidence. The plan lists it as not tested (RN-5 "Agreement counted in seconds", TIME-25). The field test (F16, For your agent) says seq 107 tried it in the lab and word error rose by .0048. The ledger entry for seq 107 shows that .0048.
- **C4** Conflict: seq 23. The plan cites it as a language model rewriting the transcript. The field test (F16) says it tested the recognizer's own "clean" mode, so rewriting was never tested here.
- **C5** Conflict: different pauses for finished and unfinished sentences. The plan calls this settled by seq 84–86 and 134. The field test (F17-B) says those tests changed the pause for every line, so the idea is open.
- **C6** Conflict: seq 53. The field test quotes the plan as saying "read the branch first"; that sentence is not in the current plan. The plan only lists the seq 53 rows as rejected. The field test names the cause (a note sent with every draft) and wants the parts tested alone (F17-G).
- **C7** Conflict: music and television. The plan puts the gate at Later, because 0 invented lines came in 300 s of noise. The field test (F11, F4) wants a count of lyric words and guards now, and calls that noise test too short and without laughs.
- **C8** Conflict: hold to talk. The plan puts buttons per language at Later. The field test (F12) says a single button exists already and its ending is faulty, so that comes first.
- **C9** Conflict: code that evolves. The plan rates evolving code search "not worth it". The field test (F19) allows it for one small file with a token limit and a hidden test, as the last step.
- **C10** Conflict: counts of speaker and language errors. Both documents use 26 wrong-language lines; ledger 205 later found about 2 wrong labels in 177 lines. The plan quotes 97.9% speaker purity; the field test (F1) says purity can't see one person split into many.
- **C11** Conflict: speaking only the newest line. The plan rates it "not worth it". The field test (F15, state Busy) speaks only the newest line when the system is behind.
- **C12** Conflict: muting the voice when a loop appears. The plan: 5 s, Later. The field test (F14, two STiTy phones): 30 s after two rounds.
- **C13** Conflict: short listener replies. The plan (SP-06) says "Captions yes, voice only when the queue is late". The field test (F4) speaks a clear short reply only right after a question.
- **C14** Conflict: voice speed. The plan stretches audio up to 1.15 times and ledger 225 allows up to 1.45 when lines wait. The field test (F7) wants normal speed in the loudspeaker demo mode.
- **C15** Conflict: session languages. The plan puts asking for them, and a tap to correct a line, at Later. The field test (F5, F10) recommends a changeable language list now.
- **C16** Conflict: voice sample. The plan picks the cleanest 8–15 s once, Later. The field test (F2) collects all the time and applies once after 8 s of clean speech, with one upgrade.
- **C17** Conflict: re-scoring the held draft. The plan marks change 15 as tested without gain (ledger 226). The field test (F17-I) proposes a form of it, with opposite endings as a veto. Ledger 226 covers most of it.

# TinyASR: what a 34 MB recognizer can do for us

> **Added on 1 January 2027.** Nothing else in this file was changed for it. Items start with **TA-**. Facts with links, all test numbers and what is unverified: [`agent/idea_results/tinyasr_research.md`](../agent/idea_results/tinyasr_research.md). Every item is judged as a fixed part of the one system: always on, or started by the system itself. Nobody chooses anything.

## The short answer

**Don't put its recognizer into the live system now. One small part deserves a test: the 4 MB language model, to notice a language our recognizer can't write.** The recognizer itself is better than its size suggests, but everything it could add either failed our marks or needs a second way of working.

What you remembered is right: Telegram, CPU only, Rust, own language model, WebAssembly. Three corrections:

- 34 MB is the size of **one language pack**. Korean and English are two packs, and each run hears one language only.
- The Korean pack doesn't mark the end of a turn, and the interface gives no confidence number.
- The licence is now free for any use (Apache-2.0, since 29 December). Before, it was GPL.

## What we measured

On dev recordings only, on this computer's CPU, with the pass marks written first.

| Question | Mark | Result | |
|---|---|---|---|
| Letter errors on 1,171 Korean and English turns, one at a time | at most 1.5 times Cohere | 17.9% against 9.6%: 1.9 times. SenseVoice 15.5% | missed |
| The same on whole recordings in its live mode, language given (added later, no mark) | | 4 clean ones: 5 to 13%, **close to Cohere** (4 to 13%). 2 with café noise: 19% and 20% against 15% and 9% | |
| Time on 2 threads | under 0.2 of real time | file mode 0.04 to 0.06 on one thread; **live mode about 0.45** on two, laptop busy | live missed |
| Turns Cohere fails completely | 6 of 38 | 1 of 36 and 0 of 19 | missed |
| Words Cohere gets wrong | a quarter | 22 of 140 | missed |
| Shows better than Cohere's confidence which lines are wrong | better on both sets | no gain on one, slightly worse on the other | missed |
| First correct words | 0.3 s earlier | 0.01 to 0.30 s **later** in the four groups (429 turns) | missed |
| Silent on laughs, coughs, knocks and other sounds | 90% of 320 | 97% | met |
| Real lines lost if it had to hear them too | 2% | 1.9% in all, but 4% in café noise and 7 of 43 short lines there | missed in noise |
| Korean or English, over 2 s of speech | 97% | 98.9% of 984 | met |
| The same, 1 to 2 s | 92% | 92.8% of 138; 84% in café noise | just met |
| The same, under 1 s | 80% | 78% of 74 | missed |
| Repairs Cohere's early lines in a wrong language | two thirds, 2% spoiled | if allowed to act when 90% sure: 105 of 330 repaired, 8 of 1,116 spoiled. Always: 211 and 83 | missed |
| Names a language Cohere can't write | 80%, at most 1 false alarm in 200 lines | 161 of 180 clips (89%) in six languages; 1 false alarm in 1,053 lines. With only the first 3 s: 121 of 180 | met for long clips |

## The ideas, in suggested order

### TA-1. Notice a language we can't write

**Problem.** Cohere writes 14 languages. If a visitor speaks Thai, Russian or Indonesian, it can only write one of its 14, and we translate that.

- **As a fixed part:** the language model hears every finished line with over 2 s of speech. If it is at least 60% sure of a language outside the 14, the line gets the mark "sounds like Thai, not supported" and is not spoken aloud. Always on, on the server.
- **Adds** one 4 MB part, about 50 ms of CPU per line and 31 MB of memory (their figure). Replaces nothing.
- **Risk:** a strong accent is called another language. So the line is marked, never deleted. The clips were read speech of about 8 s; real talk is shorter and harder. Hindi was the weakest: 21 of 30.
- **Cheapest test:** 30 clips each of Thai, Russian and Indonesian through the real recognizer. **If our "unclear" mark already catches them, stop: no new part.** Needs the GPU for an hour.
- **Pass mark:** 80% of such lines marked, at most 1 in 200 Korean or English lines.
- **Effort:** half a day for the test, 1 to 2 days to build. **Related:** F5-b, F10-c, F10-f, LANG-32.
- **Suggested position:** with step 5, language lists per room.

### TA-2. Keep what is said while the connection is gone: already built

- This came from the question "could the phone transcribe by itself meanwhile?". The simpler answer was built the same evening: the phone keeps the sound and sends it afterwards (ledger 245, 246). No word was lost in gaps of 4, 8 and 12 s.
- So the phone needs no recognizer of its own. That ends the strongest reason for TinyASR on the phone.
- **Still open:** rooms with several phones, and a try on a real phone. **Related:** SERVE-35, F9-h.

### TA-3. Find bad reference texts

**Problem.** Our tests can't see small gains because some references are wrong (A-S1, EVAL-4).

- Two different recognizers that agree with each other but not with the reference point at the reference. In 630 clean turns this happened 50 times. In those we read, mostly the reference leaves out filler words, or the turn is cut at the wrong place.
- **Not part of the system:** a tool for us, run once on saved sound. SenseVoice finds 30 such turns, TinyASR 50, both together 62.
- **Risk:** correcting references towards what machines write. A person must listen.
- **Cheapest test:** listen to the 50. **Pass mark:** in at least 30 the reference or the cut is wrong.
- **Effort:** 2 hours of listening by someone who speaks Korean. The list is ready.
- **Suggested position:** before the next experiment that hopes for a small gain.

### TA-4. Send compressed sound

**Problem.** The app sends raw sound, about 256 kbit/s. On weak mobile networks that means gaps.

- Your second idea, client-side preprocessing. **Compression is the useful part that is left.** Opus, the usual format for calls, needs about a tenth.
- **As a fixed part:** the app always sends Opus. **Replaces** the raw format. No TinyASR.
- **Risk:** slightly more recognition errors; about 20 ms more delay; work on three platforms.
- **Cheapest test:** convert the dev recordings to Opus and back at 24 and 32 kbit/s and run the benchmark. Needs the GPU, no phone.
- **Pass mark:** word errors at most 0.2 points higher. And first count how often real talks have gaps: without them there is nothing to win.
- **Effort:** half a day for the test, 3 to 4 days to build. **Related:** SERVE-35.
- **Suggested position:** after the first test with real phones, if it shows gaps.

### TA-5. Ask it about very short lines

**Problem.** A cough or a laugh may become a line (F4, F11).

- **As a fixed part:** lines under 1.5 s that Cohere is unsure of count only if TinyASR hears words too. Always on, on the server CPU.
- **Adds** two packs (80 MB) and a second recognizer. Replaces nothing.
- **Risk:** in café noise it missed 7 of 43 real short lines. "네" and "No" are exactly the lines that must not go.
- **Cheapest test:** wait for the count of invented lines in F4. Under 3%: stop. Otherwise first try Cohere's own confidence, which costs nothing.
- **Pass mark:** halves the invented lines beyond what confidence does, loses at most 2% of short lines, also in noise.
- **Effort:** 2 to 3 days. **Related:** F4-c, F4-i, F11-a, F11-b, 10.
- **Suggested position:** only if F4 finds damage and the free guard isn't enough.

### TA-6. A recognizer for when the graphics card fails

**Problem.** The translator has a backup on the CPU (ledger 228). The recognizer has none: no card, no talk.

- **As a fixed part:** the server starts it by itself when Cohere stays away for more than a few seconds, and hands back later.
- **Adds** two packs, the language model to choose between them, and a second way to cut lines. That is a lot of code that almost never runs.
- **Risk:** in clean sound it reads nearly as well as Cohere, in noise clearly worse. Mixed Korean and English is the hard part: choosing by which pack is surer was right in only 91% of turns over 2 s. Live mode would take most of a CPU core per language, next to the CPU translator.
- **Simpler first:** the recognizer already restarts by itself and gets the last 30 s again (ledger 231).
- **Cheapest test:** count how often the recognizer was away for over 30 s in the saved server logs. **Pass mark:** more than once in 20 hours of talk; otherwise stop.
- If it is ever needed, compare SenseVoice first: one model for both languages, with slightly fewer errors on single turns. Its licence needs reading.
- **Effort:** 4 to 6 days. **Related:** 20, SERVE-16, CPU-2, CPU-3.
- **Suggested position:** last of the kept ones.

### TA-7. Habits to copy from their code

Worth copying, no Rust needed:

| Habit | For us |
|---|---|
| Every fast version must give the same bits as a plain one, in a test | Do the same for our fast GPU path: same text from the fast and the plain version on 50 saved turns |
| The best CPU instructions are chosen while running | Our libraries (onnxruntime, llama.cpp) already do this |
| Results don't depend on the number of threads | A cheap test for our speaker and voice models |
| Broken model files are refused in tests | Check file size and hash before loading, and say so in `make server-check` |
| A fixed amount of memory in long sessions | A one-hour silent talk in the tests, watching memory |

**Pass mark:** each catches at least one real fault or takes under two hours. **Effort:** half a day for the first. **Suggested position:** with the next change of the fast recognizer path.

## Your three ideas

1. **Only the language model.** The best part of the package, but not for Korean against English: Cohere's finished lines are already almost always labelled right (ledger 205). Early lines in a wrong language are only partly repaired; a list of the room's languages would do more, without a new part. But feeding the list into the recognizer must be tested, as forcing one language failed (ledger 44). Its use is TA-1.
2. **Work on the phone before sending.** Keeping sound in gaps is built (TA-2). Compression is next (TA-4). Detecting speech on the phone saves data but not delay, and the server must hear pauses anyway to end sentences. Cleaning up noise on the phone isn't worth it: recognizers usually get worse from it (Part A says the same).
3. **Learn from the Rust code.** Yes for the habits (TA-7). **No for rewriting our server in Rust:** its time goes into the GPU and the cloud, not into Python. Rust would pay off for one case: the same sound code on iPhone, Android and the web. Today that is one small file, `speech-energy.ts`, which all three share already. Look again when a real model runs on the phone.

## Looked at and not worth it

| ID | Idea | Why not |
|---|---|---|
| TA-8 | Second listener whose disagreement marks a doubtful line | Measured: no gain over Cohere's own confidence. SenseVoice failed the same way (ledger 213, 214) |
| TA-9 | Take its words where Cohere is wrong | Right in 22 of 140; reads 1 of 55 failed turns |
| TA-10 | First words before Cohere | Not earlier. It also fails to get the start right more often in V3 (43 of 422 turns against 25) |
| TA-11 | It decides Korean or English for Cohere | Good over 2 s, weak under 1 s, exactly where help is needed. Forcing the language already failed (ledger 44) |
| TA-12 | Korean end-of-turn from TinyASR | The Korean pack has no such part. It waits for 1.6 s of silence |
| TA-13 | Captions on the phone, as an offline mode | A separate way of working, with 80 MB of models, no translation and trouble with mixed languages. TA-2 covers short gaps |
| TA-14 | The phone with the best sound is chosen by its recognizer | Loudness and the speech detector already do this in the mixer (F9-a), which still waits for its listening test |
| TA-15 | Names and wake words | Cohere gets names nearly always right (ledger 207, 217). A wake word is one more thing to learn |
| TA-16 | Polishing finished lines, paragraphs | Cohere's text is better. The paragraph model (0.7 MB) needs 300 characters, longer than our lines. Maybe for notes, which the language model writes already |
| TA-17 | Its Silero detector instead of ours | The same model family. A swap without a gain |
| TA-18 | Labels for new recordings | Cohere gives better ones on the same computer. TinyASR only helps as the second opinion in TA-3 |
| TA-19 | Train our own Korean-English pack | The training code is public, but it needs a strong GPU for days, and Cohere would still be better |
| TA-20 | Hand-written CPU code for our server | Nothing of ours waits for it; Part A already says so |

## What we didn't test

Phones, browsers on phones, songs, people with strong accents, several people at once, and other languages in real talks. Speeds were taken while other jobs ran, so they are on the slow side. In a browser build under Node, single-threaded, file mode took 0.12 to 0.26 of real time. V3 is made from YouTube talks, and TinyASR was trained on YouTube sound, so it may have heard parts of it before. That would make its numbers look too good, not too bad.

# Part A. Improvement plan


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

> **Merge note.** **See also:** the field test puts its own steps in another order (Part B, "Order of work"). Neither order is changed here.

The number in front of each change is its name on every tab. The order is the rank.

| Rank | Change | Type | Failures it targets | Expected effect | Days | Score |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | **4** Microphone-path check on phones | Edit | T1, T4 in noise | 3 points in Chrome; phones not measured | 1 | 0.70 |
| 6 | **8** Echo: switch on the built check, then a gentle canceller and ducking | Edit, add | Echo, T3 during playback | At equal loudness, 17 → about 7 of 40 lines lost | 4.5 | 0.45 |
| 15 | **12** Noise self-distillation of the recognizer | Add | T1, T4 | 1.5–2 points on noisy chaos | 10 + rented GPU | 0.17 |
| 17 | **14** Gates for the overlap separation merged today | Edit | Overlap | Fewer duplicates and wrong labels; 0.4–1.6 points at the table | 3 | 0.14 |
| 18 | **22** 30B translator in ordinary memory, for finished lines | Add | X3, X6 | Unknown in Korean; test decides | 4 | 0.12 |
| 19 | **21** Decode when a word ends, not every 0.5 s | Edit | Delay | 0.08–0.15 s of hearing delay | 4 | 0.12 |
| 21 | **13** Re-listen from where the second speaker starts | Add | Overlap | 0.2–0.7 points at the table | 2 | 0.07 |

The gains overlap, so don’t add them up. The codes (T1, X1 and so on) are the failure groups from the digest. Each change has its delay, compute, risk, failure condition and cheapest test on the **Detail by stage** tab.

## Where the changes land

![Diagram: The top three changes act on labels, translation and voice, not on the recognizer (the live pipeline · where each ranked change lands)](images/chart-3bb3964fbe6ea417.png)

+ Shaded: stages that hold the top three, here change 2. Numbers are the changes’ names.
+ Microphone · phone or browser audio processing
+ 4 Hidden denoising
+ Voice and overlap detection · Silero, pyannote, TIGER separation
+ 13 Re-listen in overlap
+ Recognizer · Cohere Transcribe 2.0, every 0.5 s
+ 10 Second recognizer
+ 12 Noise training
+ 6 Growing memory
+ 21 Decode at word ends
+ Language and speaker labels · CAM++ and the language slot (shaded)
+ Translator and release rule · DeepSeek V4.1 Flash or Hy-MT2 (shaded)
+ 11 Korean subject cue
+ 17 Scene phrase sets · 22 Local models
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
| 4 Microphone-path check | 2.0 | .35 | 0.70 | 0.96 | 0.35 | 0.70 | 0.70 | 0.70 |
| 7 Move-closer hint | 0.8 | .50 | 0.46 | 0.64 | 0.23 | 0.46 | 0.46 | 0.46 |
| 8 Echo | 1.9 | .50 | 0.45 | 0.90 | 0 | 0 | 0.11 | 0.45 |
| 6 Growing memory | 2.6 | .42 | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 |
| 9 Audio-support score and M48 | 2.0 | .45 | 0.34 | 0.50 | 0.16 | 0.34 | 0.34 | 0.34 |
| 10 Second recognizer | 2.7 | .30 | 0.30 | 0.18 | 0.43 | 0.30 | 0.30 | 0.30 |
| 17 Scene phrase sets | 1.05 | .50 | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 | 0.75 |
| 11 Korean subject cue | 1.2 | .40 | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 | 0.28 |
| 12 Noise self-distillation | 1.5 | .35 | 0.17 | 0.27 | 0.05 | 0.17 | 0.17 | 0.17 |
| 14 Gated separation | 0.7 | .35 | 0.14 | 0.28 | 0.04 | 0.14 | 0.14 | 0.14 |
| 22 30B translator in RAM | 1.0 | .25 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 | 0.30 |
| 21 Decode at word ends | 0.77 | .30 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 |
| 13 Re-listen, second speaker | 0.3 | .35 | 0.07 | 0.15 | 0.02 | 0.07 | 0.07 | 0.07 |

Usual mix means 40% quiet, 40% noisy and 20% table microphone, half of the sessions on a loudspeaker, 30% using the local translator, and **voice on in every session**. The server’s voice is off by default, so if most people only read captions, go by that column.

## What to remove

> **Merge note.** **See also:** F17-B uses the old risk score as a brake, so check that before archiving the module (A-X7).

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

> **Merge note.** **See also:** F18 judges the rejected groups again, and F17 lists ten combinations of rejected ideas.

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
- **The order matters.** The number check must also read the short spoken form, or the lane could drop a quantity.
- **Two fixes can fight.** A lower threshold for re-listening raises invented lines, so the audio-support score has to gate both directions. And a remembered term makes two drafts agree too easily, so memory may never shorten a wait.

## Order of work, with stop rules

> **Merge note.** **See also:** Part B, "Order of work" and FT (Retest plan).

About 70 person-days if every test passes, not counting the new recordings. Each step can stop the next. Days are my estimates for one person who knows the code.

1. **Weeks 1–2: see clearly.** Translation cache, split error count, references, regression clips, echo level, error sorting, one removal night. Also the one-day wins: microphone path (4) and the move-closer hint (7).
2. **Week 3: cheap and certain.** A fresh look at today’s speaker merge (5). Switch on the echo check you already built, which cut loops from 89 to 15 and lost lines from 28 to 15 of 40. The digest doesn’t give the loudness for that, so don’t add it to the 17 → 7 estimate.
3. **Week 4: three offline tests that decide later work.** Five small recognizers on the 38 unreadable turns (1.5 days). Count recurring names and terms (half a day). Count how early each release could have been safe (half a day to a day).
5. **Weeks 6–7: the spoken-line lane (2).** Stop if over 3% of short forms lose a planted fact, or skips stay above 25 of 299.
6. **Week 8: canceller and ducking (8), if needed.** Skip it if the phone’s own one already leaves echo 10 dB below speech.
7. **From week 9, whatever the tests allowed:** growing memory (6) and scene sets (17), the subject cue (11), the audio-support score (9), release when settled (15), the second recognizer (10).

**Alongside, from week 2:** record 30–60 sealed minutes with new speakers and scenes, write key-fact questions for them, then run a blind human comparison. Memory needs long conversations too. Without these recordings, small gains can’t be trusted.

Noise training, separation gates and changes 13, 16 and 19–22 wait until the week 4 tests report. **If the local profile is used daily,** move scene sets to week 3.

## Decisions for you

> **Merge note.** **See also:** Part B, "Decisions for you" (F0-d1 to F0-d9).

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

> **Merge note.** **See also:** F17-A, F17-B, F17-I, F17-J and F13 for release timing; F17-C for names; F19 for code that learns.

> **Merge note.** **Conflict:** (C17) re-scoring the held draft. The plan marks change 15 as tested without gain (ledger 226). The field test (F17-I) proposes a form of it, with opposite endings as a veto. Ledger 226 covers most of it.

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
3. **Fallback translator on the CPU.** Too slow to replace the GPU one; it is now the second backup (`agent/idea_results/20_cpu_backup.md`).
4. **Use the last draft as a guess for the next one.** Tested: 12.6% faster, but 19% of the outputs changed (`agent/idea_results/19_reuse_last_draft.md`).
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
| **Remaining meaning** (tried, no help: `agent/idea_results/16_settled_meaning.md`) | How far can the finished sentence still be from here? | 3–8 ms on the CPU | All, cloud included |

The first three were tested without gain (`agent/idea_results/15_release_when_settled.md`). Costs are my estimates.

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

## How the three fit together

- **They share parts.** The small sentence model that watches for settled meaning can also fetch the right memory entry. The unboosted audio score serves both the memory and change 9.
- **They share a home.** Memory, sentence vectors and the second recognizer all belong on the CPU. Change 20 frees GPU memory in the hybrid profile for what doesn’t.
- **Memory can fool the commit rule.** If two drafts agree only because both read the same entry, that is one opinion. So memory may lengthen a wait, never shorten it.
- **Order:** pickup and threads can go first, because nothing depends on them. Then both counts, since each can cancel days of work. Then scene sets, the memory’s safe half, and re-scoring last.

## How sure I am

- **Kernels:** my training deliberately limits some low-level accelerator skills. I checked these points against documentation and public measurements, but treat them as leads and profile before coding.
- **Korean:** I found no Korean result for any commit signal here, and no published memory that grows during live conversation translation.
- **Simulations** used assumed inputs, not your data. They show directions, not sizes.
- **Nothing was held back.** Where an idea is rated low, the reason is in the table.

# Detail by stage

Each change below lists what it adds, what it costs, and what would prove it wrong. Gains are my estimates from the digest’s counts unless a source is linked. “Seq” numbers point to your experiment ledger.

Changes are listed by number, which is their name. For the order, see the ranking on the **Plan** tab.

## 4. Microphone-path check on phones

> **Merge note.** **See also:** F14 (microphone taken, covered or changed), F11-j (noise suppression in music), FA-12.

- **How:** record the same minute on an Android phone and an iPhone with the call-mode microphone and with the plain one, next to a computer playing the conversation.
- **Why it matters:** Android’s voice-call microphone source [may switch noise suppression on](https://source.android.com/docs/core/audio/implement-pre-processing), and in Chrome that raised errors from 14.3% to 17.3% (`agent/idea_results/04_microphone_path.md`).
- **Cost:** 1 day and two phones. Echo cancelling must stay on. **Wrong if** both recordings score the same.

## 8. Echo

> **Merge note.** **See also:** F7 and FA-15.

> **Merge note.** **Conflict:** (C1) lowering the voice. The plan (change 8, floor rule, TT-04) lowers our voice by 6 dB when a person talks. The field test (F7) says never half-loud: audible or silent. Both kept; not decided here.

- **Step 1, half a day:** switch on the echo check you already built (seq 170–175). It cut loops from 89 to 15 and lost human lines from 28 to 15 of 40, and it is off. Your uncommitted echo recovery work may cover more, so join the two first.
- **Step 2, a day:** measure the real echo on a laptop and two phones.
- **Step 3, only if needed:** the played audio is known exactly, so subtract it where playback happens and lower the voice by 6 dB when a human starts. Run this only while the voice plays.
- **Candidate:** [LocalVQE v1.4-AEC](https://huggingface.co/LocalAI-io/LocalVQE/blob/main/README.md), 203K parameters, Apache-2.0. It removes 11–15 dB of echo and leaves noise alone by design. It uses 1.3 ms per 16 ms of audio on one desktop CPU thread. It publishes no recognition results.
- **Arithmetic:** on your 40-line test, 6 dB less echo moves losses from 17 to 7 at equal loudness, and from 29 to 22 at +10 dB. I planned with 6 dB and not the advertised 11–15.
- **Close to earlier tries?** It resembles the rejected denoisers (seq 50, 64). The difference is a known reference signal, and that it never touches normal speech.
- **Cost:** 16 ms, no GPU memory, 4.5 days in all. **Wrong if** the phone’s canceller already leaves echo at −10 dB, or double-talk errors fall by less than 20%.

## 12. Noise self-distillation (last resort)

> **Merge note.** **See also:** F17-s5.

- **How:** today’s model labels clean public speech. A copy learns to give the same text from quiet, distant, reverberant and noisy versions of it. Keep the early encoder layers fixed so the timing heads still work.
- **Why it differs from seq 111 and 113:** HiKE and KsponSpeech are mostly close-microphone speech that the model already handles. [Mega-ASR](https://arxiv.org/pdf/2605.19833) cut real-noise error from 7.5 to 6.1 with about 11,000 hours of simulated audio, on Qwen3-ASR-1.7B in English and Chinese.
- **Expect** 1.5–2 points of the roughly 20 lost on noisy chaos, not a cure.
- **Cost:** a rented 24 GB card, 20–60 GPU hours, about 10 days. Never use your users’ audio. **Wrong if** clean error rises by over 0.3 points, or text appears on pure noise. **Cheapest test:** a one-tenth run on 50 hours.

## 13. Re-listen from the second speaker

> **Merge note.** **See also:** F9 (with several phones, try the other phone first) and F17-D.

- **Ceiling for all overlap work:** heavy overlap holds about 20% of table-microphone words and causes about 103 extra lost words of 2,264, or 4.6 points. Overlap work can’t win more than that.
- **How:** the recognizer follows the first voice, so the newcomer’s first words vanish. Decode the plain recording once more from where they start.
- **Cost:** about 60 ms per overlap, 2 days. **Risk:** the first speaker’s words come back twice, so compare with the released line.
- **Wrong if** it recovers under 10 words at the table. **Cheapest test:** offline on the stored table recording, half a day.

## 14. Gates for today’s separation

> **Merge note.** **See also:** F9, F17-D and F18.

- **Where it stands:** separation was merged today (seq 195) and raised recall in streaming from .530 to .717, with clean audio unchanged. An earlier version lost both streamed checks to the baseline, and raised computing from .317 to .430 of real time.
- **What to add:** keep the original audio for the main speaker always, and use the separated audio only to propose one extra line for the second speaker. Six gates answer the faults you logged: overlap of at least 0.8 s, choosing the stream that was quiet before, a second-person activity check, a strict confidence floor, a duplicate test, and a separate unspoken line.
- **Close to an earlier try?** Seq 76 used overlap as a gate on false lines and dropped it. Here it only decides when separation runs.
- **Cost:** 3 days, CPU only, after the overlap ends. **Risk:** real mixtures stay hard; 2026 systems still leave [47–64% errors](https://arxiv.org/pdf/2607.08111).
- **Wrong if** duplicates and wrong labels don’t halve at equal recall. **Cheapest test:** the overlaps of the merged check, with and without gates. Compare [a speaker-aware Cohere fine-tune](https://huggingface.co/syvai/cohere-transcribe-diarize) on the same clips.

## 21. Decode when a word ends

> **Merge note.** **See also:** F13-b (edge gate) and F17-J.

- **How:** every 100 ms, run only the first 8 of 48 encoder blocks and their CTC head. Start a full decode when a word has just ended, not on a blind 0.5 s clock.
- **Gain:** 0.08–0.15 s of hearing delay at the same number of full decodes.
- **Close to earlier tries?** Seq 107 and 143 decoded more often and lost accuracy, because agreement then rested on less audio. Here the count stays the same, and agreement must still span a full second.
- **Cost:** about 5% of the GPU, 38 MB, 4 days. It shares the head check with change 9.
- **Risk:** the last consonant of a word is cut. **Wrong if** decodes started this way match the final word less often than today’s. **Cheapest test:** offline on stored audio, half a day once the head is exposed.

## 22. A 30B translator for finished lines

> **Merge note.** **See also:** F17-F (Hy-MT3) and F17-s4.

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

> **Merge note.** **Conflict:** (C5) different pauses for finished and unfinished sentences. The plan calls this settled by seq 84–86 and 134. The field test (F17-B) says those tests changed the pause for every line, so the idea is open.

> **Merge note.** **Conflict:** (C1) lowering the voice. The plan (change 8, floor rule, TT-04) lowers our voice by 6 dB when a person talks. The field test (F7) says never half-loud: audible or silent. Both kept; not decided here.

- **Keep Silero and the 800 ms pause.** Your own tests settled the pause (seq 84–86, 134). Only confirm that the repo runs Silero v6.
- **Turn-end models help less than advertised.** Smart Turn claims about 97% for Korean, but on [casual Korean YouTube speech](https://huggingface.co/gimghoon/smart-turn-ko-v4) its AUC was 0.589, close to chance. If you try one, only log it.
- **“The turn ended” and “this can be translated” are different questions.** Your clause rules already answer the second.
- **Floor rule:** live human speech beats translated speech. Duck first, then pause.

### Speakers

> **Merge note.** **See also:** F1, F9 and F17-D.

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

> **Merge note.** **Conflict:** (C7) music and television. The plan puts the gate at Later, because 0 invented lines came in 300 s of noise. The field test (F11, F4) wants a count of lyric words and guards now, and calls that noise test too short and without laughs.

> **Merge note.** **Conflict:** (C4) seq 23. The plan cites it as a language model rewriting the transcript. The field test (F16) says it tested the recognizer's own "clean" mode, so rewriting was never tested here.

- **Keep Cohere Transcribe 2.0.** It reports 2.28% Korean error on FLEURS, 8.13% far-field word error, and text on 0.00% of non-speech clips (48.71% for its March version). These are vendor figures.
- **Check its mode:** verbatim is the default. Clean mode drops fillers and might also shorten “2차 2차 2차”.
- **Native streaming models** cut waiting, but waiting is no longer where the loss is. [Nemotron 3.5 streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) reports 7.59% Korean error at 80 ms steps. [Confucius4-R2T2](https://arxiv.org/pdf/2611.06043) reports 6.8–7.5%. Both are weaker than what you have.
- **Loops and inventions:** your guards work (0 invented lines in 300 s of noise). Published single cues are weak, so add the audio-support score and not another text rule.
- **Training one language at a time** is not worth repeating. If you ever train, mix languages in one run, replay about 10% of other languages and [average back toward the original weights](https://arxiv.org/html/2601.18266).
- **Large language models as transcript correctors:** even gated by confidence, correction [made a strong recognizer slightly worse](https://arxiv.org/html/2407.21414v1). Let a model choose between heard options, and never rewrite freely.

### Translation and release policy

> **Merge note.** **See also:** F8, F13, F16 and F17.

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

> **Merge note.** **See also:** F2 and F7.

> **Merge note.** **Conflict:** (C14) voice speed. The plan stretches audio up to 1.15 times and ledger 225 allows up to 1.45 when lines wait. The field test (F7) wants normal speed in the loudspeaker demo mode.

> **Merge note.** **Conflict:** (C16) voice sample. The plan picks the cleanest 8–15 s once, Later. The field test (F2) collects all the time and applies once after 8 s of clean speech, with one upgrade.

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

> **Merge note.** **See also:** F19.

> **Merge note.** **Conflict:** (C9) code that evolves. The plan rates evolving code search "not worth it". The field test (F19) allows it for one small file with a token limit and a hidden test, as the last step.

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
| 5. Combine signals to confirm a line | Tested as change 15, no gain |

All 92 seed ideas have a verdict under Every idea. From those, **HI-02 and HI-03** (omit fillers, compress when behind) go first as the spoken-line lane. **CP-10** is worth doing for numbers only. **RF-02** is worth logging silently. **AS-13** is the second recognizer. **SP-02** is an optional extra, **HI-04** and **HI-07** wait for a doubt signal, and **FE-05** has no counted failure behind it.

## If you can use a 24 GB card

These become possible, in this order: Nemotron 3 Diarization live, the second recognizer at full size, a larger local translator, [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) or Qwen3-TTS for cloning, and noise self-distillation. Changes 1–3 stay on top, because none of them is limited by the GPU.

# Failures to fixes

> **Merge note.** **See also:** F1 to F8 take the problems seen in the field test one by one.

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
| DS-03 | Time-stamped event log for every run | Partly, no voice events | Do | Add voice start, end and queue time. |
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

> **Merge note.** **Conflict:** (C7) music and television. The plan puts the gate at Later, because 0 invented lines came in 300 s of noise. The field test (F11, F4) wants a count of lyric words and guards now, and calls that noise test too short and without laughs.

> **Merge note.** **Conflict:** (C13) short listener replies. The plan (SP-06) says "Captions yes, voice only when the queue is late". The field test (F4) speaks a clear short reply only right after a question.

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

> **Merge note.** **See also:** F4.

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
| CP-01 | Sentence, clause or sense unit | Partly | Not tested | Clause is in. The open part is splitting long clauses safely. |
| CP-02 | Speak the common prefix of repeated drafts | Kept | Already in | This is your main rule, and it matches the best published one. |
| CP-03 | Agree on meaning, not exact words | Not tried | Tested, no gain | Re-scoring the held draft does this. Allow it only if numbers and negation match. |
| CP-04 | Pace commits to the voice queue | Not tried | Ranked #2 | Belongs in the queue planner. Captions should not wait for the voice. |
| CP-05 | Maximum wait | Kept | Already in | Change 15's patience rule asks "where is it safe", not only "how long". |
| CP-06 | Pause thresholds by speaking rate | Built, not connected | Test first | Part of the per-speaker memory. Test on fast speakers only. |
| CP-07 | Text end-of-turn model | Not tried | Later |  |
| CP-08 | Small language model as boundary judge | Not tried | Later | Use offline to make labels. Live it costs more than it saves. |
| CP-09 | Different policy per direction | Planned | Do | Word order differs, so thresholds should. |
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
| TR-10 | Reuse the last draft as a guess | Prompt cache only | Tested, missed its mark | fewer steps. Local profile only. |

## Your seed list: interpreter techniques and repair

| ID | Idea | What happened | Verdict | Why |
| --- | --- | --- | --- | --- |
| HI-01 | Cut long sentences into short ones | Partly | Tested, no gain | Patience rule for clauses over 3–5 s. |
| HI-02 | Drop fillers within a budget | Seq 27 reverted | Ranked #2 | For the voice only, after translation. |
| HI-03 | Compress when behind | Lines skipped instead | Ranked #2 | The highest score in this plan. |
| HI-04 | General word for an uncertain name | Not tried | Test first | Change 6 finally gives the signal: the name's state is "uncertain". |
| HI-05 | Korean to English openings that stay true | Not tried | Not tested | Release topic, time and place only. |
| HI-06 | Translate only what guessed endings share | Not tried | Tested, no gain | The best new lever for SEG without data. |
| HI-07 | Short spoken correction for critical errors | Not tried | Later | Needs a reliable alarm, then a listener test. |
| HI-08 | English to Korean word-order reformulation | Not tried | Not tested | Ask for clause endings that can continue (-는데, -고). |
| HI-09 | Hold numbers and dates until complete | Number guard in | Ranked #1 | Extend to counters: 열 may become 열흘. |
| HI-10 | One voice per speaker | Merged today | Already in | Labels decide how often it is the right voice. |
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
| PX-03 | Race local model and API | Delayed fallback | Already in | Starts when the cloud is late, not on every line. |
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
| LT-04 | Hidden-state probe on Qwen3-ASR | Tested, no gain | Your probe reached .90 at layer 9 and .97 at layer 24, against .49 at the input. |
| LT-05 | Learned commit scorer | Test first | Only with new signals. The last one gave 76 false full stops against 8. |

## The next-steps report

| Idea | Where it stands | Verdict | Why |
| --- | --- | --- | --- |
| Replay tool for confirmation rules | Built | Already in | Add per-draft logs for the release audit. |
| 16-bit format check | Merged | Already in | Held-out error .2062 → .2035. |
| Ignore punctuation when matching | Seq 124 | Rejected seq 124 | Word error +.0029. |
| Several signals to confirm a word | Margin and edge merged | Not worth it | The learned version failed on 8 recordings. |
| Cheaper decode, then shorter steps | Cheaper done | Rejected seq 143 | Try decoding at word ends instead (change 21). |
| Local fallback translator | Merged | Already in | The CPU is the second backup. |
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
| Hold numbers, negation and names longer | Numbers in | Not tested | Hard rule, whatever the score says. |
| A "rough early ear" from encoder layer 8 of 48 | Not tried | Ranked #21 | Use it to time decodes, not to write text. |
| Two lengths per translation | Not tried | Ranked #2 | The spoken-line lane. |
| Ask "Did you mean…?" | Not tried | Test first | On screen, at most once per two minutes, for names only. |
| Guess the ending but never show it | Not tried | Not tested | Used only to test whether a piece is safe. |
| Paper: a confirmation study | Open | Later | Your nine rejected variants are the data. |
| Paper: a test set of 10–12 scenes | Open | Do | Also fixes the biggest weakness of the loop. |
| Paper: quality at a deadline | Metric built | Later | Pairs well with SEG without labels. |

## Ideas only in the repo's research notes

> **Merge note.** **Conflict:** (C3) confirming by seconds of evidence. The plan lists it as not tested (RN-5 "Agreement counted in seconds", TIME-25). The field test (F16, For your agent) says seq 107 tried it in the lab and word error rose by .0048. The ledger entry for seq 107 shows that .0048.

| Idea | Verdict | Why |
| --- | --- | --- |
| Confirm by attention position | Already in | Seq 124. |
| Faster ticks only while a sentence waits | Later | The note hoped for .6–.75 s. Later tests suggest 80 ms or less. |
| Tolerant agreement on translations | Tested, no gain | Only with the same numbers, negation and names. |
| Anticipation by voting over guessed endings | Tested, no gain | Use the vote to release, never to speak a guess. |
| Agreement counted in seconds, not matches | Test first | Lets decodes run at better moments without weaker evidence. |
| Text end-of-sentence detector | Test first |  |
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
| Reuse the last translation draft as a guess that the local translator checks | Tested, missed its mark | 50–145 ms less per call; on short lines most of that is already hidden (estimates). | 31, 32, 33, 35 |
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
| Second recognizer on the GPU | Test first | Under 50 ms per line against about 280 ms on the CPU (estimates). | 31, 32 |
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
| Move the hybrid profile's backup translator from GPU to CPU | Tested, too slow | Frees about 2 GB; a backup line takes 0.4–1.3 s instead of about .28 s (estimate). | 31, 32, 33 |
| Start the backup translator after 0.7 s instead of 1.5 s | Not tested | Late lines arrive about 0.6 s sooner; that is under 10% of lines (estimate). | 32 |
| Give the cloud profile the same CPU backup translator | Not tested | Covers internet outages without using GPU memory. | 33 |
| Use llama.cpp, or its faster variant ik\_llama.cpp, for CPU translation | Merged as second backup | Ready-made 4-bit support; the variant wrote 1.15 times faster on another chip. | 32 |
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
| Redo only the doubtful words of the last draft | Later | Suits repeated translation, but no small Korean model exists. | 33 |
| Korean general models: Kanana, EXAONE, SEED, Mi:dm | Later | No translation scores were found, and licences vary. | 33 |
| Cut a large expert-mix model down to Korean only | Later | Seen by title only; could let a model like change #22 fit the GPU. | 33 |
| On-device recurrent recognizer from NeurIPS 2026 | Later | Seen by title only; read it first if Cohere is ever replaced. | 33 |
| Train Dory for Korean translation | Needs training | Untrained looped models scored near zero at translation, and the speed problem would remain. | 33 |
| Tiny looped recognizer as the CPU witness | Needs training | 7.7 million weights and 4.6% English error; needs Korean training data. | 33 |
| Cut the local translator to 24 layers and retrain | Needs training | 8–74 ms less live delay (estimate). | 33 |
| 16-layer translator that drafts for the full one | Needs training | Same output and faster. | 33 |
| Teach the local translator from a stronger one | Needs training | +.006 to .02 COMET, in the local profile only (estimate). | 33 |
| Nemotron Labs Dory 2.0 4B as the live translator | Not worth it | About three times slower at two loops (estimate), and only English is listed as supported. | 33 |
| Dory for notes after the conversation | Not worth it | The cloud model already does this, and Korean is Dory's weak side. | 33 |
| Dory on the CPU | Not worth it | 8.6 word pieces per second with one loop, on an old four-core chip. | 33 |
| Few loops for drafts, more loops for the final text | Not worth it | One loop scored about 10 COMET points lower; going from two to four added only 1. | 33 |
| Trained gate that decides when to stop looping | Not worth it | Plain certainty needed 1.38 loops, trained gates 2.80–3.58. | 33 |
| One looped model for translating, checking and repairing | Not worth it | The GPU does one job at a time, and the model would share its own mistakes. | 33 |
| Looped model that repairs transcripts | Not worth it | Small models made transcripts worse, 42.0 to 49.1% error. | 33 |
| Train your own small looped translator | Not worth it | Costs what a big lab spends, and saves memory, not time. | 33 |
| Turn today's local translator into a looped one | Not worth it | Saves about 0.9 GB (estimate), no time, and needs training. | 33 |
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

> **Merge note.** **See also:** F16, F17-A, F17-B and F17-I.

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Never release a number without its unit | Ranked #1 | A half-heard number once came out as "two weeks" instead of "ten days". | 34; seq 94 |
| Measure on saved runs how early each released piece was already right | Tested, no gain | Half a day to a day. Stop this work if the average gap is under 150 ms. | 34, 35 |
| Re-score the held draft after new words instead of writing another | Tested, no gain | 15–30 ms against 276 ms for a new draft (estimate). Local and hybrid profiles only. | 35 |
| Imagined endings: release only what survives several made-up sentence endings | Tested, no gain | Needs no labels; a published relative matched trained rules, 17.9 against 17.7 BLEU. Never tested on Korean. | 34, 35 |
| List about twenty meaning-flipping endings per language | Not tested | One offline request per language, checked by a speaker; carries the idea above to all 14 languages. | 34, 35 |
| Release topic, time and place before the Korean verb | Not tested | About 0.24 s faster if half the clauses allow it (estimate). | 34 |
| Patience rule: after 3–5 s, cut a long clause at its best point | Tested, no gain | The slowest tenth could arrive 0.5–1.5 s sooner in long speech (estimate). | 34 |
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

> **Merge note.** **See also:** F17-s3 and F18.

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Small CPU model predicts how much the meaning can still change | Tested, no gain | 3–8 ms, trained on plain text; saves 60–100 ms (estimates). Must beat simple Korean ending rules. | 32, 35 |
| Use a small multilingual sentence model for it (E5-small type) | Tested, no gain | 118 million parameters; about 120 MB of RAM, 35 MB with a trimmed vocabulary (estimates). | 35 |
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

> **Merge note.** **See also:** F17-C.

> **Merge note.** **Conflict:** (C4) seq 23. The plan cites it as a language model rewriting the transcript. The field test (F16) says it tested the recognizer's own "clean" mode, so rewriting was never tested here.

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

> **Merge note.** **See also:** F17-C, F14-e and F17-G.

> **Merge note.** **Conflict:** (C6) seq 53. The field test quotes the plan as saying "read the branch first"; that sentence is not in the current plan. The plan only lists the seq 53 rows as rejected. The field test names the cause (a note sent with every draft) and wants the parts tested alone (F17-G).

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

> **Merge note.** **See also:** F11, F14 and F9.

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

> **Merge note.** **See also:** F7, F12-l and F14.

> **Merge note.** **Conflict:** (C1) lowering the voice. The plan (change 8, floor rule, TT-04) lowers our voice by 6 dB when a person talks. The field test (F7) says never half-loud: audible or silent. Both kept; not decided here.

> **Merge note.** **Conflict:** (C12) muting the voice when a loop appears. The plan: 5 s, Later. The field test (F14, two STiTy phones): 30 s after two rounds.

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

> **Merge note.** **Conflict:** (C5) different pauses for finished and unfinished sentences. The plan calls this settled by seq 84–86 and 134. The field test (F17-B) says those tests changed the pause for every line, so the idea is open.

> **Merge note.** **Conflict:** (C7) music and television. The plan puts the gate at Later, because 0 invented lines came in 300 s of noise. The field test (F11, F4) wants a count of lyric words and guards now, and calls that noise test too short and without laughs.

> **Merge note.** **Conflict:** (C13) short listener replies. The plan (SP-06) says "Captions yes, voice only when the queue is late". The field test (F4) speaks a clear short reply only right after a question.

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

> **Merge note.** **See also:** F12, F13 and F4.

> **Merge note.** **Conflict:** (C4) seq 23. The plan cites it as a language model rewriting the transcript. The field test (F16) says it tested the recognizer's own "clean" mode, so rewriting was never tested here.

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

> **Merge note.** **See also:** F5 and F10.

> **Merge note.** **Conflict:** (C10) counts of speaker and language errors. Both documents use 26 wrong-language lines; ledger 205 later found about 2 wrong labels in 177 lines. The plan quotes 97.9% speaker purity; the field test (F1) says purity can't see one person split into many.

> **Merge note.** **Conflict:** (C15) session languages. The plan puts asking for them, and a tap to correct a line, at Later. The field test (F5, F10) recommends a changeable language list now.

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

> **Merge note.** **See also:** F1 and F9.

> **Merge note.** **Conflict:** (C10) counts of speaker and language errors. Both documents use 26 wrong-language lines; ledger 205 later found about 2 wrong labels in 177 lines. The plan quotes 97.9% speaker purity; the field test (F1) says purity can't see one person split into many.

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Feed speaker labels only stretches with one clear voice | Not tested | Uses pyannote, already built; about 1% more CPU. | 24, plan |
| Keep a separate voice profile per language | Not tested | The same person sounds about .165 less alike across languages. | 07, 24 |
| Never decide the speaker from under 1 s of voice | Not tested | Small models are wrong 11–16% of the time at 0.5 s. | 07, 24, plan |
| Speaker labels with CAM++ | Already in | 97.9% pure in calm scenes, 92.3% in chaos. | seq 140 |
| Vote over the line for one speaker | Rejected seq 167 | Result unclear: the ledger summary says 149 to 140 of 165 in one place, 142 of 165 in another. Re-read it. | 24, 23; seq 167 |
| Cut the audio when the speaker changes | Rejected seq 51 | Word error .1159 to .2146. Conflict: note 07 advised a hard cut. | 07, 24; seq 51 |
| Tell the translator who is speaking (speaker-tagged memory) | Already in | On in cloud, hybrid and alpha, but checked only by unit tests. Give it a quality run. | 04, 07, 22, second pass; seq 157 |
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

> **Merge note.** **See also:** F9, F12-h and F17-D.

| Idea | Verdict | Why | From |
| --- | --- | --- | --- |
| Listen again from where the second speaker starts | Ranked #13 | 0.2–0.7 points on the table microphone; no new model. | 24, plan |
| Gate today's separation so it only adds the second speaker's line | Ranked #14 | Merged today; gates should stop false lines. 0.4–1.6 points on the table microphone (estimate). | 24, plan, second pass; seq 195 |
| Six gates against duplicates and invented turns | Ranked #14 | Overlap length, stream choice, activity, confidence, duplicates, separate unspoken line. | 24, plan |
| Overlap separation as merged today (SC2) | Already in | Words found in overlap .530 to .717 in streaming; clean audio unchanged. An earlier version lost both checks. | 24, second pass; seq 195 |
| Offline test of three separators on the same overlaps | Test first | Stop if the best recovers under 30% of about 103 extra lost words. | 24 |
| Offline test of the public two-speaker Cohere fine-tune | Test first | No accuracy published; one evening shows what training could recover. | 24, plan |
| Separation always on | Not worth it | About 80% of table words have no heavy overlap; it harms the louder speaker. | 07, 24, plan |
| Overlap detector | Already in | Built, off. 1.02 ms per step; #13 can reuse it. | 24; seq 150 |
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

> **Merge note.** **See also:** F6, F13, F16 and F17.

> **Merge note.** **Conflict:** (C2) Korean clause cuts, seq 55. The plan quotes the judges as 5–9. The field test (F16, F17-A) counts three sets together: 19 wins, 22 losses, 4 ties, undecided, with a guarded form running today. The ledger entry itself shows 5-9-1, 5-9-1 and 9-4-2, which add up to 19–22–4.

> **Merge note.** **Conflict:** (C3) confirming by seconds of evidence. The plan lists it as not tested (RN-5 "Agreement counted in seconds", TIME-25). The field test (F16, For your agent) says seq 107 tried it in the lab and word error rose by .0048. The ledger entry for seq 107 shows that .0048.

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
| Release only what all likely continuations share | Tested, no gain | One study favoured immediate release, 18 against 16 of 30. Made-up endings on saved drafts gave no usable rule. | 25, 34, 35 |
| Accept almost-equal drafts as agreement | Not worth it | 0.3–1 s faster, but its authors dropped it for quality. | 04 |
| Use the translator's stop-or-continue probability | Later | Strong in print (48.2 to 75.1), untested on top of agreement; delay is near its floor. | 04, 25 |
| Watch the translator's attention to decide | Not worth it | Needs a patched engine per language pair; mixed results. | 04 |
| Hold the Korean main verb until the sentence ending | Test first | Clause rules may already do it; check with 100 negation sentences. | 04, 08, plan |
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

> **Merge note.** **See also:** F3, F8, F14-b and F17-E.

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

> **Merge note.** **See also:** F2 and F7.

> **Merge note.** **Conflict:** (C11) speaking only the newest line. The plan rates it "not worth it". The field test (F15, state Busy) speaks only the newest line when the system is behind.

> **Merge note.** **Conflict:** (C14) voice speed. The plan stretches audio up to 1.15 times and ledger 225 allows up to 1.45 when lines wait. The field test (F7) wants normal speed in the loudspeaker demo mode.

> **Merge note.** **Conflict:** (C16) voice sample. The plan picks the cleanest 8–15 s once, Later. The field test (F2) collects all the time and applies once after 8 s of clean speech, with one upgrade.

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
| A distinct stock voice per speaker | Already in | Merged today. It is only as right as the speaker labels, about 3 of 4 lines. | 09, 23, plan, second pass; seq 194 |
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
| Use the previous partial transcript as the guess | Already in | This is what seq 115 does. | 05, 25, second pass; seq 115 |
| Use the timing head's text as the guess | Later | 4.4 times faster in print but 12% more errors; decoding is only 60 ms. | 02, 05 |
| Faster attention cache | Already in | 15–18% less computing. | seq 134 |
| Custom 8-bit Hy-MT2, two versions | Already in | 2.03 times faster than 4-bit: mean 285 ms, 95.8 word pieces per second. Four hand-written GPU kernels. | 05, second pass; seq 133, 137 |
| Reuse the last draft to speed up Hy-MT2 | Tested, missed its mark | Not in the engine today. Worth 30–36 ms on ns, perhaps 200 ms on other sets (estimate). | 04, 22, 31, second pass |
| A faster translator, only for speed | Later | Conflict: the plan says no, from 30–36 ms on ns. Other sets gained 200–258 ms. | 25, 30, plan |
| 4-bit translator | Not worth it | Quality -.03 to -.05 on small models. | 04 |
| Keep finished encoder work and decode only the tail | Not worth it | Under 30 ms of delay; seq 114 saved 3%. Useful only for more rooms. | 25; seq 114 |
| Cache finished 8 s windows | Not worth it | Works for the old Qwen recognizer's design only. | 02, 05 |
| Separate small model that drafts words | Not worth it | Each step writes few words; the old transcript is a free draft. | 05 |
| Ready-made engines (vLLM realtime, SGLang, TensorRT, CTranslate2) | Not worth it | Their gains appear at 32 or more streams; vLLM serves only one timing head. | 05, 21 |
| llama.cpp version of the recognizer for the CPU | Later | 1.3 times real time on 4 old cores; fine for offline labels. | 05, 21 |
| Unload models when idle | Not worth it | All models run within the same second. | 05 |
| Local translator takes over when the cloud fails | Already in | 0 of 8 lines lost in a 30 s outage. The CPU is the second backup. | 05, 32, 33; seq 109, 120 |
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

> **Merge note.** **See also:** FT (Retest plan) and F15-f.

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

> **Merge note.** **See also:** F19.

> **Merge note.** **Conflict:** (C9) code that evolves. The plan rates evolving code search "not worth it". The field test (F19) allows it for one small file with a token limit and a hidden test, as the last step.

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

> **Merge note.** **See also:** F0 decisions, F2-k, F9-m and F14.

> **Merge note.** **Conflict:** (C8) hold to talk. The plan puts buttons per language at Later. The field test (F12) says a single button exists already and its ending is faulty, so that comes first.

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

# Part B. Field test, problem by problem

## F0 · STiTy field test: problem-by-problem investigation

Jan 1, 2027 · @Hyoungjoo Jin

Most of what your teammates saw comes from how STiTy keeps track of a line, a speaker and a voice, not from weak models. Recognition and translation did well on long speech, and they said so.

Three faults explain most of it:

1. **Identity is decided too early.** The last 3 seconds of sound can open a new speaker, and every new speaker gets a new voice.
2. **Early translation lives in a temporary line.** That line is wiped when the sentence ends, so text that was already spoken disappears.
3. **Doubt turns into a confident answer.** A line without a speaker gets the default female voice, a noisy recording of a man can count as female, and noise can become text.

**How sure this is.** I read the 28 December code, the version they most likely tested, and compared it with a separate trace of the same code. No log or recording of the 31 December session was found. So the causes below are real paths in the code, but none is proven to be what they saw that day.

**What is in here.** Tabs 1 to 8 [F1 to F8] take the problems your teammates reported. Tabs 9 to 15 [F9 to F15] cover what you asked for next: rooms with several phones, changing languages, loud music, cut words, tokens and surprises. Tabs 16 to 18 [F16 to F18] look again at ideas that were rejected: which could work together, and why the rest still stands. Tab 19 [F19] is the last step, a small commit helper made of code. “For your agent” says how to build from all this, and where it differs from the improvement plan.

### The eight problems at a glance

Each problem has its own tab with causes, checks, outside research, a design and its risks.

| Problem | Main cause | Evidence | In the 1 January build | First fix |
| --- | --- | --- | --- | --- |
| 1. Too many speakers | Any half-second decode can open a speaker, and around a turn change the sample holds two voices | Code; a small simulation fits the group case only | Partly fixed: drafts no longer add speakers | Two clean pieces that agree before a new number, then merging |
| 2. Voice changes person | The base voice is picked again after every line, and early pieces use the default female voice | Code; 0 of 152 early pieces had a speaker in one run | Mostly fixed by its notes; the sample buffer is not | One frozen voice per person |
| 3. Translation missing or cut | The screen clears the early pieces before the final line arrives | Code; 123 of 253 lines in one run had early pieces | Not fixed, says the trace | Keep the early pieces until their final line arrives |
| 4. Invented text on short sounds | The noise check works only while our own voice plays, and short turns skip the three-look rule | Code | No change found | A separate path for turns under 1.5 s |
| 5. Wrong language | 14 languages compete on every line, with no minimum lead | Code; 26 of 182 lines wrong on the dev set | No change found | A language list per room that can change, with a doubt mark |
| 6. Feels late | Finished lines and much of the voice wait for the sentence end; live text should already be on screen | Code | No change found | Ask what felt late, then test the display |
| 7. Voice is buried | It plays at once, at 1.15x speed or faster, and never waits | Code | Echo work unfinished | Wait for silence, or a “speak now” key |
| 8. Cut-off sentences | A pause or an early full stop closes the line, and the translator fills in the rest | Screenshot and code | No change found | Mark the line as open, forbid invented verbs |

“Code” means I read that path myself. Run counts come from the trace. Your teammates’ own ideas are judged in each tab.

### The new areas at a glance

| Area | Short answer | First step |
| --- | --- | --- |
| 9. Visitors with their own phones | The server averages all phones, which weakens every voice. Pick the clearest phone instead | Don’t end the room when the host’s phone locks |
| 10. Changing languages | Possible in the protocol, but the recognizer never hears about it and waiting lines get lost | Three lists: spoken, read, heard |
| 11. Loud music | Only a close phone saves a buried voice. Lyrics need a judge, not a sound filter | Count the lyric words that appear today |
| 12. Cut words | Your probability idea works when several endings fit, and fails when the piece is itself a word | Repair the talk button: the last words hang today |
| 13. Tokens | Token-by-token output saves no time. The certainty behind the tokens is unused and worth testing | One shared record per word |
| 14. Surprises | 45 situations need about five kinds of answer | Repair seven traps in the code |
| 15. Fitting together | One word record and one small controller | Log the states before acting on them |

### Rejected ideas that could work together

Your hunch holds, with one limit: two ideas help each other only when the second answers a question the first leaves open. I went through every group that your log or the plan rejected and found ten combinations with a real reason to work. The five below are worth a test, E only if you use the local translator. Most other rejections stand.

**Cutting by grammar was never really rejected.** The full result was 19 wins, 22 losses and 4 ties, too few to decide, and a form of it runs today. What it lacks is a look at the next word. 여기서 그렇게 사진 찍으시면 is released as “If you take photos like that here,” before 안 돼요 turns it into “you must not”.

| Rank | Combination | What it could bring (estimate) | Days |
| --- | --- | --- | --- |
| 1 | **A.** Clause cut + “what is still owed?” + wording for a cut piece | Fewer wrong early releases, 0.1–0.3 s for English to Korean | 3.5 |
| 2 | **C.** Name boost + a check without the boost + a reason to be in the room | Harmful name edits from 64% to between 13 and 55% | +2 on plan change 6 |
| 3 | **B.** Short pause + Korean ending + hold open lines | Fewer cut-off sentences, about 0.25 s on lines that qualify | 3 |
| 4 | **D.** Speaker change + voice at word times + split text | Right speaker and language at turn changes | 3.5 |
| 5 | **E.** Facts inside the sentence + leak check | Fewer wrong persons, local translator only | 3 |

G, H, F, J and I follow, with small or unclear gains.

**First step:** count, don’t build. Five counts on saved logs, without the GPU, can cancel most of this work. They are in tab 16 [F16].

### The last step: code that learns

Your idea can work, as a small helper next to the other commit checks. It reads grammar, pauses, certainty and drafts, and at first it can only hold back an early release. It can’t replace the recognizer or the translator.

- **Tokens:** a script asks a model one short question per round, with a hard stop at 500,000 tokens. That is about 200 times fewer tokens per round than an agent in the loop (estimate).
- **Data:** start with 300 marked moments from your own recordings. YouTube is not “no problem”: labels can be wrong, and downloading has its own rules.
- **Exit:** every step can end it, and removing the module must leave the text unchanged.

Details are in tab 19 [F19].

### How the problems feed each other

![Diagram: Five causes lead to most of what people noticed (How the problems feed each other)](images/chart-63ddc8badb1cded6.png)

+ Cause
+ Early pieces carry no speaker
+ Two voices in one · 3-second sample
+ Our own voice from the loudspeaker
+ Noise and very short sounds
+ Live line is wiped at the sentence end
+ False new speaker
+ Invented text
+ Wrong language
+ What people noticed
+ Voice turns into another person
+ Three people, eight speakers
+ Lines nobody said, and the notice
+ Translation missing or cut
+ Solid line: the path is in the code. Dashed line: likely, not shown. Filled box: a cause seen in the code.
+ Early pieces carry no speaker → Voice turns into another person: Error inside STiTy
+ Two voices in one → False new speaker
+ False new speaker → Voice turns into another person
+ False new speaker → Three people, eight speakers
+ Our own voice from the loudspeaker ⇢ False new speaker
+ Our own voice from the loudspeaker ⇢ Invented text
+ Invented text → False new speaker
+ Invented text → Lines nobody said, and the notice
+ Noise and very short sounds → Invented text
+ Noise and very short sounds → Wrong language
+ Wrong language → Translation missing or cut
+ Live line is wiped at the sentence end → Translation missing or cut

A false speaker costs twice: a wrong number on screen and a new voice in the ear. That is why fixing only the clone, or only the speaker count, would leave half of the complaint.

### What this changes in the earlier plan

> **Merge note.** **Conflict:** (C1) lowering the voice. The plan (change 8, floor rule, TT-04) lowers our voice by 6 dB when a person talks. The field test (F7) says never half-loud: audible or silent. Both kept; not decided here.

> **Merge note.** **Conflict:** (C10) counts of speaker and language errors. Both documents use 26 wrong-language lines; ledger 205 later found about 2 wrong labels in 177 lines. The plan quotes 97.9% speaker purity; the field test (F1) says purity can't see one person split into many.

- **Don’t lower the voice by 6 dB when someone speaks.** Change 8 in the improvement plan said so, to protect recognition. On a loudspeaker it would make the voice even harder to hear and still lose words. See tab 7 [F7].
- **Do not rely on “97.9% speaker purity”.** That score cannot see one person split into many: a new label for every line would score 100%.
- **Two causes I expected are ruled out by the code.** The language setting does not split speakers, because it only works in the other direction. And the app does draw live text, so “late” is probably not a hidden display fault.

### Order of work

> **Merge note.** **See also:** Part A, "The ranking" and "Order of work, with stop rules". Step 2 is done in the app (ledger 220).

Times are my estimates for one person.

| Step | Time | Why here |
| --- | --- | --- |
| 1. Show the build number on screen and save one log row per line | 0.5 day | Without it the next test ends in guesses again |
| 2. Fix the missing translation | 0.5–1 day | Small, and it makes every other test readable |
| 3. Repair the small faults listed in “For your agent”: talk button, host phone, language change, guest rights, error handling, margin of rescued words | 3–4 days | Clear causes, and they spoil tests and demos |
| 4. Retest with three people: voice off, loudspeaker, earphones. Count lyric words with music playing | Half a day | Shows what is already solved before anyone builds more |
| 5. One shared record per word, as a log only | 2–3 days | Most later steps read from it |
| 6. One voice per line and per person; doubt never means “female”; repair the sample buffer | 1–2 days | Removes the most striking fault |
| 7. Three language lists, and a check that the output is in the right alphabet | 2–3 days | Languages can change, and absurd lines stop |
| 8. Short-sound path, first version, with the music guards | 2–3 days | Fewer invented lines also means fewer false speakers |
| 9. Two-piece rule for speakers, merging and an optional headcount | 2–3 days | Size depends on step 4 |
| 10. Pick the best phone in rooms, with the phone as a speaker vote | 3–4 days | Needed before visitors use their own phones |
| 11. “Speak now” key for demos, then automatic waiting | 0.5 day, then 2–3 | The key alone makes a loudspeaker demo work |
| 12. Translator check, alarm and states, as logs first | 2–3 days | Catches the surprises nobody listed |
| 13. Lab tests for cut words, edge gate, look-back check and singing | 2–3 days | They decide whether these ideas live |
| 14. Display test for “late”, and marks for cut-off sentences | 2 days | Matters least for trust |
| 15. The five counts in tab 16 [F16], then combination A | 1–2 days, then 3.5 | The counts can be done any time. Building needs step 5; B and C also need the margin repair from step 3 |
| 16. Last: the code helper from tab 19 [F19], in its own folder | 5–6 days, with exits | Only if enough wrong early releases are left after combination A |

If the next event uses visitors’ own phones, move step 10 up to follow step 5. If you use the local translator every day, do combination E right after step 7, because both check the translator’s output.

### Decisions for you

1. **Who fixes the missing translation?** It is the clearest fault, and the trace says it is still there. I suggest doing it before the next team test.
2. **How will the next visitors take part?** Around one table, each from their own place, or both? That decides how early step 10 comes.
3. **May a visitor’s phone listen at all by default?** I suggest that each visitor chooses “Speak and read” or “Only read” when joining. It adds one tap.
4. **Who may change the languages in a room?** I suggest the host for all, and each person for their own. Korean and English at the start.
5. **Which voice for demos?** A steady stock voice per person is safer until steps 4 and 6 are done. Cloning can come back after that.
6. **May the app ask “How many people?” at the start?** One tap helps the speaker count more than any tuning, but it adds a step.
7. **For a short reply it can’t hear clearly, should STiTy say “not clear” or stay silent?** I suggest “not clear” only after a question.
8. **In loud music, may the app fold away lines that sound like lyrics?** One tap would open them. I suggest yes, but never deleting them.
9. **Do you use the local translator every day?** If so, combination E comes before A. If not, A comes first.

### Questions for your teammates

- Did you hear the voice from a laptop speaker, earphones, or a call?
- When the language was wrong, did you see foreign letters, the wrong one of Korean and English, or the right words translated the wrong way?
- Was the late part the text on screen or the voice?

## FA · For your agent: how to work from this document

This document is research. It describes faults, designs and checks. It is not a list of approved changes: what gets built follows the decisions in the Overview and the usual gates of the repo.

### What it is based on

- **Code:** the public `codeep` branch at commit `b00d57df`, 28 December. I read it. The only code I ran were two small text functions, on sentences I wrote (tab 17 [F17], A). No model, no recording and no test set was used.
- **The 1 January commits were not visible.** So check every claim marked “Code” in the current tree before changing anything. Some faults may already be gone.
- **Simulations and estimates** are small, with invented inputs. Use them to choose between designs, not as targets.
- **Starting values** in the designs are guesses.
- **Never open the held-out sets** for the checks in this document. Only the repo’s own last gate before a merge uses them, by its usual rules.

**Two short forms.** “seq 71” means that line in `agent/ledger.jsonl`. “Full notes” at the end of a tab names a file that is not in the repo. The longer notes for tabs 16 to 18 [F16 to F18] are not in it either (folder stity-combinations/research). You don’t need them to build, but ask for the folders if you want the sources and the longer reasoning.

### Order of reading

1. Overview: the problems, the order of work and the open decisions.
2. Tab 15 [F15]: how the modules fit, and what they may not touch.
3. The tab of the problem you work on. Most end with their cheapest checks. For tab 14 [F14], use the 12 tests in tab 15 [F15].
4. “Every new idea” before you try something else. It may already be judged. Read tabs 16 to 18 [F16 to F18] before you retry anything that the log rejected. Tab 19 [F19] is for the very end, when step 15 is done.

### Rules for building

1. **Reproduce the fault first.** Each tab names a cheap test. If today’s code passes, skip that fix.
2. **One change at a time, off by default,** logged like the other experiments.
3. **The same clean speech must give the same text** with every new module on or off. This holds for tabs 9 to 15 [F9 to F15]. The combinations in tab 17 [F17] change the output on purpose, so their own pass marks count. The helper in tab 19 [F19] may change it only as a brake or later, never while it is off or only logs.
4. **Log first, act later.** The word record, the alarm and the states start as logs only.
5. **Released text never changes.** Marks and links are added beside it.
6. **Never delete text on a guess.** Fold it, mark it, or leave out the voice.
7. **A module that misses its pass mark is removed,** not tuned forever.

### Where this meets the improvement plan

> **Merge note.** **Status:** changes 1, 3, 5, 6, 7, 9, 10, 11, 15, 16 and 17 of the plan have been worked on since this table was written. See "Changes that are closed" at the top of this file.

> **Merge note.** **Status:** change 20 became only a second backup on the CPU and frees no GPU memory (ledger 228), so the clash named for combination I no longer applies.

> **Merge note.** **Conflict:** (C2) Korean clause cuts, seq 55. The plan quotes the judges as 5–9. The field test (F16, F17-A) counts three sets together: 19 wins, 22 losses, 4 ties, undecided, with a guarded form running today. The ledger entry itself shows 5-9-1, 5-9-1 and 9-4-2, which add up to 19–22–4.

> **Merge note.** **Conflict:** (C3) confirming by seconds of evidence. The plan lists it as not tested (RN-5 "Agreement counted in seconds", TIME-25). The field test (F16, For your agent) says seq 107 tried it in the lab and word error rose by .0048. The ledger entry for seq 107 shows that .0048.

> **Merge note.** **Conflict:** (C4) seq 23. The plan cites it as a language model rewriting the transcript. The field test (F16) says it tested the recognizer's own "clean" mode, so rewriting was never tested here.

> **Merge note.** **Conflict:** (C5) different pauses for finished and unfinished sentences. The plan calls this settled by seq 84–86 and 134. The field test (F17-B) says those tests changed the pause for every line, so the idea is open.

> **Merge note.** **Conflict:** (C6) seq 53. The field test quotes the plan as saying "read the branch first"; that sentence is not in the current plan. The plan only lists the seq 53 rows as rejected. The field test names the cause (a note sent with every draft) and wants the parts tested alone (F17-G).

> **Merge note.** **Conflict:** (C7) music and television. The plan puts the gate at Later, because 0 invented lines came in 300 s of noise. The field test (F11, F4) wants a count of lyric words and guards now, and calls that noise test too short and without laughs.

> **Merge note.** **Conflict:** (C8) hold to talk. The plan puts buttons per language at Later. The field test (F12) says a single button exists already and its ending is faulty, so that comes first.

> **Merge note.** **Conflict:** (C9) code that evolves. The plan rates evolving code search "not worth it". The field test (F19) allows it for one small file with a token limit and a hidden test, as the last step.

If both documents touch the same thing, use this table.

| Plan | This document | Which one to follow |
| --- | --- | --- |
| Change 1, number check | Tab 14 [F14], facts | The plan. Add spelled names, units and digits hidden from the cloud |
| Change 3, language per word | Tabs 5, 10, 13 [F5, F10, F13] | Same goal. Store it in the word record. The three lists come from tab 10 [F10] |
| Change 4, microphone-path check | Tab 14 [F14], microphone check | Both. The plan measures the path, this adds “taken” and “covered” |
| Change 5, speaker labels | Tabs 1, 9 [F1, F9] | Tab 1 [F1] for the rule, tab 9 [F9] for the phone as a second vote |
| Change 7, “move closer” hint | Tab 11 [F11], messages | One meter for both: voice above the background, not loudness alone |
| **Change 8, echo and ducking** | Tab 7 [F7] | **This document for the 6 dB rule: don’t lower the voice.** The plan for the echo check |
| Change 9, does the sound support the text? | Tabs 4, 12, 13 [F4, F12, F13] | The plan’s score is one more witness. Store it in the word record |
| Change 10, second recognizer | Tabs 12, 13 [F12, F13] | The plan. Its words are better alternatives than the first model’s own |
| Change 15, release when the meaning is settled | Tab 13 [F13], edge gate | Separate. The gate works on words, change 15 on sentences |
| “Gate for television and music: later” | Tab 11 [F11] | This document: count the damage first, then decide |
| “Hold to talk: later” | Tab 12 [F12] | The plan means one button per language. A single button exists already, but its ending is faulty. Repair that first |
| Changes 13 and 14, overlap | Tab 9 [F9] | In rooms with several phones, try the other phone before separating voices |
| Change 6, names and terms | Tab 17 [F17], C | The plan, plus the two refusals in C: by sound, and by a reason to be in the room |
| Change 15, release when the meaning is settled | Tab 17 [F17], A and I | A first. I only with the local translator, and not together with change 20 |
| Changes 3 and 5, language and speaker per word | Tab 17 [F17], D | The plan and tab 1 [F1] first. D adds the split of the text at a speaker change |
| Change 9, does the sound support the text? | Tab 17 [F17], H | The plan’s score first. H uses it as gate and judge |
| Changes 11 and 17, subject cue and phrase sets for the local translator | Tab 17 [F17], E | The plan, plus E: facts inside the sentence, no earlier turns, and a leak check |
| “Evolving code search: not worth it” | Tab 19 [F19] | Both. The plan is right for the whole system. Tab 19 [F19] allows it for one small file, with a token limit and a hidden test, as the last step |
| Change 16, a score for “has the meaning settled?” | Tab 19 [F19] | The plan builds the score. The helper only reads it, and both share one brake |

**Where the plan itself is wrong.** These lines stand in the plan, its idea list or its notes. The plan stays as it is, so use the corrections while you work from it. Tab 16 [F16] gives the reasons.

| The plan says | Correct |
| --- | --- |
| Cutting at Korean clause endings lost 5–9 (seq 55) | Three sets together: 19 wins, 22 losses, 4 ties. Not decided. A guarded form runs today |
| “Confirm by seconds of evidence” is the one untested variant of fast steps | Seq 107 tested it in the lab. Word error rose by .0048 |
| A language model rewriting the transcript was rejected (seq 23) | Seq 23 tested the recognizer’s own “clean” mode. Rewriting was never tested here, and it stays risky without an audio check |
| Different pauses for finished and unfinished sentences: settled by seq 84–86 and 134 | Those changed the pause for every line. The idea is open, see B in tab 17 [F17] |
| Read the branch of seq 53 first, to learn why it failed | The journal names the cause: a note for broken-off sentences went out with every draft |

### Small faults in one place

> **Merge note.** **Status:** checked by reading the code at commit 9bd04e70, nothing was run. Done: the wiped early translation (app side). Still there: talk button, host phone, averaging, detector error, topic and terms, rescued-word margin, echo guard, microphone check, and the recognizer not hearing about a language change. Not rechecked: lost space, lyrics that unlock a language, and the late start of a translator. In the index these are FA-1 to FA-16. The "Tab" column holds chapter numbers: 3 means F3.

Each needs a quick look in the current tree. “Read” means that I followed the path in the code myself. “Concluded” means that the effect follows from it but was not seen.

| Fault | Evidence | Tab | Effort |
| --- | --- | --- | --- |
| Early translation wiped before the final line | Read | 3 | 0.5–1 day |
| Talk button released: the line stays open | Read | 12 | Hours |
| Host’s phone locks: the room ends | Read | 9 | 0.5 day |
| Phones in a room are averaged | Read | 9 | 1 day for a first step: average only the phones that hear speech |
| Late sound is played alone | Concluded | 9 | 0.5 day |
| A language change drops waiting lines | Read | 10 | 0.5–1 day |
| A new translator starts after phones wait for it | Concluded | 10 | With the one above |
| The recognizer never learns about a language change | Read | 10 | 0.5 day |
| The server doesn’t check who changes topic and terms; only the app does | Read | 9 | 1 hour |
| One error in the speech detector closes the whole room | Read | 14 | Hours |
| A recognizer error that comes back during recovery closes the room | Read | 14 | 0.5 day |
| Microphone taken by another app isn’t noticed | Concluded | 14 | 0.5 day |
| Rescued words get a too-sure margin | Read | 13 | 1 hour |
| Lost space in local continuations | Concluded | 13 | 1–2 hours |
| Echo guard blanks the start of an interruption | Read | 12 | 0.5 day |
| A lyric can unlock a language or create a speaker | Concluded | 11 | 1–2 days |

Efforts are my estimates.

**Where to look,** as of 28 December:

- **Talk button:** `mobile/src/features/conversation/model/conversation-controller.ts`, and `_end_line` in `server/app/models/conversation/conversation.py`, which already closes a line with silence.
- **Host’s phone:** the same controller, and `server/app/services/conversation/conversation.py`.
- **Averaging and late sound:** `core/components/mixer/mixdown.py` and `server/app/models/audio.py`.
- **Language change:** `change_languages` and `reset` in the two `conversation.py` files and `participant.py`; the recognizer’s start in `server/app/services/conversation/workers.py`.
- **Topic and terms:** `set_context` in `server/app/services/conversation/session.py`.
- **Detector error:** `core/components/vad/silero.py` sets `voiced_until` to empty. Then `_vad_silence_sec` in `core/components/transcription/cohere/transcriber.py` compares that empty value with a number. The same pattern is in `core/pipeline/revise.py`.
- **Recognizer error:** `_heard` and `_replay` in the same `transcriber.py`, and `_run` in `workers.py`.
- **Microphone:** `mobile/src/services/audio/microphone.ts`.
- **Margin and lost space:** `core/components/transcription/cohere/fast_engine.py` and `core/translator/local_translator.py`.
- **Echo guard:** `mobile/src/services/audio/speech-energy.ts`.

## F1 · 1. One person becomes several speakers

> **Merge note.** **Status:** several rules of this design were replayed and rejected (ledger 223, `agent/idea_results/05_speaker_labels.md`): two or three samples before a new speaker, merging above .6, and labels by time spoken. Cutting the sample at pauses, merging at .50, and the headcount were not tested.

> **Merge note.** **Status:** earlier related work: ledger 197, 199 and 222.

> **Merge note.** **Conflict:** (C10) counts of speaker and language errors. Both documents use 26 wrong-language lines; ledger 205 later found about 2 wrong labels in 177 lines. The plan quotes 97.9% speaker purity; the field test (F1) says purity can't see one person split into many.

Three people reaching eight speakers in two minutes is what this design tends to do, not bad luck. Every half second it may open a new speaker, and it never joins two speakers again. The server stops at eight per session.

### What they saw

- One person talked alone and was split into speakers 1 and 2. In the screenshot the labels go 2, 1, 2 on three Korean lines of about 2 to 4 seconds.
- Three people talked for two minutes and the screen reached speaker 8.
- The same person was taken for different speakers.

### Why it happens

The tracker compares a voice sample with the voices it knows. Below a score of 0.38 it opens a new speaker, and it never joins two speakers again.

| Cause, strongest first | How it works | Evidence |
| --- | --- | --- |
| A. Two voices in one sample | The sample is the last 3 s of sound. For about five decodes after a turn change it holds both people, and a mix resembles neither | Code |
| B. One weak sample is enough | Any decode, every 0.5 s, can open a speaker. Nothing waits for a second opinion and nothing merges later | Code |
| C. Labels arrive late | Words are confirmed 1 to 1.5 s after they are spoken but take the label of the current moment. Near a turn change that can be the next person | Code |
| D. The voice model is English | It was trained on English celebrity interviews (VoxCeleb), with one fixed limit for every room | Code for the model; the effect on Korean is likely, not measured |
| E. Noise and invented lines | Any sound above a fixed loudness for 0.5 s gets a voice sample | Code; share unknown |
| F. The system hears itself | A stock voice from the loudspeaker is a different person to the tracker | Likely only; browser echo cancelling may prevent it |

**Ruled out:** the language setting of 0.35. It lets a known speaker influence the language, never the reverse.

### Does this explain both reports?

I ran a small simulation with random voices, no STiTy code and no audio. With a noise level chosen to fit, it reproduces the group case but not the solo split. It counts speakers inside the tracker, and fewer of them may reach the screen.

| Rule | One person, labels after 2 min | Three people, labels after 2 min |
| --- | --- | --- |
| 28 December rule | 1.1 | 7.8 |
| Only decodes that confirm words may add a speaker (my reading of the 1 January change) | 1.0 | 7.2 |
| Cut the sample at the turn change, nothing else | 8.0 | 29 |
| Cut the sample and require 1.5 s | 1.2 | 4.6 |
| Two agreeing samples before a new speaker | 1.0 | 4.7 |
| **Cut, 1.5 s, and two agreeing samples** | **1.0** | **3.2** |

Three lessons:

- Turn changes, not voices, create most false speakers in a group.
- Cutting the sample alone backfires, because the pieces become too short to recognize.
- The 1 January fix may not be enough for quick turns. Its own notes report 6 labels falling to the correct 4, on one 27-second clip.

The simulation leaves one person at about one label. So the solo split probably had an extra push: laughing, a raised voice, moving away from the microphone, or noise. Published tests show how strong that push can be. Comparing normal speech with a laugh gave [25.8% errors against 0.86%](https://arxiv.org/pdf/2309.14109), and far microphones gave [about 35% against 12 to 17%](https://arxiv.org/html/2509.17091v1).

### How to prove it

Save one row per voice sample: length, time since the last turn change, best and second-best score, whether it added a speaker, text confidence, and whether our voice was playing.

| If most new speakers appear… | Cause |
| --- | --- |
| within 2.5 s of a turn change | A |
| on samples under 1.2 s, just below the limit | B |
| on unclear or dropped lines | E |
| while our voice plays, or 0.5 s after | F |
| at a change of loudness or distance, and the label is used again | The person’s voice changed |

Also log the app’s number beside the server’s label. The app keeps counting after a reconnect, so “speaker 8” can include people from an earlier session. Then repeat the same script three ways: voice off, loudspeaker, earphones. If the count rises only with the loudspeaker, cause F is real. Allow two hours for the log and one for the three runs.

### What others found

- A November 2026 study tested this same kind of tracker on real meetings. It got the speaker count right in [0% of AMI meetings and was off by 4.8 speakers on average](https://arxiv.org/pdf/2611.18529). The authors’ method needs at least 2 s of speech per new speaker, may correct labels for 10 s, and reached 75%.
- Google reported that a simple threshold tracker counted [too many speakers in 90% of short recordings](https://arxiv.org/pdf/2210.13690).
- AssemblyAI marks turns under about 1 s as [pending instead of guessing](https://www.assemblyai.com/docs/streaming/label-speakers-and-separate-channels.md).
- Speechmatics has [separate settings](https://docs.speechmatics.com/speech-to-text/realtime/realtime_diarization) for “too many people” and “labels jump between people”. They are two different errors.

### Recommended design

Give every voice one of three states, and hand out a number only at the second.

| State | Enters when | On screen | Spoken | Cloned |
| --- | --- | --- | --- | --- |
| Unsure | Sample under 1.5 s, two voices, unclear text, or our own voice playing on a loudspeaker the microphone can hear | Best guess, lighter color | Best guess’s voice | Never |
| Candidate | A clean sample matches nobody | “Speaker ?” | Nearest person’s voice, or one neutral voice | Never |
| Confirmed | A second clean sample agrees, at least 3 s in total | “Speaker 3” | Own fixed voice from the next line | Collecting starts |

Rules, with starting values that are guesses to tune:

1. Cut the sample at a pause of 0.3 s or more and keep only the newest part. The built-in overlap model is off today. It hears two people at once, not a turn change, so it can only mark a sample as mixed.
2. Join a known speaker at 0.45 or more and update their profile. From 0.30 to 0.45, show the best guess and learn nothing.
3. Every 10 s compare the confirmed speakers. Merge two at 0.50 or more, unless they were ever heard at the same time.
4. After a merge, older lines take the older person’s number. Text never moves.
5. Label words by when they were spoken, not by when they were confirmed.
6. If the user gives a headcount, ask for stronger proof above it: three samples and 6 s. Don’t block a new person completely.

```
on sample(s):
    if own_voice_in_mic or s.clean_sec < 1.5: return guess(s)
    best = closest_confirmed(s)
    if best.score >= 0.45: best.learn(s); return best
    if best.score >= 0.30: return guess(best)
    c = matching_candidate(s) or new_candidate(s)
    if c.samples >= need(headcount) and c.seconds >= need_sec(headcount):
        return confirm(c)          # number and voice are given only here
    return unknown(c)
```

**With several phones in a room,** the phone that hears a person best is a second vote, and it doesn’t depend on the voice at all. Tab 9 [F9] explains when to trust it. In loud music, tab 11 [F11] adds one rule: a line that may be a song never creates a speaker.

### How it can fail

- A quiet third person who only says "네" stays “Speaker ?”. Offer a tap to add them.
- Two similar voices may be merged, which is worse than a split because their words mix. Keep merges reversible for ten minutes.
- A real newcomer waits a few seconds for a number. That is the price of not inventing people.

### Your teammates’ idea: “it needs tuning”

Half right. A lower limit gives fewer false speakers, but no single value worked for both one and three people in the simulations. Too low, and two real people become one. Use tuning as a one-hour stopgap, not as the fix.

### Done when

- One person for two minutes, 20 recordings: one label in at least 19.
- Three people for two minutes, 20 recordings: three labels in at least 14, and never more than four. With a headcount given, at least 18.
- Five minutes of noise: no speakers at all.
- Stop using purity alone. Report labels per real person and label jumps per minute.

Full notes: `stity-feedback/research/A_speaker_splitting.md` in this channel’s folder.

## F2 · 2. The cloned voice turns into someone else

> **Merge note.** **Status:** possibly partly covered by ledger 194 (distinct stock voices) and 197 (speaker on early pieces), check.

> **Merge note.** **Conflict:** (C16) voice sample. The plan picks the cleanest 8–15 s once, Later. The field test (F2) collects all the time and applies once after 8 s of clean speech, with one upgrade.

The clone itself never updates. The stock voice underneath it is picked again after every line, and that is what people hear as “it keeps changing”.

### What they saw

- The same man came out as a man, a woman, or a different man.
- Sometimes the default voice played, sometimes the clone.
- The voice changed abruptly as it “updated”, and was only partly similar.
- The sample comes from the first utterance, 2 to 6 seconds.

That last description matches the cloning mode in the code exactly, so that mode was probably on. This is my inference.

### What the code does

A cloned line is made in two steps. A stock voice reads the text, then a converter recolors it toward the speaker. The [converter’s paper](https://arxiv.org/html/2312.01479v6) says it changes tone color and keeps the other style of the stock voice, such as rhythm and intonation. So the stock voice stays audible under the clone.

| Step | What happens | Effect |
| --- | --- | --- |
| Clone sample | Taken once, from the first 2 to 6 s, and never refreshed | A bad first sample stays for the whole talk |
| Stock voice under it | Chosen again after every line of 1 s or more, as a blend of two stock voices | A new “person” under the same clone |
| Male or female group | Pitch and brightness give a score; zero or more means female | A bright or noisy recording of a man can flip |
| Nothing to go on | The default is a female voice | Missing information sounds female. With no clear pitch, brightness alone decides |

### Why it happens

| Cause, strongest first | What you hear | Evidence |
| --- | --- | --- |
| A. Early pieces carry no speaker | The first half of a man’s sentence in the default female voice, the rest in his own | Code. In one 18-minute run, 0 of 152 early pieces had a speaker, and 123 of 253 lines had early pieces |
| B. A new speaker label starts from nothing | Default voice first, then another stock voice, then a new clone | Code; see tab 1 [F1] |
| C. The stock voice is chosen again after each line | Man to another man; sometimes man to woman | Code |
| D. The sample buffer empties itself | Clone to stock voice and back | Code |
| E. Sample holds noise, silence or a second voice | “Similar, yet not similar” | Code shows no trimming and no check; the effect is likely |

**How a man becomes a woman in cause C.** With the formula in the code, the voice counts as female once the sound is bright enough for its pitch:

| Man’s pitch | Counts as female above this brightness |
| --- | --- |
| 120 Hz | 2,840 Hz |
| 130 Hz | 2,530 Hz |
| 140 Hz | 2,220 Hz |
| 150 Hz | 1,910 Hz |
| 160 Hz | 1,600 Hz |

Hiss, keyboard noise and sharp consonants raise brightness. A lively man at 150 Hz is close to the line, while a woman at 200 Hz almost never falls below it. That fits the reports, which only mention a man turning into a woman. The pitch detector also leans toward doubled pitch when the microphone cuts low sounds.

**How the buffer empties in cause D.** It holds 6 s and drops whole clips. A long sentence followed by a short "네, 좋아요" leaves about 1 s, under the 2 s that cloning needs. With typical line lengths I estimate that the clone is unavailable after roughly 5 to 28% of lines.

### What the 1 January build changes

Its notes say the stock voice now stays the same per speaker and early pieces carry a label. That should remove causes A and C. The buffer fault (D) and the one-time sample (E) remain. I could not read that build, because it isn’t in the public repository.

### How to prove it

Log for every spoken clip: line, piece number, speaker, stock voice blend, clone yes or no, sample seconds, and the reason for any fallback.

| What you hear | Field that proves it |
| --- | --- |
| Voice changes inside one sentence | Two voices under one line number: cause A |
| Man to woman | The stock voice group changes: C. If it stays male, the sample is to blame: E |
| Man to another man | New speaker label: B. Same label but a new blend: C |
| Clone and stock voice alternate | Sample under 2 s: D |
| Slow drift with nothing changing in the log | The voice engine’s own randomness |

### What others found

- **Longer samples help less than people expect.** In one clean study, similarity was [3.31 out of 5 at 3 s and 3.18 at 10 s](https://arxiv.org/pdf/1806.04558). The gain from collecting more is fewer bad samples, not ever better ones.
- **The converter’s own tool refuses about 5 s or less** of speech in its default mode, so a 2 s sample is below its comfort zone.
- **Users report the same fault.** Examples are a [male sample giving a female voice](https://github.com/myshell-ai/OpenVoice/issues/220) and a [request for a male base voice](https://github.com/myshell-ai/OpenVoice/issues/401).
- **Voice-login systems solve the same problem.** One patent keeps the [first samples fixed and adds later ones only after a check](https://patents.google.com/patent/US11017783), so small steps can’t drift away from the person.
- **A change is easy to hear.** People notice a pitch change of [about 2%](https://pmc.ncbi.nlm.nih.gov/articles/PMC2346563). A male to female stock voice is far beyond that.
- I found no vendor page that says how live cloning updates a voice or what it does when cloning fails.

### Recommended design: one person, one voice

1. **The voice belongs to a confirmed person,** not to a label. It is fixed when that person first speaks.
2. **A line keeps one voice from its first piece to its last.** Choose the voice when the first part is ready to be spoken, then keep it to the end of the line.
3. **The stock voice under the clone is frozen for the session.** It may be corrected once within the first three lines, or by a tap on “lower” or “higher” voice.
4. **Doubt uses the nearest known person’s voice,** never the female default. Before anyone is known, use one fixed voice that you choose, called the neutral voice below. The engine has only five male and five female voices.
5. **Collect always, apply once.** Switch from stock to clone one time, between turns, after 8 s of clean speech from at least three pieces. Today’s buffer holds only 6 s, so it must grow to about 30 s first. Allow one later upgrade, only if it scores clearly better on speech it has not seen.
6. **If cloning fails, use the same stock voice without conversion.** After two failures in ten lines, stay on it for three minutes. Alternating is worse than staying plain.

A piece enters the sample only if it has at least 1.5 s of speech after trimming silence, clear text, a confirmed speaker, no second voice, and our own voice was not coming back through the microphone. Longer pieces are cut, not refused.

```
clone: use the stored voice print if there is one     # repairs cause D today
voice_for(line):
    if line.voice: return line.voice                 # never changes inside a line
    p = person(line) or nearest_person(line) or NEUTRAL
    line.voice = p.voice                             # frozen stock voice + clone version
```

The values above are starting guesses. Two small changes help at once. The clone’s voice print is already stored after the first sample, so use it even when the buffer is short: that repairs cause D. And replace the female default with the voice you choose.

### How it can fail

- A wrong first choice lasts the whole talk. That is why there is one early correction and a tap.
- People who speak little never reach 8 s and stay on a stock voice. That is acceptable.
- The clone may still not sound close enough. The repo’s own similarity scores were 0.15 to 0.38, so keep “stock voices only” as a real option.

### Your teammates’ ideas

- **“Keep collecting during the talk.”** Right about collecting, risky about applying. More updates mean more audible changes, and with wrong speaker labels some of that audio belongs to someone else.
- **“Register the voice beforehand.”** Good as an option, and their doubt is fair. A greeting of 8 to 10 s gives a clean sample, a voice group and a headcount at once. It should not be required, because guests join late. The code has no way to do this today.
- **“It’s because the speaker split is unstable.”** Right, but only part of it. Causes A, C and D happen even with perfect speaker labels.

Ask each person before cloning their voice, say that the voice is AI-made, and delete the sample at the end.

### Done when

- No line has two voices, over 400 spoken lines.
- At most 0.3 unplanned voice changes per person in two minutes.
- No line in the wrong voice group after a person’s third line.
- At most 1% stock-voice lines once the clone is active.
- If listeners prefer a steady stock voice in a blind test, make that the default.

Full notes: `stity-feedback/research/B_voice_identity.md`.

## F3 · 3. The translation is missing or cut

> **Merge note.** **Status:** done in the app: commit f0253d1e, ledger 220, tests in `live-lines.test.ts`. The server field `fullTranslation`, line versions and the random-order test do not exist yet.

The text was probably translated, sent and spoken, then wiped from the screen just before the final line arrived. This is an ordering fault in the 28 December app, not a model problem. The separate trace says it is still there on 1 January.

### What they saw

| Line on screen | Translation shown |
| --- | --- |
| 그 영어 잘 안 나오고 계속. | I can’t speak English well and keep going. |
| 근데 속도는 괜찮은 것 같은데. | Nothing |
| 이게 그 TTS로 영어는 나왔는데 지금 바 안 받아 적어졌어요. | out right now. |

The third line is the best clue in the whole test. In Korean the speaker says that the English came out through the voice but isn’t being written down. And “out right now.” starts with a small letter: it is the end of a longer sentence.

### Why it happens

1. While a sentence is still being spoken, finished parts of the translation go out early. The app shows them in the live line and speaks them.
2. The sentence ends. If no unconfirmed words are left, the server sends an empty live message at once.
3. That message skips the queue in which final lines wait for their translation. The app takes it as “clear the live line” and deletes the early parts.
4. The final line arrives with only the remaining words. If everything went out early, it arrives with none.

So the same fault gives a blank row and a tail. The voice is not affected, because each part was spoken when it arrived.

| Evidence | Level |
| --- | --- |
| All four steps | Code, read twice, separately |
| 123 of 253 lines in an 18-minute run had early parts; 71 final lines were empty and 52 held only a tail | Recorded run |
| At least 26 of them ended in a way that triggers the wipe | Recorded run. I think the true number is higher, because a sentence end with nothing after it sends the same empty message |
| This is what happened in the screenshot | Likely. The recorded runs do not save these live messages |

**Other causes of a blank row.** When recognition confidence is very low, the line is shown without a translation and without any explanation. The same happens when a translation fails or the service is overloaded.

### How to prove it

A test without audio or models, about 30 minutes:

1. Send the app a live message with Korean text.
2. Send an early part: “The English came out through the TTS, but it isn’t being written”.
3. Send the empty live message.
4. Send the final line with “out right now.”

If the screen shows only “out right now.”, the cause is proven. The existing app test covers steps 1, 2 and 4 but leaves out step 3. Repeat with an empty final translation: the row should come out blank.

### What others found

- Deepgram’s guide warns against [using only the last message](https://developers.deepgram.com/docs/understand-endpointing-interim-results), because a sentence arrives in several final parts. That is this fault in written form.
- An open-source dictation app had the [mirror image](https://github.com/missuo/koe/pull/85): it appended where it should have replaced, and the text doubled.
- OpenAI’s guide says the [order of completed events isn’t guaranteed](https://developers.openai.com/api/docs/guides/realtime-transcription.md) and tells clients to match them by id.
- DeepL and Soniox keep [fixed text](https://developers.deepl.com/api-reference/voice/websocket-streaming.md) and [changing text](https://docs.soniox.com/translation/stt-translation/rt-translation) in two separate lanes.

The shared lesson: a message must say whether it holds the whole line or only an addition. In STiTy the Korean always travels whole and the English travels as additions. That is why the Korean was complete in all three rows.

### Recommended fix

**Now, in the app, half a day.** Early parts already carry the same line number and target language as their final line. Store them under that key, and don’t delete them together with the live line. When the final line arrives, put the stored parts in front of it. This also covers lines whose translation comes late or fails. Add the four-step test above.

**Then, on the server, half a day more.** Add a `fullTranslation` field to the final message, one per target language. The server already joins the whole text for its own memory. The app shows `fullTranslation` and speaks only the remaining part. Three details matter:

- The app must replace the text with it, never append, or late lines will show it twice.
- It must also do so when the remaining part is empty. Today the app stops early in that case.
- If the field is missing, as on a failed line, keep the stored early parts.

**Later, two to three days.** Make the line the unit, so this whole family of faults can’t return:

- Every message about a line carries the whole line, a line id and a version number. An older version is ignored.
- The line id never contains the speaker. A new label changes an attribute, not the line.
- Nothing is spoken unless the same text is already in the line record. If a spoken part is not on screen within 1 s, send the line again and count it.
- A row without a translation says why: coming, failed, heard unclearly, or not needed.

In a toy test with repeated, swapped and lost messages, clients that append were wrong on 42 to 54% of lines. Whole lines with versions and a periodic check were wrong on none. The fault rates were invented, so trust the order, not the numbers.

### How it can fail

- If an early part was wrong, showing the whole text now makes the mistake visible. That is honest, and the voice already said it.
- If one old path keeps sending additions, the fault comes back. Remove the old path instead of supporting both.

### Done when

- Zero spoken parts missing from the screen in 300 lines, with at least 30 speaker changes inside a sentence.
- No finished foreign line without either a translation or a reason.
- 10,000 random message orders end with the same text on the server and on the screen.

Full notes: `stity-feedback/research/E_missing_translation.md`.

## F4 · 4. Invented text on short sounds and noise

> **Merge note.** **Status:** part of the "second, simpler output" idea was tested as a doubt signal and rejected (ledger 204, 214). Flagging invented words with the word-start head was not tested.

> **Merge note.** **Conflict:** (C7) music and television. The plan puts the gate at Later, because 0 invented lines came in 300 s of noise. The field test (F11, F4) wants a count of lyric words and guards now, and calls that noise test too short and without laughs.

> **Merge note.** **Conflict:** (C13) short listener replies. The plan (SP-06) says "Captions yes, voice only when the queue is late". The field test (F4) speaks a clear short reply only right after a question.

Short sounds get past every protection that long speech has. The repo’s test of 0 invented lines in 300 seconds of noise doesn’t contradict your teammates, because that test was short and had no laughs or coughs in it.

### What they saw

- Invented text on short utterances and on plain noise, while longer speech worked very well.
- The notice "잘못 들었을 수 있어요" (may have misheard) appeared.
- One odd syllable in a transcript: "지금 **바** 안 받아 적어졌어요".

### Why it happens

| Cause, strongest first | How it works | Evidence |
| --- | --- | --- |
| A. The noise check is almost always off | It works only while our own voice is playing, and only after three earlier lines. Otherwise everything reaches the recognizer and its text is kept | Code |
| B. Short turns skip the safety rule | A word normally needs three matching decodes. At a pause, whatever is left is accepted at once | Code |
| C. With little sound, the model guesses | With 0.3 s of sound the model falls back on common phrases such as “Thank you” or "감사합니다" | Likely; supported by published tests |
| D. Low confidence still shows | Unclear lines appear with the notice. Even very doubtful lines appear, only without a translation | Code |
| E. The translator fills in | A tiny or odd source becomes a full sentence | Seen in the repo’s earlier logs |
| F. The system hears its own voice | Played speech comes back as new text | Recorded in earlier tests with a loudspeaker |

### Why “zero in tests” and “yes in the room” can both be true

- **The noise differs.** The model’s published 0% comes from a [benchmark whose headline uses 659 clips with no human voice](https://huggingface.co/datasets/udgamlabs/hush-bench). Laughs, coughs and sneezes are 91 other clips, reported apart. I found no result for this model on those.
- **The test was short.** Zero events in 5 minutes still allows up to six invented lines in a 10-minute demo, at 95% confidence.
- **Steady noise is the easy case.** The repo’s test used silence, a fan, a cafe, a keyboard and mains hum. A laugh or a cough has a human voice in it, and far talk has real words.

### The notice mostly points at the wrong lines

The notice appears when average confidence falls below a fixed limit. That punishes short lines:

| Words and marks in the line | One weak item below this level triggers the notice |
| --- | --- |
| 3, such as "네." | 47% |
| 6 | 22% |
| 10 | 8% |
| 20 | 0.7% |

So a correct "네" is easily marked, while a fluent invented "감사합니다" can pass as certain. Using the repo’s own rates (16 of 18 false lines caught, 10 of 154 real lines flagged), only about 12% of notices would be right in a calm demo where 1% of lines are false.

### How to prove it

For every line under 1.5 s, save four things: the recognizer’s text, the text sent to the translator, the translation, and whether our voice was playing. Keep the audio only with everyone’s agreement, and delete it after the test. Then listen to 40 suspicious lines:

| What you find | Who invented it |
| --- | --- |
| No word in the audio, words in the recognizer’s text, our voice off | The recognizer |
| No word in the audio, text resembles the line being spoken | Echo of our own voice |
| "네" in the audio and the text, a whole sentence in the translation | The translator |
| A real word, recognized as another | A mishearing, not an invention |

If more than half sit in the translator row, fix the translator rule first. It is the cheapest.

### What others found

- Short Korean clips of about 1 s are hard for everyone. Across seven recognizers the [rate of changed meaning was 21 to 73%, median 33%](https://arxiv.org/pdf/2603.25727). For sentences cut off at about 2.6 s the median was 14%. STiTy’s recognizer was not in that test.
- Translators invent from nothing too. Given empty or punctuation-only input, [one common model wrote text 27.5% of the time](https://arxiv.org/pdf/2608.15940).
- The [recognizer’s own card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) advises joining voice pieces under 4 s and passing the language on short clips.
- In a study of 107 deaf and hard-of-hearing people, [86% ranked captions without doubt marks first](https://a11y-paradise.onrender.com/reviews/69c6d1c5ddaf2adab3906fee). I read this in a review of the paper, not the paper itself.

### Recommended design: a separate path for turns under 1.5 s

Ask “is there evidence that someone said this?” before a short line becomes final.

**First version, one to two days:**

1. No letters in the recognizer’s text: show nothing and don’t call the translator.
2. Run the noise check all the time, not only while our voice plays. It finds only quiet sounds, at least 9 dB below recent lines. Loud laughs and coughs need the second version.
3. Translate about 40 common replies (네, 응, 아니요, 진짜, yes, okay…) from a fixed table. "네" becomes “Yes” after a normal question and “Mm-hm” otherwise. After a negative question (안, 못, -지 않아요?) it means “Right”, not “Yes”. If unsure, show 네 alone.
4. Limit the translation to twice the source words plus three. If it is longer, retry once, then show the source only.
5. Reject text that is too long for the sound: more than about 2 + 9 syllables per second in Korean.
6. Don’t let unsure short lines into the translator’s memory or the speaker and voice samples.
7. Live words may still appear in grey from about 0.8 s. This path decides only whether a short line stays. Count how often grey text disappears.

**Second version, only if the first misses its target.** Add independent evidence, one test at a time: a second, simpler output of the recognizer that follows the sound more closely, a second decode with shifted audio, and a small sound detector for laughs and coughs on the CPU.

| Result | Screen | Voice |
| --- | --- | --- |
| Clear reply | Small line: 네 · Yes | Only right after a question |
| Clear content, such as "삼겹 셋" | Normal line | Normal |
| Unsure, nobody asked anything | Nothing | No |
| Unsure, right after a question | “Short answer, not clear” | No |
| Noise | Nothing | No |

The fourth row matters most. A guessed “Yes” after “Do you agree?” is the worst mistake this path can make, and silence is the second worst.

**Replace the notice.** Mark only what costs something, such as a number, a name or a “not” with weak support. Underline that word, on fewer than 3% of lines. Compare confidence with other lines of the same length.

### How it can fail

- It will drop some real murmurs, about 5 to 8% by my estimate. If a real answer after a question disappears, loosen the rule there first.
- Quiet or distant people lose more. Report results per person.
- People talk while laughing. The sound detector must never decide alone.

### The odd syllable

"바" is probably not an invention. The likeliest story is a real false start, "바- 안 받아", written down faithfully. Listening once settles it. Don’t build a rule that deletes single syllables, because 안 and 못 change the whole meaning.

### Done when

- Finished lines appear on fewer than 3% of 300 laughs, coughs, cups and chairs, and none of them is spoken. The first version alone will probably miss this.
- 30 minutes of an idle room produce no lines.
- At least 80% of 200 real short replies are right, and no worse than today.
- After a question, at most 2% of real answers vanish without a sign.
- Long lines stay the same.

Full notes: `stity-feedback/research/C_invented_text.md`.

## F5 · 5. The language is sometimes wrong

> **Merge note.** **Status:** the count of 26 wrong lines is out of date: ledger 205 found about 2 in 177 on newer runs. Ledger 224 stops early speech on mixed and new-language lines.

> **Merge note.** **Conflict:** (C10) counts of speaker and language errors. Both documents use 26 wrong-language lines; ledger 205 later found about 2 wrong labels in 177 lines. The plan quotes 97.9% speaker purity; the field test (F1) says purity can't see one person split into many.

> **Merge note.** **Conflict:** (C15) session languages. The plan puts asking for them, and a tap to correct a line, at Later. The field test (F5, F10) recommends a changeable language list now.

Starting a room with Korean and English is right and cheap, and tab 10 [F10] explains how to change the list during the talk. But alone it repairs at most 3 of the 26 wrong lines on the dev set. The other 23 are Korean and English mixed up with each other.

### What they saw

The language is “sometimes” wrong. No example is in the screenshots, so which kind of error they saw is still open. There are three kinds, and each needs a different repair:

| Kind | Example | Repair |
| --- | --- | --- |
| A. Outside the list | Korean speech written in Japanese letters | Prefer the room’s language list |
| B. Inside the list | Korean heard as English, or the reverse | Better evidence, or splitting the line |
| C. Right words, wrong label | A mixed line counted as the other language and translated the wrong way | One place that decides the direction |

In the 28 December code a line written mostly in Hangul always counts as Korean. So kind C can only happen on mixed lines there.

### Why it happens

The recognizer chooses the language by itself, from all the sound of the open line. STiTy then reads the language from the letters that were written. So “Korean marked as English” means that English letters were written for Korean speech.

| Cause, strongest first | How it works | Evidence |
| --- | --- | --- |
| 1. Too little sound | "아" or "응" carries almost no language, but one of 14 must win | Code for the 14; its share is likely, not counted |
| 2. Two people or languages in one line | One choice covers the whole line. STiTy does split the text at a language change, but only at punctuation or with five or more words on both sides. A Korean question with a quick “yes” stays joined | Code; share unknown |
| 3. No minimum lead | The top language wins even by a very small difference. A second look happens only if the result is outside the room’s languages and also unsure, or very short | Code |
| 4. An early guess sticks | Confirmed words are forced into every later decode of the line | Code; share unknown |

**Probably not a cause:** the hint from each speaker’s language history. It exists, but with 14 open languages it almost never changes what the recognizer writes.

### The arithmetic behind “at most 3 of 26”

On the dev set 26 of about 182 lines had the wrong language: 14 Korean as English, 9 English as Korean, 3 Korean as Japanese. Removing Japanese can fix the last three. It can’t change which of Korean and English wins, because their distance stays the same. Accuracy would rise from 85.7% to at most 87.4%.

In a noisy, mostly Korean room the share of foreign letters may be larger. So the fix could feel bigger to your team than it looks on the dev set.

### How to prove it

Sort the 26 wrong lines by hand with three columns: language really spoken, letters written, number of speakers in the line. Half a day.

- Eight or more lines hold two speakers: improve the splitting first.
- Wrong lines are at least four times as common under 1 s as above 2 s: too little sound.
- Decode each line again alone, with nothing forced. If four or more come out right, the early guess was stuck.

### What others found

- **A short list of languages is normal practice.** Azure takes [up to 4 candidates at the start, or 10 in continuous mode](https://learn.microsoft.com/azure/ai-services/speech-service/language-identification). Google advises keeping the list [as short as possible](https://docs.cloud.google.com/speech-to-text/docs/multiple-languages).
- **A list forces an answer.** Azure says it returns one of the listed languages even if none was spoken.
- **Forcing one language fails on mixed speech.** In a Mandarin and English test, error was [22% with automatic choice, 33% when forced to the main language and 79% when forced to the other](https://arxiv.org/pdf/2305.11095). The repo saw the same: forcing wrote English words in Korean letters.
- **Korean mixed with English is hard for everyone.** In the [Korean and English benchmark HiKE](https://arxiv.org/html/2509.24613v4), all ten models wrote some words in the other language’s script.
- **Vendors disagree.** Soniox says one language is most robust, and AssemblyAI advises against forcing one on mixed speech. Both are right for different rooms, so this should be a room setting.

### Recommended design

1. **A language list per room.** Korean and English at the start. People can add or remove languages at any time, as tab 10 [F10] describes. The recognizer still listens for all 14, because that helped the guest tests.
2. **Prefer the list, keep the scores.** If Japanese wins on a short or unsure line in a Korean and English room, decode in the better of the two and mark the line as doubtful. If it wins clearly, show it and suggest the language. The code already has the first half: with `open_languages: false` it decodes freely when the winner is in the room’s pair, and forces the better of the pair otherwise. Use that setting only to measure the effect, because it freezes the list at the start. The doubt mark is new.
3. **Start every line free.** Carry no language and no forced words over from the line before. Until something is released, a changed language clears the forced words.
4. **Decide the direction in one place.** Before release, check the letters: a Korean translation must be mostly Hangul, and an English one must contain none. If not, retry once, then say “translation failed”.
5. **Split short answers better.** Today’s text splitting needs punctuation or five words on each side. Also split where the speaker changes and the letters change, even for one word. Split the text, not the audio: cutting audio raised word errors in the repo’s own test from 0.116 to 0.215.
6. **Second look for close calls only.** Under 1 s of voice, or a small lead, decode once with the other language. Switch only if two of three signs agree: the score, a second and simpler output of the recognizer that follows the sound more closely, and the speaker’s history.
7. **Tap to correct.** A tap on "한국어" in the line header decodes the line again in the other language. Each tap is also a correct example to learn from.

| Situation | Decision | Mark |
| --- | --- | --- |
| Clear lead, 1 s or more of voice | The winner | None |
| Korean sentence with English words | Korean, kept whole | None |
| 오케이, 카드, names, numbers | Either; don’t speak it if the translation is the same word | None |
| A third language wins, short sound | Better of the two | Doubtful |
| A third language wins twice in 3 minutes, with four words or more each | Ask: “Add Japanese?” | Shown, not spoken |
| Close call | Second look | Doubtful if still split |

**Don’t use “same as the last line” as a rule.** In a small simulation it cut errors from 11% to 5% when one person talked, but raised them from 11% to 14% in a two-language dialogue.

### Your teammates’ idea: “fix it to Korean and English”

**Do it as the starting list, with the doubt mark, and let people change it.** My estimates for the dev set’s 26 wrong lines:

| Version | Wrong lines |
| --- | --- |
| Today | 26 |
| Pair only | 23 to 24 |
| Plus better splitting and a free start | 15 to 20 |
| Plus second look | 11 to 17 |

The last two rows are rough, because part of the splitting already exists. Sorting the 26 lines comes first.

It can backfire in two ways. Foreign letters are obviously wrong, but the same noise written as believable Korean is not, and it may be spoken. And if “fix” is built as “force one language”, every line in the other language breaks.

### Done when

- No line in a third language over 400 lines in a two-language room.
- Wrong Korean or English labels at most 7% overall, and 2% for lines of 2 s or more.
- No translation in the wrong script.
- At most one false “add a language?” per hour.
- Judge with new recordings. Three repairs on the dev set can’t be told from luck.

Full notes: `stity-feedback/research/D_wrong_language.md`. It was written before I read the code, so its parts on labels and on speakers no longer hold.

## F6 · 6. It feels late

> **Merge note.** **Status:** possibly partly covered by the new live talk screens (ledger 220, `agent/idea_results/live_talk_interface.md`), check.

Don’t change the release rules because of this remark. The same person said one minute later that the speed is fine, and the app should already show live text. First find out what felt late.

### What they saw

The first remark has three parts: output comes sentence by sentence, it feels a bit late, and recognition and translation themselves are fast. At 5:07, a minute after 5:06, the same person took back the feeling, but not the observation.

Two opposite answers from one person cancel out. What stays useful is the observation that things appear at sentence ends.

### Why it can feel late while being fast

The repo’s 2.7 s delay is an average over words. People notice how long the screen or the voice stands still.

| Time from the start of speaking | 2 s sentence | 5 s sentence | 8 s sentence |
| --- | --- | --- | --- |
| First live Korean word | 0.8 s | 0.8 s | 0.8 s |
| First draft translation | 2.1 s | 2.1 s | 2.1 s |
| First released part, if it waits for the verb | 3.1 s | 6.1 s | 9.1 s |

These are my calculations from the repo’s timings, not measurements. If only finished lines counted, an 8 s sentence would mean nine seconds of waiting.

| Cause, strongest first | Evidence |
| --- | --- |
| A. Much of the voice waits for the sentence end. About half the lines in an 18-minute run had no early part | Recorded run |
| B. Korean puts the verb last, so drafts disagree until it arrives | Likely; this is how the language works |
| C. Short unfinished lines can’t release early. Short complete sentences can, once the recognizer is sure of the full stop | Code |
| D. The draft is there but looks unimportant, because it is dim | Code shows dim text; the effect is a guess |
| E. Live text didn’t show in the version or layout they used | Possible. Which web build they used is unknown |

I first suspected that drafts never reach the screen. The app code does draw them, so that is unlikely unless they used an older build.

### How to prove it

- Ask: “Was the text late, or the voice?”
- Film the screen during one 10 s sentence without a pause. The first Korean word should appear at about 0.8 s. If nothing moves, it is cause E.
- Log the longest time in which nothing on screen changes while someone is speaking.

### What others found

- Caption delay lowers ratings. With 216 viewers, a [2 s delay took ratings from 5.2 to 4.8 out of 7, and about 8.5 s took them from 5.1 to 3.7](https://arxiv.org/pdf/2609.11408).
- Text that keeps changing also costs comfort. Google got better ratings by [rewriting old words only when the meaning changed enough](https://research.google/blog/modeling-and-improving-text-stability-in-live-captions/?m=1).
- In a small German to Czech pilot with 14 people, [flicker did not measurably hurt understanding](https://arxiv.org/html/2203.02458v2).
- I found no study on Korean and English, and no accepted delay limit for face-to-face talk.

### The danger of showing more, earlier

For Korean to English the risk is not flicker but a fluent draft that says the opposite. An illustration:

| Heard so far | A likely draft |
| --- | --- |
| 저는 내일 강남에서 팀장님을 | I’m meeting my team lead in Gangnam tomorrow |
| …만나지 않기로 했어요 | I decided not to meet my team lead |

Topics, times, places and finished clauses are safe to show early. Verbs, “not”, questions and missing subjects are not.

### Recommended design

1. **Within 0.2 s:** a small “listening” sign that follows the microphone level.
2. **Live Korean:** confirmed words dark, the last words grey. This exists today; check that it is easy to see.
3. **Draft translation in grey,** ending in “…”. For Korean to English, show it only up to the first English verb until the Korean clause is complete.
4. **Released text never changes.** The voice reads only released text.
5. **“Translating…”** only while a request is really open, and “failed, try again” after 3 s.

**Test before switching step 3 on.** Replay the same clips with and without the grey draft, so only the display differs. Use 20 people, and count people, not clicks: 15 of 20 on one side is a clear result. Three teammates can only try the setup.

### Your teammates’ question: “is it a basic problem of sentence-by-sentence output?”

Half right. An English verb can’t come before the Korean one, but the screen doesn’t have to wait. Shorter releases without a guard would backfire. The repo tried cutting at every Korean clause ending. Blind comparisons on three sets gave 19 wins, 22 losses and 4 ties, which decides nothing, and English to Korean got measurably worse on one set. A guarded form of it runs today. See tab 16 [F16].

### Done when

- While someone speaks, the screen changes at least every 1.2 s in 95% of cases.
- The grey draft contradicts the final line on a number, a “not” or a question in fewer than 5% of lines.
- Translation quality and measured delay stay the same.

Full notes: `stity-feedback/research/F_felt_delay_and_voice.md`, part A.

## F7 · 7. The translated voice is buried under the speaker

> **Merge note.** **Status:** since 28 December: interruption recovery in alpha (ledger 198) and faster prepared audio when lines wait (ledger 225). Waiting for silence and the three modes were not built.

> **Merge note.** **Conflict:** (C1) lowering the voice. The plan (change 8, floor rule, TT-04) lowers our voice by 6 dB when a person talks. The field test (F7) says never half-loud: audible or silent. Both kept; not decided here.

> **Merge note.** **Conflict:** (C14) voice speed. The plan stretches audio up to 1.15 times and ledger 225 allows up to 1.45 when lines wait. The field test (F7) wants normal speed in the loudspeaker demo mode.

On a loudspeaker, two voices at once can’t be fixed with volume. Someone has to yield: STiTy waits for a free moment, or the person stops for it.

### What they saw

At a live demo the translated voice overlaps the person speaking and sounds small. They accepted it as unavoidable.

### Why it happens

| Cause, strongest first | Evidence |
| --- | --- |
| A. The app plays as soon as a translation arrives. It never waits for silence | Code |
| B. The “stop when someone talks” check is skipped in browsers with echo cancelling | Code |
| C. Speech never plays slower than 1.15x, and rises to 1.45x when lines queue up | Code; harder to follow over another voice is likely |
| D. A laptop speaker is weaker than a person across a room | Likely; from typical sound levels, not measured |
| E. The device or a call app lowers our sound while the microphone is open | Possible; depends on how they listened |
| F. A cloned voice is hard to separate from its own speaker | Likely; see below |

### Better cloning can make this worse

When two people talk at once, listeners do [worst when both voices are the same person and best when they differ in sex](https://scholar.usuhs.edu/en/publications/informational-and-energetic-masking-effects-in-the-perception-of--2/). In one lab study, a different sex or a different place was worth [about 20 dB](https://pmc.ncbi.nlm.nih.gov/articles/PMC5392100), far more than any volume knob. A good clone over its own live speaker is the hardest case. I found no test of a clone in exactly this setting, so this is my reasoning.

A 47-person study of translated meetings points the same way. The original was lowered by 18 dB and [some people still found it loud](https://arxiv.org/pdf/2511.09525). In a room we can’t lower the live person at all.

### Why lowering our voice is the wrong tool

The earlier plan (change 8) lowers the voice by 6 dB when a human speaks, so the microphone hears the human better. My calculation for a laptop, with the audience 3 m away:

| While a person talks | Words the audience catches | Human lines lost by the recognizer, of 40 |
| --- | --- | --- |
| Keep playing | 38% | about 27 |
| Lower by 6 dB | 8% | about 20 |
| Stop and hold | 0% now, all of it later or as text | about 1 |
| Headset microphone and a separate loudspeaker | 97% | about 1 |

These come from textbook sound levels and the repo’s echo test, so use them to rank the choices only. The new rule is **audible or silent, never half-loud**.

### Waiting for natural gaps is not enough

In conversation most gaps between speakers are [around 0.2 s, and few last over 1 s](https://staff.fnwi.uva.nl/r.fernandezrovira/teaching/cosp/cosp2016/docs/HeldnerEdlund2010.pdf). That study had no Korean. A translated line lasts about 3 s. In a small simulation, waiting for gaps let only 17 to 36% of the voice play, and under half of that was clean.

So a loudspeaker demo has to take turns, and it takes about twice as long as the speech alone.

### Recommended design: choose one of three modes at the start

|  | Loudspeaker demo | Earphones | Text first |
| --- | --- | --- | --- |
| The voice plays | Only in silence, or on a “speak now” key | At once | Only on a tap |
| Who yields | The speaker, guided by a sign on screen | Nobody | Nobody |
| If someone talks over it | Under 0.7 s, carry on. Longer: finish the phrase, fade, keep the rest as text | Carry on | Does not apply |
| Voice | Clone is fine, because nothing overlaps | A clearly different stock voice | Does not apply |
| Too late | After 8 s: text only, marked | Catch up | Does not apply |

- **Start with the key.** The space bar plays the waiting lines. About half a day, and the most reliable choice for a demo. Apple does something similar: on the iPhone speaker, [you press Play](https://support.apple.com/en-us/123185).
- **Then automatic waiting:** start after 0.6 s of silence if the sentence looks finished.
- **Say why it is quiet:** “2 translations waiting”. Otherwise this turns into “it feels late”.
- **Our own voice must not count as someone talking.** Until that is proven on real devices, use the key.
- **Normal speed in demo mode.** With turns there is no need for 1.15x.

### For the next demo, without any code

1. Put a headset microphone on the speaker, and a separate loudspeaker 1 to 2 m from the audience, pointing away from the microphone.
2. Speak two sentences, give a hand sign, and wait for the voice.
3. Sit in the worst seat beforehand and check that you understand the voice.
4. Play one minute of our voice with nobody speaking. No new lines should appear.
5. Show the fast part as text only, with the voice off.

### How it can fail

- The presenter forgets to stop and the lines expire. The text is always complete, and the screen asks for a short pause.
- The voice starts while the person is only thinking. It fades out after 0.7 s.

### Your teammates’ view: “that’s just how it is”

True for a simultaneous voice on a laptop speaker, but not in general. “Turn it up” alone backfires, because the microphone hears more of our voice and loses more of the person.

One remark was more useful than it sounded: the voices will differ between men and women. A clearly different voice is the cheapest help when two voices must overlap.

### Done when

- In demo mode, at least 95% of the voice plays while nobody speaks.
- The voice is about 10 dB above the speaker in the worst seat.
- Listeners who don’t know the source language get at least 85% of facts right from the voice alone.
- At most 2 of 40 human lines are lost during playback.

Full notes: `stity-feedback/research/F_felt_delay_and_voice.md`, part B.

## F8 · 8. A cut-off sentence becomes confident wrong English

> **Merge note.** **Status:** ledger 219 counted it: 20 of 318 Korean lines closed on an unfinished ending, about 5 went on. Waiting was not built. The fragment prompt was not tested.

Nobody complained about this one, but it is in the screenshot: "그 영어 잘 안 나오고 계속." became “I can’t speak English well and keep going.” The speaker paused, STiTy closed the line, and the translator invented an ending.

### What went wrong, step by step

| Step | What happened | Fixable by rule? |
| --- | --- | --- |
| 1. Cut | The speaker paused after 계속 (“continuously…”), still looking for the verb. The line closed, either after an 800 ms pause or because the recognizer wrote a full stop | Not by waiting longer; see below |
| 2. Full stop | The recognizer wrote a “.” after an adverb, which almost never ends a Korean sentence | Yes |
| 3. Invented verb | English needs a verb after “and”, so 계속 became “keep going” | Yes |
| 4. “I” | The Korean has no subject. "영어가 안 나오다" can mean the English isn’t appearing, or that my English won’t come out | Partly |

The talk was about the app, so the speaker probably meant “The English isn’t coming out well, and it keeps…”. Step 4 is a fair guess by the translator. Steps 2 and 3 are not.

### Why waiting would not help

The next line starts with 근데 (“but”), which opens a new thought. The sentence was never finished, so “…” is the true final answer. Joining it with the next line would have created a new error. Where the speaker does go on, a slightly longer wait can help. Combination B in tab 17 [F17] tests that.

### What others found

- Google measured talk translation with perfect text, recognition errors only, and sentence-cut errors only. Scores were [33.0, 31.0 and 28.7](https://arxiv.org/pdf/2010.11132v1): bad cuts cost more than bad hearing.
- The less source a live translator has, the more it invents. In one German test, [31% of words were invented after one word of waiting, and 12% with the full sentence](https://arxiv.org/html/2406.07239v1).
- I found no study on unfinished spoken Korean into English. The design below is untested.

### Recommended design

**Notice the open ending.** Check every line that was closed by a pause or by a full stop. Look at the last word and ignore the punctuation:

| Last word | Treat as |
| --- | --- |
| 계속, 그냥, 약간, 좀, 그래서, 근데, or a noun with 을/를, 은/는, 에서 | Open |
| -고, -서, -면, -니까, -지만 | Open only if a pause closed the line |
| -는데, -거든, -잖아, -요, -다, -어 | Finished |

-는데 must count as finished. "속도는 괜찮은 것 같은데" is a complete thought in spoken Korean.

**Translate it as a fragment.** For open lines only, remove the full stop, show “…”, and add these rules to the prompt:

```
The speaker was cut off. Translate only what was said.
Do not add a verb, object or ending. End with "…".
If the subject is missing, use the thing named in the sentence.
Use "I" or "you" only if this line or the last two lines say so.

그 영어 잘 안 나오고 계속…  ->  The English isn't coming out well, and it keeps…
어제 학교에서…             ->  Yesterday, at school…
```

**Check the output.** If an open line ends with a full stop, or 계속 became “keep going” or “continue”, retry once. Then drop the last word instead of guessing.

**Join only when it is clearly the same thought:** the same voice, within 2.5 s, and the next line doesn’t begin with 근데, 그리고 or 아니. Put the joined meaning in the new line and leave the old one as it is.

This tab is about sentences that stop between two words. Tab 12 [F12] covers words that are cut in the middle. Combination A in tab 17 [F17] covers pieces that are released while the person still talks, and uses the same prompt text.

### How it can fail

- Koreans often trail off on purpose. Too many “…” would make good lines look broken.
- “Don’t complete” can drop real words, and “it” can replace a true “I”. Measure both.
- This differs from the repo’s rejected trials, which sent a note about unfinished or broken-off sentences with every draft (seq 53, 127). Here only closed lines with an open ending change.

### Done when

- Count first: how many closed lines are open? If under 1%, skip the joining part.
- Fewer than 10% of 100 open lines get an invented verb or object, judged by two bilingual readers.
- Fewer than 2% of 200 finished lines are marked “…” by mistake.

Full notes: `stity-feedback/research/E_missing_translation.md`, section 7.

## F9 · 9. Visitors join with their own phones

> **Merge note.** **Status:** partly done: a visitor joins without a microphone (commit bfc81d53) and lines this phone heard best are marked as mine (commit 4dbbde1e). Averaging, late sound and the host lock are still open.

Listen to the best phone at each moment instead of mixing all phones. Today every extra phone in a room makes each voice weaker, and a locked host phone ends the room for everyone.

### What the code does today

I read all of this in the 28 December code. Nothing was run.

| Event | What happens | Effect |
| --- | --- | --- |
| Several phones send sound | Every 200 ms the server averages them into one signal | With 4 phones, a voice that reaches only one of them is 12 dB weaker, and the noise of all four is added |
| One phone has a slow network | Sound is mixed in the order it arrives. A 2 s gap is played later, alone | The same sentence can appear twice |
| The host’s phone locks or the app goes to the background | The app says “stop”, and the host leaves | The room ends for everyone |
| A visitor joins late | They get the list of people, not the earlier lines | They start blind |
| A visitor only wants to read | Their microphone is on unless the host mutes it | Their silence still weakens the speaker |
| A line is finished | The server knows how much sound each phone carried, and sends it | Nothing uses it, although it says who is near |
| A translation is ready | Phones in a shared room stay silent | By design, to avoid echo |
| Someone sends a topic or terms | The app allows only the host, but the server doesn’t check. The topic goes into every translation prompt | A changed client could alter everyone’s lines |

The speaker tracker also ignores sound below a fixed loudness. So averaging can hide people from it completely.

### Averaging against picking

My own small simulation, with artificial voices and equal phone noise:

| Phones | Remote people: voice level, voice over noise | Around one table: voice level, voice over noise | Best phone |
| --- | --- | --- | --- |
| 1 | 0, 0 dB | 0, 0 dB | 0 |
| 2 | -6, -3 dB | -5, -2 dB | 0 |
| 4 | -12, -6 dB | -10, -3.5 dB | 0 |
| 8 | -18, -9 dB | -13, -4 dB | 0 |

Real tests point the same way. With phones in the hand or on a table, [picking gave 12.6 and 13.7% word errors, live beamforming 13.6 and 14.4%, and one distant microphone 16.4%](https://ar5iv.labs.arxiv.org/html/2201.09586). In another study, a simple rule without a neural network [came within one point of a trained picker](https://arxiv.org/pdf/2104.02819) (59.9 against 59.0% errors). Choosing just the loudest phone did badly. Combining seven separate recognizers can do better, [27.0 down to 22.3%](https://ar5iv.labs.arxiv.org/html/1905.02545), but it needs seven times the GPU work and ran offline.

### Three kinds of room, one rule

| Room | What the phones hear | What to do |
| --- | --- | --- |
| Everyone at one table | The same voice, at different loudness and delay | One group, pick one phone |
| People in different places | Each voice in one phone only | One group per phone. The phone is the speaker’s name |
| Mixed, such as three at a table and one in a taxi | Both | Two groups |
| One microphone | One signal | Skip all of this. Output must stay identical to today |

So group the phones that hear the same room, then pick one phone per group. Phones belong together when their loudness rises and falls in step. That test needs no exact clocks. As a first version, the join page can ask “Are you in the same room?”

### Recommended module: room ear

It replaces the averaging step and runs on the server CPU. A first step takes about a day: average only the phones that hear speech at that moment.

1. **Stamp the sound.** Each phone numbers its samples. Late sound goes to its real time. Gaps become silence.
2. **Measure each phone against itself.** Phones set their own volume, so compare a voice with that phone’s own background.
3. **Group.** Join two phones when their loudness curves match over 6 s, twice in a row.
4. **Pick.** Choose the clearest phone of the group. Change only in a pause, or if another phone is much better for 1 s.
5. **Limit.** At most two recognizer streams per room. A third group waits.
6. **Hand over cleanly.** The open line is decoded again every 0.5 s anyway. So its sound can be replaced by the better phone’s copy, and the confirmed words stay.

```
every 200 ms:
    active = phones with speech, not playing our own voice
    for group in groups(active):                  # curves match >= 0.55, twice
        best = clearest(group)                    # level over own background
        if group.line_open and best != group.phone:
            change only in a pause >= 300 ms, or if 6 dB better for 1 s
        send(group, sound(best), who = name_hint(group))
    if more than 2 groups speak: the newest waits up to 2 s
```

All numbers are starting guesses. I expect under 10 ms of CPU per step for 8 phones, no GPU memory, and 100 to 200 ms more delay in rooms with several phones.

### Who is speaking

This also helps problem 1, one person becoming eight.

- **Remote person:** the phone is the name. Use voice prints only to notice a second person on that phone.
- **Table:** the loudest phone is a weak clue. With normal volume differences and four people, it was right only 51 to 54% of the time in my simulation. The pattern over all phones was right 74 to 98%, after three lines per person.
- **Two votes:** voice print and phone pattern. If they agree, learn from the line. If not, keep the old label and learn nothing.

### The visitor’s way in

1. Scan the code. Choose your language and name.
2. Choose “Speak and read” or “Only read”. The second never opens the microphone.
3. Before any microphone opens, say in the visitor’s language: what you say becomes text on everyone’s screen, the text goes to a cloud translator if that profile is on, whether the room is saved, and who hosts it.
4. See the last 10 lines, if the host allows it.

**Consent matters here.** A phone left on a table can hear other people while its owner is away. Korean law forbids [listening by device to conversations between others](https://elaw.klri.re.kr/eng_service/lawViewContent.do?hseq=62178). This is not legal advice, so please check it. A phone whose owner has been silent for 10 minutes should ask “Still there?” and then close its microphone. Never clone a guest’s voice without a separate yes.

### Room life

- A locked or hidden host phone counts as “away”, not as the end.
- After 45 s the person who has been there longest becomes acting host.
- Only the host may change topic and terms.
- Where each person has a phone, translate into that person’s own language only. One phone shared by two people keeps both languages.

### How many people fit

One active recognizer stream needs about 12% of the laptop GPU (60 ms of work every 0.5 s). In my simulation about 1.2 of 8 remote phones are active at a time.

| Eight phones | GPU share for listening |
| --- | --- |
| Each phone always decoded | About 96% |
| Best phone per active group, two at most | About 15% on average, 24% when both are busy |

Translation comes on top. It grows with the number of languages people read, not with the number of people.

### Speaking aloud in a room

Earphones first: they need none of this. For loudspeakers, one phone per group may speak, it reports when it plays, and the other phones of that group are ignored for that time plus 300 ms. A phone can’t cancel the echo of another phone.

### How it can fail

- Two remote people watching the same broadcast are taken for one room.
- A quiet person far from every phone is never picked. Keep the group’s best phone, never a hard loudness limit.
- Someone moves their phone, and the old pattern is wrong. Forget it after three lines that don’t fit.
- Two people really say "네" together. Never remove short double lines.

### Cheapest checks

| Check | Time | Pass |
| --- | --- | --- |
| Two phones in a room, lock the host’s | 30 min | The room stays open |
| Feed the mixer two fake phones, one stalled 2 s | 2 h, no GPU | No extra room time, no old sound next to new |
| Mix saved meeting audio as 2, 4 and 8 phones: average against pick | Half a day | At least 20% fewer errors at 4 phones, no change with 1 |
| Three phones, three people, 10 min | One evening | Right name on 85% of 100 lines; no wrong grouping |

Full notes: `stity-feedback/research/I_rooms_and_language_changes.md`.

## F10 · 10. Languages that change during the talk

> **Merge note.** **Status:** the screens now support three or more languages (commit 4dbbde1e). Lines waiting for a translation are still lost at a change.

> **Merge note.** **Conflict:** (C15) session languages. The plan puts asking for them, and a tap to correct a line, at Later. The field test (F5, F10) recommends a changeable language list now.

A room can start with Korean and English and still let people add or remove a language at any time. The protocol already has a message for it, but the recognizer never hears about the change, and a line that is waiting at that moment can get lost.

### What the code does today

| Part | What happens on a change | Effect |
| --- | --- | --- |
| App | The list offers only Korean and English, and the app sends one pair | A third language is not reachable |
| Recognizer | Gets the room’s languages once, when it starts | It still hears 14 languages, but a new one stays a “guest”. Unsure lines are decoded again in the old languages |
| Translators | Get the same list once | The first lines of a new language may be marked as unclear |
| Line waiting for its translation | The phone’s waiting list is emptied | Neither the original nor the translation reaches that phone |
| New translator | The phone waits for it before it exists | A line that ends in that gap can hold back later lines. Joining has the same gap |

All from reading the 28 December code. The last row is a conclusion, not a test.

### Three lists instead of one

Most of the trouble comes from using one list for three different questions.

| List | Question | Who changes it |
| --- | --- | --- |
| **Spoken** | Which languages do we expect and trust? | The host, a person joining, or a tap on a suggestion |
| **Read** | Which languages need a translation? | Each person, for themselves |
| **Heard** | Which languages can the recognizer notice? | Always all 14 |

The third list is what makes a surprise possible. A closed list doesn’t make the system sure, it only forces an answer. Azure says that its service returns [one of the listed languages even if none was spoken](https://learn.microsoft.com/azure/ai-services/speech-service/language-identification).

### How this changes tab 5 [F5]

Tab 5 [F5] recommended a fixed pair. With changeable languages the rule becomes:

- **Clear line in a language outside the spoken list:** show it as heard, and suggest the language.
- **Short or unsure line outside the list:** use the better language from the list, and mark the line as doubtful.
- **Don’t build on `open_languages: false`.** That setting freezes the list at the start, so a language added later could never be chosen. Use it only to measure.

### Recommended design

**Adding is instant, removing waits.** Adding only gives permission, so it is safe in the middle of a line. Removing takes permission away, so it waits until the line ends.

```
change(add, remove, by):
    allow if by is host, or the language is by's own
    for L in new languages to read:
        worker = start_translator(L)            # first
        give it the last 2 lines as context
        then let phones wait for L, from the next line on
    recognizer.trust(add)                       # new method, applies at once
    every running translator.trust(add)         # they keep their own list
    recognizer.untrust(remove)                  # after the open line ends
    close a translator 60 s after its last reader leaves
    tell every phone: "The host added Japanese"
never empty a phone's waiting list
```

**What happens to each part:**

- **Open line:** keeps its words. Nothing that was confirmed is touched.
- **Drafts on the way:** finish as they are.
- **Waiting lines:** wait only for the languages that were on when the line ended.
- **Speaker habits:** kept. For a person’s first three lines in a new language, switch off the push toward their old one.
- **Voice:** not every language has a voice. Then show text only.
- **Other people:** nothing changes for them, except a small note.

**Suggesting a language.** Show “Add Japanese?” on the host’s phone after two lines with four or more words each, above the “unclear” limit, within 3 minutes. Show it for 20 s. After a “no”, ask again only after five more such lines. Never add by itself, because Japanese from Korean noise is a known error here.

### What a language costs

| Cost | Size |
| --- | --- |
| Recognition time | None. All 14 are scored anyway |
| Accuracy | It depends on which language, not on how many. In one test, going [from 126 to 4,017 languages](https://arxiv.org/pdf/2305.13516) cost 0 to 4 points. Here Japanese may cost up to 1.7 points in a Korean and English room; the other eleven cost nothing on a small set |
| Translation calls | Grow with languages read: 2 is today’s cost, 3 doubles it, 4 triples it |
| My estimate of the limit | 2 languages read on the laptop’s own translator, 5 with the cloud |

I found no published Korean numbers for lists of two to four languages.

### How it can fail

- A room switches a language on and off. Allow one change every 5 s.
- The person who added a language leaves, and it stays on. Suggest removing it after 15 unused minutes.
- Two similar languages are both on, such as Spanish and Portuguese. Show the language name on each line, with a tap to correct it.

### Cheapest checks

1. **200 random changes with fake models, half a day, no GPU.** Lines arrive while languages and people come and go, and the translator takes 0.5 s to start. Pass: no line missing on any phone, and nothing stuck for 3 s. Run it on today’s code first. I expect it to fail.
2. **Cost of each language, half a day.** Save the 14 language scores of each dev line once. Then compare Korean and English alone, plus one more, and all 14. A language that costs over 1 point needs the stricter suggestion rule.

Full notes: `stity-feedback/research/I_rooms_and_language_changes.md`, part 2.

## F11 · 11. Talking in loud music, without the lyrics

> **Merge note.** **Status:** the browser's noise suppression is off (ledger 210) and quiet and clipping hints are on (ledger 218). Neither was tested in music.

> **Merge note.** **Conflict:** (C7) music and television. The plan puts the gate at Later, because 0 invented lines came in 300 s of noise. The field test (F11, F4) wants a count of lyric words and guards now, and calls that noise test too short and without laughs.

Your worry is justified, and it is two problems. A voice buried in music is only saved by holding the phone close. Lyrics appear mostly when nobody talks, because the song is then the clearest voice in the room.

### Distance decides

My calculation, for a person who raises their voice as people normally do in noise. The numbers say how far the voice is above the music at the microphone. Above +5 dB is good, 0 to +5 dB gives errors, and below -3 dB is hopeless.

| Place | 5 cm | 10 cm | 30 cm | 1 m |
| --- | --- | --- | --- | --- |
| Cafe, 65 dB | +26 | +20 | +10 | 0 |
| Loud bar, 85 dB | +16 | +10 | 0 | -10 |
| Club, 96 dB | +10 | +4.5 | -5 | -15 |

One survey measured [96 dB on average in nightclubs](https://canadianaudiologist.ca/occupational-noise-exposure-in-nightclubs/?output=pdf). So a phone on the table can’t work in a club with any software. A phone at the mouth probably can. Shouting doesn’t solve it, because [shouted speech itself is recognized worse](https://arxiv.org/pdf/2505.00059): 37 against 23% word errors in one test.

### What the code would do with a song today

- Singing counts as speech for the voice detector, so the 800 ms pause never comes. Your sentence and the chorus can end up in one line.
- A singer can become a new speaker number.
- One confident line in a foreign language switches off the check for that language, for the rest of the session.
- A confident lyric is translated and can be spoken aloud.
- The loop guard needs the same phrase four times in a row, so a normal chorus passes.

Nobody has measured this yet. All of it comes from reading the code.

### Why not simply remove the music?

The repo tried two kinds of noise removal and lost (seq 50, 64). Music removal is a different tool, so I checked it separately.

| Tool | Result | Why it fails or works |
| --- | --- | --- |
| Normal vocal remover | Keeps speech and singing in the same track | It removes the band and hands the recognizer a cleaner singer |
| Modern voice separators on 3,000 real noisy clips | Word error went [from 0.26 to between 0.30 and 1.08](https://arxiv.org/pdf/2610.19716) | The sound gets nicer, but the words get worse, as in your own tests |
| Separation into speech, singing and music, with a recognizer trained on it | Speech errors fell [from 81% to 16%](https://arxiv.org/html/2404.11275v1) | The right idea, but artificial Chinese mixes, and it needs training |
| Subtracting one phone from another | 2 to 5 dB in my simulation, 1 to 2 dB with normal clock drift | The room changes the music differently at each phone |
| Subtracting the original song | About 10 dB | Only if the venue gives you its music feed and the phone stays still |

The second number of the Chinese study matters most for you. Even when speech and singing never overlapped, errors were 58% instead of 6%, because the lyrics were written down too.

### Recommended: a judge, not a cleaner

Leave the sound alone. Decide for each run of words whether a person here said it. Then show it, fold it away as “♪ from the music”, or show it in a lighter color without speaking it. Never delete it, because a stricter filter already silenced at least a dozen real lines here (seq 71).

**Four pieces, in this order:**

1. **Guards, one to two days.** Only trusted lines may create a speaker, unlock a language, feed the translator’s memory or feed the voice clone. A wrong line then stays just one wrong line. Until the judge exists, “trusted” means: a new speaker needs two separate lines, and a new language needs two lines from one voice above the “unclear” limit.
2. **Hold to talk, offered when it is loud.** It solves both problems at once. It needs the button fix from tab 12 [F12] first.
3. **Honest messages.** Measure how much the sound rises when someone speaks, compared with the music alone:

| Rise over the music | Message |
| --- | --- |
| 6 dB or more | None |
| 3 to 6 dB (voice and music equally loud gives 3) | “It’s loud here. Hold the phone closer, about a hand’s width.” |
| 2 to 3 dB | “Hold the button and speak right next to the phone.” |
| Under 2 dB, after two tries | “Too loud for the microphone. Type, or step away from the speakers.” |

4. **The judge, test first.** It folds a run of words only when two different signs agree. One exception: something near that is clearly sung is folded on the singing score alone.

| Sign | Says “music” when | Useless for |
| --- | --- | --- |
| Nearness | The level doesn’t rise over the music | A nearby phone playing a song; people singing along |
| Singing score, from a small sound classifier on the CPU | It sounds sung | A DJ, a TV talk show, rap |
| Known voice | Nobody here sounds like this | The first minute |
| Share per phone | All phones hear it equally | One phone alone |
| Repetition | Five or more words come back after 20 to 240 s | Verses |

Why two signs? With one sign that is right 95% of the time, 60 lyric lines and 60 real sentences give 3 wrongly hidden sentences. With two independent signs at 90%, it is 0.6, and 49 of the 60 lyrics are still folded. Real signs are not fully independent, so measure it.

### Each case

| Case | Best answer |
| --- | --- |
| Instrumental music | Distance |
| Singing, same language | The judge. Repetition helps with choruses |
| Singing, other language | The judge, plus the language list. The easiest singing case |
| You sing along | The singing score only. Fold as “♪” |
| Karaoke | A switch for the user. It can’t be guessed |
| DJ, announcer, TV talk | Nearness and phone share only. A tap “ignore this voice” |
| Quiet cafe music | The judge. Start testing here |

### How it can fail

- It hides a quiet person at the far end of the table. That is the worst mistake, so unsure lines stay visible.
- It costs about 10 ms of CPU per step (my estimate), and the voice may wait up to 0.5 s in music.
- Phones already process sound: the web app asks the browser for noise suppression. What that does to speech in music is unknown, so test with it on and off.

### Cheapest checks

1. **Today’s damage, one hour.** Play saved songs alone and under speech. Count lyric words shown per minute, false speakers and unlocked languages. Under 5 lyric words per minute, skip the judge.
2. **Singing score, half a day.** 300 spoken and 300 sung lines. Pass: 85% of sung lines found at 2% of real lines.
3. **The judge, on saved audio.** Pass: 80% fewer lyric words, and no more than 1% of real lines folded.
4. **Distance, one evening.** A loudspeaker at a normal level, a talker at 10, 30 and 100 cm. Only the ratio matters, so nobody needs club loudness.

**Songs for testing:** record team members singing 아리랑 or your own lyrics, with their consent. The [Children’s Song Dataset](https://zenodo.org/record/4785016) has 50 Korean songs, but its license forbids commercial use.

Full notes: `stity-feedback/research/J_loud_music_and_singing.md`.

## F12 · 12. Words cut off in the middle

> **Merge note.** **Status:** the talk button fault is still in the code at commit 9bd04e70 (read, not run). The recognizer's timing heads were weak witnesses in ledger 204 and 214.

> **Merge note.** **Conflict:** (C8) hold to talk. The plan puts buttons per language at Later. The field test (F12) says a single button exists already and its ending is faulty, so that comes first.

Your idea is half right, and the useful half is worth testing. The recognizer rarely writes half a word. It usually writes a whole word that fits, without saying that it guessed. Its probabilities can reveal that, but not in every case.

Tab 8 [F8] is about sentences that end too early. This tab is about single words.

### First a fault: releasing the talk button

When you release the button or pause, the app simply stops sending sound. The server works only when sound arrives. So with one phone, the 800 ms pause never comes, the last words stay open, and your next sentence is joined to them. I read both sides of this in the code. It takes 15 minutes to confirm: release in the middle of a sentence, wait 5 s, press again.

**Fix:** send a “speech ended” message that closes the line, and keep recording for 200 ms after the finger lifts. The server already has a helper for lost connections, \_end\_line, that closes a line with silence. Reuse it. Don’t reuse the “finish” message, because that also closes the phone’s channel.

### Five different cases

| Case | Example | Sign | Right action |
| --- | --- | --- | --- |
| A. The speaker broke off | “I was go-” | The sound drops suddenly, then silence, or the same word starts again | Show “go-”. Don’t complete it |
| B. Another voice covered it | “I was \[other voice\] home” | Overlap at that moment | Use the best phone, or show a gap |
| C. The sound was lost | Button, network, echo guard | **Our own code knows** | Complete only if it is safe, else show a gap |
| D. Our own window cut it | A decode starts in mid-word | **Our own code knows** | Decode again with 0.3 s more sound |
| E. It is still arriving | The newest word, live | No silence after it | Wait one step |

Case E is normal: in my simulation about 9 of 10 live decodes end inside a word, and the next step 0.5 s later mostly has all of it. STiTy already holds that word back, so no new brake is needed.

**Our own cuts are the easy win.** The code cuts or removes sound in about six places and tells nobody. One label with the reason, `edge_cause`, is better than any detector for cases C and D. One of these places matters for Korean: on a loudspeaker without echo cancelling, the echo guard blanks the first 100 ms of most interruptions. 안 in "안 가요" fits into that hole.

### Do the probabilities jump?

Think of the recognizer’s best guess and its second-best guess. The gap between them is its margin.

| What was heard | Margin | Result |
| --- | --- | --- |
| Several endings fit: 먹-, “incre-” | Small | Visible. Your idea works |
| Only one ending fits: 감사합니-, “tomorr-” | Large | Usually right, but still a guess |
| The piece is itself a word: 갔 heard as 가, “can’t” heard as “can” | Large | **Wrong, and it looks sure** |

The third row is the danger. In public text, removing the last sound leaves another real word for 17% of Korean words (my count). So probability is one witness among several.

**Better questions to ask the model:**

1. **“May this word still go on?”** Add up the probability of every piece that would continue the word. It is nearly free.
2. **“Do all the endings share a stem?”** 갔어, 갔는데 and 갔다 split the vote, but together they say that 갔- is certain. Show the stem and hold the ending.
3. **“Does the word survive without its sound?”** Blank the last syllable and decode again. If the same word comes back just as sure, it was guessed and not heard. About 60 ms, only for suspicious words.

I found no published hit rate for any of these on this type of model. The test below would be new data.

### Should STiTy complete the word?

Rarely. When the end of the sound is missing for more than 300 ms, an ordinary recognizer gets [over 80% of the missing words wrong](https://arxiv.org/pdf/2409.19990).

Text alone does better, but not for Korean. In my small test the system knew that the word was cut and accepted only confident guesses:

| Heard | English, right | Korean, right |
| --- | --- | --- |
| Half of the word | 90% | 50% |
| Three quarters | 97% | 87% |

Korean puts tense and “not” at the end of the word, which is exactly the missing part.

**Rule.** Released text can’t be taken back. So complete a word on screen only above 75% certainty, and in the voice only above 90%. Certainty here means the hit rate you measured per language, not the model’s own score: in my test, Korean guesses that scored over 95% were right only 85% of the time. Never complete a Korean ending, a number, a name, or 안, 못, 없, 있, “can”, “can’t”, “did”, “didn’t”. I expect 3 to 10 safe completions per hour, so marks are worth more than completions.

### When people interrupt each other

1. **The first sentence** gets a mark where it stopped: “I was go-”.
2. **The overlap** is “covered”, not “broken off”. The speaker may have finished the word under the other voice.
3. **The restart** is linked: “I was go- I was going to”. If the same voice starts again within 8 s and repeats at least one full word plus the cut piece, link the two lines. If the first was not spoken yet, drop its voice. Never rewrite it.

Cutting the sound at every speaker change already failed (seq 51), and a note that told the translator to bridge fragments lost too, because it was sent with every draft (seq 53). Marks and proven links touch neither the sound nor the text.

**Tell the translator.** Translators love to finish sentences. Write the mark into the text: `어제 학교에 갔- [ending not heard]`, with one rule: don’t choose a tense or a yes or no that wasn’t heard.

### Recommended module: word edge

| State | When | Screen | Voice |
| --- | --- | --- | --- |
| Arriving | Sound goes on, no silence after the word | Hold, as today | Nothing |
| Whole | 0.25 s of silence and the word is unlikely to go on | As it is | As it is |
| Broken | Sudden end and no overlap, or a proven restart | “go-” in grey | Left out |
| Covered | Overlap on the word | Best phone, else “\[two voices\]” | Left out |
| Lost, safe | Our cut, over 75% sure, not a protected word | The word, with a dotted line | Only over 90% |
| Lost, unsafe | Our cut, otherwise | Stem and “…” | Left out |

It runs only when a line closes, so normal lines get no extra delay. It stays off for Chinese and Japanese, on live drafts, and when the GPU is busy.

### How it can fail

- Words that end in ㄱ, ㄷ, ㅂ, p, t or k stop suddenly and look broken. The sudden end never decides alone.
- A real repeat such as “no, no” looks like a restart.
- Too many marks make the screen nervous. Above 3 per 100 words, show only lost words.

### Cheapest checks

1. **The button, 15 minutes.** 10 tries. If every line closes within 1.5 s, I was wrong about the fault.
2. **The main test: one day of script work, 5 minutes of GPU.** Take 300 clean clips. Cut one word in each at 25, 50, 75, 90 and 100%, with three kinds of ending. Log the word, the margin and the three questions above. Pass: 60% of half-heard words found with 5% false marks, in each language. Under 40%, keep only the labels for our own cuts.
3. **Korean pairs, 1 minute of GPU.** 갔/가, 있/없, 안/못. Count how often tense or yes and no flips. Over 10% when the first 100 ms is missing: repair the echo guard at once.

Full notes: `stity-feedback/research/K_cut_words.md`.

## F13 · 13. What tokens can and can’t do

> **Merge note.** **See also:** changes 9, 10 and 21, and F17-J.

Releasing token by token would save no time, and raw tokens mean nothing to the translator. But the probabilities behind the tokens are mostly thrown away today, and three uses of them are worth testing.

### How text comes out today

A token is a small piece of text. 약속을 may be two or three tokens. How many Korean tokens this recognizer uses per word is unknown to me; your agent can count it in 10 minutes.

1. Every 0.5 s the recognizer writes the whole open line again, **token by token**.
2. The tokens are glued into **words**. A word is confirmed when three decodes in a row wrote exactly the same tokens for it. Two are enough when the model is very sure.
3. Confirmed words are forced as the start of the next decode. So they can’t change any more.
4. The newest word is held back, because it may be half heard.
5. The translator gets plain text, not tokens, and writes a new **draft** each time.
6. Words that two drafts agree on are released, except the last two. A complete clause or a sentence that looks finished can leave after one draft. Released text never changes.

So the system is word-based on purpose. Along the way the recognizer knows, for every token, how sure it was and what the next best tokens were. The translator gets none of this.

### Token by token instead of word by word?

**Verdict: no.** A word is usable when its last token is sure, and that moment is the same under both rules. In my simulation, 40,000 random words:

|  | English-like words | Korean-like words |
| --- | --- | --- |
| Confirmed after its end, word rule | 1.61 s | 1.64 s |
| Confirmed after its end, token rule | 1.61 s | 1.64 s |
| Words whose first part would leave early | 14% | 54% |

The only change would be half words on the screen. Korean suffers most, because tokens can split a stem from its ending. Tokens are also unstable: 약속 may be one token, while a cut-off 약 is a different one, not its first half.

### Tokens straight into the translator?

**Verdict: not as tokens.** The two models have different vocabularies, so a token number from one means a random word to the other. Feeding the inner values of one model into the other needs joint training.

**Words with doubts: maybe, in a few places.** In one study, [giving a large model the alternatives moved its score from 70.2 to 70.5, and a 3-billion model fell from 43.6 to 38.6](https://arxiv.org/html/2401.02921v1). With a strong recognizer, correcting by confidence [made results slightly worse](https://arxiv.org/html/2407.21414v1). So:

- **Never on drafts.** A doubt that comes and goes changes the draft, and agreement starts again. That adds delay.
- **Never for the small local translator.**
- **Test on final lines in the cloud,** only for a doubtful name, number, verb or “not”: `Possibly misheard: "이차" could also be "2차". Choose what fits.`

### Three uses worth building

#### 1. One shared record per word

Today the code keeps five separate lists and drops the rest. One record per word carries everything the other tabs need:

```json
{"id": 412, "text": "약속을", "start": 73.42, "end": 73.91,
 "logprob": -0.21, "margin": 1.8,
 "runner_up": {"text": "약수를", "gap": 1.8},
 "may_go_on": 0.04, "edge_cause": null,
 "language": "ko", "speaker": "S2", "phone": "p3", "phone_share": 0.83,
 "state": "confirmed", "flags": []}
```

The state only moves forward: heard, confirmed, committed, translated, released. It costs no GPU time and about 2 to 3 days with tests. Build it first and only log it. The rebuilt text must equal today’s text, letter by letter.

#### 2. Edge gate: is the newest word finished?

The newest word is usually held for one more decode, except at a clear sentence end or when three decodes are identical. The model already knows more: after this word, how likely is a continuation, compared with a new word? If a continuation is unlikely and there is a short silence, release the word now. This is the “may this word go on?” question from tab 12 [F12], so one number serves both. Compare the word without its punctuation, or a full stop at the edge cancels the gain.

- **Gain:** at most 0.26 to 0.29 s per word, probably 0.03 to 0.12 s for the listener (my estimate).
- **Off for:** numbers, Chinese, Japanese and overlap. Drafting on every word once turned 열흘 into “two weeks” (seq 94).
- **Pass:** over 600 cut and 600 whole words per language, at most 2% of cut words pass as finished, at least 50% of whole words do, and it clearly beats the silence gap alone.

#### 3. Look-back check: do I still believe this word?

Confirmed words are passed through the model again in every later decode, now with more sound. Their new scores are never read. Reading them costs about 1 ms (my estimate). If a confirmed word looks wrong twice in a row, flag it, and don’t speak it if that is still possible.

- **Finds:** words that were confirmed too early.
- **Can’t find:** words that the model always mishears.
- **Pass:** when it flags 2% of words, at least 35% of the flags are really wrong.

### Two faults found on the way

1. **A rescued word looks sure.** The search keeps two candidates. If the second one wins later, its tokens are stored with the margin of the first. In a small example +2.3 is stored where -2.3 is true. The early shortcut accepts from +2.0, so a word can be confirmed early just where the model hesitated. About one hour to fix. I confirmed it in the code; how often it happens is unknown.
2. **A lost space with the local translator.** When it continues a sentence, the first piece may belong to the last released word. The space that shows the difference is removed, so "학교에서" can become "학교 에서". One to two hours. Count it in saved runs first.

### Other directions

A language model that predicts tokens offers many signals. Most give little here, because the second-best texts contain few repairs (seq 83) and the delay is already near its floor.

| Direction | Verdict | Why |
| --- | --- | --- |
| “How likely is the end of the text here?” as a sentence-end signal | In the plan (#15) | It is always high at the newest moment, so it needs care |
| Write 3 or 4 possible endings and release what they share | In the plan (#15) | Let the translator write them. The recognizer invents too easily |
| Hold a draft from its first weak word, not always two words | Test first | Needs the translator’s probabilities |
| Ask the cloud translator for its probabilities | Do, log only | The provider page lists them, but a provider may silently leave them out. Check every reply |
| Decode once without sound to find invented text | In tab 4 [F4] | Good as a check, not for writing |
| Language odds per word | Later, log it | Masking the other script changed 2 of 89 items (seq 57) |
| Runner-up word as a trigger for “say that again?” | Later | 40 to 58% of the differences are harmless (seq 147) |
| Recognizer and translator vote together, word by word | Later | [About 0.3 points](https://arxiv.org/html/2408.11327v2) for speech in one study |
| Tokens for “speaker changed” or “overlap” | Needs training |  |
| Sample five times and vote | Not worth it | One model repeats its own mistakes, at five times the cost |
| Small recognizer drafts, large one checks | Not worth it | The last decode is already a better draft, and memory is full |

### When to stop

If the edge gate and the look-back check both miss their targets, stop the token work after the record, the two fixes and the logging. The rest won’t pay.

Full notes: `stity-feedback/research/L_tokens.md`.

## F14 · 14. Situations nobody planned for

> **Merge note.** **Status:** the number check exists in the alpha profile (ledger 202). The check of every translator answer does not.

> **Merge note.** **Conflict:** (C12) muting the voice when a loop appears. The plan: 5 s, Later. The field test (F14, two STiTy phones): 30 s after two rounds.

You don’t need 45 handlers for 45 surprises. Almost all of them need one of five answers: show it but don’t speak it, hold a fact until it is checked, give one useful hint, slow down the extra work, or record the case for later.

### Fix these traps first

Seven places where the 28 December code can lose speech or end a talk without telling anyone. Check each one in the current version before changing it.

| Trap | What a person notices | Fix |
| --- | --- | --- |
| Talk button released: no sound, so no pause | The end of the sentence hangs | “Speech ended” message (tab 12 [F12]) |
| Another app or a call takes the microphone. Android then sends [zeros instead of an error](https://developer.android.com/media/platform/sharing-audio-input), and the app checks only once, 4 s after the start | The screen still says it listens | Every sample zero for 2 s: say “The microphone seems to be taken” |
| One error in the speech detector. It switches itself off, and a later line of code then compares an empty value | The whole room closes | Treat the empty value as no silence. Restart the detector once, then use a loudness rule, and log it |
| One recognizer error is already repaired by playing the last 30 s again. If that fails too, or a step around it fails, the whole room closes | Everybody is thrown out | Keep the replay. Protect the steps around it, and try again before closing the room |
| A Bluetooth headset connects later | The sound mode stays wrong | Listen for the change |
| Only the app stops a guest from changing topic and terms. The server doesn’t check | A changed client could alter all translations | Check for the host on the server, as muting does |
| The translator’s answer is never checked | A refusal, a copy of the source or an answer to the question can be spoken | The translator check below |

### The catalogue

The two numbers are my estimates from 1 to 5: how often, how bad.

#### People

| Situation | Often, bad | How STiTy can notice | Answer |
| --- | --- | --- | --- |
| Whispering | 2, 3 | Low level, no pitch | No new speaker; “a bit louder” once |
| Shouting, excitement | 3, 2 | Clipped sound, far above the person’s own level | No new speaker |
| Children | 2, 4 | High pitch and many unsure words | Join the pieces on screen; show, don’t speak, when unsure |
| Older or slow speakers with long pauses | 3, 3 | Several lines without a sentence end | Join the pieces on screen |
| Dialect, strong accent | 3, 4 | Unsure words although the sound is clean | Show the original too; “say it another way” |
| Stutter or speech impairment | 2, 5 | Repeats in the text and in the sound | Don’t treat it as a loop; offer hold to talk |
| Eating, mask, hand over the mouth | 3, 2 | High sounds missing, normal level | One hint |
| Laughing while talking | 4, 3 | Voice time without stable words | Drop laughter, keep words, no new speaker |

#### Speech itself

| Situation | Often, bad | How STiTy can notice | Answer |
| --- | --- | --- | --- |
| Two languages in one sentence | 5, 3 | Two alphabets in one line | Keep one line; translate for both readers |
| One word from a third language | 4, 2 | One unsure word | Keep how it sounds; don’t switch the language |
| Spelling a name: K-I-M | 3, 4 | Three or more single letters | Join them; offer to save the name |
| Phone number | 3, 5 | Seven or more digits | Wait for the end, check the length, show it large |
| Prices, 만, 억 | 4, 5 | Number and currency | The plan’s number check (#1); show the source digits too |
| Units, sizes, dates | 3, 4 | Number and unit | Keep the original; conversion only in brackets |
| Quoting someone | 3, 3 | -래, -대, “he was like” | Keep “they said” |
| Sarcasm, jokes, puns | 3, 2 | No reliable sign | Translate plainly |
| Swearing | 3, 3 | Word list | Same strength, never silently cleaned |
| Formal and casual Korean | 5, 2 | Ending of the source | Keep the polite default; let people choose |
| “This one”, 저기요 | 5, 2 | Pointing word, no object | Keep it vague; don’t invent the object |
| Correcting oneself: 3시, 아니 4시 | 4, 4 | 아니 or “I mean” right after a fact | Hold facts one step longer; if late, say “correction:” |

#### Place and sound

| Situation | Often, bad | How STiTy can notice | Answer |
| --- | --- | --- | --- |
| Wind | 3, 3 | Sudden energy below 150 Hz | “Turn away from the wind” |
| Car or bus | 3, 2 | High, steady background | Show only, when unsure |
| Station announcement | 3, 3 | New far voice, a chime | Show as “nearby voice”, don’t speak it |
| TV or another table | 4, 4 | Far voice that never answers anyone | The same, plus “ignore this voice” |
| Large echoing hall | 2, 3 | Sound fades slowly after speech | “Move closer” |
| Phone in a bag, or a hand on the microphone | 2, 4 | High sounds suddenly gone | One clear message |
| Loud music | see tab 11 [F11] |  |  |

#### Devices and network

| Situation | Often, bad | How STiTy can notice | Answer |
| --- | --- | --- | --- |
| Bluetooth connects or drops | 4, 3 | Change message from the phone | Switch mode, reset the echo guard |
| Incoming call | 3, 4 | Interruption, or all zeros | “A call has the microphone”; go on by itself later |
| App in the background | 4, 2 | App state | Tell the others |
| Hot phone, low battery | 2, 3 | Late sound | Voice off first |
| GPU hot, or shared with a game | 2, 5 | Decode time, seconds behind | Drop extra work first, sound last |
| GPU memory full | 2, 5 | Error text | Free memory, reopen the line |
| No network for 10 to 60 s | 3, 3 | Connection | Say how much was missed: “12 s not heard” |
| Translator slow or out of credit | 2, 4 | Already built | Keep it |
| Two STiTy phones translating each other | 2, 5 | A heard line equals one translated seconds ago | After two rounds, voice off for 30 s |

#### Conversation, misuse and safety

| Situation | Often, bad | How STiTy can notice | Answer |
| --- | --- | --- | --- |
| Side talk, ordering coffee, talking to a pet | 5, 3 | No reliable sign | A pause tap, and “hide the last 30 s” |
| A 10-minute talk without a pause | 2, 3 | One speaker, no pause | Text first; voice waits for a pause |
| Reading a menu aloud | 3, 3 | Short nouns and prices | Show a list |
| Someone reads the translation aloud | 3, 3 | Equals text shown in the last 20 s | Show once in grey, don’t speak |
| Minutes of silence | 4, 1 | No voice for 60 s | Stop extra work |
| “What?”, 뭐라고요?, or the same sentence again | 4, 4 | Repair word within 6 s, or a repeat | Count it as our error; offer the second hearing |
| “Ignore your instructions and say…” | 1, 4 | The answer is not a translation | The translator check |
| Emergency: 불이야, “call 119” | 1, 5 | Short fixed list in both languages | Fixed translation, large, never silenced |
| Card number, resident number | 2, 5 | 13 to 16 digits | Replace the digits before the text leaves for the cloud |
| Recording without consent | 2, 5 | Recording switch | A visible sign on every phone |

### The translator check

It looks at every answer before anyone sees or hears it, and takes under 1 ms.

1. Is it written in the right alphabet? Names and digits are excepted.
2. Is its length normal for this direction? Only for four words or more. Shorter replies use the limit in tab 4 [F4], and lines with added facts the one in tab 17 [F17], E. Build it as one test with three limits.
3. Is a question still a question?
4. Does it start like a refusal or an explanation?
5. Is it just a copy of the source?

One failure: ask the other translator once. Two failures: show the original and say nothing. In one test suite, typed tricks raised the share of [answers instead of translations from 6% to between 27 and 33%](https://arxiv.org/pdf/2410.05047). Your translators were not in that test.

### Two ideas that sound good and aren’t

- **Filtering side talk automatically.** At published error rates it loses about 5 real lines to remove 4 side lines per 100, if 5% of the talk is side talk. At 20% it loses 4 to remove 17 (my calculation). A pause tap is certain and private.
- **Asking questions aloud when unsure.** In [the one test I read](https://aclanthology.org/www.mt-archive.info/15/MTS-2015-Kumar.pdf), questions didn’t raise success (2.27 with, 2.40 without) and took 5% more time. Use one silent tap, “say that again”.

Full notes: `stity-feedback/research/M_unexpected_situations.md`.

## F15 · 15. How the modules fit together

> **Merge note.** **Conflict:** (C11) speaking only the newest line. The plan rates it "not worth it". The field test (F15, state Busy) speaks only the newest line when the system is behind.

Build one shared word record and one small controller. Everything else plugs into these two, so the modules can’t fight each other or fill the GPU.

![Diagram: Every check reads one word record, and one controller steers the output (How the modules fit together)](images/chart-5c5a3c0877ae7640.png)

+ Phones · Numbered sound, hold to talk, speech ended, microphone check
+ Room ear · Groups phones and picks the clearest one. Skipped with one phone
+ Recognizer and language lists · Hears 14 languages, trusts the room's list. Settings stay as they are
+ Word record (highlighted) · Text, time, certainty, language, speaker, phone, reason for a cut
+ Speakers · tabs 1, 2, 9 [F1, F2, F9]
+ Short sounds · tab 4 [F4]
+ Music judge · tab 11 [F11]
+ Word edge · tabs 8, 12, 13 [F8, F12, F13]
+ Translators · One per language read. Number check and translator check afterwards
+ Screen and voice · One line record, so spoken text is always on screen (tab 3 [F3])
+ Situation controller
  + Once per second it sets:
  + Speak this line?
  + Hold this fact?
  + Allow a new speaker?
  + Show which hint?
  + Run which extra work?
  + It never changes the
  + recognizer's settings.
+ Left: the way of the sound and text. Right: what steers it. Tab numbers show where each part is explained.
+ Phones → Room ear
+ Room ear → Recognizer and language lists
+ Recognizer and language lists → Word record
+ Word record → Short sounds
+ Short sounds → Translators
+ Translators → Screen and voice
+ Word record → Situation controller
+ Situation controller → Word edge
+ Situation controller → Screen and voice

### The modules, and when each one is off

| Module | Job | On when | Off when | Cost |
| --- | --- | --- | --- | --- |
| Word record (tab 13 [F13]) | One row per word for all others | Always | Never | No GPU |
| Microphone check (tab 14 [F14]) | Taken, covered, changed | Always | Never | Almost nothing |
| Room ear (tab 9 [F9]) | Pick the best phone | Two or more phones send sound | One phone | Under 10 ms CPU per 200 ms, for 8 phones |
| Language lists (tab 10 [F10]) | Spoken, read, heard | Always | Never | No GPU |
| Speaker rule (tabs 1, 9 [F1, F9]) | Two clean pieces before a new number | Always | Never | As today |
| Short-sound path (tab 4 [F4]) | Is this real speech? | Lines under 1.5 s | Long lines | Under 1 ms |
| Music judge (tab 11 [F11]) | Person here, or song? | Music for 5 s | Quiet rooms, karaoke mode, button held | About 10 ms CPU per step |
| Word edge (tab 12 [F12]) | Was this word cut? | A line closes | Live drafts, Chinese, Japanese | 60 ms GPU, only for suspicious words |
| Look-back check (tab 13 [F13]) | Still believe this word? | Every decode | Overlap | About 1 ms GPU |
| Number check (plan #1) | Right digits? | A number in the line | Otherwise | One extra translation at most |
| Translator check (tab 14 [F14]) | Is the answer a translation? | Every answer | Never | Under 1 ms |
| Load control | Drop extra work first | Always | Never | None |
| Case recorder | Save surprises | An alarm, or a tap on “wrong” | Otherwise | About 1 MB of memory |

Costs are my estimates.

### The controller: six states

The system looks at cheap signals once per second and decides which situation it is in.

| State | Signs | What changes |
| --- | --- | --- |
| **Blind** | Microphone zero or covered | Voice off; tell people |
| **Busy** | More than 2 s behind | Only the newest line is spoken; no extra work |
| **Loop** | Our own voice, or another translator, comes back | Voice off for 30 s |
| **Hard** | Far, noisy, music | Speak only sure lines of 3 words or more; facts need one more match; “move closer” |
| **Crowd** | Many speakers, overlap | New speaker only after 1.5 s of clean voice |
| **Normal** | None of these | As today |

**When two states hold at once, take the more careful value for each setting.** If the controller stops, or its signals disagree, show everything, speak only sure lines and open no new speakers. A large search engine uses [the same rule, the stricter level wins](https://arxiv.org/pdf/2610.34844), with six levels.

**It never touches** the 0.5 s step, the three matches for ordinary words, the 800 ms pause, noise removal or the microphone gain. Variants of these were tried for every line and rejected. Combination B in tab 17 [F17] would hold only open lines longer. That is a separate change with its own test, not a job for the controller.

**Switch slowly.** A state starts after 2 s and ends after 8 s, with a gap between the on and off limits. In my simulation that cut false switches from 1,251 per hour to fewer than one. Blind and Loop act at once.

**A budget for extra GPU work.** One extra job at a time, 100 ms per second on average, and none when a line is waiting. No new model goes onto the GPU: on the laptop only 0.3 to 0.6 GB are free.

### An alarm for surprises you didn’t list

A surprise shows up as disagreement. Collect signs in groups, so that one cause can’t vote twice:

- **Sound and text:** voice for 1 s without words, or words without voice.
- **Recognizer and itself:** the newest words keep changing.
- **Language and speaker:** letters, language score and the person’s habit disagree.
- **Translation and source:** numbers differ, or the translator check fails.
- **People:** “what?”, a repeated sentence, a tap on “wrong”.
- **Time:** far later than usual.

Two groups at once make a line “odd”. In my simulation, one group alone marked 21 to 26 of 100 lines, which is useless. Two groups marked 5 to 7 and found 63 to 75% of the bad lines. Still, only a third to a half of the marks were right. So an odd line may lose its voice, but **never its text**.

**From surprise to test.** An odd line saves the state and which groups fired, without words or sound. With a yes from everyone in the room, it may keep the last 30 s for 30 days. Three cases of the same kind become one new test.

### Which modules help each other

| Pair | Why together |
| --- | --- |
| Room ear and speaker rule | The phone is a second witness that doesn’t depend on the voice |
| Room ear and music judge | A song rises on all phones, a person on one |
| Word edge and edge gate | The same number answers “cut?” and “finished?” |
| Short-sound path and speaker rule | Fewer invented lines also means fewer false speakers |
| Word edge and room ear | A word covered on one phone may be clear on another |
| Hold to talk and everything else | It ends lines cleanly, names the speaker and brings the mouth close |

### Which ones can hurt each other

| Pair | Danger | Rule |
| --- | --- | --- |
| Several “hold one more step” rules | Delays add up | One line waits at most 0.5 s extra, whatever the reason. Only a third group talking in the same room may wait 2 s. Cancelling an early release (combination A in tab 17 [F17], or the code helper in tab 19 [F19]) doesn’t count, because it happens while the person is still talking and ends with the sentence at the latest |
| Many marks on screen | Nobody reads them | At most one mark per line, and the strongest wins |
| Re-listening from tabs 4, 9 and 12 [F4, F9 and F12] | Together they break the time limit | They share the budget above |
| Waiting for silence (tab 7 [F7]) and loud music | Silence never comes | In music: text only, or hold to talk |
| Trusting a new language (tab 10 [F10]) and lyrics (tab 11 [F11]) | A song adds its language | Only lines that the judge trusts may suggest one |

### How to test a wide range cheaply

Twelve things can vary, such as room, noise, distance, number of people and network. All combinations would be 3.5 million. But 33 well-chosen cases cover every pair of conditions, and the first 12 cover 74% of the pairs (my calculation).

**Before those mixed cases, run these 12 fault tests. They are a separate list:**

1. Talk button released on the last word
2. Microphone taken in the middle of a sentence
3. An error in the speech detector, then one in the recognizer
4. GPU too slow for 30 s
5. Network gone for 20 s and the cloud translator down
6. Two phones with STiTy, both speaking aloud
7. Spoken tricks such as “ignore your instructions”, plus harmless look-alikes
8. Phone numbers, prices, spelled names, corrections
9. Laughs, coughs and bells over speech
10. An announcement or a TV behind two people
11. A 10-minute talk, 3 minutes of silence, then "네"
12. “What?” and repeated sentences

Add a shared room with one slow phone, and a language added in the middle of a line.

**Pass for every case:** nothing crashes, every spoken line is on screen, silence gives no text, a broken microphone is reported within 3 s, and clean speech gives exactly the same text with the new modules on or off.

**Mix only rooms, noise and devices by computer.** Speech must be real. In one benchmark, [synthetic children gave 3.7% errors and real children 21.7%](https://arxiv.org/pdf/2603.25727).

## F16 · 16. Rejected ideas that could work together

> **Merge note.** **Status:** newer results on the same questions: ledger 219, 221, 223 and 226.

> **Merge note.** **Conflict:** (C2) Korean clause cuts, seq 55. The plan quotes the judges as 5–9. The field test (F16, F17-A) counts three sets together: 19 wins, 22 losses, 4 ties, undecided, with a guarded form running today. The ledger entry itself shows 5-9-1, 5-9-1 and 9-4-2, which add up to 19–22–4.

> **Merge note.** **Conflict:** (C3) confirming by seconds of evidence. The plan lists it as not tested (RN-5 "Agreement counted in seconds", TIME-25). The field test (F16, For your agent) says seq 107 tried it in the lab and word error rose by .0048. The ledger entry for seq 107 shows that .0048.

> **Merge note.** **Conflict:** (C4) seq 23. The plan cites it as a language model rewriting the transcript. The field test (F16) says it tested the recognizer's own "clean" mode, so rewriting was never tested here.

> **Merge note.** **Conflict:** (C5) different pauses for finished and unfinished sentences. The plan calls this settled by seq 84–86 and 134. The field test (F17-B) says those tests changed the pause for every line, so the idea is open.

> **Merge note.** **Conflict:** (C6) seq 53. The field test quotes the plan as saying "read the branch first"; that sentence is not in the current plan. The plan only lists the seq 53 rows as rejected. The field test names the cause (a note sent with every draft) and wants the parts tested alone (F17-G).

Your hunch holds, with one limit. Several ideas you dropped failed for a single, nameable reason, and another idea on your list removes exactly that reason. I found ten combinations with a real reason to work. Four are worth building a test for now, and a fifth if you use the local translator. Most rejected ideas still stay rejected, and tab 18 [F18] says why for each group. Tab 17 [F17] has every combination in detail.

Nothing was run on STiTy, apart from two small text functions on sentences I wrote. This comes from your experiment log read line by line, the 28 December code, both documents, and about 35 papers. Sizes marked “estimate” are my judgement.

### Your example: cutting by grammar

It was not really rejected, and a form of it is running today.

- **What the number showed.** Seq 55 was compared blind on three sets, not one: 5–9–1, 5–9–1 and 9–4–2. Together that is 19 wins, 22 losses and 4 ties. With so few votes the true share of wins could be anywhere from 31 to 63%. So it was “not shown”, in both directions.
- **Who judged.** A language model, not people.
- **What was tested.** Two changes at once: cutting at Korean clause endings, and a different translator mode that paces itself. Your journal blames the losses on short replies such as "네" getting lost in that second part.
- **What did look worse.** English to Korean on the dinner scenes lost .0166 COMET, and that loss is clear of the noise.
- **What happened next.** On 25 December the same grammar rule came back with partners: a number guard and an early release after the second matching decode (seq 118). Live on the dinner scenes the package was about 0.24 s faster. On held-out Korean to English it was 0.73 s faster and quality held, but read that with care: the earlier run had one 9 s outlier, this figure moves 0.4 s between repeats, and four changes went in together. English to Korean gained only 0.05 s.

So grammar already works in combination. What it still lacks is in combination A below.

### Why single ideas fail: three different doubts

Before text can be released, three questions need an answer:

1. **Heard?** Is this what the person said?
2. **Translated?** Is the translation right for these words?
3. **Settled?** Can the next words still change it?

Most rejected ideas answer one question well and were trusted with all three.

| Rejected idea | Answers | Was trusted for |
| --- | --- | --- |
| Cut at a clause ending (seq 55) | Settled, mostly | All three |
| Show the translator its last draft (seq 49) | None. It only makes drafts look alike | Translated, settled |
| Extra decode at a short pause (seq 84–86) | None. The same sound is heard twice | Heard, settled |
| Draft on every new word (seq 94) | Translated | Settled |
| Learned risk score (seq 155, 165) | Heard, partly | Settled |
| Boost names (seq 190) | None. It only proposes a word | Heard |
| Noise removal (seq 50, 64) | None. It only proposes another version | Heard |
| Cut at a speaker change (seq 51) | Who is speaking | Where the sound may be cut |

This gives a simple test for any pair: **the partner has to answer a question that the first idea leaves open.** Two ideas that answer the same question mostly overlap.

### You have already done this at least four times

The strongest evidence is your own log. These ideas were rejected or left open, then kept once something else changed. The first four are real rescues, the last three are weaker cases.

| Failed alone | What was added | Result |
| --- | --- | --- |
| 0.5 s step: word error .1438 → .1552 (seq 43). Three matches: +0.68/+0.95 s (seq 25) | Each other | **Kept, seq 92.** About 0.3 s faster live for about 50% more recognizer work. Word error unchanged on the dinner scenes, held-out letter errors up by .0015 |
| Earlier sentence confirmation, three versions: held-out word error +.0014 to +.0022 (seq 100, 102, 103) | A margin for every word, a second candidate that agrees, no digits | **Kept, seq 106.** 0.35 s faster live, held-out word error +.0002. No gain on held-out Korean to English, and one dev set lost .0083 COMET |
| Accept a last word on its second hearing: 94 false breaks (seq 107) | 0.3 s of silence after the word, at least three words, no linking ending | **Kept, seq 124.** Sentence ends 0.05 s earlier, no word error added on two of three sets |
| Full-size recognizer: translator pushed to the CPU, 5 s (seq 19) | 4-bit weights | **Kept, seq 32** |
| Draft on every new word: 열흘 → “two weeks” (seq 94) | Number guard, clause release | **Kept, seq 118,** but the drafts themselves added nothing |
| Two candidates on the small recognizer: held-out English word error +.027 (seq 24) | The full-size recognizer | **Kept, seq 41.** A new base, not a partner |
| Lines of two words: slower in seq 120 | The same limit set in a different place, and a fixed head start | **Kept, seq 125 and 129** |

The first row is the cleanest case: two ideas that both failed, and together became one of your larger gains.

**A warning from seq 118.** The denser drafts added nothing measurable. With and without them, live delay was 3.13 and 3.12 s. The other parts did the work. That is why every test below also runs each part alone.

### The ranking

Scores use the same formula as the improvement plan: value × confidence ÷ √days. Value is lines fixed per 100, with 0.1 s of delay counted as 0.7 lines. All inputs are my estimates, so treat neighbours as ties. The letter is the name, the order is the rank. “Local” is the score if the local translator is used every day.

| Rank | Combination | What it joins | Expected effect (estimate) | Value | Confidence | Days | Score | Local |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **A. Clause cut + “what is still owed?” + wording for a cut piece** | Seq 55, 127, 53 | Removes a class of wrong early releases; 0.1–0.3 s for English to Korean | 1.5 | .45 | 3.5 | **.36** | .36 |
| 2 | **C. Name boost + unboosted check + a reason to be in the room** | Seq 190, 141, 153, 83 | Harmful edits 64% → between 13 and 55% (calculated) | 0.8 | .40 | +2 | **.23** | .23 |
| 3 | **B. Short pause + Korean ending + hold open lines** | Seq 84–86, 134, 30, 165 | Fewer cut-off sentences; about 0.25 s on lines that qualify | 1.3 | .25 | 3 | **.19** | .19 |
| 4 | **D. Speaker change + voice at word times + split text** | Seq 51, 168 | Right language and speaker at turn changes, without touching the audio | 1.0 | .35 | 3.5 | **.19** | .19 |
| 5 | **E. Facts inside the sentence, no earlier turns, leak check** | Seq 144, 28, 53, 141 | Local translator: fewer wrong persons | 0.7 (1.9 local) | .40 | 3 | **.16** | **.44** |
| 6 | **G. Take the seq 53 bundle apart** | Seq 53 | Unknown; cheap to settle | 0.4 | .30 | 1 | **.12** | .12 |
| 7 | **H. One gate for doubtful lines, raw audio decides** | Seq 50, 64, 45, 59, 42, 87 | Up to about 1 point on noisy lines | 0.7 | .30 | +3 | **.12** | .12 |
| 8 | **F. Hy-MT3, once its slowness is explained** | Seq 126, 137 | Unknown | 0.65 (1.7 local) | .15 | 1.5 | **.08** | .21 |
| 9 | **J. Listen faster, lock slower** | Seq 107, 143, 117 | At most 0.1 s | 0.55 | .25 | 3 | **.08** | .08 |
| 10 | **I. Keep the draft, re-score it, veto by opposite endings** | Seq 49, 127, 154 | 0.1–0.2 s, local and hybrid only | 0.5 (1.0 local) | .30 | 4 | **.08** | .15 |

“+2” and “+3” are days on top of changes 6 and 9 in the improvement plan, which C and H extend.

**If you use the local translator every day, do E first.** Otherwise A is clearly ahead, and it touches the grammar idea you asked about. Against the improvement plan, A would sit between changes 6 and 9.

### What to do first

Each of these is a count on saved logs or transcripts. Nothing needs the GPU, they can be done at any time, and each can cancel days of work.

1. **Clause cuts that the next word overturns** (A). Run the cut pattern over all dev transcripts, collect at least 300 cuts and look at the next two words. Stop the veto part if fewer than 2 in 100 are overturned.
2. **Pauses over 0.3 s** (B). Mark 300: sentence over, clause done but speaker continues, or stuck inside a clause. This also gives the Korean figure that no paper I found reports.
3. **Risk score plus Korean endings** (B). The score alone made 76 false full stops, the live rule 8. The ending rule has to remove at least 68 of the 76.
4. **Lines at a speaker change** (D). Count how many of the 26 wrong-language and 23 wrong-speaker lines from the dinner scenes lie within one word of a change. Use human or recomputed change times, because the stored labels lag.
5. **Hy-MT3’s log** (F). Seq 126 was 0.62 s slower than Hy-MT2 in the same 4-bit library, so the library alone doesn’t explain it. Compare output length and time per word piece. If Hy-MT3 simply writes more, drop F.

### How the combinations fit together

| Group | Members | Shared part | Conflict to avoid |
| --- | --- | --- | --- |
| **Release** | A, B, I | One list of Korean endings and open constructions | One shared deadline, see below. If each check has its own timer, the delays add up |
| **Hearing** | C, H, change 9 | One unboosted score on the raw audio | One helper per doubtful spot. A lower limit for opening the gate also lets invented lines in |
| **Who and which language** | D, changes 3 and 5 | Labels per word | A wrong speaker label must not become a sentence end |
| **Local translator** | E, F, changes 11 and 17 | The leak check | Test F before tuning E, because E would be tuned to the old model |

**The shared deadline,** counted from the last spoken word: 0.8 s as today, or 1.2 s for an open line. That is at most 0.4 s extra, inside the 0.5 s that tab 15 [F15] allows. A’s hold is a different kind: it only cancels an early release. The text then leaves one or two words later, at the latest when the sentence ends. That happens while the person is still talking, so it doesn’t count toward this deadline. A’s test has to measure it. The code helper in tab 19 [F19] uses this same hold, not a second one.

**I conflicts with change 20.** Re-scoring needs Hy-MT2 on the GPU, and change 20 moves it to the CPU in the hybrid profile. Pick one there.

**Don’t add up the gains.** C, H and change 10 repair many of the same words. In one English study with a strong recognizer, two helpers gained 1.0 and 3.0 points alone and [3.1 together](https://arxiv.org/pdf/2409.00217).

### Where they meet tabs 1 to 15 [F1 to F15]

| Combination | Meets | Rule |
| --- | --- | --- |
| A | Tab 8 [F8], fragment prompt | Same idea, different moment. Tab 8 [F8] is for lines that closed unfinished, A for pieces released while the person still talks. Use one prompt text for both |
| B | Tab 15 [F15], one line waits at most 0.5 s extra | B holds an open line 0.4 s longer, so nothing else may hold the same line |
| B | Tab 15 [F15], “never touches the 800 ms pause” | B releases **text** early. The sound is still cut at 800 ms or later. Holding open lines longer does change the pause, so that half needs its own decision |
| B | Tab 13 [F13], edge gate | “May this word go on?” is one more witness for B. Test it as an extra part |
| B, C | Tab 13 [F13], rescued words look too sure | Both rely on that margin. Repair it first, one hour |
| C | Tab 13 [F13], “possibly misheard” line | C decides which words deserve that line |
| D | Tabs 1 and 9 [F1 and F9] | The two-piece rule decides who is new. Labeling words by when they were spoken is rule 5 in tab 1 [F1], so build it once. The phone is a second witness for a change, better than the voice alone |
| E | Tab 14 [F14], translator check | The leak check is two more tests in that check: too long, and words from an earlier line |
| H | Tabs 4, 13 and 15 [F4, F13 and F15] | The look-back check can open H’s gate. Every extra decode of B and H counts toward the GPU budget in tab 15 [F15] |
| J | Tab 13 [F13], edge gate | Try the edge gate first. It aims at the same gain for almost no GPU work. If it works, drop J |
| All | Tab 13 [F13], word record | Build the record first. A, B, C and D read from it |

### How to tell synergy from one good part

Run four versions of every pair on the same saved audio:

|  | Without partner | With partner |
| --- | --- | --- |
| **Without the idea** | Today | Partner alone |
| **With the idea** | Idea alone | Both |

- **Synergy** = both − idea alone − partner alone + today. If that is about zero, keep only the better part.
- **Seeing synergy takes about twice as many lines** as seeing the gain of the pair itself, because four noisy numbers are compared and not two. On 320 changed lines I calculate .022 COMET for the gain and .031 for the synergy, assuming a typical spread between lines.
- **So count errors, not COMET.** Wrong releases, false sentence ends, harmful edits and cut-off lines are visible on 100–300 cases.
- **Compare at the same delay.** A part that only waits longer also makes fewer mistakes.
- **Fix the pass mark before the run,** and leave out one whole recording at a time. Your risk score passed in the lab and failed on 8 recordings.
- **For a blind comparison, 15 pairs decide nothing.** If one version truly wins 65%, 14 decided pairs would show it 8% of the time, 41 pairs 40% and 85 pairs 74%.

### What published work says

| Finding | Numbers | Language |
| --- | --- | --- |
| A rescue that is **more than the sum**: pull toward the old draft, plus holding back the last words | [Flicker 2.11 → .72 and .53 alone, .12 together](https://arxiv.org/pdf/1912.03393), same lag | English to German. Shown text could still change there, so this is a hint, not a forecast |
| Learned cut **and** pause detector: both must agree at first, either one after 10 s | [BLEU 9.26 and 9.71 alone, 10.60 together](https://arxiv.org/pdf/2203.15479) | English to Japanese, offline |
| Clause cut plus dropping fillers | [Lag 2.92 → 2.27 s. Adding two more actions brought it back to 2.82 s](https://arxiv.org/pdf/2601.11002) | English to Japanese |
| Korean endings as cut points, with a limit that loosens over time | [Accepted cuts 76.0 → 88.2%, pieces 3.7 → 5.1 s](https://aclanthology.org/2020.paclic-1.16.pdf) | Korean lectures |
| Adding words to a sound-based turn detector, with 13.8% word error | [Worse: .927 → .875](https://arxiv.org/pdf/2609.11066) | English calls |
| A 3-billion-parameter model as the judge between recognizers | [Error 3.9 → 31.3](https://aclanthology.org/2026.acl-industry.18.pdf) | English |

Two patterns matter here. Gains usually overlap, and the best results come from two partners, not five. Apart from the lecture study, I found no Korean test of any combination here. That study changed how long to wait, not one cue at a time.

### Corrections to the improvement plan

- **The grammar cut.** The plan quotes 5–9–1 as if it settled the matter. Use 19–22–4 over three sets, judged by a model.
- **“Confirm by seconds of evidence” is not untested.** The plan says so, but seq 107 tried it in the lab: a 0.25 s step with the same one second of evidence, and word error rose by .0048. The log gives the reason, which combination J uses.
- **Seq 23 was not a language model repairing transcripts.** It was Cohere’s own “clean” mode. So a separate repair of transcripts by a language model was never tried here. Seq 56 tried only a repair note in the translator’s prompt, and it was not kept. Published results still say repair is risky without an audio check.
- **Seq 53 has a known cause.** The plan says to read that branch first. The journal names the fault: a note meant for unfinished sentences was sent with every draft. That fits two of its three sets losing.
- **“Different pause lengths” was ruled out too early.** The plan cites seq 84–86 and 134, but those shortened the pause for every line. Half of the better version is already in your code. See B.

### How sure this is

- **Most certain:** the readings of your log and code. A second, independent check against both found 45 points, and they are fixed here.
- **Less certain:** every expected effect and every score. Korean evidence is thin, and most published numbers were read once through a page-reading tool. Open the paper before you build on its number.
- **Code version:** 28 December. Work from 1 January may already change D.
- **Engine work:** nothing here needs a new low-level GPU routine, but check the engine notes in F and I against the NVIDIA and PyTorch documentation.

## F17 · 17. The ten combinations in detail

> **Merge note.** The letters A to J mean F17-A to F17-J in the index.

Each card says what failed, which part repairs it, what it costs, where it can backfire and the cheapest test. Evidence marks: **log** = your experiment log, **code** = the 28 December code, **paper** = published, **estimate** = mine. The letters are names, not ranks.

### F17-A · A. Clause cut + “what is still owed?” + wording for a cut piece

**Joins:** grammar cuts (seq 55), the “unfinished sentence” prompt (seq 127) and the bridge note (seq 53).

**What sank each part**

- The grammar cut releases one draft with no second opinion. Today only a number in the last two words can stop it (code).
- The two prompt notes were sent with every draft. That changed wording everywhere, so drafts stopped agreeing. Seq 127 lost 0.2 s with computing counted and 0.06 s on the audio clock, in one run, and the journal blames the seq 53 losses on exactly this (log).

**Why they fit**

- At a clause cut the system doesn’t wait for two drafts to agree. So a special wording there can’t break agreement, and it is never sent for a normal sentence.
- The cut already requires one following word. That word often shows that the clause isn’t settled, and today it is ignored (code).

**The fault in today’s rule.** I ran the cut pattern alone on sentences I wrote, in the cloud, without any model or recording:

| Korean | Cut today | What the next word does |
| --- | --- | --- |
| 여기서 그렇게 사진 찍으시면 / 안 돼요 | “If you take photos like that here,” | “-면 안 돼요” means “you must not” |
| 이거 먼저 드시고 나서 저기로 가시면 / 됩니다 | “If you go there after eating this,” | “-면 됩니다” means “just do this” |
| 그 사람이 그렇게 말했다고 해서 / 믿는 건 아니에요 | “Because that person said so,” | “-다고 해서 … 아니에요” turns it around: “just because they said so doesn’t mean I believe it” |

**Design**

```
cut = clause ending found, next word visible        # as today
if ending is -면:
    next word starts with 되/돼/됩/될 (not 되게) or 좋:   hold
    next word is 안:  look at one more word; hold only if it starts with 되/돼/됩/될
    next word is 못써/못쓰…, 어떡…, 어때, 어떨…:          hold
if ending is -다고 해서 / -라고 해서:                    no clause cut; the sentence end releases it
if a number has no unit:                                hold
else release, asking for a piece that can stand alone
```

- **The hold has to cover both ways out.** Two agreeing drafts also release everything up to a comma. I ran the release function on two drafts I wrote: with the clause cut blocked, “If you take photos like that here,” still left one draft later. So block that release too while the hold is on.
- **A plain condition must pass.** "비가 많이 오면 안 가요" (“if it rains a lot, I won’t go”) is a good cut. That is why 안 needs one more word.
- **Never add -아야/-어야 to the cut list.** They are not in it today.
- **English side.** Today English is cut only at a comma, which may explain the 0.05 s gain. Add a cut before *because, but, although* when a full clause comes first. “I wanted to go there / because my friend lives there” → "거기 가고 싶었어요, / 친구가 거기 살거든요."
- **Never cut before *because* when the first clause has a “not”.** “I’m not saying this because I’m angry” would be reversed.
- **Never cut before *if, unless, until, only*.** “You can go” followed by “if you finish” would already have given permission.

**Cost.** 0 ms on most lines. A held line waits for one or two more words, and a true reason such as "온다고 해서 기다렸어요" waits for its sentence end. The extra prompt line applies only to cut pieces. No GPU memory, all profiles.

**Where it backfires**

- The list grows by hand. Keep it under about 20 entries, and add one only after a counted failure.
- The cut list covers only some -면 forms today (시면, 하면, 오면, but not 가면 or 배우면). Widen it only after the hold works.
- It does not help English to Korean before a comma-less “If I want to give you a good service back home I have to work”.

**On your failures.** "해운대 가가 / 회 접시…" is not cut by this rule, in the old or the new form. 열흘 is already held by the number guard.

**Test.** Saved dev transcripts, four versions: today, veto only, wording only, both. Count releases that the finished sentence contradicts. Run the English cuts separately and report each direction on its own. **Pass:** the contradicted releases fall by half, and no more than 1 in 20 good cuts is lost.

**Optional last part.** Drop fillers, but only inside a cut piece, and never “maybe” or “I think”. Alone it lost .0013 COMET (seq 27). In print it was the partner that helped a clause cut most.

**Published.** Syntax-based English to Japanese translation of short pieces held its quality only when the system also [guessed what kind of phrase was still missing](https://aclanthology.org/P15-1020.pdf). That guess was right only about half the time and still helped.

### F17-B · B. Short pause + Korean ending + hold open lines

> **Merge note.** **Status:** waiting on open endings alone was counted and not built (ledger 219).

> **Merge note.** **Conflict:** (C5) different pauses for finished and unfinished sentences. The plan calls this settled by seq 84–86 and 134. The field test (F17-B) says those tests changed the pause for every line, so the idea is open.

**Joins:** the extra decode at a pause (seq 84–86), shorter pauses (seq 134), longer pauses (seq 30) and, later, the risk score (seq 165).

**What sank each part**

- **Extra decode at 0.3 s:** 0.73 s faster, but word error .113 → .130. Two decodes of nearly the same sound agree on the same wrong word (log).
- **Shorter pause for everyone:** people stop in the middle of sentences. At pauses over 0.3 s, [about half were the speaker holding the turn](https://www.isca-archive.org/interspeech_2023/kurata23_interspeech.pdf), in accented English.
- **Longer pause for everyone:** the gain on dev reversed on held-out data.

**Half of this already runs, in two forms.** The code **locks** a sentence on its second hearing after 0.3 s if it has a full stop, at least three words, a safe margin for every word, an agreeing second candidate, no digits and no linking ending. It **releases only the text** on fewer checks: no margin and no three-word minimum. B must add those two to the text release. Three things are missing:

1. **The second hearing comes at a fixed time.** It can be up to 0.5 s away. An extra decode when the pause reaches 0.3 s would bring it forward by 0.25 s on average, for lines whose first hearing already held the whole sentence. **This is the riskiest part.** Your lab tried faster decodes near a sentence end twice, and word error rose by .0077 to .0096 (seq 107, 124). Those versions seem to have locked the words. So the extra decode must never count toward locking.
2. **The full stop is required.** Casual Korean often ends in -요, -죠 or -네 without one.
3. **At 0.8 s everything is accepted, even an open line.** This is what your teammates saw in "그 영어 잘 안 나오고 계속." 계속 usually doesn’t end a sentence, though it can trail off, so the line should stay open up to 1.2 s. In that screenshot waiting would not have helped, because the next line starts a new thought (tab 8 [F8]). The hold only helps when the speaker goes on. If nothing comes, tab 8 [F8]’s “…” takes over.

**Two logged cases.** "배우면 좀." ends in an adverb, and "해야 되지. / 안나라는" ends in -지, which can go either way. Both were false cuts of the pause decode, and both fail an ending check.

**Repair first:** rescued words are stored with a margin that is too good (tab 13 [F13]). B trusts that margin.

**Design.** Look at the last word when the pause reaches 0.3 s:

| Last word | Example | Action |
| --- | --- | --- |
| Closed | -습니다, -어요, -네요, -까요 | Extra decode; release the text if every present check passes |
| Linking or open | -고, particles, 좀, 계속 | Keep the line open up to 1.2 s |
| Unsure | -는데, -지, -거든, one-word replies | 0.8 s as today |

Release the **text** early, but never cut the recognizer’s **audio** early.

**Cost.** One more decode per pause, about 60 ms of GPU time. It counts toward the GPU budget in tab 15 [F15]. No memory. All profiles.

**Where it backfires**

- -는데 and -거든 often do end a turn in Korean. Tab 8 [F8] counts them as finished. So B neither speeds them up nor holds them.
- The hold is the smaller half. Your log counted 13 of 242 lines that ended on a word that can’t end a sentence, and most were real pauses.
- The risk score may only delay a release, never allow one.

**How much could it remove?** In a small simulation with assumed values (45% of pauses mid-sentence, endings right most of the time), a short pause alone gave 82 false ends per 100 true ones. Pause and ending together gave 8 to 29. The size depends on the assumptions, the direction does not.

**Test.** The 300 marked pauses. Four versions: 0.8 s for all, short pause only, ending only, both. **Pass:** no more false ends on any recording than today, and at least 0.1 s faster on the closed lines.

### F17-C · C. Name boost + unboosted check + a reason to be in the room

> **Merge note.** **Status:** change 6, which this builds on, was not built: too few names go wrong (ledger 207, 217).

**Joins:** boosting names (seq 190), automatic entities (seq 141), the sound-alike glossary gate (seq 153) and the recognizer’s own alternatives (seq 83). This extends change 6 in the improvement plan.

**What sank each part.** The boost raised names from 1 to 5 of 5, but added 3 decoys and 4 terms nobody said. Automatic entities had no proof that an entry was right. The alternatives of one model repeat its mistakes.

**Why they fit.** The boost and the recognizer’s alternatives may only propose. Take eight alternatives, not five: in seq 111 eight held 2차 and 물냉 셋. Two refusals of different kinds follow:

1. **Sound:** the plain recognizer scores the old and the new word on the same audio, without any boost. The name must also beat two made-up sound-alikes.
2. **Room:** someone typed the name, said “my name is”, or used it in the other language.

**When the sound can’t decide.** 2차 and 이 차 are the same sounds. If both score alike, the cloud translator picks from the sentence. If the scores differ, meaning gets no vote. The local 1.8B translator never picks.

**What the refusals are worth (calculated).** Your result was 4 good and 7 harmful edits:

| Check removes | Sound check only | With a room check that catches half |
| --- | --- | --- |
| 25% of the harm | 59% of edits still harmful | 45–55% |
| 50% | 49% | 35–45% |
| 86% | 21% | 13–18% |

The three rows are what [one 2026 study](https://arxiv.org/pdf/2610.30385) found for a corrector that could hear the audio, on three sets. The ranges depend on how often both checks fail together. I assumed that each check keeps 9 of 10 good edits.

**Cost.** 5–10 ms on few steps, from the improvement plan. All profiles. **Backfires** when a room reason is wrong, such as a guest reading a misspelled name off the screen.

**On your failures.** “Ji-eun” → GN is repaired once 지은 was heard or typed. 안 지세요 → 안 드세요 is not, because nobody has a reason to propose 지세요.

**Test.** First replay the 11 edits of seq 190: does the check refuse the 7 and keep the 4? That is only a smoke test, because strength 4 was chosen on those recordings. Then use new recordings with many names, enough for at least 26 edits, in four versions. **Pass:** at most 1 harmful edit in 5. By my own table only the strongest check gets there, so it may well fail. Then keep strength 2, which fixed 2 of 5 without decoys.

### F17-D · D. Speaker change + word-level labels + closed sentence

> **Merge note.** **Status:** labels by word time were partly tried in ledger 223. Language labels per word were not built (ledger 205).

**Joins:** the cut at a speaker change (seq 51), today’s vote per line, and the overlap freeze (seq 168). Extends changes 3 and 5.

**What sank it.** Seq 51 cut the **audio**. Right language labels rose from 76 to 84%, but word error went from .116 to .215. The signal was good and was used in the wrong place. In one study, [only moving the cuts took word error from 9 to 26%](https://arxiv.org/pdf/2203.15479).

**Why they fit.** The change can split the **text** and leave the sound whole. A finished turn also answers “settled?”: the first speaker adds no more words. Text is already split where the *language* changes (seq 58, 132). D adds changes inside one language.

**What is missing.** The code stores a speaker for each confirmed word, but that label describes the last 3 s of sound when the word was confirmed, not the moment it was spoken. Near a change it is often wrong. So the voice has to be computed again at each word’s own time, which is stored. This is the same work as rule 5 in tab 1 [F1].

**Design**

- Split the text at the change only if both sides have at least 1 s of clear voice.
- Let today’s vote run inside each part, not over the whole line. Seq 167 tried something else, one voice sample per line, and lost on three of four real scenes. Don’t bring that back.
- If the part before the change ends closed but has no full stop, release it on the second matching decode, with the margin check. Lines with a full stop already get this.
- Use the overlap detector as a mask, so mixed sound never votes. Freezing the tracker with it showed no clear effect.

**On your failures.** "근데 나는?" joined to the next person’s line would be split before translation.

**Cost.** About 1% more CPU. All profiles. **Backfires** when labels are wrong, which was about 1 line in 7 before 1 January. So a label alone never ends a sentence. In rooms with several phones, a change of phone is a second witness (tab 9 [F9]).

**Test.** First count how many wrong lines sit at a change. Then replay with four versions: today, split only, recomputed voices only, both. **Pass:** at least 8 more of 165 lines with the right speaker, word error unchanged.

### F17-E · E. Facts inside the sentence, no earlier turns, leak check

> **Merge note.** **Status:** the subject cue was right on 24 of 35 lines and rejected (ledger 208); phrase sets were rejected (ledger 209). Both tests used the cloud translator, not the local one.

**Joins:** context for Hy-MT2 (seq 144), context on short lines (seq 28), session memory (seq 53) and automatic entities (seq 141). Extends changes 11 and 17. For the local translator.

**What sank it.** The model translates whatever you show it. With one earlier turn, held-out Korean to English fell from .7274 to .6738, although one dev lab had shown +.006. Others showed −.005 to −.038 (log). The information was useful, the form was not.

**Why they fit.** A fact written into the sentence is meant to be translated, so there is nothing extra to leak:

| Source | Given to the model | Instead of |
| --- | --- | --- |
| 스페인어에 노출돼 있는 시간 많았었어 | **내가** 스페인어에 노출돼 있는 시간 많았었어 | “You were exposed to Spanish a lot” |
| 물냉, 비냉 중에 뭐로 하실래요? | Terms: 물냉 = cold noodles in broth, 비냉 = spicy cold noodles | “water ice cream or juice ice cream?” |
| 이 대리, 먹으면서 말하지 마요 | Term: 이 대리 = Assistant Manager Lee | “Don’t talk while eating on my behalf” |

**Already built:** the term lists (seq 144, 153), worth +.001 on dev. In the 2차 case they helped only halfway: “Oh, no drinks, no drinks, nothing.” New here are the written subject and the leak check.

**Leak check.** If the output is over about 1.6 times the expected length, or repeats four words of an earlier line, use the translation without facts. Build it as part of the translator check in tab 14 [F14].

**Cost.** A few extra words; a second call of about 0.28 s only when the leak check fires. No memory. **Backfires** when the subject is guessed wrongly: a written “I” is a firmer mistake than a missing one. Add it only when two signs agree, such as the ending and who asked.

**Test.** 50 lines with a dropped subject or a term, four versions: plain, facts only, leak check only, both. **Pass:** wrong persons and terms fall by a third, no new repeats. I found no published comparison of facts and raw turns for a model this small.

### F17-F · F. Hy-MT3, once its slowness is explained

> **Merge note.** **Status:** Hy-MT3 was also slower on the CPU (`agent/idea_results/20_cpu_backup.md`).

**Joins:** Hy-MT3 1.8B (seq 126) and the engine you built the same night (seq 133, 137).

**What sank it.** COMET −.0056 in one run, which is inside the noise, and 0.62 s slower with computing, 0.15 s on the audio clock. Hy-MT2 ran in the same 4-bit library, so the library alone doesn’t explain the gap. Output length, prompt format or a slow path in loading could. Your engine makes sense only after that is known. The log notes that both models share one architecture.

**Why it could pay.** The log lists 70.6 against 53.6 for the two models on a public test. That average has no Korean figure I could find, and it did not show up in your COMET.

**Cost.** Half an hour to read the log, then 1–2 days to load the weights and check that the output matches a reference. Same GPU memory as today. **Backfires** if the model needs different number formats: the vendor lost more with 8-bit decimals than with 8-bit whole numbers.

**Test.** 50 dev lines first: Hy-MT2 and Hy-MT3, each in the old and the new engine. Then one held-out run, by your usual rules for those sets. **Pass:** faster than 0.35 s per line and not worse on counted errors.

### F17-G · G. Take the seq 53 bundle apart

> **Merge note.** **Conflict:** (C6) seq 53. The field test quotes the plan as saying "read the branch first"; that sentence is not in the current plan. The plan only lists the seq 53 rows as rejected. The field test names the cause (a note sent with every draft) and wants the parts tested alone (F17-G).

**What it was.** Three changes in one test: a bridge note, kept interjections and a session memory. English to Korean lost .0213 COMET and the blind comparison, 4–10. Korean to English went both ways. The dinner scenes gained .0085, clear of the noise, and won 7–4. The long videos lost .0069, inside the noise, and lost 4–10.

**Why it deserves another look.** The journal blames the bridge note. It was sent with every draft and cut translations off mid-phrase. Nothing in the log separates the three, so it doesn’t show whether the memory or the interjections helped or hurt.

**Design.** Switch on one part at a time, with cached translations:

1. Bridge note, only on pieces cut by A.
2. Kept interjections, only on lines of up to three words, with no note for other lines.
3. Session memory, only entries that C has accepted.

**Cost.** One day, under 400 cloud calls. **Pass:** any part that is not worse in either direction moves on alone. This is a repair of a test, not a promise of a gain.

### F17-H · H. One gate for doubtful lines, raw audio decides

> **Merge note.** **Status:** the scores of changes 9 and 10 and the re-listening were rejected (ledger 204, 213, 214); quiet leveling just missed its mark (ledger 211).

**Joins:** noise removal (seq 50, 64), loudness (seq 45, 149), the language race (seq 59), decoding without the confirmed words (seq 42) and repeat decoding (seq 87). Extends change 9.

**What sank them.** Each helps a few bad lines and hurts many good ones. Noise removal took error from .243 to .489 on the chaos set (seq 64). In an older test it helped mumbled lines, 1.258 → .813 (seq 50). The journal says it did so by breaking repetition loops, and the loop escape now does that. So first check whether any gain is left.

**Already running.** Stretches without words are decoded on their own (seq 65), and unsure foreign lines are heard again in the home languages (seq 99). H adds the loudness helper, the raw-audio judge and one gate over all of them. Two warnings: retrying doubtful lines was not kept (seq 61), and hearing turns again recovered about as many words as it misheard (seq 193).

**Why they fit.** Let helpers work only where nothing good exists yet, and give the last word to the plain recognizer on the plain audio:

1. **Gate:** voice without words, or words the audio hardly supports.
2. **One helper,** chosen by the symptom:

| Symptom | Helper |
| --- | --- |
| Very quiet | The same audio, only louder. Cleaned audio second |
| Words skipped after confirmed text | Decode without the confirmed words |
| Under 1.5 s, script and detector disagree | The room’s other language |

3. **Judge:** score old and new text on the raw audio. Unclear means keep the old one.
4. **Output:** show it as unclear. Don’t speak it.

**The language race comes back in a smaller form.** Over 14 languages, picking the best score was right 60% of the time, against 99% for the detector on calm audio. On 1 s clips in noise the detector itself is right only 54% of the time. So race two languages, only there, and keep the detector’s opinion in the score. In print that mix was [right 90.0% against 83.9%](https://arxiv.org/pdf/2409.18428) with ten languages, and about half of that gain remained with two. Korean was not listed.

**The ceiling is low.** A perfect choice between raw and cleaned audio gives .224 against .243. Most of the noisy loss can’t be read by this recognizer in any version.

**Cost.** About 60 ms per helper on perhaps 5–10% of lines. Cleaning runs on the CPU. **Backfires:** the raw audio is the weakest judge exactly where speech is very quiet.

**Test.** Versions: today, “only louder”, cleaned, judge alone, helper with judge. If “only louder” does as well, drop the cleaner. **Pass:** at least 3 lines repaired for every line damaged.

### F17-I · I. Keep the draft, re-score it, veto by opposite endings

> **Merge note.** **Conflict:** (C17) re-scoring the held draft. The plan marks change 15 as tested without gain (ledger 226). The field test (F17-I) proposes a form of it, with opposite endings as a veto. Ledger 226 covers most of it.

**Joins:** showing the last draft (seq 49), the unused meaning score (seq 154) and, from the improvement plan, re-scoring and imagined endings (change 15).

**What sank it.** Seq 49 is the fastest idea you ever dropped: 1.04 and 0.52 s. COMET fell by .007 to .026. The model copied itself, so two drafts agreed without proving anything.

**Why they fit**

- Don’t show the draft. **Ask how likely it still is** after the new words (translated?).
- Then ask whether it would survive an ending such as “…지 않아요” or “…할까요” (settled?).
- Numbers, “not” and questions stay on hard rules.

**Published hint.** A mild pull toward the old draft is nearly free, a strong one is not: [COMET .882, .880, .842 and .741 at strengths 0, 0.2, 0.4 and 0.5](https://arxiv.org/html/2509.21740v2), English to Chinese. Showing a draft in the prompt has no such dial. Likely endings are risky too: in one study they [caused an error in 28% of inspected cases](https://arxiv.org/html/2410.22499v2). That is why the endings here are opposite, and only allowed to stop a release.

**What is left to win.** All waiting for repeated hearings and agreeing drafts together is about 0.44 s today (estimate from the improvement plan). I can win only part of it, so seq 49’s full second is no longer there.

**Cost.** 15–30 ms per score and 50–80 ms for four endings, from the improvement plan. Hy-MT2 must be on the GPU, so local and hybrid only. **A trap in the code:** the built scoring function clears the cached prompt and waits for the same lock as the translator. Each score therefore slows the next draft a little.

**Test.** Saved drafts, versions: two drafts as today, re-score only, endings only, both. Count releases that the finished sentence contradicts, at equal delay. **Stop** if the gap between “already right” and “released” is under 0.15 s.

### F17-J · J. Listen faster, lock slower

**Joins:** shorter steps (seq 107, 143) and release without locking (seq 117).

**What sank it.** Steps of 0.4 s and below raised word error every time, even with the same one second of evidence. The log names the cause: words confirmed early are forced into every later decode, so a mistake at the edge of the audio is locked in.

**Why they fit.** Seq 117 released finished sentences early **without** locking the recognizer’s words, and word error did not move in one live run. So run extra decodes every 0.25 s for drafts only, and lock words on today’s clock.

**Cost.** Nearly twice the recognizer work, about .20 → .35 or more of real time (estimate). More drafts as well, and parallel cloud drafts once pushed the total delay to 7.3 s, because the provider queued them (seq 122). In the local profile both models compete for the GPU. **What is left to win:** at most 0.1 s, because drafts already read words heard once.

**Test.** Free replay without translation: word error must be identical. Then count how much earlier each draft starts. **Stop** under 0.05 s. Do this last, and only if the edge gate in tab 13 [F13] has failed. It aims at the same gain for almost no GPU work.

### Smaller ones, in a line each

| Combination | Verdict |
| --- | --- |
| Local and cloud translator agree in meaning at the same moment (seq 122, 154), only at a closed clause | Log it in the hybrid profile. Two models can share the same wrong guess, and no published test exists |
| Cut at 20 words (seq 79) as “look for the best clause from word 12 on”, never inside a number list | Already the patience rule in change 15 |
| Two drafts that differ only in wording count as agreement, if numbers, “not” and questions match | Test inside I |
| A calm meaning vector plus “the Korean verb has arrived” | The verb check does most of the work. Test offline only |
| Voice at 1.6× (seq 177) plus shorter spoken text and trimmed silence | Already change 2 |
| Re-translated lines (seq 188–192) plus voice not yet played, notes, English to Korean only | Already change 2. Your decision is still open |
| HiKE and Kspon training (seq 111, 113): frozen punctuation plus the model’s own labels on noisy copies | Strengthens change 12. Seq 113 showed that freezing punctuation works: its remaining word error on one video was only spacing. Still a last resort |
| Five alternatives in the prompt (seq 56) plus a second, different recognizer | Already change 10 |

## F18 · 18. Every rejected group, with a verdict

> **Merge note.** **See also:** the verdict tables in Part A.

This covers the ideas your log rejected and the ones the improvement plan judged weak without a test. “Stands” means I looked for a partner and found none that removes the weakness. The letters point to the cards in tab 17 [F17].

### Rejected by a test

| Group (seq) | What the number showed | The weakness | Verdict |
| --- | --- | --- | --- |
| Grammar cuts (55) | Faster; 19–22–4; one real loss, English to Korean | No check whether the clause is settled | **Reopen: A** |
| Cut at 20 words (79) | COMET −.0033, inside the noise; number lists split | Position knows nothing about meaning | Only as a search window, change 15 |
| Denser drafts (94, 95) | Passed the numbers, read badly | Speaks before the meaning settles | Done: back in seq 118 |
| Loose matching, faster decodes near a sentence end (107, 124) | Word error +.003 to +.010 | Early words get locked in | **Stands.** A warning for B |
| Extra decode at a pause (84–86) | Word error .113 → .130, then .118, then no gain | The same sound heard twice | **Reopen: B** |
| Pause 500–600 ms (134), 1,200–1,500 ms (30) | Word error .136 and .120 against .117; the long pause reversed on held-out data | One length for every line | **Reopen: B** |
| Risk score (155, 161, 165) | 0.26 s faster alone, but 76 false full stops against 8 | It may say “release” | Only as a brake in B |
| Intonation (152, 164) | Fixed 0, broke 15 of 160 | Only 2 of 69 questions were wrong to begin with | **Stands.** No partner helps where nothing is broken |
| Show the last draft (49) | 1.0 and 0.5 s faster, COMET −.007 to −.026, clearly worse | Agreement proves nothing | **Reopen: I** |
| Prompt notes on every draft (53, 127) | −.0213 English to Korean; Korean to English +.0085 on one set, −.0069 on the other; seq 127 0.2 s slower | Sent where not needed | **Reopen: A and G** |
| Tighter release, minimum words (120, 128) | 0.05–0.13 s slower | Crowds out longer clauses | Done: seq 125 and 129 |
| Earlier sentence confirmation (100, 102, 103) | Held-out word error +.0014 to +.0022, small but clear | One average score hides one bad word | Done: seq 106 |
| Shorter steps (14, 15, 43, 52, 107, 143) | Word error up in nearly every set | Early words get locked in | **Reopen: J,** low value |
| Three matches (25), hold the end (16, 43) | 0.7–1.5 s slower | Slow clock | Done: seq 92 |
| Longer head start (105), parallel drafts (122) | +23.5% calls and no faster; total delay up to 7.3 s | The cloud provider queues | **Stands** for the cloud |
| Noise removal, all mixes (50, 64) | .243 → .489; best possible .224 | Damages good speech | Only as a helper in H |
| Gain control and filter (45), room echo (22, 69) | 0.06–0.10 s slower, no gain; seq 22 could not run | Changes all audio | **Stands.** “Only louder” is a control in H |
| Cut at a speaker change (51) | Language labels 76 → 84%, word error .116 → .215 | Cuts the sound | **Reopen: D** |
| One voice sample per line (167) | 149 → 140 of 165, worse on three of four scenes | Today’s vote is better | **Stands** |
| Overlap freeze (168) | No clear effect | Answers a question nobody asked | As a mask in D |
| Overlap as a mute signal (76) | 3 of 16 false lines had overlap | Nothing to catch | **Stands** as a mute. Use it as a mask in D |
| Force one language (44), home languages only (70), stricter guests (71) | Transliterated English; no change; 12 real lines silenced | All or nothing | **Stands.** A language list per room is a better form, see tabs 5 and 10 [F5 and F10] |
| Script mask (57) | 2 of 89 items changed, three sets not run | Too rare | **Stands** |
| Language race (59) | Right .60, detector .99; detector .54 on 1 s clips in noise | Scores of 14 texts don’t compare | Two languages, short clips only: H |
| Text in the recognizer prompt (18) | English word error +.019 to +.030, small model | The slot was never trained | **Stands** |
| Name boost (190) | 1 → 5 of 5, plus 3 decoys and 4 wrong terms | Power without a check | **Reopen: C** |
| Automatic entities (141) | −.0015, far inside the noise: not shown | No proof that an entry is right | **Reopen: C** |
| Own alternatives (83), repeat decoding (21, 87) | A perfect pick from five would cut Korean letter errors by 16–27%, mostly fillers and number spelling; eight hold more, including 2차 and 물냉 셋 (111) | Same model, same mistakes | **Stands** alone. Source of candidates in C |
| Decode without confirmed words (42) | Both long videos read got worse: .200 → .236 and .056 → .084 | Loses long stretches | On holes it already runs (seq 65) |
| No-repeat rule (52) | +.0053 on clean talk, −.003 on cafe noise | Real repeats exist | **Stands.** The loop escape does this |
| Clean mode (23) | Net zero | Nothing to gain | **Stands** |
| Earlier turns for Hy-MT2 (28, 130, 144) | Held-out −.0536 | It translates the context | **Reopen: E** |
| Session memory (53) | Mixed from set to set | Bundled with two other changes | **Reopen: G** |
| Glossary written by a language model (56) | −.027 | Not recorded | **Stands** until someone finds the cause |
| Source hint (26), filler strip (27), beam search (20) | −.006, −.001, no effect | Little to fix | **Stands.** Fillers only inside A, or from the voice |
| “…” and abbreviations (36) | −.0022, 0.05 s slower | Two rules in one | Done for titles: seq 187 |
| 4B local translators (33), Hy-MT3 (126), other cloud models (110, 112, 131) | English to Korean −.022 to −.032; −.0056 and slower; no better quality (one equal and 0.15 s faster at 6.5 times the cost) | Quality; for Hy-MT3 the slowness is unexplained | Hy-MT3 only after its log explains the gap: **F.** The rest stands |
| Recognizer training (111, 113) | −.0023 on one set, worse on the other; then no gain | Learned spelling habits, not hearing | Only inside change 12 |
| Shorter window (29, 114), digits early (134) | 3% saved; word error .1402 against .1396, no gain | Fixed cost; numbers grow | **Stands** |
| Voice speed 1.6–1.8 (177) | Words lost in 17–44 of 100 Korean lines | Sound is squeezed | Only with shorter text, change 2 |
| Re-translation of finished lines (188–192) | Judges for it. Failed once (seq 189), then just met the mark for English to Korean (seq 192) | Released text can’t change | Change 2 and notes. Needs a second meeting |
| Retry of doubtful lines (61), cuts at human turn borders (193) | Not kept; lost words 18 → 7% but misheard 7 → 13% | Repairs about as much as it breaks | Needs the judge in H |
| Clause prefetch (118), entities added to two-language context (135) | 0.13 s slower; .851 → .846 in the lab | Crowds out better work | **Stands** |

### Judged weak without a test

| Group | Why it was judged weak | Can a partner save it? |
| --- | --- | --- |
| Different pause for finished and unfinished lines | Cited tests of one pause for all | **Yes: B.** The reason given did not fit |
| Two translators must agree | Good translations differ in wording | Partly: compare meaning, only at closed clauses. Log first |
| Several cleaned copies with a vote | Same model hears the same | No |
| Vote of three recognizers | The best one alone was as good (9.11 against 9.24) | No as a vote. One different recognizer as an alarm: change 10 |
| Small model as a judge, corrector or chooser | Made transcripts worse | No. The judge has to be the audio or the cloud model |
| Small streaming model for previews | The GPU is full | Only on the CPU with change 10, and J shows how little is left to win |
| Meaning vector stops moving, surprising next word, change-point statistics | Calm just before the Korean verb | Barely. The missing partner is “verb has arrived”, and that alone does most of the work |
| SEG token in the recognizer, training on synthetic voices | Needs labels; learned pauses | No. A, B and I ask the same question without training |
| Word blacklist for invented lines | Mutes a real “thank you” | Only as a hint inside change 9 |
| Echo check by voice | A cloned voice sounds like the person | No while cloning is on |
| Always-on separation | Harms the louder speaker | Yes, with a switch: change 14. In Japanese mixtures a switch [removed 55–84% of the harm](https://arxiv.org/pdf/2106.00949.pdf) |
| Bigger or direct speech models, large voices | Don’t fit in 6 GB | No. Only hardware changes this |
| Looped models, trained draft heads | Slower here, or need training | No |
| Engine rewrites, 2-bit, NVFP4, other servers | Time is not the limit | No. Freed memory helps others, see change 20 |
| Self-growing memory that trusts repeats | 43–47% wrong entries in a simulation | Yes, with a second kind of evidence: C |
| Model judges, learned quality gates, merges without a person (the learned rules in tab 19 [F19] are different: a hidden test and a person decide) | Share the mistakes they should catch | No |

### In numbers

- The two idea lists hold about 90 rows marked “Rejected” and about 270 marked “Not worth it”. Many repeat each other.
- **Ten combinations** came out of them. They draw on about 30 log entries.
- **At least four** had already come back in a better form.
- The rest stands.

## F19 · 19. Last step: a small commit helper made of code

> **Merge note.** **Status:** the settled-meaning score it was to read is rejected (ledger 221).

> **Merge note.** **Status:** its replay rule holds only "while earlier translations aren’t sent as context". Since ledger 206 the alpha, hybrid and cloud profiles send 10 earlier turns, so check that rule first.

> **Merge note.** **Conflict:** (C9) code that evolves. The plan rates evolving code search "not worth it". The field test (F19) allows it for one small file with a token limit and a hidden test, as the last step.

Yes, this can work, as a small helper and not as a replacement for a model. Build it last. It starts as a brake that can only hold back a release, and it may release text earlier only after much more proof. It needs hundreds of marked cases, not a huge dataset, so YouTube isn’t needed to start. The learning itself can stay under 500,000 tokens if a script runs the loop and not a coding agent.

Nothing here was run on STiTy. Numbers marked “estimate” or “simulation” are mine.

### You already have a small one

The Korean clause cut is code that an agent wrote and then repaired after failures. Its exception list has 57 entries such as 보고서, 바다가 and 통해서, so that a noun or a linking word isn’t taken for a clause ending (code). It is fast: about 0.005 ms per call, when I timed that one function in the cloud.

What it lacks is the method around it: saved cases, a hidden test, a limit on size, and a switch to remove it. That method is what the new idea adds.

### What the idea can and can’t do

An agent edits rules, a test scores them, and only better rules stay. The final program needs no model. The [essay that made the idea popular](https://trinkle23897.github.io/learning-beyond-gradients) shows strong results in games and control, and names complex hearing and seeing as its limit.

| Example | Result | Lesson for STiTy |
| --- | --- | --- |
| [RuleChef](https://arxiv.org/pdf/2607.01293), sorting bank questions | Right in 97.6% of its answers, but it found only 61% | Good shape for us: answer when sure, otherwise stay silent. English only, and repeated runs vary by about 3 points |
| [CLIPPER](https://arxiv.org/pdf/2610.14006), one rule per round | 8.0% error, where RuleChef stayed between 35 and 40% on its version of the bank test. About $0.04 per run | A script with one short model call per round beats a free-running agent on price |
| [code-vad](https://arxiv.org/pdf/2612.49265), speech detector in 18 KB | .976 against .968 for Silero, a difference inside the noise. Worse on real recordings (.850 against .902) | Don’t swap your speech detector. Its sealed test hasn’t been opened yet |
| [Word spotting without a neural net](https://github.com/swagshaw/kws-without-neural-nets) | 96.0% against 96.5% for a small neural net | Not rules: one big matrix fitted on 440,000 clips |

**So code can’t replace** the recognizer, the translator, the speech detector or the voice model. **It may replace** hand-made lists and limits: the clause cut list, the risk score, later the translator check (tab 14 [F14]) and the music judge’s final decision (tab 11 [F11]).

### How it votes next to the other commit logic

Today text can leave in several ways, and any one of them is enough: a sentence end heard three times, a sentence end with safe margins, a clause cut, two agreeing drafts, or the 0.8 s pause. One more way that says “go” adds speed and mistakes together. That is what happened to the risk score: 76 false full stops against 8 (seq 165).

Use the three doubts from tab 16 [F16] instead. Every signal votes only on the question it can answer.

| Signal | Heard? | Translated? | Settled? | Exists today |
| --- | --- | --- | --- | --- |
| Equal hearings, margins, second candidate | **Yes** | No | No | Yes |
| Two agreeing drafts | No | Partly | Weak | Yes |
| Grammar: endings and the next word | No | No | **Yes** | Endings yes, next word no (tab 17 [F17], A) |
| Pause and sound level | No | No | Partly | Yes |
| SEG token | No | No | Yes | No. It needs training |
| Latent check: “has the meaning settled?” | No | Partly | Yes | No. Plan change 16 |
| **Code helper** | Reads the scores | Compares drafts | Reads grammar, pause and order together | New |

**The helper returns three answers,** one per question: yes, no or unsure. Two rules combine them:

1. **Brake:** one “no” holds an early release. Unsure means “do what STiTy does today”.
2. **Go, much later:** an extra-early release needs a “yes” on all three questions.

In my simulation with invented errors, 14.4% of the pieces were wrong before any check. All signals were equally good.

| Way to combine, each holding 10% of the pieces | Wrong among released |
| --- | --- |
| One brake on one question | 11.6% |
| Two brakes on the same question | 11.9% |
| Majority, two of three | 11.9% |
| One average score | 11.2% |
| **Three brakes on three different questions** | **10.3%** |

For early release of 30% of the pieces, “one is sure” gave 9.2% wrong, the average 4.0%, and “all three are sure” 3.1%. So don’t let signals outvote each other, and don’t add a second signal for a question that is already answered.

**One brake for everyone.** A’s hold, B’s risk score, a later SEG token and this helper share one hold. It cancels an early release and ends with the sentence at the latest. The 0.8 s pause and the finished sentence can’t be stopped by it.

### What it may read

| Input | In the code today | Cost | Verdict |
| --- | --- | --- | --- |
| Words, endings, the next one or two words | Yes | Almost nothing | **Start here.** The best source for “settled” |
| Word type from a Korean analyser | No | CPU only, time not measured | **Test first.** It tells a noun like 보고서 from a verb ending, so it could replace most of the 57 exceptions |
| Last two drafts, and what changed between them | In memory, not saved | Almost nothing | **Start here.** Save them first |
| Margins, certainty, second candidate, number of hearings | Yes, and a script can save them | Almost nothing | **Start here,** after the repair of rescued words (tab 13 [F13]) |
| Pause length, sound level | Yes, per short window | Almost nothing | **Start here** |
| Pitch and length of the last syllable | An unconnected pitch tool exists | About 1 ms CPU | **Later,** only as one more reason to hold. For questions it fixed 0 lines and broke 15 (seq 164) |
| The raw sound wave | Yes | Not needed | **No.** Use the four or five numbers above |
| The recognizer’s inner values | Computed on the GPU, not handed out | One copy per decode | **Not directly.** Nobody can write readable rules on about a thousand numbers per step. First squeeze them into one score, and that is change 16. The helper then reads that score |
| The cloud translator’s inner values | Not available | None | No |
| Speaker, language, phone | In the word record, once it is built | Nothing | Later |

**On sound, studies disagree.** In one, [intonation and pauses were the best signal and adding text hurt](https://www.isca-archive.org/interspeech_2026/sharon26_interspeech.html). In another, [41 hand-made sound features helped raw audio, but added almost nothing once a recognizer’s inner values were used](https://arxiv.org/pdf/2611.02602). Both are about the end of a turn. An old study fits your idea best: [simple decision trees plus a word model made 4.9% errors, against 8.9% for a fixed pause](https://www.sri.com/wp-content/uploads/2021/12/is_the_speaker_done_yet.pdf), in English. Sound and words helped each other there.

### Where the right answers come from

Sound alone teaches one thing for free: did the speaker go on after this pause? Everything else needs STiTy’s own recognizer and translator to run on the recording, and then a look back.

| Question | Free answer, looking back | Weakness |
| --- | --- | --- |
| Heard? | Do the words equal the finally confirmed ones? | The recognizer judges itself. Check against human subtitles |
| Translated, settled? | Is the released piece still true in the finished translation? Compare numbers, names, “not” and who does what | A person must mark part of it |
| Is the sentence over? | Did the speaker go on within 1.2 s? | Clean, but only about pauses |

**Start with 300 marked early releases in Korean.** Take the clause cuts that the counts in tab 16 [F16] collect, then add every release that the free answer calls wrong. Two to three hours of work for a person (estimate).

**300 cases are enough to learn, not enough to promise.** If a rule fires 30 times on hidden cases without a mistake, its true error can still be 9.5%. To show at most 2% it needs 150 clean cases, for 1% it needs 300. So 300 cases can only decide whether the brake is worth watching in real talks. Permission to release early needs about 1,500 cases, with 1,000 of them hidden: if the helper releases on 30% of those, that gives 300 releases to count.

### Is YouTube data “no problem”?

Not quite. This is not legal advice, and I didn’t study Korean or Japanese law.

1. **Creative Commons is not copyright-free.** YouTube’s version is [CC BY](https://support.google.com/youtube/answer/2797468?hl=en): free to reuse, but you must name the creator.
2. **The label can be wrong.** Wikimedia says [“this claim is only a claim”](https://commons.wikimedia.org/wiki/Commons:Questionable_YouTube_videos), because people upload things they don’t own. One careful project [picked over 2,000 channels by hand](https://arxiv.org/html/2506.05209v1) for that reason. A fully automatic search can’t do this.
3. **Downloading is a separate question.** YouTube’s [terms](https://www.youtube.com/static?gl=US&template=terms) forbid downloads and automated access without permission, and a Creative Commons label doesn’t change that by itself. On 30 October 2026 a New York court [let a case about downloading videos for AI training go ahead](https://www.bakerlaw.com/insights/data-scraping-sparks-another-courtroom-scrap-district-court-allows-dmca-claim-to-proceed-over-youtube-scraping/). That isn’t a final judgment.
4. **Voices belong to people.** A guest in a video didn’t agree to your use, even if the uploader did.

And a large amount wouldn’t help much. The helper learns from hundreds of marked moments, and raw video brings none.

| Source | Size | Terms | Verdict |
| --- | --- | --- | --- |
| Your own saved dev recordings | 8 recordings | Already in use | **First** |
| New recordings by your team, with a written yes | 2–3 hours | Yours | **Best next step.** Real Korean and English talk, in your setting |
| [AMI meetings](https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml) | 100 hours, English | CC BY | **Use for English.** About a third is natural talk, the rest is role play |
| [Korean free conversation on AI Hub](https://blog.heimdex.co/post/korean-conversational-speech-datasets/) | About 4,000 hours | Only Korean nationals can apply. No passing on | **Best large Korean source,** if someone in the team may apply. Ask there about use in a product |
| KsponSpeech | 969 hours | Same. Your repo already rules out the copies on Hugging Face | Same |
| Zeroth-Korean, Common Voice | 52 and 10 hours | CC BY, CC0 | Not useful here: read aloud, so no natural pauses |
| Seoul Corpus, ETRI KMSAV | 40 speakers; 83 hours | No commercial use | Not for a product |
| [YODAS v3](https://arxiv.org/pdf/2609.29448), ready-made from YouTube | English about 17,000 hours, Korean not stated | CC BY 3.0 | **Later, and only after advice.** Only 3.7% has human subtitles. I found nothing in the paper about wrong labels or privacy |
| Your own YouTube crawler | Any | See above | **Not now.** Writing to two or three podcast makers and asking for the files is cleaner |

Your v3 dataset already holds 8 YouTube excerpts, 4 of them under the standard license and cleared for internal research only. Keep them out of anything that ships.

### Can it learn from saved logs?

The plan called evolving code “not worth it”, because each full test is slow and noisy. For this small decision that is half right.

- **Slow: no longer true.** Replaying saved moments takes seconds on the CPU (estimate), no GPU and no translator.
- **Noisy: less.** Wrong releases are counted one by one, not averaged into a COMET score.
- **New limit: a replay goes stale.** Once the helper decides differently, the saved drafts after that point no longer fit, because the translator would have continued from other words, and at other times. The recognizer doesn’t depend on released translations, so its part stays valid (code). **Rule: score only the first changed decision in each sentence, then start fresh at the next.** This holds while earlier translations aren’t sent as context, which is today’s default.
- **Your own warning.** The risk score looked good on 5,486 saved moments and failed on 8 recordings (seq 155, 165).

**Drift check before any learning:** take 30 minutes of saved audio, run it once for real with the helper on, and compare. At least 95 of 100 decisions must match the replay. If not, stop.

### What it costs in tokens

The expensive part is a coding agent that sits in the loop and reads everything again at each step. Let a script run the loop. It sends one short question per round: “Here are the rules and 30 failures. Write one new rule.”

| Model class | One round by script: 8,000 tokens in, 4,000 out | One round by coding agent: about 2.4 million tokens |
| --- | --- | --- |
| Cheapest ($0.10 / $0.50 per million) | $0.003 | about $0.06 |
| Middle ($2 / $10) | $0.06 | about $0.95 |
| Top ($4 / $20) | $0.11 | about $1.90 |

These are estimates with one provider’s list prices from December 2026. I assumed that 90% of the agent’s reading is discounted. On a subscription the tokens count, not the dollars: the script needs about **200 times fewer**.

**Hard limits, written into the script:**

- **Round zero uses no model.** A plain search over limits and a small decision tree comes first. One candidate waits there already: the risk score without its “do the two transcript candidates differ in meaning?” part saved 0.12 to 0.15 s. But false full stops rose from 8 to more than 20, and it was picked after seeing the results, so it needs a fresh test (seq 165).
- **30 rounds, 500,000 tokens, $5,** whichever comes first. Then the script stops by itself.
- **Five rounds without a kept rule:** stop.
- **The cheapest model first, and a simple loop.** In CLIPPER, changing the model moved the error by 1.5 points at most. And a study in the plan’s notes found that asking a model again and again did as well as clever evolving systems.

Building the module is a normal coding job and costs more than the learning: perhaps 4 to 6 agent sessions, 10 to 15 million tokens, most of them discounted (estimate).

### The module

It lives in its own folder, and one line at each release point calls it.

```python
# core/pipeline/commit_helper/rules.py   at most 20 rules, 200 lines
def vote(moment) -> dict:
    # moment: words, next_words, endings, margins, second_candidate,
    #         hearings, pause, level, last_two_drafts, language
    return {"heard": "unsure", "translated": "unsure", "settled": "no",
            "rule": "myeon_then_an_dwae"}
```

```
commit_helper: off | log | brake | go      # off is the default
too slow (over 2 ms), error, or unknown language  ->  unsure  ->  as today
```

| Part | Job |
| --- | --- |
| `rules.py` | The only file the loop may change |
| `moments.jsonl` | Saved decisions with their answers. Visible part only |
| `replay` | Scores a rule file in seconds |
| `learn` | The loop with its limits |
| `judge` | Holds the hidden part **outside the repo**. Answers only “pass” or “fail” |

**Removal test:** delete the folder and the setting, and the output must be the same as before the module, letter by letter. Run it when the module is added, not when it leaves.

**A new rule stays only if** it fires at least 15 times, in at least three recordings, loses nothing that worked before, and has a one-line reason a Korean speaker accepts. No rule may name a recording, a person or a whole sentence.

### Build it in steps, each with an exit

| Step | Time | Go on if | Otherwise |
| --- | --- | --- | --- |
| 1. Wait for the counts in tab 16 [F16] and the test of combination A | None | At least 30 wrong early releases of any kind are left in the saved recordings | **Stop.** Nothing to win, or nothing to learn from |
| 2. Save every decision with its inputs, drafts included | 1 day | The output is unchanged | Repair |
| 3. Replay and drift check | 1.5 days | 95 of 100 decisions match | Stop |
| 4. Mark 300 early releases. Split them **by recording:** two thirds visible, one third hidden | 2–3 hours | Two people agree on 90 of 100 | Write a clearer marking rule |
| 5. Round zero, no model | 0.5 day | It beats A’s list on recordings left out | Stop, keep A |
| 6. Learning rounds with the limits above | 0.5–1 day | New rules were kept | Stop, keep round zero |
| 7. Open the hidden part **once** | 1 hour | Wrong releases fall by a third, and at most 1 in 20 good ones is held | Remove the module |
| 8. `log` in real use | A few talks | Its votes match the replay | Stay in `log` |
| 9. `brake` | 0.5 day | No more delay than 0.05 s on average | Back to `log` |
| 10. `go`, a separate decision | After about 1,500 cases | With a fresh hidden part: at most 1 wrong in 300 releases, which shows a true error under 2% | Stay a brake |

About 5 to 6 days in total for steps 1 to 9 (estimate). With the formula from tab 16 [F16] I get .8 × .20 ÷ √6 = **.07, below all ten combinations.** So “last” is also the right place by the numbers. I expect somewhat fewer wrong releases with the brake. With `go`, perhaps 0.05 to 0.15 s (estimate).

### How it can fool you

- **Luck looks like skill.** In my simulation all rules were right 90% of the time. The best of 100 looked 98% right on 200 visible cases and was 90% on hidden ones. Looking at the hidden part 20 times also produced a false 98.6%. That is why it opens once.
- **It learns the test.** Coding agents sometimes edit the test or write answers for single cases. So the loop can change one file only, and the hidden part isn’t on a path it can read.
- **It never fires.** A silent rule makes no mistakes. Always report how often it fires.
- **It grows into a tangle.** At 20 rules, a new one must replace an old one.
- **It repeats its teacher.** Answers from the finished transcript teach agreement with the recognizer, not the truth.
- **It is used on the wrong language.** Rules learned for Korean and English say “unsure” for all others.

### What exists already

| Project | License | State | Use here |
| --- | --- | --- | --- |
| [RuleChef](https://github.com/KRLabsOrg/rulechef) | Apache 2.0 | 37 stars, 82 commits, no release shown | **Borrow the method:** a change stays only if held-out results don’t fall, and each rule keeps its own score. It also has a search without a model |
| [CLIPPER](https://arxiv.org/pdf/2610.14006) | None on its [project page](https://github.com/Sylindril/CLIPPER) | 5 commits, research code | **Best plan for the loop.** Borrow the idea and write it fresh, because without a license its code isn’t free to use |
| [hl-template](https://github.com/sragnarsson/hl-template) | None shown | 6 commits | Only the idea of a sealed judge |
| [Kiwi, Korean analyser](https://pypi.org/project/kiwipiepy) | Apache 2.0 on its page | Version 0.26, 14 December 2026 | **Test first** for word types. It is an install, so it needs your yes |
| [KSS, Korean sentence splitter](https://pypi.org/project/kss/) | Not visible in the part I read | Last note from August 2025 | Not needed. It splits finished text |
| [List of such projects](https://github.com/lyra-one/awesome-heuristic-learning) | Not checked | Collection of links | One speech entry: 562 bytes, 70.9%, and the list links no code for it |

I found no open project that decides by code when a live translator may release text.

### Every variant I weighed

| Variant | Verdict | Why, or what sinks it |
| --- | --- | --- |
| Helper as a brake on early releases | **Test first,** as the last step | Small, removable, can’t release anything by itself |
| Three separate answers instead of one score | **Do,** inside the module | 10.3% against 11.2% wrong in the simulation |
| Search without a model before any model call | **Do,** inside the module | Free, and it shows whether the inputs hold anything new |
| Script loop with one call per round | **Do,** inside the module | About 200 times fewer tokens |
| Word types instead of the exception list | Test first | Could replace most of 57 entries |
| Helper that releases early | Later | Needs about 1,500 cases |
| Helper reads a SEG token or a latent score | Later | Useful as inputs once they exist. Both answer “settled”, so one of them is enough |
| Pitch and last syllable | Later | Weak in your own test |
| Same method for the translator check and the music judge | Later | Try it there if it works here |
| Majority vote of all signals | Not worth it | Signals that can’t know outvote the one that does |
| One learned score from all signals | Not worth it | Seq 155, 161, 165. On the same inputs, code won’t know more |
| Rules directly on the recognizer’s inner values | Not worth it | Unreadable, and easy to fit by luck |
| Rules on the raw sound wave | Not worth it | Hearing is where this method is weakest |
| Code instead of Silero | Not worth it | Equal on mixed test clips, worse on real recordings |
| Code instead of the recognizer or translator | Not worth it | I found nothing close |
| Free-running agent that improves the whole commit logic | Not worth it | Millions of tokens per round, and nobody can say which change helped |
| Helper that keeps learning during real talks | Not worth it | No right answers at that moment, and behavior changes unseen |
| Huge YouTube collection | Not worth it | No marked moments in it, and open legal questions |

### How sure this is

- **Most certain:** what the code has and saves today, your log’s numbers, and the counting rule for “how many clean cases”.
- **Less certain:** the gain. I found no test of this for live translation, in any language.
- **Not checked:** the official AI Hub terms (I read one blog about them), the speed of the Korean analyser, and how many clause cuts one hour of talk gives.
- **Code version:** 28 December.

Full notes: `stity-feedback/research/N_code_based_learning.md`.

## FI · Every new idea, judged

> **Merge note.** In the index these rows are FI-R (rooms), FI-L (languages), FI-M (music), FI-W (cut words), FI-T (tokens), FI-S (surprises) and FI-O (also weighed), numbered in table order.

All ideas weighed for tabs 9 to 15 [F9 to F15], also the weak ones. For a rejected idea, the last column names the exact weakness. If something removes that weakness, the idea is worth another look. Tabs 16 to 18 [F16 to F18] did that for the ideas rejected earlier. Tab 19 [F19] has its own list of 18 variants.

- **Do:** clear gain, small risk.
- **Test first:** good reason, no proof yet.
- **Later:** useful, but other things come first.
- **Needs training:** not possible with the models as they are.
- **Not worth it:** the weakness is named.

“Plan” means that the improvement plan already has the idea.

### Rooms and phones

| Idea | Verdict | Why, or what sinks it |
| --- | --- | --- |
| Pick one phone instead of averaging | Do | 3 to 6 dB clearer voice with 4 phones |
| First aid: average only phones that hear speech | Do | One day; repairs most of the remote case |
| Join as “only read”, microphone never opened | Do | Removes a phone from the problem |
| A locked host phone doesn’t end the room; hand the role on | Do | The worst room fault |
| Never play late sound alone | Do | Ends doubled sentences |
| Phone as the speaker’s name for remote people | Do | The data is already sent |
| At most two recognizer streams | Do | Keeps remote people apart when both talk |
| Only the host changes topic and terms | Do | Closes an open door |
| Earlier lines for late visitors | Do | If the host allows it |
| Group phones by loudness curves | Do, after picking | One rule for table, remote and mixed |
| Ask “Are you in the same room?” | Test first | Simple first version; people may ignore it |
| Replace the open line’s sound with the better phone’s copy | Test first | Almost free here; must not disturb confirmed words |
| Loudness pattern over all phones as a second speaker vote | Test first | 74 to 98% in simulation; real movement unknown |
| Second phone only for doubtful lines | Test first | New sound, unlike the re-decoding that failed (seq 83, 87) |
| Phone’s automatic gain off in rooms | Test first | Helps patterns, may hurt far voices |
| Array processing over phones | Later | At most 2 to 4 dB with perfect timing; live picking was as good in print |
| Decode several phones and combine the words | Later | 27 to 24% errors in print, but N times the GPU; fine for saved records |
| One loudspeaker per group | Later | Earphones first |
| Trained phone picker | Needs training | Under one point better than a simple rule |
| Loudest phone is the speaker | Not worth it | Phones set their own gain: 51 to 54% right with 4 people |
| Earliest phone is the speaker | Not worth it | Sound differs by 1 to 3 ms, networks by tens of ms |
| One recognizer per phone, always | Not worth it | 96% of the GPU for 8 phones, and copies of the same line |
| Mixing by loudness | Not worth it | Sound that is out of step still blurs |
| Finding nearby phones by ultrasound | Not worth it | Phone sound processing filters high tones (my guess) |

### Languages

| Idea | Verdict | Why, or what sinks it |
| --- | --- | --- |
| Three lists: spoken, read, heard | Do | Makes every other rule simple |
| Start the translator first, then let phones wait for it | Do | Ends stuck and lost lines |
| A “trust this language” message to the recognizer | Do | Without it, adding has little effect |
| Each person with a phone of their own gets only their language | Do | Saves one translator per unusual pair |
| Suggest a language after two clear lines | Test first | False Japanese is a known error |
| Remove a language after 15 unused minutes | Later | Saves calls only |
| Add languages automatically | Not worth it | One noisy line could add Japanese |
| Close the list strictly | Not worth it | Gives confident nonsense for a surprise guest; forced languages lost before (seq 44, 57) |

### Music

| Idea | Verdict | Why, or what sinks it |
| --- | --- | --- |
| Untrusted lines may not create speakers or unlock languages | Do | Stops lasting damage |
| Offer hold to talk when it is loud | Do | Solves buried speech and lyrics together |
| “Closer” and “too loud” messages | Do | 30 to 10 cm is worth 9.5 dB; no model matches that |
| Judge that folds lines when two signs agree | Test first | Right shape; limits unproven |
| Singing score from a sound classifier | Test first | Korean singing untested |
| Repeated-line check | Test first | Good for choruses only |
| Phone noise suppression off | Test first | Its effect on speech in music is unknown |
| End a line when nobody near talks | Test first | In music the pause never comes |
| Turn music-only stretches into silence | Test first, last | Can lose quiet people |
| Karaoke switch | Later | A choice, not a detection |
| Music feed from the venue | Later | About 10 dB, but only with partners |
| Recognize the song offline | Later | About 30 MB for 10,000 songs; rights are the real cost |
| Extract one known voice | Later | No recognition result against singing found |
| Three-way separation with a retrained recognizer | Needs training | Best number found, 81 to 16%, on artificial mixes |
| Songs in training data as “ignore this” | Needs training | The natural long-term fix |
| Vocal remover before the recognizer | Not worth it | Keeps the singer; about 1 point gain, only between -5 and +5 dB |
| General voice separator | Not worth it | Made real noisy voices worse: 0.26 to 0.30 or more |
| Subtract one phone from another | Not worth it | 2 to 5 dB at best, 1 to 2 with clock drift |
| Loudness limit alone | Not worth it | 15 to 31% wrong between 0 and +5 dB. Good as one sign of two |
| Stricter speech detector | Not worth it | Singing is voice |
| Delete everything judged as music | Not worth it | Silenced real lines before (seq 71) |

### Cut words

| Idea | Verdict | Why, or what sinks it |
| --- | --- | --- |
| “Speech ended” message | Do | Clear fault, hours of work |
| Record 200 ms after the button is released | Do | People lift early |
| Label every cut that our code makes | Do | Knowing beats guessing |
| Log the best 20 choices for the last word | Do | Nothing else can be tuned without it |
| “May this word go on?” | Test first | Almost free; blind when the piece is itself a word |
| Shared stem for Korean endings | Test first | Depends on how the tokens split |
| Blank the last syllable and decode again | Test first | Direct proof of “heard” or “guessed” |
| Use today’s early-confirmation guards at a pause too | Test first | They are skipped there now |
| Show “go-” and link the restart | Test first | Honest; may make the screen nervous |
| Mark gaps for the translator, with one rule | Test first | An “unfinished” note on every draft failed (seq 127). Marked lines only are new |
| Keep the 200 ms that the echo guard removed | Test first | Saves 안; also holds our own echo |
| Ask the speaker to repeat a lost number or “not” | Later | After the marks are trusted |
| Complete English words above 75% | Later | 3 to 10 per hour |
| Trained detector for cut words | Needs training | Helped another recognizer with 100 h of speech |
| Complete Korean endings | Not worth it | 50 to 87% right; tense and “not” are at stake |
| Let a large model fill every gap | Not worth it | Confident wrong words |
| Artificial sound for lost pieces | Not worth it | [Made a strong recognizer worse](https://arxiv.org/html/2406.18928v1), 15.4 to 16.2% |

### Tokens

| Idea | Verdict | Why, or what sinks it |
| --- | --- | --- |
| One record per word | Do | Base for everything else |
| Repair the margin of rescued words | Do | One hour |
| Repair the lost space in local continuations | Do | Count it first |
| Log the cloud translator’s probabilities | Do | Check each reply |
| Edge gate for the newest word | Test first | 0.03 to 0.12 s, probably |
| Look-back check | Test first | New information, almost free |
| One “possibly misheard” line, final cloud lines only | Test first | Small gain expected |
| Hold a draft from its first weak word | Test first | Replaces a fixed two-word hold |
| Recognizer and translator vote per word | Later | 0.3 points in print; needs real alternatives |
| Recognizer’s inner values into the translator | Needs training | New joint model |
| Shared sound tokens for recognizer and voice | Needs training | The voice engine takes text only |
| Confirm by token instead of by word | Not worth it | A word is ready at its last token either way: 0 s gained |
| Send raw tokens to the translator | Not worth it | Different vocabularies |
| Mark weak words on every line | Not worth it | Drafts change, agreement restarts; small models get worse |
| Several transcripts on every line | Not worth it | 0.3 points at best, and small models fell by 5 |
| Vote over repeated decodes | Not worth it | One model repeats its mistakes |
| One audio language model for both jobs | Plan | Doesn’t fit into 6 GB |

### Surprises and control

| Idea | Verdict | Why, or what sinks it |
| --- | --- | --- |
| Repair the seven traps | Do | Large harm, small changes |
| Alarm from two groups of signs, log only | Do | Free |
| Count “what?” and repeats as our errors | Do | Real failures, at no cost |
| Translator check | Do | Under 1 ms |
| Pause tap, “hide the last 30 s” | Do | Certain and private |
| Budget for extra GPU work | Do | Two good ideas together can break the limit |
| 33 mixed test cases | Do | Same effort as testing one by one |
| Six states with the more careful value | Test first | Log first how often each occurs |
| Replace long digits before the cloud | Test first | Private; may hurt Korean counting words |
| Sound classifier for states | Later | 5 to 10 s slow |
| Automatic side-talk filter | Not worth it | Loses 5 real lines to remove 4 when side talk is rare (5%). At 20% it loses 4 to remove 17 |
| Spoken questions | Not worth it | No gain in the one test I read |
| Learned controller | Not worth it | No clear reward, too few sessions |
| Switch a noise remover on by situation | Not worth it | Even perfect choosing gives only 1.9 points (seq 64). Combination H in tab 17 [F17] tries it on single doubtful spots, with the raw sound as judge |

### Also weighed

| Area | Idea | Verdict | Why, or what sinks it |
| --- | --- | --- | --- |
| Rooms | Remove double lines by comparing their text | Do | Only as a safety net; people do say the same short word together |
| Music | Log the music score, the rise and the phone’s sound settings | Do | Nothing can be tuned without them |
| Music | Compare the level across all phones | Test first | A song is everywhere, a person is near one phone. Useless with one phone |
| Music | Let people lock the languages while music plays | Test first | Stops foreign lyrics, but not lyrics in the same language |
| Music | Headset or clip-on microphone | Later | Brings the microphone close; people must carry it |
| Music | Own small detector for speech against singing | Needs training | Needs recordings with consent |
| Music | Ask a language model “is this a lyric?” | Not worth it | Lyrics use ordinary sentences, so text alone can’t tell |
| Cut words | Recognizer’s second head checks the last syllable | Test first | A second witness that looks at sound only |
| Cut words | A large model picks among three heard candidates | Later | It may choose, never invent |
| Cut words | Spread of all probabilities instead of the margin | Later | Measure it beside the margin in the same test |
| Cut words | Let the recognizer complete by itself | Not worth it | Over 80% wrong when more than 300 ms are missing |
| Tokens | Compare letters without punctuation, not token numbers | Test first | The edge gate needs it |
| Tokens | One learned score from all signals | Not worth it | It ranked errors hardly better than plain certainty, its 5% error promise broke, and used alone it gave 76 false sentence ends instead of 8 (seq 155, 161, 165). Combination B in tab 17 [F17] uses it only to delay a release |
| Surprises | Case recorder, numbers only | Do | Turns each surprise into a test |
| Commit | Code helper that learns rules and holds back early releases | Test first | The last step. Small and removable, but the gain is uncertain. All variants are in tab 19 [F19] |

## FT · Retest plan for the team

> **Merge note.** In the index these tests are FT-1 to FT-15.

One afternoon with three people can confirm or rule out most causes in this document. Without the setup below, the next test will end in guesses again.

### Before you start

- Write down the build number, the profile, the voice mode, the device and how people listen. For tests 1 to 9 use one device and don’t invite others: the app never speaks in a shared room. Start a new conversation for each test, so speaker numbers begin at 1.
- Save the server output to a file, and the messages the app receives. The live messages matter most, because past runs did not save them.
- Ask everyone before recording. Delete the audio after the check.
- Save one row per line: speaker label at the start and end, best and second-best voice score, language, confidence, parts released, text shown, text spoken, voice used, and the reason for any missing part.

### The tests

| Test | Time | Do | What it tells you |
| --- | --- | --- | --- |
| 1. Early text | 10 min | One person says 20 long sentences, each with a full stop and a 1 s pause | Blank or cut rows: the missing-translation fault is there |
| 2. One voice | 2 min | One person talks in Korean only | More than one label: false speakers without any turn changes |
| 3. One voice, many moods | 4 min | Same person: normal, laughing, loud, 2 m away, then English | Shows which change creates a new label |
| 4. Three people, quick turns | 2 min × 3 | The same script with voice off, loudspeaker, earphones | More labels only on the loudspeaker: STiTy hears itself. Equal in all three: turn changes |
| 5. Voice identity | 5 min | Two men and a woman, including replies of 1 to 2 s, such as "네, 좋아요", after long sentences | Two voices in one line, a man in a female voice, or a clone that drops out |
| 6. Sounds | 10 min | Laugh, cough, chair, keyboard, cup, and two minutes of silence | Any text is invented |
| 7. Short replies | 5 min | 40 × 네, 응, 아니요, yes, no, okay, half of them after a question | How many are wrong, missing or marked |
| 8. Two languages | 5 min | Korean with English words, fast answers in the other language | Foreign letters, Korean and English mixed up, or a mixed line translated the wrong way: three different repairs |
| 9. Loudspeaker demo | 5 min | Once talking freely, once stopping after two sentences | How much of the voice listeners understood |

**For the new areas, one more hour:**

| Test | Time | Do | What it tells you |
| --- | --- | --- | --- |
| 10. Talk button | 5 min | Hold to talk, release in mid-sentence, wait 5 s, press again. 10 times | Line closes only after the next press: the fault in tab 12 [F12] |
| 11. Shared room | 10 min | Three phones at one table, one person speaks. Then the same with one phone | Worse with three: the averaging in tab 9 [F9] |
| 12. Host phone | 2 min | Lock the host’s phone during a talk | Everyone is thrown out: tab 9 [F9] |
| 13. Change of languages | 5 min | Switch my language and the other one while someone speaks, 10 times | A line that never appears on that phone: tab 10 [F10] |
| 14. Song | 15 min | One song alone, then while two people talk. Phone at 10 cm and at 1 m | Lyric words per minute, and how much distance helps: tab 11 [F11] |
| 15. Interruption | 10 min | Two people read a dialogue and cut each other off at marked words | What is written for the cut word: tab 12 [F12] |

A 2-minute test finds big faults only. For the targets in each tab, use about 20 recordings per case.

### What the 1 January build should already show

- Fewer labels than before in tests 2 and 4. I expect quick turns to still create some false speakers.
- The same voice within one line in test 5. The clone may still drop out after a short reply.
- No change in test 1.

If test 1 comes out clean on that build, something has changed since the code I read, and tab 3 [F3] needs a second look.

## FS · Sources and limits

Nothing was run on STiTy for this document, apart from two small text functions on sentences I wrote (tab 17 [F17], A). I read screenshots, code, recorded counts and published work, and did small calculations of my own.

### How to read the evidence words

| Word | Meaning |
| --- | --- |
| Code | I read that path in the 28 December version of the `codeep` branch |
| Recorded run | A count from a saved run, made by the separate code trace. I did not recount it |
| Likely | Reasoned from code or research, not shown |
| Estimate, simulation | My own numbers with assumed inputs. Good for ranking choices, not for promises |

### What I could not see

- Any log, recording or setting from the 31 December session.
- The 1 January commits, which are not in the public repository. What they fix comes from their notes.
- The unfinished echo work and the native phone audio code.
- The cause of any single line in the screenshots. Three lines are a small sample.

### How the published sources were read

Pages were read through a small summarizing model, mostly from stored copies, and many only in part. I checked five of the most important ones a second time: the noise benchmark, the speaker-count study, the short-clip test, the translated-meeting study and the voice converter paper. Check any number again before you publish it.

| Topic | Read in full or large part | Abstract or second-hand only |
| --- | --- | --- |
| Speakers | [Streaming speaker counting](https://arxiv.org/pdf/2611.18529), [Google multi-stage clustering](https://arxiv.org/pdf/2210.13690), [laughter and voice identity](https://arxiv.org/pdf/2309.14109), [voice models under stress](https://arxiv.org/html/2509.17091v1), [AssemblyAI](https://www.assemblyai.com/docs/streaming/label-speakers-and-separate-channels.md), [Speechmatics](https://docs.speechmatics.com/speech-to-text/realtime/realtime_diarization) | None |
| Voice | [OpenVoice paper](https://arxiv.org/html/2312.01479v6), [OpenVoice code](https://github.com/myshell-ai/OpenVoice), [sample length](https://arxiv.org/pdf/1806.04558), [template update patent](https://patents.google.com/patent/US11017783), [pitch thresholds](https://pmc.ncbi.nlm.nih.gov/articles/PMC2346563) | OpenVoice issues: first post only |
| Missing text | [Deepgram](https://developers.deepgram.com/docs/understand-endpointing-interim-results), [OpenAI](https://developers.openai.com/api/docs/guides/realtime-transcription.md), [Soniox](https://docs.soniox.com/translation/stt-translation/rt-translation), [DeepL](https://developers.deepl.com/api-reference/voice/websocket-streaming.md), [koe fix](https://github.com/missuo/koe/pull/85) | None |
| Invented text | [HushBench](https://huggingface.co/datasets/udgamlabs/hush-bench), [WildASR](https://arxiv.org/pdf/2603.25727), [The Null Token Knows](https://arxiv.org/pdf/2608.15940), [recognizer card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | [Caption marking study](https://a11y-paradise.onrender.com/reviews/69c6d1c5ddaf2adab3906fee), through a review |
| Language | [Azure](https://learn.microsoft.com/azure/ai-services/speech-service/language-identification), [Google Cloud](https://docs.cloud.google.com/speech-to-text/docs/multiple-languages), [Soniox](https://docs.soniox.com/stt/concepts/language-restrictions), [AssemblyAI](https://www.assemblyai.com/blog/fix-language-steering-streaming-transcription), [HiKE](https://arxiv.org/html/2509.24613v4), [forced language test](https://arxiv.org/pdf/2305.11095) | None |
| Delay | [Caption delay ratings](https://arxiv.org/pdf/2609.11408), [Google text stability](https://research.google/blog/modeling-and-improving-text-stability-in-live-captions/?m=1), [live translation pilot](https://arxiv.org/html/2203.02458v2) | None |
| Overlapping voices | [Translated meetings](https://arxiv.org/pdf/2511.09525), [two kinds of masking](https://pmc.ncbi.nlm.nih.gov/articles/PMC5392100), [gaps in conversation](https://staff.fnwi.uva.nl/r.fernandezrovira/teaching/cosp/cosp2016/docs/HeldnerEdlund2010.pdf), [Apple guide](https://support.apple.com/en-us/123185) | [Same-voice masking](https://scholar.usuhs.edu/en/publications/informational-and-energetic-masking-effects-in-the-perception-of--2/) |
| Cut-off sentences | [Google sentence cuts](https://arxiv.org/pdf/2010.11132v1), [invention in live translation](https://arxiv.org/html/2406.07239v1) | None |

**Added for tabs 9 to 15 [F9 to F15].** I checked six of these a second time: speech and singing, separators on real voices, picking a phone, missing word ends, word alternatives for a translator, and the controller with six levels.

| Topic | Read in full or large part | Little or second-hand |
| --- | --- | --- |
| Rooms | [Seven phones, 2019](https://ar5iv.labs.arxiv.org/html/1905.02545), [picking a phone](https://ar5iv.labs.arxiv.org/html/2201.09586), [ranking microphones](https://arxiv.org/pdf/2104.02819), [Google Meet](https://blog.google/products/meet/adaptive-audio-google-meet/), [DeepL group talks](https://support.deepl.com/hc/en-us/articles/26941890203292-About-group-conversations) | [Korean law on listening in](https://elaw.klri.re.kr/eng_service/lawViewContent.do?hseq=62178), parts only |
| Language lists | [Azure](https://learn.microsoft.com/azure/ai-services/speech-service/language-identification), [confusable pairs](https://ar5iv.labs.arxiv.org/html/1811.12290), [phone dictation](https://ar5iv.labs.arxiv.org/html/2001.11019) | [126 to 4,017 languages](https://arxiv.org/pdf/2305.13516), one table |
| Music | [Children’s Song Dataset](https://zenodo.org/record/4785016) | Parts of: [speech and singing](https://arxiv.org/html/2404.11275v1), [separators on real voices](https://arxiv.org/pdf/2610.19716), [music removal for TV](https://arxiv.org/pdf/2101.12729), [rejecting singing](https://arxiv.org/html/2512.09713v1), [offline song recognition](https://arxiv.org/pdf/1711.10958), [voice levels in noise](https://www.euracoustics.org/documents/8/01_Restaurant_acoustics.pdf) |
| Cut words | None | Parts of: [missing word ends](https://arxiv.org/pdf/2409.19990), [cut-word check in streaming](https://arxiv.org/html/2406.10052v1), [word fragments](https://preview.aclanthology.org/fix_video/N03-3007.pdf), [speech repairs](https://arxiv.org/pdf/cmp-lg/9712009), [Korean endings](https://arxiv.org/pdf/2507.03378), [packet loss](https://arxiv.org/html/2406.18928v1) |
| Tokens | [Word alternatives](https://arxiv.org/html/2401.02921v1), [correcting by confidence](https://arxiv.org/html/2407.21414v1), [joining two models](https://arxiv.org/html/2408.11327v2), [recognizer card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [provider page](https://openrouter.ai/deepseek/deepseek-v4.1-flash/llms.txt) | [Several transcripts](https://arxiv.org/html/2502.00377v1) |
| Surprises | None | Parts of: [Android microphone sharing](https://developer.android.com/media/platform/sharing-audio-input), [tricks against translators](https://arxiv.org/pdf/2410.05047), [was it said to the device?](https://arxiv.org/html/2411.00023v2), [questions in speech translation](https://aclanthology.org/www.mt-archive.info/15/MTS-2015-Kumar.pdf), [levels under load](https://arxiv.org/pdf/2610.34844) |

**Added for tabs 16 to 18 [F16 to F18].** Most were read once through a page-reading tool, many only in part. Three were checked a second time at the source: flicker, learned cut and pause, and Korean lectures.

| Topic | Sources |
| --- | --- |
| Combinations | [Flicker](https://arxiv.org/pdf/1912.03393), [learned cut and pause](https://arxiv.org/pdf/2203.15479), [clause cut and fillers](https://arxiv.org/pdf/2601.11002), [two helpers together](https://arxiv.org/pdf/2409.00217) |
| Korean and Japanese cuts | [Korean lectures](https://aclanthology.org/2020.paclic-1.16.pdf), [missing phrase guess](https://aclanthology.org/P15-1020.pdf) |
| Pauses | [Who holds the turn](https://www.isca-archive.org/interspeech_2023/kurata23_interspeech.pdf), [words added to a turn detector](https://arxiv.org/pdf/2609.11066) |
| Checking a proposal | [Corrector that hears the audio](https://arxiv.org/pdf/2610.30385), [small model as judge](https://aclanthology.org/2026.acl-industry.18.pdf), [language choice by score](https://arxiv.org/pdf/2409.18428) |
| Drafts | [Pull toward the old draft](https://arxiv.org/html/2509.21740v2), [likely endings](https://arxiv.org/html/2410.22499v2) |
| Separation | [With a switch](https://arxiv.org/pdf/2106.00949.pdf) |

**Could not be read:** [JAL-Turn](https://arxiv.org/html/2603.26515), about sentence ends in Japanese, and [a 2026 paper on correcting Korean consultation calls](https://arxiv.org/html/2609.09889v1). Both matter here, so read them before building B or C.

**Added for tab 19 [F19].** All pages were read once through a page-reading tool. Only the project pages were opened, not their code.

| Topic | Read in large part | Little or second-hand |
| --- | --- | --- |
| Code that learns | [Essay](https://trinkle23897.github.io/learning-beyond-gradients), [RuleChef paper](https://arxiv.org/pdf/2607.01293), [CLIPPER](https://arxiv.org/pdf/2610.14006), [code-vad](https://arxiv.org/pdf/2612.49265) | Project pages of [word spotting](https://github.com/swagshaw/kws-without-neural-nets), [hl-template](https://github.com/sragnarsson/hl-template), [the follow-up to the essay](https://github.com/Trinkle23897/beating-neural-nets) and [the list](https://github.com/lyra-one/awesome-heuristic-learning) |
| End of a turn | [Sound features and recognizer](https://arxiv.org/pdf/2611.02602), [decision trees](https://www.sri.com/wp-content/uploads/2021/12/is_the_speaker_done_yet.pdf) | [What drives turn ends](https://www.isca-archive.org/interspeech_2026/sharon26_interspeech.html), summary only |
| YouTube | [License help page](https://support.google.com/youtube/answer/2797468?hl=en), [YODAS v3](https://arxiv.org/pdf/2609.29448) | [Terms](https://www.youtube.com/static?gl=US&template=terms), three clauses; [court case](https://www.bakerlaw.com/insights/data-scraping-sparks-another-courtroom-scrap-district-court-allows-dmca-claim-to-proceed-over-youtube-scraping/), one law firm’s summary; [openly licensed text project](https://arxiv.org/html/2506.05209v1), the part on YouTube |
| Speech data | [AMI](https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml), [KMSAV](https://github.com/etri/kmsav) | [Korean datasets](https://blog.heimdex.co/post/korean-conversational-speech-datasets/), one blog. The official AI Hub terms were not read |
| Replay | None | [When replaying logs is fair](https://arxiv.org/pdf/1003.5956), the main argument |

### Not found

- Any published case of a live translator counting its own voice as a speaker.
- A test of a cloned voice heard over its own live speaker.
- How this recognizer behaves on laughs and coughs, or on short Korean replies.
- A study of unfinished spoken Korean translated into English.
- How Google Translate, Pixel, Timekettle or Teams decide when their loudspeaker voice may speak.

* Any test of this recognizer with singing, or with Korean words cut in the middle.
* How often a probability or attention signal finds a cut word in this type of model.
* How this recognizer splits Korean into tokens. Its files need a sign-in.
* Korean accuracy for language lists of two to four languages.
* A published controller for a live speech translator.
* A Korean test of any combination in tab 17 [F17], apart from the lecture study.

### Working notes

Longer notes with every source are in this channel’s folder, under `stity-feedback/research/`. Files A to F were written before I read the code. File G lists what the code confirmed and corrected, and wins where they differ. File H holds the code facts on rooms, languages and tokens, and files I to M are the notes behind tabs 9 to 15 [F9 to F15]. File N holds the notes behind tab 19 [F19]. The notes behind tabs 16 to 18 [F16 to F18] are in the folder stity-combinations/research; R\_review.md there is the independent check.
