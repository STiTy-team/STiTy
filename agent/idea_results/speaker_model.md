# A better voice model for the speaker labels

**Result: replaced.** The Chinese-English CAM++ of 3D-Speaker takes the place of the English-only CAM++. In the exact replay 469 of 576 lines have the right speaker instead of 440. Size, memory and time are the same. One real GPU run must still confirm it.

On the lines whose speaker is really known, the gain is smaller and less sure: 362 instead of 346 of 426.

## What changed

- Model file: `campplus_zh_en_16k.onnx` (28 MB, Apache 2.0, 1.3 MB smaller than before). The address is in `core/components/transcription/cohere/speaker.py`.
- This model gives every pair of voices a higher likeness, so the two numbers moved with it: a voice matches from .42 (was .38), and is learned from only from .55 (was .43). Between .42 and .55 the line gets the label but the stored voice stays as it is.
- No new setting.

## Is the replay right?

The log of ledger 223 holds the voice vectors, not the sound. The sound behind each vector was found again from the recordings. Recomputed with the old model, 3,481 of 3,482 steps give the logged label. The changed code, run over the same log, gives the same 469 lines as the test script.

## Step 1: can the model tell people apart?

Share of wrong decisions in percent at the point where both kinds of mistake are equally common; lower is better. Read speech (10 Korean, 30 English speakers), clean and with cafe noise and room echo; the northstar recordings; and 21 recordings where one person says one half in English and one half in Korean. Average over 1, 2 and 3 s of voice.

| Model | Average | Korean noisy | English noisy | northstar | Person switches language | CPU per 3 s | Memory |
|---|---|---|---|---|---|---|---|
| **CAM++ Chinese-English** | **6.6** | **9.1** | **5.4** | **11.3** | 9.5 | 107 ms | +95 MB |
| ReDimNet2 B3 (VoxCeleb) | 7.2 | 13.2 | 6.8 | 11.5 | 8.8 | 289 ms | +143 MB |
| WeSpeaker ResNet34 | 7.6 | 11.5 | 7.4 | 14.5 | 9.5 | 286 ms | +96 MB |
| ReDimNet2 B1 | 7.8 | 13.8 | 7.8 | 13.8 | 7.9 | 97 ms | +95 MB |
| ReDimNet2 B2 | 7.9 | 13.9 | 7.6 | 14.7 | 8.1 | 140 ms | +125 MB |
| ERes2Net English | 8.1 | 13.9 | 7.7 | 14.3 | 9.5 | 261 ms | +124 MB |
| ERes2NetV2 Chinese | 8.3 | 8.8 | 13.7 | 13.1 | 8.3 | 635 ms | +251 MB |
| ERes2Net base Chinese | 8.8 | 8.8 | 14.4 | 14.2 | 9.2 | 263 ms | +139 MB |
| TitaNet large | 8.9 | 17.3 | 8.4 | 14.3 | 9.6 | 306 ms | +243 MB |
| ReDimNet2 B0 | 9.0 | 15.6 | 8.6 | 15.8 | 9.5 | 67 ms | +79 MB |
| CAM++ English (before) | 9.0 | 16.6 | 8.3 | 15.7 | 9.4 | 107 ms | +97 MB |
| CAM++ Chinese | 10.2 | 11.4 | 17.1 | 13.6 | 9.1 | 108 ms | +94 MB |
| TitaNet small | 10.6 | 19.4 | 10.1 | 18.9 | 9.2 | 80 ms | +182 MB |

Two training stages of the same model are shown once, the better one. By length, old and new model: 22.5 and 20.7 at 0.5 s, 13.0 and 9.9 at 1 s, 7.6 and 5.2 at 2 s, 6.4 and 4.6 at 3 s. No model is usable at half a second.

The language switch column is the least sure: only 21 recordings, and some of the "different people" may be the same reader.

Licences: 3D-Speaker models Apache 2.0; its page names no source for the training data beyond "large Chinese and English speaker sets". ReDimNet2 MIT. WeSpeaker VoxCeleb models and TitaNet CC BY 4.0. ReDimNet2 models trained on VoxBlink2 cannot be used: that data forbids commercial use.

## Step 2: replay

Thresholds were picked per model from the same 30 settings on northstar and the calm clips (403 lines) and checked once on the noisy clips (173 lines).

| Model | Match / learn from | Right, first part | Right, check part | Total | Won / broken | Never mixed |
|---|---|---|---|---|---|---|
| Before, as shipped | .38 / .43 | 319 | 121 | 440 | | 510 |
| Before, newly picked | .30 / .43 | 326 | 124 | 450 | 24 / 14 | 522 |
| **CAM++ Chinese-English** | .42 / .55 | 336 | 133 | **469** | 53 / 24 | 525 |
| ReDimNet2 B2 | .38 / .51 | 335 | 123 | 458 | 41 / 23 | 525 |
| ReDimNet2 B1 | .42 / .55 | 326 | 119 | 445 | 36 / 31 | 512 |
| WeSpeaker ResNet34, too slow | .38 / .43 | 333 | 125 | 458 | 43 / 25 | 522 |
| ERes2Net base Chinese, too slow | .54 / .67 | 314 | 105 | 419 | 38 / 59 | 494 |

The mark (`PASS_MARK.md`, written first) asked for 12 more lines than the old model at both its settings, the check part not worse, at most 1 broken per 2 won, never-mixed not lower, at most twice the CPU time and +200 MB. Only the Chinese-English CAM++ passes.

How sure: of 16 conversations (a calm and a noisy clip of the same talk count as one) 11 got better and 3 worse. Drawing the conversations again at random gives a gain of 13 to 45 lines in 90% of cases, against the newly picked old model 4 to 34. The setting is not on an edge: one step lower or higher gives 464 and 459.

## Limits

- **The count has a fault.** In the chaos clips the "guest" turns are two or three different recordings counted as one person, and the hosts of clips 08 to 11 come from interviews without speaker names, also counted as one. This rewards mixing voices. On northstar and chaos 00 to 07 without guests: 346 before, 353 newly picked, 362 new; 40 won, 24 broken; check part 84 to 87. Never mixed 375 to 377. So of the 19 lines over the newly picked old model, 9 are on known people, and that part alone could be chance (13 in 100).
- The check part is not fully unseen: the noisy clips hold the same conversations as the calm ones.
- The recognizer uses the voice to lean towards the speaker's usual language (weight .35). The replay cannot show what the new model does to that. The GPU run must.
- Scene 6 loses 3 lines, scene 1 one.
- No phone recording of one person switching between Korean and English was available.
- Not replayed: ReDimNet2 B3, B4 and B6, all more than twice as slow.
- The full server with the new model was not started; unit tests pass.

## The sound given to the model

It is mostly sensible: half of the samples hold 2.5 s of voice or more, 1% under 1 s. 15% hold more than .3 s of a second person, and in 9% the newest speaker has less than half of the sample. Cutting the sample at the newest turn, with the turn taken from the reference, makes it worse for the old model (440 to 401): a longer sample is worth more than a clean one.

**One plain fault, not fixed here:** when the recognizer listens again to a gap (`_fill_gaps` calls `_decode_gap`), it wipes the voice sample of the words being confirmed (`last_speaker_vec`). 54 of 2,277 samples are lost, so those words teach no voice and get no new label. Keeping the sample gives 446 instead of 440 with the old model (11 won, 5 broken) and 474 instead of 469 with the new one (6 won, 1 broken).

## To confirm

One run of the alpha pipeline on `northstar_ko+en-en_devlong` and `northstar-chaos_open-en_devlong`, then `python agent/speaker_lines.py RUN_DIR...`. Expected about 467 of 575, before 438. Word error must stay at .1149 and .2200, as the language lean now uses the new model.

Material: `/mnt/T7/skkai/scratch/speaker-model/` (`slices.py` finds the sound, `sep.py` step 1, `vecs.py` and `rep.py` step 2, `cost.py`).

## Long talks and phantom speakers (2 January)

**Result: the limit goes from 8 to 30 voices. No rule against phantom speakers passed.**

In two-minute field talks the app names 4.7 speakers on average; 129 of 379 have a single line, and after the eighth voice 31 of 169 lines had no speaker.

| Six noisy clips in a row, 12 random orders | Right speaker | Mixed | No speaker |
|---|---|---|---|
| Limit 8 | 62.1% | 13.7% | 20.5% |
| Limit 16 | 75.7% | 9.0% | 6.4% |
| **Limit 30** | **78.8%** | 6.7% | 1.1% |
| Limit 8, give up the oldest voice heard once | 55.1% | 4.9% | 0 |

- Short talks: 474 of 576 lines right with either limit. Northstar scenes in a row: 84.9 and 84.8%.
- The long talk is put together from saved voice samples, not a real long recording. The guest turns are left out of the count, because several people share one name there.
- The first count of this table was wrong: it took the same voice in two clips for two people, which made forgetting voices look best (65.9%).
- Rules against phantoms, 18 settings (a new speaker needs 2 or 3 alike samples, a lower limit for "new", joining similar voices, nearest voice instead of none): the asked third fewer phantoms costs 12 or more right lines, 3 were allowed.

Material: `/mnt/T7/skkai/scratch/phantom/`.
