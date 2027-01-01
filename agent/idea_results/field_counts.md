# Cheap counts before building: translator check and the rejected combinations

**Result: none of them is worth building now.** Everything was counted on saved development runs and transcripts. No model ran and nothing was paid.

## Translator check (F14-b, F5-e, F4-b, F4-e)

601 translated lines each, alpha 4 with the cloud translator and the local translator's last runs.

| | Cloud | Local |
|---|---|---|
| Wrong alphabet, explanation or refusal, no letters in the source | 0 | 0 |
| Far too long or far too short | 0 | 0 |
| Korean letters inside an English sentence | 0 | 1 |
| Only a copy of the source | 1, harmless | 1, harmless |
| Question mark lost | 2, both fine | 2, one fine |

The check would catch about one line in 1,200 and stop more good lines than bad ones. These are recordings of speech: **laughs, coughs and music may behave differently** and were not counted.

## The five counts of chapter F16

| Count | Found | Rule in the document | Decision |
|---|---|---|---|
| 1. Korean clause cuts that the next word overturns | 5 of 533 (0.9%), none of them turned the meaning around | Stop the hold under 2% | F17-A hold: not built |
| 2. Korean pauses over 0.3 s | 453. Shorter than 0.8 s: 20% at a sentence end, 21% at a clause end, 59% in the middle. Longer: 22%, 15%, 63% | For information | A pause alone says little |
| 3. Risk score plus Korean endings | False full stops 76 → 49; the live rules make 8 | At least 68 of the 76 must go | F17-B: not built |
| 4. Lines at a speaker change | 15 of 579 lines hold two people, 4 of the 152 wrong labels are among them. 96 wrong labels are on whole lines next to a change | | Splitting the text (F17-D) would repair about 4 lines. Late labels were already tried in ledger 223 |
| 5. Why Hy-MT3 is slower | It writes about a quarter more letters per source letter (1.78 against 1.44) and releases fewer early pieces (25 against 41) | Drop it if it simply writes more | F17-F: dropped |

**English cuts before because, but, so (F17-A3):** 15 of 361 English lines have such a place without a comma and without a "not" before it, with about 13 words still to come. Open, small.

In count 1, two lines that matched the "-다고 해서" pattern were real reasons and would have been held for nothing. In count 2 the sentence ends come from the punctuation of the reference, which some speakers' transcripts use sparingly, so "in the middle" is a little too high.

Scripts: `/mnt/T7/skkai/scratch/check/`.
