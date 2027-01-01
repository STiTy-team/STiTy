# Idea 9, first use: listen again to skipped turns

**Rejected before building.** Ledger 204.

Test set: 27 of 300 turns in northstar-chaos that the live system mostly missed.

| Question | Answer |
|---|---|
| Can the recognizer read them alone, with perfect boundaries and the right language given? | 3 of 27. Many others come back as fluent invented sentences |
| With 2 s more before and 1 s after? | 2 of 27 |
| Does the encoder's word-start head see them? | 70 starts for 230 words. On turns that were heard: 205 for 203 |
| Can the encoder's CTC head read them? | No. It writes junk even for pure noise (block 8 of 48 is too early) |

So no trigger for listening again can recover more than about 1 turn in 100 here, and it would add invented lines.

A first run looked just as bad for a wrong reason: the CTC head has its own vocabulary (`processor.alignment_tokenizer`) and was decoded with the main one. The numbers above are from the corrected run.

## What is left
- Idea 13 (listen again from where a second speaker starts, at the table microphone) is a different case and was not tested here.
- The word-start head is accurate on heard speech. It could flag invented lines (words written where no word starts). Not tested.
- These turns need better audio or a recognizer trained on such noise.

## The timing head as a sign of doubt

**Result: rejected.** The head of the recognizer that gives word times (CTC, block 8) scored how well the audio supports each transcript. Its word times are right: within 0.25 s on six turns. As a sign of a wrong line it is worse than confidence: AUC .756 against .948 within Korean and English, and adding it to confidence lowers .948 to .870. On V3 dev .865 against .948. Material: `/mnt/T7/skkai/scratch/idea9/`.
