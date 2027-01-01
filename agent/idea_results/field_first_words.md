# The first words of a talk came 2.5 s late

**Already repaired by switching the overlap detector off (ledger 222).** First words: 3.5 s before, 0.76 s now, same clip, real server, real time.

- Seen in four live recordings of 1 January: the first recognizer answer came after 3.3 to 4.5 s, the same clip later in the talk in under 1 s. People who say "it feels late" in the first minute may have met this.
- Cause: the overlap detector was loaded when the first sentence opened, while the speech waited.
- Ruled out by measuring: the recognizer itself (0.23 s cold), the silence detector (0.06 s), the translator.
- Tried and dropped: a rehearsal of the recognizer before the first talk. It saves 0.14 s, text identical.
- Also seen: a graphics card too full for the local translator was tried again twice per conversation. It is now remembered (ledger 240).

Limit: one clip, one run of the new build.
