# One steady voice per person (F2)

**Three repairs kept, one rule rejected. Nobody has listened to the result, and no real phone was used.**

Production speaks with the ten stock voices, not with clones. So the faults of the cloning mode (D and E in the document) do not reach it.

## Reproduced in today's code and repaired

| Fault | Seen | Repair |
|---|---|---|
| A new speaker's first line starts in the default female voice and switches halfway | In 44 live lines: 1 line in two voices, 2 lines wholly in the default voice, all from new speakers | The voice is learned from the open line once 1.5 s of it were heard |
| A quiet speaker never gets a voice of their own | At a tenth of normal loudness only 14% of clips were usable | Quiet speech is raised first: 98%. Loud clips give exactly the same result as before, noise still gives no voice |
| The first choice is frozen even when the sample was short | 1 s of speech picks another group than 6 s in 17% of clips, 3 s in 4% | One correction, when 3 s of speech put the person in the other group. After that the voice never changes |

The counts of the first row come from the saved live messages replayed with the server's rule. After the repair I checked it with unit tests and the real voice process, not with a new live run.

## Rejected: a better rule for male or female

The document's explanation is right. Brightness misleads the rule: hiss at 15 dB raises the men put in the female group from 52 to 151 of 464 clips.

Pitch alone with the line at 170 Hz, chosen on Spanish, French and Japanese, then tried once on Vietnamese and Chinese: wrong groups 11.7% → 7.7%, one third fewer as asked. But clean clips got 1.1 points worse where 1.0 was allowed, **so it was not adopted**. Taking the stock voice nearest to the speaker, by the speaker model, was worse on small microphones.

About 2 s and 6 s of speech are wrong equally often. The errors belong to people, not to samples, so **a "lower or higher voice" tap would help more than a cleverer rule**.

**Limits of this count.** FLEURS has only a few speakers per language, and its labels are not clean: all 30 Japanese "female" clips lie at 100 to 120 Hz by two pitch methods and were left out.

## Open

- F2-b (a voice per confirmed person) waits for steadier speaker labels, ledger 223.
- F2-e: an unlabelled line still gets the default female voice. Which neutral voice to use is your choice (F0-d5).
- F2-f, F2-g, F2-i matter only if cloning is turned on.
