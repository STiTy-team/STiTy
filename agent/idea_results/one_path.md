# The benchmark runs the server's translation processor

- **Result:** `core/pipeline/revise.py` went from 951 to 245 lines. The benchmark drives the same `RevisingTranslationProcessor` as the server. Measured without a GPU only; word errors and COMET still need a GPU run.
- **How it runs:** the recognizer's records go to one queue per target language. A task beside the listening answers them one at a time, in order, and leaves out open words when newer words of the same line already wait. That is what the server's `TranslationWorker` does.

## Rules compared

"Bench" is the old code in `revise.py`.

| Rule | Bench | Server | Kept |
|---|---|---|---|
| Number check, streamed drafts | missing | present | server |
| Several lines cut close together | translated at the same time; a line did not see the translation before it | one after another | server |
| Sentence prepared early | a second request beside the running draft | same queue as the drafts | server: old bench delays were too good |
| Prepared sentence that turns out wrong | cancelled | waited for, 4 s at most | server; cancelling would be a possible gain |
| Prepared sentence counts as a draft when two drafts are compared | no | yes | server |
| Line from overlapping speech | reset the open line | leaves it alone | server |
| Line dropped as not speech | counted | open line cleared | same effect |
| Repeated words cut out of a line | original text kept them | text without them | server; word errors read the recognizer's records, so they do not change |
| Language of a translated line with foreign words | kept | lost | bench: **server fault, fixed** |
| Shortest line the recognizer cuts | read from its settings | always 2 | bench: **server fault, fixed**; alpha uses 2, so no change there |
| Two people who each read their own language | language chosen per line | one worker per language | server |
| Time of a piece | measured | start of the request | the bench driver stamps the real time; the server does not use it |
| Translator raises an error | run fails | line goes out untranslated | different on purpose |
| Sound through the channel mixer | no | yes | different on purpose: mixing rounds samples by one step |
| Echo, late lines, dropping work above 32 waiting lines | missing | present | server only |

## Settings that do nothing

`async_revise`, `async_commit` and `fast_harvest` are accepted with a warning. 78 saved configs contain them, and editing one changes its identity in the registry, so they stay as they are. Any other unknown setting is still an error. The alpha config lost the three keys (version 6).

Configs that never had them used to translate while listening stood still. They now translate beside it, so their old delays cannot be compared.

## Replay without a GPU

Recorded recognizer output of the three ALPHA4 dev runs (32 talks, 1,138 lines), simulated time, a fake translator that answers the same text the same way. The exact translation cache was not used: the prompts have speaker names now and would miss.

| Translator | Server against new bench | Lines whose text differs, old against new bench |
|---|---|---|
| 0.45 s | same text, order, requests and times in 32 of 32 talks | 13 |
| 0.45 s, number check off | same, 32 of 32 | 13 |
| 0.45 s, words change between drafts | same, 32 of 32 | 26 |
| 1.2 s | same, 32 of 32 | 16 |
| 0.45 s, sound fed at full speed | not compared | 20 |

- No line was lost, doubled or moved, in the old or the new bench.
- In all but one of these lines, other pieces were spoken early, because other drafts were compared. The one left differs by a full stop (a draft without it was reused).
- `unclear` differs on 7 lines with the slow translator and at full speed. In all 7 the new bench had already spoken a piece, and a line that has begun is not marked.
- Translator requests: 3,334 before, 2,821 now.
- Delay will read higher, because the old bench translated in parallel. From the cut to the rest of the translation: 0.09 to 0.11 s on average; a piece spoken early: 0.34 to 0.41 s. With the 1.2 s translator: 0.46 to 0.76 s and 1.14 to 1.47 s.

## Faults of the live rules, not fixed

- When the recognizer's open text goes empty for a moment and comes back, the spoken start is forgotten and said again. Once in the saved alpha runs (`calm06`, "Aye, 무슨 말씀이세요?").
- When an open line is cut into two and the first has other words than the piece already spoken, that piece is counted to the first line. Once in the replay (`chaos07`): "I'm good" was spoken, then "괜찮으세요? 에어컨 때문에." got no words of its own from the fake translator.

## Tests

46 old tests, 49 now, all through the driver. `server/tests/test_bench_runs_the_server.py` sends one talk through the real `TranslationWorker` and through the bench and requires the same requests and the same text in the same order. It fails when the outdated-words rule or the language rule is taken out of the driver.

Dropped, because the rule is gone: a prepared sentence never counts as a draft; a prepared sentence for other words is cancelled at once (now: is not used); a stale prepared sentence is discarded after a piece; cached lines wait for the next chunk when `fast_harvest` is off. Changed: the original of a line with repeated words no longer contains them. The rest was rewritten for the driver. "No draft spans two languages" and the shortest-line rule are tested in `_test_live_guards.py`.
