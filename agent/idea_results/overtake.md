# A finished line no longer waits for a draft of other words

- **Result (replay, no GPU, no real translator):** with real reply times the average from cut to finished translation falls from 0.152 to 0.141 s and the 95% mark from 0.654 to 0.587 s. With a slow translator (1.2 s) 1.40 to 1.24 s and 3.25 to 2.85 s. Requests +0.2% and +1.3%.
- **Not measured:** a real-time run, real translation quality, the GPU translator.

## How it works

Whoever queues a record for a translator tells the processor at once (`Processor.overtake`): the server's `LineInbox` and the benchmark's `TranslationLane` call the same method. If a draft request is running and the record is a finished line, the draft is given up, its second try for a lost number included. It is kept when it has the same words (punctuation and case ignored, numbers and question marks not), because then it is the translation of the line. Speech over another line (`overlap`) leaves the draft alone. Open words whose finished line already waits are not drafted.

- Closing a room still passes through and stops the request.
- A given-up draft takes its half sentence off the screen: the last complete draft comes back until the line arrives.
- Cloud: the request runs on by itself, so its cost is recorded and the connection is kept, and nobody hears the rest. It is not a failure for the circuit breaker and does not start the local translator. A request that had already passed the 1.5 s limit counts as slow, as before.
- Local: Hy-MT2 stops before the next word on the GPU, and at the next word on the CPU. Measured on the CPU at low priority: the next line was answered after 1.3 s instead of 4.8 s. While it still reads the prompt (about 1 s) it cannot stop. Other local models run to their end.

## Replay

Recognizer output of the ALPHA4 and ALPHA5 dev runs, simulated time. The two sets hear the same audio, so the 2,276 lines are about 1,138 different ones. "Real" draws from the 1,556 uncached reply times of the ALPHA5 runs (median 0.39 s, 95% 0.66 s).

| Seconds | Real before | Real after | 0.45 s before | after | 1.2 s before | after |
|---|---|---|---|---|---|---|
| Cut to finished, average | 0.152 | 0.141 | 0.179 | 0.164 | 1.401 | 1.240 |
| 90% | 0.494 | 0.465 | 0.596 | 0.563 | 2.705 | 2.434 |
| 95% | 0.654 | 0.587 | 0.662 | 0.626 | 3.249 | 2.847 |
| Longest | 1.50 | 1.27 | 1.62 | 1.30 | 5.49 | 4.94 |
| First words of a line, average from its cut | -1.204 | -1.209 | -1.161 | -1.166 | 0.438 | 0.376 |
| First words, 95% | 0.541 | 0.502 | 0.608 | 0.600 | 3.120 | 2.847 |
| Early pieces | 1,050 | 1,034 | 1,056 | 1,030 | 856 | 572 |
| Requests | 5,640 | 5,650 | 5,642 | 5,646 | 3,560 | 3,608 |

More than half of the lines wait for nothing, because their translation is ready at the cut. That is why the average moves little.

- No line lost, doubled or moved. The server's `TranslationWorker` and the benchmark gave the same text, order, requests and times in 64 of 64 talks.
- With real reply times, 12 of 2,276 lines have other text: 8 because of the two faults below, 2 because of other early pieces, 2 by a full stop.
- With a slow translator a third fewer early pieces are spoken. First words still come earlier on average, because the finished line comes sooner.

Tried and rejected: giving up a draft for much newer open words. Three words or more: average 0.138 s, but 2.4% more requests, and 27% more with the slow translator, where first words come later (0.73 instead of 0.38 s). Six words or more: no gain.

## What a finished line still waits for

Per line on average, real reply times / 1.2 s translator, before the two fixes below:

| Wait | Real | 1.2 s |
|---|---|---|
| Its own request | 0.064 s (168 of 1,138 lines) | 0.374 s |
| The draft of its own words | 0.010 s (62 lines) | 0.182 s |
| The line before it | 0.003 s (10 lines) | 0.073 s |
| Second try for a lost number, 1.5 s at most | 0.005 s (12 lines) | 0.043 s |

Echo check, only while the phone plays our speech: 8 ms for a line of 2 s, 26 ms for 10 s, before the line is queued. It also holds the queue for that long for each early piece. Speaker names are assigned by the recognizer before the cut; the translator does not wait for them.

## Two faults fixed

- **Spoken start said twice.** The recognizer sometimes reads nothing for about a second in the middle of speech and then the same words again. The empty reading is now held back while a voice is heard and the open line has three words or more. It is sent when other words come, when the voice stops, and at the end. In the replay this holds 4 places per set of runs: 3 come back with the same words, 1 is cleared when other words come. The dev runs have 5 more such places whose records do not show whether the rule applies. Words that do not come back can stay as long as the voice goes on; the longest gap in those runs is 3 s. `calm06` is said once.
- **Piece counted to the wrong line.** A finished line that shares no word with the last draft is translated whole. 5 different places in the saved alpha dev runs, all wrong before (`chaos07` among them). The piece that was spoken too early stays spoken, and its own line says it again.

## To confirm

`/mnt/T7/skkai/scratch/overtake/gpu.sh` runs the three dev sets in real time with and without the change and prints the delays.
