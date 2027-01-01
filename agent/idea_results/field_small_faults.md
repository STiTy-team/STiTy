# Small faults from the field test

Each fault was first reproduced in the code of 1 January, then repaired. The tests named here failed before the repair, except the first.

| Fault | Today | Repair | Test |
|---|---|---|---|
| Early translation wiped before the final line | Already repaired by the live talk interface | none | `live-lines.test.ts`; also 10,000 random conversations, 28,994 lines, none wrong |
| An error in the speech detector closes the room | Confirmed: an empty value was compared with a number | It counts as "silence unknown" | `core/components/vad/_test_detector_error.py` |
| Talk button released, line stays open | Confirmed | 0.2 s more sound, then `end_line` closes the line | `test_room_changes.py`, `conversation-controller.test.ts` |
| Host's phone locks, room ends | Confirmed | The app closes without `stop`, the server keeps the place for 45 s, then the person who has been there longest becomes host | both |
| A language change loses waiting lines and waits for a translator that is not there | Confirmed with 25 random changes | The translator starts first; the phone changes at one point in its message queue; lines waiting for a dropped language are shown as said | `test_room_changes.py` |
| Anyone can change topic and terms | Confirmed; a guest did it just by joining | Only the host's count | `test_room_changes.py` |

After a detector error, pauses no longer close lines in that room until the microphone is restarted; only sentence ends do.

Not tried on real phones yet.
