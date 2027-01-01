# Idea 18: event pickup and CPU cores

Ledger 203.

- **Event pickup: rejected, false premise.** The 44.6 ms (ledger 108) is the delay of the benchmark's own commit loop. The recognizer client awaits each reply directly and the server does not use that loop, so there is nothing to win for a listener.
- **Busy-waiting: kept.** The speaker model (CAM++) was the only CPU model still spinning. Measured on 2 threads, 60 calls, two rounds: CPU time per call 87.6 -> 36 ms, time per call 18.7 -> 20.2 ms, output identical.
- **Fixed cores per model: not done.** Nothing measured shows contention yet. Worth a test only if live delay rises while the voice is speaking.
