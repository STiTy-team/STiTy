# One system, nothing to choose

**`make server` now runs the whole system.** Before, it ran a fake pipeline, and the real one hid behind four profiles (cloud, hybrid, local, alpha).

| Situation | What the system does by itself |
|---|---|
| Key and internet | Translates with DeepSeek |
| DeepSeek slow or down | The translator on this computer takes over, and hands back later |
| No key | Everything is translated on this computer |
| Graphics card too full | That translator runs on the CPU, and the card isn't tried again for every conversation |

- Everything alpha had on is on: voices per speaker, echo guard, shorter waiting lines, sound hints, notes.
- `make server` no longer opens a public address by default. With the paid translator as the default, anyone with the address could have spent the credit. `STAGE=dev` still opens one.
- Rule for later work, from the project owner: a tested change joins the one system or is dropped. When results conflict, the simpler design wins.

Tested: 294 core and 183 server tests, start check with and without a key. Not yet: a real conversation without a key.
The old pipeline files in `configs/pipelines/` stay for comparisons in the benchmark. The server doesn't use them.
