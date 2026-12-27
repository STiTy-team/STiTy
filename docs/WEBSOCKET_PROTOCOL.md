# WebSocket message protocol

The contract between the conversation server (`server/`, message models in
`server/app/api/v1/schema/conversation.py`) and the mobile app (`mobile/src/api/`).


**Handshake:** connect → server `hello` → client `start` → server `ready` → audio streams.
**Binary frames (client → server):** raw PCM, s16le, 16 kHz, mono, no wrapper.

## Client → Server

| `type` | Key fields | Purpose |
|---|---|---|
| `start` | `lang`, `targetLang`, `displayMode`, `langMap`?, `topic`?, `glossary`?, `speakerNames`?, `lateTranslations`? | Begin streaming (`lang` = code or `"auto"`) |
| `config` | `langMap`?, `lang`?, `targetLang`?, `topic`?, `glossary`?, `speakerNames`? | Change translation direction or translation context mid-stream (no restart); a field left out stays as it was |
| `stop` / `finish` | — | End and close / flush final segment but stay open |
| `speak` | `utteranceId`, `text`, `language`, `rate`?, `speaker`? | Ask the server to say `text` (at most 400 characters). `rate` is held between 0.7 and 1.5 |
| `stop_speaking` | — | Drop everything this client asked to hear, waiting or in progress |
| `log` / `tts_log` | — | Client-side telemetry appended to server logs |

## Server → Client

| `type` | Key fields | Purpose |
|---|---|---|
| `hello` | `message`, `serverConfig` | Connected |
| `ready` | `message`, `speech` | Streaming initialized. `speech` is true when the server can answer `speak` |
| `speech` | `utteranceId`, `seq`, `last`, `text`, `sampleRate`, `audio` | One spoken clause: base64 mono s16le at `sampleRate` (24000). Sent only to the client that asked |
| `speech_failed` | `utteranceId`, `reason` | That utterance will get no more audio |
| `config_ok` | `lang`, `targetLang`, `langMap` | Echo of the applied `config` |
| `partial` | `text`, `language`, `seq` | Uncommitted text so far; the next `partial` or `final` replaces it. An empty one with no `final` before it means the line was dropped |
| `final` | `segmentId`, `start`, `end`, `original`, `translation`, `language`, `targetLang`, `commitReason`, `pending`? | Committed segment, one per requested target |
| `fold` | `segmentId`, `targetLang`, `original`, `replacement` | A brig pipeline retracts a duplicate: the `final` with that `segmentId` shrinks to `replacement`, or disappears when `replacement` is empty |
| `audio_hint` | `hint` | This phone's microphone: `move_closer`, `audio_clipping`, or `""` when it is fine again. Sent only on change, and only if the server has hints on |

`topic` (up to 120 characters) and `glossary` (up to 32 terms of 48, `"term"` or `"term=translation"`)
belong to the whole room and guide its translations; `""` and `[]` clear them.

`speakerNames` (up to 32, label and name up to 48 characters each) is what this person calls the speakers,
by the `speaker` label of `final`: `{"Speaker 1": "Minji"}`. It is always the whole list, so `{}` clears it.
It belongs to the person who sent it: it names speakers in the meeting notes they ask for, and nobody
else in the room receives it. `final` keeps the server's label.

**Speech.** An utterance arrives as one `speech` message per clause, `seq` counting from 0, with
`last: true` on the final one. `text` is the exact piece of the request this chunk speaks, spaces
included: joining the `text` of every chunk gives back the request, so a client whose utterance fails
halfway knows where to continue. A client's utterances are spoken in the order it asked. Text messages
go out ahead of speech that is waiting to be sent. After `stop_speaking`, a chunk already on its way
can still arrive, so ignore chunks of an utterance you stopped or gave up on. A `speech_failed` can
come after some chunks were already delivered. Its `reason` is one of:

| `reason` | When |
|---|---|
| `unavailable` | Speech is off, or its process is restarting |
| `text_too_long`, `empty_text`, `unsupported_language` | The request cannot be spoken |
| `queue_full` | This client already has the most utterances waiting that it may have |
| `too_late` | The first audio was not ready within the server's limit (1.5 s unless set otherwise). Time spent behind this client's own earlier utterances does not count |
| `synthesis_failed`, `engine_failed` | The voice engine refused the text, or died |

`speaker` is the label from `final`. It picks a voice like that speaker's when the server has speaker
matching on and has heard them; otherwise the default voice is used.

`langMap` maps a **detected** language code to its translation target or target**s**
(`{"ko":"en","ja":"ko"}`, or `{"ko":["en","ja"],"en":["ko"]}` to fan one source out to several).
When present it wins over the `lang` ↔ `targetLang` pair rule, so three or
more languages can each go somewhere different. Unknown codes are dropped; an entry that points at
itself (`{"ko":"ko"}`, or `{"ko":[]}`) means **transcribe only** — the source stays open for ASR and
its segments arrive as `final`s with an empty `translation`. Its **keys** —
the source languages — also replace the pair as the ASR `allowed_languages` set (targets are output only,
so they are not opened). That set is computed per stream slot, so a mid-stream `config` change switches
translation direction at once but reaches ASR only from the next commit on.

A source with several targets produces one `final` per target for the same segment —
same `start`/`end`/`original`/`language`, differing `translation` and `targetLang`. Finals are
ordered **within each target**: a segment's `ja` final never waits for its `en` translation, so
two targets may interleave but each reads in commit order. `config_ok` echoes `langMap` with list
values (`{"ko":["en"]}`) even when the client sent plain strings. A `final` that was never
translated (nowhere to translate to) has an empty `translation` and `targetLang`.

**Late translations.** A line normally arrives once, together with its translation. A client that sends
`lateTranslations: true` in `start` gets a line that has waited 2.5 s for its translation at once, with an
empty `translation` and `pending: true`. Its translation follows as a second `final` with the same
`segmentId` and `targetLang`, possibly after later lines, so find the line by those two. An empty
`translation` there means none is coming. Lines keep their order. Without `lateTranslations` the line is held until its
translation is there. When translation fails, or more than 32 lines wait for it, a line arrives with an
empty `translation` and without `pending`: nothing follows. The same goes for lines still waiting when
the client leaves.

The `brig` pipeline (one ASR for the transcription pane, one direct-translation adapter for every
target) sends its translation streams as self-contained `final`s — no transcribed/translated pairing —
and may later send `fold` for a `final` whose text turned out to be a verbatim duplicate of the
transcript (the transcript usually lands about a second after the adapter). The client edits that
one committed line and nothing else; the same text stays visible as the transcription-pane `final`.

`commitReason`: `seg` (SEG token), `vad` (silence), `dot` (sentence-ending punctuation), `always` (every chunk), `finish` (stream ended) — the pipeline's commit triggers decide which appear.

