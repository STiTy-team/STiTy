# WebSocket message protocol

The contract between the conversation server (`server/`, message models in
`server/app/api/v1/schema/conversation.py`) and the mobile app (`mobile/src/api/`).


**Handshake:** connect → server `hello` → client `start` → server `ready` → audio streams.
**Binary frames (client → server):** raw PCM, s16le, 16 kHz, mono, no wrapper.

## Client → Server

| `type` | Key fields | Purpose |
|---|---|---|
| `start` | `lang`, `targetLang`, `displayMode`, `langMap`?, `topic`?, `glossary`?, `speakerNames`?, `lateTranslations`?, `resumable`?, `resumeToken`?, `received`? | Begin streaming (`lang` = code or `"auto"`) |
| `config` | `langMap`?, `lang`?, `targetLang`?, `topic`?, `glossary`?, `speakerNames`? | Change translation direction or translation context mid-stream (no restart); a field left out stays as it was. New languages count from the next line on; a line that waits for a language you no longer read is sent without a translation |
| `stop` / `finish` | — | End and close / flush final segment but stay open |
| `speak` | `utteranceId`, `text`, `language`, `rate`?, `speaker`? | Ask the server to say `text` (at most 400 characters). `rate` is held between 0.7 and 1.5 |
| `shorten` | `lineId`, `text`, `language` | Ask for a shorter way to say a line that waits for the voice. See [Speech](#speech) |
| `hurried` | `utteranceId`, `seq`, `step`, `starts`, `end` | This `speech` chunk was played faster. See [Speech](#speech) |
| `end_line` | — | The talk button was released or the talk paused: the open line is finished with silence, unless someone else is being heard. Only if `ready` had `endsLines` |
| `stop_speaking` | — | Drop everything this client asked to hear, waiting or in progress |
| `ping` | — | Answered at once with `pong`, even while an earlier message is still being handled |
| `set_mic` | `participantId`, `canSpeak` | Host only: let one person speak, or not |
| `set_all_mics` | `canSpeak` | Host only: the same for everyone, including those who join later |
| `remove_participant` | `participantId` | Host only: remove one person from the room |

## Server → Client

| `type` | Key fields | Purpose |
|---|---|---|
| `hello` | `message`, `serverConfig`, `build` | Connected. `build` is the commit the server runs, with `+` if its files were edited since |
| `ready` | `message`, `conversationId`, `participantId`, `speech`, `shortens`, `hurries`, `endsLines`, `resumeToken`, `resumed`, `audioReceived` | Streaming initialized. `speech` is true when the server can answer `speak`, `shortens` when it can answer `shorten`, `hurries` when it takes `hurried`, `endsLines` when it takes `end_line`; for the last two see [Reconnecting](#reconnecting) |
| `pong` | — | Answer to `ping` |
| `capacity` | `active`, `max` | Rooms open now and the most this server opens (`STITY_ROOMS__MAX_OPEN`). Sent only with a limit, and only to a connection that has not sent `start`: once after `hello`, then whenever the server becomes full or stops being full. On a full server a `start` that would open a room is refused with 4429 `server_full`; joining an open room and taking a seat back still work |
| `speech` | `utteranceId`, `seq`, `last`, `text`, `sampleRate`, `audio` | One spoken clause: base64 mono s16le at `sampleRate` (24000). Sent only to the client that asked |
| `speech_failed` | `utteranceId`, `reason` | That utterance will get no more audio |
| `shortened` | `lineId`, `text` | The shorter line. Sent only to the client that asked |
| `config_ok` | `lang`, `targetLang`, `langMap`, `recording` | Echo of the applied `config`. `recording` says whether the server is saving debug audio |
| `partial` | `text`, `language`, `seq`, `translation`?, `committedTranslation`?, `targetLang`? | Uncommitted text so far; the next `partial` or `final` replaces it. An empty one with no `final` before it means the line was dropped. The last three come together, see [Translation of an open line](#translation-of-an-open-line) |
| `final` | `segmentId`, `start`, `end`, `original`, `translation`, `language`, `targetLang`, `commitReason`, `unclear`, `pending`?, `speaker`?, `sources` | Committed segment, one per requested target. `unclear` marks a line that may be misheard or that sounds sung; do not read it aloud. `speaker` is the server's label when it separates speakers. `sources` is `[{"participantId", "share"}]`: how much of the sound each phone carried, loudest first |
| `fold` | `segmentId`, `targetLang`, `original`, `replacement` | A brig pipeline retracts a duplicate: the `final` with that `segmentId` shrinks to `replacement`, or disappears when `replacement` is empty |
| `room` | `hostId`, `participants` | Who is in the room, after each change: `[{"id", "number", "canSpeak"}]` |
| `audio_hint` | `hint` | This phone's microphone: `move_closer`, `audio_clipping`, or `""` when it is fine again. Each hint is sent once per conversation |

`topic` (up to 120 characters) and `glossary` (up to 32 terms of 48, `"term"` or `"term=translation"`)
belong to the whole room and guide its translations; `""` and `[]` clear them. Only the host's count;
from anyone else they are ignored.

`speakerNames` (up to 32, label and name up to 48 characters each) is what this person calls the speakers,
by the `speaker` label of `final`: `{"Speaker 1": "Minji"}`. It is always the whole list, so `{}` clears it.
It belongs to the person who sent it: it names speakers in the meeting notes they ask for, and nobody
else in the room receives it. `final` keeps the server's label.

## Reconnecting

A client that sends `resumable: true` in `start` gets a private `resumeToken` in `ready`. If its
connection then ends **without `stop`**, the server keeps its seat for 45 s
(`STITY_RESUME__HOLD_SEC`; 0 turns this off and `resumeToken` is `null`). To take the seat back, open a new
connection and send the usual `start` with the same `conversationId`, plus:

| Field | What |
|---|---|
| `resumeToken` | The token from `ready`. It stays the same after each reconnect |
| `received` | How many `final` and `fold` messages arrived on this seat so far, over all its connections. The server sends the later ones again, up to the last 64 |

`ready` then says `resumed: true`: same `participantId`, number, host role, microphone permission, speaker
names and room, and the `speaker` labels go on counting. Missed lines follow. If the old connection
still looks alive to the server, it is closed with 4409 `session_replaced`; the last one to use a token
has the seat. A line that was `pending` when the connection dropped still gets its translation, under the same
`segmentId`, so keep looking for it.

`resumed: false` means the token was unknown or too old and `start` did what it does without one: joined
the room as a new person, or opened a new room. The `speaker` labels may then mean other people. Two
cases are refused instead, for as long as the seat would have been kept: the host ended the room
(4410 `room_ended`) or removed this person (4403 `removed_from_room`).

`stop` always gives the seat up at once, so a room ends the moment its host sends it. A host who is only
away keeps the room open for the others; if they don't return in time, the person who has been there
longest becomes the host (`hostId` in `room`), and the room ends only if nobody is there. `audioReceived` in
`ready` is how many bytes of sound arrived on this seat so far, over all its connections. A client may send the rest,
and what it recorded while disconnected, faster than real time (at most 30 s waits). The app does so only for a phone
used alone: in a shared room old sound would lag behind the other phones. A line cut off by the drop is finished as if the person had fallen silent, translated, and sent
to everyone; those who are away get it when they return.

The token belongs in `start` only. Don't show it, log it or put it in an address: whoever has it can take the
seat. The server leaves it out of logs and recordings, and
stores a kept seat under its SHA-256 digest.

To notice a network that went silent without closing, send `ping` every few seconds and give up when
nothing at all has arrived for a while. A server that has never answered with `pong` is an older one,
so its silence means nothing.

## Speech

An utterance arrives as one `speech` message per clause, `seq` counting from 0, with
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

`shorten` is for a line that has to wait because the voice is still busy. The answer keeps the facts of the line and
is meant for the voice only; captions keep the full text. There is no answer when the line cannot be shortened
safely, when its language is not Korean, when more than 4 requests are open, or when the translator takes over 1.5 s,
so never wait for one.

When lines wait, a client may play a chunk faster than it came, by leaving out short parts. The server compares what
microphones hear with what it sent, so if `ready` had `hurries`, send `hurried` when that chunk starts to play. All
numbers are samples of the chunk: `step` samples were played from each of `starts`, then everything after the last
step up to `end`. Without `hurries`, play the audio as it came.

`speaker` is the label from `final`. It picks a voice like that speaker's when the server
has heard them; otherwise the default voice is used.

## Languages and segments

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

### Translation of an open line

A pipeline that translates before the sentence ends shows its work in two ways, always with a `targetLang`:

- A `partial` with `committedTranslation` (words that will stay) and `translation` (the rest, which may still change).
- A `final` with an empty `original` and `commitReason` `lcp` or `early`: one piece of the translation, ready to be
  shown and spoken. It has the `segmentId` of the line it belongs to. Pieces add up, and the `final` that
  closes the line carries only what the pieces did not say, which can be nothing.

The same words can arrive both as a piece and inside `committedTranslation`, so don't add one to the other. With
several targets, match by `segmentId` **and** `targetLang`.

The `brig` pipeline (one ASR for the transcription pane, one direct-translation adapter for every
target) sends its translation streams as self-contained `final`s — no transcribed/translated pairing —
and may later send `fold` for a `final` whose text turned out to be a verbatim duplicate of the
transcript (the transcript usually lands about a second after the adapter). The client edits that
one committed line and nothing else; the same text stays visible as the transcription-pane `final`.

`commitReason`: `seg` (SEG token), `vad` (silence), `dot` (sentence-ending punctuation), `always` (every chunk), `finish` (stream ended), `lcp` and `early` (a piece of an open line's translation), `overlap` (a second person talking at the same time, as a line of its own), `bargein` (what a person said over our own voice) — the pipeline's commit triggers decide which appear.

