# STiTy Mobile

Real-time speech translation app for Android and iOS. Expo SDK 58 · React Native 0.88 (New
Architecture) · TypeScript strict · Expo Router.

The app streams microphone audio to the ASR server over a WebSocket, shows partial and final
transcripts as they arrive, and speaks the translations the server sends. Signed-in users get each
conversation saved by the server and can read it again in Records. The wire format is in
[docs/WEBSOCKET_PROTOCOL.md](../docs/WEBSOCKET_PROTOCOL.md).

## Getting started

```bash
cp .env.example .env          # point EXPO_PUBLIC_SERVER_URL at your server
pnpm install
pnpm android                   # or: pnpm ios — builds a development client
pnpm start                    # later runs: start Metro and open the installed dev client
```

Expo Go cannot run this app: microphone capture and audio routing live in a local native module
(`modules/stity-audio`), so the app always runs as a development build. Any change under
`modules/` or `assets/fonts/` needs a rebuild; JavaScript changes reload instantly.

`pnpm web` runs the same app in a browser, with the browser's microphone and the server's voice (see
[modules/stity-audio](modules/stity-audio/README.md)). It needs no build or install, so it works on
an iPhone, but it can't choose earphone or speaker. The microphone only works on `https` or
`localhost`, so a phone has to open it through a tunnel such as `pnpm start --tunnel`.

| Command                                           | What it does                                                      |
| ------------------------------------------------- | ----------------------------------------------------------------- |
| `pnpm check`                                      | lint + typecheck + format check + tests — run before every commit |
| `pnpm test`                                       | Jest unit tests (`*.test.ts` next to the code)                    |
| `pnpm web`                                        | The app in a browser, served by Metro                             |
| `pnpm run doctor`                                 | `expo-doctor`: dependency and config health                       |
| `pnpm build:dev` / `build:preview` / `build:prod` | EAS cloud builds                                                  |

## Configuration

| Variable                 | Default                                   | Meaning                                                                                                                                                                                       |
| ------------------------ | ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `EXPO_PUBLIC_SERVER_URL` | `ws://localhost:8765` in development only | WebSocket origin (`wss://`; `ws://` in development only), no path — the app appends `/api/v1/ws`. Required for preview and production                                                         |
| `EXPO_PUBLIC_API_URL`    | the WebSocket host over `http(s)`         | REST origin for accounts and records — the app appends `/api/v1`                                                                                                                              |
| `EXPO_PUBLIC_API_MOCKS`  | everything but `live` (none in prod)      | API areas answered by mock data: a comma list, `all` or `none` — see [API layer](#api-layer-mock-or-live)                                                                                     |
| `STITY_WEB_URL`          | the hosted preview web app                | Where a phone's invite links open. Read at build time from the environment, then the repository's `.env`; EAS cloud builds don't upload that file, so set it in `eas.json` to change it there |
| `APP_VARIANT`            | `development`                             | `development` · `preview` · `production` — set by the EAS profile                                                                                                                             |
| `APP_ID`                 | `com.anonymous.stitymobile`               | Bundle id and Android package. Production builds refuse the placeholder                                                                                                                       |

Values are validated at startup in `src/config/env.ts`; a malformed URL, a URL with a path,
cleartext in a release build, an unknown API area or a mock in production fails fast. For EAS builds, set them per environment with `eas env:create`
instead of committing them.

Each variant gets its own app id (`.dev`, `.preview` suffixes), name and URL scheme (`stity-dev`,
`stity-preview`, `stity`), so all three can be installed side by side. Cleartext `ws://` and `http://` are allowed only in the development
variant.

### Feature switches (`configs/application.yml`)

Features that a platform can't run well are switched per platform in `configs/application.yml`,
the way the server uses `server/configs/application.yml`:

```yaml
features:
  speech:
    ios: true
    android: true
    web: true
```

| Feature  | Off means                                                                     |
| -------- | ----------------------------------------------------------------------------- |
| `speech` | Translations aren't read aloud; the sound and output-mode controls are hidden |

`app.config.ts` reads the file at build time and puts it in `extra.features`. The schema and the
per-platform choice live in `src/config/feature-switches.ts`; the app reads the result as
`features.speech` from `src/config/features.ts`. A test loads the real app config and checks the file
against the schema, so a typo fails `pnpm check` instead of the app. `app.config.ts` runs in Node and
is typechecked on its own with `tsconfig.node.json`. Metro caches the config, so restart with
`npx expo start -c` after editing it.

### Changing the server in a development build

A development build can switch servers without a rebuild. Either way the app signs out (a session
belongs to the server that issued it), saves the address in secure storage, ignores
`EXPO_PUBLIC_API_URL`, and restarts on the new server:

- **Scan** the QR code `make server` prints when it opens a Cloudflare tunnel
  ([server/README.md](../server/README.md#connect-a-client)). It opens the hosted web app at
  `/dev-server?url=wss://…`, which `src/app/dev-server.tsx` handles (a development build answers
  the same path as `stity-dev://dev-server?url=…`). Anyone can send such a link, so the app shows
  the address and asks before it connects.
- **Type** it in Profile → Developer → Server. `https://host` and a bare host are taken as
  `wss://host`. _Use the build's server_ forgets it.

`src/config/server-override.ts` holds the saved address and `changeServer` in
`features/account/account-runtime.ts` switches; `resolveEnv` uses the address only in the
development variant, so preview and production builds always talk to the server they were built
with and show no Developer section.

## Project structure

```
app.config.ts            Expo config: variants, permissions, plugins
configs/application.yml  Feature switches per platform
eas.json                 EAS build profiles (development / preview / production)
modules/stity-audio/     Local native module — mic capture, audio routing, speech (Kotlin + Swift)
src/
├── app/                 Routes only (Expo Router). (tabs)/ holds Translate, Records and Profile
├── features/
│   ├── conversation/    Home, the live conversation, its settings and add-ons, Present mode
│   │   ├── screens/       Screen composition
│   │   ├── components/    UI pieces used only by this feature
│   │   ├── hooks/         React glue (lifecycle, following the newest line, capacity notice)
│   │   └── model/         State machine, controller, ports, stores, playback policy — no React
│   ├── records/         Records list, the transcript viewer and its reading settings
│   ├── account/         Sign-in, profile, account deletion, session restore
│   ├── settings/        App language and legal documents, opened from Profile
│   ├── startup/         Crash reporting, session restore and capabilities at launch
│   ├── display/         Applies the saved app language and theme
│   └── intro/           Launch animation that takes over from the native splash
├── api/                 The only code that talks to the server — see below
├── services/            Device-only side effects: mic, speech, haptics, secure storage, telemetry
├── stores/              App-wide state (languages and display, session, catalogue, server status) — zustand
├── components/          Shared UI: buttons, list rows, segmented control, header, bottom sheet
├── domain/              Core vocabulary: languages, output modes
├── i18n/                i18next setup and one JSON file per UI language
├── theme/               Light and dark colors, spacing, Pretendard type scale — styles via makeStyles
├── config/              Validated environment, app info and feature switches
└── lib/                 Small pure helpers
```

### Rules that keep it maintainable

- **Dependencies point one way:** `app → features → api / services / stores → domain / lib / theme`.
  A feature never imports another feature's internals except through its runtime entry point
  (`conversation-runtime.ts`, `account-runtime.ts`, `records-runtime.ts`).
- **State lives with its owner.** `stores/preferences-store.ts` holds only app-wide settings
  (conversation languages, app language, theme). Conversation add-ons, output mode and Save live
  in `features/conversation/model/conversation-preferences.ts`; the transcript viewer's settings
  in `features/records/model/reading-preferences.ts`. Each moved store read its first values from
  the old shared `stity.preferences` key.
- **Features import `@/api` only**, never an adapter file (`*.live.ts`, `*.mock.ts`); lint enforces it.
- **Routes are thin.** A file in `src/app/` only picks a screen; logic lives in `features/`.
- **Business logic has no React.** `ConversationController` drives a session — server check →
  live session → microphone → transcript → speech — and is tested with fakes of the interfaces in
  `model/ports.ts`. Components read stores and call controller methods.
- **One native boundary.** Everything platform-specific about audio is in `modules/stity-audio`;
  TypeScript sees a typed API and events.
- **Every user-facing string is in `src/i18n/locales/*.json`.** `en.json` is the source of truth
  for the key types; other locales fall back to English for missing keys.
- Imports across folders use `@/…` (lint enforces it); files are kebab-case.

### How a conversation flows

The conversation has one state, `phase` in the conversation store, changed only by the
controller's `transition()` along the table in `model/conversation-machine.ts`:

```
idle/failed → starting → recording ⇄ paused → resuming → recording
recording → reconnecting → recording/paused
any → ending → idle
```

`failed` is idle with the error of the last start; a failed resume goes back to `paused`. Each
start or resume is one attempt: End and the background cancel it, a lost connection fails it,
and every step checks it after its `await`, so a step that finishes late never leaves the
microphone or a socket open.

1. `ServerMonitor` keeps a standby socket open while idle, so the Start button knows whether the
   server is up and the server does not idle-shutdown.
2. Start (`openConversation()`) starts the session before it opens the screen, so a second tap
   finds it already starting. The monitor hands over and `api.live.open()` performs `hello → start → ready`. A
   signed-in `start` carries the access token and `save`; `ready` answers with the
   `conversationId` of the record the server writes. `Microphone` then streams 100 ms PCM chunks
   (only while held, with the hold-to-talk add-on), and the output route is set from the mode.
   Until someone speaks, the live space says what is true (`model/live-space.ts`): the steps of
   connecting, that the microphone is starting, or "Start speaking" once its first sound has
   arrived. A server that hasn't answered after 5 s is named, with a button to try again at once, and a start
   that failed says why and offers the same.
3. `partial` messages update the live line: words that stopped changing are dark, the rest grey. A
   `final` takes over that line in place. `model/live-lines.ts` holds the rules, with no drawing in it: a `final`
   without an `original` is an early piece that is kept until the line closes, an empty `partial`
   only marks a line as finished, and a finished line whose `final` doesn't come within 3.5 s is
   taken away. The next line can start while the one before still waits for its `final`. The server records the same sentence as it sends it; the app never
   uploads a transcript. A line holds one translation per language, and pieces and finals are matched by
   `segmentId` and `targetLang`, so one for a language this phone doesn't show changes nothing.
4. The translation comes from the server and is spoken by `SpeechPlayer` on the route chosen by
   `planPlayback`. A `final` without a translation is shown as said and isn't spoken. The line being
   read has a speaker icon.
   When the server's `ready` says `speech: true`, Conversation settings offers **Server voice** (off by default on
   phones). `ServerTtsEngine` then asks the server for the audio with `speak`, one sentence at a
   time and up to one line ahead of the one playing, and plays it through `stity-audio`. The phone's
   own voice takes over a line when the server fails, disconnects or sends no audio for 1500 ms, from
   the first clause not heard yet; each takeover is logged and sent as `server_speech_fallback`.
   A browser has only the server's voice: without it the translation stays on screen and the sound
   controls are hidden. The microphone stays open while the page speaks, and a loud person doesn't
   stop the voice as on a phone, because the browser's echo canceller takes it out of the
   microphone. **Server voice** is therefore on by default in desktop Chromium browsers and Firefox,
   where that was measured, and off in Safari and on phones (`src/config/open-microphone.ts`).
5. Going to the background pauses and releases the socket and microphone, and cancels a start
   or resume in flight; returning resumes and resends the same `conversationId`, so the
   conversation stays one record. A conversation already paused stays paused. Only `background`
   counts: iOS `inactive` (Control Center, a call banner) leaves the session running. A hidden tab in a
   desktop browser doesn't count either while a conversation is open: it keeps listening
   (`src/config/background-listening.ts`). Phone browsers and iPads pause. Closing or reloading the
   page is End.
6. Closing a session sends `stop` and keeps the socket for up to 2 s, until the server closes it,
   so the sentence the server flushes last still reaches the record (and, after a background
   pause, the transcript).
7. On End, home shows "Saved · Open" linking to the record, or a sign-in prompt for a guest. The
   Save switch is a saved preference, so it stays as the user left it.

### When the connection drops

The app pings every 2 s and counts a connection as lost when nothing has arrived for 6 to 8 s, but only if
that server has answered a ping before. It then shows a strip under the header (`StatusStrip`, which also shows
errors and "Mic off"), leaves every line where it was, and tries at once and
after 1, 2, 4, 8 and 8 s more, for 40 s at most, with the `resumeToken` from `ready`
([protocol](../docs/WEBSOCKET_PROTOCOL.md#reconnecting)). The server gives back the same seat and sends the
lines that were missed. If no try works, the conversation pauses with the error, and Resume still
uses the token.

- A phone used alone keeps the last 20 s of sound of the gap and the last 9 s it sent. Once it is back, it sends
  what the server never got (`audioReceived`) and then the gap, so nothing is lost (`held-audio.ts`). In a shared room the sound of the gap is dropped, because the other phones heard it and old
  sound would lag behind theirs; with hold to talk nothing is kept. The clock keeps running.
- If dropped sound held speech, or the server had left speech unanswered before the
  loss was noticed, a line in the transcript gives the time that is missing. It is added one second after the
  connection is back, so that the lines the server sends again come before it.
- If the server gives a new seat instead of the old one, the unfinished line is taken away, because its end will
  never come.
- Pause turns the microphone off and the tries go on, so a host's room survives; a conversation already paused
  reconnects the same way, without the microphone. End stops the tries and makes one last connection to
  tell the server, so the room closes at once if the network allows.
- The token lives in the controller's memory only, never in the store, storage, logs or usage events.
- A server without `resumeToken` in `ready` gets no automatic tries: the conversation pauses with the error.

**Screen layout** (Conversation settings, kept in `conversation-preferences.ts` as `screenLayout`) decides
who the transcript is laid out for:

- **Standard** (`reader`, the default): for the phone's owner. Their language is always the large text and
  the other one always the small text, whoever speaks. The speaker's number and color are in the left margin,
  with the name beside them from 1000 px.
- **Shared table** (`table`): both languages at the same size on every line, in the order the languages were
  added: one above the other with a language tag, or in two columns from 600 px. The tag of the language
  that was spoken is colored.
- **Face to face** (`faceToFace`): the far half shows the other language, turned around, with its labels in
  that language. "Mine" is the near half, so changing my language swaps the sides.

`model/table-line.ts` decides what goes in each language's place. A late translation shows "Translating …", a
line without one says that none came, unclear lines have a dotted underline and a label, and words in a third language get a tagged row of their own in the shared table. With one sentence at a time each
language shows one sentence at a time. The demo always plays in Standard.

**From 1000 px** a side panel (`SessionPanel`, 296 px) holds the sound source, the languages, the voice, the people
in the room and the QR code, beside the talk and never over it.

**Start** asks for the microphone in the press itself while the server is still connecting. What is said meanwhile is held on
the phone, at most the last 10 seconds (`model/held-audio.ts`), and sent in order once the server is ready. Nothing is held when
joining someone else's room, because late sound would cut into what the others say, or with hold-to-talk.

**Languages** are in a sheet on a phone and in the side panel on a laptop, and can change during a talk. The 13 in
`SUPPORTED_LANGUAGES` can be added (the recognizer also hears Greek, which the server can't translate), and two always
stay. During a talk the list changes at most once every 5 s (`model/language-changes.ts`), because each change starts or stops
translators. With three or more the app sends `langMap`
(`model/session-languages.ts`): each further language is translated into both languages on screen, but those two are not
translated into it. Someone who reads a third language joins with their own phone. A guest in a room only chooses what they read;
the list of spoken languages is the host's. Where only the server's voice is available, a language it can't speak (Chinese) is
marked "Text only" (`hasVoice` in `src/config/features.ts`). "Applying" shows until the server's
`config_ok`, and the change counts from the next sentence. Translations already on their way still
arrive, except into a language nobody on this phone reads any more. In a room, a line that this phone heard best says "Me".

**A language that isn't in the list** is suggested, never added by itself. "Add Japanese?" floats over the oldest lines
for 20 s after two clear lines of four words or more within 3 minutes. Japanese and Chinese don't space their words, so two
characters count as one. After "Not now", after 20 s without an answer, or when the language was just taken out of the list, it
takes five more such lines. Only the host is asked. A line counts once its translation is there, because only then is it known
whether it may be misheard. The rule is `hearLine` in `model/language-suggestion.ts`; the server takes no part in it.

A line in a language that wasn't in the list when it was said has the language's name under it. In the shared table, face
to face and with one sentence at a time the name is already in the line's header.

**Nothing moves while someone talks.** The newest line has its own space at the bottom (`TalkList`) and grows
down into it. It stays there when it is finished, and steps up once when the next line begins. `useFollow` makes that
step (220 ms, or at once with reduced motion) and only while the reader is within 60 px of the end. Further back
the text stays where it is, and a button counts the sentences that came meanwhile and returns to the newest.

On the web the conversation page is a separate file, so `ConversationOpening` in the root layout shows the connecting
steps from the press of Start until the page has loaded.

**Screen readers** hear each finished line once, in the phone owner's language, and hear when the connection is
lost and when it is back (`TalkAnnouncer`). Words that may still change are not announced.

**Add-ons** (hold to talk, larger text, one sentence full screen, vibrate on translation) are switches in Conversation
settings, kept in `conversation-preferences.ts`. `largerText` makes every line bigger; `largeText` leaves one sentence, filling the screen; the controller reads them per chunk and per
translation. **Present mode** (`/present`) shows the same conversation in landscape for a
mirrored TV or projector: two fixed columns, one per language, both live whatever the screen layout is. Finished lines
are in a softer ink and never fade. The room's QR code is large until the first words and small in the header after that.
`model/present-sizes.ts` scales everything from a 720-pixel-high design. It runs on top of the live screen, so the session never restarts; while
it shows, hold to talk is ignored. Its controls are the live screen's `SessionControls` on a dark
floating bar, so it connects, retries and resumes the same way. A tap on the screen shows or hides
them; they come up by themselves whenever recording stops. **The intro** (Profile → About) is a scripted session: `getIntroLive()` replays
`INTRO_SCRIPT` through the same `open()` as a real conversation, with no server or microphone, and
pauses at its end; resuming plays it again. The mocked `live` area uses the same script player. Turning sideways needs `expo-screen-orientation`, so the native app
allows rotation and the JavaScript side locks portrait at launch.

## API layer: mock or live

Everything the app asks of the server goes through `src/api/`. Screens and the controller see the
typed `Api` from `getApi()`; `EXPO_PUBLIC_API_MOCKS` decides per area whether the `live` or the
`mock` adapter answers, so an area switches to the real server by removing one word.

| Area            | Live adapter calls                                 | Mock does                                             |
| --------------- | -------------------------------------------------- | ----------------------------------------------------- |
| `capabilities`  | `GET /capabilities` (a 404 means streaming only)   | Reports every feature as available                    |
| `auth`          | `/auth/email/*`, `/auth/refresh`, `/auth/logout`   | Apple and Google sign in at once; email code `000000` |
| `profile`       | `GET · PATCH · DELETE /me`                         | One seeded profile                                    |
| `conversations` | `GET /conversations`, `GET · PATCH · DELETE /{id}` | Eight sample records of different lengths, ko↔en      |
| `live`          | The WebSocket (works today)                        | Replays a scripted conversation                       |

- The REST endpoints are the **proposed** contract from the improvement plan; one zod schema per
  response (`src/api/schemas.ts`) is shared by both adapters, so a mock can't drift from it.
- Mocks wait 150–600 ms per call and keep their data in AsyncStorage under `stity.mock.v1`, so a
  record survives a restart. A mocked live session writes each `final` into the mock records as
  it emits it; with `live` real and `conversations` mocked, the real session's finals are recorded
  the same way.
- Nothing on screen says an area is mocked; the app treats sample data as real. Signing in with
  email on mocked `auth` takes the code `000000`. Tests can force mocked calls to fail with
  `setMockFailure`.
- Production refuses mocks: `config/env.ts` throws at startup, and `api/modes.test.ts` checks it.
- Tokens live in the phone's secure storage (`expo-secure-store`). An expired access token is
  refreshed once, and before the WebSocket `start` when it is about to expire. The app signs out
  only when the server refuses the refresh token (401/403); a network error or 5xx keeps the
  tokens and fails the call. A refresh still in flight at sign-out can't write tokens back.
- The live Apple and Google sign-in need their native SDKs, so the live adapter offers email only
  until they are added.

## Telemetry

`services/telemetry.ts` reports uncaught errors and six events with no transcript text in them:
`session_started`, `first_translation_shown` (ms), `session_ended` (duration),
`session_error` (code), `server_speech_fallback` (reason) and `record_opened`. They go to the device log until a crash and analytics
vendor is plugged in with `setTelemetrySink`.

## Speaker names, terms and microphone hints

Speakers are numbered by first appearance on this screen, because the server's first visible label can be
"Speaker 3". The number is only for display: `speakerNumber` on the line is given once and never changes, and
names, `speakerNames` and records stay keyed by the server's label. A saved record is numbered the same way,
from its first paragraph, also in its shared text and action items (`speakerNumbersOf`). The server's meeting notes use its own labels.

When a `final` carries a `speaker` label, tapping it names that speaker on all of their lines. Two
labels given the same name read as one person. Long-pressing a line pins a word from it, with an
optional translation (`source=translation`), and conversation settings lists the pinned terms and the
topic. Names, terms and topic last until the conversation ends.

The server counts speakers from 1 again in a new room, so after a reconnect without `resumed: true` (also
after a phone comes back from the background) "Speaker 1" may be someone else. The app then drops the
names: lines so far keep the name and number they showed and can't be renamed, and later speakers get the next
numbers until the user names them. A server that appends such a session to the same record must give the new speakers
labels the record doesn't have yet, because the names sent afterwards replace the whole list.

A saved record keeps the names. The app sends the whole list with
`PATCH /conversations/{id}` `{"speakerNames": {"Speaker 1": "Minji"}}` as soon as the record exists and
after every change, so a name given before the record existed is saved too, and renaming or clearing
replaces the old one. The server puts each name in `speakers[].name` of the record, next to `label`; the
speaker's `id` is the label from `final`. The transcript, its shared text and the owners of action
items show the name; a speaker without one shows as a number. `RecordNames`
(`model/record-names.ts`) sends one request at a time and tries again after 2, 10 and 30 seconds when
offline, also after End, but not once the app is closed. The server must accept names only from the record's owner, and
a shared room has no record, so nobody can change another person's names. Names are personal data: they
are stored in the record, are deleted with it, and never go in a log, a usage event or a web address.

Names and terms go to the server as `glossary`, at most 32 of 48 characters, names first, and the names
again as `speakerNames`, which the server uses for this person's meeting notes. An edit is
sent 600 ms after the last change, as a `config` with only the changed fields, and every new session
sends them again in `start`. In a room only the host can set them, because the last list sent replaces the
room's.

`{"type":"audio_hint","hint":"move_closer" | "audio_clipping" | ""}` shows a banner
over the top of the transcript for at least 3 seconds, until the hint clears or recording stops.

## Rooms

The server gives every unsaved conversation a short room code in `ready`. Invite in the conversation
header shows it with a QR code and a link to share, and Join room on the home screen enters it on other phones.
The sheet asks `GET /api/v1/rooms/{code}`
on the conversation server first, and stays open with an error unless the room is open, so a bad code
never reaches the conversation screen. That request goes to the WebSocket's host over `http(s)`, not
`EXPO_PUBLIC_API_URL`. The code is then sent as `conversationId` in `start` with `join: true`, so a
room that closed in between is still refused (close code 4404, shown as `errors.roomNotFound`). The
code lives in `room` in the conversation store and is used again on resume. A guest resumes with
`join: true`, so a room that ended meanwhile says so instead of reopening empty with the guest as host.

Inviting or joining makes the conversation shared until it ends. The server mixes every phone's
microphone into one stream, so a shared conversation has no speaker labels: lines show the language
rather than "Me". Translations aren't spoken, because every phone is listening. A room closes when
the last phone leaves.

A guest's middle button is their own microphone instead of pause (`turnMicrophoneOn`, `turnMicrophoneOff`).
Turning it off sends `finish`, so the room no longer waits for this phone's sound. A guest whose microphone is refused or
breaks goes on reading, and a strip says so.

The first phone is the host (방장). Everyone sees who is in the room in conversation settings
(`room-section.tsx`), and the host can turn each mic on or off, turn all mics on or off, and remove
someone. The server enforces this; the phone only reflects it, showing a notice and "Mic off" in
place of Listening. When the host ends the conversation, the room closes for everyone. When their phone
locks, the app goes to the background or the connection drops, the room goes on and keeps their place
for 45 s; after that the person who has been there longest becomes the host.

A saved conversation has no code to share, because its `conversationId` is the id of its record, so
Invite is hidden while saving.

The link is `/join?room=<code>` on the web app, or on `STITY_WEB_URL` when shared from a phone. `src/app/join.tsx` asks which language the visitor reads, without the launch animation, and joins on a tap. **Just read** joins without a
microphone: nothing is asked for and no sound is sent, and every line still arrives. **Speak too** asks for the
microphone in the same press. A phone with a server set in the app adds `&server=<url>`, and a development
build asks before it switches to that server. The installed app opens `stity://join?room=<code>`;
opening the `https` link in the app would need universal links.

## Output modes

| Mode     | Who hears what                                                      |
| -------- | ------------------------------------------------------------------- |
| Speaker  | Every translation through the loudspeaker; one shared phone         |
| Earphone | Only the peer's speech, translated into my language, in my earphone |
| Both     | Peer → my earphone; me → the loudspeaker for the peer               |

The mode defaults to Earphone when a headset is connected at launch.

## Fonts

The phone apps embed the four full Pretendard files in `assets/fonts/`. The web build uses smaller files from
`public/fonts/`: per weight one with the 2,350 common Hangul syllables and Latin (about 250 KB) and one with the rest
(about 860 KB), which the browser loads only when a character needs it. The page never waits for a font.
`python3 scripts/subset_fonts.py` makes them again after a font update; it needs `fonttools`.

## Web hosting

Every push to `main` that touches `mobile/` exports the web build and deploys it to EAS Hosting as
the production alias (`.github/workflows/deploy-web.yml`, which needs the `EXPO_TOKEN` secret). It
is a development build: it starts on `ws://localhost:8765`, takes its server from Profile →
Developer or a `/dev-server?url=…` link, and answers everything but `live` from mocks. By hand:

```bash
npx expo export --platform web
npx eas-cli deploy          # a preview URL; add --prod to move the production alias
```

## Releasing

1. Bump `version` in `app.config.ts` (build numbers are managed remotely by EAS).
2. `pnpm build:prod`, then `eas submit --profile production`.
3. Before the first store release, set `APP_ID` to the real bundle id — it cannot be changed
   once published, and production builds refuse the placeholder `com.anonymous.stitymobile`.
