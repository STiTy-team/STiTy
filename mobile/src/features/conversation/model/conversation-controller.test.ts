import {
  SessionRefusedError,
  type AsrSessionHandlers,
  type FinalMessage,
  type LiveOpenOptions,
  type LiveSession,
  type PartialMessage,
} from '@/api';
import { joinRoom, newRoom } from '@/domain/rooms';
import { MicrophonePermissionError } from '@/services/audio/microphone';
import type { Utterance } from '@/services/speech/speech-player';
import type { ServerSpeechPort } from '@/services/speech/server-tts-engine';

import { AUDIO_HINT_MIN_MS } from './audio-hint';
import {
  CONTEXT_DEBOUNCE_MS,
  GAP_MARK_DELAY_MS,
  ConversationController,
  RECONNECT_PAUSES_MS,
  STABLE_CONNECTION_MS,
  LATE_SPEECH_LIMIT_MS,
  TALK_TAIL_MS,
} from './conversation-controller';
import { HELD_AUDIO_MS } from './held-audio';
import {
  conversationActions,
  selectCanInvite,
  selectIsHost,
  selectMicOff,
  setPresenting,
  useConversationStore,
} from './conversation-store';
import { CLOSING_LINE_LIMIT_MS } from './live-lines';
import { speakerNameOf } from './transcript';
import type {
  AudioOutputPort,
  MicrophonePort,
  ServerMonitorPort,
  SessionPreferences,
  SpeechPort,
} from './ports';

const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

const flush = () => new Promise<void>((resolve) => setImmediate(resolve));

const deferred = <T = void>() => {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
};

const SERVER_CODE = 'SRV234';

type FakeSession = LiveSession & {
  isOpen: boolean;
  close: jest.Mock<Promise<void>, []>;
  configure: jest.Mock;
  setRecording: jest.Mock;
  setContext: jest.Mock;
  sendAudio: jest.Mock;
  logSpeech: jest.Mock;
  setMic: jest.Mock;
  setAllMics: jest.Mock;
  removeParticipant: jest.Mock;
};

const fakeSession = (conversationId: string | null, roomCode: string | null): FakeSession => {
  const session: FakeSession = {
    conversationId,
    roomCode: conversationId ? null : roomCode,
    participantId: 'me',
    speech: false,
    shortens: false,
    hurries: false,
    endsLines: true,
    resumeToken: null,
    resumed: false,
    audioReceived: 0,
    speak: jest.fn(),
    shorten: jest.fn(),
    hurried: jest.fn(),
    stopSpeaking: jest.fn(),
    setMic: jest.fn(),
    setAllMics: jest.fn(),
    removeParticipant: jest.fn(),
    isOpen: true,
    close: jest.fn(async () => {
      session.isOpen = false;
    }),
    configure: jest.fn(),
    setRecording: jest.fn(),
    setContext: jest.fn(),
    sendAudio: jest.fn(),
    finishSpeaking: jest.fn(),
    endLine: jest.fn(),
    stepAway: jest.fn(() => {
      session.isOpen = false;
    }),
    logSpeech: jest.fn(),
  };
  return session;
};

type Overrides = {
  preferences?: Partial<SessionPreferences>;
  ready?: boolean;
  /** What the server answers in `ready`. */
  conversationId?: string | null;
  speech?: boolean;
  /** The server keeps seats, as a new one does. */
  seats?: boolean;
};

const setup = (overrides: Overrides = {}) => {
  let onChunk!: (pcm: ArrayBuffer) => void;
  let onMicrophoneFailure!: (error: Error) => void;
  const sessions: FakeSession[] = [];
  const handlers: AsrSessionHandlers[] = [];

  const open = (options: LiveOpenOptions) => {
    handlers.push(options.handlers);
    const session = fakeSession(
      options.save ? (options.conversationId ?? overrides.conversationId ?? null) : null,
      options.room?.code ?? SERVER_CODE,
    );
    session.speech = overrides.speech ?? false;
    if (overrides.seats) {
      session.resumeToken = options.resume?.token ?? `token-${sessions.length + 1}`;
      session.resumed = options.resume !== undefined;
    }
    sessions.push(session);
    return session;
  };
  const openSession = jest.fn(async (options: LiveOpenOptions): Promise<LiveSession> =>
    open(options),
  );
  const openIntro = jest.fn(async (options: LiveOpenOptions): Promise<LiveSession> =>
    open(options),
  );

  const microphone = {
    start: jest.fn(async () => {}),
    stop: jest.fn(),
  } satisfies MicrophonePort;
  const serverEvents = {
    onSpeech: jest.fn(),
    onSpeechFailed: jest.fn(),
    onShortened: jest.fn(),
    onDisconnected: jest.fn(),
  };
  const speech = {
    enqueue: jest.fn(),
    stop: jest.fn(),
    server: serverEvents,
  } satisfies SpeechPort;
  let speechServer!: ServerSpeechPort;
  let onSpeaking!: (utterances: readonly Utterance[]) => void;
  const monitor = {
    waitUntilReady: jest.fn(async () => overrides.ready ?? true),
    start: jest.fn(),
    stop: jest.fn(),
  } satisfies ServerMonitorPort;
  const output = { route: jest.fn(), release: jest.fn() } satisfies AudioOutputPort;
  const track = jest.fn();
  const saveSpeakerNames = jest.fn(async () => {});
  const feedback = { translationArrived: jest.fn() };
  const preferences: SessionPreferences = {
    myLanguage: 'en',
    peerLanguage: 'ko',
    outputMode: 'speaker',
    muted: false,
    serverVoice: false,
    holdToTalk: false,
    vibrate: false,
    saveRequested: true,
    serverRecording: false,
    ...overrides.preferences,
    languages: overrides.preferences?.languages ?? [
      overrides.preferences?.myLanguage ?? 'en',
      overrides.preferences?.peerLanguage ?? 'ko',
    ],
  };

  const controller = new ConversationController({
    monitor,
    openSession,
    openIntro,
    output,
    preferences: () => preferences,
    device: () => ({ platform: 'ios', headset: true }),
    onCapacity: jest.fn(),
    saveSpeakerNames,
    track,
    feedback,
    createMicrophone: (options) => {
      onChunk = options.onChunk;
      onMicrophoneFailure = options.onFailure;
      return microphone;
    },
    createSpeechPlayer: (_onSpoken, server, speaking) => {
      speechServer = server;
      onSpeaking = speaking;
      return speech;
    },
  });

  return {
    controller,
    sessions,
    session: () => sessions[sessions.length - 1]!,
    microphone,
    speech,
    speechServer,
    speaking: (...utterances: Utterance[]) => onSpeaking(utterances),
    monitor,
    output,
    openSession,
    openIntro,
    saveSpeakerNames,
    track,
    feedback,
    preferences,
    handlers: () => handlers[handlers.length - 1]!,
    sendChunk: (pcm: ArrayBuffer) => onChunk(pcm),
    failMicrophone: () => onMicrophoneFailure(new Error('gone')),
  };
};

const phase = () => useConversationStore.getState().phase;

beforeEach(() => {
  conversationActions.reset();
  conversationActions.setPhase('idle');
  setPresenting(false);
});

describe('rooms', () => {
  it('joins by code without saving, and opens the same room again on resume', async () => {
    const { controller, openSession, session } = setup();
    await controller.start({ room: joinRoom('ABC234') });

    expect(openSession.mock.calls[0]![0]).toMatchObject({
      room: { code: 'ABC234', joining: true },
      save: false,
    });

    session().isOpen = false;
    controller.pause();
    await controller.resume();

    expect(openSession.mock.calls[1]![0]).toMatchObject({
      room: { code: 'ABC234', joining: false },
    });
  });

  it('never speaks translations aloud in a room', async () => {
    const { controller, handlers, speech } = setup();
    await controller.start();
    controller.invite();

    handlers().onFinal({ type: 'final', original: 'hi', translation: '안녕', language: 'en' });

    expect(useConversationStore.getState().entries).toHaveLength(1);
    expect(speech.enqueue).not.toHaveBeenCalled();
  });

  it('says the server is full, and can start once a spot opens', async () => {
    const { controller, openSession } = setup();
    openSession.mockRejectedValueOnce(new SessionRefusedError('server_full', 'server_full'));
    await controller.start();

    expect(useConversationStore.getState()).toMatchObject({ phase: 'failed', error: 'serverFull' });

    await controller.start();

    expect(useConversationStore.getState()).toMatchObject({ phase: 'recording', error: null });
  });

  it('reports a code the server refuses, and retries in the same room', async () => {
    const { controller, openSession } = setup();
    openSession.mockRejectedValueOnce(
      new SessionRefusedError('conversation_not_found', 'conversation_not_found'),
    );
    await controller.start({ room: joinRoom('ABC234') });

    expect(useConversationStore.getState().error).toBe('roomNotFound');

    await controller.start();

    expect(openSession.mock.calls[1]![0]).toMatchObject({ room: { code: 'ABC234' } });
  });

  it('forgets the room when the conversation ends', async () => {
    const { controller } = setup();
    await controller.start();

    controller.end();

    expect(useConversationStore.getState().room).toBeNull();
  });

  it('keeps the code the server issues, unshared and spoken until inviting', async () => {
    const { controller, openSession, handlers, speech } = setup({
      preferences: { saveRequested: false },
    });
    await controller.start();

    expect(openSession.mock.calls[0]![0]).toMatchObject({
      room: { code: null, joining: false, shared: false },
      save: false,
    });
    expect(useConversationStore.getState().room?.code).toBe(SERVER_CODE);
    expect(selectCanInvite(useConversationStore.getState())).toBe(true);

    handlers().onFinal({ type: 'final', original: 'hi', translation: '안녕', language: 'en' });
    expect(speech.enqueue).toHaveBeenCalledTimes(1);
    speech.stop.mockClear();

    controller.invite();

    expect(useConversationStore.getState().room?.shared).toBe(true);
    expect(speech.stop).toHaveBeenCalled();
  });

  it('has nothing to invite with while saving', async () => {
    const { controller } = setup({ conversationId: 'record-1' });
    await controller.start();

    expect(useConversationStore.getState().room?.code).toBeNull();
    expect(selectCanInvite(useConversationStore.getState())).toBe(false);
  });

  it('stops saving a resumed session once it has been shared', async () => {
    const { controller, openSession, session } = setup({ preferences: { saveRequested: false } });
    await controller.start();
    controller.invite();

    session().isOpen = false;
    controller.pause();
    await controller.resume();

    expect(openSession.mock.calls[1]![0]).toMatchObject({ save: false });
  });

  const roster = (hostId: string, ...canSpeak: boolean[]) => ({
    type: 'room' as const,
    hostId,
    participants: canSpeak.map((speaks, index) => ({
      id: index === 0 ? 'me' : `p${index}`,
      number: index + 1,
      canSpeak: speaks,
    })),
  });

  it('marks the host and treats someone joining as shared', async () => {
    const { controller, handlers } = setup({ preferences: { saveRequested: false } });
    await controller.start();

    handlers().onRoom(roster('me', true));
    expect(selectIsHost(useConversationStore.getState())).toBe(true);
    expect(useConversationStore.getState().room?.shared).toBe(false);

    handlers().onRoom(roster('me', true, true));
    expect(useConversationStore.getState().room?.shared).toBe(true);
  });

  it('sends no audio while the host has this mic off, and again once it is on', async () => {
    const { controller, handlers, sendChunk, session } = setup();
    await controller.start({ room: joinRoom('ABC234') });

    handlers().onRoom(roster('host', false, true));
    expect(selectMicOff(useConversationStore.getState())).toBe(true);
    sendChunk(new ArrayBuffer(8));
    expect(session().sendAudio).not.toHaveBeenCalled();

    handlers().onRoom(roster('host', true, true));
    sendChunk(new ArrayBuffer(8));
    expect(session().sendAudio).toHaveBeenCalledTimes(1);
  });

  it('tells the server which device this is, on every connection', async () => {
    const { controller, openSession } = setup();
    await controller.start();

    expect(openSession.mock.calls[0]![0]).toMatchObject({
      device: { platform: 'ios', headset: true },
    });
  });

  it('passes the host actions to the session', async () => {
    const { controller, session } = setup();
    await controller.start({ room: joinRoom('ABC234') });

    controller.setMic('p1', false);
    controller.setAllMics(true);
    controller.removeParticipant('p1');

    expect(session().setMic).toHaveBeenCalledWith('p1', false);
    expect(session().setAllMics).toHaveBeenCalledWith(true);
    expect(session().removeParticipant).toHaveBeenCalledWith('p1');
  });

  it.each([
    ['removed_from_room', 'removedFromRoom'],
    ['room_ended', 'roomEnded'],
  ])('pauses and forgets the room when closed with %s', async (reason, error) => {
    const { controller, handlers } = setup();
    await controller.start({ room: joinRoom('ABC234') });

    handlers().onLost(reason);

    expect(useConversationStore.getState()).toMatchObject({ error, room: null, roster: null });
  });

  it('has no room in a demo', async () => {
    const { controller } = setup();
    await controller.start({ demo: true });

    expect(useConversationStore.getState().room).toBeNull();
  });
});

describe('reading without a microphone', () => {
  const store = () => useConversationStore.getState();
  const join = async (reading: boolean, prepare?: (test: ReturnType<typeof setup>) => void) => {
    const test = setup({ seats: true });
    prepare?.(test);
    await test.controller.start({ room: joinRoom('ABC234'), reading });
    return test;
  };
  const refuse = ({ microphone }: ReturnType<typeof setup>) =>
    microphone.start.mockRejectedValueOnce(new MicrophonePermissionError('no'));

  it('joins and shows every line, and never touches the microphone', async () => {
    const { microphone, handlers, output } = await join(true);
    handlers().onFinal({ type: 'final', original: 'Hi', translation: '안녕', language: 'en' });
    expect(microphone.start).not.toHaveBeenCalled();
    expect(output.route).not.toHaveBeenCalled();
    expect(store()).toMatchObject({ phase: 'recording', reading: true, entries: [{ text: 'Hi' }] });
  });

  it('reads on when the microphone is refused, and says so', async () => {
    const { handlers } = await join(false, refuse);
    expect(store()).toMatchObject({
      phase: 'recording',
      reading: true,
      microphoneRefused: true,
      error: null,
    });
    handlers().onFinal({ type: 'final', original: 'Hi', translation: '안녕', language: 'en' });
    expect(store().entries).toHaveLength(1);
  });

  it('turns the microphone on and off in the middle, and tells the server when it goes off', async () => {
    const { controller, microphone, session, sendChunk } = await join(true);
    await controller.turnMicrophoneOn();
    sendChunk(new ArrayBuffer(8));
    expect(store()).toMatchObject({ reading: false, readiness: { microphone: true } });
    expect(session().sendAudio).toHaveBeenCalledTimes(1);

    controller.turnMicrophoneOff();
    expect(microphone.stop).toHaveBeenCalled();
    expect(session().finishSpeaking).toHaveBeenCalledTimes(1);
    expect(store()).toMatchObject({
      phase: 'recording',
      reading: true,
      microphoneRefused: false,
      readiness: { microphone: false },
    });
  });

  it('keeps reading when a microphone is refused or breaks later', async () => {
    const test = await join(true);
    refuse(test);
    await test.controller.turnMicrophoneOn();
    expect(store()).toMatchObject({ reading: true, microphoneRefused: true });

    await test.controller.turnMicrophoneOn();
    expect(store()).toMatchObject({ reading: false, microphoneRefused: false });
    test.failMicrophone();
    expect(store()).toMatchObject({ phase: 'recording', reading: true, microphoneRefused: true });
  });

  it('stays a reader through the background, and leaves no mark for a lost connection', async () => {
    const { controller, microphone, handlers } = await join(true);
    controller.enterBackground();
    controller.enterForeground();
    await flush();
    expect(store()).toMatchObject({ phase: 'recording', reading: true });
    jest.useFakeTimers();
    handlers().onLost();
    await jest.advanceTimersByTimeAsync(GAP_MARK_DELAY_MS + 1_000);
    jest.useRealTimers();
    expect(store()).toMatchObject({ phase: 'recording', events: [] });
    expect(microphone.start).not.toHaveBeenCalled();
  });

  it('asks the microphone in the press, before the room is known to be open', async () => {
    const { controller, microphone } = setup();
    controller.prepareMicrophone();
    expect(microphone.start).toHaveBeenCalledTimes(1);
    controller.releaseMicrophone();
    expect(microphone.stop).toHaveBeenCalledTimes(1);
  });

  it('keeps a host who loses the microphone from reading silently', async () => {
    const { controller, failMicrophone } = setup();
    await controller.start();
    failMicrophone();
    expect(store()).toMatchObject({ phase: 'paused', reading: false });
  });
});

describe('ConversationController', () => {
  it('starts a session: hands the socket over from the monitor, opens, captures, routes', async () => {
    const { controller, openSession, microphone, monitor, output } = setup();

    const starting = controller.start();
    expect(phase()).toBe('starting');
    await starting;

    expect(monitor.stop).toHaveBeenCalled();
    expect(openSession).toHaveBeenCalledWith(
      expect.objectContaining({
        languages: { lang: 'en', targetLang: 'ko', langMap: {} },
        save: true,
        conversationId: null,
      }),
    );
    expect(microphone.start).toHaveBeenCalled();
    expect(output.route).toHaveBeenCalledWith('speaker');
    expect(phase()).toBe('recording');
  });

  it('says what of the start is done, and counts the microphone from its first sound', async () => {
    const { controller, microphone, sendChunk } = setup();
    const readiness = () => useConversationStore.getState().readiness;
    const started = controller.start();
    expect(phase()).toBe('starting');
    expect(readiness()).toEqual({ server: false, microphone: false });
    expect(microphone.start).toHaveBeenCalledTimes(1);
    await started;
    expect(readiness()).toEqual({ server: true, microphone: false });
    sendChunk(new ArrayBuffer(8));
    expect(readiness().microphone).toBe(true);
    controller.pause();
    expect(readiness()).toEqual({ server: true, microphone: false });
  });

  describe('sound from before the server is ready', () => {
    const chunk = (id: number, bytes = 3_200) => {
      const pcm = new ArrayBuffer(bytes);
      new Uint8Array(pcm)[0] = id;
      return pcm;
    };
    const waiting = async (overrides: Overrides = {}) => {
      const test = setup(overrides);
      const ready = deferred<boolean>();
      test.monitor.waitUntilReady.mockReturnValueOnce(ready.promise);
      return { ...test, ready };
    };
    const sentTo = (session: FakeSession) =>
      session.sendAudio.mock.calls.map(([pcm]) => new Uint8Array(pcm as ArrayBuffer)[0]);

    it('is held, and sent in order once it is', async () => {
      const { controller, microphone, ready, sendChunk, session } = await waiting();
      const starting = controller.start();
      expect(microphone.start).toHaveBeenCalledTimes(1);
      [1, 2, 3].forEach((id) => sendChunk(chunk(id)));
      ready.resolve(true);
      await starting;
      sendChunk(chunk(4));
      expect(sentTo(session())).toEqual([1, 2, 3, 4]);
    });

    it('keeps only the last 20 seconds', async () => {
      const { controller, ready, sendChunk, session } = await waiting();
      const starting = controller.start();
      for (let id = 1; id <= 230; id += 1) sendChunk(chunk(id));
      ready.resolve(true);
      await starting;
      expect(sentTo(session())).toEqual(Array.from({ length: 200 }, (_, index) => index + 31));
    });

    it('is not sent into someone else’s room, or without the button held', async () => {
      const guest = await waiting();
      const joining = guest.controller.start({ room: joinRoom('ABC234') });
      guest.sendChunk(chunk(1));
      guest.ready.resolve(true);
      await joining;
      expect(guest.session().sendAudio).not.toHaveBeenCalled();
      guest.controller.end();

      const holding = await waiting({ preferences: { holdToTalk: true } });
      const starting = holding.controller.start();
      holding.sendChunk(chunk(1));
      holding.ready.resolve(true);
      await starting;
      expect(holding.session().sendAudio).not.toHaveBeenCalled();
    });

    it('is forgotten when the start fails', async () => {
      const { controller, ready, sendChunk, session } = await waiting();
      const failing = controller.start();
      sendChunk(chunk(1));
      ready.resolve(false);
      await failing;
      expect(phase()).toBe('failed');
      await controller.start();
      expect(session().sendAudio).not.toHaveBeenCalled();
    });

    it('survives trying again, which drops the connection that hangs', async () => {
      const { controller, openSession, microphone, sendChunk, sessions } = setup();
      const hanging = deferred<LiveSession>();
      openSession.mockImplementationOnce(() => hanging.promise);
      void controller.start();
      await flush();
      sendChunk(chunk(1));
      controller.tryAgain();
      await flush();
      const late = fakeSession(null, null);
      hanging.resolve(late);
      await flush();
      expect(late.close).toHaveBeenCalled();
      expect(phase()).toBe('recording');
      expect(sentTo(sessions[0]!)).toEqual([1]);
      expect(microphone.stop).not.toHaveBeenCalled();
    });

    it('a refused microphone fails at once, without waiting for the server', async () => {
      const { controller, microphone, ready, openSession } = await waiting();
      microphone.start.mockRejectedValueOnce(new MicrophonePermissionError('denied'));
      await controller.start();
      expect(useConversationStore.getState()).toMatchObject({
        phase: 'failed',
        error: 'microphoneDenied',
      });
      ready.resolve(true);
      await flush();
      expect(openSession).not.toHaveBeenCalled();
    });
  });

  describe('changing the languages', () => {
    const final = (fields: object) => ({
      type: 'final' as const,
      original: '',
      translation: '',
      language: 'en',
      ...fields,
    });
    const applying = () => useConversationStore.getState().applyingLanguages;
    const threeLanguages = { ko: ['en'], en: ['ko'], ja: ['ko', 'en'] };
    const korean = {
      languages: ['ko', 'en'] as const,
      myLanguage: 'ko' as const,
      peerLanguage: 'en' as const,
    };

    it('says it is applying until the server answers this change, not an earlier one', async () => {
      const { controller, session, handlers, preferences } = setup({ preferences: korean });
      await controller.start();
      handlers().onFinal(
        final({
          original: 'Hi',
          pending: true,
          segmentId: '1',
          targetLang: 'ko',
          commitReason: 'dot',
        }),
      );
      expect(useConversationStore.getState().entries[0]!.pending).toBe(true);

      preferences.languages = ['ko', 'en', 'ja'];
      controller.applyLanguages();
      expect(session().configure).toHaveBeenCalledWith({
        lang: 'ko',
        targetLang: 'en',
        langMap: threeLanguages,
      });
      const answer = { type: 'config_ok' as const, lang: 'ko', targetLang: 'en' };
      handlers().onConfigured?.({ ...answer, langMap: {} });
      expect(applying()).toBe(true);
      handlers().onConfigured?.({ ...answer, langMap: threeLanguages });
      expect(applying()).toBe(false);
    });

    it('keeps waiting for a translation that is on its way, unless nobody reads it now', async () => {
      const { controller, handlers, preferences } = setup({
        preferences: { ...korean, languages: ['ko', 'en', 'ja'] },
      });
      await controller.start();
      const english = { original: 'Hi', segmentId: '1', targetLang: 'ko' };
      const mine = { original: '안녕', language: 'ko', segmentId: '2', targetLang: 'en' };
      handlers().onFinal(final({ ...english, pending: true }));
      handlers().onFinal(final({ ...mine, pending: true }));

      preferences.languages = ['ko', 'ja'];
      preferences.peerLanguage = 'ja';
      controller.applyLanguages();
      handlers().onConfigured?.({ type: 'config_ok', lang: 'ko', targetLang: 'ja', langMap: {} });
      const entries = () => useConversationStore.getState().entries;
      expect(entries().map(({ pending }) => Boolean(pending))).toEqual([true, false]);

      handlers().onFinal(final({ ...english, translation: '안녕하세요' }));
      expect(entries()).toHaveLength(2);
      expect(entries()[0]).toMatchObject({ translation: '안녕하세요' });
      expect(entries()[0]!.pending).toBeFalsy();
    });

    it('does not wait for a second translation of a line begun before the language was added', async () => {
      const { controller, handlers, preferences } = setup({ preferences: korean });
      await controller.start();
      const japanese = { language: 'ja', targetLang: 'ko', translation: '좋은 아침' };
      handlers().onPartial({ type: 'partial', text: 'おはよう', language: 'ja', seq: 1 });
      preferences.languages = ['ko', 'en', 'ja'];
      controller.applyLanguages();
      handlers().onConfigured?.({
        type: 'config_ok',
        lang: 'ko',
        targetLang: 'en',
        langMap: threeLanguages,
      });
      handlers().onFinal(final({ ...japanese, original: 'おはよう', segmentId: '1' }));
      const entries = () => useConversationStore.getState().entries;
      expect(entries()[0]!.otherTranslations).toBeUndefined();
      handlers().onFinal(
        final({
          ...japanese,
          original: 'おはよう',
          segmentId: '1',
          targetLang: 'en',
          translation: 'Morning',
        }),
      );
      expect(entries()[0]!.otherTranslations).toEqual([{ language: 'en', text: 'Morning' }]);

      handlers().onPartial({ type: 'partial', text: 'では', language: 'ja', seq: 2 });
      handlers().onFinal(final({ ...japanese, original: 'では', segmentId: '2' }));
      expect(entries()[1]!.otherTranslations).toEqual([
        expect.objectContaining({ language: 'en', pending: true }),
      ]);
    });

    it('sends a change made while the session was opening', async () => {
      const { controller, openSession, preferences } = setup({ preferences: korean });
      const late = fakeSession(null, null);
      openSession.mockImplementationOnce(async () => {
        preferences.languages = ['ko', 'en', 'ja'];
        return late;
      });
      await controller.start();
      expect(late.configure).toHaveBeenCalledWith(
        expect.objectContaining({ langMap: threeLanguages }),
      );
    });

    it('waits for both translations of a third language, whichever comes first', async () => {
      const { controller, handlers } = setup({
        preferences: { ...korean, languages: ['ko', 'en', 'ja'] },
      });
      await controller.start();
      const line = { language: 'ja', original: 'おはよう', segmentId: '7' };
      handlers().onFinal(final({ ...line, targetLang: 'en', translation: 'Good morning' }));
      const entry = () => useConversationStore.getState().entries[0]!;
      expect(entry().otherTranslations).toEqual([
        expect.objectContaining({ language: 'ko', pending: true }),
      ]);
      handlers().onFinal(final({ ...line, targetLang: 'ko', translation: '', pending: true }));
      expect(entry().otherTranslations![0]!.pending).toBe(true);
      handlers().onFinal(final({ ...line, targetLang: 'ko', translation: '좋은 아침' }));
      expect(useConversationStore.getState().entries).toHaveLength(1);
      expect(entry()).toMatchObject({ translation: 'Good morning', text: 'おはよう' });
      expect(entry().otherTranslations![0]).toMatchObject({ language: 'ko', text: '좋은 아침' });
      expect(entry().otherTranslations![0]!.pending).toBeFalsy();
    });

    it('suggests a language that is spoken twice, and only to the host', async () => {
      const french = { language: 'fr', targetLang: 'ko', translation: '커피 한 잔 주세요' };
      const say = (handlers: () => AsrSessionHandlers, segmentId: string, fields = {}) =>
        handlers().onFinal(
          final({ ...french, original: `Je voudrais un café ${segmentId}`, segmentId, ...fields }),
        );
      const suggested = () => useConversationStore.getState().suggestedLanguage;

      const { controller, handlers, preferences } = setup({ preferences: korean });
      await controller.start();
      say(handlers, '1', { translation: '', pending: true });
      say(handlers, '1', { unclear: true });
      say(handlers, '2');
      say(handlers, '3', { translation: '', pending: true });
      expect(suggested()).toBeNull();
      say(handlers, '3');
      expect(suggested()).toBe('fr');
      expect(preferences.languages).toEqual(['ko', 'en']);

      preferences.languages = ['ko', 'en', 'fr'];
      controller.applyLanguages();
      expect(suggested()).toBeNull();
      controller.end();

      const guest = setup({ preferences: korean });
      await guest.controller.start({ room: joinRoom('ABC234') });
      say(guest.handlers, '1');
      say(guest.handlers, '2');
      expect(suggested()).toBeNull();
    });

    it('counts a line once whose translation comes in two parts', async () => {
      const { controller, handlers } = setup({ preferences: korean });
      await controller.start();
      const line = { language: 'fr', targetLang: 'ko', segmentId: '1' };
      const original = 'Je voudrais un café';
      handlers().onFinal(
        final({ ...line, original: '', translation: '커피', commitReason: 'early' }),
      );
      handlers().onFinal(final({ ...line, original, translation: '', pending: true }));
      handlers().onFinal(final({ ...line, original, translation: '한 잔 주세요' }));
      expect(useConversationStore.getState().entries).toHaveLength(1);
      expect(useConversationStore.getState().suggestedLanguage).toBeNull();
    });

    it('marks a line in a language outside the list, and keeps the mark', async () => {
      const { controller, handlers, preferences } = setup({ preferences: korean });
      await controller.start();
      const say = (language: string) =>
        handlers().onFinal(final({ original: language, translation: '말', language }));
      say('ja');
      say('en');
      say('auto');
      preferences.languages = ['ko', 'en', 'ja'];
      controller.applyLanguages();
      say('ja');
      const { entries } = useConversationStore.getState();
      expect(entries.map(({ unexpected }) => Boolean(unexpected))).toEqual([
        true,
        false,
        false,
        false,
      ]);
    });

    it('marks the lines this phone heard best, in a room with others', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      const { participantId } = useConversationStore.getState();
      const me = participantId ?? 'me';
      conversationActions.setParticipantId(me);
      const sources = [{ participantId: me }, { participantId: 'other' }];
      handlers().onFinal(final({ original: 'alone', translation: '혼자', sources }));
      const person = (id: string, number: number) => ({ id, number, canSpeak: true });
      handlers().onRoom({
        type: 'room',
        hostId: me,
        participants: [person(me, 1), person('other', 2)],
      });
      handlers().onFinal(final({ original: 'mine', translation: '나', sources }));
      handlers().onFinal(
        final({ original: 'theirs', translation: '남', sources: [...sources].reverse() }),
      );
      const { entries } = useConversationStore.getState();
      expect(entries.map(({ mine }) => Boolean(mine))).toEqual([false, true, false]);
    });
  });

  it('starts once when Start is pressed twice', async () => {
    const { controller, openSession } = setup();
    await Promise.all([controller.start(), controller.start()]);
    expect(openSession).toHaveBeenCalledTimes(1);
  });

  it('refuses identical languages without touching the network', async () => {
    const { controller, openSession } = setup({ preferences: { peerLanguage: 'en' } });

    await controller.start();

    expect(openSession).not.toHaveBeenCalled();
    expect(useConversationStore.getState()).toMatchObject({
      phase: 'failed',
      error: 'sameLanguage',
    });
  });

  it('reports an unreachable server and keeps monitoring', async () => {
    const { controller, openSession, monitor } = setup({ ready: false });

    await controller.start();

    expect(openSession).not.toHaveBeenCalled();
    expect(monitor.start).toHaveBeenCalled();
    expect(useConversationStore.getState()).toMatchObject({
      phase: 'failed',
      error: 'serverUnreachable',
    });
  });

  it('maps a denied microphone, releases the socket, and Retry starts again', async () => {
    const { controller, session, microphone, openSession, output } = setup();
    microphone.start.mockRejectedValueOnce(new MicrophonePermissionError('denied'));

    await controller.start();

    expect(session().close).toHaveBeenCalled();
    expect(output.release).toHaveBeenCalled();
    expect(useConversationStore.getState()).toMatchObject({
      phase: 'failed',
      error: 'microphoneDenied',
    });

    await controller.start();
    expect(openSession).toHaveBeenCalledTimes(2);
    expect(phase()).toBe('recording');
  });

  it('streams audio only while recording', async () => {
    const { controller, session, sendChunk } = setup();
    const chunk = new ArrayBuffer(3200);

    sendChunk(chunk);
    await controller.start();
    sendChunk(chunk);
    expect(session().sendAudio).toHaveBeenCalledTimes(1);

    controller.pause();
    sendChunk(chunk);
    expect(session().sendAudio).toHaveBeenCalledTimes(1);
  });

  it('turns a partial into a final in place and speaks the server translation', async () => {
    const { controller, speech, handlers } = setup();
    await controller.start();

    handlers().onPartial({ type: 'partial', text: '안녕', language: 'Korean' });
    expect(useConversationStore.getState().partial).toMatchObject({
      text: '안녕',
      language: 'ko',
    });

    handlers().onFinal({
      type: 'final',
      original: '안녕하세요',
      translation: 'Hello',
      language: 'ko',
    });

    const { entries, partial } = useConversationStore.getState();
    expect(partial).toBeNull();
    expect(entries).toEqual([
      expect.objectContaining({
        language: 'ko',
        text: '안녕하세요',
        translation: 'Hello',
      }),
    ]);
    expect(speech.enqueue).toHaveBeenCalledWith({
      text: 'Hello',
      language: 'en',
      route: 'speaker',
    });
  });

  it('marks the line being read aloud, from its first piece until the voice stops', async () => {
    const { controller, speech, handlers, speaking } = setup();
    await controller.start();
    const message = { type: 'final' as const, language: 'ko', targetLang: 'en', segmentId: '1' };
    handlers().onPartial({ type: 'partial', text: '어제', language: 'ko' });
    handlers().onFinal({
      ...message,
      original: '',
      translation: 'Yesterday',
      commitReason: 'early',
    });
    const spoken = () => speech.enqueue.mock.calls.map(([utterance]) => utterance);
    speaking(spoken()[0]!);
    const { partial, speakingLines } = useConversationStore.getState();
    expect(speakingLines).toEqual([partial!.lineId]);

    handlers().onFinal({ ...message, original: '어제 갔어요', translation: 'I went.' });
    speaking(spoken()[1]!);
    expect(useConversationStore.getState().speakingLines).toEqual([
      useConversationStore.getState().entries[0]!.lineId,
    ]);
    speaking();
    expect(useConversationStore.getState().speakingLines).toEqual([]);
  });

  it('shows a final without a translation as said and does not speak it', async () => {
    const { controller, speech, handlers } = setup();
    await controller.start();

    handlers().onFinal({ type: 'final', original: 'Hello', translation: '', language: 'en' });

    expect(useConversationStore.getState().entries).toEqual([
      expect.objectContaining({ text: 'Hello', translation: '' }),
    ]);
    expect(speech.enqueue).not.toHaveBeenCalled();
  });

  it('stays silent when muted', async () => {
    const { controller, speech, handlers } = setup({ preferences: { muted: true } });
    await controller.start();

    handlers().onFinal({ type: 'final', original: 'Hi', translation: '안녕', language: 'en' });

    expect(speech.enqueue).not.toHaveBeenCalled();
  });

  it('offers the server voice only when the session has one and the user wants it', async () => {
    const without = setup({ preferences: { serverVoice: true } });
    await without.controller.start();
    expect(without.speechServer.isAvailable()).toBe(false);
    expect(useConversationStore.getState().serverSpeech).toBe(false);
    without.controller.end();

    const { controller, speechServer, preferences, session } = setup({ speech: true });
    expect(speechServer.isAvailable()).toBe(false);
    await controller.start();
    expect(useConversationStore.getState().serverSpeech).toBe(true);
    expect(speechServer.isAvailable()).toBe(false);
    preferences.serverVoice = true;
    expect(speechServer.isAvailable()).toBe(true);

    const request = { utteranceId: '1', text: 'Hi', language: 'en', rate: 1.15 };
    speechServer.speak(request);
    speechServer.stopSpeaking();
    expect(session().speak).toHaveBeenCalledWith(request);
    expect(session().stopSpeaking).toHaveBeenCalledTimes(1);
  });

  it('routes server speech, passes the speaker on, and reports a lost connection', async () => {
    const { controller, speech, handlers, speechServer } = setup({
      speech: true,
      preferences: { serverVoice: true },
    });
    await controller.start();
    handlers().onFinal({
      type: 'final',
      original: '안녕하세요',
      translation: 'Hello',
      language: 'ko',
      speaker: 'Speaker 2',
    });
    expect(speech.enqueue).toHaveBeenCalledWith({
      text: 'Hello',
      language: 'en',
      route: 'speaker',
      speaker: 'Speaker 2',
    });

    const chunk = {
      type: 'speech' as const,
      utteranceId: '1',
      seq: 0,
      last: true,
      sampleRate: 24_000,
      audio: '',
    };
    const on = handlers();
    on.onSpeech?.(chunk);
    on.onSpeechFailed?.({ type: 'speech_failed', utteranceId: '1', reason: 'busy' });
    expect(speech.server.onSpeech).toHaveBeenCalledWith(chunk);
    expect(speech.server.onSpeechFailed).toHaveBeenCalledTimes(1);

    speech.stop.mockClear();
    on.onLost();
    expect(speech.stop).toHaveBeenCalled();
    expect(speech.server.onDisconnected).toHaveBeenCalledTimes(1);
    expect(speechServer.isAvailable()).toBe(false);
    on.onSpeech?.(chunk);
    expect(speech.server.onSpeech).toHaveBeenCalledTimes(1);
  });

  it('sends a language change to the running session', async () => {
    const { controller, session, preferences } = setup();
    await controller.start();

    preferences.myLanguage = 'ja';
    preferences.languages = ['ja', 'ko'];
    controller.applyLanguages();

    expect(session().configure).toHaveBeenCalledWith({ lang: 'ja', targetLang: 'ko', langMap: {} });
  });

  it('asks the server to record from the start when server recording is on', async () => {
    const { controller, openSession } = setup({ preferences: { serverRecording: true } });
    await controller.start();

    expect(openSession).toHaveBeenCalledWith(expect.objectContaining({ recording: true }));
  });

  it('switches server recording on the running session', async () => {
    const { controller, session, preferences } = setup();
    await controller.start();

    preferences.serverRecording = true;
    controller.applyServerRecording();

    expect(session().setRecording).toHaveBeenCalledWith(true);
  });

  it('ends: closes the socket, restores audio, clears the transcript, resumes monitoring', async () => {
    const { controller, session, output, monitor, handlers, track } = setup();
    await controller.start();
    handlers().onFinal({ type: 'final', original: 'Hi', translation: '안녕', language: 'en' });

    const ended = controller.end();

    expect(ended).toEqual({ conversationId: null, sentences: 1 });
    expect(session().close).toHaveBeenCalled();
    expect(output.release).toHaveBeenCalled();
    expect(monitor.start).toHaveBeenCalled();
    expect(useConversationStore.getState()).toMatchObject({ phase: 'idle', entries: [] });
    expect(track).toHaveBeenCalledWith(expect.objectContaining({ name: 'session_ended' }));
  });

  describe('cancelling a start or resume', () => {
    it('End while waiting for the server opens nothing', async () => {
      const { controller, monitor, openSession, microphone } = setup();
      const ready = deferred<boolean>();
      monitor.waitUntilReady.mockReturnValueOnce(ready.promise);

      const starting = controller.start();
      controller.end();
      ready.resolve(true);
      await starting;

      expect(openSession).not.toHaveBeenCalled();
      expect(microphone.stop).toHaveBeenCalled();
      expect(phase()).toBe('idle');
    });

    it('End while the socket opens closes it when it arrives and stops the mic', async () => {
      const { controller, openSession, microphone, sessions } = setup();
      const opened = deferred<LiveSession>();
      openSession.mockImplementationOnce(() => opened.promise);

      const starting = controller.start();
      await flush();
      controller.end();
      const late = fakeSession(null, null);
      opened.resolve(late);
      await starting;

      expect(late.close).toHaveBeenCalled();
      expect(microphone.stop).toHaveBeenCalled();
      expect(sessions).toHaveLength(0);
      expect(useConversationStore.getState()).toMatchObject({ phase: 'idle', error: null });
    });

    it('End while the mic starts stops it and leaves no session', async () => {
      const { controller, microphone, session } = setup();
      const micStarted = deferred();
      microphone.start.mockReturnValueOnce(micStarted.promise);

      const starting = controller.start();
      await flush();
      controller.end();
      micStarted.resolve();
      await starting;

      expect(session().close).toHaveBeenCalled();
      expect(microphone.stop).toHaveBeenCalled();
      expect(useConversationStore.getState()).toMatchObject({ phase: 'idle', error: null });
    });

    it.each([false, true])(
      'keeps the seat in a shared room while this phone is locked, paused: %s',
      async (paused) => {
        const { controller, sessions, openSession } = setup({ seats: true });
        await controller.start();
        controller.invite();
        if (paused) controller.pause();
        controller.enterBackground();
        expect(sessions[0]!.stepAway).toHaveBeenCalledTimes(1);
        expect(sessions[0]!.close).not.toHaveBeenCalled();
        if (paused) await controller.resume();
        else controller.enterForeground();
        await flush();
        expect(phase()).toBe('recording');
        expect(openSession.mock.lastCall![0].resume?.token).toBe('token-1');
      },
    );

    it('tells the server when nobody else is in the conversation', async () => {
      const { controller, session } = setup({ seats: true });
      await controller.start();
      controller.enterBackground();
      expect(session().close).toHaveBeenCalledTimes(1);
      expect(session().stepAway).not.toHaveBeenCalled();
    });

    it('End during Resume leaves nothing open', async () => {
      const { controller, microphone, sessions } = setup();
      await controller.start();
      controller.enterBackground();
      await flush();

      const micStarted = deferred();
      microphone.start.mockReturnValueOnce(micStarted.promise);
      const resuming = controller.resume();
      expect(phase()).toBe('resuming');
      await flush();
      controller.end();
      micStarted.resolve();
      await resuming;

      expect(sessions.every((session) => session.close.mock.calls.length > 0)).toBe(true);
      expect(phase()).toBe('idle');
    });

    it('the background during Start cancels it, and the foreground starts over', async () => {
      const { controller, microphone, session, monitor, openSession } = setup();
      const micStarted = deferred();
      microphone.start.mockReturnValueOnce(micStarted.promise);

      const starting = controller.start();
      await flush();
      controller.enterBackground();
      micStarted.resolve();
      await starting;

      expect(session().close).toHaveBeenCalled();
      expect(microphone.stop).toHaveBeenCalled();
      expect(monitor.stop).toHaveBeenCalled();
      expect(phase()).toBe('paused');

      monitor.start.mockClear();
      controller.enterForeground();
      await flush();
      expect(monitor.start).not.toHaveBeenCalled();
      expect(openSession).toHaveBeenCalledTimes(2);
      expect(phase()).toBe('recording');
    });

    it('a connection lost during Start fails it instead of showing Listening', async () => {
      const { controller, microphone, session, handlers } = setup();
      const micStarted = deferred();
      microphone.start.mockReturnValueOnce(micStarted.promise);

      const starting = controller.start();
      await flush();
      handlers().onLost();
      micStarted.resolve();
      await starting;

      expect(session().close).toHaveBeenCalled();
      expect(microphone.stop).toHaveBeenCalled();
      expect(useConversationStore.getState()).toMatchObject({
        phase: 'failed',
        error: 'connectionLost',
      });
    });

    it('the foreground while starting does not restart the monitor', async () => {
      const { controller, monitor } = setup();
      const ready = deferred<boolean>();
      monitor.waitUntilReady.mockReturnValueOnce(ready.promise);

      const starting = controller.start();
      controller.enterForeground();
      expect(monitor.start).not.toHaveBeenCalled();
      ready.resolve(true);
      await starting;
      expect(phase()).toBe('recording');
    });
  });

  describe('failure paths', () => {
    it('pauses with an error when the connection drops, closes it, and resume reopens', async () => {
      const { controller, session, microphone, handlers, openSession } = setup();
      await controller.start();
      const dropped = session();

      handlers().onLost();
      expect(useConversationStore.getState()).toMatchObject({
        phase: 'paused',
        error: 'connectionLost',
      });
      expect(microphone.stop).toHaveBeenCalled();
      expect(dropped.close).toHaveBeenCalled();

      await controller.resume();
      expect(openSession).toHaveBeenCalledTimes(2);
      expect(useConversationStore.getState()).toMatchObject({ phase: 'recording', error: null });
    });

    it('a failed resume stays paused and closes the socket it opened', async () => {
      const { controller, microphone, session, handlers } = setup();
      await controller.start();
      handlers().onLost();

      microphone.start.mockRejectedValueOnce(new MicrophonePermissionError('denied'));
      await controller.resume();

      expect(session().close).toHaveBeenCalled();
      expect(useConversationStore.getState()).toMatchObject({
        phase: 'paused',
        error: 'microphoneDenied',
      });
    });

    it('a microphone failure pauses with an error', async () => {
      const { controller, failMicrophone } = setup();
      await controller.start();
      failMicrophone();
      expect(useConversationStore.getState()).toMatchObject({
        phase: 'paused',
        error: 'microphoneUnavailable',
      });
    });

    it('ending in the background leaves the monitor off', async () => {
      const { controller, monitor } = setup();
      await controller.start();
      controller.enterBackground();
      monitor.start.mockClear();

      controller.end();

      expect(monitor.start).not.toHaveBeenCalled();
    });
  });

  describe('background', () => {
    it('releases everything in the background and resumes in the foreground', async () => {
      const { controller, session } = setup();
      await controller.start();

      controller.enterBackground();
      expect(session().close).toHaveBeenCalled();
      expect(phase()).toBe('paused');

      controller.enterForeground();
      await flush();
      expect(phase()).toBe('recording');
    });

    it('closes the socket of a paused conversation but does not resume it', async () => {
      const { controller, session } = setup();
      await controller.start();
      controller.pause();

      controller.enterBackground();
      controller.enterForeground();
      await flush();

      expect(session().close).toHaveBeenCalled();
      expect(phase()).toBe('paused');
    });

    it('keeps the last sentence the server flushes after a background stop', async () => {
      const { controller, handlers, speech } = setup();
      await controller.start();
      const closing = handlers();

      controller.enterBackground();
      closing.onPartial({ type: 'partial', text: 'late', language: 'en' });
      closing.onFinal({ type: 'final', original: 'late', translation: '늦음', language: 'en' });

      const { entries, partial } = useConversationStore.getState();
      expect(entries).toEqual([expect.objectContaining({ text: 'late', translation: '늦음' })]);
      expect(partial).toBeNull();
      expect(speech.enqueue).not.toHaveBeenCalled();
    });

    it('ignores results from a session that was ended', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      const stale = handlers();

      controller.end();
      stale.onFinal({ type: 'final', original: 'late', translation: '늦음', language: 'en' });

      expect(useConversationStore.getState().entries).toEqual([]);
    });

    it('ignores a background session once it has finished closing', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      const old = handlers();

      controller.enterBackground();
      await flush();
      controller.enterForeground();
      await flush();
      old.onFinal({ type: 'final', original: 'late', translation: '늦음', language: 'en' });

      expect(useConversationStore.getState().entries).toEqual([]);
    });
  });

  describe('records', () => {
    it('keeps the record id from ready and resends it when the background resumes', async () => {
      const { controller, openSession } = setup({ conversationId: 'rec-1' });
      await controller.start();
      expect(useConversationStore.getState().conversationId).toBe('rec-1');

      controller.enterBackground();
      controller.enterForeground();
      await flush();

      expect(openSession).toHaveBeenCalledTimes(2);
      expect(openSession.mock.calls[1]![0]).toMatchObject({ conversationId: 'rec-1', save: true });
      expect(controller.end().conversationId).toBe('rec-1');
    });

    it('asks not to save when saving is off, and gets no record id back', async () => {
      const { controller, openSession } = setup({
        conversationId: 'rec-1',
        preferences: { saveRequested: false },
      });

      await controller.start();

      expect(openSession.mock.calls[0]![0]).toMatchObject({ save: false });
      expect(useConversationStore.getState().conversationId).toBeNull();
    });
  });

  describe('add-ons', () => {
    it('sends no audio while hold-to-talk is released', async () => {
      const { controller, session, sendChunk } = setup({ preferences: { holdToTalk: true } });
      const chunk = new ArrayBuffer(3200);
      await controller.start();

      sendChunk(chunk);
      expect(session().sendAudio).not.toHaveBeenCalled();

      controller.setTalking(true);
      sendChunk(chunk);
      expect(session().sendAudio).toHaveBeenCalledTimes(1);

      controller.setTalking(false);
      await pause(TALK_TAIL_MS + 20);
      sendChunk(chunk);
      expect(session().sendAudio).toHaveBeenCalledTimes(1);
    });

    it('sends the end of the last word, then finishes the line when the button is released', async () => {
      const { controller, session, sendChunk } = setup({ preferences: { holdToTalk: true } });
      await controller.start();
      controller.setTalking(true);
      controller.setTalking(false);
      sendChunk(new ArrayBuffer(3200));
      expect(session().sendAudio).toHaveBeenCalledTimes(1);
      expect(session().endLine).not.toHaveBeenCalled();
      await pause(TALK_TAIL_MS + 20);
      expect(session().endLine).toHaveBeenCalledTimes(1);
    });

    it('goes on with the line when the button is pressed again at once', async () => {
      const { controller, session } = setup({ preferences: { holdToTalk: true } });
      await controller.start();
      controller.setTalking(true);
      controller.setTalking(false);
      controller.setTalking(true);
      await pause(TALK_TAIL_MS + 20);
      expect(session().endLine).not.toHaveBeenCalled();
    });

    it('ignores hold-to-talk while presenting', async () => {
      const { controller, session, sendChunk } = setup({ preferences: { holdToTalk: true } });
      await controller.start();
      setPresenting(true);
      sendChunk(new ArrayBuffer(3200));
      expect(session().sendAudio).toHaveBeenCalledTimes(1);
    });

    it('vibrates only for the other side’s translation, and only when switched on', async () => {
      const { controller, handlers, feedback } = setup({ preferences: { vibrate: true } });
      await controller.start();

      handlers().onFinal({ type: 'final', original: '안녕', translation: 'Hi', language: 'ko' });
      handlers().onFinal({ type: 'final', original: 'Hi', translation: '안녕', language: 'en' });

      expect(feedback.translationArrived).toHaveBeenCalledTimes(1);
    });

    it('reports the time to the first translation once', async () => {
      const { controller, handlers, track } = setup();
      await controller.start();
      handlers().onFinal({ type: 'final', original: 'a', translation: 'b', language: 'en' });
      handlers().onFinal({ type: 'final', original: 'c', translation: 'd', language: 'en' });
      expect(
        track.mock.calls.filter(([event]) => event.name === 'first_translation_shown'),
      ).toHaveLength(1);
    });
  });

  describe('a translation that comes after its line', () => {
    const line = (segmentId: string, translation = '', extra = {}): FinalMessage => ({
      type: 'final',
      segmentId,
      original: `말 ${segmentId}`,
      translation,
      language: 'ko',
      targetLang: 'en',
      start: `0:00:0${segmentId}`,
      end: `0:00:0${segmentId}`,
      ...extra,
    });
    const shown = () =>
      useConversationStore.getState().entries.map(({ text, translation }) => [text, translation]);

    it('fills each line in place, in any order, and speaks it once', async () => {
      const { controller, handlers, speech } = setup();
      await controller.start();

      handlers().onFinal(line('1', '', { pending: true }));
      handlers().onFinal(line('2', '', { pending: true }));
      expect(shown()).toEqual([
        ['말 1', ''],
        ['말 2', ''],
      ]);
      expect(speech.enqueue).not.toHaveBeenCalled();

      handlers().onFinal(line('1', 'one'));
      handlers().onFinal(line('3', 'three'));
      handlers().onFinal(line('2', 'two'));

      expect(shown()).toEqual([
        ['말 1', 'one'],
        ['말 2', 'two'],
        ['말 3', 'three'],
      ]);
      expect(speech.enqueue.mock.calls.map(([spoken]) => spoken.text)).toEqual([
        'one',
        'three',
        'two',
      ]);
    });

    it('continues the part that was already spoken, and leaves the live line alone', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      handlers().onFinal(line('1', 'I went,', { original: '', commitReason: 'lcp' }));
      handlers().onFinal(line('1', '', { pending: true }));
      handlers().onPartial({ type: 'partial', text: '다음', language: 'ko' });

      handlers().onFinal(line('1', 'and it was full.'));

      expect(shown()).toEqual([['말 1', 'I went, and it was full.']]);
      expect(useConversationStore.getState().partial?.text).toBe('다음');
    });

    it('shows but does not speak one that is very late or unclear', async () => {
      const { controller, handlers, speech } = setup();
      await controller.start();
      const now = jest.spyOn(Date, 'now');
      const start = 1_000_000;
      now.mockReturnValue(start);
      handlers().onFinal(line('1', '', { pending: true }));
      handlers().onFinal(line('2', '', { pending: true }));
      handlers().onFinal(line('2', 'two', { unclear: true }));
      now.mockReturnValue(start + LATE_SPEECH_LIMIT_MS + 1);
      handlers().onFinal(line('1', 'one'));
      now.mockRestore();

      expect(shown()).toEqual([
        ['말 1', 'one'],
        ['말 2', 'two'],
      ]);
      expect(useConversationStore.getState().entries[1]?.unclear).toBe(true);
      expect(speech.enqueue).not.toHaveBeenCalled();
    });

    it('keeps a line as said when its translation never comes', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      handlers().onFinal(line('1', '', { pending: true }));
      handlers().onFinal(line('1'));

      expect(shown()).toEqual([['말 1', '']]);
    });
  });

  it('knows which lines still wait for a translation, and what it will be in', async () => {
    const { controller, handlers } = setup();
    await controller.start();
    const line = (segmentId: string, translation: string, pending = false) =>
      handlers().onFinal({
        type: 'final',
        segmentId,
        original: `말 ${segmentId}`,
        translation,
        language: 'ko',
        targetLang: 'en',
        start: segmentId,
        pending,
      });
    const waiting = () =>
      useConversationStore.getState().entries.map(({ pending }) => pending === true);
    line('1', '', true);
    line('2', '', true);
    line('3', 'three');
    expect(waiting()).toEqual([true, true, false]);
    line('1', 'one');
    line('2', '');
    expect(waiting()).toEqual([false, false, false]);
    expect(useConversationStore.getState().entries[0]?.translationLanguage).toBe('en');
  });

  describe('two target languages', () => {
    const into = (
      targetLang: string,
      segmentId: string,
      translation: string,
      extra: Partial<FinalMessage> = {},
    ): FinalMessage => ({
      type: 'final',
      original: `話 ${segmentId}`,
      language: 'ja',
      translation,
      targetLang,
      segmentId,
      ...extra,
    });
    const early = (targetLang: string, segmentId: string, translation: string) =>
      into(targetLang, segmentId, translation, {
        original: '',
        commitReason: 'early',
        start: translation,
      });
    const entries = () => useConversationStore.getState().entries;
    const begin = async () => {
      const test = setup({ preferences: { myLanguage: 'ko', peerLanguage: 'en', vibrate: true } });
      await test.controller.start();
      return test;
    };

    it('fills each language’s own place of the same line, in any order', async () => {
      const { handlers, speech, feedback } = await begin();
      const { onPartial, onFinal } = handlers();
      onPartial({ type: 'partial', text: '話 1', language: 'ja', seq: 1 });
      onFinal(early('en', '1', 'The'));
      onFinal(early('ko', '1', '첫'));
      onFinal(into('en', '1', 'first'));
      onPartial({ type: 'partial', text: '話 2', language: 'ja', seq: 2 });
      onFinal(early('ko', '2', '둘째'));
      onFinal(into('ko', '1', '말'));
      onFinal(into('ko', '2', '말'));
      onFinal(into('en', '2', 'The second'));

      expect(entries()).toMatchObject([
        {
          text: '話 1',
          translation: 'The first',
          translationLanguage: 'en',
          otherTranslations: [{ language: 'ko', text: '첫 말' }],
        },
        {
          text: '話 2',
          translation: '둘째 말',
          translationLanguage: 'ko',
          otherTranslations: [{ language: 'en', text: 'The second' }],
        },
      ]);
      expect(useConversationStore.getState().partial).toBeNull();
      expect(speech.enqueue.mock.calls.map(([{ text }]) => text)).toEqual([
        '첫',
        '둘째',
        '말',
        '말',
      ]);
      expect(feedback.translationArrived).toHaveBeenCalledTimes(4);
    });

    it('waits for each late translation on its own', async () => {
      const { handlers } = await begin();
      const { onFinal } = handlers();
      onFinal(into('ko', '1', '', { pending: true }));
      onFinal(into('en', '1', '', { pending: true }));
      onFinal(into('en', '1', 'First'));
      expect(entries()).toMatchObject([
        { translation: '', pending: true, otherTranslations: [{ language: 'en', text: 'First' }] },
      ]);
      expect(entries()[0]!.otherTranslations![0]).not.toHaveProperty('pending');
      onFinal(into('ko', '1', '첫째'));
      expect(entries()).toHaveLength(1);
      expect(entries()[0]).toMatchObject({ translation: '첫째', pending: undefined });
    });

    it('ignores a language this person isn’t shown', async () => {
      const { handlers, speech } = await begin();
      const { onPartial, onFinal } = handlers();
      onPartial({ type: 'partial', text: '話 1', language: 'ja', seq: 1 });
      onFinal(early('es', '1', 'La'));
      onPartial({
        type: 'partial',
        text: '話 1',
        language: 'ja',
        seq: 1,
        targetLang: 'es',
        translation: 'primera',
      });
      onFinal(into('es', '1', 'La primera'));
      expect(entries()).toEqual([]);
      expect(useConversationStore.getState().partial).toMatchObject({ text: '話 1' });
      expect(useConversationStore.getState().partial).not.toHaveProperty('committedTranslation');

      onFinal(into('ko', '1', '첫째', { pending: false }));
      onFinal(into('es', '1', 'La primera'));
      expect(entries()).toMatchObject([{ text: '話 1', translation: '첫째' }]);
      expect(entries()[0]).not.toHaveProperty('otherTranslations');
      expect(speech.enqueue).toHaveBeenCalledTimes(1);
    });
  });

  describe('early pieces of a translation', () => {
    const partial = (text: string, extra: Partial<PartialMessage> = {}) =>
      ({ type: 'partial', text, language: 'ko', ...extra }) as const;
    const piece = (translation: string, commitReason = 'early') =>
      ({ type: 'final', original: '', translation, language: 'ko', commitReason }) as const;
    const final = (original: string, translation = '', extra: Partial<FinalMessage> = {}) =>
      ({ type: 'final', original, translation, language: 'ko', ...extra }) as const;
    const shown = () =>
      useConversationStore.getState().entries.map(({ text, translation }) => [text, translation]);
    const spoken = ({ enqueue }: { enqueue: jest.Mock }) =>
      enqueue.mock.calls.map(([line]) => line.text);

    beforeEach(() => jest.useFakeTimers({ doNotFake: ['setImmediate'] }));
    afterEach(() => jest.useRealTimers());

    it('keeps them when an empty partial comes just before the final', async () => {
      const { controller, handlers, speech } = setup();
      await controller.start();
      handlers().onPartial(partial('어제 카페에 갔는데'));
      handlers().onFinal(piece('Yesterday I went', 'lcp'));
      handlers().onFinal(piece('to a cafe,'));
      handlers().onPartial(partial(''));
      handlers().onPartial(partial('', { translation: '', committedTranslation: '' }));
      handlers().onFinal(final('어제 카페에 갔는데 붐볐어요.', 'and it was crowded.'));

      expect(shown()).toEqual([
        ['어제 카페에 갔는데 붐볐어요.', 'Yesterday I went to a cafe, and it was crowded.'],
      ]);
      expect(spoken(speech)).toEqual(['Yesterday I went', 'to a cafe,', 'and it was crowded.']);
      expect(useConversationStore.getState().partial).toBeNull();
    });

    it('speaks and shows a repeated piece once', async () => {
      const { controller, handlers, speech } = setup();
      await controller.start();
      handlers().onFinal(piece('Really.'));
      handlers().onFinal(piece('Really.'));
      handlers().onFinal(final('정말이에요.'));

      expect(shown()).toEqual([['정말이에요.', 'Really.']]);
      expect(spoken(speech)).toEqual(['Really.']);
    });

    it('gives each speaker their own, when the second starts before the first final', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      handlers().onPartial(partial('갈까요'));
      handlers().onFinal(piece('Shall we'));
      handlers().onPartial(partial(''));
      handlers().onPartial(partial('네 좋아요'));
      expect(useConversationStore.getState().closingLines).toHaveLength(1);
      handlers().onFinal(final('갈까요?', 'go?', { speaker: 'Speaker 1' }));
      expect(useConversationStore.getState().partial?.text).toBe('네 좋아요');
      handlers().onFinal(piece('Yes,'));
      handlers().onFinal(final('네, 좋아요.', 'good.', { speaker: 'Speaker 2' }));

      expect(shown()).toEqual([
        ['갈까요?', 'Shall we go?'],
        ['네, 좋아요.', 'Yes, good.'],
      ]);
    });

    it('keeps them while paused, where the last final still comes', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      handlers().onPartial(partial('어제'));
      handlers().onFinal(piece('Yesterday'));
      controller.pause();
      handlers().onFinal(final('어제 갔어요.', 'I went.'));

      expect(shown()).toEqual([['어제 갔어요.', 'Yesterday I went.']]);
    });

    it('asks for the end of the open line on pause, or its final would wait for more sound', async () => {
      const { controller, handlers, session } = setup();
      await controller.start();
      handlers().onPartial(partial('어제 갔'));
      controller.pause();
      expect(session().endLine).toHaveBeenCalledTimes(1);
    });

    it('adds one that comes after its line was already shown as late', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      const key = { segmentId: '4', targetLang: 'en' };
      handlers().onFinal(final('어제 갔어요.', '', { ...key, pending: true }));
      handlers().onFinal({ ...piece('Yesterday'), ...key });
      expect(useConversationStore.getState().entries[0]?.pending).toBe(true);
      handlers().onFinal(final('어제 갔어요.', 'I went.', key));

      expect(shown()).toEqual([['어제 갔어요.', 'Yesterday I went.']]);
    });

    it('holds a line until its final, and lets go of one that never gets a final', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      handlers().onPartial(partial('기침'));
      handlers().onPartial(partial(''));
      expect(useConversationStore.getState().partial).toMatchObject({
        text: '기침',
        closing: true,
      });
      jest.advanceTimersByTime(CLOSING_LINE_LIMIT_MS);
      expect(useConversationStore.getState().partial).toBeNull();
      expect(shown()).toEqual([]);
    });

    it('marks a negative the early translation did not have', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      handlers().onPartial(partial('고기를', { translation: 'I eat meat' }));
      handlers().onFinal(final('고기를 잘 안 먹어요.', "I don't really eat meat."));

      expect(useConversationStore.getState().entries[0]?.corrected).toEqual(["don't"]);
    });
  });

  describe('simultaneous streaming and unclear lines', () => {
    it('merges live provisional translation on partial without dropping source text', async () => {
      const { controller, handlers } = setup();
      await controller.start();

      handlers().onPartial({ type: 'partial', text: '어제 카페에 갔는데', language: 'ko' });
      handlers().onPartial({
        type: 'partial',
        text: '',
        language: 'ko',
        committedTranslation: 'Yesterday I went to a cafe,',
        translation: 'and it was crowded',
      });

      expect(useConversationStore.getState().partial).toMatchObject({
        text: '어제 카페에 갔는데',
        language: 'ko',
        committedTranslation: 'Yesterday I went to a cafe,',
        translation: 'and it was crowded',
      });
    });

    it('speaks mid-sentence lcp chunks immediately and avoids duplicate TTS on final commit', async () => {
      const { controller, handlers, speech } = setup({
        preferences: {
          myLanguage: 'en',
          peerLanguage: 'ko',
          outputMode: 'speaker',
        },
      });
      await controller.start();

      handlers().onPartial({ type: 'partial', text: '어제 카페에 갔는데', language: 'ko' });
      handlers().onFinal({
        type: 'final',
        original: '',
        translation: 'Yesterday I went to a cafe,',
        language: 'ko',
        commitReason: 'lcp',
      });

      expect(speech.enqueue).toHaveBeenCalledTimes(1);
      expect(speech.enqueue).toHaveBeenCalledWith({
        text: 'Yesterday I went to a cafe,',
        language: 'en',
        route: 'speaker',
      });
      expect(useConversationStore.getState().partial?.committedTranslation).toBe(
        'Yesterday I went to a cafe,',
      );

      handlers().onFinal({
        type: 'final',
        original: '어제 카페에 갔는데 사람이 많았어요.',
        translation: 'and it was crowded.',
        language: 'ko',
        commitReason: 'dot',
      });

      expect(speech.enqueue).toHaveBeenCalledTimes(2);
      expect(speech.enqueue).toHaveBeenLastCalledWith({
        text: 'and it was crowded.',
        language: 'en',
        route: 'speaker',
      });
      expect(useConversationStore.getState().entries).toHaveLength(1);
      expect(useConversationStore.getState().entries[0]?.translation).toBe(
        'Yesterday I went to a cafe, and it was crowded.',
      );
    });

    it('renders unclear lines muted and does not speak or vibrate on them', async () => {
      const { controller, handlers, speech, feedback } = setup({
        preferences: {
          myLanguage: 'en',
          peerLanguage: 'ko',
          outputMode: 'speaker',
          vibrate: true,
        },
      });
      await controller.start();

      handlers().onFinal({
        type: 'final',
        original: '아이고.',
        translation: 'Oh dear.',
        language: 'ko',
        unclear: true,
      });

      expect(speech.enqueue).not.toHaveBeenCalled();
      expect(feedback.translationArrived).not.toHaveBeenCalled();
      expect(useConversationStore.getState().entries[0]).toMatchObject({
        text: '아이고.',
        translation: 'Oh dear.',
        unclear: true,
      });
    });

    it('replaces mic audio with silence while loudspeaker TTS plays, allows loud barge-in, and leaves earpiece full-duplex', async () => {
      const makePcm = (amplitude: number, samples = 320) => {
        const view = new DataView(new ArrayBuffer(samples * 2));
        for (let i = 0; i < samples; i += 1) {
          view.setInt16(i * 2, Math.round(Math.sin(i / 4) * amplitude * 32767), true);
        }
        return view.buffer;
      };
      const { controller, speech, sendChunk, session } = setup();
      const mutableSpeech = speech as SpeechPort & { activeRoute?: 'speaker' | 'earpiece' | null };
      await controller.start();

      mutableSpeech.activeRoute = 'speaker';
      const echoChunk = makePcm(0.1);
      sendChunk(echoChunk);
      const sent1 = session().sendAudio.mock.calls[0][0] as ArrayBuffer;
      expect(sent1.byteLength).toBe(echoChunk.byteLength);
      expect(new Uint8Array(sent1).every((b) => b === 0)).toBe(true);
      expect(speech.stop).not.toHaveBeenCalled();

      const bargeInChunk = makePcm(0.4);
      sendChunk(bargeInChunk);
      expect(speech.stop).toHaveBeenCalledTimes(1);
      expect(session().sendAudio.mock.calls[1][0]).toBe(bargeInChunk);

      mutableSpeech.activeRoute = 'earpiece';
      const normalChunk = makePcm(0.1);
      sendChunk(normalChunk);
      expect(session().sendAudio.mock.calls[2][0]).toBe(normalChunk);

      // Speaker finishes and immediately switches to earpiece: 3-chunk echo tail silences echo
      // without cancelling the earpiece utterance on barge-in.
      mutableSpeech.activeRoute = 'speaker';
      sendChunk(echoChunk);
      mutableSpeech.activeRoute = 'earpiece';
      sendChunk(echoChunk);
      expect(
        new Uint8Array(session().sendAudio.mock.calls[4][0] as ArrayBuffer).every((b) => b === 0),
      ).toBe(true);
      sendChunk(bargeInChunk);
      expect(speech.stop).toHaveBeenCalledTimes(1);
      expect(session().sendAudio.mock.calls[5][0]).toBe(bargeInChunk);
    });

    it.each([
      ['keeps the start of an interruption', 0.18, 0.18, true],
      ['silences a single loud knock', 0.18, 0.03, false],
    ])('%s while the loudspeaker plays', async (_, first, second, spoken) => {
      const tone = (amplitude: number) =>
        new Int16Array(1_600).map((_, i) => Math.sin(i / 4) * amplitude * 32767).buffer;
      const { controller, speech, sendChunk, session } = setup();
      Object.assign(speech, { activeRoute: 'speaker' });
      await controller.start();
      const chunks = [tone(first), tone(second)];
      sendChunk(chunks[0]!);
      expect(session().sendAudio).not.toHaveBeenCalled();
      sendChunk(chunks[1]!);
      const sent = session().sendAudio.mock.calls.map(([pcm]) => pcm as ArrayBuffer);
      expect(sent.map((pcm) => pcm.byteLength)).toEqual([3200, 3200]);
      expect(sent.map((pcm) => new Int16Array(pcm).some((value) => value !== 0))).toEqual([
        spoken,
        spoken,
      ]);
    });

    it('says so when another app holds the microphone, and not while our own voice plays', async () => {
      const { controller, speech, sendChunk } = setup();
      await controller.start();
      const now = jest.spyOn(Date, 'now');
      const start = Date.now();
      const zeros = (at: number) => {
        now.mockReturnValue(start + at);
        sendChunk(new ArrayBuffer(3200));
      };
      zeros(0);
      zeros(4_900);
      expect(useConversationStore.getState().audioHint).toBe('');
      zeros(5_100);
      expect(useConversationStore.getState().audioHint).toBe('mic_silent');
      now.mockReturnValue(start + 9_000);
      sendChunk(new Int16Array(1_600).fill(5).buffer);
      expect(useConversationStore.getState().audioHint).toBe('');
      Object.assign(speech, { activeRoute: 'speaker' });
      zeros(10_000);
      zeros(20_000);
      expect(useConversationStore.getState().audioHint).toBe('');
      now.mockRestore();
    });

    it('keeps the microphone open and the translation playing when our own speech is cancelled', async () => {
      const { controller, speech, output, sendChunk, session } = setup();
      Object.assign(output, { cancelsOwnSpeech: () => true });
      Object.assign(speech, { activeRoute: 'speaker' });
      await controller.start();
      for (const amplitude of [0.1, 0.9]) {
        const chunk = new Int16Array(320).fill(amplitude * 32767).buffer;
        sendChunk(chunk);
        expect(session().sendAudio.mock.lastCall?.[0]).toBe(chunk);
      }
      expect(speech.stop).not.toHaveBeenCalled();
    });

    it('preserves single-mic online speaker labels on committed entries', async () => {
      const { controller, handlers } = setup();
      await controller.start();
      handlers().onFinal({
        type: 'final',
        original: '김태호로 예약했습니다.',
        translation: 'I have a reservation under Kim Tae-ho.',
        language: 'ko',
        speaker: 'Speaker 1',
      });
      handlers().onFinal({
        type: 'final',
        original: 'Welcome!',
        translation: '어서 오세요!',
        language: 'en',
        speaker: 'Speaker 2',
      });
      const { entries } = useConversationStore.getState();
      expect(entries[0]).toMatchObject({ speaker: 'Speaker 1' });
      expect(entries[1]).toMatchObject({ speaker: 'Speaker 2' });
    });
  });

  describe('demo', () => {
    it('opens the scripted session without the server or the microphone', async () => {
      const { controller, openIntro, openSession, monitor, microphone, track } = setup();

      await controller.start({ demo: true });

      expect(openIntro).toHaveBeenCalledWith(expect.objectContaining({ save: false }));
      expect(openSession).not.toHaveBeenCalled();
      expect(monitor.waitUntilReady).not.toHaveBeenCalled();
      expect(microphone.start).not.toHaveBeenCalled();
      expect(track).not.toHaveBeenCalled();
      expect(useConversationStore.getState()).toMatchObject({ phase: 'recording', demo: true });
    });

    it('pauses when the script completes, and resume plays it again', async () => {
      const { controller, openIntro, handlers, session } = setup();
      await controller.start({ demo: true });
      handlers().onFinal({ type: 'final', original: 'Hi', translation: '안녕', language: 'en' });

      handlers().onComplete?.();
      expect(phase()).toBe('paused');
      expect(session().close).toHaveBeenCalled();
      expect(useConversationStore.getState().error).toBeNull();

      await controller.resume();
      expect(openIntro).toHaveBeenCalledTimes(2);
      expect(phase()).toBe('recording');
    });

    it('stops the script on pause, and End leaves no record', async () => {
      const { controller, session } = setup();
      await controller.start({ demo: true });

      controller.pause();
      expect(session().close).toHaveBeenCalled();

      expect(controller.end()).toMatchObject({ conversationId: null });
      expect(useConversationStore.getState()).toMatchObject({ phase: 'idle', demo: false });
    });
  });
});

describe('topic and glossary', () => {
  beforeEach(() => jest.useFakeTimers({ doNotFake: ['setImmediate'] }));
  afterEach(() => jest.useRealTimers());

  it('sends one config with only the changed field after a pause in editing', async () => {
    const { controller, session, openSession } = setup();
    await controller.start();
    expect(openSession.mock.calls[0]![0].context).toEqual({});

    conversationActions.pinTerm('Euljiro');
    controller.applyContext();
    jest.advanceTimersByTime(CONTEXT_DEBOUNCE_MS - 1);
    conversationActions.nameSpeaker('Speaker 1', 'Emma');
    controller.applyContext();
    jest.advanceTimersByTime(CONTEXT_DEBOUNCE_MS - 1);
    expect(session().setContext).not.toHaveBeenCalled();
    jest.advanceTimersByTime(1);
    expect(session().setContext.mock.calls).toEqual([
      [{ glossary: ['Emma', 'Euljiro'], speakerNames: { 'Speaker 1': 'Emma' } }],
    ]);
    expect(session().configure).not.toHaveBeenCalled();
  });

  it('sends nothing when a change is undone', async () => {
    const { controller, session } = setup();
    await controller.start();
    conversationActions.pinTerm('A');
    conversationActions.unpinTerm('A');
    controller.applyContext();
    jest.advanceTimersByTime(CONTEXT_DEBOUNCE_MS);
    expect(session().setContext).not.toHaveBeenCalled();
  });

  it('starts the next session with everything after a lost connection', async () => {
    const { controller, handlers, openSession, session } = setup();
    await controller.start();
    conversationActions.setTopic('Lease');
    conversationActions.pinTerm('A');
    controller.applyContext();
    jest.advanceTimersByTime(CONTEXT_DEBOUNCE_MS);

    handlers().onLost();
    conversationActions.setTopic('');
    controller.applyContext();
    jest.advanceTimersByTime(CONTEXT_DEBOUNCE_MS);
    await controller.resume();
    expect(openSession.mock.calls[1]![0].context).toEqual({ topic: '', glossary: ['A'] });
    expect(session().setContext).not.toHaveBeenCalled();
  });

  it('forgets names, terms and topic when the conversation ends', async () => {
    const { controller, openSession } = setup();
    await controller.start();
    conversationActions.pinTerm('A');
    conversationActions.nameSpeaker('Speaker 1', 'Emma');
    controller.end();
    await controller.start();
    expect(openSession.mock.calls[1]![0].context).toEqual({});
  });

  it('leaves the host’s terms alone from a guest’s phone', async () => {
    const { controller, session, openSession } = setup();
    conversationActions.pinTerm('A');
    await controller.start({ room: joinRoom('ABC234') });
    expect(openSession.mock.calls[0]![0].context).toEqual({});
    controller.applyContext();
    jest.advanceTimersByTime(CONTEXT_DEBOUNCE_MS);
    expect(session().setContext).not.toHaveBeenCalled();
  });
});

describe('speaker names in the saved record', () => {
  const name = (controller: ConversationController, speaker: string, to: string) => {
    conversationActions.nameSpeaker(speaker, to);
    controller.applyContext();
  };

  it('saves each naming, renaming and clearing as the whole list', async () => {
    const { controller, saveSpeakerNames } = setup({ conversationId: 'rec-1' });
    await controller.start();
    expect(saveSpeakerNames).not.toHaveBeenCalled();
    name(controller, 'Speaker 1', 'Minji');
    await flush();
    name(controller, 'Speaker 3', 'minji');
    await flush();
    name(controller, 'Speaker 1', '');
    await flush();
    expect(saveSpeakerNames.mock.calls).toEqual([
      ['rec-1', { 'Speaker 1': 'Minji' }],
      ['rec-1', { 'Speaker 1': 'Minji', 'Speaker 3': 'Minji' }],
      ['rec-1', { 'Speaker 3': 'Minji' }],
    ]);
    controller.end();
    await flush();
    expect(saveSpeakerNames).toHaveBeenCalledTimes(3);
  });

  it('saves names given before the conversation had a record, once it has one', async () => {
    const { controller, session, preferences, saveSpeakerNames } = setup({
      conversationId: 'rec-1',
      preferences: { saveRequested: false },
    });
    await controller.start();
    name(controller, 'Speaker 1', 'Minji');
    await flush();
    expect(saveSpeakerNames).not.toHaveBeenCalled();

    preferences.saveRequested = true;
    session().isOpen = false;
    controller.pause();
    await controller.resume();
    expect(saveSpeakerNames.mock.calls).toEqual([['rec-1', { 'Speaker 1': 'Minji' }]]);
  });

  it('saves a name given while disconnected, even if the conversation then ends', async () => {
    const { controller, handlers, saveSpeakerNames } = setup({ conversationId: 'rec-1' });
    await controller.start();
    handlers().onLost();
    name(controller, 'Speaker 1', 'Minji');
    controller.end();
    await flush();
    expect(saveSpeakerNames.mock.calls).toEqual([['rec-1', { 'Speaker 1': 'Minji' }]]);
  });

  it('saves nothing for a room, and keeps names out of usage events', async () => {
    const { controller, saveSpeakerNames, track } = setup({ conversationId: 'rec-1' });
    await controller.start({ room: joinRoom('ABC234') });
    name(controller, 'Speaker 1', 'Minji');
    controller.end();
    await flush();
    expect(saveSpeakerNames).not.toHaveBeenCalled();
    expect(JSON.stringify(track.mock.calls)).not.toContain('Minji');
  });
});

describe('microphone hints', () => {
  beforeEach(() => jest.useFakeTimers({ doNotFake: ['setImmediate'] }));
  afterEach(() => jest.useRealTimers());

  const hint = () => useConversationStore.getState().audioHint;

  it('shows a hint while recording and clears it at once on pause', async () => {
    const { controller, handlers } = setup();
    await controller.start();
    handlers().onAudioHint!({ type: 'audio_hint', hint: 'move_closer' });
    expect(hint()).toBe('move_closer');
    controller.pause();
    expect(hint()).toBe('');
    handlers().onAudioHint!({ type: 'audio_hint', hint: 'audio_clipping' });
    expect(hint()).toBe('');
  });

  it('does not bring a waiting hint into the next conversation', async () => {
    const { controller, handlers } = setup();
    await controller.start();
    handlers().onAudioHint!({ type: 'audio_hint', hint: 'move_closer' });
    handlers().onAudioHint!({ type: 'audio_hint', hint: 'audio_clipping' });
    controller.end();
    await controller.start();
    jest.advanceTimersByTime(AUDIO_HINT_MIN_MS);
    expect(hint()).toBe('');
  });
});

describe('a lost connection to a server that keeps seats', () => {
  beforeEach(() => jest.useFakeTimers({ doNotFake: ['setImmediate'] }));
  afterEach(() => jest.useRealTimers());

  const begin = async (overrides: Overrides = {}, room = joinRoom('ABC234')) => {
    const app = setup({ seats: true, ...overrides });
    await app.controller.start({ room });
    const lose = (reason?: string) => {
      app.session().isOpen = false;
      app.handlers().onLost(reason);
    };
    const after = async (ms: number) => {
      await jest.advanceTimersByTimeAsync(ms);
      await flush();
    };
    return { ...app, lose, after };
  };
  const roster = (hostId: string) => ({
    type: 'room' as const,
    hostId,
    participants: ['me', 'p1'].map((id, index) => ({ id, number: index + 1, canSpeak: true })),
  });
  const final = (original: string) => ({
    type: 'final' as const,
    original,
    translation: '',
    language: 'en',
    speaker: 'Speaker 1',
  });
  const refuse = (code: string) => new SessionRefusedError(code, code);
  const offline = () => new SessionRefusedError('');

  it('takes the seat back and says how much it received, with the microphone still on', async () => {
    const { handlers, lose, after, openSession, microphone, sendChunk, session } = await begin();
    handlers().onFinal(final('one'));
    handlers().onFold!({
      type: 'fold',
      segmentId: '1',
      targetLang: '',
      original: '',
      replacement: '',
    });
    lose();
    expect(useConversationStore.getState()).toMatchObject({ phase: 'reconnecting', error: null });
    sendChunk(new ArrayBuffer(8));
    await after(0);

    expect(phase()).toBe('recording');
    expect(openSession.mock.calls[1]![0]).toMatchObject({
      resume: { token: 'token-1', received: 2 },
    });
    expect(session().sendAudio).not.toHaveBeenCalled();
    expect(microphone.stop).not.toHaveBeenCalled();
    handlers().onFinal(final('two'));
    lose();
    await after(1_000);
    expect(openSession.mock.calls[2]![0].resume).toEqual({ token: 'token-1', received: 3 });
  });

  it.each([
    ['quickly', 0, 1],
    ['too late to be spoken', LATE_SPEECH_LIMIT_MS + 1, 0],
  ])('fills in a translation that comes %s after a reconnect', async (_, late, spoken) => {
    const { handlers, lose, after, speech } = await begin({}, newRoom());
    const line = { ...final('안녕'), language: 'ko', targetLang: 'en', segmentId: 'ABC234:1' };
    handlers().onFinal({ ...line, pending: true });
    lose();
    await after(0);
    await after(late);
    handlers().onFinal({ ...line, translation: 'Hello' });
    const { entries } = useConversationStore.getState();
    expect(entries.map(({ text, translation }) => [text, translation])).toEqual([
      ['안녕', 'Hello'],
    ]);
    expect(speech.enqueue).toHaveBeenCalledTimes(spoken);
  });

  describe('the mark for speech lost with the connection', () => {
    const loud = new Int16Array(160).fill(12_000).buffer;
    const marks = () =>
      useConversationStore
        .getState()
        .events.map(({ change }) => change)
        .filter(({ kind }) => kind === 'gap');

    it('says when something was said meanwhile, after the lines that are sent again', async () => {
      const { handlers, lose, after, sendChunk, openSession } = await begin();
      openSession.mockRejectedValueOnce(offline());
      handlers().onFinal(final('before'));
      await after(5_000);
      lose();
      sendChunk(loud);
      await after(1_000);
      expect(phase()).toBe('recording');
      handlers().onFinal(final('sent again'));
      expect(marks()).toEqual([]);
      await after(GAP_MARK_DELAY_MS);
      expect(marks()).toEqual([{ kind: 'gap', from: 5, to: 6 }]);
      expect(useConversationStore.getState().events[0]?.after).toBe(2);
    });

    it('is left out when nobody spoke', async () => {
      const { lose, after, sendChunk } = await begin();
      lose();
      sendChunk(new ArrayBuffer(320));
      await after(0);
      await after(GAP_MARK_DELAY_MS);
      expect(marks()).toEqual([]);
    });

    it('counts speech the server did not answer before the loss was noticed', async () => {
      const { handlers, lose, after, sendChunk } = await begin();
      await after(4_000);
      handlers().onPartial({ type: 'partial', text: 'so', language: 'en' });
      await after(3_000);
      sendChunk(loud);
      await after(3_000);
      lose();
      await after(0);
      await after(GAP_MARK_DELAY_MS);
      expect(marks()).toEqual([{ kind: 'gap', from: 4, to: 10 }]);
    });

    it('is not needed for a phone used alone, whose speech is sent afterwards', async () => {
      const { lose, after, sendChunk, openSession, session } = await begin({}, newRoom());
      openSession.mockRejectedValueOnce(offline());
      await after(5_000);
      lose();
      sendChunk(loud);
      sendChunk(loud);
      await after(1_000);
      expect(session().sendAudio.mock.calls).toEqual([[loud], [loud]]);
      await after(GAP_MARK_DELAY_MS);
      expect(marks()).toEqual([]);
    });

    it('sends again what the server never got before the loss was noticed', async () => {
      const { lose, after, sendChunk, openSession, session } = await begin({}, newRoom());
      const open = openSession.getMockImplementation()!;
      const numbered = [1, 2, 3, 4].map((value) => new Int16Array(160).fill(12_000 + value).buffer);
      numbered.slice(0, 3).forEach(sendChunk);
      openSession.mockImplementationOnce(async (options) =>
        Object.assign(await open(options), { audioReceived: 320 }),
      );
      await after(4_000);
      lose();
      sendChunk(numbered[3]!);
      await after(0);
      expect(session().sendAudio.mock.calls.map(([pcm]) => pcm)).toEqual(numbered.slice(1));
      await after(GAP_MARK_DELAY_MS);
      expect(marks()).toEqual([]);
    });

    it('says what a phone used alone could not keep', async () => {
      const { lose, after, sendChunk, openSession, session } = await begin({}, newRoom());
      const second = new Int16Array(16_000).fill(12_000).buffer;
      [0, 1, 2, 3, 4].forEach(() => openSession.mockRejectedValueOnce(offline()));
      await after(5_000);
      lose();
      for (let passed = 0; passed < 23; passed += 1) {
        sendChunk(second);
        await after(1_000);
      }
      expect(phase()).toBe('recording');
      await after(GAP_MARK_DELAY_MS);
      const kept = session().sendAudio.mock.calls.length;
      expect(kept).toBeGreaterThanOrEqual(HELD_AUDIO_MS / 1_000);
      expect(marks()).toEqual([expect.objectContaining({ kind: 'gap', from: 5 })]);
    });

    it('sends nothing twice to an older server, which does not say what arrived', async () => {
      const { handlers, lose, after, sendChunk, openSession, session } = await begin({}, newRoom());
      const open = openSession.getMockImplementation()!;
      const meanwhile = new Int16Array(160).fill(13_000).buffer;
      openSession.mockImplementationOnce(async (options) =>
        Object.assign(await open(options), { audioReceived: null }),
      );
      await after(4_000);
      handlers().onPartial({ type: 'partial', text: 'so', language: 'en' });
      await after(3_000);
      sendChunk(loud);
      lose();
      sendChunk(meanwhile);
      await after(0);
      expect(session().sendAudio.mock.calls).toEqual([[meanwhile]]);
      await after(GAP_MARK_DELAY_MS);
      expect(marks()).toEqual([{ kind: 'gap', from: 4, to: 6 }]);
    });

    it('sends everything again when the connection drops right after the return', async () => {
      const { lose, after, sendChunk, openSession, session } = await begin({}, newRoom());
      const seconds = Array.from({ length: 15 }, (_, index) =>
        new Int16Array(16_000).fill(12_000 + index),
      ).map(({ buffer }) => buffer);
      [0, 1, 2, 3].forEach(() => openSession.mockRejectedValueOnce(offline()));
      lose();
      for (const second of seconds) {
        sendChunk(second);
        await after(1_000);
      }
      expect(session().sendAudio).toHaveBeenCalledTimes(seconds.length);
      lose();
      await after(8_000);
      expect(session().sendAudio.mock.calls.map(([pcm]) => pcm)).toEqual(seconds);
    });

    it.each([
      ['Pause', (app: ConversationController) => app.pause()],
      ['the background', (app: ConversationController) => app.enterBackground()],
    ])('says what was kept for later and then dropped by %s', async (_, stop) => {
      const { controller, lose, after, sendChunk, openSession } = await begin({}, newRoom());
      openSession.mockRejectedValue(offline());
      await after(5_000);
      lose();
      sendChunk(loud);
      await after(2_000);
      stop(controller);
      await after(GAP_MARK_DELAY_MS);
      expect(marks()).toEqual([{ kind: 'gap', from: 5, to: 7 }]);
    });

    it('does not reach the next conversation after two losses in a row', async () => {
      const { controller, lose, after, sendChunk } = await begin();
      lose();
      sendChunk(loud);
      await after(0);
      lose();
      sendChunk(loud);
      controller.pause();
      controller.end();
      await after(GAP_MARK_DELAY_MS);
      expect(useConversationStore.getState().events).toEqual([]);
    });

    it('does not reach the next conversation', async () => {
      const { controller, lose, after, sendChunk } = await begin();
      lose();
      sendChunk(loud);
      await after(0);
      controller.end();
      await after(GAP_MARK_DELAY_MS);
      expect(useConversationStore.getState().events).toEqual([]);
    });
  });

  it('puts a line together whose connection dropped halfway', async () => {
    const { handlers, lose, after } = await begin();
    handlers().onPartial({ type: 'partial', text: '어제 카페에', language: 'ko' });
    handlers().onFinal({
      type: 'final',
      original: '',
      translation: 'Yesterday I went',
      language: 'ko',
      commitReason: 'lcp',
    });
    handlers().onPartial({ type: 'partial', text: '', language: 'ko' });
    lose();
    await after(0);
    await after(CLOSING_LINE_LIMIT_MS);
    handlers().onFinal({ ...final('어제 카페에 갔어요.'), translation: 'to a cafe.' });

    expect(useConversationStore.getState().entries[0]?.translation).toBe(
      'Yesterday I went to a cafe.',
    );
  });

  it('keeps names and room while the seat is kept', async () => {
    const { handlers, lose, after } = await begin();
    handlers().onFinal(final('one'));
    conversationActions.nameSpeaker('Speaker 1', 'Minji');
    lose();
    await after(0);
    expect(useConversationStore.getState()).toMatchObject({
      speakerNames: { 'Speaker 1': 'Minji' },
      room: { code: 'ABC234' },
    });
  });

  it('does not give an old name to a new speaker when the seat was gone', async () => {
    const { handlers, lose, after, openSession, session } = await begin();
    handlers().onRoom(roster('me'));
    handlers().onFinal(final('one'));
    conversationActions.nameSpeaker('Speaker 1', 'Minji');
    openSession.mockImplementationOnce(async (options) => {
      const fresh = fakeSession(null, options.room!.code);
      fresh.resumeToken = 'token-new';
      return fresh;
    });
    lose();
    await after(0);
    expect(phase()).toBe('recording');
    openSession.mock.calls[1]![0].handlers.onFinal(final('two'));

    const { entries, speakerNames } = useConversationStore.getState();
    expect(speakerNames).toEqual({});
    expect(entries.map((entry) => speakerNameOf(entry, speakerNames))).toEqual([
      'Minji',
      undefined,
    ]);
    conversationActions.nameSpeaker('Speaker 1', 'Jisu');
    const later = useConversationStore.getState();
    expect(later.entries.map((entry) => speakerNameOf(entry, later.speakerNames))).toEqual([
      'Minji',
      'Jisu',
    ]);
    expect(session().close).toHaveBeenCalled();
  });

  it('tries with growing pauses, then pauses with today’s error', async () => {
    const { lose, after, openSession, microphone } = await begin();
    openSession.mockRejectedValue(offline());
    lose();
    for (const pause of RECONNECT_PAUSES_MS) {
      expect(phase()).toBe('reconnecting');
      await after(pause);
    }
    expect(openSession).toHaveBeenCalledTimes(1 + RECONNECT_PAUSES_MS.length);
    expect(useConversationStore.getState()).toMatchObject({
      phase: 'paused',
      error: 'connectionLost',
      room: { code: 'ABC234' },
    });
    expect(microphone.stop).toHaveBeenCalled();
    await after(60_000);
    expect(openSession).toHaveBeenCalledTimes(1 + RECONNECT_PAUSES_MS.length);
  });

  it('gives up when each try is lost again at once, as with two phones on one seat', async () => {
    const { lose, after, openSession } = await begin();
    for (const pause of RECONNECT_PAUSES_MS) {
      lose('session_replaced');
      await after(pause);
      expect(phase()).toBe('recording');
    }
    lose('session_replaced');
    await after(0);
    expect(useConversationStore.getState()).toMatchObject({
      phase: 'paused',
      error: 'connectionLost',
    });
    expect(openSession).toHaveBeenCalledTimes(1 + RECONNECT_PAUSES_MS.length);
  });

  it('starts counting tries again after a connection that lasted', async () => {
    const { lose, after, openSession } = await begin();
    for (let drops = 0; drops <= RECONNECT_PAUSES_MS.length; drops += 1) {
      await after(STABLE_CONNECTION_MS);
      lose();
      await after(0);
      expect(phase()).toBe('recording');
    }
    expect(openSession).toHaveBeenCalledTimes(2 + RECONNECT_PAUSES_MS.length);
  });

  it('goes on listening on a bad network that drops every few seconds', async () => {
    const { lose, after, openSession, microphone } = await begin({}, newRoom());
    for (let drops = 0; drops < 6; drops += 1) {
      await after(6_000);
      openSession.mockRejectedValueOnce(offline());
      lose();
      await after(1_000);
      expect(phase()).toBe('recording');
    }
    expect(microphone.stop).not.toHaveBeenCalled();
  });

  it('End while reconnecting leaves the microphone off and tells the server once', async () => {
    const { controller, lose, after, openSession, microphone, sessions } = await begin();
    openSession.mockRejectedValueOnce(offline());
    lose();
    await after(0);
    microphone.start.mockClear();
    controller.end();
    expect(microphone.stop).toHaveBeenCalled();
    await after(60_000);

    expect(phase()).toBe('idle');
    expect(microphone.start).not.toHaveBeenCalled();
    expect(openSession).toHaveBeenCalledTimes(3);
    expect(openSession.mock.calls[2]![0]).toMatchObject({
      room: { joining: true },
      resume: { token: 'token-1' },
    });
    expect(sessions.at(-1)!.close).toHaveBeenCalledTimes(1);
    expect(useConversationStore.getState()).toMatchObject({ room: null, participantId: null });
  });

  it('End while a try is opening closes what it opened', async () => {
    const { controller, lose, after, openSession, microphone } = await begin();
    const opening = deferred<LiveSession>();
    openSession.mockImplementationOnce(() => opening.promise);
    lose();
    await after(0);
    controller.end();
    microphone.start.mockClear();
    const late = fakeSession(null, 'ABC234');
    opening.resolve(late);
    await after(0);
    expect(late.close).toHaveBeenCalled();
    expect(microphone.start).not.toHaveBeenCalled();
    expect(phase()).toBe('idle');
  });

  it('Pause while reconnecting turns the microphone off and still keeps the seat', async () => {
    const { controller, lose, after, openSession, microphone } = await begin();
    openSession.mockRejectedValueOnce(offline());
    lose();
    await after(0);
    controller.pause();
    expect(microphone.stop).toHaveBeenCalled();
    microphone.start.mockClear();
    await after(1_000);
    expect(phase()).toBe('paused');
    expect(openSession).toHaveBeenCalledTimes(3);
    expect(microphone.start).not.toHaveBeenCalled();

    await controller.resume();
    expect(phase()).toBe('recording');
    expect(openSession).toHaveBeenCalledTimes(3);
  });

  it('reconnects a paused conversation without the microphone', async () => {
    const { controller, lose, after, openSession, microphone } = await begin();
    controller.pause();
    microphone.start.mockClear();
    lose();
    await after(0);
    expect(useConversationStore.getState()).toMatchObject({ phase: 'paused', error: null });
    expect(openSession).toHaveBeenCalledTimes(2);
    expect(microphone.start).not.toHaveBeenCalled();
  });

  it('Resume during a quiet reconnect waits for it instead of opening a second one', async () => {
    const { controller, lose, after, openSession, microphone } = await begin();
    openSession.mockRejectedValueOnce(offline());
    controller.pause();
    lose();
    await after(0);
    microphone.start.mockClear();
    await controller.resume();
    expect(phase()).toBe('resuming');
    expect(microphone.start).toHaveBeenCalledTimes(1);
    await after(1_000);
    expect(phase()).toBe('recording');
    expect(openSession).toHaveBeenCalledTimes(3);
  });

  it('a quiet reconnect that fails after Resume pauses with the error', async () => {
    const { controller, lose, after, openSession } = await begin();
    openSession.mockRejectedValue(offline());
    controller.pause();
    lose();
    await after(0);
    await controller.resume();
    await after(60_000);
    expect(useConversationStore.getState()).toMatchObject({
      phase: 'paused',
      error: 'connectionLost',
    });
  });

  it('the background during a reconnect stops it, and the foreground resumes the seat', async () => {
    const { controller, lose, after, openSession, microphone } = await begin();
    openSession.mockRejectedValueOnce(offline());
    lose();
    await after(0);
    controller.enterBackground();
    expect(microphone.stop).toHaveBeenCalled();
    await after(60_000);
    expect(openSession).toHaveBeenCalledTimes(2);
    controller.enterForeground();
    await after(0);
    expect(phase()).toBe('recording');
    expect(openSession.mock.calls[2]![0].resume).toMatchObject({ token: 'token-1' });
  });

  it('keeps the seat when the background comes while a try is opening', async () => {
    const { controller, lose, after, openSession, sessions } = await begin();
    const open = openSession.getMockImplementation()!;
    const gate = deferred();
    openSession.mockImplementationOnce(async (options) => {
      await gate.promise;
      return open(options);
    });
    lose();
    await after(0);
    controller.enterBackground();
    gate.resolve();
    await after(0);
    expect(sessions).toHaveLength(2);
    expect(sessions[1]!.close).not.toHaveBeenCalled();
    expect(sessions[1]!.stepAway).toHaveBeenCalled();
  });

  it('resumes at once from the background, without waiting out the pause between tries', async () => {
    const { controller, lose, after, openSession } = await begin();
    openSession.mockRejectedValueOnce(offline()).mockRejectedValueOnce(offline());
    lose();
    await after(1_000);
    controller.enterBackground();
    controller.enterForeground();
    await after(0);
    expect(phase()).toBe('recording');
    await after(60_000);
    expect(openSession).toHaveBeenCalledTimes(4);
  });

  it('a conversation started after End is not touched by the old tries', async () => {
    const { controller, lose, after, openSession } = await begin();
    openSession.mockRejectedValueOnce(offline()).mockRejectedValueOnce(offline());
    lose();
    await after(0);
    controller.end();
    await controller.start();
    await after(60_000);
    expect(phase()).toBe('recording');
    expect(openSession).toHaveBeenCalledTimes(4);
    expect(openSession.mock.calls[3]![0].resume).toBeUndefined();
  });

  it.each([
    ['conversation_not_found', 'roomEnded'],
    ['room_ended', 'roomEnded'],
    ['removed_from_room', 'removedFromRoom'],
  ])('a guest refused with %s stops trying and forgets the room', async (reason, error) => {
    const { handlers, lose, after, openSession } = await begin();
    handlers().onRoom(roster('p1'));
    openSession.mockRejectedValueOnce(refuse(reason));
    lose();
    await after(0);
    expect(openSession.mock.calls[1]![0].room).toMatchObject({ code: 'ABC234', joining: true });
    expect(useConversationStore.getState()).toMatchObject({
      phase: 'paused',
      error,
      room: null,
      roster: null,
    });
    await after(60_000);
    expect(openSession).toHaveBeenCalledTimes(2);
  });

  it('does not reconnect to a room the host closed', async () => {
    const { lose, after, openSession } = await begin();
    lose('room_ended');
    await after(60_000);
    expect(openSession).toHaveBeenCalledTimes(1);
    expect(useConversationStore.getState().error).toBe('roomEnded');
  });

  it('never puts the token on screen state or in usage events', async () => {
    const { controller, lose, after, track } = await begin();
    lose();
    await after(0);
    controller.end();
    expect(JSON.stringify(useConversationStore.getState())).not.toContain('token-1');
    expect(JSON.stringify(track.mock.calls)).not.toContain('token-1');
  });

  it('flushes host room controls pressed while reconnecting once the session reopens', async () => {
    const { controller, sessions, lose, after, openSession } = await begin();
    openSession.mockRejectedValueOnce(offline());
    lose();
    await after(0);
    expect(phase()).toBe('reconnecting');

    controller.setMic('guest-1', false);
    controller.setMic('guest-1', true);
    controller.removeParticipant('guest-2');
    expect(sessions[0]!.setMic).not.toHaveBeenCalled();

    await after(1_000);
    expect(phase()).toBe('recording');
    expect(sessions).toHaveLength(2);
    expect(sessions[1]!.setMic).toHaveBeenCalledTimes(1);
    expect(sessions[1]!.setMic).toHaveBeenCalledWith('guest-1', true);
    expect(sessions[1]!.removeParticipant).toHaveBeenCalledWith('guest-2');
  });
});
