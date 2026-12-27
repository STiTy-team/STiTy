import { AsrSession, SessionOpenError, SessionRefusedError } from './asr-session';

class FakeWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static instances: FakeWebSocket[] = [];

  readyState = FakeWebSocket.CONNECTING;
  binaryType = 'blob';
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: ((event: { code: number; reason: string }) => void) | null = null;
  send = jest.fn();
  close = jest.fn(() => {
    this.readyState = 3;
  });

  constructor(readonly url: string) {
    FakeWebSocket.instances.push(this);
  }

  receive(message: object) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }

  accept() {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.();
    this.receive({ type: 'hello' });
  }

  serverClose(code = 1000, reason = '') {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }

  sentTypes() {
    return this.send.mock.calls.map(([data]) => JSON.parse(data as string).type as string);
  }
}

const socket = () => FakeWebSocket.instances[FakeWebSocket.instances.length - 1]!;

const handlers = () => ({
  onPartial: jest.fn(),
  onFinal: jest.fn(),
  onRoom: jest.fn(),
  onCapacity: jest.fn(),
  onLost: jest.fn(),
});

const openSession = async () => {
  const on = handlers();
  const session = new AsrSession('wss://asr.test/api/v1/ws', on);
  const opened = session.open({ lang: 'ko', targetLang: 'en' });
  socket().accept();
  socket().receive({ type: 'ready' });
  await opened;
  return { session, on, ws: socket() };
};

beforeEach(() => {
  jest.useFakeTimers();
  FakeWebSocket.instances = [];
  (globalThis as unknown as { WebSocket: unknown }).WebSocket = FakeWebSocket;
});
afterEach(() => jest.useRealTimers());

describe('closing a session', () => {
  it('delivers the final the server flushes after stop, then resolves when it closes', async () => {
    const { session, on, ws } = await openSession();

    let closed = false;
    const closing = session.close().then(() => (closed = true));
    expect(ws.sentTypes()).toContain('stop');
    expect(ws.close).not.toHaveBeenCalled();
    expect(session.isOpen).toBe(false);

    ws.receive({ type: 'final', original: '마지막', translation: 'Last', language: 'ko' });
    expect(on.onFinal).toHaveBeenCalledWith(expect.objectContaining({ original: '마지막' }));

    await Promise.resolve();
    expect(closed).toBe(false);
    ws.serverClose();
    await closing;
    expect(on.onLost).not.toHaveBeenCalled();
  });

  it('closes the socket itself when the server never does', async () => {
    const { session, on, ws } = await openSession();

    const closing = session.close();
    jest.advanceTimersByTime(2_000);
    await closing;

    expect(ws.close).toHaveBeenCalled();
    ws.receive({ type: 'final', original: 'too late', language: 'ko' });
    expect(on.onFinal).not.toHaveBeenCalled();
  });

  it('still reports a lost connection while streaming', async () => {
    const { on, ws } = await openSession();
    ws.serverClose();
    expect(on.onLost).toHaveBeenCalledTimes(1);
  });
});

describe('speech', () => {
  it('reports ready.speech, sends requests and routes the answers', async () => {
    const on = { ...handlers(), onSpeech: jest.fn(), onSpeechFailed: jest.fn() };
    const session = new AsrSession('wss://asr.test/api/v1/ws', on);
    const opened = session.open({ lang: 'ko', targetLang: 'en' });
    socket().accept();
    socket().receive({ type: 'ready', speech: true });
    await expect(opened).resolves.toMatchObject({ speech: true });

    const request = { utteranceId: '1', text: 'Hi', language: 'en', rate: 1.15, speaker: 'A' };
    session.speak(request);
    session.stopSpeaking();
    const sent = socket()
      .send.mock.calls.slice(-2)
      .map(([data]) => JSON.parse(data as string));
    expect(sent).toEqual([{ type: 'speak', ...request }, { type: 'stop_speaking' }]);

    socket().receive({
      type: 'speech',
      utteranceId: '1',
      seq: 0,
      last: true,
      sampleRate: 24_000,
      audio: 'AAA=',
    });
    socket().receive({ type: 'speech_failed', utteranceId: '1', reason: 'busy' });
    expect(on.onSpeech).toHaveBeenCalledWith(expect.objectContaining({ utteranceId: '1' }));
    expect(on.onSpeechFailed).toHaveBeenCalledWith(expect.objectContaining({ reason: 'busy' }));
    void session.close();
  });
});

describe('opening a session', () => {
  it('still reads a final that carries sources', async () => {
    const { on, ws } = await openSession();
    ws.receive({
      type: 'final',
      original: 'hi',
      sources: [{ participantId: 'p1', share: 0.9 }],
    });
    expect(on.onFinal).toHaveBeenCalledWith(expect.objectContaining({ original: 'hi' }));
  });

  it('sends the device with start', async () => {
    const session = new AsrSession('wss://asr.test/api/v1/ws', handlers());
    void session.open({ lang: 'ko', targetLang: 'en', device: { platform: 'android' } });
    socket().accept();
    socket().receive({ type: 'hello' });

    const start = JSON.parse(socket().send.mock.calls.at(-1)![0] as string);
    expect(start.device).toEqual({ platform: 'android' });
    expect(start.lateTranslations).toBe(true);
    void session.close();
  });

  it('rejects at once with the server reason when it answers start with an error', async () => {
    const session = new AsrSession('wss://asr.test/api/v1/ws', handlers());
    const opened = session.open({ lang: 'ko', targetLang: 'en' });
    socket().accept();

    socket().receive({ type: 'error', message: 'No free slot', code: 'capacity' });

    const error = await opened.catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(SessionRefusedError);
    expect(error).toMatchObject({ message: 'No free slot', code: 'capacity' });
    expect(socket().close).toHaveBeenCalled();
  });

  it('rejects with the server reason when it closes the socket to refuse the session', async () => {
    const session = new AsrSession('wss://asr.test/api/v1/ws', handlers());
    const opened = session.open({
      lang: 'ko',
      targetLang: 'en',
      conversationId: 'ABC234',
      join: true,
    });
    socket().accept();

    socket().serverClose(4404, 'conversation_not_found');

    const error = await opened.catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(SessionRefusedError);
    expect(error).toMatchObject({ code: 'conversation_not_found' });
  });

  it('rejects when closed before the server is ready', async () => {
    const session = new AsrSession('wss://asr.test/api/v1/ws', handlers());
    const opened = session.open({ lang: 'ko', targetLang: 'en' });
    socket().accept();

    void session.close();
    socket().serverClose();

    await expect(opened).rejects.toBeInstanceOf(SessionOpenError);
  });
});

describe('context and microphone hints', () => {
  it('sends a config with the changed field alone', async () => {
    const { session, ws } = await openSession();
    session.setContext({ glossary: ['을지로=Euljiro'] });
    expect(JSON.parse(ws.send.mock.calls.at(-1)![0] as string)).toEqual({
      type: 'config',
      glossary: ['을지로=Euljiro'],
    });
  });

  it('routes a hint, and reads one it does not know as cleared', async () => {
    const on = { ...handlers(), onAudioHint: jest.fn() };
    const session = new AsrSession('wss://asr.test/api/v1/ws', on);
    const opened = session.open({ lang: 'ko', targetLang: 'en' });
    socket().accept();
    socket().receive({ type: 'ready' });
    await opened;
    socket().receive({ type: 'audio_hint', hint: 'move_closer' });
    socket().receive({ type: 'audio_hint', hint: 'echo' });
    expect(on.onAudioHint.mock.calls.map(([message]) => message.hint)).toEqual(['move_closer', '']);
  });
});

describe('a network that goes silent', () => {
  const pass = (ms: number) => jest.advanceTimersByTime(ms);

  it('is lost within about 8 s of the last answer', async () => {
    const { on, ws } = await openSession();
    for (let second = 0; second < 30; second += 2) {
      pass(2_000);
      expect(ws.sentTypes().at(-1)).toBe('ping');
      ws.receive({ type: 'pong' });
    }
    pass(6_000);
    expect(on.onLost).not.toHaveBeenCalled();
    pass(2_000);
    expect(on.onLost).toHaveBeenCalledTimes(1);
    expect(ws.close).toHaveBeenCalledWith(4_000, expect.anything());
    ws.serverClose(1006);
    pass(60_000);
    expect(on.onLost).toHaveBeenCalledTimes(1);
  });

  it('counts any message as life', async () => {
    const { on, ws } = await openSession();
    pass(2_000);
    ws.receive({ type: 'pong' });
    for (let turn = 0; turn < 10; turn += 1) {
      pass(4_000);
      ws.receive({ type: 'partial', text: 'hi' });
    }
    expect(on.onLost).not.toHaveBeenCalled();
  });

  it('is not assumed of an older server, which never answers pings', async () => {
    const { on } = await openSession();
    pass(10 * 60_000);
    expect(on.onLost).not.toHaveBeenCalled();
  });

  it('is not assumed because the timer itself slept', async () => {
    const { on, ws } = await openSession();
    pass(2_000);
    ws.receive({ type: 'pong' });
    pass(2_000);
    jest.setSystemTime(Date.now() + 10 * 60_000);
    pass(2_000);
    expect(on.onLost).not.toHaveBeenCalled();
    pass(4_000);
    expect(on.onLost).not.toHaveBeenCalled();
    pass(2_000);
    expect(on.onLost).toHaveBeenCalledTimes(1);
  });

  it('does not cut off a closing session', async () => {
    const { session, on, ws } = await openSession();
    pass(2_000);
    ws.receive({ type: 'pong' });
    void session.close();
    pass(60_000);
    expect(on.onLost).not.toHaveBeenCalled();
  });
});

describe('taking a seat back', () => {
  it('sends the token and reads what the server did with it', async () => {
    const session = new AsrSession('wss://asr.test/api/v1/ws', handlers());
    const opened = session.open({
      lang: 'ko',
      targetLang: 'en',
      resumable: true,
      resumeToken: 'secret',
      received: 3,
    });
    socket().accept();
    expect(JSON.parse(socket().send.mock.calls.at(-1)![0] as string)).toMatchObject({
      resumable: true,
      resumeToken: 'secret',
      received: 3,
    });
    socket().receive({ type: 'ready', resumeToken: 'secret', resumed: true });
    await expect(opened).resolves.toMatchObject({ resumeToken: 'secret', resumed: true });
    void session.close();
  });

  it('reads the ready of an older server as nothing to take back', async () => {
    const session = new AsrSession('wss://asr.test/api/v1/ws', handlers());
    const opened = session.open({ lang: 'ko', targetLang: 'en' });
    socket().accept();
    socket().receive({ type: 'ready' });
    await expect(opened).resolves.toMatchObject({ resumeToken: null, resumed: false });
    void session.close();
  });
});
