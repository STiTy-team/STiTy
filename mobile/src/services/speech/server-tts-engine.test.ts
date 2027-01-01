import { ServerTtsEngine, type FallbackReason, type SpeechRequest } from './server-tts-engine';
import { SpeechPlayer, type TtsEngine, type Utterance } from './speech-player';

const SAMPLE_RATE = 24_000;

const audioOf = (ms: number): string =>
  btoa('\x10'.repeat(Math.round((ms / 1_000) * SAMPLE_RATE) * 2));

const line = (text: string, extra: Partial<Utterance> = {}): Utterance => ({
  text,
  language: 'en',
  route: 'speaker',
  ...extra,
});

/** Everything heard, in order: `server:<ms>` for played audio and `phone:<text>` for the phone. */
const setup = ({ available = true, shortens = false, hurries = true } = {}) => {
  const state = { available, shortens };
  const waiting: { lineId: string; text: string }[] = [];
  const heard: string[] = [];
  const requests: SpeechRequest[] = [];
  const spoken: string[] = [];
  const fallbacks: FallbackReason[] = [];
  let nativeFinished!: (id: string) => void;
  let nativeFailed!: (id: string) => void;
  let playbackFinished!: (id: string) => void;
  let playbackFailed!: (id: string, playedMs: number) => void;
  const subscription = { remove: jest.fn() };

  const native = {
    setOutputRoute: jest.fn(),
    speak: jest.fn((_id: string, text: string) => void heard.push(`phone:${text}`)),
    stopSpeaking: jest.fn(),
    onFinished: (cb) => {
      nativeFinished = cb;
      return subscription;
    },
    onFailed: (cb) => {
      nativeFailed = cb;
      return subscription;
    },
  } satisfies TtsEngine;
  const server = {
    isAvailable: () => state.available,
    canShorten: () => state.shortens,
    canHurry: () => hurries,
    hurried: jest.fn(),
    shorten: jest.fn((line: { lineId: string; text: string }) => void waiting.push(line)),
    speak: jest.fn((request: SpeechRequest) => void requests.push(request)),
    stopSpeaking: jest.fn(),
  };
  const ended: string[] = [];
  const playback = {
    play: jest.fn((id: string, audio: string, sampleRate: number, last: boolean) => {
      const ms = atob(audio).length / 2 / (sampleRate / 1_000);
      if (ms > 0) heard.push(`server:${ms}`);
      if (last) ended.push(id);
    }),
    stop: jest.fn(),
    onFinished: (cb: (id: string) => void) => {
      playbackFinished = cb;
      return subscription;
    },
    onFailed: (cb: (id: string, playedMs: number) => void) => {
      playbackFailed = cb;
      return subscription;
    },
  };

  const engine = new ServerTtsEngine(native, server, playback, (reason) => fallbacks.push(reason));
  const player = new SpeechPlayer((utterance) => spoken.push(utterance.text), { engine });
  const requestFor = (text: string) => {
    const request = requests.findLast((candidate) => candidate.text === text);
    if (!request) throw new Error(`"${text}" was never asked for`);
    return request.utteranceId;
  };

  return {
    state,
    heard,
    requests,
    spoken,
    fallbacks,
    ended,
    native,
    server,
    playback,
    engine,
    player,
    texts: () => requests.map(({ text }) => text),
    waiting,
    shortened: (text: string, short: string) =>
      engine.onShortened({
        lineId: waiting.find((line) => line.text === text)!.lineId,
        text: short,
      }),
    chunk: (text: string, seq: number, last: boolean, ms = 1_000) =>
      engine.onSpeech({
        utteranceId: requestFor(text),
        seq,
        last,
        sampleRate: SAMPLE_RATE,
        audio: audioOf(ms),
      }),
    refuse: (text: string) =>
      engine.onSpeechFailed({ utteranceId: requestFor(text), reason: 'busy' }),
    finishPlayback: (id: string) => playbackFinished(id),
    failPlayback: (id: string, playedMs: number) => playbackFailed(id, playedMs),
    finishNative: (id: string) => nativeFinished(id),
    failNative: (id: string) => nativeFailed(id),
  };
};

beforeEach(() => {
  jest.useFakeTimers();
  jest.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
});

describe('without an available server', () => {
  it('speaks with the phone exactly as before and sends the server nothing', () => {
    const t = setup({ available: false });
    t.player.enqueue(line('One.', { speaker: 'Speaker 1' }));
    t.player.enqueue(line('Two.', { speaker: 'Speaker 1' }));
    t.player.enqueue(line('Three.', { speaker: 'Speaker 2' }));

    expect(t.native.speak).toHaveBeenCalledWith('1', 'One.', 'en-US', 1.15);
    t.finishNative('1');
    expect(t.native.speak).toHaveBeenLastCalledWith('2', 'Two. Three.', 'en-US', 1.25);
    expect(t.player.activeRoute).toBe('speaker');
    t.player.stop();

    expect(t.native.stopSpeaking).toHaveBeenCalledTimes(1);
    expect(t.server.speak).not.toHaveBeenCalled();
    expect(t.server.stopSpeaking).not.toHaveBeenCalled();
    expect(t.playback.play).not.toHaveBeenCalled();
    expect(t.playback.stop).not.toHaveBeenCalled();
  });

  it('passes on a failure of the phone voice', () => {
    const t = setup({ available: false });
    t.player.enqueue(line('One.'));
    t.failNative('1');
    expect(t.player.isSpeaking).toBe(false);
    expect(t.spoken).toEqual([]);
  });
});

describe('playing server speech', () => {
  it('asks with the rate and speaker, and finishes only after the audio has been heard', () => {
    const t = setup();
    t.player.enqueue(line('Hello there, friend.', { speaker: 'Speaker 1' }));
    expect(t.requests).toEqual([
      {
        utteranceId: '1',
        text: 'Hello there, friend.',
        language: 'en',
        rate: 1.15,
        speaker: 'Speaker 1',
      },
    ]);

    t.chunk('Hello there, friend.', 0, false, 500);
    t.chunk('Hello there, friend.', 1, true, 700);
    expect(t.heard).toEqual(['server:500', 'server:700']);
    expect(t.ended).toEqual(['1']);
    expect(t.spoken).toEqual([]);

    t.finishPlayback('1');
    t.finishPlayback('1');
    expect(t.spoken).toEqual(['Hello there, friend.']);
    expect(t.native.speak).not.toHaveBeenCalled();
    jest.runAllTimers();
    expect(t.fallbacks).toEqual([]);
  });

  it('does not count as audible until audio plays, so the microphone stays open', () => {
    const t = setup();
    t.player.enqueue(line('Hello.'));
    expect(t.player.isSpeaking).toBe(true);
    expect(t.player.activeRoute).toBeNull();

    t.chunk('Hello.', 0, false, 500);
    expect(t.player.activeRoute).toBe('speaker');
    jest.advanceTimersByTime(900);
    expect(t.player.activeRoute).toBeNull();
    t.chunk('Hello.', 1, true, 500);
    expect(t.player.activeRoute).toBe('speaker');
  });

  it('asks for one sentence at a time and plays them as one utterance', () => {
    const t = setup();
    const first = 'This is a first sentence that is long enough.';
    const second = 'And this is the second one, also long enough.';
    t.player.enqueue(line(`${first} ${second}`));
    expect(t.texts()).toEqual([first]);

    t.chunk(first, 0, false, 100);
    expect(t.texts()).toEqual([first]);
    t.chunk(first, 1, true, 150);
    expect(t.texts()).toEqual([first, second]);
    expect(t.ended).toEqual([]);
    t.chunk(second, 0, true, 200);
    expect(t.heard).toEqual(['server:100', 'server:150', 'server:200']);
    expect(t.ended).toEqual(['1']);
  });

  it('ignores a repeated chunk and treats a missing one as a failure', () => {
    const t = setup();
    t.player.enqueue(line('One, two, three.'));
    t.chunk('One, two, three.', 0, false, 100);
    t.chunk('One, two, three.', 0, false, 100);
    expect(t.heard).toEqual(['server:100']);
    t.chunk('One, two, three.', 2, true, 100);
    t.finishPlayback('1');
    expect(t.heard).toEqual(['server:100', 'phone:two, three.']);
    expect(t.fallbacks).toEqual(['server']);
  });
});

describe('asking ahead', () => {
  it('plays a line at once when its audio is already there', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    expect(t.texts()).toEqual(['First.']);
    t.chunk('First.', 0, true, 100);
    expect(t.texts()).toEqual(['First.', 'Second.']);
    t.chunk('Second.', 0, true, 200);
    expect(t.heard).toEqual(['server:100']);

    t.finishPlayback('1');
    expect(t.heard).toEqual(['server:100', 'server:200']);
    expect(t.texts()).toEqual(['First.', 'Second.']);
    t.finishPlayback('2');
    expect(t.spoken).toEqual(['First.', 'Second.']);
  });

  it('asks only for the added words when the waiting line grows, even at another rate', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    t.chunk('First.', 0, true, 100);
    t.chunk('Second.', 0, true, 200);
    t.player.enqueue(line('Third.'));
    t.player.enqueue(line('넷째.', { language: 'ko' }));
    expect(t.texts()).toEqual(['First.', 'Second.', 'Third.']);

    t.chunk('Third.', 0, true, 300);
    t.finishPlayback('1');
    expect(t.heard).toHaveLength(3);
    t.finishPlayback('2');
    expect(t.spoken).toEqual(['First.', 'Second. Third.']);
    expect(t.texts()).toEqual(['First.', 'Second.', 'Third.', '넷째.']);
  });

  it('asks again and ignores the old answer when another line is spoken instead', () => {
    const t = setup();
    t.engine.prefetch('Yes', 'en-US', 1.15);
    t.engine.speak('9', 'Yesterday', 'en-US', 1.15);
    expect(t.server.stopSpeaking).toHaveBeenCalledTimes(1);
    expect(t.texts()).toEqual(['Yes', 'Yesterday']);

    t.chunk('Yes', 0, true, 100);
    expect(t.heard).toEqual([]);
    t.chunk('Yesterday', 0, true, 200);
    expect(t.heard).toEqual(['server:200']);
  });

  it('keeps speakers apart, but joins them rather than drop a line over the cap', () => {
    const t = setup();
    t.player.enqueue(line('Playing.'));
    for (let i = 1; i <= 7; i += 1)
      t.player.enqueue(line(`Line ${i}.`, { speaker: `Speaker ${i % 2}` }));

    expect(t.player.queuedCount).toBe(6);
    t.chunk('Playing.', 0, true);
    t.finishPlayback('1');
    t.chunk('Line 1.', 0, true);
    t.chunk('Line 2.', 0, true);
    t.finishPlayback('2');
    expect(t.spoken).toEqual(['Playing.', 'Line 1. Line 2.']);
    expect(t.requests.slice(0, 3).map(({ speaker }) => speaker)).toEqual([
      undefined,
      'Speaker 1',
      'Speaker 1',
    ]);
  });
});

describe('when lines wait', () => {
  it('plays audio made at the normal speed faster, and the next line too while others follow', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    t.chunk('First.', 0, true, 1_000);
    t.chunk('Second.', 0, true, 1_000);
    t.player.enqueue(line('Third.'));
    t.player.enqueue(line('Fourth.'));
    t.chunk('Third.', 0, true, 1_000);
    t.chunk('Fourth.', 0, true, 1_000);
    t.finishPlayback('1');

    const [first, second, third] = t.heard.map((each) => Number(each.split(':')[1]));
    const madeFor = t.requests.map(({ rate }) => rate);
    expect(first).toBe(1_000);
    expect(madeFor.slice(1, 3)).toEqual([1.15, 1.25]);
    expect(Math.abs(second! - (1_000 * 1.15) / 1.35)).toBeLessThan(30);
    expect(Math.abs(third! - (1_000 * 1.25) / 1.35)).toBeLessThan(30);
    expect(t.server.hurried).toHaveBeenCalledTimes(3);
    expect(t.server.hurried).toHaveBeenCalledWith(
      expect.objectContaining({ utteranceId: t.requests[1]!.utteranceId, seq: 0, end: 24_000 }),
    );
  });

  it('plays audio as it came when the server cannot be told', () => {
    const t = setup({ hurries: false });
    for (const text of ['First.', 'Second.', 'Third.']) t.player.enqueue(line(text));
    t.chunk('First.', 0, true, 1_000);
    t.chunk('Second.', 0, true, 1_000);
    t.finishPlayback('1');
    expect(t.heard).toEqual(['server:1000', 'server:1000']);
    expect(t.server.hurried).not.toHaveBeenCalled();
  });
});

describe('falling back to the phone voice', () => {
  it('happens when the first audio takes longer than 1500 ms, and late audio is ignored', () => {
    const t = setup();
    t.player.enqueue(line('Hello there.'));
    jest.advanceTimersByTime(1_499);
    expect(t.heard).toEqual([]);
    jest.advanceTimersByTime(1);
    expect(t.heard).toEqual(['phone:Hello there.']);
    expect(t.server.stopSpeaking).toHaveBeenCalledTimes(1);

    t.chunk('Hello there.', 0, true);
    expect(t.playback.play).not.toHaveBeenCalled();
    t.finishNative('1');
    expect(t.spoken).toEqual(['Hello there.']);
    expect(t.fallbacks).toEqual(['timeout']);
  });

  it('asks for the next line while the phone speaks the current one', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    jest.advanceTimersByTime(1_500);
    expect(t.texts()).toEqual(['First.', 'Second.']);
    expect(t.server.stopSpeaking).toHaveBeenCalledTimes(1);

    t.chunk('Second.', 0, true, 200);
    t.finishNative('1');
    expect(t.heard).toEqual(['phone:First.', 'server:200']);
  });

  it('happens at once when the server refuses, and leaves the next line alone', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    t.refuse('First.');
    expect(t.heard).toEqual(['phone:First.']);
    expect(t.server.stopSpeaking).not.toHaveBeenCalled();
    t.chunk('Second.', 0, true, 200);
    t.finishNative('1');
    expect(t.heard).toEqual(['phone:First.', 'server:200']);
  });

  it('happens as soon as a line starts whose early request had failed', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    t.chunk('First.', 0, true, 100);
    t.refuse('Second.');
    t.finishPlayback('1');
    expect(t.heard).toEqual(['server:100', 'phone:Second.']);
  });

  it('halfway through, waits for the audio and speaks only the clauses not heard yet', () => {
    const t = setup();
    const text = 'If we leave now, we will make it.';
    t.player.enqueue(line(text));
    t.chunk(text, 0, false, 800);
    t.refuse(text);
    expect(t.heard).toEqual(['server:800']);
    expect(t.ended).toEqual(['1']);

    t.finishPlayback('1');
    expect(t.heard).toEqual(['server:800', 'phone:we will make it.']);
    expect(t.spoken).toEqual([]);
    t.finishNative('1');
    expect(t.spoken).toEqual([text]);
  });

  it('halfway through, repeats and loses no word when the server says what it spoke', () => {
    const t = setup();
    const text = 'Well, yes, if we leave now, we will make it.';
    t.player.enqueue(line(text));
    t.engine.onSpeech({
      utteranceId: '1',
      seq: 0,
      last: false,
      sampleRate: SAMPLE_RATE,
      audio: audioOf(800),
      text: 'Well, yes, if we leave now,',
    });
    t.refuse(text);
    t.finishPlayback('1');
    expect(t.heard).toEqual(['server:800', 'phone:we will make it.']);
  });

  it('halfway through, waits 1500 ms from the end of the audio, not from its start', () => {
    const t = setup();
    t.player.enqueue(line('One, two.'));
    t.chunk('One, two.', 0, false, 3_000);
    jest.advanceTimersByTime(4_400);
    expect(t.fallbacks).toEqual([]);
    jest.advanceTimersByTime(100);
    expect(t.fallbacks).toEqual(['timeout']);
    t.finishPlayback('1');
    expect(t.heard).toEqual(['server:3000', 'phone:two.']);
  });

  it('on disconnect speaks the current line, keeps finished audio and tells no server', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    t.state.available = false;
    t.engine.onDisconnected();
    expect(t.heard).toEqual(['phone:First.']);
    t.finishNative('1');
    expect(t.heard).toEqual(['phone:First.', 'phone:Second.']);
    t.finishNative('2');
    expect(t.spoken).toEqual(['First.', 'Second.']);
    expect(t.server.stopSpeaking).not.toHaveBeenCalled();
    expect(t.fallbacks).toEqual(['disconnected']);
  });

  it('on a playback error speaks from the clause that was cut off', () => {
    const t = setup();
    const text = 'One is here, two is there, three is gone.';
    t.player.enqueue(line(text));
    t.chunk(text, 0, false, 1_000);
    t.chunk(text, 1, false, 1_000);
    t.chunk(text, 2, true, 1_000);
    t.failPlayback('1', 1_400);
    expect(t.playback.stop).toHaveBeenCalledTimes(1);
    expect(t.heard.at(-1)).toBe('phone:two is there, three is gone.');
    t.finishPlayback('1');
    expect(t.spoken).toEqual([]);
    t.finishNative('1');
    expect(t.spoken).toEqual([text]);
    expect(t.fallbacks).toEqual(['playback']);
  });

  it('speaks the whole line when the audio output cannot start or throws', () => {
    const t = setup();
    t.player.enqueue(line('Hello.'));
    t.chunk('Hello.', 0, true);
    t.failPlayback('1', 0);
    expect(t.heard.at(-1)).toBe('phone:Hello.');
    t.finishNative('1');

    t.playback.play.mockImplementationOnce(() => {
      throw new Error('no output');
    });
    t.player.enqueue(line('Again.'));
    t.chunk('Again.', 0, true);
    expect(t.heard.at(-1)).toBe('phone:Again.');
  });

  it('moves on when playback never reports its end', () => {
    const t = setup();
    t.player.enqueue(line('Hello.'));
    t.chunk('Hello.', 0, true, 1_000);
    jest.advanceTimersByTime(4_999);
    expect(t.player.isSpeaking).toBe(true);
    jest.advanceTimersByTime(1);
    expect(t.player.isSpeaking).toBe(false);
    expect(t.playback.stop).toHaveBeenCalledTimes(1);
    expect(t.native.speak).not.toHaveBeenCalled();
  });
});

describe('stopping', () => {
  it('drops an early request too, and nothing when none is waiting', () => {
    const t = setup();
    t.player.enqueue(line('First.'));
    t.player.enqueue(line('Second.'));
    t.chunk('First.', 0, true, 100);
    t.player.stop();
    expect(t.server.stopSpeaking).toHaveBeenCalledTimes(1);
    t.chunk('Second.', 0, true, 100);
    expect(t.heard).toEqual(['server:100']);
    t.player.stop();
    expect(t.server.stopSpeaking).toHaveBeenCalledTimes(1);
  });

  it('silences playback at once, drops the queue at the server and ignores late events', () => {
    const t = setup();
    t.player.enqueue(line('One, two.'));
    t.player.enqueue(line('Next.'));
    t.chunk('One, two.', 0, false, 1_000);
    t.player.stop();
    expect(t.playback.stop).toHaveBeenCalledTimes(1);
    expect(t.server.stopSpeaking).toHaveBeenCalledTimes(1);

    t.chunk('One, two.', 1, true);
    t.refuse('One, two.');
    t.finishPlayback('1');
    t.failPlayback('1', 0);
    t.finishNative('1');
    jest.runAllTimers();
    expect(t.heard).toEqual(['server:1000']);
    expect(t.spoken).toEqual([]);
    expect(t.fallbacks).toEqual([]);

    t.player.enqueue(line('After.'));
    t.chunk('After.', 0, true, 50);
    t.finishPlayback('2');
    expect(t.heard).toEqual(['server:1000', 'server:50']);
    expect(t.spoken).toEqual(['After.']);
  });

  it('while still waiting for audio, never speaks the line', () => {
    const t = setup();
    t.player.enqueue(line('Hello.'));
    t.player.stop();
    jest.runAllTimers();
    expect(t.heard).toEqual([]);
    expect(t.playback.stop).not.toHaveBeenCalled();
  });

  it('while the phone voice finishes a line, stops that too', () => {
    const t = setup();
    t.player.enqueue(line('Hello.'));
    t.refuse('Hello.');
    t.player.stop();
    expect(t.native.stopSpeaking).toHaveBeenCalledTimes(1);
    t.failNative('1');
    expect(t.player.isSpeaking).toBe(false);
    expect(t.spoken).toEqual([]);
  });
});

describe('a server that keeps failing', () => {
  const miss = (t: ReturnType<typeof setup>, text: string, id: string) => {
    t.player.enqueue(line(text));
    jest.advanceTimersByTime(1_500);
    expect(t.heard.at(-1)).toBe(`phone:${text}`);
    t.finishNative(id);
  };

  it('is left alone for 30 s after three misses in a row, then asked again', () => {
    const t = setup();
    miss(t, 'One.', '1');
    miss(t, 'Two.', '2');
    miss(t, 'Three.', '3');

    t.player.enqueue(line('Four.'));
    expect(t.heard.at(-1)).toBe('phone:Four.');
    expect(t.texts()).toEqual(['One.', 'Two.', 'Three.']);
    t.finishNative('4');

    jest.advanceTimersByTime(30_000);
    t.player.enqueue(line('Five.'));
    expect(t.texts().at(-1)).toBe('Five.');
  });

  it('starts counting again once audio arrives', () => {
    const t = setup();
    miss(t, 'One.', '1');
    miss(t, 'Two.', '2');
    t.player.enqueue(line('Three.'));
    t.chunk('Three.', 0, true);
    t.finishPlayback('3');
    miss(t, 'Four.', '4');

    t.player.enqueue(line('Five.'));
    expect(t.texts().at(-1)).toBe('Five.');
  });
});

describe('a shorter wording for lines that wait', () => {
  const SECOND = 'Well, you know, the second line.';

  const busy = () => {
    const t = setup({ shortens: true });
    t.player.enqueue(line('One.'));
    t.chunk('One.', 0, true, 3_000);
    return t;
  };

  it('asks only for lines that wait, and says the short one', () => {
    const t = busy();
    expect(t.waiting).toEqual([]);
    t.player.enqueue(line(SECOND));
    expect(t.server.shorten).toHaveBeenCalledWith({ lineId: '1', text: SECOND, language: 'en' });
    t.shortened(SECOND, 'The second line.');
    expect(t.texts()).toEqual(['One.', 'The second line.']);
    t.chunk('The second line.', 0, true);
    t.finishPlayback('1');
    t.finishPlayback('2');
    expect(t.heard).toEqual(['server:3000', 'server:1000']);
    expect(t.spoken).toEqual(['One.', 'The second line.']);
  });

  it('prepares the full line when no answer comes, and ignores a late one', () => {
    const t = busy();
    t.player.enqueue(line(SECOND));
    expect(t.texts()).toEqual(['One.']);
    jest.advanceTimersByTime(800);
    expect(t.texts()).toEqual(['One.', SECOND]);
    t.chunk(SECOND, 0, true);
    t.shortened(SECOND, 'The second line.');
    t.finishPlayback('1');
    expect(t.texts()).toEqual(['One.', SECOND]);
    expect(t.heard).toEqual(['server:3000', 'server:1000']);
    expect(t.server.stopSpeaking).not.toHaveBeenCalled();
  });

  it('does not ask when the voice is about to be free', () => {
    const t = busy();
    jest.advanceTimersByTime(2_500);
    t.player.enqueue(line(SECOND));
    expect(t.waiting).toEqual([]);
    expect(t.texts()).toEqual(['One.', SECOND]);
  });

  it('says the full line when its turn comes before the answer', () => {
    const t = busy();
    t.player.enqueue(line(SECOND));
    t.finishPlayback('1');
    t.shortened(SECOND, 'The second line.');
    jest.advanceTimersByTime(800);
    expect(t.texts()).toEqual(['One.', SECOND]);
  });

  it('shortens one line of several without asking twice for the others', () => {
    const t = busy();
    t.player.enqueue(line(SECOND));
    t.player.enqueue(line('And a third one.'));
    t.shortened(SECOND, 'The second line.');
    t.chunk('The second line.', 0, true);
    t.shortened('And a third one.', 'A third one.');
    expect(t.texts()).toEqual(['One.', 'The second line.', 'A third one.']);
    expect(t.server.stopSpeaking).not.toHaveBeenCalled();
  });

  it('leaves nothing behind after a stop', () => {
    const t = busy();
    t.player.enqueue(line(SECOND));
    t.player.stop();
    t.shortened(SECOND, 'The second line.');
    jest.advanceTimersByTime(800);
    expect(t.texts()).toEqual(['One.']);
  });

  it('never asks a server that does not offer it', () => {
    const t = setup();
    t.player.enqueue(line('One.'));
    t.player.enqueue(line(SECOND));
    expect(t.server.shorten).not.toHaveBeenCalled();
    expect(t.texts()).toEqual(['One.']);
    t.chunk('One.', 0, true);
    expect(t.texts()).toEqual(['One.', SECOND]);
  });
});
