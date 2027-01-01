import StityAudio from '@modules/stity-audio';

import { computeSpeechRate, SpeechPlayer, type TtsEngine } from './speech-player';

jest.mock('@modules/stity-audio', () => {
  const listeners = new Map<string, Set<(payload: { utteranceId: string }) => void>>();
  return {
    __esModule: true,
    default: {
      addListener: jest.fn((event: string, cb: (payload: { utteranceId: string }) => void) => {
        if (!listeners.has(event)) listeners.set(event, new Set());
        listeners.get(event)!.add(cb);
        return {
          remove: jest.fn(() => {
            listeners.get(event)?.delete(cb);
          }),
        };
      }),
      setOutputRoute: jest.fn(),
      speak: jest.fn(),
      stopSpeaking: jest.fn(),
      __emit: (event: string, payload: { utteranceId: string }) => {
        listeners.get(event)?.forEach((cb) => cb(payload));
      },
      __reset: () => {
        listeners.clear();
      },
    },
  };
});

const mockAudio = StityAudio as unknown as {
  setOutputRoute: jest.Mock;
  speak: jest.Mock;
  stopSpeaking: jest.Mock;
  __emit: (event: string, payload: { utteranceId: string }) => void;
  __reset: () => void;
};

describe('SpeechPlayer', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockAudio.__reset();
  });

  it('scales speech rate smoothly with backlog depth', () => {
    expect(computeSpeechRate(0)).toBe(1.15);
    expect(computeSpeechRate(1)).toBe(1.25);
    expect(computeSpeechRate(2)).toBe(1.35);
    expect(computeSpeechRate(3)).toBe(1.45);
    expect(computeSpeechRate(10)).toBe(1.45);
  });

  it('plays immediately at natural live rate when queue is empty and notifies speaking state', () => {
    const onSpoken = jest.fn();
    const states: boolean[] = [];
    const player = new SpeechPlayer(onSpoken, { onSpeakingChange: (s) => states.push(s) });

    player.enqueue({ text: 'Hello there.', language: 'en', route: 'speaker' });
    expect(player.isSpeaking).toBe(true);
    expect(mockAudio.speak).toHaveBeenCalledWith('1', 'Hello there.', 'en-US', 1.15);
    expect(states).toEqual([true]);

    mockAudio.__emit('onSpeechFinished', { utteranceId: '1' });
    expect(player.isSpeaking).toBe(false);
    expect(onSpoken).toHaveBeenCalledTimes(1);
    expect(states).toEqual([true, false]);

    player.dispose();
  });

  it('coalesces consecutive queued chunks sharing language and route', () => {
    const player = new SpeechPlayer(jest.fn());

    player.enqueue({ text: 'First line.', language: 'en', route: 'speaker' });
    player.enqueue({ text: 'If we leave now,', language: 'en', route: 'speaker' });
    player.enqueue({ text: 'we will make the train.', language: 'en', route: 'speaker' });

    expect(player.queuedCount).toBe(1);

    mockAudio.__emit('onSpeechFinished', { utteranceId: '1' });
    expect(mockAudio.speak).toHaveBeenLastCalledWith(
      '2',
      'If we leave now, we will make the train.',
      'en-US',
      1.25,
    );

    player.dispose();
  });

  it('keeps distinct routes separate, speeds up under backlog, and drops oldest past max cap', () => {
    const player = new SpeechPlayer(jest.fn());

    player.enqueue({ text: 'Playing now.', language: 'en', route: 'speaker' });
    for (let i = 1; i <= 8; i += 1) {
      player.enqueue({
        text: `Item ${i}`,
        language: i % 2 === 0 ? 'en' : 'ko',
        route: i % 2 === 0 ? 'speaker' : 'earpiece',
      });
    }

    expect(player.queuedCount).toBe(6);

    mockAudio.__emit('onSpeechFinished', { utteranceId: '1' });
    expect(mockAudio.speak).toHaveBeenLastCalledWith('2', 'Item 3', 'ko-KR', 1.45);

    player.stop();
    expect(player.isSpeaking).toBe(false);
    expect(player.queuedCount).toBe(0);
    expect(mockAudio.stopSpeaking).toHaveBeenCalledTimes(1);
    player.dispose();
  });

  describe('when speech falls behind', () => {
    beforeEach(() => jest.useFakeTimers());
    afterEach(() => jest.useRealTimers());

    const line = (text: string, speaker?: string) =>
      ({ text, language: 'ko', route: 'speaker', ...(speaker && { speaker }) }) as const;

    it('skips lines that waited too long and speaks the ones after them', () => {
      const onSpoken = jest.fn();
      const player = new SpeechPlayer(onSpoken);
      player.enqueue(line('지금 말하는 줄.'));
      player.enqueue(line('오래된 줄.'));
      jest.advanceTimersByTime(4_000);
      player.enqueue(line('새 줄.'));
      jest.advanceTimersByTime(3_000);

      mockAudio.__emit('onSpeechFinished', { utteranceId: '1' });
      expect(mockAudio.speak).toHaveBeenLastCalledWith('2', '새 줄.', 'ko-KR', 1.15);
      mockAudio.__emit('onSpeechFinished', { utteranceId: '2' });
      expect(onSpoken.mock.calls.map(([spoken]) => spoken.text)).toEqual([
        '지금 말하는 줄.',
        '새 줄.',
      ]);
      expect(player.isSpeaking).toBe(false);
      player.dispose();
    });

    it('always speaks the newest line, however long it waited', () => {
      const player = new SpeechPlayer(jest.fn());
      player.enqueue(line('긴 줄.'));
      player.enqueue(line('앞 줄.'));
      player.enqueue(line('마지막 줄.'));
      jest.advanceTimersByTime(60_000);
      mockAudio.__emit('onSpeechFinished', { utteranceId: '1' });
      expect(mockAudio.speak).toHaveBeenLastCalledWith('2', '마지막 줄.', 'ko-KR', 1.15);
      player.dispose();
    });

    it('never cuts the line being spoken', () => {
      const player = new SpeechPlayer(jest.fn());
      player.enqueue(line('긴 줄.'));
      jest.advanceTimersByTime(60_000);
      player.enqueue(line('다음 줄.'));
      expect(mockAudio.stopSpeaking).not.toHaveBeenCalled();
      expect(mockAudio.speak).toHaveBeenCalledTimes(1);
      player.dispose();
    });
  });

  it('says which lines the voice is reading, also when it joins them, and when it goes quiet', () => {
    const onSpeaking = jest.fn();
    const player = new SpeechPlayer(jest.fn(), { onSpeaking });
    const [first, second, third] = ['One.', 'Two.', 'Three.'].map((text) => ({
      text,
      language: 'en',
      route: 'speaker' as const,
    }));
    player.enqueue(first!);
    player.enqueue(second!);
    player.enqueue(third!);
    expect(onSpeaking).toHaveBeenLastCalledWith([first]);

    mockAudio.__emit('onSpeechFinished', { utteranceId: '1' });
    expect(onSpeaking).toHaveBeenLastCalledWith([second, third]);

    player.stop();
    expect(onSpeaking).toHaveBeenLastCalledWith([]);
  });

  it('avoids re-entrancy when onSpeakingChange stops playback and handles failure/CJK coalescing', () => {
    const states: boolean[] = [];
    const player = new SpeechPlayer(jest.fn(), {
      onSpeakingChange: (s) => {
        states.push(s);
        if (s) player.stop();
      },
    });
    player.enqueue({ text: 'Stop immediately.', language: 'en', route: 'speaker' });
    expect(mockAudio.speak).toHaveBeenCalledTimes(1);
    expect(mockAudio.stopSpeaking).toHaveBeenCalledTimes(1);
    expect(player.isSpeaking).toBe(false);
    expect(states).toEqual([true, false]);
    player.dispose();

    const failStates: boolean[] = [];
    const p2 = new SpeechPlayer(jest.fn(), { onSpeakingChange: (s) => failStates.push(s) });
    p2.enqueue({ text: '一', language: 'zh', route: 'speaker' });
    p2.enqueue({ text: '你好', language: 'zh', route: 'speaker' });
    p2.enqueue({ text: '世界', language: 'zh', route: 'speaker' });
    mockAudio.__emit('onSpeechFailed', { utteranceId: '1' });
    expect(mockAudio.speak).toHaveBeenLastCalledWith('2', '你好世界', 'zh-CN', 1.25);
    mockAudio.__emit('onSpeechFailed', { utteranceId: '2' });
    expect(p2.isSpeaking).toBe(false);
    expect(failStates).toEqual([true, false]);
    p2.dispose();
  });

  it('supports pluggable streaming TtsEngine with automatic next-clause prefetch', () => {
    const finishListeners: Array<(id: string) => void> = [];
    const engine: TtsEngine = {
      setOutputRoute: jest.fn(),
      speak: jest.fn(),
      stopSpeaking: jest.fn(),
      prefetch: jest.fn(),
      onFinished: jest.fn((cb) => {
        finishListeners.push(cb);
        return { remove: jest.fn() };
      }),
      onFailed: jest.fn(() => ({ remove: jest.fn() })),
    };

    const player = new SpeechPlayer(jest.fn(), { engine });
    player.enqueue({ text: 'First clause,', language: 'en', route: 'speaker' });
    player.enqueue({ text: 'second clause.', language: 'en', route: 'speaker' });

    expect(engine.speak).toHaveBeenCalledWith('1', 'First clause,', 'en-US', 1.15);
    expect(engine.prefetch).toHaveBeenCalledWith('second clause.', 'en-US', 1.15);

    finishListeners.forEach((cb) => cb('1'));
    expect(engine.speak).toHaveBeenLastCalledWith('2', 'second clause.', 'en-US', 1.15);
    player.dispose();
  });
});
