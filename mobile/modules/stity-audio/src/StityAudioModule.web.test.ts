import type StityAudio from './StityAudioModule.web';

jest.mock('expo', () => {
  class NativeModule {
    private listeners = new Map<string, Set<(event: unknown) => void>>();
    addListener(name: string, listener: (event: unknown) => void) {
      const listeners = this.listeners.get(name) ?? new Set();
      this.listeners.set(name, listeners.add(listener));
      return { remove: () => listeners.delete(listener) };
    }
    emit(name: string, event: unknown) {
      this.listeners.get(name)?.forEach((listener) => listener(event));
    }
  }
  return { NativeModule, registerWebModule: (Module: new () => unknown) => new Module() };
});

const RATE = 1_000;

class FakeSource {
  buffer: { duration: number } | null = null;
  onended: (() => void) | null = null;
  connect = jest.fn();
  disconnect = jest.fn();
  start = jest.fn();
  stop = jest.fn();
}

class FakeContext {
  state = 'running';
  currentTime = 0;
  destination = 'loudspeaker';
  onstatechange: (() => void) | null = null;
  sources: FakeSource[] = [];
  audioWorklet = { addModule: jest.fn(async () => {}) };
  resume = jest.fn(async () => {});
  close = jest.fn(async () => {
    this.state = 'closed';
  });
  createMediaStreamSource = () => ({ connect: jest.fn() });
  createBuffer = (_channels: number, length: number, rate: number) => ({
    duration: length / rate,
    copyToChannel: jest.fn(),
  });
  createBufferSource = () => {
    const source = new FakeSource();
    this.sources.push(source);
    return source;
  };
}

let context: FakeContext;
let worklet: { port: { onmessage: ((event: { data: ArrayBuffer }) => void) | null } };
const track = { stop: jest.fn(), addEventListener: jest.fn(), getSettings: jest.fn() };

const load = async (echoCancellation: unknown) => {
  track.getSettings.mockReturnValue({ echoCancellation });
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  Object.assign(globalThis, {
    AudioContext: jest.fn(() => (context = new FakeContext())),
    AudioWorkletNode: jest.fn(
      () => (worklet = { port: { onmessage: null }, disconnect: jest.fn() } as never),
    ),
  });
  Object.defineProperty(globalThis.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: jest.fn(async () => stream) },
  });
  let module!: typeof StityAudio;
  jest.isolateModules(() => {
    module = jest.requireActual<{ default: typeof StityAudio }>('./StityAudioModule.web').default;
  });
  const heard: string[] = [];
  module.addListener('onAudioChunk', ({ data }) => heard.push(data));
  await module.startCaptureAsync(16_000, 1_600);
  const hear = () => {
    worklet.port.onmessage?.({ data: Int16Array.of(100, -100).buffer });
    return heard.at(-1);
  };
  return { module, hear };
};

const encode = (samples: Int16Array): string =>
  btoa(String.fromCharCode(...new Uint8Array(samples.buffer)));
const speech = (seconds: number) => encode(new Int16Array(seconds * RATE).fill(500));
const VOICE = encode(Int16Array.of(100, -100));
const SILENCE = encode(new Int16Array(2));

beforeAll(() => {
  URL.createObjectURL = jest.fn(() => 'blob:worklet');
  URL.revokeObjectURL = jest.fn();
});

beforeEach(() => jest.clearAllMocks());

it('opens the microphone with echo cancelling and without noise suppression', async () => {
  await load(true);
  expect(globalThis.navigator.mediaDevices.getUserMedia).toHaveBeenCalledWith({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false },
  });
});

describe('the microphone while the page speaks', () => {
  it.each([true, 'all'])('stays open when echo cancellation is %s', async (setting) => {
    const { module, hear } = await load(setting);
    module.playSpeechAudio('1', speech(1), RATE, true);
    expect(module.cancelsOwnPlayback()).toBe(true);
    expect(hear()).toBe(VOICE);
  });

  it.each([false, undefined, 'remote-only'])(
    'sends silence until playback ends when echo cancellation is %s',
    async (setting) => {
      const { module, hear } = await load(setting);
      expect(hear()).toBe(VOICE);
      module.playSpeechAudio('1', speech(1), RATE, true);
      expect(module.cancelsOwnPlayback()).toBe(false);
      expect(hear()).toBe(SILENCE);
      context.sources[0]?.onended?.();
      expect(hear()).toBe(VOICE);
    },
  );

  it('promises nothing once capture has stopped', async () => {
    const { module } = await load(true);
    module.stopCapture();
    expect(module.cancelsOwnPlayback()).toBe(false);
  });
});

describe('playback', () => {
  it('queues chunks back to back and finishes after the last one', async () => {
    const { module } = await load(true);
    const finished = jest.fn();
    module.addListener('onPlaybackFinished', finished);
    module.playSpeechAudio('1', speech(1), RATE, false);
    module.playSpeechAudio('1', speech(2), RATE, true);
    expect(context.sources.map(({ start }) => start.mock.calls[0]?.[0])).toEqual([0, 1]);
    context.sources[0]?.onended?.();
    expect(finished).not.toHaveBeenCalled();
    context.sources[1]?.onended?.();
    expect(finished).toHaveBeenCalledWith({ utteranceId: '1' });
  });

  it('stops at once without an event', async () => {
    const { module } = await load(true);
    const events = jest.fn();
    module.addListener('onPlaybackFinished', events);
    module.addListener('onPlaybackFailed', events);
    module.playSpeechAudio('1', speech(1), RATE, true);
    module.stopSpeechAudio();
    expect(context.sources[0]?.stop).toHaveBeenCalled();
    expect(context.sources[0]?.onended).toBeNull();
    expect(events).not.toHaveBeenCalled();
  });

  it('tells how much was heard, counting a chunk cut off in the middle', async () => {
    const { module } = await load(true);
    const failed = jest.fn();
    module.addListener('onPlaybackFailed', failed);
    module.playSpeechAudio('1', speech(1), RATE, false);
    module.playSpeechAudio('1', speech(2), RATE, true);
    context.currentTime = 1.5;
    module.stopCapture();
    expect(failed).toHaveBeenCalledWith(
      expect.objectContaining({ utteranceId: '1', playedMs: 1_500 }),
    );
    expect(context.close).toHaveBeenCalled();
    expect(track.stop).toHaveBeenCalled();
  });

  it('fails when the browser has not let the page play', async () => {
    const { module } = await load(true);
    const failed = jest.fn();
    module.addListener('onPlaybackFailed', failed);
    context.state = 'suspended';
    module.playSpeechAudio('1', speech(1), RATE, true);
    expect(failed).toHaveBeenCalledWith(expect.objectContaining({ playedMs: 0 }));
  });
});

describe('speak', () => {
  it('fails after it returns, so the translation stays on screen', async () => {
    const { module } = await load(true);
    const failed = jest.fn();
    module.addListener('onSpeechFailed', failed);
    module.speak('1', 'Hello', 'en-US', 1);
    expect(failed).not.toHaveBeenCalled();
    await Promise.resolve();
    expect(failed).toHaveBeenCalledWith({ utteranceId: '1', reason: 'error' });
  });
});
