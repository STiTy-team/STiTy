import { NativeModule, registerWebModule } from 'expo';

import type { OutputRoute, PermissionResponse, StityAudioEvents } from './StityAudio.types';

/**
 * Runs on the audio thread: averages the context's samples down to the target rate (a box filter,
 * enough to keep speech from aliasing) and posts s16le chunks of `chunkSamples`.
 */
const CAPTURE_WORKLET = `
class StityCapture extends AudioWorkletProcessor {
  constructor({ processorOptions: { targetRate, chunkSamples } }) {
    super();
    this.step = sampleRate / targetRate;
    this.position = 0;
    this.sum = 0;
    this.count = 0;
    this.chunkSamples = chunkSamples;
    this.chunk = new Int16Array(chunkSamples);
    this.filled = 0;
  }
  process([input]) {
    const samples = input && input[0];
    if (!samples) return true;
    for (let i = 0; i < samples.length; i += 1) {
      this.sum += samples[i];
      this.count += 1;
      this.position += 1;
      if (this.position < this.step) continue;
      this.position -= this.step;
      const value = Math.max(-1, Math.min(1, this.sum / this.count));
      this.chunk[this.filled++] = value < 0 ? value * 0x8000 : value * 0x7fff;
      this.sum = 0;
      this.count = 0;
      if (this.filled === this.chunkSamples) {
        this.port.postMessage(this.chunk.buffer, [this.chunk.buffer]);
        this.chunk = new Int16Array(this.chunkSamples);
        this.filled = 0;
      }
    }
    return true;
  }
}
registerProcessor('stity-capture', StityCapture);
`;

const DENIED: PermissionResponse = { status: 'denied', granted: false, canAskAgain: false };

const toBase64 = (buffer: ArrayBuffer): string => {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
};

const toSamples = (base64: string): Float32Array<ArrayBuffer> => {
  const binary = atob(base64);
  const samples = new Float32Array(binary.length >> 1);
  for (let i = 0; i < samples.length; i += 1) {
    const value = binary.charCodeAt(2 * i) | (binary.charCodeAt(2 * i + 1) << 8);
    samples[i] = (value >= 0x8000 ? value - 0x10000 : value) / 0x8000;
  }
  return samples;
};

const permissionFrom = (state: PermissionState): PermissionResponse => ({
  status: state === 'prompt' ? 'undetermined' : state,
  granted: state === 'granted',
  canAskAgain: state !== 'denied',
});

type Capture = {
  stream: MediaStream;
  context: AudioContext;
  node: AudioWorkletNode;
  /** The browser takes what this page plays out of the microphone. */
  cancelsEcho: boolean;
};

type Playback = {
  utteranceId: string;
  context: AudioContext;
  sources: Set<AudioBufferSourceNode>;
  /** When the audio scheduled so far ends, on the context's clock. */
  endsAt: number;
  scheduledMs: number;
  last: boolean;
};

/** `remote-only` leaves our own playback in: it is Web Audio, not a call's remote track. */
const cancelsEcho = (stream: MediaStream): boolean => {
  const setting: unknown = stream.getAudioTracks()[0]?.getSettings().echoCancellation;
  return setting === true || setting === 'all';
};

/**
 * The browser version: microphone through getUserMedia and an AudioWorklet, the server's speech
 * through the same AudioContext. The browser's echo canceller hears what the page plays, so the
 * microphone stays open during playback; without an active canceller, capture sends silence
 * meanwhile. `speechSynthesis` plays outside the page, where nothing cancels it, so `speak` always
 * fails and the translation stays on screen. Browsers choose the output device themselves, so
 * routing is a no-op, and the microphone needs a secure origin (https or localhost).
 */
class StityAudioModule extends NativeModule<StityAudioEvents> {
  private capture: Capture | null = null;
  private playback: Playback | null = null;

  async getMicrophonePermissionAsync(): Promise<PermissionResponse> {
    if (!navigator.mediaDevices?.getUserMedia) return DENIED;
    try {
      const { state } = await navigator.permissions.query({
        name: 'microphone' as PermissionName,
      });
      return permissionFrom(state);
    } catch {
      return { status: 'undetermined', granted: false, canAskAgain: true };
    }
  }

  async requestMicrophonePermissionAsync(): Promise<PermissionResponse> {
    if (!navigator.mediaDevices?.getUserMedia) return DENIED;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.getTracks().forEach((track) => track.stop());
      return permissionFrom('granted');
    } catch {
      return DENIED;
    }
  }

  async startCaptureAsync(sampleRate: number, chunkSamples: number): Promise<void> {
    this.stopCapture();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false },
    });
    const cancels = cancelsEcho(stream);
    const context = new AudioContext();
    try {
      const url = URL.createObjectURL(
        new Blob([CAPTURE_WORKLET], { type: 'application/javascript' }),
      );
      try {
        await context.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      const node = new AudioWorkletNode(context, 'stity-capture', {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        processorOptions: { targetRate: sampleRate, chunkSamples },
      });
      node.port.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => {
        if (this.playback?.sources.size && !cancels) new Int16Array(data).fill(0);
        this.emit('onAudioChunk', { data: toBase64(data) });
      };
      context.createMediaStreamSource(stream).connect(node);
      stream.getAudioTracks()[0]?.addEventListener('ended', () => {
        if (this.capture?.stream !== stream) return;
        this.stopCapture();
        this.emit('onCaptureError', { message: 'The microphone was disconnected' });
      });
      context.onstatechange = () => {
        if (this.capture?.context !== context) return;
        if (context.state !== 'running' && context.state !== 'closed')
          void context.resume().catch(() => {});
      };
      await context.resume();
      this.capture = { stream, context, node, cancelsEcho: cancels };
    } catch (error) {
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
      throw error;
    }
  }

  stopCapture(): void {
    if (!this.capture) return;
    const { stream, context, node } = this.capture;
    this.capture = null;
    this.failPlayback('The microphone stopped');
    node.port.onmessage = null;
    context.onstatechange = null;
    node.disconnect();
    stream.getTracks().forEach((track) => track.stop());
    void context.close();
  }

  setOutputRoute(_route: OutputRoute): void {}

  isHeadsetConnected(): boolean {
    return false;
  }

  releaseAudioSession(): void {}

  cancelsOwnPlayback(): boolean {
    return this.capture?.cancelsEcho ?? false;
  }

  speak(utteranceId: string, _text: string, _languageTag: string, _rate: number): void {
    queueMicrotask(() => this.emit('onSpeechFailed', { utteranceId, reason: 'error' }));
  }

  stopSpeaking(): void {}

  /** Plays through the capture context, which the tap that started the microphone unlocked. */
  playSpeechAudio(utteranceId: string, data: string, sampleRate: number, last: boolean): void {
    if (this.playback?.utteranceId !== utteranceId) {
      this.stopSpeechAudio();
      const context = this.capture?.context;
      if (context?.state !== 'running') {
        const message = 'Audio output is not running';
        this.emit('onPlaybackFailed', { utteranceId, playedMs: 0, message });
        return;
      }
      this.playback = {
        utteranceId,
        context,
        sources: new Set(),
        endsAt: 0,
        scheduledMs: 0,
        last: false,
      };
    }
    const { playback } = this;
    if (!playback) return;
    playback.last = last;
    const samples = toSamples(data);
    if (samples.length > 0) this.schedule(playback, samples, sampleRate);
    this.finishPlaybackIfDone(playback);
  }

  stopSpeechAudio(): void {
    const { playback } = this;
    this.playback = null;
    playback?.sources.forEach((source) => {
      source.onended = null;
      source.stop();
      source.disconnect();
    });
  }

  private schedule(
    playback: Playback,
    samples: Float32Array<ArrayBuffer>,
    sampleRate: number,
  ): void {
    const { context, sources } = playback;
    const buffer = context.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.onended = () => {
      sources.delete(source);
      this.finishPlaybackIfDone(playback);
    };
    sources.add(source);
    const startsAt = Math.max(context.currentTime, playback.endsAt);
    playback.endsAt = startsAt + buffer.duration;
    playback.scheduledMs += buffer.duration * 1_000;
    source.start(startsAt);
  }

  private finishPlaybackIfDone(playback: Playback): void {
    if (this.playback !== playback || !playback.last || playback.sources.size > 0) return;
    this.playback = null;
    this.emit('onPlaybackFinished', { utteranceId: playback.utteranceId });
  }

  private failPlayback(message: string): void {
    const { playback } = this;
    if (!playback) return;
    const unplayedMs = Math.max(0, playback.endsAt - playback.context.currentTime) * 1_000;
    this.stopSpeechAudio();
    const { utteranceId, scheduledMs } = playback;
    const playedMs = Math.max(0, scheduledMs - unplayedMs);
    this.emit('onPlaybackFailed', { utteranceId, playedMs, message });
  }
}

export default registerWebModule(StityAudioModule, 'StityAudio');
