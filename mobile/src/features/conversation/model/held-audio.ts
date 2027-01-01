import { AUDIO_FORMAT } from '@/api';
import { hasSpeechEnergy } from '@/services/audio/speech-energy';

export const HELD_AUDIO_MS = 20_000;

/**
 * A dead connection is noticed after 8 s at the latest, and up to 20 s of held sound may have been
 * sent just before. The server lets 30 s wait in all.
 */
const KEPT_SENT_MS = HELD_AUDIO_MS + 9_000;

const BYTES_PER_MS = (AUDIO_FORMAT.sampleRate * 2) / 1_000;

/** The newest sound that was sent, in case it never arrived. */
export class SentAudio {
  private chunks: ArrayBuffer[] = [];
  private bytes = 0;
  private start = 0;

  /** A connection begins: the server has `received` bytes so far. */
  restart(received: number | null): void {
    this.chunks = [];
    this.bytes = 0;
    this.start = received ?? 0;
  }

  add(pcm: ArrayBuffer): void {
    this.chunks.push(pcm);
    this.bytes += pcm.byteLength;
    while (this.bytes > KEPT_SENT_MS * BYTES_PER_MS) {
      const { byteLength } = this.chunks.shift()!;
      this.bytes -= byteLength;
      this.start += byteLength;
    }
  }

  after(received: number | null): ArrayBuffer[] {
    if (received === null) return [];
    let position = this.start;
    return this.chunks.filter(({ byteLength }) => {
      const arrived = position < received;
      position += byteLength;
      return !arrived;
    });
  }
}

export class HeldAudio {
  private chunks: ArrayBuffer[] = [];
  private bytes = 0;

  /** Says whether speech had to go to make room. */
  hold(pcm: ArrayBuffer): boolean {
    this.chunks.push(pcm);
    this.bytes += pcm.byteLength;
    let lostSpeech = false;
    while (this.bytes > HELD_AUDIO_MS * BYTES_PER_MS) {
      const oldest = this.chunks.shift()!;
      this.bytes -= oldest.byteLength;
      lostSpeech ||= hasSpeechEnergy(oldest);
    }
    return lostSpeech;
  }

  get durationMs(): number {
    return this.bytes / BYTES_PER_MS;
  }

  get hasSpeech(): boolean {
    return this.chunks.some(hasSpeechEnergy);
  }

  release(send: (pcm: ArrayBuffer) => void): void {
    const { chunks } = this;
    this.clear();
    chunks.forEach(send);
  }

  clear(): void {
    this.chunks = [];
    this.bytes = 0;
  }
}
