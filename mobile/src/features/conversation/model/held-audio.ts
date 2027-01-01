import { AUDIO_FORMAT } from '@/api';
import { hasSpeechEnergy } from '@/services/audio/speech-energy';

export const HELD_AUDIO_MS = 20_000;

const BYTES_PER_MS = (AUDIO_FORMAT.sampleRate * 2) / 1_000;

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
