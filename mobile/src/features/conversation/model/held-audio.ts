import { AUDIO_FORMAT } from '@/api';
import { hasSpeechEnergy } from '@/services/audio/speech-energy';

export const HELD_AUDIO_MS = 10_000;

const BYTES_PER_MS = (AUDIO_FORMAT.sampleRate * 2) / 1_000;

export class HeldAudio {
  private chunks: ArrayBuffer[] = [];
  private bytes = 0;

  hold(pcm: ArrayBuffer): void {
    this.chunks.push(pcm);
    this.bytes += pcm.byteLength;
    while (this.bytes > HELD_AUDIO_MS * BYTES_PER_MS) {
      this.bytes -= this.chunks.shift()!.byteLength;
    }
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
