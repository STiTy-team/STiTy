import type { AudioHint } from '@/api';

export const AUDIO_HINT_MIN_MS = 3_000;

/** Keeps each hint up long enough to read, so a wavering sound level doesn't make it flicker. */
export class AudioHintDisplay {
  private shown: AudioHint = '';
  private shownAt = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(private readonly show: (hint: AudioHint) => void) {}

  receive(hint: AudioHint): void {
    this.cancelPending();
    if (hint === this.shown) return;
    const wait = this.shown ? this.shownAt + AUDIO_HINT_MIN_MS - Date.now() : 0;
    if (wait <= 0) this.apply(hint);
    else this.timer = setTimeout(() => this.apply(hint), wait);
  }

  clear(): void {
    this.cancelPending();
    if (this.shown) this.apply('');
  }

  private apply(hint: AudioHint): void {
    this.shown = hint;
    this.shownAt = Date.now();
    this.show(hint);
  }

  private cancelPending(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
  }
}
