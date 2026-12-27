import { apiErrorKind, type ApiErrorKind } from '@/api';
import { sameSpeakerNames, type SpeakerNames } from '@/domain/speakers';
import { createLogger } from '@/lib/logger';

export const SAVE_RETRY_MS = [2_000, 10_000, 30_000];

const PASSING_FAILURES: readonly ApiErrorKind[] = ['offline', 'server'];

const log = createLogger('record-names');

/**
 * Keeps one saved record's speaker names the same as the conversation's. One request runs at a
 * time and always carries the newest list, so an older one can't land last. It keeps trying after
 * the conversation ends. Names never go in the log.
 */
export class RecordNames {
  private saved: SpeakerNames = {};
  private wanted: SpeakerNames = {};
  private failures = 0;
  private running = false;
  private wake: (() => void) | null = null;

  constructor(
    readonly recordId: string,
    private readonly save: (recordId: string, names: SpeakerNames) => Promise<void>,
  ) {}

  update(names: SpeakerNames): void {
    this.wanted = names;
    this.failures = 0;
    this.wake?.();
    if (!this.running) void this.run();
  }

  private async run(): Promise<void> {
    this.running = true;
    while (!sameSpeakerNames(this.wanted, this.saved)) {
      const names = this.wanted;
      try {
        await this.save(this.recordId, names);
        this.saved = names;
      } catch (error) {
        const kind = apiErrorKind(error);
        const delay = PASSING_FAILURES.includes(kind) ? SAVE_RETRY_MS[this.failures] : undefined;
        if (delay === undefined) {
          log.warn('speaker names were not saved', kind);
          break;
        }
        this.failures += 1;
        await this.pause(delay);
      }
    }
    this.running = false;
  }

  private pause(ms: number): Promise<void> {
    return new Promise((resolve) => {
      const done = () => {
        clearTimeout(timer);
        this.wake = null;
        resolve();
      };
      const timer = setTimeout(done, ms);
      this.wake = done;
    });
  }
}
