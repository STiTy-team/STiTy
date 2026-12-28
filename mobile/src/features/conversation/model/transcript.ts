import type { OutputMode } from '@/domain/output-modes';
import type { SpeakerNames } from '@/domain/speakers';

export type TranscriptEntry = {
  id: string;
  language: string;
  text: string;
  translation: string;
  /** The sentence was already on screen as a dimmed partial, so it must not animate in again. */
  fromPartial: boolean;
  /** What `translation` is in, when the server said so. */
  translationLanguage?: string;
  /** The translation is late and still coming. */
  pending?: boolean;
  /** Shrunk by a fold: `text` and `translation` are both the rest of the translation. */
  folded?: boolean;
  /** When it was committed, in epoch ms. */
  time: number;
  /** Low-confidence / doubtful line: rendered muted and not spoken aloud. */
  unclear?: boolean;
  /** Online single-mic speaker label (e.g. "Speaker 1") when diarization is enabled. */
  speaker?: string;
  /** Counted by first appearance on this screen; never changes once given. */
  speakerNumber?: number;
  /** Said before the server's speaker numbers started over; the name, if any, is final. */
  formerSpeaker?: { name?: string };
};

export type LivePartial = {
  text: string;
  language: string;
  /** Live provisional (replaceable) translation tail while the sentence is still open. */
  translation?: string;
  /** Already-committed mid-sentence translation prefix locked in by the commit controller. */
  committedTranslation?: string;
};

/** A setting changed while the conversation was running. */
export type SettingChange =
  | { kind: 'outputMode'; mode: OutputMode }
  | { kind: 'muted'; muted: boolean }
  | { kind: 'myLanguage'; language: string }
  | { kind: 'languageAdded'; language: string }
  | { kind: 'languageRemoved'; language: string };

export type FeedEvent = {
  id: string;
  /** Number of committed entries when the change happened; the event is shown after them. */
  after: number;
  time: number;
  change: SettingChange;
};

/** What the user calls the speaker of a line; undefined when they gave no name. */
export const speakerNameOf = (
  { speaker, formerSpeaker }: Pick<TranscriptEntry, 'speaker' | 'formerSpeaker'>,
  names: SpeakerNames,
): string | undefined => (formerSpeaker ? formerSpeaker.name : speaker && names[speaker]);
