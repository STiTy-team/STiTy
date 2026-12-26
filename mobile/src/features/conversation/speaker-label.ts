import type { TFunction } from 'i18next';

import { speakerNumber, type SpeakerNames } from './model/speaker-glossary';

/** The name the user gave, or the server's label in the app's language. */
export const speakerLabel = (t: TFunction, speaker: string, names: SpeakerNames): string => {
  const number = speakerNumber(speaker);
  return names[speaker] ?? (number ? t('conversation.speaker', { number }) : speaker);
};

/** What fits in the round badge: "S2", or the first letter of a name. */
export const speakerBadge = (speaker: string, name?: string): string => {
  if (name) return [...name][0]!.toUpperCase();
  const number = speakerNumber(speaker);
  return number ? `S${number}` : speaker.slice(0, 3).toUpperCase();
};
