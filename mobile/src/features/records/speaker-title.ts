import type { TFunction } from 'i18next';

import type { TranscriptSpeaker } from '@/domain/records';
import { speakerNumber } from '@/domain/speakers';

/** The name the user gave, then "Me", then the server's label in the app's language. */
export const speakerTitle = (t: TFunction, speaker: TranscriptSpeaker): string => {
  if (speaker.name) return speaker.name;
  if (speaker.isMe) return t('viewer.me');
  const number = speakerNumber(speaker.label);
  return number ? t('conversation.speaker', { number }) : speaker.label;
};

/** The summary names an action item's owner by label; a speaker with a name goes by it here too. */
export const ownerTitle = (owner: string, speakers: readonly TranscriptSpeaker[]): string =>
  speakers.find(({ id, label }) => id === owner || label === owner)?.name ?? owner;
