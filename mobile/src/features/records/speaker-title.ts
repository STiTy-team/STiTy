import type { TFunction } from 'i18next';

import type { TranscriptDocument, TranscriptSpeaker } from '@/domain/records';
import { numberSpeaker, speakerNumber, type SpeakerNumbers } from '@/domain/speakers';

/** By first appearance in the transcript, as the live screen counted them. */
export const speakerNumbersOf = ({
  speakers,
  paragraphs,
}: Pick<TranscriptDocument, 'speakers' | 'paragraphs'>): SpeakerNumbers => {
  const labels = new Map(speakers.map(({ id, label }) => [id, label]));
  return paragraphs.reduce<SpeakerNumbers>(
    (numbers, { speakerId }) => numberSpeaker(numbers, labels.get(speakerId) ?? ''),
    {},
  );
};

/** The name the user gave, then "Me", then the speaker's number, then the server's label. */
export const speakerTitle = (
  t: TFunction,
  speaker: TranscriptSpeaker,
  numbers: SpeakerNumbers,
): string => {
  if (speaker.name) return speaker.name;
  if (speaker.isMe) return t('viewer.me');
  const number = numbers[speaker.label];
  return number ? t('conversation.speaker', { number }) : speaker.label;
};

/** The summary names an action item's owner by label; the owner goes by what the transcript shows. */
export const ownerTitle = (
  t: TFunction,
  owner: string,
  speakers: readonly TranscriptSpeaker[],
  numbers: SpeakerNumbers,
): string => {
  const speaker = speakers.find(({ id, label }) => id === owner || label === owner);
  if (!speaker) return owner;
  const renumbered = numbers[speaker.label] !== Number(speakerNumber(speaker.label));
  return speaker.name || renumbered ? speakerTitle(t, speaker, numbers) : owner;
};
