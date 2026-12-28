import type { TFunction } from 'i18next';

/** The name the user gave, or the number shown for the speaker, or the server's own label. */
export const speakerLabel = (
  t: TFunction,
  speaker: string,
  { name, number }: { name?: string; number?: number },
): string => name ?? (number ? t('conversation.speaker', { number }) : speaker);

/** What fits in the round badge: "S2", or the first letter of a name. */
export const speakerBadge = (
  speaker: string,
  { name, number }: { name?: string; number?: number },
): string => {
  if (name) return [...name][0]!.toUpperCase();
  return number ? `S${number}` : speaker.slice(0, 3).toUpperCase();
};
