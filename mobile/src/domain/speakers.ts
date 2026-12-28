/** What the user calls each speaker, by the server's label: {"Speaker 1": "Minji"}. */
export type SpeakerNames = Record<string, string>;

/** "Speaker 2" → "2"; null for a label in any other form. */
export const speakerNumber = (speaker: string): string | null =>
  /^speaker\s+(\d+)$/i.exec(speaker)?.[1] ?? null;

/** The number shown for each "Speaker 3" label: 1 for whoever was seen first. */
export type SpeakerNumbers = Record<string, number>;

/** Gives a label the next number; one that has a number keeps it, and "Speaker A" gets none. */
export const numberSpeaker = (
  numbers: SpeakerNumbers,
  speaker: string,
  highest = Object.keys(numbers).length,
): SpeakerNumbers =>
  speakerNumber(speaker) === null || numbers[speaker] !== undefined
    ? numbers
    : { ...numbers, [speaker]: highest + 1 };

export const sameSpeakerNames = (a: SpeakerNames, b: SpeakerNames): boolean => {
  const labels = Object.keys(a);
  return labels.length === Object.keys(b).length && labels.every((label) => a[label] === b[label]);
};
