/** What the user calls each speaker, by the server's label: {"Speaker 1": "Minji"}. */
export type SpeakerNames = Record<string, string>;

/** "Speaker 2" → "2"; null for a label in any other form. */
export const speakerNumber = (speaker: string): string | null =>
  /^speaker\s+(\d+)$/i.exec(speaker)?.[1] ?? null;

export const sameSpeakerNames = (a: SpeakerNames, b: SpeakerNames): boolean => {
  const labels = Object.keys(a);
  return labels.length === Object.keys(b).length && labels.every((label) => a[label] === b[label]);
};
