export const MAX_GLOSSARY_TERMS = 32;
export const MAX_GLOSSARY_TERM_LENGTH = 48;

export type AcousticCoachHint = '' | 'move_closer' | 'high_noise' | 'audio_clipping';

export function sanitizeGlossaryTerm(raw: string): string {
  return raw.trim().replace(/\s+/g, ' ').slice(0, MAX_GLOSSARY_TERM_LENGTH);
}

export function renameSpeaker(
  names: Record<string, string>,
  speakerId: string,
  displayName: string,
): Record<string, string> {
  const id = speakerId.trim();
  const clean = sanitizeGlossaryTerm(displayName);
  if (!id) return names;
  if (!clean) {
    const next = { ...names };
    delete next[id];
    return next;
  }
  return { ...names, [id]: clean };
}

export function pinGlossaryTerm(existing: readonly string[], rawTerm: string): string[] {
  const clean = sanitizeGlossaryTerm(rawTerm);
  if (!clean) return [...existing];
  const deduped = [clean, ...existing.filter((item) => sanitizeGlossaryTerm(item) !== clean)];
  return deduped.slice(0, MAX_GLOSSARY_TERMS);
}

export function syncGlossaryWithSpeakers(
  existingGlossary: readonly string[],
  speakerNames: Record<string, string>,
): string[] {
  let out = existingGlossary.map(sanitizeGlossaryTerm).filter(Boolean);
  for (const name of Object.values(speakerNames)) {
    const clean = sanitizeGlossaryTerm(name);
    if (clean && !out.includes(clean)) {
      out = [...out, clean];
    }
  }
  return out.slice(0, MAX_GLOSSARY_TERMS);
}

export function acousticCoachMessage(hint: AcousticCoachHint): string | null {
  switch (hint) {
    case 'move_closer':
      return 'Voice is quiet — move closer to the microphone.';
    case 'high_noise':
      return 'High background noise detected — accuracy may drop.';
    case 'audio_clipping':
      return 'Audio is clipping — step slightly back from the microphone.';
    default:
      return null;
  }
}

export function formatSpeakerChipLabel(
  speakerId: string | undefined,
  speakerNames: Record<string, string>,
): string | null {
  const raw = speakerId?.trim();
  if (!raw) return null;
  const named = speakerNames[raw]?.trim();
  if (named) return named;
  const match = /^speaker\s+(\d+)$/i.exec(raw);
  return match ? `S${match[1]}` : raw;
}
