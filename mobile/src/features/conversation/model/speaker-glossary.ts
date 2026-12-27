import type { ConversationContext } from '@/api';
import { sameSpeakerNames, type SpeakerNames } from '@/domain/speakers';

/** The server's own limits; anything longer is cut there. */
export const MAX_GLOSSARY_TERMS = 32;
export const MAX_GLOSSARY_TERM_LENGTH = 48;
export const MAX_TOPIC_LENGTH = 120;
/** Leaves room for speaker names, which share the server's list. */
export const MAX_PINNED_TERMS = 24;

export const EMPTY_CONTEXT: ConversationContext = { topic: '', glossary: [] };

const collapse = (raw: string) => raw.trim().replace(/\s+/g, ' ');

export const sanitizeGlossaryTerm = (raw: string): string =>
  collapse(raw).slice(0, MAX_GLOSSARY_TERM_LENGTH).trim();

export const sanitizeTopic = (raw: string): string =>
  collapse(raw).slice(0, MAX_TOPIC_LENGTH).trim();

const sameText = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();

/** An empty name goes back to the server's label. A name already in use keeps its spelling. */
export const renameSpeaker = (
  names: SpeakerNames,
  speaker: string,
  displayName: string,
): SpeakerNames => {
  const { [speaker]: _previous, ...others } = names;
  const clean = sanitizeGlossaryTerm(displayName);
  if (!clean) return others;
  const known = Object.values(others).find((name) => sameText(name, clean));
  return { ...others, [speaker]: known ?? clean };
};

/** "source=translation", or the term alone when it has no fixed translation. */
export const glossaryTerm = (source: string, translation: string): string =>
  [source, translation].map(collapse).filter(Boolean).join('=');

/** A term as it reads on screen: "을지로 → Euljiro". */
export const describeTerm = (term: string): string => {
  const at = term.indexOf('=');
  return at < 0 ? term : `${term.slice(0, at)} → ${term.slice(at + 1)}`;
};

const sourceOf = (term: string) => term.split('=', 1)[0]!;

/** A new translation for the same word replaces the old one. */
export const pinGlossaryTerm = (terms: readonly string[], rawTerm: string): string[] => {
  const clean = sanitizeGlossaryTerm(rawTerm);
  if (!clean) return [...terms];
  const others = terms.filter((term) => !sameText(sourceOf(term), sourceOf(clean)));
  return [clean, ...others].slice(0, MAX_PINNED_TERMS);
};

/** Speaker names first, then pinned terms, without repeats. */
export const conversationContext = ({
  topic,
  glossaryTerms,
  speakerNames,
}: {
  topic: string;
  glossaryTerms: readonly string[];
  speakerNames: SpeakerNames;
}): ConversationContext => ({
  topic,
  glossary: [...new Set([...Object.values(speakerNames), ...glossaryTerms])].slice(
    0,
    MAX_GLOSSARY_TERMS,
  ),
  speakerNames,
});

/** Only the fields that differ, so a change never touches anything else; null when none do. */
export const contextChanges = (
  next: ConversationContext,
  previous: ConversationContext,
): Partial<ConversationContext> | null => {
  const changes: Partial<ConversationContext> = {
    ...(next.topic !== previous.topic && { topic: next.topic }),
    ...(next.glossary.join('\n') !== previous.glossary.join('\n') && { glossary: next.glossary }),
    ...(!sameSpeakerNames(next.speakerNames ?? {}, previous.speakerNames ?? {}) && {
      speakerNames: next.speakerNames ?? {},
    }),
  };
  return Object.keys(changes).length > 0 ? changes : null;
};

/** What a new session starts with: every filled field, and an empty one the server had filled. */
export const startingContext = (
  next: ConversationContext,
  sent: ConversationContext,
): Partial<ConversationContext> => ({
  ...((next.topic || sent.topic) && { topic: next.topic }),
  ...((next.glossary.length > 0 || sent.glossary.length > 0) && { glossary: next.glossary }),
  ...((Object.keys(next.speakerNames ?? {}).length > 0 ||
    Object.keys(sent.speakerNames ?? {}).length > 0) && { speakerNames: next.speakerNames ?? {} }),
});

/** The words of a sentence without the punctuation around them, for picking a term. */
export const wordsOf = (text: string): string[] => [
  ...new Set(
    text
      .split(/\s+/)
      .map((word) => word.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ''))
      .filter(Boolean),
  ),
];
