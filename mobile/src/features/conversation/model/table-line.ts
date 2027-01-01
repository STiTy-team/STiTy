import { peerLanguageOf, type LanguageSettings } from '@/stores/preferences-store';

import type { LivePartial, TranscriptEntry } from './transcript';

/**
 * One language's place in a line.
 * - said, translated: there is text.
 * - waiting: the translation is still coming.
 * - missing: nothing is coming.
 * - folded: the words are already on another line.
 */
export type TableCell = {
  language: string;
  state: 'said' | 'translated' | 'waiting' | 'missing' | 'folded';
  text: string;
  /** The end of a live line, which may still change. */
  draft?: string;
};

export type TableLine = {
  /** One cell per conversation language, in the order asked for. */
  cells: TableCell[];
  /** What was said, or translated, in a language that has no place of its own. */
  others: { language: string; text: string; draft?: string }[];
};

/** The two languages on screen in the order they were added, so changing "mine" moves nothing. */
export const tableLanguages = (settings: LanguageSettings): string[] => {
  const peer = peerLanguageOf(settings);
  return settings.languages.filter((code) => code === settings.myLanguage || code === peer);
};

/** The server's rule for a pair: mine goes to the peer, and anything else comes to me. */
const translationLanguageOf = (language: string, settings: LanguageSettings): string =>
  language === settings.myLanguage ? peerLanguageOf(settings) : settings.myLanguage;

type Part = { language: string; state: 'said' | 'translated'; text: string; draft?: string };

const arrange = (
  parts: Part[],
  empty: (language: string) => TableCell['state'],
  settings: LanguageSettings,
): TableLine => {
  const languages = tableLanguages(settings);
  const filled = parts.filter(({ text, draft }) => text || draft);
  return {
    cells: languages.map(
      (language) =>
        filled.find((part) => part.language === language) ?? {
          language,
          state: empty(language),
          text: '',
        },
    ),
    others: filled
      .filter(({ language }) => !languages.includes(language))
      .map(({ language, text, draft }) => ({ language, text, ...(draft && { draft }) })),
  };
};

export const entryTableLine = (
  {
    language,
    text,
    translation,
    translationLanguage,
    pending,
    otherTranslations = [],
    folded,
  }: Pick<
    TranscriptEntry,
    | 'language'
    | 'text'
    | 'translation'
    | 'translationLanguage'
    | 'pending'
    | 'otherTranslations'
    | 'folded'
  >,
  settings: LanguageSettings,
): TableLine => {
  const target = translationLanguage || translationLanguageOf(language, settings);
  return arrange(
    [
      ...(folded ? [] : [{ language, state: 'said' as const, text }]),
      { language: target, state: 'translated', text: translation },
      ...otherTranslations.map(({ language: code, text: words }) => ({
        language: code,
        state: 'translated' as const,
        text: words,
      })),
    ],
    (code) => {
      if (folded) return 'folded';
      const awaited = [{ language: target, pending }, ...otherTranslations];
      return awaited.some((each) => each.language === code && each.pending) ? 'waiting' : 'missing';
    },
    settings,
  );
};

export const partialTableLine = (
  {
    language,
    text,
    settledLength = 0,
    translation = '',
    committedTranslation = '',
    translationLanguage,
    otherTranslations = [],
  }: LivePartial,
  settings: LanguageSettings,
): TableLine =>
  arrange(
    [
      {
        language,
        state: 'said',
        text: text.slice(0, settledLength).trimEnd(),
        draft: text.slice(settledLength).trimStart(),
      },
      {
        language: translationLanguage || translationLanguageOf(language, settings),
        state: 'translated',
        text: committedTranslation,
        draft: translation,
      },
      ...otherTranslations.map((each) => ({ state: 'translated' as const, ...each })),
    ],
    () => 'waiting',
    settings,
  );

export type ReaderLine = { large: TableCell; small: TableCell | null };

export const readerLine = ({ cells, others }: TableLine, myLanguage: string): ReaderLine => {
  const mine = cells.find(({ language }) => language === myLanguage);
  const other = cells.find(({ language }) => language !== myLanguage);
  const [third] = others;
  const small: TableCell | undefined = third ? { state: 'said', ...third } : other;
  return {
    large: mine ?? { language: myLanguage, state: 'missing', text: '' },
    small: small && small.state !== 'folded' ? small : null,
  };
};
