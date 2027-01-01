import { isSupportedLanguage, type LanguageCode } from '@/domain/languages';

export const SUGGESTION_SHOWN_MS = 20_000;
const LINES_NEEDED = 2;
const LINES_NEEDED_AFTER_NO = 5;
const LINES_WITHIN_MS = 3 * 60_000;
const MIN_WORDS = 4;
const UNSPACED_LANGUAGES = ['ja', 'zh'];
const CHARACTERS_PER_WORD = 2;

export type ClearLine = { language: string; text: string; unclear: boolean; at: number };

type Heard = { lines: readonly number[]; refused: boolean };

/** What speaks for each language that isn't in the list, and which ones were turned down. */
export type Evidence = Readonly<Partial<Record<LanguageCode, Heard>>>;

const countWords = (text: string, language: string): number =>
  UNSPACED_LANGUAGES.includes(language)
    ? Math.floor((text.match(/\p{L}/gu)?.length ?? 0) / CHARACTERS_PER_WORD)
    : (text.match(/\S*\p{L}\S*/gu)?.length ?? 0);

/**
 * Two clear lines of four words or more within 3 minutes suggest their language. After a "no" it
 * takes five more, however long they take.
 */
export const hearLine = (
  evidence: Evidence,
  { language, text, unclear, at }: ClearLine,
  listed: readonly string[],
): { evidence: Evidence; suggestion: LanguageCode | null } => {
  if (unclear || listed.includes(language) || !isSupportedLanguage(language)) {
    return { evidence, suggestion: null };
  }
  if (countWords(text, language) < MIN_WORDS) return { evidence, suggestion: null };
  const { lines: before, refused } = evidence[language] ?? { lines: [], refused: false };
  const recent = refused ? before : before.filter((time) => at - time <= LINES_WITHIN_MS);
  const lines = [...recent, at];
  return {
    evidence: { ...evidence, [language]: { lines, refused } },
    suggestion: lines.length >= (refused ? LINES_NEEDED_AFTER_NO : LINES_NEEDED) ? language : null,
  };
};

export const refuse = (evidence: Evidence, language: LanguageCode): Evidence => ({
  ...evidence,
  [language]: { lines: [], refused: true },
});

/** Shows one suggestion at a time. Nobody answering it counts as a "no". */
export class LanguageSuggester {
  private evidence: Evidence = {};
  private shown: LanguageCode | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(private readonly show: (language: LanguageCode | null) => void) {}

  hear(line: ClearLine, listed: readonly string[]): void {
    const { evidence, suggestion } = hearLine(this.evidence, line, listed);
    this.evidence = evidence;
    if (!suggestion || this.shown) return;
    this.shown = suggestion;
    this.show(suggestion);
    this.timer = setTimeout(() => this.refuse(), SUGGESTION_SHOWN_MS);
  }

  refuse(): void {
    if (!this.shown) return;
    this.evidence = refuse(this.evidence, this.shown);
    this.hide();
  }

  /** Someone who takes a language out of the list doesn't want it suggested right away. */
  followList(listed: readonly LanguageCode[], before: readonly LanguageCode[]): void {
    for (const language of before) {
      if (!listed.includes(language)) this.evidence = refuse(this.evidence, language);
    }
    if (this.shown && listed.includes(this.shown)) this.hide();
  }

  forget(): void {
    this.evidence = {};
    this.hide();
  }

  private hide(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    if (!this.shown) return;
    this.shown = null;
    this.show(null);
  }
}
