type Piece = { key: string; text: string };

export type LineTranslation = {
  language?: string;
  pieces: readonly Piece[];
  settled: string;
  text: string;
  draft: string;
};

export type LiveLine = {
  id: string;
  language: string;
  text: string;
  settledLength: number;
  translations: readonly LineTranslation[];
  segmentId?: string;
  firstSeq?: number;
  lastSeq?: number;
  closing: boolean;
};

export type LiveLines = { lines: readonly LiveLine[]; nextId: number };

export type HeardPartial = {
  text: string;
  language: string;
  seq?: number;
  translation?: string;
  committedTranslation?: string;
  targetLang?: string;
};

export type HeardPiece = {
  language: string;
  translation: string;
  segmentId?: string;
  start?: string;
  end?: string;
  targetLang?: string;
};

export type HeardFinal = {
  original: string;
  translation: string;
  segmentId?: string;
  targetLang?: string;
  commitReason?: string;
};

export const NO_LIVE_LINES: LiveLines = { lines: [], nextId: 1 };

export const CLOSING_LINE_LIMIT_MS = 3_500;

const PIECE_REASONS = ['lcp', 'early'];
const SEPARATE_LINE_REASON = 'overlap';
const UNSPACED_LANGUAGES = ['ja', 'zh', 'yue', 'th'];

export const wordGap = (language: string): string =>
  UNSPACED_LANGUAGES.includes(language) ? '' : ' ';

const tokensOf = (text: string, language: string): string[] =>
  UNSPACED_LANGUAGES.includes(language) ? [...text] : (text.match(/\s*\S+/g) ?? []);

const settledLengthOf = (before: string, now: string, language: string): number => {
  const old = tokensOf(before, language);
  const tokens = tokensOf(now, language);
  let count = 0;
  while (count < tokens.length - 1 && tokens[count] === old[count]) count += 1;
  return tokens.slice(0, count).join('').length;
};

const bare = (word = ''): string => word.toLowerCase().replace(/[\s.,!?…。、！？]/g, '');

const startsAlike = (a: string, b: string, language: string): boolean =>
  bare(tokensOf(a, language)[0]) === bare(tokensOf(b, language)[0]);

const oneSpaced = (text: string): string => text.trim().replace(/\s+/g, ' ');

const pieceKeyOf = ({ segmentId, start, end, translation }: HeardPiece): string =>
  JSON.stringify([segmentId, start, end, translation.trim()]);

const KO_BARE_PARTICLE =
  /^(?:을|를|은|는|에서|으로|부터|까지|한테|에게|께|처럼|보다|에|의)(?=\s|[.,!?;:]|$)/;

const joinWords = (...parts: string[]): string => {
  let out = '';
  for (const part of parts) {
    if (!part) continue;
    if (!out) {
      out = part;
    } else if (/[\uac00-\ud7a3]$/.test(out) && KO_BARE_PARTICLE.test(part)) {
      out += part;
    } else {
      out += ` ${part}`;
    }
  }
  return out;
};

const startsWithWords = (text: string, start: string): boolean =>
  `${text} `.startsWith(`${start} `);

const endsWithWords = (text: string, end: string): boolean => ` ${text}`.endsWith(` ${end}`);

const heldTranslation = (settled: string, pieces: readonly Piece[]): string => {
  const joined = (count: number) => joinWords(...pieces.slice(0, count).map(({ text }) => text));
  if (startsWithWords(settled, joined(pieces.length))) return settled;
  let included = pieces.length;
  while (included > 0 && !endsWithWords(settled, joined(included))) included -= 1;
  return joinWords(settled, ...pieces.slice(included).map(({ text }) => text));
};

const NO_TRANSLATION: LineTranslation = { pieces: [], settled: '', text: '', draft: '' };

const sameTarget = (a: LineTranslation, language?: string): boolean =>
  !a.language || !language || a.language === language;

export const translationOf = (line: LiveLine, language?: string): LineTranslation =>
  line.translations.find((each) => sameTarget(each, language)) ?? {
    ...NO_TRANSLATION,
    ...(language && { language }),
  };

const withTranslation = (
  line: LiveLine,
  language: string | undefined,
  change: Partial<LineTranslation>,
): LiveLine => {
  const before = translationOf(line, language);
  const next = { ...before, ...(language && { language }), ...change };
  const held = { ...next, text: heldTranslation(next.settled, next.pieces) };
  return {
    ...line,
    translations: line.translations.includes(before)
      ? line.translations.map((each) => (each === before ? held : each))
      : [...line.translations, held],
  };
};

const hasTranslation = (line: LiveLine, language?: string): boolean =>
  Boolean(translationOf(line, language).text);

export const isEarlyPiece = ({
  original,
  translation,
  commitReason,
}: Omit<HeardFinal, 'segmentId'>): boolean =>
  !original.trim() && Boolean(translation.trim()) && PIECE_REASONS.includes(commitReason ?? '');

const replaceLine = (state: LiveLines, line: LiveLine): LiveLines => ({
  ...state,
  lines: state.lines.map((each) => (each.id === line.id ? line : each)),
});

const openLine = (state: LiveLines, language: string): { state: LiveLines; line: LiveLine } => {
  const line: LiveLine = {
    id: `line-${state.nextId}`,
    language,
    text: '',
    settledLength: 0,
    translations: [],
    closing: false,
  };
  return { state: { lines: [...state.lines, line], nextId: state.nextId + 1 }, line };
};

const closeEvery = (lines: readonly LiveLine[]): LiveLine[] =>
  lines.map((line) => (line.closing ? line : { ...line, closing: true }));

export const clearLines = (state: LiveLines): LiveLines => ({ ...state, lines: [] });

export const closeAllLines = (state: LiveLines): LiveLines => ({
  ...state,
  lines: closeEvery(state.lines),
});

const isNextLine = (line: LiveLine, text: string): boolean => {
  if (!line.text || !text) return false;
  const alike = startsAlike(line.text, text, line.language);
  if (line.closing) {
    const shorter =
      tokensOf(text, line.language).length < tokensOf(line.text, line.language).length - 1;
    return !alike || shorter;
  }
  return !alike && line.settledLength > 0 && text.length < line.text.length;
};

const translatedLine = (
  lines: readonly LiveLine[],
  { seq, text }: HeardPartial,
): LiveLine | undefined => {
  if (seq !== undefined && lines.some(({ firstSeq }) => firstSeq !== undefined)) {
    return lines.findLast(({ firstSeq }) => firstSeq === undefined || firstSeq <= seq);
  }
  return (
    lines.find((line) => line.text && startsAlike(line.text, text, line.language)) ?? lines.at(-1)
  );
};

const isTranslated = ({ translation, committedTranslation }: HeardPartial): boolean =>
  translation !== undefined || committedTranslation !== undefined;

const withWords = (line: LiveLine, { text, seq, language }: HeardPartial): LiveLine => {
  const words = text.trim();
  if (!words) return line;
  return {
    ...line,
    language: language || line.language,
    text: words,
    settledLength: settledLengthOf(line.text, words, language || line.language),
    ...(seq !== undefined && { firstSeq: Math.min(line.firstSeq ?? seq, seq), lastSeq: seq }),
    closing: false,
  };
};

const withTranslated = (
  line: LiveLine,
  { translation, committedTranslation, targetLang }: HeardPartial,
): LiveLine => {
  const before = translationOf(line, targetLang);
  const settled = oneSpaced(committedTranslation ?? '');
  return withTranslation(line, targetLang, {
    settled: settled.length > before.settled.length ? settled : before.settled,
    draft: translation === undefined ? before.draft : translation.trim(),
  });
};

const hearEmpty = (state: LiveLines, message: HeardPartial): LiveLines => {
  const newest = state.lines.at(-1);
  if (!newest) return state;
  const aboutEarlierLine =
    isTranslated(message) &&
    message.seq !== undefined &&
    newest.firstSeq !== undefined &&
    message.seq < newest.firstSeq;
  return aboutEarlierLine ? state : closeAllLines(state);
};

const hearTranslated = (state: LiveLines, message: HeardPartial): LiveLines => {
  const line = translatedLine(state.lines, message);
  if (!line && state.lines.length > 0) return state;
  const opened = line ? { state, line } : openLine(state, message.language);
  const alreadyHeard =
    message.seq !== undefined &&
    opened.line.lastSeq !== undefined &&
    message.seq <= opened.line.lastSeq;
  const heard =
    alreadyHeard || (opened.line.closing && opened.line.text)
      ? opened.line
      : withWords(opened.line, message);
  return replaceLine(opened.state, withTranslated(heard, message));
};

export const hearPartial = (state: LiveLines, message: HeardPartial): LiveLines => {
  const text = message.text.trim();
  if (!text && !message.translation?.trim() && !message.committedTranslation?.trim()) {
    return hearEmpty(state, message);
  }
  if (isTranslated(message)) return hearTranslated(state, message);
  const newest = state.lines.at(-1);
  if (newest && !isNextLine(newest, text)) {
    return replaceLine(state, withWords(newest, message));
  }
  const opened = openLine(closeAllLines(state), message.language);
  return replaceLine(opened.state, withWords(opened.line, message));
};

export const hearPiece = (
  state: LiveLines,
  message: HeardPiece,
): { state: LiveLines; added: boolean; lineId: string } => {
  const { language, translation, segmentId, targetLang } = message;
  const piece = oneSpaced(translation);
  const key = pieceKeyOf(message);
  const known =
    (segmentId && state.lines.find((line) => line.segmentId === segmentId)) ||
    state.lines.find((line) => !line.segmentId || !segmentId);
  const opened = known ? { state, line: known } : openLine(closeAllLines(state), language);
  const { line } = opened;
  const { pieces, draft } = translationOf(line, targetLang);
  if (!piece || pieces.some((each) => each.key === key)) {
    return { state, added: false, lineId: line.id };
  }
  return {
    state: replaceLine(
      opened.state,
      withTranslation(segmentId ? { ...line, segmentId } : line, targetLang, {
        pieces: [...pieces, { key, text: piece }],
        draft: draft.startsWith(piece) ? draft.slice(piece.length).trim() : '',
      }),
    ),
    added: true,
    lineId: line.id,
  };
};

export const closeLine = (
  state: LiveLines,
  { original, translation, segmentId, targetLang, commitReason }: HeardFinal,
): {
  state: LiveLines;
  lineId?: string;
  translation: string;
  shown: string;
  others: { language: string; text: string }[];
} => {
  const rest = translation.trim();
  const { lines } = state;
  const isOtherSegment = (each: LiveLine) =>
    Boolean(segmentId && each.segmentId && each.segmentId !== segmentId);
  const line =
    commitReason === SEPARATE_LINE_REASON
      ? undefined
      : (segmentId && lines.find((each) => each.segmentId === segmentId)) ||
        lines.find((each) => !isOtherSegment(each) && hasTranslation(each, targetLang)) ||
        lines.find(
          (each) =>
            !isOtherSegment(each) && each.text && startsAlike(each.text, original, each.language),
        ) ||
        lines.find((each) => !isOtherSegment(each));
  if (!line) return { state, translation: rest, shown: '', others: [] };
  const held = translationOf(line, targetLang);
  return {
    state: { ...state, lines: lines.slice(lines.indexOf(line) + 1) },
    lineId: line.id,
    translation: joinWords(held.text, rest),
    shown: joinWords(held.text, held.draft),
    others: line.translations.flatMap(({ language, text }) =>
      language && text && language !== held.language ? [{ language, text }] : [],
    ),
  };
};

export const giveUpLine = (state: LiveLines, id: string): LiveLines => ({
  ...state,
  lines: state.lines.filter(
    (line) => line.id !== id || !line.closing || line.translations.some(({ text }) => text),
  ),
});

const NEGATIVE =
  /^(not|no|never|none|cannot|\w+n't|안|못|않\S*|아니\S*|아닙\S*|없\S*|말고|마세요)$/i;

const trimMarks = (word: string): string =>
  word.replace(/’/g, "'").replace(/^["'“”‘(\[]+|[.,!?;:…。、！？"'“”)\]]+$/g, '');

export const correctedWords = (shown: string, final: string): string[] => {
  if (!shown || final.startsWith(shown)) return [];
  const before = new Set(shown.split(/\s+/).map((word) => trimMarks(word).toLowerCase()));
  const changed = final.split(/\s+/).filter((word) => {
    const plain = trimMarks(word);
    return !before.has(plain.toLowerCase()) && (NEGATIVE.test(plain) || /\d/.test(plain));
  });
  return [...new Set(changed)];
};
