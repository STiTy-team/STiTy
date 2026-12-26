/** The server refuses longer `speak` requests. */
export const MAX_REQUEST_CHARS = 400;
const MIN_REQUEST_CHARS = 40;

const SENTENCE_BREAK = /(?<=[.!?…]["'”’)\]]?)\s+|(?<=[。！？]["'”’」』）]?)/u;
const CLAUSE_BREAK = /(?<=[.!?…,;:]["'”’)\]]?)\s+|(?<=[。！？、，；：]["'”’」』）]?)/u;

const isCjk = (language: string) => language === 'zh' || language === 'ja';

const joiner = (language: string) => (isCjk(language) ? '' : ' ');

const splitLong = (text: string): string[] => {
  const pieces: string[] = [];
  let rest = text;
  while (rest.length > MAX_REQUEST_CHARS) {
    const space = rest.lastIndexOf(' ', MAX_REQUEST_CHARS);
    const cut = space > 0 ? space : MAX_REQUEST_CHARS;
    pieces.push(rest.slice(0, cut).trim());
    rest = rest.slice(cut).trim();
  }
  return rest ? [...pieces, rest] : pieces;
};

/** Sentence-sized requests, so a failure halfway leaves little text whose fate is unknown. */
export const splitRequests = (text: string, language: string): string[] => {
  const requests: string[] = [];
  let open = '';
  for (const sentence of text.trim().replace(/\s+/g, ' ').split(SENTENCE_BREAK).filter(Boolean)) {
    open = open ? `${open}${joiner(language)}${sentence}` : sentence;
    if (open.length < MIN_REQUEST_CHARS) continue;
    requests.push(open);
    open = '';
  }
  if (open) requests.push(open);
  return requests.flatMap(splitLong);
};

/**
 * What is left of a request after `heard`, the words of each clause the server sent. A server that
 * doesn't tell the words may join clauses, and then a few of them are left although they were heard.
 */
export const textAfterClauses = (
  text: string,
  heard: (string | undefined)[],
  language: string,
): string => {
  const rest = heard.reduce<string | null>(
    (left, words) => (words && left?.startsWith(words) ? left.slice(words.length).trim() : null),
    text,
  );
  return (
    rest ?? text.split(CLAUSE_BREAK).filter(Boolean).slice(heard.length).join(joiner(language))
  );
};

export const joinTexts = (texts: string[], language: string): string =>
  texts.filter(Boolean).join(joiner(language));

/** The words `text` adds after `start`, or null when it isn't a continuation of it. */
export const continuationOf = (start: string, text: string, language: string): string | null => {
  if (!text.startsWith(start)) return null;
  const added = text.slice(start.length);
  if (!added || isCjk(language) || /^\s/.test(added)) return added.trim();
  return null;
};
