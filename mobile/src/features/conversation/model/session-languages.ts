import type { SessionLanguages } from '@/api';

type Languages = { languages: readonly string[]; myLanguage: string; peerLanguage: string };

/** The server's pair rule is enough for two languages; `langMap` takes over from three. */
export const sessionLanguages = ({
  languages,
  myLanguage,
  peerLanguage,
}: Languages): SessionLanguages => {
  const thirds = languages.filter((code) => code !== myLanguage && code !== peerLanguage);
  return {
    lang: myLanguage,
    targetLang: peerLanguage,
    langMap:
      thirds.length === 0
        ? {}
        : {
            [myLanguage]: [peerLanguage],
            [peerLanguage]: [myLanguage],
            ...Object.fromEntries(thirds.map((code) => [code, [myLanguage, peerLanguage]])),
          },
  };
};

const mapText = (langMap: SessionLanguages['langMap'] = {}): string =>
  Object.entries(langMap)
    .map(([source, targets]) => `${source}:${targets.join(',')}`)
    .sort()
    .join(';');

export const sameLanguages = (a: SessionLanguages, b: SessionLanguages): boolean =>
  a.lang === b.lang && a.targetLang === b.targetLang && mapText(a.langMap) === mapText(b.langMap);
