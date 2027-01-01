/** Languages the server can both recognize and translate; only these can be chosen. */
export const SUPPORTED_LANGUAGES = [
  'ko',
  'en',
  'ja',
  'zh',
  'es',
  'fr',
  'de',
  'it',
  'pt',
  'nl',
  'pl',
  'vi',
  'ar',
] as const;

export type LanguageCode = (typeof SUPPORTED_LANGUAGES)[number];

/** Each language named in itself, for someone who can't read the app's own language. */
export const NATIVE_LANGUAGE_NAMES = {
  en: 'English',
  ko: '한국어',
  ja: '日本語',
  zh: '中文',
  es: 'Español',
  fr: 'Français',
  de: 'Deutsch',
  it: 'Italiano',
  pt: 'Português',
  nl: 'Nederlands',
  pl: 'Polski',
  vi: 'Tiếng Việt',
  ar: 'العربية',
  id: 'Bahasa Indonesia',
  th: 'ไทย',
} as const satisfies Record<LanguageCode, string> & Record<string, string>;

/** A conversation needs at least two languages to translate between. */
export const MIN_CONVERSATION_LANGUAGES = 2;

const BCP47: Record<string, string> = {
  ko: 'ko-KR',
  en: 'en-US',
  ja: 'ja-JP',
  zh: 'zh-CN',
  es: 'es-ES',
  fr: 'fr-FR',
  de: 'de-DE',
  id: 'id-ID',
  vi: 'vi-VN',
  th: 'th-TH',
  it: 'it-IT',
  pt: 'pt-BR',
  nl: 'nl-NL',
  pl: 'pl-PL',
  ar: 'ar-SA',
};

const ENGLISH_NAMES: Record<string, string> = {
  korean: 'ko',
  english: 'en',
  japanese: 'ja',
  chinese: 'zh',
  spanish: 'es',
  french: 'fr',
  german: 'de',
  indonesian: 'id',
  vietnamese: 'vi',
  thai: 'th',
  italian: 'it',
  portuguese: 'pt',
  dutch: 'nl',
  polish: 'pl',
  arabic: 'ar',
};

export const isSupportedLanguage = (code: string): code is LanguageCode =>
  (SUPPORTED_LANGUAGES as readonly string[]).includes(code);

/** Servers report either an ISO code ("ko") or an English name ("Korean"). */
export const normalizeLanguageCode = (value: string): string => {
  const lower = value.trim().toLowerCase();
  return ENGLISH_NAMES[lower] ?? lower.slice(0, 2);
};

export const toLanguageTag = (code: string): string => BCP47[code] ?? code;
