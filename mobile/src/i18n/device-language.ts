import { getLocales } from 'expo-localization';

import { NATIVE_LANGUAGE_NAMES } from '@/domain/languages';

export const UI_LANGUAGES = ['en', 'ko', 'ja', 'zh', 'es', 'fr', 'id', 'vi', 'th', 'de'] as const;

export type UiLanguage = (typeof UI_LANGUAGES)[number];

export const isUiLanguage = (code: string | null | undefined): code is UiLanguage =>
  !!code && (UI_LANGUAGES as readonly string[]).includes(code);

export const phoneLanguage = (): string => getLocales()[0]?.languageCode ?? 'en';

export const deviceLanguage = (): UiLanguage => {
  const code = phoneLanguage();
  return isUiLanguage(code) ? code : 'en';
};

export const UI_LANGUAGE_NAMES: Record<UiLanguage, string> = NATIVE_LANGUAGE_NAMES;
