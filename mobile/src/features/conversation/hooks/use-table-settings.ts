import type { TFunction } from 'i18next';
import { useTranslation } from 'react-i18next';
import { useWindowDimensions } from 'react-native';
import { useShallow } from 'zustand/react/shallow';

import { usePreferencesStore, type LanguageSettings } from '@/stores/preferences-store';

/** Below this a column holds too few words a line, so the languages go one above the other. */
const COLUMNS_MIN_WIDTH = 600;

export const useLanguageSettings = (): LanguageSettings =>
  usePreferencesStore(useShallow(({ languages, myLanguage }) => ({ languages, myLanguage })));

export const useTableColumns = (): boolean => useWindowDimensions().width >= COLUMNS_MIN_WIDTH;

/** Words for whoever reads that language, whatever language the app itself is in. */
export const useReaderTranslation = (language: string): TFunction =>
  useTranslation('translation', { lng: language }).t;
