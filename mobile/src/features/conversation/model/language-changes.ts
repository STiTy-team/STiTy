import type { LanguageCode } from '@/domain/languages';
import { usePreferencesStore } from '@/stores/preferences-store';

import { isInConversation } from './conversation-machine';
import { conversationActions, useConversationStore } from './conversation-store';

/** Each change restarts translators on the server, so a talk gets one in this time. */
export const LANGUAGE_CHANGE_GAP_MS = 5_000;

/** How long until the list may change again; 0 outside a conversation. */
export const languageChangeWait = (now = Date.now()): number => {
  const { phase, languagesChangedAt } = useConversationStore.getState();
  if (languagesChangedAt === null || !isInConversation(phase)) return 0;
  return Math.max(0, languagesChangedAt + LANGUAGE_CHANGE_GAP_MS - now);
};

const changeList = (change: () => void): void => {
  if (languageChangeWait() > 0) return;
  const before = usePreferencesStore.getState().languages;
  change();
  const changed = usePreferencesStore.getState().languages !== before;
  if (changed && isInConversation(useConversationStore.getState().phase)) {
    conversationActions.markLanguagesChanged();
  }
};

export const addLanguage = (language: LanguageCode): void =>
  changeList(() => usePreferencesStore.getState().addLanguage(language));

export const removeLanguage = (language: LanguageCode): void =>
  changeList(() => usePreferencesStore.getState().removeLanguage(language));

export const readInLanguage = (language: LanguageCode): void => {
  const { languages, readIn } = usePreferencesStore.getState();
  if (languages.includes(language)) readIn(language);
  else changeList(() => readIn(language));
};
