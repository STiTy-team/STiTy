import { act, fireEvent, render, screen } from '@testing-library/react-native';

import { getConversationController } from '@/features/conversation/conversation-runtime';
import { conversationActions } from '@/features/conversation/model/conversation-store';
import { usePreferencesStore } from '@/stores/preferences-store';

import { LanguageSuggestion } from './language-suggestion';

jest.mock('react-native-reanimated', () => ({
  __esModule: true,
  default: { View: jest.requireActual('react-native').View },
  FadeIn: undefined,
}));

beforeEach(() => {
  conversationActions.reset();
  conversationActions.setPhase('recording');
  usePreferencesStore.setState({ languages: ['ko', 'en'], myLanguage: 'ko' });
});

it('adds the language only when asked to', async () => {
  await render(<LanguageSuggestion />);
  expect(screen.queryByText('conversation.suggestLanguage')).toBeNull();
  await act(() => conversationActions.suggestLanguage('ja'));
  expect(usePreferencesStore.getState().languages).toEqual(['ko', 'en']);
  await fireEvent.press(screen.getByText('home.add'));
  expect(usePreferencesStore.getState().languages).toEqual(['ko', 'en', 'ja']);
});

it('passes a no on', async () => {
  const refuse = jest.spyOn(getConversationController(), 'refuseLanguage');
  conversationActions.suggestLanguage('ja');
  await render(<LanguageSuggestion />);
  await fireEvent.press(screen.getByText('conversation.suggestLanguageNo'));
  expect(refuse).toHaveBeenCalled();
  expect(usePreferencesStore.getState().languages).toEqual(['ko', 'en']);
});
