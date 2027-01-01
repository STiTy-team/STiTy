import { act, fireEvent, render, screen } from '@testing-library/react-native';

import { joinRoom } from '@/domain/rooms';
import { conversationActions } from '@/features/conversation/model/conversation-store';
import { LANGUAGE_CHANGE_GAP_MS } from '@/features/conversation/model/language-changes';
import { usePreferencesStore } from '@/stores/preferences-store';

import { LanguageList } from './language-list';

jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));
jest.mock('@/config/features', () => ({
  ...jest.requireActual('@/config/features'),
  hasVoice: (code: string) => code !== 'zh',
}));

const languages = () => usePreferencesStore.getState().languages;
const add = async (name: string) => {
  await fireEvent.press(screen.getByText('home.addALanguage'));
  await fireEvent.press(screen.getByText(name));
};

beforeEach(() => {
  jest.useFakeTimers();
  conversationActions.reset();
  conversationActions.setPhase('recording');
  usePreferencesStore.setState({ languages: ['ko', 'en'], myLanguage: 'ko' });
});
afterEach(() => jest.useRealTimers());

it('adds a language during a talk, then waits before the next change', async () => {
  await render(<LanguageList />);
  expect(screen.queryByText('languages.ja')).toBeNull();
  await add('languages.ja');
  expect(languages()).toEqual(['ko', 'en', 'ja']);
  expect(screen.getByText('home.languagesWait')).toBeTruthy();

  const removals = screen.getAllByLabelText('home.removeLanguage');
  expect(removals).toHaveLength(2);
  await fireEvent.press(removals[1]!);
  await add('languages.fr');
  expect(languages()).toEqual(['ko', 'en', 'ja']);
  expect(usePreferencesStore.getState().myLanguage).toBe('ko');

  await act(() => jest.advanceTimersByTime(LANGUAGE_CHANGE_GAP_MS));
  expect(screen.getByText('home.languagesHint')).toBeTruthy();
  await fireEvent.press(screen.getAllByLabelText('home.removeLanguage')[1]!);
  expect(languages()).toEqual(['ko', 'en']);
  expect(screen.queryByLabelText('home.removeLanguage')).toBeNull();
});

it('makes one of the languages mine at any time', async () => {
  await render(<LanguageList />);
  await add('languages.ja');
  await fireEvent.press(screen.getByText('languages.en'));
  expect(usePreferencesStore.getState().myLanguage).toBe('en');
});

it('has no waiting time outside a talk', async () => {
  conversationActions.setPhase('idle');
  await render(<LanguageList />);
  await add('languages.ja');
  await add('languages.fr');
  expect(languages()).toEqual(['ko', 'en', 'ja', 'fr']);
});

it('says which languages are text only', async () => {
  await render(<LanguageList />);
  await fireEvent.press(screen.getByText('home.addALanguage'));
  expect(screen.getAllByText('home.textOnly')).toHaveLength(1);
  await fireEvent.press(screen.getByText('languages.zh'));
  expect(screen.getAllByText('home.textOnly')).toHaveLength(1);
});

it('lets a guest choose only what they read', async () => {
  conversationActions.setRoom(joinRoom('ABC234'));
  usePreferencesStore.setState({ languages: ['ko', 'en', 'fr'], myLanguage: 'en' });
  await render(<LanguageList />);
  expect(screen.getByText('home.languagesHintGuest')).toBeTruthy();
  expect(screen.queryByLabelText('home.removeLanguage')).toBeNull();
  await fireEvent.press(screen.getByText('home.readAnotherLanguage'));
  await fireEvent.press(screen.getByText('languages.ja'));
  expect(usePreferencesStore.getState()).toMatchObject({
    languages: ['ko', 'ja', 'fr'],
    myLanguage: 'ja',
  });
});
