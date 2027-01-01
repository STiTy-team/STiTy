import { act, fireEvent, render, screen } from '@testing-library/react-native';
import { StyleSheet } from 'react-native';

import { DialogHost } from '@/components/dialog';
import { joinRoom } from '@/domain/rooms';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { usePreferencesStore } from '@/stores/preferences-store';

import { AudioHintNotice } from './audio-hint-notice';
import { GlossarySection } from './glossary-section';
import { TranscriptFeed } from './transcript-feed';

jest.mock('react-native-reanimated', () => ({
  __esModule: true,
  default: { View: jest.requireActual('react-native').View },
  Easing: { out: () => undefined, cubic: undefined },
  FadeIn: undefined,
  useAnimatedStyle: () => ({}),
  useReducedMotion: () => true,
  useSharedValue: (value: unknown) => jest.requireActual('react').useRef({ value }).current,
  withTiming: (value: unknown) => value,
}));
jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));
jest.mock('react-native-safe-area-context', () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));

const store = () => useConversationStore.getState();

const say = (text: string, speaker?: string, unclear = false) =>
  conversationActions.commit('ko', text, `(${text})`, unclear, speaker);

const renderFeed = () =>
  render(
    <>
      <TranscriptFeed />
      <DialogHost />
    </>,
  );

const nameFirst = async (current: RegExp, name: string) => {
  await fireEvent.press(screen.getAllByLabelText(current)[0]!);
  await fireEvent.changeText(screen.getByLabelText('conversation.nameSpeakerTitle'), name);
  await fireEvent.press(screen.getByText('common.save'));
};

beforeEach(() => conversationActions.reset());

describe('speaker names in the feed', () => {
  it('names every line of a speaker, and joins two labels under one name', async () => {
    say('하나', 'Speaker 1');
    say('둘', 'Speaker 2');
    say('셋', 'Speaker 1');
    await renderFeed();
    expect(screen.getAllByText('S1')).toHaveLength(2);

    await nameFirst(/^conversation\.speaker/, '민수');
    expect(screen.getAllByLabelText(/^민수 · /)).toHaveLength(2);

    await nameFirst(/^conversation\.speaker/, '민수');
    expect(screen.getAllByLabelText(/^민수 · /)).toHaveLength(3);
    expect(screen.getAllByText('민')).toHaveLength(3);

    await nameFirst(/^민수 · /, '');
    expect(screen.getAllByLabelText(/^민수 · /)).toHaveLength(1);
  });

  it('leaves lines without a speaker as they were', async () => {
    say('하나');
    await renderFeed();
    await fireEvent.press(screen.getByLabelText('languages.ko'));
    expect(screen.queryByLabelText('conversation.nameSpeakerTitle')).toBeNull();
  });
});

describe('pinning from a line', () => {
  it('picks a word on long press and adds its translation', async () => {
    say('을지로 갈까요?');
    await renderFeed();
    await fireEvent(screen.getByText('(을지로 갈까요?)'), 'longPress');
    await fireEvent.press(screen.getByRole('checkbox', { name: '을지로' }));
    await fireEvent.changeText(screen.getByLabelText('glossary.translation'), 'Euljiro');
    await fireEvent.press(screen.getByText('glossary.addAction'));
    expect(store().glossaryTerms).toEqual(['을지로=Euljiro']);
  });

  it.each([
    ['in a demo', () => conversationActions.setDemo(true)],
    ['for a guest in a room', () => conversationActions.setRoom(joinRoom('ABC234'))],
  ])('is off %s', async (_, enter) => {
    say('을지로');
    await act(enter);
    await renderFeed();
    await fireEvent(screen.getByText('(을지로)'), 'longPress');
    expect(screen.queryByText('glossary.addAction')).toBeNull();
  });
});

describe('the place of each language', () => {
  const sizeOf = (text: string): number =>
    StyleSheet.flatten(screen.getByText(text).props.style).fontSize;

  it('keeps the reader’s language large from the first word to the saved line', async () => {
    usePreferencesStore.setState({ languages: ['en', 'ko'], myLanguage: 'en' });
    await renderFeed();
    const heard = { lineId: 'a', text: '갈까요', settledLength: 3, language: 'ko' };
    await act(() => conversationActions.setLive([heard]));
    const small = sizeOf('갈까요');
    await act(() =>
      conversationActions.setLive([{ ...heard, committedTranslation: 'Shall we go?' }]),
    );
    expect(sizeOf('갈까요')).toBe(small);
    expect(sizeOf('Shall we go?')).toBeGreaterThan(small);

    await act(() => {
      conversationActions.commit('ko', '갈까요?', 'Shall we go?', false, 'Speaker 1', {
        lineId: 'a',
      });
      conversationActions.setLive([]);
      conversationActions.commit('en', 'Yes.', '네.', false, 'Speaker 2');
    });
    expect(sizeOf('갈까요?')).toBe(small);
    expect(sizeOf('Yes.')).toBe(sizeOf('Shall we go?'));
    expect(sizeOf('네.')).toBe(small);
  });

  it('marks a speaker once while they go on', async () => {
    say('하나', 'Speaker 1');
    say('둘', 'Speaker 1');
    say('셋', 'Speaker 2');
    await renderFeed();
    expect(screen.getAllByText('S1')).toHaveLength(1);
    expect(screen.getAllByText('S2')).toHaveLength(1);
  });
});

describe('lines without a translation', () => {
  it('says whether it is late or never came, in the large and the small place', async () => {
    usePreferencesStore.setState({ languages: ['en', 'ko'], myLanguage: 'en' });
    const key = { translationLanguage: 'en' };
    const late = conversationActions.commit('ko', '하나', '', false, undefined, {
      ...key,
      pending: true,
    });
    await renderFeed();
    expect(screen.getByText('conversation.translating')).toBeTruthy();
    expect(screen.getByText('하나')).toBeTruthy();

    await act(() => conversationActions.stopAwaitingTranslation(late));
    expect(screen.queryByText('conversation.translating')).toBeNull();
    expect(screen.getByText('conversation.noTranslationOriginalBelow')).toBeTruthy();

    await act(() => void conversationActions.commit('en', 'Two', ''));
    expect(screen.getByText('conversation.noTranslation')).toBeTruthy();
  });
});

describe('reading back', () => {
  const scrollTo = (y: number) =>
    fireEvent.scroll(screen.getByTestId('talk-list'), {
      nativeEvent: {
        contentOffset: { x: 0, y },
        contentSize: { width: 390, height: 2_000 },
        layoutMeasurement: { width: 390, height: 600 },
      },
    });

  it('counts the sentences that came meanwhile, and goes back on a press', async () => {
    say('하나');
    await renderFeed();
    const list = screen.getByTestId('talk-list');
    await fireEvent(list, 'layout', { nativeEvent: { layout: { height: 600 } } });
    await fireEvent(list, 'contentSizeChange', 390, 2_000);
    await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
    expect(screen.queryByText('conversation.backToLive')).toBeNull();

    await scrollTo(1_345);
    expect(screen.queryByText('conversation.backToLive')).toBeNull();
    await scrollTo(900);
    expect(screen.getByText('conversation.backToLive')).toBeTruthy();
    await act(() => void say('둘'));
    expect(screen.getByText('conversation.newSentence')).toBeTruthy();
    await act(() => void say('셋'));
    await fireEvent.press(screen.getByText('conversation.newSentences'));
    expect(screen.queryByText('conversation.newSentences')).toBeNull();
  });
});

describe('a line in a language outside the list', () => {
  it('names the language under it, also when it may be misheard', async () => {
    conversationActions.commit('ja', 'はい', '네', false, 'Speaker 1', { unexpected: true });
    conversationActions.commit('ja', 'ええ', '네', true, 'Speaker 1', { unexpected: true });
    conversationActions.commit('en', 'Yes', '네', false, 'Speaker 1');
    await render(<TranscriptFeed />);
    expect(screen.getByText('languages.ja')).toBeTruthy();
    expect(screen.getByText('languages.ja · conversation.unclear')).toBeTruthy();
    expect(screen.queryByText('languages.en')).toBeNull();
  });
});

describe('unclear lines', () => {
  it('says so in words', async () => {
    say('분명한 말');
    say('흐릿한 말', undefined, true);
    await renderFeed();
    expect(screen.getAllByText('conversation.unclear')).toHaveLength(1);
  });
});

describe('GlossarySection', () => {
  it('adds and removes terms and sets a topic', async () => {
    await render(
      <>
        <GlossarySection />
        <DialogHost />
      </>,
    );
    await fireEvent.press(screen.getByText('glossary.add'));
    await fireEvent.changeText(screen.getByLabelText('glossary.term'), 'Euljiro');
    await fireEvent.press(screen.getByText('glossary.addAction'));
    expect(store().glossaryTerms).toEqual(['Euljiro']);
    await fireEvent.press(screen.getByLabelText(/^glossary\.remove/));
    expect(store().glossaryTerms).toEqual([]);

    await fireEvent.press(screen.getByText('glossary.topic'));
    await fireEvent.changeText(screen.getByLabelText('glossary.topic'), 'Lease');
    await fireEvent.press(screen.getByText('common.save'));
    expect(store().topic).toBe('Lease');
  });
});

describe('AudioHintNotice', () => {
  it('shows only while there is a hint', async () => {
    await render(<AudioHintNotice />);
    expect(screen.queryByText(/audioHints/)).toBeNull();
    await act(() => conversationActions.setAudioHint('move_closer'));
    expect(screen.getByText('conversation.audioHints.move_closer')).toBeTruthy();
    await act(() => conversationActions.setAudioHint(''));
    expect(screen.queryByText(/audioHints/)).toBeNull();
  });
});
