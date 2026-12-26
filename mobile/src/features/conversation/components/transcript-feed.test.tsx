import { act, fireEvent, render, screen } from '@testing-library/react-native';

import { DialogHost } from '@/components/dialog';
import { joinRoom } from '@/domain/rooms';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';

import { AudioHintNotice } from './audio-hint-notice';
import { GlossarySection } from './glossary-section';
import { TranscriptFeed } from './transcript-feed';

jest.mock('react-native-reanimated', () => ({
  __esModule: true,
  default: { View: jest.requireActual('react-native').View },
  Easing: { out: () => undefined, cubic: undefined },
  FadeIn: undefined,
  useAnimatedStyle: () => ({}),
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
  await fireEvent.press(screen.getAllByText(current)[0]!);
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
    expect(screen.getAllByText(/^민수 · /)).toHaveLength(2);

    await nameFirst(/^conversation\.speaker/, '민수');
    expect(screen.getAllByText(/^민수 · /)).toHaveLength(3);
    expect(screen.getAllByText('민')).toHaveLength(3);

    await nameFirst(/^민수 · /, '');
    expect(screen.getAllByText(/^민수 · /)).toHaveLength(1);
  });

  it('leaves lines without a speaker as they were', async () => {
    say('하나');
    await renderFeed();
    await fireEvent.press(screen.getByText('languages.ko'));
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
