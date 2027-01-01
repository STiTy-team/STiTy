import { act, fireEvent, render, screen, within } from '@testing-library/react-native';
import { StyleSheet, useWindowDimensions } from 'react-native';

import { DialogHost } from '@/components/dialog';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import { usePreferencesStore } from '@/stores/preferences-store';
import { themes } from '@/theme/colors';

import { FaceToFaceFeed } from './face-to-face-feed';
import { LargeFeed } from './large-feed';
import { ScreenLayoutControl } from './screen-layout-control';
import { TranscriptFeed } from './transcript-feed';

jest.mock('react-native-reanimated', () => ({
  __esModule: true,
  default: { View: jest.requireActual('react-native').View },
  Easing: { out: () => undefined, cubic: undefined },
  useAnimatedStyle: () => ({}),
  useReducedMotion: () => true,
  useSharedValue: (value: unknown) => jest.requireActual('react').useRef({ value }).current,
  withTiming: (value: unknown) => value,
}));
jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));
jest.mock('react-native-safe-area-context', () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));
jest.mock('react-native/Libraries/Utilities/useWindowDimensions', () => ({
  __esModule: true,
  default: jest.fn(),
}));

const width = (value: number) =>
  jest.mocked(useWindowDimensions).mockReturnValue({
    width: value,
    height: 844,
    scale: 1,
    fontScale: 1,
  });

const look = (text: string) => {
  const { fontSize, fontFamily, color, fontStyle } = StyleSheet.flatten(
    screen.getByText(text).props.style,
  );
  return { fontSize, fontFamily, color, fontStyle };
};

beforeEach(() => {
  width(390);
  conversationActions.reset();
  conversationActions.setPhase('idle');
  useConversationPreferences.getState().reset();
  usePreferencesStore.setState({ languages: ['ko', 'en'], myLanguage: 'ko' });
});

const talk = () => {
  conversationActions.commit('ko', '갈까요?', 'Shall we go?', false, 'Speaker 3');
  conversationActions.commit('en', 'Sure.', '좋아요.', false, 'Speaker 1');
};

describe('shared table', () => {
  it.each([390, 820])('shows both languages alike whoever spoke, at %i wide', async (value) => {
    width(value);
    talk();
    await render(<TranscriptFeed table />);
    const looks = ['갈까요?', 'Shall we go?', 'Sure.', '좋아요.'].map(look);
    looks.forEach((each) => expect(each).toEqual(looks[0]));
    expect(screen.queryAllByText('KO')).toHaveLength(value < 600 ? 2 : 0);
    expect(screen.queryAllByRole('header')).toHaveLength(value < 600 ? 0 : 2);
  });

  it('leaves the standard layout leading with my language', async () => {
    talk();
    await render(<TranscriptFeed />);
    expect(look('좋아요.').fontSize).toBeGreaterThan(look('Sure.').fontSize!);
    expect(screen.getAllByText('S1')).toHaveLength(1);
  });

  it('underlines unclear lines without slanting them, and says what a missing translation is', async () => {
    conversationActions.commit('ko', '뭐라고요', 'What', true);
    conversationActions.commit('en', 'OK.', '');
    conversationActions.commit('en', 'Wait.', '', false, undefined, { pending: true });
    await render(<TranscriptFeed table />);
    const styleOf = (text: string) => StyleSheet.flatten(screen.getByText(text).props.style);
    const underlined = { textDecorationStyle: 'dotted', color: themes.light.text };
    expect(styleOf('뭐라고요')).toMatchObject(underlined);
    expect(styleOf('What')).toMatchObject(underlined);
    expect(styleOf('뭐라고요').fontStyle).toBeUndefined();
    expect(screen.getAllByText('conversation.unclear')).toHaveLength(1);
    expect(screen.getAllByText('conversation.noTranslation')).toHaveLength(1);
    expect(screen.getAllByText('conversation.translating')).toHaveLength(1);
  });

  it('names a speaker by the server’s label, not the number on screen', async () => {
    talk();
    await render(
      <>
        <TranscriptFeed table />
        <DialogHost />
      </>,
    );
    await fireEvent.press(screen.getAllByText(/^conversation\.speaker/)[0]!);
    await fireEvent.changeText(screen.getByLabelText('conversation.nameSpeakerTitle'), 'Minji');
    await fireEvent.press(screen.getByText('common.save'));
    expect(useConversationStore.getState().speakerNames).toEqual({ 'Speaker 3': 'Minji' });
  });

  it('keeps both languages alike with large text', async () => {
    talk();
    await render(<LargeFeed table />);
    expect(look('Sure.')).toEqual(look('좋아요.'));
    expect(look('Sure.').fontSize).toBe(34);
  });
});

describe('face to face', () => {
  it('gives each side its own language, with only the far half turned around', async () => {
    talk();
    await render(<FaceToFaceFeed large={false} />);
    await act(async () => {});
    const turned = screen.root!.queryAll(
      (node) => StyleSheet.flatten(node.props.style)?.transform?.[0]?.rotate === '180deg',
    );
    expect(turned).toHaveLength(1);
    const far = within(turned[0]!);
    expect(far.getByText('Shall we go?')).toBeTruthy();
    expect(far.getByText('Sure.')).toBeTruthy();
    expect(far.queryByText('갈까요?')).toBeNull();
    expect(screen.getByText('갈까요?')).toBeTruthy();
    expect(screen.getByText('좋아요.')).toBeTruthy();
  });

  it('leaves out a folded line on the side that already has its words', async () => {
    const id = conversationActions.commit('ko', '하나 둘', 'one two');
    conversationActions.rewriteEntry(id, 'two', 'two');
    conversationActions.setReady({ server: true, microphone: true });
    conversationActions.setPhase('recording');
    await render(<FaceToFaceFeed large={false} />);
    expect(screen.getAllByText('two')).toHaveLength(1);
    expect(screen.getAllByText('conversation.emptyTitle')).toHaveLength(1);
  });
});

it('changes the layout in one tap in conversation settings', async () => {
  await render(<ScreenLayoutControl />);
  await fireEvent.press(screen.getByText('screenLayout.table'));
  expect(useConversationPreferences.getState().screenLayout).toBe('table');
  expect(screen.getByText('screenLayout.tableHint')).toBeTruthy();
});
