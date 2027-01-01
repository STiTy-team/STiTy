import { act, render, screen } from '@testing-library/react-native';
import { StyleSheet } from 'react-native';

import { joinRoom } from '@/domain/rooms';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { themes } from '@/theme/colors';

import { PresentScreen } from './present-screen';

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
jest.mock('expo-router', () => ({ router: {} }));
jest.mock('expo-keep-awake', () => ({
  activateKeepAwakeAsync: async () => {},
  deactivateKeepAwake: async () => {},
}));
jest.mock('@/services/screen-orientation', () => ({
  screenOrientation: { landscape: async () => {}, portrait: async () => {} },
}));
jest.mock('react-native-safe-area-context', () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));

const colorOf = (text: RegExp) => StyleSheet.flatten(screen.getByText(text).props.style).color;
const code = () => screen.getByLabelText('conversation.inviteQr').props.width;

beforeEach(() => {
  conversationActions.reset();
  conversationActions.setRoom({ ...joinRoom('ABC234'), shared: false });
  useConversationStore.setState({
    phase: 'recording',
    readiness: { server: true, microphone: true },
  });
});

it('shows a large QR code before the talk and a small one during it', async () => {
  await render(<PresentScreen />);
  const large = code();
  expect(screen.getByText('conversation.emptyTitle')).toBeTruthy();
  await act(() => {
    conversationActions.commit('ko', '안녕하세요', 'Hello');
  });
  expect(code()).toBeLessThan(large);
  expect(screen.queryByText('conversation.emptyTitle')).toBeNull();
});

it('keeps finished lines readable and shows both languages of the live one', async () => {
  conversationActions.commit('ko', '첫 번째 말', 'First words');
  conversationActions.setLive([
    { lineId: 'live', language: 'ko', text: '두 번째', committedTranslation: 'Second' },
  ]);
  await render(<PresentScreen />);
  expect(colorOf(/First words/)).toBe(themes.dark.textSecondary);
  expect(colorOf(/첫 번째 말/)).toBe(themes.dark.textSecondary);
  expect(colorOf(/Second/)).toBe(themes.dark.text);
  expect(screen.getByText(/두 번째/)).toBeTruthy();
});
