import { act, render, screen } from '@testing-library/react-native';

import { newRoom } from '@/domain/rooms';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';

import { SessionPanel } from './session-panel';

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

beforeEach(() => conversationActions.reset());

it('says whether the microphone is on, and offers the room once it has a code', async () => {
  useConversationStore.setState({
    phase: 'recording',
    readiness: { server: true, microphone: true },
  });
  await render(<SessionPanel />);
  expect(screen.getByText('conversation.microphoneOn')).toBeTruthy();
  expect(screen.queryByLabelText('conversation.inviteQr')).toBeNull();

  await act(() => {
    conversationActions.setRoom({ ...newRoom(), code: 'ABC234' });
    conversationActions.setReading(true);
  });
  expect(screen.getByText('conversation.micOff')).toBeTruthy();
  expect(screen.getByLabelText('conversation.inviteQr')).toBeTruthy();
});
