import { act, render } from '@testing-library/react-native';
import { AccessibilityInfo } from 'react-native';

import { conversationActions } from '@/features/conversation/model/conversation-store';
import { usePreferencesStore } from '@/stores/preferences-store';

import { TalkAnnouncer } from './talk-announcer';

it('reads each finished line once in the reader’s language, and the connection', async () => {
  const announce = jest.spyOn(AccessibilityInfo, 'announceForAccessibility').mockReturnValue();
  const heard = () => announce.mock.calls.map(([text]) => text);
  usePreferencesStore.setState({ languages: ['en', 'ko'], myLanguage: 'en' });
  conversationActions.reset();
  conversationActions.setPhase('recording');
  await render(<TalkAnnouncer />);

  await act(() => void conversationActions.commit('ko', '하나', 'One'));
  await act(() => void conversationActions.commit('en', 'Two', '둘'));
  expect(heard()).toEqual(['One', 'Two']);

  await act(() => conversationActions.setPhase('reconnecting'));
  await act(() => conversationActions.setPhase('recording'));
  expect(heard().slice(2)).toEqual([
    'conversation.connectionLost',
    'conversation.connectionRestored',
  ]);
});
