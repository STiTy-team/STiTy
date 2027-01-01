import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import {
  selectMicOff,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { liveSpaceState, type LiveSpaceState } from '@/features/conversation/model/live-space';

export const useLiveSpace = (): LiveSpaceState => {
  const holdToTalk = useConversationPreferences((state) => state.holdToTalk);
  return useConversationStore((state) =>
    liveSpaceState({ ...state, micOff: selectMicOff(state), holdToTalk }),
  );
};
