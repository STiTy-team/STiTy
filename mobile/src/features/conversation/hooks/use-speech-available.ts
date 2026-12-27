import { features, hasOwnVoice } from '@/config/features';
import {
  selectInRoom,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';

/** Whether translations can be read aloud here, so whether the sound controls do anything. */
export const useSpeechAvailable = (): boolean => {
  const inRoom = useConversationStore(selectInRoom);
  const serverSpeech = useConversationStore((state) => state.serverSpeech);
  return features.speech && !inRoom && (hasOwnVoice || serverSpeech);
};
