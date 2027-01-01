import type { ComponentProps } from 'react';
import { useTranslation } from 'react-i18next';
import Animated, { FadeIn } from 'react-native-reanimated';

import { Notice } from '@/components/notice';
import type { AudioHint } from '@/features/conversation/model/audio-hint';
import {
  selectMicOff,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';

const ICONS: Record<Exclude<AudioHint, ''>, ComponentProps<typeof Notice>['icon']> = {
  move_closer: 'mic-outline',
  audio_clipping: 'warning-outline',
  mic_silent: 'mic-off-outline',
};

/** How to be heard better. */
export const AudioHintNotice = () => {
  const { t } = useTranslation();
  const hint = useConversationStore((state) => state.audioHint);
  const micOff = useConversationStore(selectMicOff);

  if (!hint || micOff) return null;
  return (
    <Animated.View key={hint} entering={FadeIn} pointerEvents="none">
      <Notice icon={ICONS[hint]} text={t(`conversation.audioHints.${hint}`)} warn />
    </Animated.View>
  );
};
