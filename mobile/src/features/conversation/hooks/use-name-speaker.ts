import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import { showPrompt } from '@/components/dialog';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { MAX_GLOSSARY_TERM_LENGTH } from '@/features/conversation/model/speaker-glossary';
import { speakerLabel } from '@/features/conversation/speaker-label';

/** Asks what to call a speaker; the name applies to all of their lines in this conversation. */
export const useNameSpeaker = () => {
  const { t } = useTranslation();
  return useCallback(
    async (speaker: string) => {
      const { speakerNames, speakerNumbers } = useConversationStore.getState();
      const name = await showPrompt({
        title: t('conversation.nameSpeakerTitle'),
        message: t('conversation.nameSpeakerMessage'),
        value: speakerNames[speaker] ?? '',
        placeholder: speakerLabel(t, speaker, { number: speakerNumbers[speaker] }),
        confirmLabel: t('common.save'),
        cancelLabel: t('common.cancel'),
        maxLength: MAX_GLOSSARY_TERM_LENGTH,
        allowEmpty: true,
      });
      if (name !== null) conversationActions.nameSpeaker(speaker, name);
    },
    [t],
  );
};
