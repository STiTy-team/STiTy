import { Ionicons } from '@expo/vector-icons';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Pressable } from 'react-native';

import { showPrompt } from '@/components/dialog';
import { ListRow, ListSection } from '@/components/list';
import {
  conversationActions,
  selectCanSetContext,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import {
  describeTerm,
  MAX_PINNED_TERMS,
  MAX_TOPIC_LENGTH,
} from '@/features/conversation/model/speaker-glossary';
import { useColors } from '@/theme';

import { AddTermSheet } from './add-term-sheet';

/** The topic and pinned terms the translator works with in this conversation. */
export const GlossarySection = () => {
  const { t } = useTranslation();
  const colors = useColors();
  const canSet = useConversationStore(selectCanSetContext);
  const topic = useConversationStore((state) => state.topic);
  const terms = useConversationStore((state) => state.glossaryTerms);
  const [adding, setAdding] = useState(false);

  if (!canSet) return null;

  const editTopic = async () => {
    const next = await showPrompt({
      title: t('glossary.topic'),
      message: t('glossary.topicMessage'),
      value: topic,
      placeholder: t('glossary.topicPlaceholder'),
      confirmLabel: t('common.save'),
      cancelLabel: t('common.cancel'),
      maxLength: MAX_TOPIC_LENGTH,
      allowEmpty: true,
    });
    if (next !== null) conversationActions.setTopic(next);
  };

  return (
    <>
      <ListSection title={t('glossary.title')} footer={t('glossary.hint')}>
        <ListRow
          title={t('glossary.topic')}
          subtitle={topic || t('glossary.topicEmpty')}
          chevron
          onPress={() => void editTopic()}
        />
        {terms.map((term) => (
          <ListRow key={term} title={describeTerm(term)}>
            <Pressable
              onPress={() => conversationActions.unpinTerm(term)}
              hitSlop={10}
              accessibilityRole="button"
              accessibilityLabel={t('glossary.remove', { term: describeTerm(term) })}
            >
              <Ionicons name="remove-circle-outline" size={22} color={colors.textTertiary} />
            </Pressable>
          </ListRow>
        ))}
        <ListRow
          title={t('glossary.add')}
          icon="add"
          tone={terms.length < MAX_PINNED_TERMS ? 'action' : 'disabled'}
          onPress={() => setAdding(true)}
        />
      </ListSection>
      <AddTermSheet visible={adding} onClose={() => setAdding(false)} />
    </>
  );
};
