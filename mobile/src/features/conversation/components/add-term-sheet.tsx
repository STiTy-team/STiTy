import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ScrollView, Text, View } from 'react-native';

import { BottomSheet } from '@/components/bottom-sheet';
import { PrimaryButton } from '@/components/button';
import { Chip } from '@/components/chip';
import { TextField } from '@/components/text-field';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import {
  glossaryTerm,
  MAX_GLOSSARY_TERM_LENGTH,
  MAX_PINNED_TERMS,
  wordsOf,
} from '@/features/conversation/model/speaker-glossary';
import { makeStyles, spacing, typography } from '@/theme';

const WORDS_MAX_HEIGHT = 132;

type Props = {
  visible: boolean;
  /** The line the term comes from; its words can be tapped instead of typed. */
  sentence?: string;
  onClose: () => void;
};

const roomBeside = (other: string) =>
  MAX_GLOSSARY_TERM_LENGTH - (other.trim() ? other.trim().length + 1 : 0);

/** Pins a term, with how it should be translated if the user knows. */
export const AddTermSheet = ({ visible, sentence = '', onClose }: Props) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const full = useConversationStore((state) => state.glossaryTerms.length >= MAX_PINNED_TERMS);
  const [source, setSource] = useState('');
  const [translation, setTranslation] = useState('');

  const picked = source.split(/\s+/).filter(Boolean);
  const toggle = (word: string) => {
    const next = picked.includes(word) ? picked.filter((item) => item !== word) : [...picked, word];
    setSource(next.join(' ').slice(0, roomBeside(translation)));
  };
  const close = () => {
    setSource('');
    setTranslation('');
    onClose();
  };
  const submit = () => {
    if (!source.trim() || full) return;
    conversationActions.pinTerm(glossaryTerm(source, translation));
    close();
  };

  return (
    <BottomSheet visible={visible} title={t('glossary.add')} onClose={close}>
      <View style={styles.body}>
        <Text style={styles.hint}>
          {full
            ? t('glossary.full', { max: MAX_PINNED_TERMS })
            : t(sentence ? 'glossary.pickHint' : 'glossary.addHint')}
        </Text>
        {!!sentence && (
          <ScrollView style={styles.words} keyboardShouldPersistTaps="handled">
            <View style={styles.wordList}>
              {wordsOf(sentence).map((word) => (
                <Chip
                  key={word}
                  label={word}
                  multiple
                  selected={picked.includes(word)}
                  onPress={() => toggle(word)}
                />
              ))}
            </View>
          </ScrollView>
        )}
        <TextField
          value={source}
          onChangeText={setSource}
          placeholder={t('glossary.term')}
          autoCorrect={false}
          autoFocus={!sentence}
          maxLength={roomBeside(translation)}
        />
        <TextField
          value={translation}
          onChangeText={setTranslation}
          onSubmitEditing={submit}
          placeholder={t('glossary.translation')}
          autoCorrect={false}
          maxLength={roomBeside(source)}
        />
        <PrimaryButton
          label={t('glossary.addAction')}
          disabled={!source.trim() || full}
          onPress={submit}
        />
      </View>
    </BottomSheet>
  );
};

const useStyles = makeStyles((colors) => ({
  body: { gap: spacing.md },
  hint: { ...typography.small, color: colors.textSecondary },
  words: { maxHeight: WORDS_MAX_HEIGHT, flexGrow: 0 },
  wordList: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
}));
