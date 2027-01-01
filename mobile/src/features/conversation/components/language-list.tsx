import { Ionicons } from '@expo/vector-icons';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Pressable, Text } from 'react-native';

import { ListBadge, ListRow, ListSection } from '@/components/list';
import { hasVoice } from '@/config/features';
import { SUPPORTED_LANGUAGES, type LanguageCode } from '@/domain/languages';
import { useLanguageChangeWait } from '@/features/conversation/hooks/use-language-change-wait';
import { languageName } from '@/features/conversation/language-name';
import {
  selectChoosesLanguages,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import {
  addLanguage,
  readInLanguage,
  removeLanguage,
} from '@/features/conversation/model/language-changes';
import { canRemoveLanguage, usePreferencesStore } from '@/stores/preferences-store';
import { makeStyles, typography, useColors } from '@/theme';

/**
 * Tapping a language of the conversation makes it mine. Two always stay. A guest in someone
 * else's room only chooses what they read.
 */
export const LanguageList = ({ titled = true }: { titled?: boolean }) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const colors = useColors();
  const languages = usePreferencesStore((state) => state.languages);
  const myLanguage = usePreferencesStore((state) => state.myLanguage);
  const applying = useConversationStore((state) => state.applyingLanguages);
  const chooses = useConversationStore(selectChoosesLanguages);
  const waiting = useLanguageChangeWait();
  const [choosing, setChoosing] = useState(false);
  const others = SUPPORTED_LANGUAGES.filter((code) => !languages.includes(code));
  const textOnly = (code: LanguageCode) => (hasVoice(code) ? undefined : t('home.textOnly'));

  const footer = () => {
    if (applying) return t('conversation.applying');
    if (waiting) return t('home.languagesWait');
    return t(chooses ? 'home.languagesHint' : 'home.languagesHintGuest');
  };

  return (
    <ListSection title={titled ? t('home.languagesTitle') : undefined} footer={footer()}>
      {languages.map((code) => {
        const mine = code === myLanguage;
        const name = languageName(t, code);
        return (
          <ListRow
            key={code}
            title={name}
            subtitle={textOnly(code)}
            onPress={() => readInLanguage(code)}
            accessibilityState={{ selected: mine }}
          >
            {mine && <ListBadge>{t('home.myLanguage')}</ListBadge>}
            {chooses && canRemoveLanguage({ languages, myLanguage }, code) && (
              <Pressable
                onPress={() => removeLanguage(code)}
                hitSlop={10}
                accessibilityRole="button"
                accessibilityState={{ disabled: waiting }}
                accessibilityLabel={t('home.removeLanguage', { language: name })}
              >
                <Ionicons
                  name="remove-circle-outline"
                  size={22}
                  color={waiting ? colors.border : colors.textTertiary}
                />
              </Pressable>
            )}
          </ListRow>
        );
      })}
      <ListRow
        title={t(chooses ? 'home.addALanguage' : 'home.readAnotherLanguage')}
        tone="action"
        onPress={() => setChoosing(!choosing)}
        accessibilityState={{ expanded: choosing }}
      >
        <Ionicons name={choosing ? 'chevron-up' : 'chevron-down'} size={18} color={colors.accent} />
      </ListRow>
      {choosing &&
        others.map((code) => {
          const name = languageName(t, code);
          return (
            <ListRow
              key={code}
              title={name}
              subtitle={textOnly(code)}
              tone={waiting ? 'disabled' : 'default'}
              onPress={() => {
                setChoosing(false);
                if (chooses) addLanguage(code);
                else readInLanguage(code);
              }}
              accessibilityState={{ disabled: waiting }}
              accessibilityLabel={chooses ? t('home.addLanguage', { language: name }) : undefined}
            >
              <Text style={[styles.add, waiting && styles.waiting]}>
                {t(chooses ? 'home.add' : 'home.read')}
              </Text>
            </ListRow>
          );
        })}
    </ListSection>
  );
};

const useStyles = makeStyles((colors) => ({
  add: { ...typography.label, color: colors.accent },
  waiting: { color: colors.textTertiary },
}));
