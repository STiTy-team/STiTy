import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import { Pressable, Text } from 'react-native';

import { ListBadge, ListRow, ListSection } from '@/components/list';
import { SUPPORTED_LANGUAGES } from '@/domain/languages';
import { languageName } from '@/features/conversation/language-name';
import { useConversationStore } from '@/features/conversation/model/conversation-store';
import { canRemoveLanguage, usePreferencesStore } from '@/stores/preferences-store';
import { makeStyles, typography, useColors } from '@/theme';

/** Tapping a language of the conversation makes it mine. Two always stay. */
export const LanguageList = ({ titled = true }: { titled?: boolean }) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const colors = useColors();
  const languages = usePreferencesStore((state) => state.languages);
  const myLanguage = usePreferencesStore((state) => state.myLanguage);
  const applying = useConversationStore((state) => state.applyingLanguages);
  const { setMyLanguage, addLanguage, removeLanguage } = usePreferencesStore.getState();
  const addable = SUPPORTED_LANGUAGES.filter((code) => !languages.includes(code));

  return (
    <ListSection
      title={titled ? t('home.languagesTitle') : undefined}
      footer={applying ? t('conversation.applying') : t('home.languagesHint')}
    >
      {languages.map((code) => {
        const mine = code === myLanguage;
        const name = languageName(t, code);
        return (
          <ListRow
            key={code}
            title={name}
            onPress={() => setMyLanguage(code)}
            accessibilityState={{ selected: mine }}
          >
            {mine && <ListBadge>{t('home.myLanguage')}</ListBadge>}
            {canRemoveLanguage({ languages, myLanguage }, code) && (
              <Pressable
                onPress={() => removeLanguage(code)}
                hitSlop={10}
                accessibilityRole="button"
                accessibilityLabel={t('home.removeLanguage', { language: name })}
              >
                <Ionicons name="remove-circle-outline" size={22} color={colors.textTertiary} />
              </Pressable>
            )}
          </ListRow>
        );
      })}
      {addable.map((code) => {
        const name = languageName(t, code);
        return (
          <ListRow
            key={code}
            title={name}
            onPress={() => addLanguage(code)}
            accessibilityLabel={t('home.addLanguage', { language: name })}
          >
            <Text style={styles.add}>{t('home.add')}</Text>
          </ListRow>
        );
      })}
    </ListSection>
  );
};

const useStyles = makeStyles((colors) => ({
  add: { ...typography.label, color: colors.accent },
}));
