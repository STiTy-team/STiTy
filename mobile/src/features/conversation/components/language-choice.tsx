import { Ionicons } from '@expo/vector-icons';
import { Pressable, Text, View } from 'react-native';

import { SUPPORTED_LANGUAGES, type LanguageCode } from '@/domain/languages';
import { UI_LANGUAGE_NAMES } from '@/i18n/device-language';
import { usePreferencesStore } from '@/stores/preferences-store';
import { makeStyles, radius, spacing, typography, useColors } from '@/theme';

const choose = (code: LanguageCode) => {
  const { addLanguage, setMyLanguage } = usePreferencesStore.getState();
  addLanguage(code);
  setMyLanguage(code);
};

export const LanguageChoice = ({ label }: { label: string }) => {
  const styles = useStyles();
  const colors = useColors();
  const myLanguage = usePreferencesStore((state) => state.myLanguage);
  return (
    <View style={styles.choices} accessibilityRole="radiogroup" accessibilityLabel={label}>
      {SUPPORTED_LANGUAGES.map((code) => {
        const chosen = code === myLanguage;
        return (
          <Pressable
            key={code}
            style={[styles.choice, chosen && styles.chosen]}
            onPress={() => choose(code)}
            accessibilityRole="radio"
            accessibilityState={{ checked: chosen }}
            accessibilityLabel={UI_LANGUAGE_NAMES[code]}
          >
            <Text style={[styles.name, chosen && styles.nameChosen]} numberOfLines={1}>
              {UI_LANGUAGE_NAMES[code]}
            </Text>
            {chosen && <Ionicons name="checkmark" size={20} color={colors.accent} />}
          </Pressable>
        );
      })}
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  choices: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  choice: {
    flexGrow: 1,
    flexBasis: 140,
    minWidth: 0,
    minHeight: 56,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    borderRadius: radius.control,
    borderWidth: 2,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  chosen: { borderColor: colors.accent, backgroundColor: colors.accentSoft },
  name: { ...typography.bodyStrong, color: colors.text, flexShrink: 1 },
  nameChosen: { color: colors.accent },
}));
