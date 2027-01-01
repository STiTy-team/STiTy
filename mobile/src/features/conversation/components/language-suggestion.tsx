import { useTranslation } from 'react-i18next';
import { Pressable, Text, View } from 'react-native';
import Animated, { FadeIn } from 'react-native-reanimated';

import { getConversationController } from '@/features/conversation/conversation-runtime';
import { useLanguageChangeWait } from '@/features/conversation/hooks/use-language-change-wait';
import { languageName } from '@/features/conversation/language-name';
import { useConversationStore } from '@/features/conversation/model/conversation-store';
import { addLanguage } from '@/features/conversation/model/language-changes';
import { makeStyles, radius, spacing, typography } from '@/theme';

/** Asks whether to add a language that someone keeps speaking. It is never added by itself. */
export const LanguageSuggestion = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const suggested = useConversationStore((state) => state.suggestedLanguage);
  const waiting = useLanguageChangeWait();

  if (!suggested) return null;
  const language = languageName(t, suggested);
  return (
    <Animated.View
      key={suggested}
      entering={FadeIn}
      style={styles.card}
      accessibilityLiveRegion="polite"
    >
      <View>
        <Text style={styles.title}>{t('conversation.suggestLanguage', { language })}</Text>
        <Text style={styles.hint}>{t('conversation.suggestLanguageHint', { language })}</Text>
      </View>
      <View style={styles.actions}>
        <Pressable
          onPress={() => getConversationController().refuseLanguage()}
          accessibilityRole="button"
          style={({ pressed }) => [styles.button, pressed && styles.pressed]}
        >
          <Text style={styles.no}>{t('conversation.suggestLanguageNo')}</Text>
        </Pressable>
        <Pressable
          onPress={() => addLanguage(suggested)}
          disabled={waiting}
          accessibilityRole="button"
          accessibilityLabel={t('home.addLanguage', { language })}
          accessibilityState={{ disabled: waiting }}
          style={({ pressed }) => [styles.button, styles.add, (pressed || waiting) && styles.faded]}
        >
          <Text style={styles.addText}>{t('home.add')}</Text>
        </Pressable>
      </View>
    </Animated.View>
  );
};

const useStyles = makeStyles((colors) => ({
  card: {
    gap: spacing.sm,
    padding: spacing.md,
    borderRadius: radius.control,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  title: { ...typography.label, color: colors.text },
  hint: { ...typography.caption, color: colors.textSecondary },
  actions: { flexDirection: 'row', justifyContent: 'flex-end', gap: spacing.sm },
  button: {
    minHeight: 44,
    justifyContent: 'center',
    paddingHorizontal: spacing.lg,
    borderRadius: radius.control,
  },
  pressed: { backgroundColor: colors.surfaceStrong },
  add: { backgroundColor: colors.accent },
  faded: { opacity: 0.6 },
  no: { ...typography.label, color: colors.textSecondary },
  addText: { ...typography.label, color: colors.onAccent },
}));
