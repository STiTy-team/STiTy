import { router, useLocalSearchParams } from 'expo-router';
import { useTranslation } from 'react-i18next';
import { ScrollView, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { PrimaryButton } from '@/components/button';
import { IconButton } from '@/components/icon-button';
import { ScreenHeader } from '@/components/screen-header';
import { LoadingView, StateView } from '@/components/state-view';
import { isRoomCode, normalizeRoomCode } from '@/domain/rooms';
import { LanguageChoice } from '@/features/conversation/components/language-choice';
import { useJoinRoom } from '@/features/conversation/hooks/use-join-room';
import { useServerLink } from '@/features/settings/hooks/use-server-link';
import { makeStyles, spacing, typography } from '@/theme';

const MAX_WIDTH = 480;

/**
 * Opened by an invite link: /join?room=…, or stity://join?room=… in the app. A link can come from
 * anyone, so it joins only on a tap, and only "Speak too" turns the microphone on.
 */
export const JoinLinkScreen = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const { room, server } = useLocalSearchParams<{ room?: string; server?: string }>();
  const { pending, target } = useServerLink(server);
  const { checking, error, join } = useJoinRoom({ replace: true });
  const code = normalizeRoomCode(room ?? '');
  const goHome = () => router.replace('/');

  if (pending) return <LoadingView label={target ?? ''} />;
  if (!isRoomCode(code)) {
    return (
      <StateView
        icon="alert-circle-outline"
        title={t('errors.roomNotFound')}
        action={{ label: t('common.ok'), onPress: goHome }}
      />
    );
  }

  return (
    <SafeAreaView style={styles.screen}>
      <ScreenHeader
        title={t('conversation.room', { code })}
        left={<IconButton icon="close" label={t('common.cancel')} onPress={goHome} />}
      />
      <ScrollView contentContainerStyle={styles.content} showsVerticalScrollIndicator={false}>
        <Text style={styles.question} accessibilityRole="header">
          {t('home.readQuestion')}
        </Text>
        <LanguageChoice label={t('home.readQuestion')} />
      </ScrollView>
      <View style={styles.footer}>
        {error && (
          <Text style={styles.error} accessibilityLiveRegion="polite">
            {t(`errors.${error}`)}
          </Text>
        )}
        <PrimaryButton
          label={t('home.justRead')}
          icon="reader-outline"
          loading={checking === 'reading'}
          disabled={checking !== null}
          onPress={() => void join(code, { reading: true })}
        />
        <Text style={styles.hint}>{t('home.justReadHint')}</Text>
        <PrimaryButton
          label={t('home.speakToo')}
          icon="mic-outline"
          variant="secondary"
          loading={checking === 'speaking'}
          disabled={checking !== null}
          onPress={() => void join(code)}
        />
        <Text style={styles.hint}>{t('home.speakTooHint')}</Text>
      </View>
    </SafeAreaView>
  );
};

const useStyles = makeStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  content: {
    flexGrow: 1,
    justifyContent: 'center',
    gap: spacing.xl,
    width: '100%',
    maxWidth: MAX_WIDTH,
    alignSelf: 'center',
    paddingHorizontal: spacing.xl,
    paddingVertical: spacing.lg,
  },
  question: { ...typography.readerWide, color: colors.text },
  hint: {
    ...typography.caption,
    color: colors.textSecondary,
    textAlign: 'center',
    marginBottom: spacing.sm,
  },
  footer: {
    gap: spacing.sm,
    width: '100%',
    maxWidth: MAX_WIDTH,
    alignSelf: 'center',
    paddingHorizontal: spacing.xl,
    paddingVertical: spacing.lg,
  },
  error: { ...typography.small, color: colors.danger },
}));
