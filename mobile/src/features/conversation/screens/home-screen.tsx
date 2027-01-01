import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ScrollView, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { PrimaryButton } from '@/components/button';
import { Logo } from '@/components/logo';
import { EndedBanner } from '@/features/conversation/components/ended-banner';
import { JoinRoomSheet } from '@/features/conversation/components/join-room-sheet';
import { LanguageList } from '@/features/conversation/components/language-list';
import { OutputModeControl } from '@/features/conversation/components/output-mode-control';
import { SaveToggle } from '@/features/conversation/components/save-toggle';
import { ServerNotice } from '@/features/conversation/components/server-notice';
import { ServerStatusButton } from '@/features/conversation/components/server-status-button';
import { useSpeechAvailable } from '@/features/conversation/hooks/use-speech-available';
import { openConversation } from '@/features/conversation/conversation-runtime';
import { selectServerFull, useServerStore } from '@/stores/server-store';
import { makeStyles, spacing } from '@/theme';

const MAX_WIDTH = 560;

export const HomeScreen = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const full = useServerStore(selectServerFull);
  const speechAvailable = useSpeechAvailable();
  const [joining, setJoining] = useState(false);

  return (
    <SafeAreaView style={styles.screen} edges={['top', 'left', 'right']}>
      <View style={styles.header}>
        <Logo />
        <View style={styles.actions}>
          <ServerStatusButton />
        </View>
      </View>

      <ScrollView contentContainerStyle={styles.content} showsVerticalScrollIndicator={false}>
        <EndedBanner />
        <ServerNotice />
        <LanguageList />
        {speechAvailable && <OutputModeControl />}
        <SaveToggle />
      </ScrollView>

      <View style={styles.footer}>
        <View style={styles.action}>
          <PrimaryButton
            label={t('home.start')}
            icon="mic"
            disabled={full}
            onPress={() => openConversation()}
          />
        </View>
        <View style={styles.action}>
          <PrimaryButton
            label={t('home.joinRoom')}
            icon="enter-outline"
            variant="secondary"
            onPress={() => setJoining(true)}
          />
        </View>
      </View>
      <JoinRoomSheet visible={joining} onClose={() => setJoining(false)} />
    </SafeAreaView>
  );
};

const useStyles = makeStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    minHeight: 56,
    paddingLeft: spacing.xl,
    paddingRight: spacing.sm,
  },
  actions: { flexDirection: 'row', alignItems: 'center', gap: spacing.xs },
  content: {
    width: '100%',
    maxWidth: MAX_WIDTH,
    alignSelf: 'center',
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.sm,
    paddingBottom: spacing.xxl,
    gap: spacing.xxl,
  },
  action: { flex: 1 },
  footer: {
    width: '100%',
    maxWidth: MAX_WIDTH,
    alignSelf: 'center',
    flexDirection: 'row',
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.md,
    paddingBottom: spacing.md,
  },
}));
