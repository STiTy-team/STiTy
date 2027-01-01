import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';
import { router, usePreventRemove } from 'expo-router';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { goBack } from '@/components/go-back';
import { IconButton } from '@/components/icon-button';
import { ScreenHeader } from '@/components/screen-header';
import { AudioHintNotice } from '@/features/conversation/components/audio-hint-notice';
import { FaceToFaceFeed } from '@/features/conversation/components/face-to-face-feed';
import { InviteSheet } from '@/features/conversation/components/invite-sheet';
import { LanguageSuggestion } from '@/features/conversation/components/language-suggestion';
import { LargeFeed } from '@/features/conversation/components/large-feed';
import { SessionControls } from '@/features/conversation/components/session-controls';
import { SessionPanel } from '@/features/conversation/components/session-panel';
import { SessionStatusLine } from '@/features/conversation/components/session-status';
import { StatusStrip } from '@/features/conversation/components/status-strip';
import { TalkAnnouncer } from '@/features/conversation/components/talk-announcer';
import { TranscriptFeed } from '@/features/conversation/components/transcript-feed';
import { getConversationController } from '@/features/conversation/conversation-runtime';
import { useEndConversation } from '@/features/conversation/hooks/use-end-conversation';
import { useWideScreen } from '@/features/conversation/hooks/use-line-layout';
import { languageName } from '@/features/conversation/language-name';
import { isInConversation } from '@/features/conversation/model/conversation-machine';
import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import {
  selectCanInvite,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { useScreenOpened } from '@/features/conversation/model/screen-opened';
import { usePreferencesStore } from '@/stores/preferences-store';
import { makeStyles, spacing } from '@/theme';

const KEEP_AWAKE_TAG = 'conversation';
const HEADER_RIGHT_WIDTH = 132;
const OPENING_OVERLAP_MS = 100;

/** A demo has nothing to lose, so only a real conversation asks before closing. */
const hasConversation = () => {
  const { phase, entries, demo } = useConversationStore.getState();
  return !demo && (isInConversation(phase) || entries.length > 0);
};

/** The live screen: one layout, shaped by the add-ons switched on in conversation settings. */
export const ConversationScreen = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const endConversation = useEndConversation();
  const controller = getConversationController();

  const demo = useConversationStore((state) => state.demo);
  const languages = usePreferencesStore((state) => state.languages);
  const largeText = useConversationPreferences((state) => state.largeText);
  const screenLayout = useConversationPreferences((state) => state.screenLayout);
  const holdToTalk = useConversationPreferences((state) => state.holdToTalk);
  const canInvite = useConversationStore(selectCanInvite);
  const panel = useWideScreen() && !demo;
  const [inviting, setInviting] = useState(false);

  // Start normally opens this screen with the session already starting; a direct visit starts it.
  useEffect(() => {
    if (useConversationStore.getState().phase === 'idle') void controller.start();
    return () => {
      controller.end();
    };
  }, [controller]);

  useEffect(() => {
    const timer = setTimeout(() => useScreenOpened.setState({ opened: true }), OPENING_OVERLAP_MS);
    return () => {
      clearTimeout(timer);
      useScreenOpened.setState({ opened: false });
    };
  }, []);

  useEffect(() => {
    void activateKeepAwakeAsync(KEEP_AWAKE_TAG);
    return () => void deactivateKeepAwake(KEEP_AWAKE_TAG);
  }, []);

  // Leaving by the back button or gesture would silently drop the conversation, so ask first.
  // A demo, or a conversation already ended in conversation settings, leaves without asking.
  const [leaving, setLeaving] = useState(false);
  usePreventRemove(!leaving, ({ repeat }) => {
    const leave = () => {
      setLeaving(true);
      repeat();
    };
    if (hasConversation()) endConversation(leave);
    else leave();
  });

  // The demo is the app's introduction, so it always plays in the plain layout.
  const large = !demo && largeText;
  const layout = demo ? 'reader' : screenLayout;
  const table = layout === 'table';
  const hold = !demo && holdToTalk;
  const title = languages.map((code) => languageName(t, code)).join(', ');

  return (
    <SafeAreaView style={styles.screen} edges={['top', 'left', 'right']}>
      <ScreenHeader
        title={title}
        subtitle={<SessionStatusLine />}
        rightWidth={HEADER_RIGHT_WIDTH}
        left={<IconButton icon="chevron-back" label={t('common.back')} onPress={goBack} />}
        right={
          <View style={styles.actions}>
            <IconButton
              icon="tv-outline"
              label={t('present.start')}
              onPress={() => router.push('/present')}
            />
            {canInvite && !panel && (
              <IconButton
                icon="person-add-outline"
                label={t('conversation.invite')}
                onPress={() => {
                  controller.invite();
                  setInviting(true);
                }}
              />
            )}
            <IconButton
              icon="options-outline"
              label={t('conversation.settings')}
              onPress={() => router.push('/conversation-settings')}
            />
          </View>
        }
      />
      <StatusStrip />
      <View style={styles.body}>
        <View style={styles.feed}>
          <View style={styles.feed}>
            {layout === 'faceToFace' ? (
              <FaceToFaceFeed large={large} />
            ) : large ? (
              <LargeFeed table={table} />
            ) : (
              <TranscriptFeed table={table} />
            )}
            <View style={styles.notices} pointerEvents="box-none">
              <AudioHintNotice />
              <LanguageSuggestion />
            </View>
          </View>
          <SessionControls holdToTalk={hold} />
        </View>
        {panel && <SessionPanel />}
      </View>
      <TalkAnnouncer />
      <InviteSheet visible={inviting} onClose={() => setInviting(false)} />
    </SafeAreaView>
  );
};

const useStyles = makeStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  actions: { flexDirection: 'row' },
  body: { flex: 1, flexDirection: 'row' },
  feed: { flex: 1, minWidth: 0 },
  notices: {
    position: 'absolute',
    top: spacing.xs,
    left: spacing.lg,
    right: spacing.lg,
    gap: spacing.sm,
  },
}));
