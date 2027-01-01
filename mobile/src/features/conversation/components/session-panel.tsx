import { useTranslation } from 'react-i18next';
import { ScrollView, Text, View } from 'react-native';

import { ListRow, ListSection } from '@/components/list';
import { QrCode } from '@/components/qr-code';
import { ToggleSwitch } from '@/components/toggle-switch';
import { useSpeechAvailable } from '@/features/conversation/hooks/use-speech-available';
import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import {
  selectCanInvite,
  selectMicOff,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { roomLink } from '@/features/conversation/room-link';
import { makeStyles, spacing, typography } from '@/theme';

import { LanguageList } from './language-list';
import { OutputModeControl } from './output-mode-control';
import { RoomSection } from './room-section';

export const PANEL_WIDTH = 296;
const QR_SIZE = 176;

export const SessionPanel = () => {
  const styles = useStyles();
  const speechAvailable = useSpeechAvailable();
  return (
    <View style={styles.panel}>
      <ScrollView contentContainerStyle={styles.content}>
        <SoundSource />
        <LanguageList />
        {speechAvailable && <Voice />}
        <RoomSection />
        <Invitation />
      </ScrollView>
    </View>
  );
};

const SoundSource = () => {
  const { t } = useTranslation();
  const capturing = useConversationStore((state) => state.readiness.microphone);
  const reading = useConversationStore((state) => state.reading);
  const micOff = useConversationStore(selectMicOff);
  const paused = useConversationStore((state) => state.phase === 'paused');
  const on = capturing && !micOff && !reading && !paused;
  return (
    <ListSection title={t('panel.soundSource')}>
      <ListRow
        title={t('panel.microphone')}
        subtitle={t(on ? 'conversation.microphoneOn' : 'conversation.micOff')}
      />
    </ListSection>
  );
};

const Voice = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const muted = useConversationPreferences((state) => state.muted);
  return (
    <View style={styles.voice}>
      <ListSection>
        <ListRow title={t('conversationSettings.speak')}>
          <ToggleSwitch
            value={!muted}
            onValueChange={(on) => useConversationPreferences.getState().setMuted(!on)}
            accessibilityLabel={t('conversationSettings.speak')}
          />
        </ListRow>
      </ListSection>
      {!muted && <OutputModeControl />}
    </View>
  );
};

const Invitation = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const canInvite = useConversationStore(selectCanInvite);
  const code = useConversationStore((state) => state.room?.code);
  if (!canInvite || !code) return null;
  return (
    <View style={styles.invitation}>
      <QrCode value={roomLink(code)} size={QR_SIZE} label={t('conversation.inviteQr')} />
      <Text style={styles.code} selectable>
        {code}
      </Text>
      <Text style={styles.hint}>{t('panel.inviteHint')}</Text>
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  panel: {
    width: PANEL_WIDTH,
    borderLeftWidth: 1,
    borderLeftColor: colors.border,
    backgroundColor: colors.background,
  },
  content: { padding: spacing.lg, gap: spacing.xxl },
  voice: { gap: spacing.lg },
  invitation: { alignItems: 'center', gap: spacing.sm },
  code: {
    ...typography.title,
    color: colors.text,
    letterSpacing: 4,
    fontVariant: ['tabular-nums'],
  },
  hint: { ...typography.caption, color: colors.textSecondary, textAlign: 'center' },
}));
