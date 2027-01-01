import { Ionicons } from '@expo/vector-icons';
import type { ComponentProps } from 'react';
import { useTranslation } from 'react-i18next';
import { Text, View } from 'react-native';

import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import {
  selectInRoom,
  selectMicOff,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { makeStyles, spacing, typography, useColors, type Colors } from '@/theme';

export const StatusStrip = () => {
  const { t } = useTranslation();
  const reconnecting = useConversationStore((state) => state.phase === 'reconnecting');
  const inRoom = useConversationStore(selectInRoom);
  const holdToTalk = useConversationPreferences((state) => state.holdToTalk);
  const error = useConversationStore((state) => state.error);
  const micOff = useConversationStore(selectMicOff);
  const reading = useConversationStore((state) => state.reading);
  const refused = useConversationStore((state) => state.microphoneRefused);

  if (reconnecting) {
    return (
      <Strip
        icon="cloud-offline-outline"
        tone="warning"
        title={t('conversation.connectionLost')}
        text={t(
          inRoom || holdToTalk
            ? 'conversation.connectionLostDetail'
            : 'conversation.connectionLostKept',
        )}
      />
    );
  }
  if (error) return <Strip icon="alert-circle" tone="danger" title={t(`errors.${error}`)} alert />;
  if (refused)
    return <Strip icon="mic-off" tone="quiet" title={t('conversation.readingWithoutMicrophone')} />;
  if (micOff && !reading)
    return <Strip icon="mic-off" tone="quiet" title={t('conversation.micOffNotice')} />;
  return null;
};

type Tone = 'warning' | 'danger' | 'quiet';

const TONES: Record<Tone, { icon: keyof Colors & string; background: keyof Colors & string }> = {
  warning: { icon: 'warning', background: 'warningSoft' },
  danger: { icon: 'danger', background: 'dangerSoft' },
  quiet: { icon: 'textSecondary', background: 'surface' },
};

type StripProps = {
  icon: ComponentProps<typeof Ionicons>['name'];
  tone: Tone;
  title: string;
  text?: string;
  alert?: boolean;
};

const Strip = ({ icon, tone, title, text, alert = false }: StripProps) => {
  const styles = useStyles();
  const colors = useColors();
  const { icon: iconColor, background } = TONES[tone];
  return (
    <View
      style={[styles.strip, { backgroundColor: colors[background] as string }]}
      accessibilityRole={alert ? 'alert' : undefined}
    >
      <Ionicons name={icon} size={18} color={colors[iconColor] as string} />
      <View style={styles.texts}>
        <Text style={styles.title}>{title}</Text>
        {!!text && <Text style={styles.text}>{text}</Text>}
      </View>
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  strip: {
    flexDirection: 'row',
    gap: spacing.sm,
    paddingVertical: spacing.sm,
    paddingHorizontal: spacing.lg,
  },
  texts: { flex: 1, minWidth: 0 },
  title: { ...typography.label, color: colors.text },
  text: { ...typography.caption, color: colors.textSecondary },
}));
