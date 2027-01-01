import { Ionicons } from '@expo/vector-icons';
import type { TFunction } from 'i18next';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Text, View } from 'react-native';

import { PrimaryButton } from '@/components/button';
import { getConversationController } from '@/features/conversation/conversation-runtime';
import { useLiveSpace } from '@/features/conversation/hooks/use-live-space';
import { useConversationStore } from '@/features/conversation/model/conversation-store';
import { makeStyles, spacing, typography, useColors } from '@/theme';

import { LevelBars } from './level-bars';

const SLOW_SERVER_MS = 5_000;

type Props = {
  hasLine?: boolean;
  t?: TFunction;
};

export const LiveSpace = ({ hasLine = false, t: readerT }: Props) => {
  const { t: appT } = useTranslation();
  const t = readerT ?? appT;
  const styles = useStyles();
  const space = useLiveSpace();

  if (space === 'hearing') {
    return (
      <View style={[styles.row, hasLine && styles.underLine]}>
        <LevelBars />
        <Text style={hasLine ? styles.small : styles.hint}>{t('conversation.hearing')}</Text>
      </View>
    );
  }
  if (hasLine || space === 'empty') return null;
  if (space === 'connecting' || space === 'startingMicrophone') return <ConnectingSteps t={t} />;
  if (space === 'ready') {
    return (
      <View>
        <Text style={styles.title}>{t('conversation.emptyTitle')}</Text>
        <Text style={styles.hint}>{t('conversation.emptyHint')}</Text>
      </View>
    );
  }
  if (space === 'failed') {
    return (
      <View style={styles.button}>
        <PrimaryButton
          label={t('conversation.retry')}
          icon="refresh"
          onPress={() => void getConversationController().start()}
        />
      </View>
    );
  }
  return <Text style={styles.title}>{t(`conversation.${space}`)}</Text>;
};

const ConnectingSteps = ({ t }: { t: TFunction }) => {
  const styles = useStyles();
  const { server, microphone } = useConversationStore((state) => state.readiness);
  const reading = useConversationStore((state) => state.reading);
  const [tries, setTries] = useState(0);
  const [slowTry, setSlowTry] = useState(-1);
  const slow = slowTry === tries;

  useEffect(() => {
    if (server) return;
    const timer = setTimeout(() => setSlowTry(tries), SLOW_SERVER_MS);
    return () => clearTimeout(timer);
  }, [server, tries]);

  return (
    <View style={styles.steps} accessibilityState={{ busy: true }}>
      <Step
        state={server ? 'done' : 'now'}
        label={t(server ? 'conversation.serverConnected' : 'conversation.connectingServer')}
      />
      {reading ? (
        <Step state={server ? 'now' : 'next'} label={t('conversation.startReading')} />
      ) : (
        <>
          <Step
            state={microphone ? 'done' : 'now'}
            label={t(microphone ? 'conversation.microphoneOn' : 'conversation.startingMicrophone')}
          />
          <Step state="next" label={t('conversation.startListening')} />
        </>
      )}
      {slow && !server && (
        <View style={styles.slow}>
          <Text style={styles.hint} accessibilityLiveRegion="polite">
            {t('conversation.serverSlow')}
          </Text>
          <PrimaryButton
            variant="secondary"
            label={t('conversation.retry')}
            onPress={() => {
              setTries((count) => count + 1);
              getConversationController().tryAgain();
            }}
          />
        </View>
      )}
    </View>
  );
};

const STEP_ICONS = {
  done: 'checkmark-circle',
  now: 'ellipse',
  next: 'ellipse-outline',
} as const;

const Step = ({ state, label }: { state: keyof typeof STEP_ICONS; label: string }) => {
  const styles = useStyles();
  const colors = useColors();
  return (
    <View style={styles.row}>
      <Ionicons
        name={STEP_ICONS[state]}
        size={16}
        color={state === 'next' ? colors.textTertiary : colors.accent}
      />
      <Text style={[styles.step, state === 'now' && styles.stepNow]}>{label}</Text>
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  row: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm },
  underLine: { position: 'absolute', bottom: 0, left: 0 },
  small: { ...typography.small, color: colors.textTertiary },
  title: { ...typography.title, color: colors.text },
  hint: { ...typography.body, color: colors.textTertiary, flexShrink: 1 },
  steps: { gap: spacing.sm },
  step: { ...typography.body, color: colors.textTertiary },
  stepNow: { ...typography.bodyStrong, color: colors.text },
  button: { alignItems: 'flex-start' },
  slow: { gap: spacing.md, marginTop: spacing.sm, alignItems: 'flex-start' },
}));
