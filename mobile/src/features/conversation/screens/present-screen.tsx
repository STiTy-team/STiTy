import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';
import { StatusBar } from 'expo-status-bar';
import { Fragment, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Pressable,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
  type TextStyle,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { goBack } from '@/components/go-back';
import { Logo } from '@/components/logo';
import { QrCode } from '@/components/qr-code';
import { SessionControls } from '@/features/conversation/components/session-controls';
import { TableCells } from '@/features/conversation/components/table-cells';
import { TalkList } from '@/features/conversation/components/talk-list';
import { useLiveSpace } from '@/features/conversation/hooks/use-live-space';
import {
  useLanguageSettings,
  useReaderTranslation,
} from '@/features/conversation/hooks/use-table-settings';
import { languageName } from '@/features/conversation/language-name';
import {
  selectCanInvite,
  setPresenting,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { buildFeed, type FeedItem } from '@/features/conversation/model/feed';
import type { LiveSpaceState } from '@/features/conversation/model/live-space';
import { presentSizes } from '@/features/conversation/model/present-sizes';
import {
  entryTableLine,
  partialTableLine,
  tableLanguages,
} from '@/features/conversation/model/table-line';
import { roomLink } from '@/features/conversation/room-link';
import { screenOrientation } from '@/services/screen-orientation';
import { fonts, spacing } from '@/theme';
import { themes } from '@/theme/colors';

const KEEP_AWAKE_TAG = 'present';
const CONTROLS_VISIBLE_MS = 4_000;

/** Projectors wash out light backgrounds, so this screen is dark in either theme. */
const colors = themes.dark;

/**
 * The conversation for a room: landscape, made to be mirrored to a big screen. Every line is in two
 * fixed columns, one per language, both live. The QR code is large before the talk and small in the
 * header during it; a tap shows or hides the controls.
 */
export const PresentScreen = () => {
  const { t } = useTranslation();
  const { width, height } = useWindowDimensions();
  const insets = useSafeAreaInsets();
  const entries = useConversationStore((state) => state.entries);
  const closingLines = useConversationStore((state) => state.closingLines);
  const partial = useConversationStore((state) => state.partial);
  const settings = useLanguageSettings();
  const phase = useConversationStore((state) => state.phase);
  const error = useConversationStore((state) => state.error);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const recording = phase === 'recording';
  const [wasRecording, setWasRecording] = useState(recording);
  const [controlsShown, setControlsShown] = useState(!recording);

  useEffect(() => {
    setPresenting(true);
    void screenOrientation.landscape();
    void activateKeepAwakeAsync(KEEP_AWAKE_TAG);
    return () => {
      setPresenting(false);
      void screenOrientation.portrait();
      void deactivateKeepAwake(KEEP_AWAKE_TAG);
    };
  }, []);

  useEffect(
    () => () => {
      if (hideTimer.current) clearTimeout(hideTimer.current);
    },
    [],
  );

  // Stopped, connecting or failed, the controls come up so the room sees why.
  if (recording !== wasRecording) {
    setWasRecording(recording);
    if (!recording) setControlsShown(true);
  }
  useEffect(() => {
    if (!recording && hideTimer.current) clearTimeout(hideTimer.current);
  }, [recording]);

  const showControls = () => {
    if (hideTimer.current) clearTimeout(hideTimer.current);
    setControlsShown(true);
    if (recording) {
      hideTimer.current = setTimeout(() => setControlsShown(false), CONTROLS_VISIBLE_MS);
    }
  };

  const hideControls = () => {
    if (hideTimer.current) clearTimeout(hideTimer.current);
    setControlsShown(false);
  };

  const sizes = presentSizes(width, height);
  const lines = useMemo(
    () => buildFeed(entries, [], partial ? [...closingLines, partial] : []),
    [entries, closingLines, partial],
  );
  const started = lines.length > 0;
  const newest = lines.at(-1);
  const problem =
    phase === 'reconnecting' ? t('conversation.connectionLost') : error && t(`errors.${error}`);

  const renderLine = (item: FeedItem, soft: boolean) => {
    if (item.kind === 'event') return <Fragment />;
    const live = item.kind === 'live';
    const unclear = !live && item.entry.unclear;
    return (
      <View style={{ paddingBottom: sizes.gap }}>
        <TableCells
          line={live ? partialTableLine(item.line, settings) : entryTableLine(item.entry, settings)}
          columns
          live={live}
          unclear={unclear}
          size={{ ...sizes.text, color: soft ? colors.textSecondary : colors.text }}
          scheme="dark"
        />
        {unclear && <Text style={[styles.unclear, sizes.small]}>{t('conversation.unclear')}</Text>}
      </View>
    );
  };

  return (
    <Pressable
      style={[styles.screen, { paddingLeft: insets.left, paddingRight: insets.right }]}
      onPress={controlsShown ? hideControls : showControls}
      accessibilityLabel={t('present.showControls')}
    >
      <StatusBar hidden style="light" />
      <View style={[styles.header, { paddingTop: Math.max(insets.top, spacing.lg) }]}>
        <Logo scheme="dark" />
        {!!problem && (
          <Text style={styles.problem} accessibilityRole="alert" numberOfLines={2}>
            {problem}
          </Text>
        )}
        <View style={styles.status}>
          {started && <Invitation size={sizes.smallQr} beside />}
          <View
            style={[
              styles.dot,
              { backgroundColor: recording ? colors.recording : colors.textTertiary },
            ]}
          />
        </View>
      </View>

      {started ? (
        <>
          <View style={styles.headings}>
            {tableLanguages(settings).map((language) => (
              <ColumnHeading key={language} language={language} size={sizes.small} />
            ))}
          </View>
          <View style={styles.stage}>
            <TalkList
              history={lines.slice(0, -1)}
              renderItem={(item) => renderLine(item, true)}
              liveHeight={sizes.liveHeight}
              lineCount={entries.length}
              fullWidth
            >
              {newest && <Fragment key={newest.key}>{renderLine(newest, false)}</Fragment>}
            </TalkList>
          </View>
        </>
      ) : (
        <BeforeTalk sizes={sizes} />
      )}

      {controlsShown && (
        <Pressable
          style={[styles.controls, { bottom: Math.max(insets.bottom, spacing.lg) }]}
          onPress={showControls}
          accessible={false}
        >
          <SessionControls present={{ scheme: 'dark', onExit: goBack }} onInteract={showControls} />
        </Pressable>
      )}
    </Pressable>
  );
};

const SPACE_TEXT = {
  empty: null,
  failed: null,
  connecting: 'conversation.connecting',
  startingMicrophone: 'conversation.startingMicrophone',
  ready: 'conversation.emptyTitle',
  readyToRead: 'conversation.readyToRead',
  hearing: 'conversation.hearing',
  holdPrompt: 'conversation.emptyTitle',
  talking: 'conversation.hearing',
  paused: 'conversation.paused',
} as const satisfies Record<LiveSpaceState, string | null>;

const BeforeTalk = ({ sizes }: { sizes: ReturnType<typeof presentSizes> }) => {
  const { t } = useTranslation();
  const space = useLiveSpace();
  const text = SPACE_TEXT[space];
  return (
    <View style={styles.before}>
      <Invitation size={sizes.largeQr} />
      {text && <Text style={[styles.prompt, sizes.text]}>{t(text)}</Text>}
    </View>
  );
};

const Invitation = ({ size, beside = false }: { size: number; beside?: boolean }) => {
  const { t } = useTranslation();
  const canInvite = useConversationStore(selectCanInvite);
  const code = useConversationStore((state) => state.room?.code);
  if (!canInvite || !code) return null;
  return (
    <View style={beside ? styles.invitationBeside : styles.invitation}>
      <QrCode value={roomLink(code)} size={size} label={t('conversation.inviteQr')} />
      <View style={!beside && styles.centered}>
        {!beside && <Text style={styles.scan}>{t('present.scanToRead')}</Text>}
        <Text style={[styles.code, beside && styles.codeBeside]}>{code}</Text>
      </View>
    </View>
  );
};

const ColumnHeading = ({ language, size }: { language: string; size: TextStyle }) => {
  const t = useReaderTranslation(language);
  return (
    <Text style={[styles.heading, size]} accessibilityRole="header">
      {languageName(t, language)}
    </Text>
  );
};

const MARGIN = spacing.xxl * 2;

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.lg,
    paddingHorizontal: MARGIN,
    paddingBottom: spacing.md,
  },
  status: { flexDirection: 'row', alignItems: 'center', gap: spacing.lg },
  dot: { width: 12, height: 12, borderRadius: 6 },
  problem: {
    flex: 1,
    fontFamily: fonts.semibold,
    fontSize: 18,
    lineHeight: 26,
    color: colors.warning,
    textAlign: 'center',
  },
  headings: {
    flexDirection: 'row',
    gap: spacing.xxl,
    marginHorizontal: MARGIN,
    paddingBottom: spacing.sm,
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
  },
  heading: {
    flex: 1,
    fontFamily: fonts.semibold,
    color: colors.textTertiary,
  },
  stage: { flex: 1, paddingHorizontal: MARGIN },
  unclear: { fontFamily: fonts.medium, color: colors.warning },
  before: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.xxl,
    padding: spacing.lg,
  },
  prompt: { color: colors.textSecondary, textAlign: 'center' },
  invitation: { alignItems: 'center', gap: spacing.lg },
  invitationBeside: { flexDirection: 'row', alignItems: 'center', gap: spacing.md },
  centered: { alignItems: 'center', gap: spacing.xs },
  scan: {
    fontFamily: fonts.semibold,
    fontSize: 22,
    lineHeight: 30,
    color: colors.text,
    textAlign: 'center',
  },
  code: {
    fontFamily: fonts.bold,
    fontSize: 28,
    lineHeight: 36,
    letterSpacing: 6,
    color: colors.text,
  },
  codeBeside: { fontSize: 18, lineHeight: 24, letterSpacing: 3 },
  controls: { position: 'absolute', alignSelf: 'center' },
});
