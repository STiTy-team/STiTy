import { memo, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Pressable, Text, View, type TextStyle } from 'react-native';

import { useLineLayout } from '@/features/conversation/hooks/use-line-layout';
import { useRecent } from '@/features/conversation/hooks/use-recent';
import { useLanguageSettings } from '@/features/conversation/hooks/use-table-settings';
import { languageName } from '@/features/conversation/language-name';
import {
  entryTableLine,
  partialTableLine,
  readerLine,
  type ReaderLine,
  type TableCell,
} from '@/features/conversation/model/table-line';
import type { LivePartial, TranscriptEntry } from '@/features/conversation/model/transcript';
import { makeStyles, spacing, typography } from '@/theme';

import { SpeakerMark } from './speaker-mark';
import { SpeakingMark } from './speaking-mark';
import { WaitingDots } from './waiting-dots';
import { Words } from './words';

const ROWS_KEPT = 2;
const HIGHLIGHT_MS = 2_400;

type Marks = { unclear?: boolean; corrected?: string[]; highlight?: boolean };

type ItemProps = {
  entry: TranscriptEntry;
  speakerName?: string;
  sameSpeaker: boolean;
  newest: boolean;
  onNameSpeaker?: (speaker: string) => void;
  /** Long press: pick a term out of what was said. */
  onPinTerm?: (text: string) => void;
};

export const TranscriptItem = memo(function TranscriptItem({
  entry,
  speakerName,
  sameSpeaker,
  newest,
  onNameSpeaker,
  onPinTerm,
}: ItemProps) {
  const { t } = useTranslation();
  const styles = useStyles();
  const settings = useLanguageSettings();
  const layout = useLineLayout();
  const highlight = useRecent(entry.time, HIGHLIGHT_MS);
  const pin = () => onPinTerm?.(entry.text);

  return (
    <Row
      line={entry.lineId ?? entry.id}
      mark={
        !sameSpeaker && (
          <SpeakerMark
            language={entry.language}
            speaker={entry.speaker}
            number={entry.speakerNumber}
            name={speakerName}
            showName={layout.wide}
            mine={entry.mine}
            onNameSpeaker={onNameSpeaker}
          />
        )
      }
    >
      <Pressable
        style={styles.places}
        disabled={!onPinTerm}
        onLongPress={pin}
        accessible
        accessibilityActions={
          onPinTerm ? [{ name: 'longpress', label: t('glossary.add') }] : undefined
        }
        onAccessibilityAction={pin}
      >
        <Places
          line={readerLine(entryTableLine(entry, settings), settings.myLanguage)}
          newest={newest}
          unclear={entry.unclear}
          corrected={entry.corrected}
          highlight={highlight}
        />
      </Pressable>
      <Note language={entry.unexpected ? entry.language : undefined} unclear={entry.unclear} />
    </Row>
  );
});

export const LiveTranscriptItem = ({ line }: { line: LivePartial }) => {
  const settings = useLanguageSettings();
  return (
    <Row line={line.lineId}>
      <Places
        line={readerLine(partialTableLine(line, settings), settings.myLanguage)}
        newest
        live
      />
    </Row>
  );
};

const Row = ({
  line,
  mark,
  children,
}: {
  line?: string;
  mark?: ReactNode;
  children: ReactNode;
}) => {
  const styles = useStyles();
  const { margin, wide } = useLineLayout();
  return (
    <View style={styles.row}>
      <View style={{ width: margin }}>
        {mark}
        <View style={styles.speaking}>
          <SpeakingMark line={line} showLabel={wide} />
        </View>
      </View>
      <View style={styles.texts}>{children}</View>
    </View>
  );
};

const Places = ({
  line: { large, small },
  newest,
  live = false,
  ...marks
}: {
  line: ReaderLine;
  newest: boolean;
  live?: boolean;
} & Marks) => {
  const styles = useStyles();
  const { reader, other } = useLineLayout();
  return (
    <>
      <View style={newest && { minHeight: reader.lineHeight * ROWS_KEPT }}>
        <Place cell={large} style={{ ...styles.large, ...reader }} live={live} large {...marks} />
      </View>
      {small && <Place cell={small} style={{ ...styles.small, ...other }} live={live} {...marks} />}
    </>
  );
};

type PlaceProps = Marks & { cell: TableCell; style: TextStyle; live: boolean; large?: boolean };

const Place = ({ cell, style, live, large = false, corrected, ...marks }: PlaceProps) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const { language, state, text, draft } = cell;
  if (state === 'folded') return null;
  if (state === 'missing') {
    return (
      <Text style={[style, styles.standIn]}>
        {t(large ? 'conversation.noTranslationOriginalBelow' : 'conversation.noTranslation')}
      </Text>
    );
  }
  if (!text && !draft) {
    return live ? (
      <WaitingDots height={style.lineHeight} />
    ) : (
      <Text style={[style, styles.standIn]}>{t('conversation.translating')}</Text>
    );
  }
  return (
    <Words
      language={language}
      text={text}
      draft={draft}
      corrected={state === 'translated' ? corrected : undefined}
      style={style}
      {...marks}
    />
  );
};

const Note = ({ language, unclear }: { language?: string; unclear?: boolean }) => {
  const { t } = useTranslation();
  const styles = useStyles();
  if (!language && !unclear) return null;
  return (
    <Text style={styles.note}>
      {language && languageName(t, language)}
      {language && unclear && ' · '}
      {unclear && <Text style={styles.unclear}>{t('conversation.unclear')}</Text>}
    </Text>
  );
};

const useStyles = makeStyles((colors) => ({
  row: { flexDirection: 'row', paddingHorizontal: spacing.lg, paddingBottom: 22 },
  speaking: { position: 'absolute', top: 32, left: spacing.xs },
  texts: { flex: 1, minWidth: 0, gap: spacing.xs },
  places: { gap: spacing.xs },
  large: { color: colors.text },
  small: { color: colors.textSecondary },
  standIn: {
    fontFamily: typography.body.fontFamily,
    fontSize: typography.body.fontSize,
    color: colors.textTertiary,
  },
  note: { ...typography.small, color: colors.textTertiary },
  unclear: { color: colors.warning },
}));
