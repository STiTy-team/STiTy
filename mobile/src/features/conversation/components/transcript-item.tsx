import { memo, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Pressable, Text, View, type TextStyle } from 'react-native';

import { useLineLayout } from '@/features/conversation/hooks/use-line-layout';
import { useLanguageSettings } from '@/features/conversation/hooks/use-table-settings';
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
import { WaitingDots } from './waiting-dots';
import { Words } from './words';

const ROWS_KEPT = 2;

type ItemProps = {
  entry: TranscriptEntry;
  speakerName?: string;
  sameSpeaker: boolean;
  /** The line is in the live space, which keeps its height until the next line begins. */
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
  const pin = () => onPinTerm?.(entry.text);

  return (
    <Row
      mark={
        !sameSpeaker && (
          <SpeakerMark
            language={entry.language}
            speaker={entry.speaker}
            number={entry.speakerNumber}
            name={speakerName}
            showName={layout.wide}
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
        />
      </Pressable>
      {entry.unclear && <UnclearLabel />}
    </Row>
  );
});

export const LiveTranscriptItem = ({ line }: { line: LivePartial }) => {
  const settings = useLanguageSettings();
  return (
    <Row>
      <Places
        line={readerLine(partialTableLine(line, settings), settings.myLanguage)}
        newest
        live
      />
    </Row>
  );
};

const Row = ({ mark, children }: { mark?: ReactNode; children: ReactNode }) => {
  const styles = useStyles();
  const { margin } = useLineLayout();
  return (
    <View style={styles.row}>
      <View style={{ width: margin }}>{mark}</View>
      <View style={styles.texts}>{children}</View>
    </View>
  );
};

const Places = ({
  line: { large, small },
  newest,
  live = false,
}: {
  line: ReaderLine;
  newest: boolean;
  live?: boolean;
}) => {
  const styles = useStyles();
  const { reader, other } = useLineLayout();
  return (
    <>
      <View style={newest && { minHeight: reader.lineHeight * ROWS_KEPT }}>
        <Place cell={large} style={{ ...styles.large, ...reader }} dots={live} />
      </View>
      {small && <Place cell={small} style={{ ...styles.small, ...other }} dots={false} />}
    </>
  );
};

const Place = ({ cell, style, dots }: { cell: TableCell; style: TextStyle; dots: boolean }) => {
  const { t } = useTranslation();
  const styles = useStyles();
  if (cell.state === 'folded') return null;
  if (cell.state === 'missing') {
    return <Text style={styles.missing}>{t('conversation.noTranslation')}</Text>;
  }
  if (!cell.text && !cell.draft) {
    return dots ? <WaitingDots height={style.lineHeight} /> : <Text style={style}>…</Text>;
  }
  return <Words language={cell.language} text={cell.text} draft={cell.draft} style={style} />;
};

const UnclearLabel = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  return <Text style={styles.unclear}>{t('conversation.unclear')}</Text>;
};

const useStyles = makeStyles((colors) => ({
  row: { flexDirection: 'row', paddingHorizontal: spacing.lg, paddingBottom: 22 },
  texts: { flex: 1, minWidth: 0, gap: spacing.xs },
  places: { gap: spacing.xs },
  large: { color: colors.text },
  small: { color: colors.textSecondary },
  missing: { ...typography.body, color: colors.textTertiary },
  unclear: { ...typography.small, color: colors.warning },
}));
