import { memo } from 'react';
import { useTranslation } from 'react-i18next';
import { Pressable } from 'react-native';
import Animated from 'react-native-reanimated';

import { useEntrance, type ItemEntrance } from '@/features/conversation/hooks/use-entrance';
import {
  useLanguageSettings,
  useTableColumns,
} from '@/features/conversation/hooks/use-table-settings';
import { entryTableLine, partialTableLine } from '@/features/conversation/model/table-line';
import type { LivePartial, TranscriptEntry } from '@/features/conversation/model/transcript';
import { makeStyles, spacing } from '@/theme';

import { LineHeader } from './line-header';
import { TableCells } from './table-cells';

type Props = {
  entry: TranscriptEntry;
  speakerName?: string;
  entrance: ItemEntrance;
  onNameSpeaker?: (speaker: string) => void;
  /** Long press: pick a term out of what was said. */
  onPinTerm?: (text: string) => void;
};

/** A line for everyone at the table: neither language leads, whoever spoke. */
export const TableItem = memo(function TableItem({
  entry,
  speakerName,
  entrance,
  onNameSpeaker,
  onPinTerm,
}: Props) {
  const { t } = useTranslation();
  const styles = useStyles();
  const settings = useLanguageSettings();
  const columns = useTableColumns();
  const animated = useEntrance(entrance);
  const pin = () => onPinTerm?.(entry.text);

  return (
    <Animated.View style={[styles.item, animated]}>
      <LineHeader
        language={entry.language}
        live={false}
        unclear={entry.unclear}
        speaker={entry.speaker}
        speakerNumber={entry.speakerNumber}
        speakerName={speakerName}
        onNameSpeaker={onNameSpeaker}
      />
      <Pressable
        disabled={!onPinTerm}
        onLongPress={pin}
        accessible
        accessibilityActions={
          onPinTerm ? [{ name: 'longpress', label: t('glossary.add') }] : undefined
        }
        onAccessibilityAction={pin}
      >
        <TableCells
          line={entryTableLine(entry, settings)}
          columns={columns}
          unclear={entry.unclear}
        />
      </Pressable>
    </Animated.View>
  );
});

export const LiveTableItem = ({ partial }: { partial: LivePartial }) => {
  const styles = useStyles();
  const settings = useLanguageSettings();
  const columns = useTableColumns();
  const animated = useEntrance('partial');
  return (
    <Animated.View style={[styles.item, animated]} accessibilityLiveRegion="polite">
      <LineHeader language={partial.language} live />
      <TableCells line={partialTableLine(partial, settings)} columns={columns} live />
    </Animated.View>
  );
};

const useStyles = makeStyles(() => ({
  item: { marginHorizontal: spacing.lg, marginBottom: spacing.xxl },
}));
