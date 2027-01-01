import { Fragment } from 'react';
import { View } from 'react-native';

import { useLineLayout } from '@/features/conversation/hooks/use-line-layout';
import { useNameSpeaker } from '@/features/conversation/hooks/use-name-speaker';
import {
  useLanguageSettings,
  useReaderTranslation,
} from '@/features/conversation/hooks/use-table-settings';
import { useConversationStore } from '@/features/conversation/model/conversation-store';
import {
  entryTableLine,
  partialTableLine,
  type TableCell,
  type TableLine,
} from '@/features/conversation/model/table-line';
import { speakerNameOf, type TranscriptEntry } from '@/features/conversation/model/transcript';
import { peerLanguageOf } from '@/stores/preferences-store';
import { makeStyles, spacing, typography } from '@/theme';

import { LineHeader } from './line-header';
import { LiveSpace } from './live-space';
import { CellText } from './table-cells';
import { TalkList } from './talk-list';

/**
 * The phone lies between two sides: the near half is in this phone's language, the far half in the
 * other one and turned around. `large` leaves one sentence in each half.
 */
export const FaceToFaceFeed = ({ large }: { large: boolean }) => {
  const styles = useStyles();
  const settings = useLanguageSettings();
  return (
    <View style={styles.screen}>
      <Half language={peerLanguageOf(settings)} far large={large} />
      <View style={styles.fold} />
      <Half language={settings.myLanguage} large={large} />
    </View>
  );
};

type HalfLine = {
  key: string;
  entry: Pick<TranscriptEntry, 'language' | SpeakerField>;
  cell: TableCell;
  live: boolean;
};

type SpeakerField = 'speaker' | 'speakerNumber' | 'formerSpeaker' | 'unclear';

const LIVE_HEIGHT = 120;

const cellFor = (line: TableLine, language: string) =>
  line.cells.find((cell) => cell.language === language);

const Half = ({
  language,
  far = false,
  large,
}: {
  language: string;
  far?: boolean;
  large: boolean;
}) => {
  const styles = useStyles();
  const settings = useLanguageSettings();
  const t = useReaderTranslation(language);
  const entries = useConversationStore((state) => state.entries);
  const partial = useConversationStore((state) => state.partial);
  const closingLines = useConversationStore((state) => state.closingLines);
  const speakerNames = useConversationStore((state) => state.speakerNames);
  const nameSpeaker = useNameSpeaker();
  const { table } = useLineLayout();
  const size = large ? typography.display : table;

  const saved = entries.flatMap((entry) => {
    const cell = cellFor(entryTableLine(entry, settings), language);
    return cell && cell.state !== 'folded'
      ? [{ key: entry.lineId ?? entry.id, entry, cell, live: false }]
      : [];
  });
  const live = (partial ? [...closingLines, partial] : []).flatMap((line) => {
    const cell = cellFor(partialTableLine(line, settings), language);
    return cell ? [{ key: line.lineId ?? 'live', entry: line, cell, live: true }] : [];
  });
  const lines: HalfLine[] = [...saved, ...live];
  const newest = lines[lines.length - 1];

  const renderLine = ({ key, entry, cell, live }: HalfLine) => (
    <View style={styles.item}>
      <LineHeader
        line={key}
        language={entry.language}
        live={live}
        unclear={entry.unclear}
        speaker={entry.speaker}
        speakerNumber={entry.speakerNumber}
        speakerName={speakerNameOf(entry, speakerNames)}
        onNameSpeaker={far || entry.formerSpeaker ? undefined : nameSpeaker}
        t={t}
      />
      <CellText {...cell} live={live} unclear={entry.unclear} size={size} />
    </View>
  );

  return (
    <View style={[styles.half, far && styles.far]}>
      <TalkList
        history={large ? [] : lines.slice(0, -1)}
        renderItem={renderLine}
        liveHeight={LIVE_HEIGHT}
        lineCount={saved.length}
        t={t}
      >
        {newest && <Fragment key={newest.key}>{renderLine(newest)}</Fragment>}
        <View style={styles.space}>
          <LiveSpace hasLine={newest !== undefined} t={t} />
        </View>
      </TalkList>
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  screen: { flex: 1 },
  half: { flex: 1, minHeight: 0 },
  far: { transform: [{ rotate: '180deg' }], backgroundColor: colors.surface },
  fold: { height: 1, backgroundColor: colors.border },
  item: { marginHorizontal: spacing.lg, marginBottom: spacing.xl },
  space: { marginHorizontal: spacing.lg },
}));
