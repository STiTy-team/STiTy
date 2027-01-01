import type { TFunction } from 'i18next';
import { useRef, useState, type ReactElement, type ReactNode } from 'react';
import { FlatList, View } from 'react-native';

import { useFollow } from '@/features/conversation/hooks/use-follow';
import { TALK_MAX_WIDTH } from '@/features/conversation/hooks/use-line-layout';
import { makeStyles, spacing } from '@/theme';

import { ReturnButton } from './return-button';

type Props<Item extends { key: string }> = {
  history: Item[];
  renderItem: (item: Item, previous: Item | undefined) => ReactElement;
  children: ReactNode;
  liveHeight: number;
  lineCount: number;
  fullWidth?: boolean;
  t?: TFunction;
};

export const TalkList = <Item extends { key: string }>({
  history,
  renderItem,
  children,
  liveHeight,
  lineCount,
  fullWidth = false,
  t,
}: Props<Item>) => {
  const styles = useStyles();
  const column = [styles.column, !fullWidth && styles.readable];
  const listRef = useRef<FlatList<Item>>(null);
  const { following, spacer, placed, returnToEnd, onSpacerLayout, listProps } = useFollow(listRef);
  const [seen, setSeen] = useState(lineCount);
  if (following && seen !== lineCount) setSeen(lineCount);

  return (
    <View style={styles.list}>
      <FlatList
        ref={listRef}
        testID="talk-list"
        data={history}
        keyExtractor={({ key }) => key}
        renderItem={({ item, index }) => (
          <View style={column}>{renderItem(item, history[index - 1])}</View>
        )}
        style={[styles.list, !placed && styles.unplaced]}
        ListHeaderComponent={<View style={{ height: spacer }} onLayout={onSpacerLayout} />}
        ListFooterComponent={
          <View style={[column, styles.live, { minHeight: liveHeight }]}>{children}</View>
        }
        {...listProps}
      />
      {!following && (
        <ReturnButton newLines={Math.max(0, lineCount - seen)} onPress={returnToEnd} t={t} />
      )}
    </View>
  );
};

const useStyles = makeStyles(() => ({
  list: { flex: 1 },
  unplaced: { opacity: 0 },
  column: { width: '100%' },
  readable: { maxWidth: TALK_MAX_WIDTH, alignSelf: 'center' },
  live: { paddingBottom: spacing.xs },
}));
