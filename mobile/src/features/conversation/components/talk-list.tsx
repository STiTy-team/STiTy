import { useRef, type ReactElement, type ReactNode } from 'react';
import { FlatList, View } from 'react-native';

import { useFollow } from '@/features/conversation/hooks/use-follow';
import { TALK_MAX_WIDTH } from '@/features/conversation/hooks/use-line-layout';
import { makeStyles, spacing } from '@/theme';

type Props<Item extends { key: string }> = {
  history: Item[];
  renderItem: (item: Item, previous: Item | undefined) => ReactElement;
  /** The newest line, which has its own space at the end and grows down into it. */
  children: ReactNode;
  liveHeight: number;
};

export const TalkList = <Item extends { key: string }>({
  history,
  renderItem,
  children,
  liveHeight,
}: Props<Item>) => {
  const styles = useStyles();
  const listRef = useRef<FlatList<Item>>(null);
  const { spacer, listProps } = useFollow(listRef);

  return (
    <FlatList
      ref={listRef}
      data={history}
      keyExtractor={({ key }) => key}
      renderItem={({ item, index }) => (
        <View style={styles.column}>{renderItem(item, history[index - 1])}</View>
      )}
      style={styles.list}
      ListHeaderComponent={<View style={{ height: spacer }} />}
      ListFooterComponent={
        <View style={[styles.column, styles.live, { minHeight: liveHeight }]}>{children}</View>
      }
      {...listProps}
    />
  );
};

const useStyles = makeStyles(() => ({
  list: { flex: 1 },
  column: { width: '100%', maxWidth: TALK_MAX_WIDTH, alignSelf: 'center' },
  live: { paddingBottom: spacing.xs },
}));
