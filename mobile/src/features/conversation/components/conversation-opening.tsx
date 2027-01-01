import { usePathname } from 'expo-router';
import { useTranslation } from 'react-i18next';
import { Platform, StyleSheet, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { ScreenHeader } from '@/components/screen-header';
import { TALK_MAX_WIDTH, useLineLayout } from '@/features/conversation/hooks/use-line-layout';
import { languageName } from '@/features/conversation/language-name';
import { useScreenOpened } from '@/features/conversation/model/screen-opened';
import { usePreferencesStore } from '@/stores/preferences-store';
import { makeStyles, spacing } from '@/theme';

import { LiveSpace } from './live-space';
import { SessionControls } from './session-controls';
import { SessionStatusLine } from './session-status';

export const ConversationOpening = () => {
  const pathname = usePathname();
  const opened = useScreenOpened((state) => state.opened);
  if (Platform.OS !== 'web' || pathname !== '/conversation' || opened) return null;
  return <Opening />;
};

const Opening = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const languages = usePreferencesStore((state) => state.languages);
  const { liveHeight, margin } = useLineLayout();
  return (
    <SafeAreaView style={styles.screen} edges={['top', 'left', 'right']}>
      <ScreenHeader
        title={languages.map((code) => languageName(t, code)).join(', ')}
        subtitle={<SessionStatusLine />}
      />
      <View style={styles.feed}>
        <View style={[styles.column, { height: liveHeight }]}>
          <View style={[styles.space, { marginLeft: spacing.lg + margin }]}>
            <LiveSpace hasLine={false} />
          </View>
        </View>
      </View>
      <SessionControls holdToTalk={false} />
    </SafeAreaView>
  );
};

const useStyles = makeStyles((colors) => ({
  screen: { ...StyleSheet.absoluteFill, backgroundColor: colors.background },
  feed: { flex: 1, justifyContent: 'flex-end' },
  column: { width: '100%', maxWidth: TALK_MAX_WIDTH, alignSelf: 'center' },
  space: { marginRight: spacing.lg },
}));
