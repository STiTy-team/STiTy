import { useTranslation } from 'react-i18next';
import { Text, View } from 'react-native';

import { SegmentedControl } from '@/components/segmented-control';
import {
  SCREEN_LAYOUTS,
  useConversationPreferences,
} from '@/features/conversation/model/conversation-preferences';
import { makeStyles, spacing, typography } from '@/theme';

export const ScreenLayoutControl = () => {
  const { t } = useTranslation();
  const styles = useStyles();
  const screenLayout = useConversationPreferences((state) => state.screenLayout);

  return (
    <View>
      <Text style={styles.title} accessibilityRole="header">
        {t('screenLayout.title')}
      </Text>
      <SegmentedControl
        options={SCREEN_LAYOUTS}
        value={screenLayout}
        label={(layout) => t(`screenLayout.${layout}`)}
        onChange={useConversationPreferences.getState().setScreenLayout}
      />
      <Text style={styles.hint}>{t(`screenLayout.${screenLayout}Hint`)}</Text>
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  title: {
    ...typography.small,
    color: colors.textTertiary,
    marginBottom: spacing.sm,
    marginLeft: spacing.xs,
  },
  hint: {
    ...typography.caption,
    color: colors.textTertiary,
    marginTop: spacing.sm,
    marginHorizontal: spacing.xs,
  },
}));
