import { Ionicons } from '@expo/vector-icons';
import { Tabs } from 'expo-router';
import type { ComponentProps } from 'react';
import { useTranslation } from 'react-i18next';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { typography, useColors } from '@/theme';

const TAB_BAR_HEIGHT = 58;

type IconName = ComponentProps<typeof Ionicons>['name'];

export default function TabsLayout() {
  const { t } = useTranslation();
  const colors = useColors();
  const { bottom } = useSafeAreaInsets();
  const icon = (active: IconName, inactive: IconName) =>
    function TabIcon({ focused, size }: { focused: boolean; size: number }) {
      return (
        <Ionicons
          name={focused ? active : inactive}
          size={size - 2}
          color={focused ? colors.accent : colors.textTertiary}
        />
      );
    };
  return (
    <Tabs
      screenOptions={{
        headerShown: false,
        tabBarActiveTintColor: colors.accent,
        tabBarInactiveTintColor: colors.textTertiary,
        tabBarLabelStyle: typography.small,
        tabBarStyle: {
          height: TAB_BAR_HEIGHT + bottom,
          backgroundColor: colors.background,
          borderTopColor: colors.border,
          elevation: 0,
        },
        sceneStyle: { backgroundColor: colors.background },
      }}
    >
      <Tabs.Screen
        name="index"
        options={{ title: t('tabs.translate'), tabBarIcon: icon('mic', 'mic-outline') }}
      />
      <Tabs.Screen
        name="records"
        options={{
          title: t('tabs.records'),
          tabBarIcon: icon('document-text', 'document-text-outline'),
        }}
      />
      <Tabs.Screen
        name="profile"
        options={{
          title: t('tabs.profile'),
          tabBarIcon: icon('person-circle', 'person-circle-outline'),
        }}
      />
    </Tabs>
  );
}
