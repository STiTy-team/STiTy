import '@/i18n';

import { Stack, usePathname } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useState } from 'react';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { DialogHost } from '@/components/dialog';
import { ConversationOpening } from '@/features/conversation/components/conversation-opening';
import { useConversationLifecycle } from '@/features/conversation/hooks/use-conversation-lifecycle';
import { useDisplayPreferences } from '@/features/display/use-display-preferences';
import { IntroOverlay } from '@/features/intro/intro-overlay';
import { opensWithoutGreeting } from '@/features/intro/intro-sequence';
import { useStartup } from '@/features/startup/use-startup';
import { useConversationPreferences } from '@/features/conversation/conversation-runtime';
import { useReadingPreferences } from '@/features/records/records-runtime';
import { usePreferencesStore } from '@/stores/preferences-store';
import { useHydrated } from '@/stores/use-hydrated';
import { useColors, useColorSchemeName } from '@/theme';
import { useAppFonts } from '@/theme/load-fonts';
import { useWebScrollbarTheme } from '@/theme/use-web-scrollbar-theme';

void SplashScreen.preventAutoHideAsync();

export default function RootLayout() {
  const colors = useColors();
  const scheme = useColorSchemeName();
  const fontsReady = useAppFonts();
  const hydrated = [
    useHydrated(usePreferencesStore),
    useHydrated(useConversationPreferences),
    useHydrated(useReadingPreferences),
  ].every(Boolean);
  const pathname = usePathname();
  const [introDone, setIntroDone] = useState(() => opensWithoutGreeting(pathname));
  const finishIntro = useCallback(() => setIntroDone(true), []);
  const hideSplash = useCallback(() => void SplashScreen.hideAsync(), []);
  useStartup();
  useEffect(() => {
    if (introDone) hideSplash();
  }, [introDone, hideSplash]);
  useDisplayPreferences();
  useWebScrollbarTheme();
  useConversationLifecycle();

  if (!fontsReady || !hydrated) return null;

  return (
    <SafeAreaProvider>
      <StatusBar style={scheme === 'dark' ? 'light' : 'dark'} />
      <Stack
        screenOptions={{ headerShown: false, contentStyle: { backgroundColor: colors.background } }}
      >
        <Stack.Screen name="(tabs)" />
        <Stack.Screen name="conversation" options={{ gestureEnabled: false }} />
        <Stack.Screen name="conversation-settings" />
        <Stack.Screen name="join" />
        <Stack.Screen
          name="present"
          options={{ gestureEnabled: false, animation: 'fade', orientation: 'landscape' }}
        />
        <Stack.Screen name="records/[id]" />
        <Stack.Screen name="settings" />
        <Stack.Screen name="sign-in" options={{ presentation: 'modal' }} />
      </Stack>
      <ConversationOpening />
      <DialogHost />
      {!introDone && <IntroOverlay onShown={hideSplash} onDone={finishIntro} />}
    </SafeAreaProvider>
  );
}
