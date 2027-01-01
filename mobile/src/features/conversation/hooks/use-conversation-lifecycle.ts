import { useEffect } from 'react';
import { AppState, Platform, type AppStateStatus } from 'react-native';

import { listensWhileHidden } from '@/config/background-listening';
import {
  getConversationController,
  getServerMonitor,
} from '@/features/conversation/conversation-runtime';
import type { ConversationController } from '@/features/conversation/model/conversation-controller';
import { isInConversation } from '@/features/conversation/model/conversation-machine';
import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import type { SettingChange } from '@/features/conversation/model/transcript';
import { audioOutput } from '@/services/audio/audio-output';
import {
  peerLanguageOf,
  usePreferencesStore,
  type LanguageSettings,
} from '@/stores/preferences-store';
import { useServerStore } from '@/stores/server-store';

/** Changes are noted in the transcript only while a conversation is open. */
const noteChange = (...changes: SettingChange[]) => {
  if (!isInConversation(useConversationStore.getState().phase)) return;
  changes.forEach(conversationActions.recordChange);
};

const languageChanges = (next: LanguageSettings, previous: LanguageSettings): SettingChange[] => [
  ...(next.myLanguage !== previous.myLanguage
    ? [{ kind: 'myLanguage', language: next.myLanguage } as const]
    : []),
  ...next.languages
    .filter((code) => !previous.languages.includes(code))
    .map((language): SettingChange => ({ kind: 'languageAdded', language })),
  ...previous.languages
    .filter((code) => !next.languages.includes(code))
    .map((language): SettingChange => ({ kind: 'languageRemoved', language })),
];

/**
 * Only `background` releases the session. iOS reports `inactive` for Control Center, a call
 * banner or the app switcher, while the app keeps running and the microphone keeps working.
 * `staysOpen` is asked when the app is hidden: a conversation in a desktop browser goes on.
 */
export const followAppState = (
  controller: Pick<ConversationController, 'enterBackground' | 'enterForeground'>,
  staysOpen: () => boolean = () => false,
) => {
  let inBackground = false;
  return (next: AppStateStatus) => {
    if (next === 'background' && !inBackground && !staysOpen()) {
      inBackground = true;
      controller.enterBackground();
    } else if (next === 'active' && inBackground) {
      inBackground = false;
      controller.enterForeground();
    }
  };
};

const isDesktopBrowser = (): boolean =>
  Platform.OS === 'web' && listensWhileHidden(navigator.userAgent, navigator.maxTouchPoints);

/** Closing the page is End; without this the server would keep the room waiting for us. */
const endWithPage = (controller: Pick<ConversationController, 'end'>): (() => void) => {
  if (Platform.OS !== 'web') return () => {};
  const leave = ({ persisted }: PageTransitionEvent) => {
    if (!persisted) controller.end();
  };
  window.addEventListener('pagehide', leave);
  return () => window.removeEventListener('pagehide', leave);
};

/** Connects the conversation runtime to the app: server status, app state and preferences. */
export const useConversationLifecycle = () => {
  useEffect(() => {
    const controller = getConversationController();
    const monitor = getServerMonitor();

    const stopMirroring = monitor.subscribe(useServerStore.getState().setSnapshot);
    monitor.start();

    useConversationPreferences
      .getState()
      .setOutputMode(audioOutput.isHeadsetConnected() ? 'earphone' : 'speaker');

    const stopWatchingConversation = useConversationPreferences.subscribe((next, previous) => {
      if (next.outputMode !== previous.outputMode) {
        controller.applyOutputMode(next.outputMode);
        noteChange({ kind: 'outputMode', mode: next.outputMode });
      }
      if (next.muted !== previous.muted) {
        controller.applyMuted(next.muted);
        noteChange({ kind: 'muted', muted: next.muted });
      }
      if (next.serverRecording !== previous.serverRecording) {
        controller.applyServerRecording();
      }
    });

    const stopWatchingLanguages = usePreferencesStore.subscribe((next, previous) => {
      if (
        next.myLanguage !== previous.myLanguage ||
        peerLanguageOf(next) !== peerLanguageOf(previous) ||
        languageChanges(next, previous).length > 0
      ) {
        controller.applyLanguages();
      }
      noteChange(...languageChanges(next, previous));
    });

    const stopWatchingContext = useConversationStore.subscribe((next, previous) => {
      if (
        isInConversation(next.phase) &&
        (next.speakerNames !== previous.speakerNames ||
          next.glossaryTerms !== previous.glossaryTerms ||
          next.topic !== previous.topic)
      ) {
        controller.applyContext();
      }
    });

    const appState = AppState.addEventListener(
      'change',
      followAppState(
        controller,
        () => isDesktopBrowser() && isInConversation(useConversationStore.getState().phase),
      ),
    );
    const stopWatchingPage = endWithPage(controller);

    return () => {
      appState.remove();
      stopWatchingPage();
      stopWatchingConversation();
      stopWatchingLanguages();
      stopWatchingContext();
      stopMirroring();
      controller.end();
      monitor.stop();
    };
  }, []);
};
