import { useEffect, useState } from 'react';

import { useConversationStore } from '@/features/conversation/model/conversation-store';
import { languageChangeWait } from '@/features/conversation/model/language-changes';

/** True while the last change of languages is too recent for another one. */
export const useLanguageChangeWait = (): boolean => {
  const changedAt = useConversationStore((state) => state.languagesChangedAt);
  const [passed, setPassed] = useState<number | null>(null);
  const waiting = changedAt !== null && passed !== changedAt;
  useEffect(() => {
    if (!waiting) return;
    const timer = setTimeout(() => setPassed(changedAt), languageChangeWait());
    return () => clearTimeout(timer);
  }, [waiting, changedAt]);
  return waiting;
};
