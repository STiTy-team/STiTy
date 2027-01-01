import { useEffect, useState } from 'react';

export const useRecent = (time: number, forMs: number): boolean => {
  const [recent, setRecent] = useState(() => Date.now() - time < forMs);
  useEffect(() => {
    if (!recent) return;
    const timer = setTimeout(() => setRecent(false), Math.max(0, time + forMs - Date.now()));
    return () => clearTimeout(timer);
  }, [recent, time, forMs]);
  return recent;
};
