/**
 * Desktop browsers keep a hidden tab's microphone, audio thread and socket running. Phones suspend
 * the page, and an iPad calls itself a Mac but has a touch screen.
 */
export const listensWhileHidden = (userAgent: string, touchPoints: number): boolean =>
  !/Android|Mobile|iPhone|iPad/.test(userAgent) &&
  !(userAgent.includes('Macintosh') && touchPoints > 1);
