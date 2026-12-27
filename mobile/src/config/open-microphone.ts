/**
 * The desktop browsers whose echo canceller was measured to take our speech out of the microphone:
 * Chromium and Firefox. Browsers on phones and Safari name themselves differently.
 */
export const speaksWithOpenMicrophone = (userAgent: string): boolean =>
  !/Android|Mobile/.test(userAgent) && /\b(Chrome|Firefox)\//.test(userAgent);
