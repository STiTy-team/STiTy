import { speaksWithOpenMicrophone } from './open-microphone';

const CHROME = 'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0';

describe('speaksWithOpenMicrophone', () => {
  it.each([
    ['Chrome', `Mozilla/5.0 (X11; Linux x86_64) ${CHROME} Safari/537.36`],
    ['Edge', `Mozilla/5.0 (Windows NT 10.0; Win64; x64) ${CHROME} Safari/537.36 Edg/159.0.0.0`],
    ['Firefox', 'Mozilla/5.0 (X11; Linux x86_64; rv:151.0) Gecko/20100101 Firefox/151.0'],
  ])('is on for desktop %s', (_, userAgent) => {
    expect(speaksWithOpenMicrophone(userAgent)).toBe(true);
  });

  it.each([
    [
      'Safari',
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15',
    ],
    [
      'Chrome on an iPhone',
      'Mozilla/5.0 (iPhone; CPU iPhone OS 27_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/159.0.0.0 Mobile/15E148 Safari/604.1',
    ],
    ['Chrome on Android', `Mozilla/5.0 (Linux; Android 10; K) ${CHROME} Mobile Safari/537.36`],
    ['Firefox on Android', 'Mozilla/5.0 (Android 16; Mobile; rv:151.0) Gecko/151.0 Firefox/151.0'],
  ])('is off for %s, which was not measured', (_, userAgent) => {
    expect(speaksWithOpenMicrophone(userAgent)).toBe(false);
  });
});
