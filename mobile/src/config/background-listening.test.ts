import { listensWhileHidden } from './background-listening';

const MAC =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15';

describe('listensWhileHidden', () => {
  it.each([
    ['Chrome on Linux', 'Mozilla/5.0 (X11; Linux x86_64) Chrome/159.0.0.0 Safari/537.36', 0],
    ['Edge on a touch laptop', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Edg/159.0.0.0', 10],
    ['Safari on a Mac', MAC, 0],
  ])('is on for %s', (_, userAgent, touchPoints) => {
    expect(listensWhileHidden(userAgent, touchPoints)).toBe(true);
  });

  it.each([
    ['Chrome on Android', 'Mozilla/5.0 (Linux; Android 10; K) Chrome/159.0.0.0 Mobile Safari', 5],
    ['a tablet', 'Mozilla/5.0 (Linux; Android 10; K) Chrome/159.0.0.0 Safari/537.36', 5],
    ['an iPhone', 'Mozilla/5.0 (iPhone; CPU iPhone OS 27_0 like Mac OS X) Mobile/15E148', 5],
    ['an iPad', MAC, 5],
  ])('is off for %s', (_, userAgent, touchPoints) => {
    expect(listensWhileHidden(userAgent, touchPoints)).toBe(false);
  });
});
