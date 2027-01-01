import { FONT_NAMES } from './typography';

const COMMON_RANGE =
  'U+20-17F, U+2000-206F, U+20A9, U+20AC, U+2122, U+2190-2193, U+2212, U+25CF, U+2713, U+3000-303F, U+3131-3163, U+AC00-D7A3';

const faceOf = (name: string, part: 'rest' | 'common'): string =>
  `@font-face { font-family: "${name}"; src: url("/fonts/${name}-${part}.woff") format("woff"); font-display: swap;${
    part === 'common' ? ` unicode-range: ${COMMON_RANGE};` : ''
  } }`;

const style = document.createElement('style');
style.textContent = Object.values(FONT_NAMES)
  .flatMap((name) => [faceOf(name, 'rest'), faceOf(name, 'common')])
  .join('\n');
document.head.append(style);

export const useAppFonts = (): boolean => true;
