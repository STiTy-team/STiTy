import { easeOut, endOffset, isNearEnd, spacerFor } from './follow';

it('fills the space above a short talk, and none above a long one', () => {
  expect(spacerFor({ viewport: 600, content: 200, spacer: 0 })).toBe(400);
  expect(spacerFor({ viewport: 600, content: 680, spacer: 400 })).toBe(320);
  expect(spacerFor({ viewport: 600, content: 900, spacer: 0 })).toBe(0);
});

it('follows only within 60 px of the end', () => {
  const size = { viewport: 600, content: 1_000, spacer: 0 };
  expect(endOffset(size)).toBe(400);
  expect(isNearEnd(size, 340)).toBe(true);
  expect(isNearEnd(size, 339)).toBe(false);
});

it('eases out to the end and no further', () => {
  expect([easeOut(0), easeOut(1), easeOut(2)]).toEqual([0, 1, 1]);
  expect(easeOut(0.5)).toBeGreaterThan(0.5);
});
