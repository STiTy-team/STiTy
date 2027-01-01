export const NEAR_END = 60;

export type ListSize = { viewport: number; content: number; spacer: number };

export const spacerFor = ({ viewport, content, spacer }: ListSize): number =>
  Math.max(0, viewport - (content - spacer));

export const endOffset = ({ viewport, content }: ListSize): number =>
  Math.max(0, content - viewport);

export const isNearEnd = (size: ListSize, offset: number): boolean =>
  endOffset(size) - offset <= NEAR_END;

export const easeOut = (progress: number): number => 1 - (1 - Math.min(1, progress)) ** 3;

export const fillsViewport = ({ viewport, content }: ListSize): boolean =>
  viewport > 0 && content >= viewport - 1;
