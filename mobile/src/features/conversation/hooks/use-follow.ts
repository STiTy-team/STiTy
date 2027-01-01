import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import type {
  FlatList,
  LayoutChangeEvent,
  NativeScrollEvent,
  NativeSyntheticEvent,
} from 'react-native';
import { useReducedMotion } from 'react-native-reanimated';

import {
  easeOut,
  endOffset,
  isNearEnd,
  spacerFor,
  type ListSize,
} from '@/features/conversation/model/follow';

const STEP_MS = 220;

/**
 * Keeps a list at its newest line, moving there in one short step, until the reader scrolls back.
 * `spacer` is the height to leave above a talk that is shorter than the screen.
 */
export const useFollow = <Item>(listRef: RefObject<FlatList<Item> | null>) => {
  const reducedMotion = useReducedMotion();
  const size = useRef<ListSize>({ viewport: 0, content: 0, spacer: 0 });
  const offset = useRef(0);
  const frame = useRef<number | null>(null);
  const followingRef = useRef(true);
  const [following, setFollowing] = useState(true);
  const [spacer, setSpacer] = useState(0);

  const follow = useCallback((next: boolean) => {
    followingRef.current = next;
    setFollowing(next);
  }, []);

  const stop = useCallback(() => {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
  }, []);

  const moveTo = useCallback(
    (next: number) => {
      offset.current = next;
      listRef.current?.scrollToOffset({ offset: next, animated: false });
    },
    [listRef],
  );

  const settle = useCallback(() => {
    size.current.spacer = spacerFor(size.current);
    setSpacer(size.current.spacer);
  }, []);

  const moveToEnd = useCallback(() => {
    stop();
    const from = offset.current;
    const distance = endOffset(size.current) - from;
    if (Math.abs(distance) < 1) return settle();
    if (reducedMotion || distance < 0 || distance > size.current.viewport) {
      moveTo(from + distance);
      return settle();
    }
    const startedAt = performance.now();
    const step = () => {
      const progress = (performance.now() - startedAt) / STEP_MS;
      moveTo(from + distance * easeOut(progress));
      if (progress < 1) {
        frame.current = requestAnimationFrame(step);
      } else {
        frame.current = null;
        settle();
      }
    };
    frame.current = requestAnimationFrame(step);
  }, [moveTo, reducedMotion, settle, stop]);

  useEffect(() => stop, [stop]);

  return {
    following,
    spacer,
    returnToEnd: useCallback(() => {
      follow(true);
      moveToEnd();
    }, [follow, moveToEnd]),
    listProps: {
      scrollEventThrottle: 16,
      onLayout: ({ nativeEvent }: LayoutChangeEvent) => {
        size.current.viewport = nativeEvent.layout.height;
        settle();
        if (followingRef.current) moveToEnd();
      },
      onContentSizeChange: (_: number, content: number) => {
        size.current.content = content;
        if (followingRef.current) moveToEnd();
      },
      onScroll: ({ nativeEvent }: NativeSyntheticEvent<NativeScrollEvent>) => {
        const next = nativeEvent.contentOffset.y;
        if (frame.current !== null) {
          if (next > offset.current - 2) return;
          stop();
        }
        offset.current = next;
        const near = isNearEnd(size.current, next);
        if (near !== followingRef.current) follow(near);
      },
    },
  };
};
