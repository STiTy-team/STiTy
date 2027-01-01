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
  fillsViewport,
  isNearEnd,
  spacerFor,
  type ListSize,
} from '@/features/conversation/model/follow';

const STEP_MS = 220;
const SETTLING_MS = 120;

export const useFollow = <Item>(listRef: RefObject<FlatList<Item> | null>) => {
  const reducedMotion = useReducedMotion();
  const size = useRef<ListSize>({ viewport: 0, content: 0, spacer: 0 });
  const offset = useRef(0);
  const resizedAt = useRef(0);
  const frame = useRef<number | null>(null);
  const followingRef = useRef(true);
  const [following, setFollowing] = useState(true);
  const [spacer, setSpacer] = useState(0);
  const [placed, setPlaced] = useState(false);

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
    setSpacer(spacerFor(size.current));
    if (fillsViewport(size.current)) setPlaced(true);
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

  const resize = useCallback(
    (change: Partial<ListSize>) => {
      Object.assign(size.current, change);
      resizedAt.current = performance.now();
      if (!followingRef.current) return;
      stop();
      frame.current = requestAnimationFrame(moveToEnd);
    },
    [moveToEnd, stop],
  );

  return {
    following,
    spacer,
    placed,
    returnToEnd: useCallback(() => {
      follow(true);
      moveToEnd();
    }, [follow, moveToEnd]),
    onSpacerLayout: ({ nativeEvent }: LayoutChangeEvent) =>
      resize({ spacer: nativeEvent.layout.height }),
    listProps: {
      scrollEventThrottle: 16,
      onLayout: ({ nativeEvent }: LayoutChangeEvent) => {
        const shrunkBy = size.current.viewport - nativeEvent.layout.height;
        resize({ viewport: nativeEvent.layout.height });
        if (!followingRef.current) moveTo(Math.max(0, offset.current + shrunkBy));
      },
      onContentSizeChange: (_: number, content: number) => resize({ content }),
      onScroll: ({ nativeEvent }: NativeSyntheticEvent<NativeScrollEvent>) => {
        const next = nativeEvent.contentOffset.y;
        if (frame.current !== null) {
          if (next > offset.current - 2) return;
          stop();
        }
        offset.current = next;
        const near = isNearEnd(size.current, next);
        const settling = performance.now() - resizedAt.current < SETTLING_MS;
        if (followingRef.current && !near && settling) return moveToEnd();
        if (near !== followingRef.current) follow(near);
      },
    },
  };
};
