'use client';

import { useCallback, useEffect, useRef, useState } from 'react';

export type LoadOptions = {
  signal?: AbortSignal;
};

export type UseResourceStateOptions<T> = {
  load: (options?: LoadOptions) => Promise<T>;
  deps?: readonly unknown[];
  enabled?: boolean;
  initialValue: T;
  resetValue?: T;
  defaultError?: string;
  resetOnError?: boolean;
};

export type UseResourceStateResult<T> = {
  value: T;
  loading: boolean;
  error: string;
  reload: () => Promise<void>;
};

const NO_DEPS: readonly unknown[] = [];

const depsChanged = (previous: readonly unknown[], next: readonly unknown[]): boolean => {
  if (previous.length !== next.length) return true;
  return next.some((value, index) => !Object.is(value, previous[index]));
};

export const useResourceState = <T>({
  load,
  deps = NO_DEPS,
  enabled = true,
  initialValue,
  resetValue = initialValue,
  defaultError = 'Failed to load data',
  resetOnError = true,
}: UseResourceStateOptions<T>): UseResourceStateResult<T> => {
  const resetValueRef = useRef(resetValue);
  const [value, setValue] = useState<T>(initialValue);
  const [loading, setLoading] = useState(enabled);
  const [error, setError] = useState('');
  const depsRef = useRef<readonly unknown[]>(deps);
  const activeLoader = useRef<(() => Promise<void>) | null>(null);

  if (depsChanged(depsRef.current, deps)) {
    depsRef.current = deps;
  }

  const stableDeps = depsRef.current;

  useEffect(() => {
    if (!enabled) {
      setLoading(false);
      return undefined;
    }

    let controller: AbortController | undefined;
    const run = async () => {
      controller?.abort();
      controller = new AbortController();
      const { signal } = controller;
      setLoading(true);
      setError('');
      try {
        const data = await load({ signal });
        if (!signal.aborted) setValue(data);
      } catch (err: unknown) {
        if (signal.aborted || (err instanceof Error && err.name === 'AbortError')) return;
        setError(err instanceof Error && err.message ? err.message : defaultError);
        if (resetOnError) setValue(resetValueRef.current);
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    };
    activeLoader.current = run;
    void run();
    return () => {
      activeLoader.current = null;
      controller?.abort();
    };
  }, [defaultError, enabled, load, resetOnError, stableDeps]);

  const reload = useCallback(async () => {
    await activeLoader.current?.();
  }, []);

  return { value, loading, error, reload };
};
