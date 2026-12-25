'use client';

import { useResourceState, type LoadOptions } from './use-resource-state';
export type { LoadOptions } from './use-resource-state';

export type PagedResponse<T> = {
  items: T[];
  total: number;
};

export type UsePagedResourceOptions<T> = {
  load: (options?: LoadOptions) => Promise<PagedResponse<T>>;
  deps?: readonly unknown[];
  enabled?: boolean;
  initialItems?: T[];
  initialTotal?: number;
  defaultError?: string;
  resetOnError?: boolean;
};

export type UsePagedResourceResult<T> = {
  items: T[];
  total: number;
  loading: boolean;
  error: string;
  reload: () => Promise<void>;
};

export const usePagedResource = <T>({
  load,
  deps,
  enabled = true,
  initialItems = [],
  initialTotal = 0,
  defaultError = 'Failed to load data',
  resetOnError = true,
}: UsePagedResourceOptions<T>): UsePagedResourceResult<T> => {
  const { value, loading, error, reload } = useResourceState({
    load, deps, enabled, defaultError, resetOnError,
    initialValue: { items: initialItems, total: initialTotal },
    resetValue: { items: [], total: 0 },
  });
  return { items: value.items, total: value.total, loading, error, reload };
};
