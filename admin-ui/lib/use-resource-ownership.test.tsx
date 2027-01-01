import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { usePagedResource, type LoadOptions, type PagedResponse } from './use-paged-resource';
import { useResourceState } from './use-resource-state';

type Page = PagedResponse<string>;
type Props = { scope: string; enabled: boolean; load: (options?: LoadOptions) => Promise<Page> };
const empty: Page = { items: [], total: 0 };

function usePaged(props: Props) {
  return usePagedResource({ load: props.load, enabled: props.enabled, deps: [props.scope] });
}

function useValue(props: Props) {
  const { value, ...state } = useResourceState({
    load: props.load, initialValue: empty, enabled: props.enabled, deps: [props.scope],
  });
  return { ...state, ...value };
}

function controlledLoad() {
  const requests: {
    signal?: AbortSignal;
    resolve: (value: Page) => void;
    reject: (reason: Error) => void;
  }[] = [];
  const load = vi.fn((options?: LoadOptions) => new Promise<Page>((resolve, reject) => {
    requests.push({ signal: options?.signal, resolve, reject });
  }));
  return { load, requests };
}

describe.each([['paged', usePaged], ['value', useValue]] as const)('%s resource ownership', (_, useHook) => {
  it('keeps the current result and loading state when earlier effect and reload requests settle', async () => {
    const { load, requests } = controlledLoad();
    const { result, rerender } = renderHook(useHook, { initialProps: { scope: 'A', enabled: true, load } });
    act(() => { void result.current.reload(); });
    rerender({ scope: 'B', enabled: true, load });
    expect(requests).toHaveLength(3);
    await act(async () => { requests[0].reject(new DOMException('Cancelled', 'AbortError')); });
    expect(result.current.loading).toBe(true);
    await act(async () => { requests[2].resolve({ items: ['B'], total: 23 }); });
    await act(async () => { requests[1].resolve({ items: ['A'], total: 1 }); });
    expect(result.current).toMatchObject({ items: ['B'], total: 23, loading: false, error: '' });
    expect(requests[1].signal?.aborted).toBe(true);
  });

  it('retires manual loads on disable and unmount, including a reload retained by its caller', async () => {
    const { load, requests } = controlledLoad();
    const { result, rerender, unmount } = renderHook(useHook, { initialProps: { scope: 'A', enabled: true, load } });
    const reload = result.current.reload;
    act(() => { void reload(); });
    rerender({ scope: 'A', enabled: false, load });
    await act(async () => {
      requests[1].reject(new Error('old scope'));
      requests[0].resolve({ items: ['old'], total: 42 });
    });
    expect(result.current).toMatchObject({ items: [], total: 0, loading: false, error: '' });
    act(() => { void reload(); });
    expect(load).toHaveBeenCalledTimes(2);
    rerender({ scope: 'B', enabled: true, load });
    unmount();
    expect(requests[2].signal?.aborted).toBe(true);
    void reload();
    expect(load).toHaveBeenCalledTimes(3);
  });
});
