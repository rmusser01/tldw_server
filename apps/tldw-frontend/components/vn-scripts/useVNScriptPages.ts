import { useCallback, useEffect, useRef, useState } from 'react';
import type { VNScriptOffsetPagination } from '@web/types/vn-scripts';

type CatalogPage<T> = VNScriptOffsetPagination & { items: T[]; pagination: VNScriptOffsetPagination };
type PageQuery = { limit: number; offset: number };
export type CatalogContinuation = PageQuery & { status: 'ready' | 'loading' | 'failed' };

function continuationFor<T>(page: CatalogPage<T>): CatalogContinuation | null {
  const offset = page.next_offset ?? page.pagination?.next_offset ?? page.offset + page.limit;
  return page.has_more && offset > page.offset ? { limit: page.limit, offset, status: 'ready' } : null;
}

export function useVNScriptPages<T extends { id: number }>() {
  const [items, setItems] = useState<T[]>([]);
  const [continuation, setContinuation] = useState<CatalogContinuation | null>(null);
  const revision = useRef(0);
  const loadingMore = useRef(false);

  useEffect(() => () => { ++revision.current; }, []);

  // Selecting a script or refreshing after publish starts a new version list, even for the same ID.
  const beginFirstPage = useCallback(() => {
    const current = ++revision.current;
    loadingMore.current = false;
    setContinuation(null);
    const isCurrent = () => revision.current === current;
    return {
      isCurrent,
      receive(page: CatalogPage<T>) {
        if (!isCurrent()) return;
        setItems(page.items ?? []);
        setContinuation(continuationFor(page));
      },
    };
  }, []);

  async function loadMore(fetchPage: (query: PageQuery) => Promise<CatalogPage<T>>) {
    if (!continuation || loadingMore.current) return;
    const current = revision.current;
    const { limit, offset } = continuation;
    loadingMore.current = true;
    setContinuation({ limit, offset, status: 'loading' });
    try {
      const page = await fetchPage({ limit, offset });
      if (revision.current !== current) return;
      setItems((previous) => {
        const byId = new Map(previous.map((row) => [row.id, row]));
        for (const row of page.items) byId.set(row.id, row);
        return Array.from(byId.values());
      });
      setContinuation(continuationFor(page));
    } catch {
      if (revision.current === current) setContinuation({ limit, offset, status: 'failed' });
    } finally {
      if (revision.current === current) loadingMore.current = false;
    }
  }

  return { items, setItems, continuation, beginFirstPage, loadMore };
}
