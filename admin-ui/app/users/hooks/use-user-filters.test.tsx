/* @vitest-environment jsdom */
import { act, cleanup, renderHook, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useUserFilters } from './use-user-filters';
import { _scopedKeyForTesting, getScopedItem, setScopedItem } from '@/lib/scoped-storage';

vi.mock('next/navigation', async () => {
  const React = await import('react');
  return {
    useRouter: () => ({
      replace: (url: string) => {
        window.history.replaceState(null, '', url);
        window.dispatchEvent(new PopStateEvent('popstate'));
      },
    }),
    usePathname: () => '/users',
    useSearchParams: () => new URLSearchParams(React.useSyncExternalStore(
      (notify) => {
        window.addEventListener('popstate', notify);
        return () => window.removeEventListener('popstate', notify);
      },
      () => window.location.search,
    )),
  };
});

describe('useUserFilters', () => {

  beforeEach(() => {
    document.cookie = 'admin_session=12345678-0000-4000-8000-000000000001; path=/';
    localStorage.clear();
    window.history.replaceState(null, '', '/users');
  });

  afterEach(() => {
    cleanup();
  });

  it('resets the page and preserves the other URL filters in the same navigation', () => {
    window.history.replaceState(null, '', '/users?q=reader&page=11&verified=verified&mfa=enabled');
    const { result } = renderHook(() => useUserFilters());
    act(() => result.current.handleStatusFilterChange('inactive'));
    expect(result.current.currentPage).toBe(1);
    expect(result.current.statusFilter).toBe('inactive');
    expect(result.current.verifiedFilter).toBe('verified');
    expect(result.current.mfaFilter).toBe('enabled');
    act(() => result.current.handlePageChange(3));
    act(() => result.current.handlePageSizeChange(50));
    expect(result.current.currentPage).toBe(1);
    expect(result.current.pageSize).toBe(50);
    expect(result.current.searchQuery).toBe('reader');
  });

  it.each([['500', 100], ['-1', 20], ['bad', 20]])('constrains a URL page size of %s', (size, expected) => {
    window.history.replaceState(null, '', `/users?pageSize=${size}`);
    const { result } = renderHook(() => useUserFilters());
    expect(result.current.pageSize).toBe(expected);
  });

  it('persists, reapplies, and removes saved views', async () => {
    const { result } = renderHook(() => useUserFilters());

    act(() => {
      result.current.handleSearchChange('bob');
    });

    expect(result.current.currentPage).toBe(1);

    act(() => {
      result.current.setSaveViewName('Bob only');
    });

    let savedViewId = '';
    act(() => {
      const saveResult = result.current.saveCurrentView();
      expect(saveResult.ok).toBe(true);
      if (saveResult.ok) {
        savedViewId = saveResult.view.id;
      }
    });

    await waitFor(() => {
      expect(result.current.savedViews).toHaveLength(1);
      expect(result.current.activeViewId).toBe(savedViewId);
    });
    expect(getScopedItem('admin_users_saved_views')).toContain('Bob only');

    act(() => {
      result.current.handleSearchChange('');
      result.current.handleApplySavedView(savedViewId);
    });

    await waitFor(() => {
      expect(result.current.searchQuery).toBe('bob');
    });

    act(() => {
      const removed = result.current.removeSavedView(savedViewId);
      expect(removed).toMatchObject({ name: 'Bob only', query: 'bob' });
    });

    await waitFor(() => {
      expect(result.current.savedViews).toHaveLength(0);
      expect(result.current.activeViewId).toBe('');
    });
    expect(getScopedItem('admin_users_saved_views')).toBe('[]');
  });

  it('reacts to scoped storage events from another tab', async () => {
    const { result } = renderHook(() => useUserFilters());

    act(() => {
      setScopedItem('admin_users_saved_views', JSON.stringify([
        {
          id: 'shared-view',
          name: 'Shared view',
          query: 'alice',
          role: '',
          status: '',
          verification: '',
          orgId: '',
          mfaEnabled: '',
        },
      ]));
      window.dispatchEvent(new StorageEvent('storage', {
        key: _scopedKeyForTesting('admin_users_saved_views'),
      }));
    });

    await waitFor(() => {
      expect(result.current.savedViews).toEqual([
        expect.objectContaining({ id: 'shared-view', name: 'Shared view', query: 'alice' }),
      ]);
    });
  });
});
