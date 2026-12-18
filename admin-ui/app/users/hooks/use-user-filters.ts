'use client';

import { useCallback, useMemo, useState, useSyncExternalStore } from 'react';
import { useUrlMultiState } from '@/lib/use-url-state';
import { getScopedItem, setScopedItem } from '@/lib/scoped-storage';
import { logger } from '@/lib/logger';

export type SavedUserView = {
  id: string;
  name: string;
  query: string;
};

export type UserStatusFilter = 'all' | 'active' | 'inactive';
export type UserVerifiedFilter = 'all' | 'verified' | 'unverified';
export type UserMfaFilter = 'all' | 'enabled' | 'disabled';

const SAVED_VIEWS_STORAGE_KEY = 'admin_users_saved_views';
const savedViewsListeners = new Set<() => void>();
let cachedSavedViewsRaw: string | null = null;
let cachedSavedViews: SavedUserView[] = [];

const readSavedViews = (): SavedUserView[] => {
  if (typeof window === 'undefined') return [];
  let stored: string | null = null;
  try {
    stored = getScopedItem(SAVED_VIEWS_STORAGE_KEY);
    if (stored === cachedSavedViewsRaw) {
      return cachedSavedViews;
    }
    if (!stored) {
      cachedSavedViewsRaw = null;
      cachedSavedViews = [];
      return cachedSavedViews;
    }
    const parsed = JSON.parse(stored);
    cachedSavedViewsRaw = stored;
    cachedSavedViews = Array.isArray(parsed) ? (parsed as SavedUserView[]) : [];
    return cachedSavedViews;
  } catch (error) {
    logger.warn('Failed to load saved user views', { component: 'useUserFilters', error: error instanceof Error ? error.message : String(error) });
    cachedSavedViewsRaw = stored;
    cachedSavedViews = [];
    return cachedSavedViews;
  }
};

const emitSavedViewsChange = () => {
  savedViewsListeners.forEach((listener) => listener());
};

const subscribeToSavedViews = (listener: () => void) => {
  savedViewsListeners.add(listener);

  if (typeof window === 'undefined') {
    return () => {
      savedViewsListeners.delete(listener);
    };
  }

  const handleStorage = (event: StorageEvent) => {
    if (
      event.key === null
      || event.key === SAVED_VIEWS_STORAGE_KEY
      || event.key.endsWith(SAVED_VIEWS_STORAGE_KEY)
    ) {
      listener();
    }
  };

  window.addEventListener('storage', handleStorage);

  return () => {
    savedViewsListeners.delete(listener);
    window.removeEventListener('storage', handleStorage);
  };
};

const directoryDefaults = { q: '', status: 'all', verified: 'all', mfa: 'all', page: 1, pageSize: 20 };

export function useUserFilters() {
  const [showSaveViewDialog, setShowSaveViewDialog] = useState(false);
  const [saveViewName, setSaveViewName] = useState('');
  const [saveViewError, setSaveViewError] = useState('');
  const [query, updateQuery] = useUrlMultiState(directoryDefaults);
  const { q: searchQuery, status: statusFilter, verified: verifiedFilter, mfa: mfaFilter } = query;
  const currentPage = Number.isSafeInteger(query.page) && query.page > 0 ? query.page : 1;
  const pageSize = Number.isSafeInteger(query.pageSize) && query.pageSize > 0
    ? Math.min(query.pageSize, 100) : directoryDefaults.pageSize;
  const savedViews = useSyncExternalStore(subscribeToSavedViews, readSavedViews, () => []);

  const persistSavedViews = useCallback((views: SavedUserView[]) => {
    if (typeof window === 'undefined') return;
    try {
      const serialized = JSON.stringify(views);
      cachedSavedViewsRaw = serialized;
      cachedSavedViews = views;
      setScopedItem(SAVED_VIEWS_STORAGE_KEY, serialized);
      emitSavedViewsChange();
    } catch (error) {
      logger.warn('Failed to persist saved user views', { component: 'useUserFilters', error: error instanceof Error ? error.message : String(error) });
    }
  }, []);

  const activeViewId = useMemo(() => {
    const match = savedViews.find((view) => view.query === (searchQuery || ''));
    return match ? match.id : '';
  }, [savedViews, searchQuery]);

  const hasActiveFilters = (statusFilter || 'all') !== 'all'
    || (verifiedFilter || 'all') !== 'all'
    || (mfaFilter || 'all') !== 'all';

  const handleSearchChange = (value: string) => updateQuery({ q: value, page: 1 });
  const handleStatusFilterChange = (value: UserStatusFilter) => updateQuery({ status: value, page: 1 });
  const handleVerifiedFilterChange = (value: UserVerifiedFilter) => updateQuery({ verified: value, page: 1 });
  const handleMfaFilterChange = (value: UserMfaFilter) => updateQuery({ mfa: value, page: 1 });
  const handleClearFilters = () => updateQuery({ status: 'all', verified: 'all', mfa: 'all', page: 1 });
  const handleApplySavedView = (viewId: string) => {
    const view = savedViews.find((item) => item.id === viewId);
    if (!viewId || view) handleSearchChange(view?.query ?? '');
  };

  const clearSaveViewForm = useCallback(() => {
    setSaveViewError('');
    setSaveViewName('');
  }, []);

  const saveCurrentView = useCallback(() => {
    const name = saveViewName.trim();
    if (!name) {
      setSaveViewError('Provide a name for this view.');
      return { ok: false as const };
    }

    const nextView: SavedUserView = {
      id: `${Date.now()}`,
      name,
      query: searchQuery || '',
    };
    persistSavedViews([nextView, ...savedViews]);
    clearSaveViewForm();
    setShowSaveViewDialog(false);
    return { ok: true as const, view: nextView };
  }, [clearSaveViewForm, persistSavedViews, saveViewName, savedViews, searchQuery]);

  const removeSavedView = useCallback((viewId: string) => {
    const view = savedViews.find((item) => item.id === viewId);
    if (!view) return null;
    const next = savedViews.filter((item) => item.id !== viewId);
    persistSavedViews(next);
    return view;
  }, [persistSavedViews, savedViews]);

  return {
    currentPage,
    pageSize,
    handlePageChange: (page: number) => updateQuery({ page }),
    handlePageSizeChange: (size: number) => updateQuery({ pageSize: size, page: 1 }),
    clearSearchAndFilters: () => updateQuery({ q: '', status: 'all', verified: 'all', mfa: 'all', page: 1 }),
    savedViews,
    showSaveViewDialog,
    saveViewName,
    saveViewError,
    searchQuery,
    statusFilter,
    verifiedFilter,
    mfaFilter,
    activeViewId,
    hasActiveFilters,
    setShowSaveViewDialog,
    setSaveViewName,
    clearSaveViewForm,
    handleSearchChange,
    handleStatusFilterChange,
    handleVerifiedFilterChange,
    handleMfaFilterChange,
    handleClearFilters,
    handleApplySavedView,
    saveCurrentView,
    removeSavedView,
  };
}
