vi.mock('@/services/tldw/quick-ingest-authority', () => ({
  useQuickIngestAuthority: () => 'verified-fixture',
  quickIngestAuthority: {
    capture: () => ({
      authorityKey: 'verified-fixture',
      requestScope: {
        config: { serverUrl: 'http://localhost:8000', authMode: 'multi-user' },
        userId: 'fixture'
      },
      isCurrent: () => true
    })
  }
}))

import React from 'react'
import { MemoryRouter } from 'react-router-dom'
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useMediaSelection, type MediaCollectionRecord } from '../hooks/useMediaSelection'
import { bgRequest } from '@/services/background-proxy'
import { tldwClient } from '@/services/tldw/TldwApiClient'
import type { MediaResultItem } from '@/components/Media/types'

const storageState = vi.hoisted(() => ({
  records: new Map<string, any>()
}))

vi.mock('@plasmohq/storage/hook', async () => {
  const React = await import('react')
  return {
    useStorage: (key: string, initialValue: unknown) => {
      const [val, setVal] = React.useState(() =>
        storageState.records.has(key) ? storageState.records.get(key) : initialValue
      )
      const setter = React.useCallback(
        async (next: unknown) => {
          const prev = storageState.records.has(key) ? storageState.records.get(key) : initialValue
          const resolved = typeof next === 'function' ? (next as (p: unknown) => unknown)(prev) : next
          storageState.records.set(key, resolved)
          setVal(resolved)
        },
        [key, initialValue]
      )
      return [val, setter, { isLoading: false, setRenderValue: setVal }] as const
    }
  }
})

vi.mock('@/hooks/useUndoNotification', () => ({
  useUndoNotification: () => ({ showUndoNotification: vi.fn() })
}))

vi.mock('@/services/settings/registry', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/services/settings/registry')>()),
  setSetting: vi.fn(),
  clearSetting: vi.fn()
}))

vi.mock('@/services/background-proxy', () => ({
  bgRequest: vi.fn()
}))

vi.mock('@/services/tldw/TldwApiClient', () => ({
  tldwClient: {
    listMediaCollections: vi.fn(),
    getReadingProgressBatch: vi.fn(),
    getReadingProgress: vi.fn()
  }
}))

const wrapper = ({ children }: { children: React.ReactNode }) => (
  <MemoryRouter>{children}</MemoryRouter>
)

const createMediaItem = (id: number, source?: string): MediaResultItem =>
  ({
    id,
    kind: 'media',
    title: `Paper ${id}`,
    content: '',
    meta: { type: 'pdf', source: source ?? `https://example.com/paper/${id}` },
    raw: { id, type: 'pdf', url: source ?? `https://example.com/paper/${id}` }
  }) as MediaResultItem

const createDeps = (
  displayResults: MediaResultItem[],
  overrides?: Partial<Parameters<typeof useMediaSelection>[0]>
) => ({
  ownerScope: 'account-a',
  t: (key: string, opts?: Record<string, any>) => opts?.defaultValue || key,
  message: {
    error: vi.fn(),
    warning: vi.fn(),
    success: vi.fn(),
    info: vi.fn()
  },
  displayResults,
  selected: null,
  setSelected: vi.fn(),
  setSelectedContent: vi.fn(),
  setSelectedDetail: vi.fn(),
  setLastFetchedId: vi.fn(),
  refetch: vi.fn().mockResolvedValue({ data: [] }),
  openCompareView: vi.fn(),
  ...overrides
})

describe('useMediaSelection ADR-143 contracts (C2, C3, I4)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    storageState.records.clear()
    vi.mocked((tldwClient as any).getReadingProgressBatch).mockResolvedValue({ progress: {} })
  })

  it('C2: sends status="completed" with source_url and preserves local collections when server returns 422', async () => {
    const localCols: MediaCollectionRecord[] = [
      {
        id: 'local-1',
        name: 'Reading Set',
        description: 'Legacy local collection',
        itemIds: ['media:10', 'media:11'],
        createdAt: '2026-01-01T00:00:00Z',
        updatedAt: '2026-01-01T00:00:00Z'
      }
    ]
    storageState.records.set('media:collections:v1:owner:account-a', {
      ownerScope: 'account-a',
      values: localCols
    })

    const postedBodies: any[] = []
    vi.mocked(bgRequest).mockImplementation(async (init: any) => {
      if (init.method === 'GET' && String(init.path).startsWith('/api/v1/media/collections')) {
        return { items: [] }
      }
      if (init.method === 'POST' && init.path === '/api/v1/media/collections') {
        return { id: 50, name: init.body.name, description: init.body.description, items: [] }
      }
      if (init.method === 'POST' && init.path === '/api/v1/media/collections/50/items') {
        postedBodies.push(init.body)
        const err = Object.assign(new Error('Unprocessable Entity'), { status: 422 })
        throw err
      }
      return {}
    })

    const deps = createDeps([createMediaItem(10), createMediaItem(11)])
    const { result } = renderHook(() => useMediaSelection(deps), { wrapper })

    await waitFor(() => {
      expect(result.current.collectionsSource).toBe('server')
      expect(result.current.legacyLocalCollections).toHaveLength(1)
    })

    await act(async () => {
      await result.current.handleImportLocalCollectionsToServer()
    })

    // Valid backend schema payload must be sent
    expect(postedBodies).toHaveLength(2)
    expect(postedBodies[0]).toEqual({
      source_url: 'https://example.com/paper/10',
      media_id: 10,
      status: 'completed',
      title: 'Paper 10'
    })
    expect(postedBodies[1]).toEqual({
      source_url: 'https://example.com/paper/11',
      media_id: 11,
      status: 'completed',
      title: 'Paper 11'
    })

    // Local collections MUST NOT be wiped when item POSTs fail with 422
    const storedAfter = storageState.records.get('media:collections:v1:owner:account-a')
    expect(storedAfter.values).toHaveLength(1)
    expect(storedAfter.values[0].itemIds).toEqual(['media:10', 'media:11'])
    expect(deps.message.warning).toHaveBeenCalled()
    expect(deps.message.success).not.toHaveBeenCalled()
  })

  it('C2: handleAddSelectionToCollection sends valid schema payload and surfaces errors instead of false success', async () => {
    const postedBodies: any[] = []
    vi.mocked(bgRequest).mockImplementation(async (init: any) => {
      if (init.method === 'GET' && String(init.path).startsWith('/api/v1/media/collections')) {
        return { items: [{ id: 7, name: 'Core Papers', items: [] }] }
      }
      if (init.method === 'GET' && init.path === '/api/v1/media/10') {
        return { id: 10, title: 'Paper 10', is_deleted: false }
      }
      if (init.method === 'POST' && init.path === '/api/v1/media/collections/7/items') {
        postedBodies.push(init.body)
        throw Object.assign(new Error('Validation error'), { status: 422 })
      }
      return {}
    })

    const deps = createDeps([createMediaItem(10)])
    const { result } = renderHook(() => useMediaSelection(deps), { wrapper })

    await waitFor(() => {
      expect(result.current.collectionsSource).toBe('server')
    })

    act(() => {
      result.current.setBulkSelectionMode(true)
      result.current.setBulkSelectedIds(['media:10'])
      result.current.setCollectionDraftName('Core Papers')
    })

    await act(async () => {
      await result.current.handleAddSelectionToCollection()
    })

    expect(postedBodies).toEqual([
      {
        source_url: 'https://example.com/paper/10',
        media_id: 10,
        status: 'completed',
        title: 'Paper 10'
      }
    ])
    expect(deps.message.error).toHaveBeenCalled()
    expect(deps.message.success).not.toHaveBeenCalled()
  })

  it('C3: consumes canonical batch.progress response from getReadingProgressBatch', async () => {
    vi.mocked(bgRequest).mockResolvedValue({ items: [] })
    vi.mocked((tldwClient as any).getReadingProgressBatch).mockResolvedValue({
      progress: {
        '10': { media_id: 10, percent_complete: 64.5 }
      }
    })

    const deps = createDeps([createMediaItem(10), createMediaItem(11)])
    const { result } = renderHook(() => useMediaSelection(deps), { wrapper })

    await waitFor(() => {
      expect(result.current.readingProgressMap.get('10')).toBe(64.5)
    })
    expect(result.current.readingProgressMap.has('11')).toBe(false)
  })

  it('I4: preserves initialCollectionId across async server collections hydration', async () => {
    let resolveCollections!: (value: any) => void
    const collectionsPromise = new Promise((resolve) => {
      resolveCollections = resolve
    })
    vi.mocked(bgRequest).mockImplementation((init: any) => {
      if (init.method === 'GET' && String(init.path).startsWith('/api/v1/media/collections')) {
        return collectionsPromise as any
      }
      return Promise.resolve({}) as any
    })

    const deps = createDeps([createMediaItem(10)], { initialCollectionId: '42' })
    const { result } = renderHook(() => useMediaSelection(deps), { wrapper })

    // While server collections are still loading, activeCollectionId must NOT be wiped to null
    expect(result.current.activeCollectionId).toBe('42')
    expect(result.current.serverCollectionsLoaded).toBe(false)

    await act(async () => {
      resolveCollections({
        items: [{ id: 42, name: 'Hydrated Collection', items: [{ id: 1, media_id: 10 }] }]
      })
      await Promise.resolve()
    })

    await waitFor(() => {
      expect(result.current.serverCollectionsLoaded).toBe(true)
      expect(result.current.activeCollectionId).toBe('42')
      expect(result.current.activeServerCollectionId).toBe(42)
    })
  })

  it('paginates refreshServerCollections across all pages when >100 server collections exist', async () => {
    const requestedPaths: string[] = []
    vi.mocked(bgRequest).mockImplementation(async (init: any) => {
      if (init.method === 'GET' && String(init.path).startsWith('/api/v1/media/collections')) {
        requestedPaths.push(String(init.path))
        if (String(init.path).includes('page=1')) {
          return {
            items: Array.from({ length: 100 }, (_, i) => ({
              id: i + 1,
              name: `Collection ${i + 1}`,
              items: []
            })),
            total: 103,
            page: 1,
            size: 100
          }
        }
        return {
          items: [
            { id: 101, name: 'Collection 101', items: [] },
            { id: 102, name: 'Collection 102', items: [] },
            { id: 103, name: 'Collection 103', items: [] }
          ],
          total: 103,
          page: 2,
          size: 100
        }
      }
      return {}
    })

    const deps = createDeps([createMediaItem(10)])
    const { result } = renderHook(() => useMediaSelection(deps), { wrapper })

    await waitFor(() => {
      expect(result.current.serverCollectionsLoaded).toBe(true)
      expect(result.current.mediaCollections).toHaveLength(103)
    })
    expect(requestedPaths.some((p) => p.includes('page=1'))).toBe(true)
    expect(requestedPaths.some((p) => p.includes('page=2'))).toBe(true)
  })

  it('preserves activeCollectionId on transient server collection load errors instead of stripping ?collection=', async () => {
    vi.mocked(bgRequest).mockImplementation(async (init: any) => {
      if (init.method === 'GET' && String(init.path).startsWith('/api/v1/media/collections')) {
        throw Object.assign(new Error('Service Unavailable'), { status: 503 })
      }
      return {}
    })

    const deps = createDeps([createMediaItem(10)], { initialCollectionId: '42' })
    const { result } = renderHook(() => useMediaSelection(deps), { wrapper })

    await waitFor(() => {
      expect(result.current.serverCollectionsLoadFailed).toBe(true)
    })
    expect(result.current.serverCollectionsLoaded).toBe(false)
    expect(result.current.activeCollectionId).toBe('42')
  })

  it('warns instead of showing misleading "Imported 0" success when local collections only contain note items', async () => {
    const localCols: MediaCollectionRecord[] = [
      {
        id: 'local-notes-only',
        name: 'Notes Only Set',
        itemIds: ['note:5', 'note:6'],
        createdAt: '2026-01-01T00:00:00Z',
        updatedAt: '2026-01-01T00:00:00Z'
      }
    ]
    storageState.records.set('media:collections:v1:owner:account-a', {
      ownerScope: 'account-a',
      values: localCols
    })

    vi.mocked(bgRequest).mockImplementation(async (init: any) => {
      if (init.method === 'GET' && String(init.path).startsWith('/api/v1/media/collections')) {
        return { items: [] }
      }
      return {}
    })

    const deps = createDeps([createMediaItem(10)])
    const { result } = renderHook(() => useMediaSelection(deps), { wrapper })

    await waitFor(() => {
      expect(result.current.collectionsSource).toBe('server')
      expect(result.current.legacyLocalCollections).toHaveLength(1)
    })

    await act(async () => {
      await result.current.handleImportLocalCollectionsToServer()
    })

    expect(deps.message.success).not.toHaveBeenCalled()
    expect(deps.message.warning).toHaveBeenCalledWith(
      expect.stringContaining('note item(s)')
    )
    const storedAfter = storageState.records.get('media:collections:v1:owner:account-a')
    expect(storedAfter.values).toHaveLength(1)
    expect(storedAfter.values[0].itemIds).toEqual(['note:5', 'note:6'])
  })
})
