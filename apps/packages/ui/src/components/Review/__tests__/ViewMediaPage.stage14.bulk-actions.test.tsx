import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import ViewMediaPage from '../ViewMediaPage'
import { mediaSearchPageFixture } from './mediaSearchPageFixture'
import { MEDIA_REVIEW_SELECTION_SETTING } from '@/services/settings/ui-settings'

const mocks = vi.hoisted(() => ({
  queryClient: { removeQueries: vi.fn() },
  queryData: [] as Array<any>,
  refetch: vi.fn(),
  bgRequest: vi.fn(),
  getSetting: vi.fn(),
  setSetting: vi.fn(),
  clearSetting: vi.fn(),
  messageSuccess: vi.fn(),
  messageError: vi.fn(),
  messageWarning: vi.fn(),
  showUndoNotification: vi.fn(),
  setChatMode: vi.fn(),
  setSelectedKnowledge: vi.fn(),
  setRagMediaIds: vi.fn(),
  downloadBlob: vi.fn(),
  owner: 'alice',
  // Overrides only the home-milestone scope, which resolves after mount in the app.
  milestoneScope: undefined as string | null | undefined,
  storageFailure: false,
  mobile: false,
  transferStudyPack: vi.fn()
}))

vi.mock('@/services/tldw/quick-ingest-authority', () => ({ useQuickIngestAuthority: () => mocks.owner, quickIngestAuthority: { capture: () => ({ authorityKey: mocks.owner, requestScope: { config: { serverUrl: 'http://localhost:8000', authMode: 'multi-user' }, userId: mocks.owner }, isCurrent: () => true }) } }))
vi.mock('@/hooks/useMediaQuery', () => ({ useMobile: () => mocks.mobile }))
vi.mock('@/hooks/useHomeMilestoneScope', () => ({
  useHomeMilestoneScope: () => (mocks.milestoneScope === undefined ? mocks.owner : mocks.milestoneScope)
}))
vi.mock('@/hooks/useFlashcardsGenerateTransfer', () => ({
  useStudyPackTransfer: () => mocks.transferStudyPack,
  useFlashcardsGenerateTransfer: () => vi.fn()
}))

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string; [k: string]: unknown },
      options?: Record<string, unknown>
    ) => {
      const values = typeof fallbackOrOptions === 'string' ? options : fallbackOrOptions
      const fallback = typeof fallbackOrOptions === 'string' ? fallbackOrOptions : fallbackOrOptions?.defaultValue || key
      return fallback.replace(/{{(\w+)}}/g, (_match, field) => String(values?.[field] ?? `{{${field}}}`))
    }
  })
}))

vi.mock('@tanstack/react-query', () => ({
  useQueryClient: () => mocks.queryClient,
  useQuery: () => ({
    data: mediaSearchPageFixture(mocks.queryData),
    refetch: mocks.refetch,
    isLoading: false,
    isFetching: false
  })
}))

vi.mock('@plasmohq/storage', () => ({
  Storage: class {
    async get() {
      return null
    }
    async set() {
      return undefined
    }
    async remove() {
      return undefined
    }
  }
}))

vi.mock('@plasmohq/storage/hook', async () => {
  const React = await import('react')
  return {
    useStorage: (_key: string, initialValue: unknown) => {
      const [value, setValue] = React.useState(initialValue)
      return [value, async (next: React.SetStateAction<unknown>) => {
        setValue(next)
        if (mocks.storageFailure && _key.startsWith('media:collections:')) throw new Error('Storage full')
      }, { isLoading: false, setRenderValue: setValue }] as const
    }
  }
})

vi.mock('@/services/background-proxy', () => ({
  bgRequest: mocks.bgRequest
}))

vi.mock('@/services/settings/registry', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/services/settings/registry')>()
  return {
    ...actual,
    getSetting: mocks.getSetting,
    setSetting: mocks.setSetting,
    clearSetting: mocks.clearSetting
  }
})

vi.mock('@/hooks/useDebounce', () => ({
  useDebounce: (value: string) => value
}))

vi.mock('@/hooks/useServerOnline', () => ({
  useServerOnline: () => true
}))

vi.mock('@/hooks/useServerCapabilities', () => ({
  useServerCapabilities: () => ({ capabilities: { hasMedia: true }, loading: false })
}))

vi.mock('@/context/demo-mode', () => ({
  useDemoMode: () => ({ demoEnabled: false })
}))

vi.mock('@/hooks/useConnectionState', () => ({
  useConnectionState: () => ({ serverUrl: 'http://localhost:8000' }),
  useConnectionUxState: () => ({
    uxState: 'connected_ok',
    hasCompletedFirstRun: true
  }),
  useConnectionActions: () => ({
    checkOnce: vi.fn()
  })
}))

vi.mock('@/hooks/useMessageOption', () => ({
  useMessageOption: () => ({
    setChatMode: mocks.setChatMode,
    setSelectedKnowledge: mocks.setSelectedKnowledge,
    setRagMediaIds: mocks.setRagMediaIds
  })
}))

vi.mock('@/hooks/useAntdMessage', () => ({
  useAntdMessage: () => ({
    success: mocks.messageSuccess,
    error: mocks.messageError,
    warning: mocks.messageWarning
  })
}))

vi.mock('@/hooks/useUndoNotification', () => ({
  useUndoNotification: () => ({
    showUndoNotification: mocks.showUndoNotification
  })
}))

vi.mock('@/hooks/useFeatureFlags', () => ({
  useMediaNavigationPanel: () => [false],
  useMediaNavigationGeneratedFallbackDefault: () => [false],
  useMediaRichRendering: () => [false],
  useMediaAnalysisDisplayModeSelector: () => [false]
}))

vi.mock('@/hooks/useMediaNavigation', () => ({
  useMediaNavigation: () => ({
    data: { nodes: [] },
    isLoading: false,
    error: null,
    refetch: vi.fn()
  })
}))

vi.mock('@/services/tldw/TldwApiClient', () => ({
  tldwClient: {
    getConfig: vi.fn().mockResolvedValue({})
  }
}))

vi.mock('@/utils/download-blob', () => ({
  downloadBlob: mocks.downloadBlob
}))

vi.mock('@/components/Common/FeatureEmptyState', () => ({
  default: () => <div data-testid="feature-empty" />
}))

vi.mock('@/components/Media/SearchBar', () => ({
  SearchBar: ({ value, onChange, inputRef }: any) => (
    <input
      data-testid="search-bar"
      ref={inputRef}
      value={value}
      onChange={(event) => onChange(event.target.value)}
    />
  )
}))

vi.mock('@/components/Media/FilterPanel', () => ({
  FilterPanel: () => <div data-testid="filter-panel" />
}))

vi.mock('@/components/Media/JumpToNavigator', () => ({
  JumpToNavigator: () => <div data-testid="jump-to-navigator" />
}))

vi.mock('@/components/Media/KeyboardShortcutsOverlay', () => ({
  KeyboardShortcutsOverlay: () => null
}))

vi.mock('@/components/Media/FilterChips', () => ({
  FilterChips: () => <div data-testid="filter-chips" />
}))

vi.mock('@/components/Media/MediaSectionNavigator', () => ({
  MediaSectionNavigator: () => <div data-testid="media-section-navigator" />
}))

vi.mock('@/components/Media/MediaIngestJobsPanel', () => ({
  MediaIngestJobsPanel: () => <div data-testid="media-ingest-jobs-panel" />
}))

vi.mock('@/components/Media/ResultsList', () => ({
  ResultsList: ({
    results,
    selectedId,
    onSelect,
    selectionMode,
    selectedIds,
    onToggleSelected
  }: any) => (
    <div data-testid="results-list">
      {results.map((result: any) => {
        const key = String(result.id)
        const selectionKey = `${result.kind}:${result.id}`
        const checked = selectedIds?.has(selectionKey) === true
        return (
          <div key={selectionKey}>
            <button
              type="button"
              data-testid={`result-${key}`}
              aria-pressed={selectedId === result.id}
              onClick={() => {
                if (selectionMode) {
                  onToggleSelected?.(selectionKey)
                  return
                }
                onSelect(result.id)
              }}
            >
              {result.title}
            </button>
            {selectionMode ? (
              <button
                type="button"
                data-testid={`toggle-selected-${key}`}
                aria-pressed={checked}
                onClick={() => onToggleSelected?.(selectionKey)}
              >
                {checked ? 'selected' : 'select'}
              </button>
            ) : null}
          </div>
        )
      })}
    </div>
  )
}))

vi.mock('@/components/Media/ContentViewer', () => ({
  ContentViewer: ({ selectedMedia, onCreateStudyPack }: any) => (
    <div data-testid="mock-content-viewer">
      {selectedMedia?.id != null ? String(selectedMedia.id) : 'none'}
      {onCreateStudyPack ? (
        <button type="button" onClick={onCreateStudyPack}>
          Create study pack
        </button>
      ) : null}
    </div>
  )
}))

const renderMediaPage = (initialEntry = '/media') => {
  return render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <Routes>
        <Route path="/media" element={<ViewMediaPage />} />
      </Routes>
    </MemoryRouter>
  )
}

const enableBulkMode = async () => {
  fireEvent.click(screen.getByTestId('media-bulk-mode-toggle'))
  await screen.findByTestId('media-bulk-toolbar')
}

const toggleBulkSelection = (id: string | number) => {
  fireEvent.click(screen.getByTestId(`result-${id}`))
}

const selectBulkItems = async (...ids: Array<string | number>) => {
  ids.forEach((id) => {
    toggleBulkSelection(id)
  })
  await waitFor(() => {
    expect(screen.getByTestId('media-bulk-delete')).not.toBeDisabled()
  })
}

describe('ViewMediaPage stage 14 bulk actions baseline', () => {
  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  beforeEach(() => {
    mocks.owner = 'alice'
    mocks.milestoneScope = undefined
    mocks.mobile = false
    mocks.storageFailure = false
    mocks.transferStudyPack.mockReset()
    mocks.queryData = [
      {
        kind: 'media',
        id: 1,
        title: 'Doc 1',
        keywords: ['alpha'],
        raw: {},
        meta: { type: 'pdf' }
      },
      {
        kind: 'media',
        id: 2,
        title: 'Doc 2',
        keywords: [],
        raw: {},
        meta: { type: 'audio' }
      }
    ]
    mocks.refetch.mockReset()
    mocks.refetch.mockResolvedValue({ data: mediaSearchPageFixture(mocks.queryData) })
    mocks.getSetting.mockReset()
    mocks.getSetting.mockResolvedValue(undefined)
    mocks.setSetting.mockReset()
    mocks.clearSetting.mockReset()
    mocks.messageSuccess.mockReset()
    mocks.messageError.mockReset()
    mocks.messageWarning.mockReset()
    mocks.showUndoNotification.mockReset()
    mocks.setChatMode.mockReset()
    mocks.setSelectedKnowledge.mockReset()
    mocks.setRagMediaIds.mockReset()
    mocks.downloadBlob.mockReset()
    mocks.bgRequest.mockReset()
    mocks.bgRequest.mockImplementation(async (request: { path?: string; method?: string; body?: { keywords: string[]; mode: string } }) => {
      const path = String(request?.path || '')
      if (path === '/api/v1/media/capabilities') {
        return { can_delete: true }
      }
      if (request?.method === 'GET' && path.startsWith('/api/v1/media/?')) {
        return {
          items: mocks.queryData,
          pagination: {
            total_items: mocks.queryData.length
          }
        }
      }
      if (path.startsWith('/api/v1/media/keywords')) {
        return { keywords: [] }
      }
      if (request?.method === 'DELETE' && path.startsWith('/api/v1/media/')) {
        return { ok: true }
      }
      if (request?.method === 'PATCH' && /^\/api\/v1\/media\/\d+\/keywords$/.test(path)) {
        const id = Number(path.split('/')[4])
        const item = mocks.queryData.find(row => row.id === id)
        const keywords = Array.from(new Set([...(item?.keywords || []), ...(request.body?.keywords || [])]))
        return { media_id: id, keywords }
      }
      if (request?.method === 'PUT' && path.startsWith('/api/v1/media/')) {
        return { ok: true }
      }
      if (request?.method === 'GET' && path.startsWith('/api/v1/media/')) {
        const id = Number(path.split('/').pop() || 0)
        return { media_id: id, content: { text: `content-${id}` }, source: { title: `Doc ${id}` } }
      }
      return {}
    })
  })

  it.each(['same-media', 'other-media', 'other-owner'])(
    'validates the Study Pack source after detail hydration: %s',
    async (change) => {
      let finishDetails!: (value: unknown) => void
      const details = new Promise((resolve) => {
        finishDetails = resolve
      })
      let finishAuthority!: () => void
      const authority = new Promise<void>((resolve) => {
        finishAuthority = resolve
      })
      const delivered = vi.fn()
      mocks.transferStudyPack.mockImplementation(async (acquire: () => unknown) => {
      await authority
      delivered(acquire())
    })
      const originalRequest = mocks.bgRequest.getMockImplementation()!
      mocks.bgRequest.mockImplementation((request: { path?: string; method?: string }) =>
      request.method === 'GET' && request.path === '/api/v1/media/2'
        ? details
        : originalRequest(request)
    )
      const view = renderMediaPage()
      fireEvent.click(screen.getByTestId('result-2'))
      await waitFor(() => expect(screen.getByTestId('mock-content-viewer')).toHaveTextContent('2'))
      fireEvent.click(screen.getByRole('button', { name: 'Create study pack' }))
      await waitFor(() => expect(mocks.transferStudyPack).toHaveBeenCalledOnce())
      await act(async () => { finishDetails({ media_id: 2, content: 'Hydrated text', keywords: ['hydrated'] }) })
      if (change === 'other-media') fireEvent.click(screen.getByTestId('result-1'))
      if (change === "other-owner") {
        mocks.owner = "bob"
        view.rerender(
          <MemoryRouter initialEntries={['/media']}>
            <Routes>
              <Route path='/media' element={<ViewMediaPage />} />
            </Routes>
          </MemoryRouter>
        )
      }
      await act(async () => { finishAuthority() })
      if (change === 'same-media') {
      expect(delivered).toHaveBeenCalledWith({ title: 'Doc 2', sourceItems: [{ sourceType: 'media', sourceId: '2', sourceTitle: 'Doc 2' }] })
      expect(mocks.messageError).not.toHaveBeenCalled()
    } else {
      expect(delivered).not.toHaveBeenCalled()
      expect(mocks.messageError).toHaveBeenCalledWith(expect.stringContaining('source account or selection changed'))
    }
    }
  )

  it.each([false, true])(
    'offers actual version-bound Note recovery after confirmation, mixed=%s',
    async (mixed) => {
    mocks.queryData = mixed ? [mocks.queryData[0], { ...mocks.queryData[0], kind: 'note' }] : [{ ...mocks.queryData[0], kind: 'note' }]
    const original = mocks.bgRequest.getMockImplementation()!
    mocks.bgRequest.mockImplementation(async (request: { path?: string; method?: string; body?: { keywords: string[]; mode: string } }) => {
      if (request.path === '/api/v1/notes/1' && request.method === 'GET') return { version: 7 }
      return original(request)
    })
    renderMediaPage()
    await enableBulkMode()
    fireEvent.click(screen.getByRole('button', { name: 'Select this page' }))
    fireEvent.click(screen.getByTestId('media-bulk-delete'))
    fireEvent.click(await screen.findByRole('button', { name: 'Move to trash' }))
    const restore = await screen.findByRole('button', { name: 'Restore 1 note' })
    expect(Boolean(screen.queryByRole('button', { name: 'Open Trash' }))).toBe(mixed)
    fireEvent.click(restore)
    await waitFor(() => expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/v1/notes/1/restore?expected_version=8', method: 'POST', headers: expect.objectContaining({ 'X-TLDW-Expected-User-ID': 'alice' }), servicePromptConfig: expect.objectContaining({ expectedUserId: 'alice' }), abortSignal: expect.any(AbortSignal) })))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Restore 1 note' })).not.toBeInTheDocument())
  }
  )

  it('keeps failed Note restores available and retries only the failed Note', async () => {
    mocks.queryData = mocks.queryData.map((item) => ({
      ...item,
      kind: "note"
    }))
    const original = mocks.bgRequest.getMockImplementation()!
    let failSecond = true
    mocks.bgRequest.mockImplementation(async (request: { path?: string; method?: string; body?: { keywords: string[]; mode: string } }) => {
      if (request.method === 'GET' && request.path?.startsWith('/api/v1/notes/')) return { version: 7 }
      if (request.path === '/api/v1/notes/2/restore?expected_version=8' && failSecond) throw new Error('Conflict')
      return original(request)
    })
    renderMediaPage()
    await enableBulkMode()
    fireEvent.click(screen.getByRole('button', { name: 'Select this page' }))
    fireEvent.click(screen.getByTestId('media-bulk-delete'))
    fireEvent.click(await screen.findByRole('button', { name: 'Move to trash' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Restore 2 notes' }))
    const retry = await screen.findByRole('button', { name: 'Restore 1 note' })
    failSecond = false
    fireEvent.click(retry)
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Restore 1 note' })).not.toBeInTheDocument())
    expect(mocks.bgRequest.mock.calls.filter(([request]) => request.path?.includes('/restore?')).map(([request]) => request.path)).toEqual(['/api/v1/notes/1/restore?expected_version=8', '/api/v1/notes/2/restore?expected_version=8', '/api/v1/notes/2/restore?expected_version=8'])
  })

  it('explains which selected kinds Open selection reviews', async () => {
    mocks.queryData.push({ id: 1, kind: 'note', title: 'Note with matching raw ID', raw: {}, keywords: [] })
    renderMediaPage()
    await enableBulkMode()
    fireEvent.click(screen.getByRole('button', { name: 'Select this page' }))
    expect(screen.getByTestId('media-bulk-toolbar')).toHaveTextContent('3 selected')
    expect(screen.getByTestId('media-bulk-toolbar')).toHaveTextContent('Review opens Media only; Notes stay selected.')
    expect(screen.getByRole('button', { name: 'Open selection' })).toBeEnabled()
  })

  it('retains selection actions when a refreshed current page becomes empty', async () => {
    const view = renderMediaPage()
    await enableBulkMode()
    await selectBulkItems(1, 2)
    mocks.queryData = []
    mocks.refetch.mockResolvedValue({ data: mediaSearchPageFixture([]) })
    view.rerender(
      <MemoryRouter initialEntries={['/media']}>
        <Routes>
          <Route path='/media' element={<ViewMediaPage />} />
        </Routes>
      </MemoryRouter>
    )
    await waitFor(() => expect(screen.queryByTestId('result-1')).not.toBeInTheDocument())
    expect(screen.getByTestId('media-bulk-toolbar')).toHaveTextContent('2 selected')
    expect(screen.getByRole('button', { name: 'Open selection' })).toBeEnabled()
    fireEvent.click(screen.getByTestId('media-bulk-export'))
    expect(mocks.downloadBlob).toHaveBeenCalledOnce()
  })

  it('preserves the mobile query and selection when opening Content and returning to Results', async () => {
    mocks.mobile = true
    renderMediaPage()
    fireEvent.change(screen.getByTestId('search-bar'), { target: { value: 'saved query' } })
    screen.getByTestId('result-2').focus()
    fireEvent.click(screen.getByTestId('result-2'))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Results' })).toHaveFocus())
    expect(screen.getByTestId('inspector-results-view')).not.toBeVisible()
    expect(screen.getByTestId('inspector-content-view')).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'Results' }))
    await waitFor(() => expect(screen.getByTestId('result-2')).toHaveFocus())
    expect(screen.getByTestId('inspector-results-view')).toBeVisible()
    expect(screen.getByTestId('search-bar')).toHaveValue('saved query')
    await enableBulkMode()
    await selectBulkItems(1, 2)
    const toolbar = screen.getByTestId('media-bulk-toolbar')
    expect(toolbar).toHaveTextContent('2 selected')
    expect(screen.getByTestId('inspector-filter-controls').contains(toolbar)).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Content' }))
    fireEvent.click(screen.getByRole('button', { name: 'Results' }))
    expect(toolbar).toHaveTextContent('2 selected')
    expect(screen.getByText('Review a batch')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(screen.queryByText('Review a batch')).not.toBeInTheDocument()
  })

  it('opens a mobile permalink on the Content tab once the account scope resolves', async () => {
    mocks.mobile = true
    mocks.milestoneScope = null
    const tree = () => (
      <MemoryRouter initialEntries={['/media?id=2']}>
        <Routes>
          <Route path="/media" element={<ViewMediaPage />} />
        </Routes>
      </MemoryRouter>
    )
    const view = render(tree())
    await screen.findByTestId('inspector-content-view')
    mocks.milestoneScope = 'alice'
    view.rerender(tree())
    await waitFor(() => expect(screen.getByTestId('inspector-content-view')).toBeVisible())
    expect(screen.getByTestId('inspector-results-view')).not.toBeVisible()
    expect(screen.getByRole('button', { name: 'Content' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('returns a phone to Results when another account replaces the current one', async () => {
    mocks.mobile = true
    mocks.milestoneScope = 'alice'
    const tree = () => (
      <MemoryRouter initialEntries={['/media?id=2']}>
        <Routes>
          <Route path="/media" element={<ViewMediaPage />} />
        </Routes>
      </MemoryRouter>
    )
    const view = render(tree())
    await waitFor(() => expect(screen.getByTestId('inspector-content-view')).toBeVisible())
    mocks.milestoneScope = 'bob'
    view.rerender(tree())
    await waitFor(() => expect(screen.getByTestId('inspector-results-view')).toBeVisible())
  })

  it('announces the result count and skips from search straight to the results (2026-12-11 review F12)', async () => {
    renderMediaPage()

    const count = await screen.findByText(/^Showing \d+ of \d+ items$/)
    expect(count.closest('[aria-live="polite"]')).not.toBeNull()

    fireEvent.click(screen.getByRole('link', { name: 'Skip to results' }))
    expect(document.activeElement).toBe(screen.getByRole('region', { name: 'Results' }))
  })

  it('offers Open Trash after a confirmed partial move and retains the failed selection', async () => {
    const original = mocks.bgRequest.getMockImplementation()!
    mocks.bgRequest.mockImplementation((request: { path?: string; method?: string }) => {
      if (request.method === 'DELETE' && request.path === '/api/v1/media/2') return Promise.reject(new Error('Unavailable'))
      return original(request)
    })
    renderMediaPage()
    await enableBulkMode()
    await selectBulkItems(1, 2)
    fireEvent.click(screen.getByTestId('media-bulk-delete'))
    fireEvent.click(await screen.findByRole('button', { name: 'Move to trash' }))
    expect(await screen.findByRole('button', { name: 'Open Trash' })).toBeInTheDocument()
    expect(screen.getByTestId('media-bulk-toolbar')).toHaveTextContent('1 selected')
    expect(screen.getByTestId('toggle-selected-2')).toHaveAttribute('aria-pressed', 'true')
    expect(mocks.messageWarning).toHaveBeenCalledWith('Moved 1 item(s) to trash, 1 failed.')
  })

  it('asks before trash, cancels without requests and exposes labeled export and Add media', async () => {
    renderMediaPage()
    expect(screen.getByRole('button', { name: 'Add media' })).toBeInTheDocument()
    await enableBulkMode()
    await selectBulkItems(1, 2)
    fireEvent.click(screen.getByText('Tags, collections and export'))
    expect(screen.getByRole('combobox', { name: 'Export format' })).toBeInTheDocument()
    fireEvent.click(screen.getByTestId('media-bulk-delete'))
    expect(await screen.findByRole('dialog')).toHaveTextContent('Move 2 items to trash')
    expect(mocks.bgRequest.mock.calls.filter(([request]) => request.method === 'DELETE')).toHaveLength(0)
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => {
      const closing = screen.queryByRole('dialog')
      if (closing) expect(closing).toHaveClass('ant-zoom-leave')
      else expect(closing).not.toBeInTheDocument()
    })
    expect(mocks.bgRequest.mock.calls.filter(([request]) => request.method === 'DELETE')).toHaveLength(0)
  })

  it('deletes selected items in bulk mode', async () => {
    renderMediaPage()

    await enableBulkMode()
    await selectBulkItems(1, 2)
    fireEvent.click(screen.getByTestId('media-bulk-delete'))
    fireEvent.click(await screen.findByRole('button', { name: 'Move to trash' }))

    await waitFor(() => {
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({ path: '/api/v1/media/1', method: 'DELETE' })
      )
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({ path: '/api/v1/media/2', method: 'DELETE' })
      )
    })

    expect(mocks.messageSuccess).toHaveBeenCalledWith(
      expect.stringContaining('Moved')
    )
  })

  it("shows imports before results and keeps library stats in bottom tools", () => {
    renderMediaPage()

    const resultsList = screen.getByTestId('results-list')
    const bottomUtilities = screen.getByTestId('media-sidebar-bottom-utilities')
    fireEvent.click(screen.getByTestId('media-library-tools-toggle'))
    const ingestJobsPanel = screen.findByTestId('media-ingest-jobs-panel')
    const libraryStatsPanel = screen.findByTestId('media-library-stats-panel')

    return Promise.all([ingestJobsPanel, libraryStatsPanel]).then(
      ([resolvedIngestJobsPanel, resolvedLibraryStatsPanel]) => {
        expect(
          resultsList.compareDocumentPosition(bottomUtilities) & Node.DOCUMENT_POSITION_FOLLOWING
        ).toBeTruthy()
        expect(
          bottomUtilities.contains(resolvedIngestJobsPanel) ? 1 : 0
        ).toBeFalsy()
        expect(
          resultsList.compareDocumentPosition(resolvedIngestJobsPanel) &
            Node.DOCUMENT_POSITION_PRECEDING
        ).toBeTruthy()
        expect(
          resolvedIngestJobsPanel.compareDocumentPosition(resolvedLibraryStatsPanel) &
            Node.DOCUMENT_POSITION_FOLLOWING
        ).toBeTruthy()
      }
    )
  })

  it('adds keywords in bulk mode for selected media items', async () => {
    renderMediaPage()

    await enableBulkMode()
    await selectBulkItems(1)
    fireEvent.change(screen.getByTestId('media-bulk-keywords-input'), {
      target: { value: 'beta, gamma' }
    })
    fireEvent.click(screen.getByTestId('media-bulk-tag'))

    await waitFor(() => {
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: '/api/v1/media/1/keywords',
          method: 'PATCH',
          body: { keywords: ['beta', 'gamma'], mode: 'add' }
        })
      )
    })
  })

  it('exports selected items via download blob', async () => {
    renderMediaPage()

    await enableBulkMode()
    await selectBulkItems(1)
    fireEvent.click(screen.getByTestId('media-bulk-export'))

    await waitFor(() => {
      expect(mocks.downloadBlob).toHaveBeenCalledTimes(1)
    })

    const [blob, filename] = mocks.downloadBlob.mock.calls[0] as [Blob, string]
    expect(filename).toContain('media-bulk-export-')
    expect(filename.endsWith('.json')).toBe(true)
    await expect(blob.text()).resolves.toContain('"id": 1')
  })

  it('B08 creates an empty collection, edits its metadata and deletes only the collection', async () => {
    mocks.queryData = []
    renderMediaPage()
    fireEvent.click(screen.getByRole('button', { name: 'Manage collections' }))
    expect(screen.getByRole('combobox', { name: 'Managed collection' })).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Collection name'), { target: { value: 'Rowan research' } })
    fireEvent.change(screen.getByLabelText('Collection description'), { target: { value: 'Observatory sources' } })
    fireEvent.click(screen.getByRole('button', { name: 'Create collection' }))
    await screen.findByText('0 saved references')
    expect(screen.getByLabelText('Collection name')).toHaveValue('Rowan research')
    fireEvent.change(screen.getByLabelText('Collection name'), { target: { value: 'Revised Rowan' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save collection' }))
    await waitFor(() => expect(within(screen.getByRole('dialog')).getByRole('option', { name: 'Revised Rowan (0)' })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: 'Delete collection' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Delete collection only' }))
    await waitFor(() => expect(within(screen.getByRole('dialog')).queryByRole('option', { name: 'Revised Rowan (0)' })).not.toBeInTheDocument())
    expect(mocks.bgRequest.mock.calls.filter(([request]) => request.method === 'DELETE')).toEqual([])
  })

  it('B08 keeps a failed collection save out of the displayed membership count', async () => {
    renderMediaPage()
    fireEvent.click(screen.getByRole('button', { name: 'Manage collections' }))
    fireEvent.change(screen.getByLabelText('Collection name'), { target: { value: 'Cannot persist' } })
    mocks.storageFailure = true
    fireEvent.click(screen.getByRole('button', { name: 'Create collection' }))
    await waitFor(() => expect(mocks.messageError).toHaveBeenCalled())
    expect(within(screen.getByRole('dialog')).queryByRole('option', { name: 'Cannot persist (0)' })).not.toBeInTheDocument()
    expect(screen.getByLabelText('Collection name')).toHaveValue('Cannot persist')
  })

  it('B08 removes membership without deleting the source and prevents duplicate references', async () => {
    renderMediaPage()
    await enableBulkMode()
    await selectBulkItems(1, 2)
    fireEvent.change(screen.getByTestId('media-bulk-collection-name'), { target: { value: 'Retained sources' } })
    fireEvent.click(screen.getByTestId('media-bulk-add-collection'))
    await waitFor(() => expect(screen.getByRole('option', { name: 'Retained sources (2)' })).toBeInTheDocument())
    fireEvent.click(screen.getByTestId('media-bulk-add-collection'))
    fireEvent.click(screen.getByRole('button', { name: 'Manage collections' }))
    await screen.findByText('2 saved references')
    fireEvent.click(screen.getByRole('button', { name: 'Remove media:1 from collection' }))
    await screen.findByText('1 saved reference')
    expect(within(screen.getByRole('dialog')).getByRole('option', { name: 'Retained sources (1)' })).toBeInTheDocument()
    expect(mocks.bgRequest.mock.calls.filter(([request]) => request.method === 'DELETE')).toEqual([])
  })

  it('counts only visible collection members in the footer and restores the full count when cleared', async () => {
    renderMediaPage()
    expect(screen.getByText('2 of 2 results')).toBeInTheDocument()
    await enableBulkMode()
    await selectBulkItems(1)
    fireEvent.change(screen.getByTestId('media-bulk-collection-name'), {
      target: { value: 'Visible member count' }
    })
    fireEvent.click(screen.getByTestId('media-bulk-add-collection'))
    await waitFor(() => {
      expect(screen.queryByTestId('result-2')).not.toBeInTheDocument()
      expect(screen.getByText('1 of 2 results')).toBeInTheDocument()
    })
    fireEvent.change(screen.getByTestId('media-collection-filter'), {
      target: { value: '' }
    })
    expect(screen.getByTestId('result-2')).toBeInTheDocument()
    expect(screen.getByText('2 of 2 results')).toBeInTheDocument()
  })

  it('creates a collection from bulk selection and opens it in multi-review', async () => {
    renderMediaPage()

    await enableBulkMode()
    await selectBulkItems(1)
    fireEvent.change(screen.getByTestId('media-bulk-collection-name'), {
      target: { value: 'Reading sprint' }
    })
    fireEvent.click(screen.getByTestId('media-bulk-add-collection'))

    await waitFor(() => {
      expect(screen.getByTestId('media-collection-filter')).toBeInTheDocument()
    })

    // Active collection filter should keep only selected collection members visible.
    expect(screen.getByTestId('result-1')).toBeInTheDocument()
    expect(screen.queryByTestId('result-2')).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId('media-collection-open-multi'))

    await waitFor(() => {
      expect(mocks.setSetting).toHaveBeenCalledWith(
        MEDIA_REVIEW_SELECTION_SETTING,
        ['1']
      )
    })
  })

  it('keeps the Inspector bulk selection after opening it in Compare and returning', async () => {
    mocks.setSetting.mockResolvedValue(undefined)
    renderMediaPage()
    await enableBulkMode()
    await selectBulkItems(1, 2)

    fireEvent.click(screen.getByTestId('media-bulk-open-multi'))
    await screen.findByTestId('media-compare-view')
    fireEvent.click(screen.getByTestId('media-view-mode-inspector'))

    await waitFor(() => expect(screen.getByTestId('media-bulk-toolbar')).toHaveTextContent('2 selected'))
  })

  it('merges selection into an existing collection and filters by combined members', async () => {
    renderMediaPage()

    await enableBulkMode()

    await selectBulkItems(1)
    fireEvent.change(screen.getByTestId('media-bulk-collection-name'), {
      target: { value: 'Reading sprint' }
    })
    fireEvent.click(screen.getByTestId('media-bulk-add-collection'))

    await waitFor(() => {
      expect(screen.queryByTestId('result-2')).not.toBeInTheDocument()
    })

    fireEvent.change(screen.getByTestId('media-collection-filter'), {
      target: { value: '' }
    })

    await selectBulkItems(2)
    fireEvent.change(screen.getByTestId('media-bulk-collection-name'), {
      target: { value: 'Reading sprint' }
    })
    fireEvent.click(screen.getByTestId('media-bulk-add-collection'))

    await waitFor(() => {
      expect(screen.getByTestId('result-1')).toBeInTheDocument()
      expect(screen.getByTestId('result-2')).toBeInTheDocument()
    })
  })

  it('keeps bulk keyword tagging scoped to the active collection filter', async () => {
    renderMediaPage()

    await enableBulkMode()

    await selectBulkItems(1)
    fireEvent.change(screen.getByTestId('media-bulk-collection-name'), {
      target: { value: 'Tag scope' }
    })
    fireEvent.click(screen.getByTestId('media-bulk-add-collection'))

    await waitFor(() => {
      expect(screen.queryByTestId('result-2')).not.toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId('media-bulk-select-all'))
    fireEvent.change(screen.getByTestId('media-bulk-keywords-input'), {
      target: { value: 'only-active' }
    })
    fireEvent.click(screen.getByTestId('media-bulk-tag'))

    await waitFor(() => {
      expect(mocks.bgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: '/api/v1/media/1/keywords',
          method: 'PATCH',
          body: { keywords: ['only-active'], mode: 'add' }
        })
      )
    })

    expect(mocks.bgRequest).not.toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/v1/media/2/keywords',
        method: 'PATCH',
        body: expect.any(Object)
      })
    )
  })
})
