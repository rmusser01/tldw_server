import React from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import NotesManagerPage from '../NotesManagerPage'

const notesConnectionConfig = {
  serverUrl: 'https://notes.example.test',
  authMode: 'multi-user' as const,
  accessToken: 'test-access-token'
}

vi.mock('@/hooks/useCanonicalConnectionConfig', () => ({
  useCanonicalConnectionConfig: () => ({
    config: notesConnectionConfig,
    loading: false,
    authorityLoading: false
  })
}))

vi.mock('@/services/tldw/TldwAuth', () => ({
  tldwAuth: {
    getCurrentUser: vi.fn(async () => ({ id: 1, is_active: true }))
  }
}))

vi.mock('@/components/Notes/hooks/useNotesGraphAuthorityScope', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/components/Notes/hooks/useNotesGraphAuthorityScope')>()
  return {
    ...actual,
    useNotesGraphAuthorityScope: () =>
      actual.createNotesGraphAuthorityScope(notesConnectionConfig.serverUrl, 1)
  }
})

const {
  mockBgRequest,
  mockMessageSuccess,
  mockMessageError,
  mockMessageWarning,
  mockMessageInfo,
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting
} = vi.hoisted(() => {
  return {
    mockBgRequest: vi.fn(),
    mockMessageSuccess: vi.fn(),
    mockMessageError: vi.fn(),
    mockMessageWarning: vi.fn(),
    mockMessageInfo: vi.fn(),
    mockNavigate: vi.fn(),
    mockConfirmDanger: vi.fn(),
    mockGetSetting: vi.fn(),
    mockClearSetting: vi.fn()
  }
})

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === 'string') return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock('react-router-dom', () => ({
  useNavigate: () => mockNavigate
}))

vi.mock('@/services/background-proxy', () => ({
  bgRequest: mockBgRequest
}))

vi.mock('@/hooks/useServerOnline', () => ({
  useServerOnline: () => true
}))

vi.mock('@/context/demo-mode', () => ({
  useDemoMode: () => ({ demoEnabled: false })
}))

vi.mock('@/hooks/useServerCapabilities', () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: true },
    loading: false
  })
}))

vi.mock('@/components/Common/confirm-danger', () => ({
  useConfirmDanger: () => mockConfirmDanger
}))

vi.mock('@/hooks/useAntdMessage', () => ({
  useAntdMessage: () => ({
    success: mockMessageSuccess,
    error: mockMessageError,
    warning: mockMessageWarning,
    info: mockMessageInfo
  })
}))

vi.mock('@/services/note-keywords', () => ({
  getAllNoteKeywordStats: vi.fn(async () => []),
  searchNoteKeywords: vi.fn(async () => [])
}))

vi.mock('@/store/option', () => ({
  useStoreMessageOption: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setHistory: vi.fn(),
      setMessages: vi.fn(),
      setHistoryId: vi.fn(),
      setServerChatId: vi.fn(),
      setServerChatState: vi.fn(),
      setServerChatTopic: vi.fn(),
      setServerChatClusterId: vi.fn(),
      setServerChatSource: vi.fn(),
      setServerChatExternalRef: vi.fn()
    })
}))

vi.mock('@/services/settings/registry', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/services/settings/registry')>()
  return {
    ...actual,
    getSetting: mockGetSetting,
    clearSetting: mockClearSetting
  }
})

vi.mock('@/services/tldw/TldwApiClient', () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getChat: vi.fn(async () => null),
    listChatMessages: vi.fn(async () => []),
    getCharacter: vi.fn(async () => null)
  }
}))

vi.mock('@/components/Common/MarkdownPreview', () => ({
  MarkdownPreview: ({ content }: { content: string }) => (
    <div data-testid='markdown-preview-content'>{content}</div>
  )
}))

vi.mock('@/components/Notes/NotesListPanel', () => ({
  default: () => <div data-testid='notes-list-panel' />
}))

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage />
    </QueryClientProvider>
  )
}

const saveSeedNote = async () => {
  fireEvent.change(screen.getByPlaceholderText('Title'), {
    target: { value: 'Seed note' }
  })
  fireEvent.change(screen.getByPlaceholderText('Write your note here... (Markdown supported)'), {
    target: { value: 'Seed content' }
  })
  fireEvent.click(screen.getByTestId('notes-save-button'))
  await waitFor(() => {
    expect(screen.getByTestId('notes-editor-revision-meta')).toHaveTextContent('Version 1')
  })
}

// Connections load on demand: the section must be opened before links render.
const openConnections = async () => {
  fireEvent.click(screen.getByTestId('notes-section-connections-toggle'))
  await screen.findByTestId('notes-graph-relation-panels')
}

describe('NotesManagerPage stage 6 manual link management', () => {
  beforeEach(() => {
    // These tests read the Inspector: start with it open, as a user who opened it once (R2-WRI-04).
    localStorage.setItem("notes-inspector-open", "true")
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
  })

  it('creates and removes manual links with graph refresh', async () => {
    let relationMode: 'empty' | 'linked' = 'empty'

    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || '')
      const method = String(request.method || 'GET').toUpperCase()

      if (path.startsWith('/api/v1/notes/?')) {
        return {
          items: [
            { id: 'note-a', title: 'Seed note', content: 'Seed content', version: 1 },
            { id: 'note-e', title: 'Untitled note (1)', content: '', version: 1 },
            { id: 'note-c', title: '   ', content: '', version: 1 },
            { id: 'note-d', title: '', content: '', version: 1 },
            { id: 'note-b', title: 'Target note', content: 'Target content', version: 1 }
          ],
          pagination: { total_items: 5, total_pages: 1 }
        }
      }
      if (path === '/api/v1/notes/' && method === 'POST') {
        return { id: 'note-a', version: 1, last_modified: '2026-02-18T10:00:00.000Z' }
      }
      if (path === '/api/v1/notes/note-a' && method === 'GET') {
        return {
          id: 'note-a',
          title: 'Seed note',
          content: 'Seed content',
          metadata: { keywords: [] },
          version: 1,
          last_modified: '2026-02-18T10:00:00.000Z'
        }
      }
      if (path.startsWith('/api/v1/notes/note-a/neighbors')) {
        const edges =
          relationMode === 'linked'
            ? [{ id: 'e:link1', source: 'note-a', target: 'note-d', type: 'manual', directed: false }]
            : []
        return {
          nodes: [
            { id: 'note-a', type: 'note', label: 'Seed note' },
            { id: 'note-d', type: 'note', label: '  ' }
          ],
          edges
        }
      }
      if (path === '/api/v1/notes/note-a/links' && method === 'POST') {
        relationMode = 'linked'
        return {
          status: 'created',
          edge: { edge_id: 'link1', from_note_id: 'note-a', to_note_id: 'note-d' }
        }
      }
      if (path === '/api/v1/notes/links/e%3Alink1' && method === 'DELETE') {
        relationMode = 'empty'
        return { deleted: true, edge_id: 'link1' }
      }
      return {}
    })

    renderPage()
    await saveSeedNote()
    await openConnections()

    const targetContainer = screen.getByTestId('notes-manual-link-target-select')
    expect(within(targetContainer).getByRole('combobox', { name: 'Select a note to link' })).toBeEnabled()
    const targetContent = targetContainer.querySelector('.ant-select-content') || targetContainer
    fireEvent.mouseDown(targetContent)
    await waitFor(() => {
      const options = within(screen.getByRole('listbox')).getAllByRole('option')
      expect(options.map(el => el.textContent)).toEqual([
        'Target note', 'Untitled note (2)', 'Untitled note (3)', 'Untitled note (1)'
      ])
      fireEvent.click(screen.getByRole('option', { name: 'Untitled note (3)' }))
    })
    fireEvent.click(screen.getByTestId('notes-manual-link-add'))

    await waitFor(() => {
      const called = mockBgRequest.mock.calls.some(([request]) => {
        const path = String(request?.path || '')
        const method = String(request?.method || '').toUpperCase()
        return path === '/api/v1/notes/note-a/links' && method === 'POST' && request.body.to_note_id === 'note-d'
      })
      expect(called).toBe(true)
    })
    expect(mockMessageSuccess).toHaveBeenCalledWith('Manual link created')

    expect(await screen.findByTestId('notes-manual-links-list')).toHaveTextContent('Untitled note')

    fireEvent.click(screen.getByTestId('notes-manual-link-remove-e_link1'))

    await waitFor(() => {
      const called = mockBgRequest.mock.calls.some(([request]) => {
        const path = String(request?.path || '')
        const method = String(request?.method || '').toUpperCase()
        return path === '/api/v1/notes/links/e%3Alink1' && method === 'DELETE'
      })
      expect(called).toBe(true)
    })
    expect(mockMessageSuccess).toHaveBeenCalledWith('Manual link removed')
    expect(await screen.findByTestId('notes-manual-links-empty')).toHaveTextContent(
      'No manual links yet.'
    )
  })

  it.each([
    [409, 'warning', 'Manual link already exists'],
    [403, 'error', 'Could not create the manual link. Your account does not have permission for this action.']
  ] as const)('explains a manual link failure (HTTP %i) without mutating local state', async (status, kind, copy) => {
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || '')
      const method = String(request.method || 'GET').toUpperCase()

      if (path.startsWith('/api/v1/notes/?')) {
        return {
          items: [
            { id: 'note-a', title: 'Seed note', content: 'Seed content', version: 1 },
            { id: 'note-b', title: 'Target note', content: 'Target content', version: 1 }
          ],
          pagination: { total_items: 2, total_pages: 1 }
        }
      }
      if (path === '/api/v1/notes/' && method === 'POST') {
        return { id: 'note-a', version: 1, last_modified: '2026-02-18T10:00:00.000Z' }
      }
      if (path === '/api/v1/notes/note-a' && method === 'GET') {
        return {
          id: 'note-a',
          title: 'Seed note',
          content: 'Seed content',
          metadata: { keywords: [] },
          version: 1,
          last_modified: '2026-02-18T10:00:00.000Z'
        }
      }
      if (path.startsWith('/api/v1/notes/note-a/neighbors')) {
        return {
          nodes: [
            { id: 'note-a', type: 'note', label: 'Seed note' },
            { id: 'note-b', type: 'note', label: 'Target note' }
          ],
          edges: []
        }
      }
      if (path === '/api/v1/notes/note-a/links' && method === 'POST') {
        throw { status, message: 'link_error (POST /api/v1/notes/note-a/links)' }
      }
      return {}
    })

    renderPage()
    await saveSeedNote()
    await openConnections()

    const targetContainer2 = screen.getByTestId('notes-manual-link-target-select')
    const targetContent2 = targetContainer2.querySelector('.ant-select-content') || targetContainer2
    fireEvent.mouseDown(targetContent2)
    await waitFor(() => {
      const options = document.querySelectorAll('.ant-select-item-option')
      const match = Array.from(options).find(el => el.textContent === 'Target note')
      if (!match) throw new Error('Option "Target note" not found')
      fireEvent.click(match)
    })
    fireEvent.click(screen.getByTestId('notes-manual-link-add'))

    await waitFor(() => {
      expect(kind === 'warning' ? mockMessageWarning : mockMessageError).toHaveBeenCalledWith(copy)
    })
    expect(screen.getByTestId('notes-manual-links-empty')).toHaveTextContent('No manual links yet.')
  })

  it('marks manual links with unavailable targets instead of opening placeholder notes', async () => {
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || '')
      const method = String(request.method || 'GET').toUpperCase()

      if (path.startsWith('/api/v1/notes/?')) {
        return {
          items: [
            { id: 'note-a', title: 'Seed note', content: 'Seed content', version: 1 }
          ],
          pagination: { total_items: 1, total_pages: 1 }
        }
      }
      if (path === '/api/v1/notes/' && method === 'POST') {
        return { id: 'note-a', version: 1, last_modified: '2026-02-18T10:00:00.000Z' }
      }
      if (path === '/api/v1/notes/note-a' && method === 'GET') {
        return {
          id: 'note-a',
          title: 'Seed note',
          content: 'Seed content',
          metadata: { keywords: [] },
          version: 1,
          last_modified: '2026-02-18T10:00:00.000Z'
        }
      }
      if (path.startsWith('/api/v1/notes/note-a/neighbors')) {
        return {
          nodes: [
            { id: 'note-a', type: 'note', label: 'Seed note' }
          ],
          edges: [
            {
              id: 'e:missing-link',
              source: 'note-a',
              target: 'note-missing',
              type: 'manual',
              directed: false
            }
          ]
        }
      }
      return {}
    })

    renderPage()
    await saveSeedNote()
    await openConnections()

    const unavailableLink = await screen.findByTestId('notes-manual-link-e_missing-link')
    expect(unavailableLink).toHaveTextContent('Unavailable note')
    expect(screen.queryByRole('button', { name: 'Note note-missing' })).not.toBeInTheDocument()
    expect(screen.getByTestId('notes-manual-link-target-select')).toHaveClass('ant-select-disabled')
  })
})
