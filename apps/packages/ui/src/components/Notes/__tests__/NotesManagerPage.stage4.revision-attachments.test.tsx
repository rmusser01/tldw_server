import React from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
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
  mockBgUpload,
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
    mockBgUpload: vi.fn(),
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
      if (defaultValueOrOptions?.defaultValue) {
        return defaultValueOrOptions.defaultValue.replace(/\{\{(\w+)\}\}/g, (placeholder, name) =>
          String(defaultValueOrOptions[name] ?? placeholder)
        )
      }
      return key
    }
  })
}))

vi.mock('react-router-dom', () => ({
  useNavigate: () => mockNavigate
}))

vi.mock('@/services/background-proxy', () => ({
  // The extension hands requests to its background worker as messages, which
  // cannot carry FormData: the server gets no file. Fail the same way here.
  bgRequest: async (request: any, ...rest: unknown[]) => {
    if (request?.body instanceof FormData) throw new Error('FormData cannot reach the background worker')
    return mockBgRequest(request, ...rest)
  },
  bgUpload: mockBgUpload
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

vi.mock('@/store/tutorials', () => ({
  useTutorialStore: {
    getState: () => ({
      startTutorial: vi.fn(),
      endTutorial: vi.fn()
    })
  }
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

const renderPage = (sourceNoteId?: string) => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  const page = (note?: string) => (
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage sourceNoteId={note} />
    </QueryClientProvider>
  )
  const view = render(page(sourceNoteId))
  return { ...view, openNote: (note: string) => view.rerender(page(note)) }
}

const pngResponse = {
  file_name: 'diagram.png',
  original_file_name: 'diagram.png',
  content_type: 'image/png',
  url: '/api/v1/notes/22/attachments/diagram.png'
}
const diagramLink = '![diagram.png](/api/v1/notes/22/attachments/diagram.png)'
const noteBody = () =>
  screen.getByPlaceholderText('Write your note here... (Markdown supported)') as HTMLTextAreaElement

function chooseFiles(...files: File[]) {
  fireEvent.click(screen.getByTestId('notes-toolbar-attachment'))
  fireEvent.change(screen.getByTestId('notes-attachment-input'), { target: { files } })
}

async function openUploadedAttachments() {
  fireEvent.click(screen.getByTestId('notes-overflow-menu-button'))
  fireEvent.click(await screen.findByText('Insert uploaded attachment'))
  const dialog = within(await screen.findByRole('dialog'))
  expect(dialog.getByText('Insert uploaded attachment')).toBeInTheDocument()
  return dialog
}

const pendingUpload = () => {
  let resolve!: (value: typeof pngResponse) => void
  const promise = new Promise<typeof pngResponse>((done) => { resolve = done })
  return { promise, resolve }
}

const createCalls = () =>
  mockBgRequest.mock.calls.filter(([request]) => {
    const path = String(request?.path || '')
    const method = String(request?.method || 'GET').toUpperCase()
    return path === '/api/v1/notes/' && method === 'POST'
  })

describe('NotesManagerPage stage 4 revision and attachments groundwork', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    mockBgUpload.mockReset()
    mockBgUpload.mockResolvedValue(pngResponse)

    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || '')
      const method = String(request.method || 'GET').toUpperCase()

      if (path.startsWith('/api/v1/notes/?')) {
        return {
          items: [],
          pagination: { total_items: 0, total_pages: 1 }
        }
      }

      if (path === '/api/v1/notes/' && method === 'POST') {
        return { id: 22, version: 1, last_modified: '2026-02-18T10:00:00.000Z' }
      }

      if (path === '/api/v1/notes/22' && method === 'GET') {
        return {
          id: 22,
          title: 'Stage 4 note',
          content: 'Existing body',
          metadata: { keywords: [] },
          version: 1,
          last_modified: '2026-02-18T10:00:00.000Z'
        }
      }

      if (path === '/api/v1/notes/23' && method === 'GET') {
        return { id: 23, title: 'Other note', content: 'Other body', version: 1 }
      }

      if (path === '/api/v1/notes/22' && method === 'PUT') {
        return {
          id: 22,
          version: 2,
          last_modified: '2026-02-18T10:05:00.000Z'
        }
      }

      if (path === '/api/v1/notes/22/attachments' && method === 'GET') {
        return { note_id: '22', attachments: [pngResponse], count: 1 }
      }

      return {}
    })
  })

  it('shows version and last-saved metadata in the editor footer', async () => {
    renderPage()

    fireEvent.change(screen.getByPlaceholderText('Title'), {
      target: { value: 'Stage 4 note' }
    })
    fireEvent.change(screen.getByPlaceholderText('Write your note here... (Markdown supported)'), {
      target: { value: 'Existing body' }
    })

    fireEvent.click(screen.getByTestId('notes-save-button'))

    await waitFor(() => {
      expect(screen.getByTestId('notes-editor-revision-meta')).toHaveTextContent('Version 1')
    })
    expect(screen.getByTestId('notes-editor-revision-meta')).toHaveTextContent('Last saved')
  })

  it('uploads attachments and inserts markdown links for selected notes', async () => {
    renderPage()

    fireEvent.change(screen.getByPlaceholderText('Title'), {
      target: { value: 'Attachment note' }
    })
    fireEvent.change(screen.getByPlaceholderText('Write your note here... (Markdown supported)'), {
      target: { value: 'Body' }
    })
    fireEvent.click(screen.getByTestId('notes-save-button'))

    await waitFor(() => {
      expect(screen.getByTestId('notes-editor-revision-meta')).toHaveTextContent('Version 1')
    })

    const textarea = screen.getByPlaceholderText(
      'Write your note here... (Markdown supported)'
    ) as HTMLTextAreaElement
    textarea.setSelectionRange(textarea.value.length, textarea.value.length)

    const image = new File(['image-bytes'], 'diagram.png', { type: 'image/png' })
    chooseFiles(image)

    await waitFor(() => {
      expect(textarea.value).toContain(
        '![diagram.png](/api/v1/notes/22/attachments/diagram.png)'
      )
    })
    expect(mockMessageSuccess).toHaveBeenCalledWith(
      expect.stringContaining('Uploaded')
    )
    expect(mockMessageInfo).not.toHaveBeenCalledWith(
      expect.stringContaining('POST /api/v1/notes/{id}/attachments')
    )
    expect(mockBgUpload).toHaveBeenCalledWith(expect.objectContaining({
      path: '/api/v1/notes/22/attachments',
      directFile: image,
      fileFieldName: 'file',
      headers: { 'X-TLDW-Expected-User-ID': '1' },
      servicePromptConfig: expect.objectContaining({ serverUrl: 'https://notes.example.test', expectedUserId: 1 }),
      abortSignal: expect.any(AbortSignal)
    }))
    expect(await mockBgUpload.mock.calls[0][0].directFile.text()).toBe('image-bytes')
  })

  it('inserts a confirmed attachment after selected text without replacing it', async () => {
    renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    noteBody().setSelectionRange(0, 8)
    chooseFiles(new File(['image'], 'diagram.png', { type: 'image/png' }))
    await waitFor(() => expect(noteBody()).toHaveValue(`Existing${diagramLink} body`))
  })

  it('keeps edits made while a confirmed attachment is uploading', async () => {
    const upload = pendingUpload()
    mockBgUpload.mockReturnValueOnce(upload.promise)
    renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    noteBody().setSelectionRange(0, 8)
    chooseFiles(new File(['image'], 'diagram.png', { type: 'image/png' }))
    await waitFor(() => expect(mockBgUpload).toHaveBeenCalledTimes(1))
    fireEvent.change(noteBody(), { target: { value: 'Edited while uploading' } })

    await act(async () => upload.resolve(pngResponse))

    expect(noteBody()).toHaveValue(`Edited while uploading\n${diagramLink}`)
  })

  it('keeps successful links and explains rejected and unconfirmed files in a partial upload', async () => {
    mockBgUpload
      .mockResolvedValueOnce(pngResponse)
      .mockRejectedValueOnce(Object.assign(new Error('Internal size diagnostic'), { status: 413 }))
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))
    renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    chooseFiles(
      new File(['image'], 'diagram.png', { type: 'image/png' }),
      new File(['large'], 'large.txt'),
      new File(['unknown'], 'unknown.txt')
    )

    await waitFor(() => expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Uploaded one attachment.')))
    expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Choose a smaller file.'))
    expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('before uploading again.'))
    expect(mockMessageWarning).not.toHaveBeenCalledWith(expect.stringContaining('Internal size diagnostic'))
    expect(noteBody().value).toContain(diagramLink)
  })

  it('reports a stored file on the original note without inserting it into the new note', async () => {
    const upload = pendingUpload()
    mockBgUpload.mockReturnValueOnce(upload.promise)
    const view = renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    chooseFiles(new File(['image'], 'diagram.png', { type: 'image/png' }))
    await waitFor(() => expect(mockBgUpload).toHaveBeenCalledTimes(1))
    view.openNote('23')
    await waitFor(() => expect(noteBody()).toHaveValue('Other body'))

    await act(async () => upload.resolve(pngResponse))

    expect(noteBody()).toHaveValue('Other body')
    expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Stage 4 note'))
    expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Insert uploaded attachment'))
  })

  it('does not upload files chosen for a note after switching to another note', async () => {
    const view = renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    fireEvent.click(screen.getByTestId('notes-toolbar-attachment'))
    view.openNote('23')
    await waitFor(() => expect(noteBody()).toHaveValue('Other body'))

    await act(async () => {
      fireEvent.change(screen.getByTestId('notes-attachment-input'), {
        target: { files: [new File(['image'], 'diagram.png', { type: 'image/png' })] }
      })
    })

    expect(mockBgUpload).not.toHaveBeenCalled()
    expect(mockBgRequest.mock.calls.some(([request]) =>
      request.method === 'POST' && request.path.endsWith('/attachments')
    )).toBe(false)
  })

  it('keeps inspector attachments unavailable while a different note loads', async () => {
    const nextNote = { id: 23, title: 'Other note', content: 'Other body', version: 1 }
    let finishNoteRead!: (note: typeof nextNote) => void
    const pendingNote = new Promise<typeof nextNote>((resolve) => { finishNoteRead = resolve })
    const request = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation((options) =>
      options.path === '/api/v1/notes/23' && options.method === 'GET'
        ? pendingNote
        : request(options)
    )
    const view = renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    if (!screen.queryByTestId('notes-inspector-rail')) {
      fireEvent.click(screen.getByRole('button', { name: 'Toggle note inspector' }))
    }
    const attach = await screen.findByTestId('notes-attachments-upload')
    expect(attach).toBeEnabled()

    view.openNote('23')
    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: '/api/v1/notes/23',
      method: 'GET'
    })))
    expect(attach).toBeDisabled()
    fireEvent.click(attach)
    await act(async () => finishNoteRead(nextNote))
    expect(screen.getByTestId('notes-attachments-upload')).toBeEnabled()

    await act(async () => {
      fireEvent.change(screen.getByTestId('notes-attachment-input'), {
        target: { files: [new File(['image'], 'diagram.png', { type: 'image/png' })] }
      })
    })
    expect(mockBgUpload).not.toHaveBeenCalled()
    expect(noteBody()).toHaveValue('Other body')
  })

  it('aborts a pending upload and drops its completion when the account is retired', async () => {
    const upload = pendingUpload()
    mockBgUpload.mockReturnValueOnce(upload.promise)
    renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    chooseFiles(new File(['image'], 'diagram.png', { type: 'image/png' }))
    await waitFor(() => expect(mockBgUpload).toHaveBeenCalledTimes(1))
    const signal = mockBgUpload.mock.calls[0][0].abortSignal

    act(() => {
      window.dispatchEvent(new Event('tldw:auth-principal-changed'))
    })
    await act(async () => upload.resolve(pngResponse))

    expect(signal.aborted).toBe(true)
    expect(mockMessageSuccess).not.toHaveBeenCalled()
    expect(mockMessageWarning).not.toHaveBeenCalled()
    expect(mockMessageError).not.toHaveBeenCalled()
  })

  it('inserts a previously saved attachment through the note menu', async () => {
    renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    noteBody().setSelectionRange(noteBody().value.length, noteBody().value.length)
    const dialog = await openUploadedAttachments()
    fireEvent.click(await dialog.findByRole('button', { name: 'diagram.png' }))

    expect(noteBody().value).toContain(diagramLink)
    expect(mockBgUpload).not.toHaveBeenCalled()
    expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: '/api/v1/notes/22/attachments',
      method: 'GET',
      headers: { 'X-TLDW-Expected-User-ID': '1' }
    }))
  })

  it('offers Retry after a refused attachment list request', async () => {
    const original = mockBgRequest.getMockImplementation()!
    let refuseRead = true
    mockBgRequest.mockImplementation(async (request) => {
      if (refuseRead && request.path === '/api/v1/notes/22/attachments' && request.method === 'GET') {
        throw Object.assign(new Error('Private attachment list error'), { status: 403 })
      }
      return original(request)
    })
    renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    const dialog = await openUploadedAttachments()
    const error = await dialog.findByRole('alert')
    expect(error).toHaveTextContent('Could not load uploaded attachments. Your account does not have permission for this action.')
    expect(error).not.toHaveTextContent('Private attachment list error')
    expect(dialog.queryByText('No uploaded attachments.')).not.toBeInTheDocument()

    refuseRead = false
    fireEvent.click(dialog.getByRole('button', { name: 'Retry' }))

    expect(await dialog.findByRole('button', { name: 'diagram.png' })).toBeEnabled()
  })

  it('uses the canonical pages when the compatibility list exceeds its limit', async () => {
    const original = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async (request) => {
      const path = String(request.path)
      if (path === '/api/v1/notes/22/attachments') {
        throw Object.assign(new Error('Private pagination detail'), {
          status: 409, details: { detail: { error_code: 'notes_attachment_list_requires_pagination' } }
        })
      }
      if (path.startsWith('/api/v1/notes/22/attachments/canonical')) {
        const cursor = new URL(path, 'https://notes.example.test').searchParams.get('cursor')
        return cursor
          ? {
              items: [{ note_id: '22', file_name: 'report (1).pdf', original_file_name: 'Report.pdf', content_type: 'application/pdf' }],
              next_cursor: null,
              has_more: false
            }
          : { items: [{ note_id: '22', ...pngResponse }], next_cursor: 'next-page', has_more: true }
      }
      return original(request)
    })
    renderPage('22')
    await waitFor(() => expect(noteBody()).toHaveValue('Existing body'))
    const dialog = await openUploadedAttachments()
    expect(await dialog.findByRole('button', { name: 'diagram.png' })).toBeEnabled()
    fireEvent.click(dialog.getByRole('button', { name: 'Load more files' }))
    fireEvent.click(await dialog.findByRole('button', { name: 'Report.pdf' }))

    expect(noteBody().value).toContain('[Report.pdf](/api/v1/notes/22/attachments/report%20%281%29.pdf)')
    expect(screen.queryByText(/Private pagination detail/)).not.toBeInTheDocument()
  })

  it('saves inserted image attachment markdown with the backend version header', async () => {
    renderPage()

    fireEvent.change(screen.getByPlaceholderText('Title'), {
      target: { value: 'Attachment save note' }
    })
    fireEvent.change(screen.getByPlaceholderText('Write your note here... (Markdown supported)'), {
      target: { value: 'Body' }
    })
    fireEvent.click(screen.getByTestId('notes-save-button'))

    await waitFor(() => {
      expect(screen.getByTestId('notes-editor-revision-meta')).toHaveTextContent('Version 1')
    })

    const textarea = screen.getByPlaceholderText(
      'Write your note here... (Markdown supported)'
    ) as HTMLTextAreaElement
    textarea.setSelectionRange(textarea.value.length, textarea.value.length)

    const image = new File(['image-bytes'], 'diagram.png', { type: 'image/png' })
    chooseFiles(image)

    await waitFor(() => {
      expect(textarea.value).toContain(
        '![diagram.png](/api/v1/notes/22/attachments/diagram.png)'
      )
    })

    fireEvent.click(screen.getByTestId('notes-save-button'))

    await waitFor(() => {
      const updateCall = mockBgRequest.mock.calls.find(([request]) => {
        const path = String(request?.path || '')
        const method = String(request?.method || 'GET').toUpperCase()
        return path === '/api/v1/notes/22' && method === 'PUT'
      })
      expect(updateCall?.[0]?.headers).toMatchObject({
        'Content-Type': 'application/json',
        'expected-version': '1'
      })
      expect(updateCall?.[0]?.body?.content).toContain(
        '![diagram.png](/api/v1/notes/22/attachments/diagram.png)'
      )
    })
  })

  it('does not intercept native undo shortcuts', () => {
    renderPage()

    fireEvent.change(screen.getByPlaceholderText('Title'), {
      target: { value: 'Undo test' }
    })
    fireEvent.change(screen.getByPlaceholderText('Write your note here... (Markdown supported)'), {
      target: { value: 'Undo content' }
    })

    fireEvent.keyDown(window, { key: 'z', ctrlKey: true })
    fireEvent.keyDown(window, { key: 'z', metaKey: true })

    expect(createCalls()).toHaveLength(0)
  })
})
