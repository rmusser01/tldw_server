import React from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { isServicePromptRequestPath } from '@/services/tldw/service-prompt-scope-error'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import NotesManagerPage from '../NotesManagerPage'
import { getEditableCaretOffset } from '../notes-manager-utils'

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

const authorityState = vi.hoisted(() => ({ verified: true, online: true }))

vi.mock('@/components/Notes/hooks/useNotesGraphAuthorityScope', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/components/Notes/hooks/useNotesGraphAuthorityScope')>()
  return {
    ...actual,
    useNotesGraphAuthorityScope: () =>
      authorityState.verified ? actual.createNotesGraphAuthorityScope(notesConnectionConfig.serverUrl, 1) : null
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
  // The extension hands requests to its background worker as messages, which
  // cannot carry FormData: the server gets no file. Fail the same way here.
  bgRequest: async (request: any, ...rest: unknown[]) => {
    if (request?.body instanceof FormData) throw new Error('FormData cannot reach the background worker')
    return mockBgRequest(request, ...rest)
  },
  // Uploads reach the same fake server; `upload` keeps the file for assertions.
  bgUpload: async (init: any) => mockBgRequest({ path: init.path, method: init.method ?? 'POST', upload: init })
}))

vi.mock('@/hooks/useServerOnline', () => ({
  useServerOnline: () => authorityState.online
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
      startTutorial: vi.fn()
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
  default: ({ onSelectNote }: { onSelectNote: (id: number) => void }) => (
    <button data-testid="notes-open-button-22" onClick={() => onSelectNote(22)}>open 22</button>
  )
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

const EDITOR_PLACEHOLDER = 'Write your note here... (Markdown supported)'
const UPLOAD_MARKDOWN = '![diagram.png](/api/v1/notes/22/attachments/diagram.png)'
const PLACEHOLDER_PATTERN = /\[Uploading image… #[a-z0-9]{6}\]/

const uploadResult = {
  file_name: 'diagram.png',
  original_file_name: 'diagram.png',
  content_type: 'image/png',
  size_bytes: 11,
  uploaded_at: '2026-02-18T10:06:00.000Z',
  url: '/api/v1/notes/22/attachments/diagram.png'
}

let uploadImpl: () => Promise<unknown>
// GET returns what was last saved, like the real server.
let savedContent = 'Body'
let savedTitle = 'Paste note'
let createImpl: () => Promise<unknown>
let deleteImpl: () => Promise<unknown>
let tasksImpl: () => Promise<unknown>

const png = () => new File(['image-bytes'], 'image.png', { type: 'image/png' })

const pasteFiles = (el: Element, files: File[], text = '') =>
  fireEvent.paste(el, {
    clipboardData: {
      files,
      getData: (type: string) => (type === 'text/plain' ? text : ''),
      types: text ? ['text/plain', 'Files'] : ['Files']
    }
  })

const createCalls = () =>
  mockBgRequest.mock.calls.filter(
    ([request]) => request?.path === '/api/v1/notes/' && String(request?.method).toUpperCase() === 'POST'
  )

const noteDeleteCalls = () =>
  mockBgRequest.mock.calls.filter(
    ([request]) => String(request?.path).startsWith('/api/v1/notes/22?') && String(request?.method).toUpperCase() === 'DELETE'
  )

const noteUpdateCalls = () =>
  mockBgRequest.mock.calls.filter(
    ([request]) => request?.path === '/api/v1/notes/22' && String(request?.method).toUpperCase() === 'PUT'
  )

const uploadCalls = () =>
  mockBgRequest.mock.calls.filter(([request]) => {
    const path = String(request?.path || '')
    const method = String(request?.method || 'GET').toUpperCase()
    return path === '/api/v1/notes/22/attachments' && method === 'POST'
  })

const deferred = () => {
  let resolve!: (value: unknown) => void
  const promise = new Promise((done) => { resolve = done })
  return { promise, resolve }
}

const getTextarea = () => screen.getByPlaceholderText(EDITOR_PLACEHOLDER) as HTMLTextAreaElement

const typeNewNote = () => {
  fireEvent.change(screen.getByPlaceholderText('Title'), { target: { value: 'Paste note' } })
  fireEvent.change(getTextarea(), { target: { value: 'Body' } })
}

const createSavedNote = async () => {
  typeNewNote()
  fireEvent.click(screen.getByTestId('notes-save-button'))
  await waitFor(() => {
    expect(screen.getByTestId('notes-editor-revision-meta')).toHaveTextContent('Version 1')
  })
  const textarea = getTextarea()
  textarea.setSelectionRange(textarea.value.length, textarea.value.length)
  return textarea
}

/**
 * jsdom has no execCommand. This one behaves like Chromium's insertText: it
 * edits the focused textarea or contentEditable at the selection, turns each
 * '\n' after the first line into a new paragraph in a contentEditable, and
 * fires `input`.
 */
const installBrowserLikeExecCommand = () => {
  const exec = vi.fn((command: string, _ui?: boolean, text = '') => {
    if (command !== 'insertText') return false
    const active = document.activeElement
    if (active instanceof HTMLTextAreaElement) {
      active.setRangeText(text, active.selectionStart, active.selectionEnd, 'end')
      active.dispatchEvent(new Event('input', { bubbles: true }))
      return true
    }
    if (active instanceof HTMLElement && active.getAttribute('contenteditable') === 'true') {
      const selection = window.getSelection()!
      let range = selection.rangeCount > 0 ? selection.getRangeAt(0) : null
      if (!range || !active.contains(range.startContainer)) {
        range = document.createRange()
        range.selectNodeContents(active.querySelector('p') ?? active)
        range.collapse(true)
      }
      range.deleteContents()
      const [first, ...rest] = text.split('\n')
      const firstNode = document.createTextNode(first)
      range.insertNode(firstNode)
      let last: Text = firstNode
      let block: Element | null = firstNode.parentElement?.closest('p') ?? null
      for (const line of rest) {
        const paragraph = document.createElement('p')
        last = document.createTextNode(line)
        paragraph.appendChild(last)
        if (block) block.after(paragraph)
        else active.appendChild(paragraph)
        block = paragraph
      }
      const caret = document.createRange()
      caret.setStart(last, last.length)
      caret.collapse(true)
      selection.removeAllRanges()
      selection.addRange(caret)
      active.dispatchEvent(new Event('input', { bubbles: true }))
      return true
    }
    return false
  })
  Object.defineProperty(document, 'execCommand', { value: exec, configurable: true, writable: true })
  return exec
}

const placeCaretAtEnd = (editor: HTMLElement) => {
  editor.focus()
  const range = document.createRange()
  range.selectNodeContents(editor)
  range.collapse(false)
  window.getSelection()?.removeAllRanges()
  window.getSelection()?.addRange(range)
}

const markdownAfterLeavingWysiwyg = async () => {
  fireEvent.click(screen.getByTestId('notes-input-mode-markdown'))
  return getTextarea().value
}

const countOf = (text: string, needle: string) => text.split(needle).length - 1

describe('NotesManagerPage pasting images', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    authorityState.verified = true
    authorityState.online = true
    vi.restoreAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    uploadImpl = async () => uploadResult
    deleteImpl = async () => ({})
    tasksImpl = async () => ({})
    createImpl = async () => ({ id: 22, version: 1, last_modified: '2026-02-18T10:00:00.000Z' })

    savedContent = 'Body'
    savedTitle = 'Paste note'

    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string; body?: any; servicePromptConfig?: unknown }) => {
      const path = String(request.path || '')
      const method = String(request.method || 'GET').toUpperCase()
      // The real request layer refuses owner-checked calls to anything else.
      if (request.servicePromptConfig && !isServicePromptRequestPath(path, method)) {
        throw new Error(`Refused by the request guard: ${method} ${path}`)
      }
      if (path.startsWith('/api/v1/notes/?')) {
        return { items: [], pagination: { total_items: 0, total_pages: 1 } }
      }
      if (path.startsWith('/api/v1/notes/22/tasks')) return tasksImpl()
      if (path === '/api/v1/notes/' && method === 'POST') {
        const created = await createImpl()
        savedContent = String(request.body?.content ?? savedContent)
        savedTitle = String(request.body?.title ?? savedTitle)
        return created
      }
      if (path === '/api/v1/notes/22' && method === 'GET') {
        return {
          id: 22,
          title: savedTitle,
          content: savedContent,
          metadata: { keywords: [] },
          version: 1,
          last_modified: '2026-02-18T10:00:00.000Z'
        }
      }
      if (path === '/api/v1/notes/22' && method === 'PUT') {
        savedContent = String(request.body?.content ?? savedContent)
        return { id: 22, version: 2, last_modified: '2026-02-18T10:05:00.000Z' }
      }
      if (path === '/api/v1/notes/22/attachments' && method === 'POST') return uploadImpl()
      if (path.startsWith('/api/v1/notes/22?') && method === 'DELETE') return deleteImpl()
      return {}
    })
  })

  it('retires the entire paste when the account changes during the first upload', async () => {
    const gate = deferred()
    uploadImpl = () => gate.promise
    renderPage()
    const textarea = await createSavedNote()
    const before = noteUpdateCalls().length
    pasteFiles(textarea, [png(), png()])
    await waitFor(() => expect(uploadCalls()).toHaveLength(1))
    const signal = uploadCalls()[0][0].upload.abortSignal
    mockMessageSuccess.mockClear()
    act(() => { window.dispatchEvent(new Event('tldw:auth-principal-changed')) })
    expect(signal.aborted).toBe(true)
    await act(async () => gate.resolve(uploadResult))
    expect(uploadCalls()).toHaveLength(1)
    expect(noteUpdateCalls()).toHaveLength(before)
    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it('pasting a screenshot into a saved note uploads it and inserts it at the cursor', async () => {
    renderPage()
    const textarea = await createSavedNote()
    const updatesBefore = noteUpdateCalls().length

    pasteFiles(textarea, [png()])

    await waitFor(() => expect(getTextarea().value).toContain(UPLOAD_MARKDOWN))
    expect(getTextarea().value).toMatch(/^Body/)
    expect(getTextarea().value).not.toMatch(PLACEHOLDER_PATTERN)
    const upload = uploadCalls()[0][0].upload
    expect(upload.fileFieldName).toBe('file')
    expect(upload.headers).toMatchObject({ 'X-TLDW-Expected-User-ID': '1' })
    expect(upload.servicePromptConfig).toMatchObject({ expectedUserId: 1 })
    expect(upload.abortSignal).toBeInstanceOf(AbortSignal)
    expect(upload.directFile.name).toMatch(/^screenshot-\d{8}-\d{6}\.png$/)
    expect(await upload.directFile.text()).toBe('image-bytes')
    expect(upload.directFile.type).toBe('image/png')
    // An existing note stays the user's to save.
    await waitFor(() => expect(mockMessageSuccess).toHaveBeenCalledWith(expect.stringContaining('Uploaded')))
    expect(noteUpdateCalls()).toHaveLength(updatesBefore)
  })

  it('pastes text when clipboard has image and text', async () => {
    renderPage()
    const textarea = await createSavedNote()

    const notPrevented = pasteFiles(textarea, [png()], 'A1\tB1')

    expect(notPrevented).toBe(true)
    expect(uploadCalls()).toHaveLength(0)
    expect(getTextarea().value).not.toMatch(PLACEHOLDER_PATTERN)
  })

  it('keeps text typed while the upload is in flight', async () => {
    const upload = deferred()
    uploadImpl = () => upload.promise
    renderPage()
    const textarea = await createSavedNote()

    pasteFiles(textarea, [png()])
    await waitFor(() => expect(getTextarea().value).toMatch(PLACEHOLDER_PATTERN))
    fireEvent.change(getTextarea(), { target: { value: `${getTextarea().value} typed later` } })
    upload.resolve(uploadResult)

    await waitFor(() => expect(getTextarea().value).toContain(UPLOAD_MARKDOWN))
    expect(getTextarea().value).toContain('typed later')
    expect(getTextarea().value).not.toMatch(PLACEHOLDER_PATTERN)
  })

  it('removes the placeholder and shows safe size guidance on failure', async () => {
    uploadImpl = async () => {
      throw Object.assign(new Error('Request failed (POST /api/v1/notes/22/attachments)'), {
        status: 413,
        details: { detail: 'Attachment exceeds maximum size' }
      })
    }
    renderPage()
    const textarea = await createSavedNote()

    pasteFiles(textarea, [png()])

    await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Choose a smaller file.'))
    expect(getTextarea().value).not.toMatch(PLACEHOLDER_PATTERN)
    expect(getTextarea().value).toBe('Body')
  })

  describe('attachments with selected text', () => {
    beforeEach(() => {
      const original = Object.getOwnPropertyDescriptor(document, 'execCommand')
      return () => {
        if (original) Object.defineProperty(document, 'execCommand', original)
        else Reflect.deleteProperty(document, 'execCommand')
      }
    })

    const rejectUpload = async () => {
      throw Object.assign(new Error('Request failed'), {
        status: 413, details: { detail: 'Attachment exceeds maximum size' }
      })
    }

    it.each([true, false])('keeps selected Markdown and new typing on rejection (native insertion %s)', async (native) => {
      if (native) installBrowserLikeExecCommand()
      else Object.defineProperty(document, 'execCommand', { configurable: true, value: undefined })
      const gate = deferred()
      uploadImpl = async () => { await gate.promise; return rejectUpload() }
      renderPage()
      const textarea = await createSavedNote()
      fireEvent.change(textarea, { target: { value: 'Keep this' } })
      textarea.setSelectionRange(0, 4, 'backward')
      fireEvent.click(screen.getByTestId('notes-toolbar-attachment'))
      fireEvent.change(screen.getByTestId('notes-attachment-input'), { target: { files: [png()] } })
      await waitFor(() => expect(uploadCalls()).toHaveLength(1))
      fireEvent.change(getTextarea(), { target: { value: getTextarea().value + ' too' } })
      gate.resolve(undefined)

      await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Choose a smaller file.'))
      expect(getTextarea().value).toBe('Keep this too')
    })

    it('keeps formatted text selected in the rich editor when a paste fails', async () => {
      installBrowserLikeExecCommand()
      uploadImpl = rejectUpload
      renderPage()
      const textarea = await createSavedNote()
      fireEvent.change(textarea, { target: { value: '**Body** text' } })
      fireEvent.click(screen.getByTestId('notes-input-mode-wysiwyg'))
      const editor = await screen.findByTestId('notes-wysiwyg-editor')
      editor.focus()
      const text = editor.querySelector('strong')!.firstChild!
      const range = document.createRange()
      range.setStart(text, 0)
      range.setEnd(text, 2)
      window.getSelection()?.removeAllRanges()
      window.getSelection()?.addRange(range)
      expect(window.getSelection()?.toString()).toBe('Bo')

      pasteFiles(editor, [png()])
      await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Choose a smaller file.'))
      expect(editor.querySelector('strong')?.textContent).toBe('Body')
      expect(await markdownAfterLeavingWysiwyg()).toBe('**Body** text')
    })

    it('inserts a successful upload after selected text without replacing it', async () => {
      installBrowserLikeExecCommand()
      renderPage()
      const textarea = await createSavedNote()
      textarea.setSelectionRange(1, 3)
      pasteFiles(textarea, [png()])

      await waitFor(() => expect(getTextarea().value).toBe('Bod' + UPLOAD_MARKDOWN + 'y'))
    })
  })

  it('does not insert when the placeholder was deleted mid-upload', async () => {
    const upload = deferred()
    uploadImpl = () => upload.promise
    renderPage()
    const textarea = await createSavedNote()

    pasteFiles(textarea, [png()])
    await waitFor(() => expect(getTextarea().value).toMatch(PLACEHOLDER_PATTERN))
    fireEvent.change(getTextarea(), { target: { value: 'Body' } })
    upload.resolve(uploadResult)

    await waitFor(() => expect(mockMessageInfo).toHaveBeenCalledWith(expect.stringContaining('Attachments')))
    expect(getTextarea().value).toBe('Body')
  })

  it('auto-saves a new note before uploading a pasted screenshot', async () => {
    renderPage()
    typeNewNote()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() => expect(getTextarea().value).toContain(UPLOAD_MARKDOWN))
    const order = mockBgRequest.mock.calls.map(
      ([request]) => `${String(request?.method || 'GET').toUpperCase()} ${request?.path}`
    )
    expect(order.indexOf('POST /api/v1/notes/')).toBeGreaterThanOrEqual(0)
    expect(order.indexOf('POST /api/v1/notes/')).toBeLessThan(order.indexOf('POST /api/v1/notes/22/attachments'))
  })

  it('titles an empty new note after the screenshot, not the placeholder', async () => {
    renderPage()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() => expect(getTextarea().value).toContain(UPLOAD_MARKDOWN))
    const createCall = mockBgRequest.mock.calls.find(
      ([request]) => request?.path === '/api/v1/notes/' && String(request?.method).toUpperCase() === 'POST'
    )
    expect(createCall?.[0]?.body?.title).toMatch(/^screenshot-\d{8}-\d{6}$/)
    expect(createCall?.[0]?.body?.auto_title).toBeUndefined()
  })

  it('saves a note the paste created again once the image is in', async () => {
    renderPage()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() =>
      expect(
        noteUpdateCalls().some(([request]) => String(request?.body?.content).includes(UPLOAD_MARKDOWN))
      ).toBe(true)
    )
  })

  it('removes the placeholder and warns when the auto-save fails', async () => {
    createImpl = async () => {
      throw Object.assign(new Error('Request failed (POST /api/v1/notes/)'), { status: 500 })
    }
    renderPage()
    typeNewNote()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() => expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Save this note')))
    expect(getTextarea().value).not.toMatch(PLACEHOLDER_PATTERN)
    expect(uploadCalls()).toHaveLength(0)
  })

  it('does not paste into a new note while saving is unavailable', async () => {
    authorityState.verified = false
    renderPage()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() =>
      expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Saving is unavailable until your account is verified'))
    )
    expect(getTextarea().value).toBe('')
    expect(screen.getByLabelText('Note title')).toHaveValue('')
    expect(mockBgRequest.mock.calls.some(([request]) => String(request?.method).toUpperCase() === 'POST')).toBe(false)
  })

  it('does not paste into a new note while offline', async () => {
    authorityState.online = false
    renderPage()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() =>
      expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Connect to the server'))
    )
    expect(getTextarea().value).toBe('')
    expect(screen.getByLabelText('Note title')).toHaveValue('')
    expect(mockBgRequest.mock.calls.some(([request]) => String(request?.method).toUpperCase() === 'POST')).toBe(false)
  })

  it('saves a new draft before uploading a picked attachment for its owner', async () => {
    renderPage()
    fireEvent.click(screen.getByTestId('notes-toolbar-attachment'))
    fireEvent.change(screen.getByTestId('notes-attachment-input'), { target: { files: [png()] } })
    await waitFor(() => expect(getTextarea().value).toContain(UPLOAD_MARKDOWN))
    expect(createCalls()).toHaveLength(1)
    expect(uploadCalls()[0][0].upload.servicePromptConfig).toMatchObject({ expectedUserId: 1 })
  })

  it('Attach on a new note says why before opening the file picker while saving is unavailable', async () => {
    authorityState.verified = false
    const pickerClick = vi.spyOn(HTMLInputElement.prototype, 'click')
    renderPage()

    fireEvent.click(screen.getByTestId('notes-toolbar-attachment'))

    await waitFor(() =>
      expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Saving is unavailable until your account is verified'))
    )
    expect(pickerClick.mock.instances.some((input) => (input as HTMLInputElement).type === 'file')).toBe(false)
  })

  it('a failed auto-save of a paste-only note leaves nothing to replay later', async () => {
    let failCreate = true
    createImpl = async () => {
      if (failCreate) throw Object.assign(new Error('Request failed (POST /api/v1/notes/)'), { status: 500 })
      return { id: 22, version: 1, last_modified: '2026-02-18T10:00:00.000Z' }
    }
    renderPage()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() => expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Save this note')))
    expect(screen.getByLabelText('Note title')).toHaveValue('')
    failCreate = false
    fireEvent.change(getTextarea(), { target: { value: 'Later text' } })
    fireEvent.click(screen.getByTestId('notes-save-button'))
    await waitFor(() => expect(createCalls().length).toBeGreaterThanOrEqual(2))
    const lastCreate = createCalls().at(-1)?.[0]
    expect(lastCreate?.body?.content).toBe('Later text')
    expect(String(lastCreate?.body?.title ?? '')).not.toMatch(/^screenshot-/)
  })

  it('saves a note the paste created even when the upload fails', async () => {
    uploadImpl = async () => {
      throw Object.assign(new Error('Request failed (POST /api/v1/notes/22/attachments)'), {
        status: 413,
        details: { detail: 'Attachment exceeds maximum size' }
      })
    }
    renderPage()
    typeNewNote()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Choose a smaller file.'))
    await waitFor(() =>
      expect(noteUpdateCalls().some(([request]) => request?.body?.content === 'Body')).toBe(true)
    )
    expect(noteDeleteCalls()).toHaveLength(0)
  })

  it('moves a note the paste created to Trash when its only upload fails', async () => {
    uploadImpl = async () => {
      throw Object.assign(new Error('Request failed (POST /api/v1/notes/22/attachments)'), {
        status: 413,
        details: { detail: 'Attachment exceeds maximum size' }
      })
    }
    renderPage()

    pasteFiles(getTextarea(), [png()])

    await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Choose a smaller file.'))
    await waitFor(() => expect(noteDeleteCalls()).toHaveLength(1))
    expect(noteDeleteCalls()[0][0].path).toBe('/api/v1/notes/22?expected_version=1')
    await waitFor(() => expect(screen.getByLabelText('Note title')).toHaveValue(''))
    expect(getTextarea().value).toBe('')
    expect(noteUpdateCalls()).toHaveLength(0)
  })

  describe('when moving the note to Trash fails', () => {
    const rejectUpload = async () => {
      throw Object.assign(new Error('Request failed'), { status: 413, details: { detail: 'Attachment exceeds maximum size' } })
    }
    const conflict = () => Object.assign(new Error('Version mismatch'), { status: 409 })

    it('tries again, so a passing failure still leaves nothing behind', async () => {
      let failures = 1
      deleteImpl = async () => {
        if (failures-- > 0) throw conflict()
        return {}
      }
      uploadImpl = rejectUpload
      renderPage()
      pasteFiles(getTextarea(), [png()])

      await waitFor(() => expect(noteDeleteCalls()).toHaveLength(2), { timeout: 4000 })
      await waitFor(() => expect(screen.getByLabelText('Note title')).toHaveValue(''))
      expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Choose a smaller file.')
      expect(mockMessageError).not.toHaveBeenCalledWith(expect.stringContaining('could not be moved to Trash'))
    })

    it('says what was left behind when every try fails', async () => {
      deleteImpl = async () => { throw conflict() }
      uploadImpl = rejectUpload
      renderPage()
      pasteFiles(getTextarea(), [png()])

      await waitFor(() =>
        expect(mockMessageError).toHaveBeenCalledWith(
          'The new note made for this image could not be moved to Trash. Delete it, or add text to keep it.'
        ), { timeout: 4000 })
      expect(noteDeleteCalls().length).toBeGreaterThan(1)
      expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Choose a smaller file.')
    })
  })

  describe('edits made while a failing paste is still being handled', () => {
    const rejectUpload = () =>
      Object.assign(new Error('Request failed'), { status: 400, details: { detail: 'Unsupported attachment type' } })

    it('keeps a title typed during the upload', async () => {
      const gate = deferred()
      uploadImpl = async () => { await gate.promise; throw rejectUpload() }
      renderPage()
      pasteFiles(getTextarea(), [png()])
      await waitFor(() => expect(uploadCalls()).toHaveLength(1))

      fireEvent.change(screen.getByLabelText('Note title'), { target: { value: 'Typed title' } })
      gate.resolve(undefined)

      await waitFor(() => expect(noteDeleteCalls()).toHaveLength(1))
      await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Check the file or choose a different one.'))
      expect(screen.getByLabelText('Note title')).toHaveValue('Typed title')
    })

    it('keeps text typed while the note is moving to Trash', async () => {
      const gate = deferred()
      deleteImpl = async () => { await gate.promise; return {} }
      uploadImpl = async () => { throw rejectUpload() }
      renderPage()
      pasteFiles(getTextarea(), [png()])
      await waitFor(() => expect(noteDeleteCalls()).toHaveLength(1))

      fireEvent.change(getTextarea(), { target: { value: 'Typed during trash' } })
      gate.resolve(undefined)

      await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith('Could not upload one attachment. Check the file or choose a different one.'))
      expect(getTextarea().value).toBe('Typed during trash')
      expect(screen.getByLabelText('Note title')).toHaveValue('')
      // The text now belongs to a new note, not the one in Trash.
      const createsBefore = createCalls().length
      fireEvent.click(screen.getByTestId('notes-save-button'))
      await waitFor(() => expect(createCalls()).toHaveLength(createsBefore + 1))
      expect(createCalls().at(-1)?.[0]?.body?.content).toBe('Typed during trash')
    })

    it('keeps text typed while the first save is failing', async () => {
      const gate = deferred()
      createImpl = async () => { await gate.promise; throw Object.assign(new Error('boom'), { status: 500 }) }
      renderPage()
      pasteFiles(getTextarea(), [png()])
      await waitFor(() => expect(createCalls()).toHaveLength(1))

      fireEvent.change(getTextarea(), { target: { value: `${getTextarea().value} typed during save` } })
      gate.resolve(undefined)

      await waitFor(() => expect(mockMessageWarning).toHaveBeenCalledWith(expect.stringContaining('Save this note')))
      expect(getTextarea().value.trim()).toBe('typed during save')
      expect(screen.getByLabelText('Note title')).toHaveValue('')
    })
  })

  describe('leaving the note while its image uploads', () => {
    const leaveDuringUpload = async (textarea: HTMLTextAreaElement, gate: ReturnType<typeof deferred>) => {
      pasteFiles(textarea, [png()])
      await waitFor(() => expect(uploadCalls()).toHaveLength(1))
      fireEvent.click(screen.getByTestId('notes-new-note-button'))
      await waitFor(() => expect(screen.getByLabelText('Note title')).toHaveValue(''))
      await waitFor(() => expect(savedContent).toMatch(PLACEHOLDER_PATTERN))
      gate.resolve(undefined)
    }

    it('puts the image into the stored note', async () => {
      const gate = deferred()
      uploadImpl = async () => { await gate.promise; return uploadResult }
      renderPage()
      await leaveDuringUpload(await createSavedNote(), gate)

      await waitFor(() => expect(savedContent).toContain(UPLOAD_MARKDOWN))
      expect(savedContent).toMatch(/^Body/)
      expect(savedContent).not.toMatch(PLACEHOLDER_PATTERN)
      expect(getTextarea().value).toBe('')
    })

    it('takes the placeholder out of the stored note when the upload fails', async () => {
      const gate = deferred()
      uploadImpl = async () => { await gate.promise; throw new Error('nope') }
      renderPage()
      await leaveDuringUpload(await createSavedNote(), gate)

      await waitFor(() => expect(savedContent).toBe('Body'))
      expect(noteDeleteCalls()).toHaveLength(0)
    })

    it('saves the selected text if the user leaves before a failed upload completes', async () => {
      const gate = deferred()
      uploadImpl = async () => { await gate.promise; throw new Error('nope') }
      renderPage()
      const textarea = await createSavedNote()
      textarea.setSelectionRange(0, 4)
      await leaveDuringUpload(textarea, gate)

      await waitFor(() => expect(savedContent).toBe('Body'))
      expect(getTextarea().value).toBe('')
      expect(noteDeleteCalls()).toHaveLength(0)
    })

    it('moves a paste-only note to Trash when its upload fails', async () => {
      const gate = deferred()
      uploadImpl = async () => { await gate.promise; throw new Error('nope') }
      renderPage()
      await leaveDuringUpload(getTextarea(), gate)

      await waitFor(() => expect(noteDeleteCalls()).toHaveLength(1), { timeout: 4000 })
    })
  })

  it('a paste while the note is still opening waits, then goes in', async () => {
    const gate = deferred()
    tasksImpl = async () => { await gate.promise; return {} }
    renderPage()
    fireEvent.click(await screen.findByTestId('notes-open-button-22'))
    await waitFor(() => expect(getTextarea().value).toBe('Body'))

    pasteFiles(getTextarea(), [png()])
    await new Promise((resolve) => setTimeout(resolve, 150))
    expect(uploadCalls()).toHaveLength(0)
    gate.resolve(undefined)

    await waitFor(() => expect(getTextarea().value).toContain(UPLOAD_MARKDOWN), { timeout: 3000 })
    expect(mockMessageInfo).not.toHaveBeenCalled()
  })

  it('never names an untitled note after the placeholder', async () => {
    renderPage()
    fireEvent.change(getTextarea(), { target: { value: '## Meeting notes\nsecond line' } })
    getTextarea().setSelectionRange(0, 0)

    pasteFiles(getTextarea(), [png()])

    await waitFor(() => expect(createCalls()).toHaveLength(1))
    expect(createCalls()[0][0].body.title).toBe('Meeting notes')
    expect(createCalls()[0][0].body.auto_title).toBeUndefined()
  })

  it('uses execCommand insertText for the placeholder when available', async () => {
    renderPage()
    const textarea = await createSavedNote()
    const exec = vi.fn(() => false)
    Object.defineProperty(document, 'execCommand', { value: exec, configurable: true, writable: true })

    pasteFiles(textarea, [png()])

    expect(exec).toHaveBeenCalledWith('insertText', false, expect.stringMatching(/^\[Uploading image… #/))
    await waitFor(() => expect(getTextarea().value).toContain(UPLOAD_MARKDOWN))
  })

  it('WYSIWYG: pasting a screenshot uploads instead of letting the browser insert an <img>', async () => {
    renderPage()
    await createSavedNote()
    fireEvent.click(screen.getByTestId('notes-input-mode-wysiwyg'))
    const richEditor = await screen.findByTestId('notes-wysiwyg-editor')

    const notPrevented = pasteFiles(richEditor, [png()])

    expect(notPrevented).toBe(false)
    await waitFor(() => expect(uploadCalls()).toHaveLength(1))
  })

  it('keeps the caret right after the image when pasting mid-note (markdown)', async () => {
    installBrowserLikeExecCommand()
    const upload = deferred()
    uploadImpl = () => upload.promise
    renderPage()
    const textarea = await createSavedNote()
    textarea.focus()
    textarea.setSelectionRange(2, 2)

    pasteFiles(textarea, [png()])
    await waitFor(() => expect(getTextarea().value).toMatch(PLACEHOLDER_PATTERN))
    upload.resolve(uploadResult)

    await waitFor(() => expect(getTextarea().value).toBe(`Bo${UPLOAD_MARKDOWN}dy`))
    expect(getTextarea().selectionStart).toBe(2 + UPLOAD_MARKDOWN.length)
  })

  it('WYSIWYG: keeps the caret after the image so a caption is not typed into its name', async () => {
    installBrowserLikeExecCommand()
    const upload = deferred()
    uploadImpl = () => upload.promise
    renderPage()
    await createSavedNote()
    fireEvent.click(screen.getByTestId('notes-input-mode-wysiwyg'))
    const editor = await screen.findByTestId('notes-wysiwyg-editor')
    editor.focus()
    const text = editor.querySelector('p')!.firstChild!
    const range = document.createRange()
    range.setStart(text, 2)
    range.collapse(true)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)

    pasteFiles(editor, [png()])
    await waitFor(() => expect(editor.textContent).toMatch(PLACEHOLDER_PATTERN))
    upload.resolve(uploadResult)

    await waitFor(() => expect(editor.textContent).toBe('Bo!diagram.pngdy'))
    expect(getEditableCaretOffset(editor)).toBe('Bo!diagram.png'.length)
  })

  it('WYSIWYG: attaching several images leaves no stray placeholders', async () => {
    installBrowserLikeExecCommand()
    renderPage()
    await createSavedNote()
    fireEvent.click(screen.getByTestId('notes-input-mode-wysiwyg'))
    const editor = await screen.findByTestId('notes-wysiwyg-editor')
    placeCaretAtEnd(editor)

    fireEvent.click(screen.getByTestId('notes-toolbar-attachment'))
    fireEvent.change(screen.getByTestId('notes-attachment-input'), {
      target: { files: [new File(['a'], 'a.png', { type: 'image/png' }), new File(['b'], 'b.png', { type: 'image/png' })] }
    })

    await waitFor(() => expect(uploadCalls()).toHaveLength(2))
    await waitFor(() => expect(editor.textContent).not.toMatch(/Uploading image…/))
    const markdown = await markdownAfterLeavingWysiwyg()
    expect(countOf(markdown, UPLOAD_MARKDOWN)).toBe(2)
    expect(markdown).not.toMatch(/Uploading image…/)
  })

  it('WYSIWYG: Attach with no caret in the editor adds the image at the end', async () => {
    const exec = installBrowserLikeExecCommand()
    renderPage()
    await createSavedNote()
    fireEvent.click(screen.getByTestId('notes-input-mode-wysiwyg'))
    await screen.findByTestId('notes-wysiwyg-editor')
    window.getSelection()?.removeAllRanges()

    fireEvent.click(screen.getByTestId('notes-toolbar-attachment'))
    fireEvent.change(screen.getByTestId('notes-attachment-input'), { target: { files: [png()] } })

    await waitFor(() => expect(mockMessageSuccess).toHaveBeenCalled())
    expect(exec).not.toHaveBeenCalledWith('insertText', expect.anything(), expect.anything())
    const markdown = await markdownAfterLeavingWysiwyg()
    expect(markdown.startsWith('Body')).toBe(true)
    expect(markdown.trimEnd().endsWith(UPLOAD_MARKDOWN)).toBe(true)
  })
})
