import React from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { expect, it, vi } from 'vitest'
import MediaTrashPage from '../MediaTrashPage'

const { request, confirmDanger } = vi.hoisted(() => ({ request: vi.fn(), confirmDanger: vi.fn() }))
const interpolate = (template: string, values?: Record<string, unknown>) =>
  template.replace(/\{\{(\w+)\}\}/g, (_, key) => String(values?.[key] ?? ''))

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string; [k: string]: unknown }
    ) => {
      if (typeof fallbackOrOptions === 'string') return fallbackOrOptions
      const template = fallbackOrOptions?.defaultValue || key
      return interpolate(template, fallbackOrOptions as Record<string, unknown> | undefined)
    }
  })
}))

vi.mock('@/services/background-proxy', () => ({ bgRequest: request }))
vi.mock('@/hooks/useServerOnline', () => ({ useServerOnline: () => true }))
vi.mock('@/hooks/useServerCapabilities', () => ({ useServerCapabilities: () => ({ capabilities: { hasMedia: true } }) }))
vi.mock('@/context/demo-mode', () => ({ useDemoMode: () => ({ demoEnabled: false }) }))
vi.mock('@/hooks/useConnectionState', () => ({
  useConnectionUxState: () => ({ uxState: 'connected_ok' }),
  useConnectionActions: () => ({})
}))
vi.mock('@/hooks/useAntdMessage', () => ({ useAntdMessage: () => ({ success: vi.fn(), error: vi.fn() }) }))
vi.mock('@/components/Common/confirm-danger', () => ({ useConfirmDanger: () => confirmDanger }))

const rows = Array.from({ length: 21 }, (_, index) => ({
  id: index + 1, title: index === 20 ? 'Needle' : `Video ${index + 1}`, type: 'video'
}))
const paged = (items: typeof rows, page = 1) => ({
  items: items.slice((page - 1) * 20, page * 20),
  pagination: { page, results_per_page: 20, total_items: items.length, total_pages: Math.ceil(items.length / 20) }
})
function mount() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<MemoryRouter><QueryClientProvider client={client}><MediaTrashPage /></QueryClientProvider></MemoryRouter>)
}

it('finds and restores a match beyond the first page with one settled search', async () => {
  const user = userEvent.setup()
  const reads: string[] = []
  let trash = [...rows]
  request.mockImplementation(async ({ path }) => {
    const url = new URL(path, 'http://fixture.local')
    if (url.pathname.endsWith('/21/restore')) { trash = trash.filter(item => item.id !== 21); return {} }
    const search = url.searchParams.get('search') || ''
    reads.push(search)
    return paged(trash.filter(item => item.title.toLowerCase().includes(search.toLowerCase())), Number(url.searchParams.get('page')))
  })
  mount()
  await screen.findByText('Video 1')
  await user.click(screen.getByRole('checkbox', { name: 'Select item 1' }))
  const input = screen.getByRole('searchbox')
  await user.type(input, 'Needle')
  await screen.findByText('Needle')
  expect(reads).toEqual(['', 'Needle'])
  expect(screen.getByText('0 selected')).toBeInTheDocument()
  await user.click(screen.getByRole('checkbox', { name: 'Select item 21' }))
  await user.click(screen.getByRole('button', { name: 'Restore selected' }))
  await waitFor(() => expect(screen.queryByText('Needle')).toBeNull())
  await screen.findByText('No matching trash items')
  expect(screen.getByRole('button', { name: 'Empty trash' })).toBeDisabled()
  await user.clear(input)
  await screen.findByText('Video 1')
  expect(reads).toEqual(['', 'Needle', 'Needle', ''])
})

it('retires a delayed search and its row actions when another query wins', async () => {
  let retiredSignal: AbortSignal | undefined
  let finish!: (result: ReturnType<typeof paged>) => void
  request.mockImplementation(({ path, abortSignal }) => {
    const search = new URL(path, 'http://fixture.local').searchParams.get('search')
    if (search === 'first') {
      retiredSignal = abortSignal
      return new Promise(resolve => { finish = resolve })
    }
    return Promise.resolve(paged(search ? [rows[20]] : rows))
  })
  mount()
  await screen.findByText('Video 1')
  const input = screen.getByRole('searchbox')
  fireEvent.change(input, { target: { value: 'first' } })
  await waitFor(() => expect(finish).toBeDefined())
  expect(screen.queryByRole('checkbox', { name: 'Select item 1' })).toBeNull()
  fireEvent.change(input, { target: { value: 'Needle' } })
  await screen.findByText('Needle')
  expect(retiredSignal?.aborted).toBe(true)
  await act(async () => finish(paged([rows[0]])))
  expect(screen.getByText('Needle')).toBeInTheDocument()
  expect(screen.queryByText('Video 1')).toBeNull()
})

it.each(['Delete permanently', 'Delete selected', 'Empty trash'])(
  'expires a pending %s confirmation when the search changes',
  async (action) => {
    const writes: string[] = []
    request.mockImplementation(async ({ path, method }) => {
      if (method && method !== 'GET') writes.push(path)
      return paged(new URL(path, 'http://fixture.local').searchParams.get('search') ? [rows[20]] : rows)
    })
    let finish!: (confirmed: boolean) => void
    confirmDanger.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    mount()
    await screen.findByText('Video 1')
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select item 1' }))
    fireEvent.click(screen.getAllByRole('button', { name: action })[0])
    expect(finish).toBeDefined()
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'Needle' } })
    expect(screen.getByRole('button', { name: 'Empty trash' })).toBeDisabled()
    await screen.findByText('Needle')
    expect(screen.getByRole('button', { name: 'Empty trash' })).toBeDisabled()
    await act(async () => finish(true))
    expect(writes).toEqual([])
  }
)

it('only offers to empty all trash from a successful, unfiltered, populated result', async () => {
  const writes: string[] = []
  let trash = [...rows]
  request.mockImplementation(async ({ path, method }) => {
    if (method === 'POST') {
      writes.push(path)
      trash = []
      return { deleted_count: rows.length }
    }
    return paged(trash)
  })
  confirmDanger.mockResolvedValueOnce(true)
  mount()
  await screen.findByText('Video 1')
  fireEvent.click(screen.getByRole('button', { name: 'Empty trash' }))
  await screen.findByText('Trash is empty')
  expect(screen.getByRole('button', { name: 'Empty trash' })).toBeDisabled()
  expect(writes).toEqual(['/api/v1/media/trash/empty'])
})

it('stops undispatched bulk deletes when their results leave the screen', async () => {
  const sent: string[] = []
  const signals: AbortSignal[] = []
  request.mockImplementation(({ path, method, abortSignal }) => {
    if (method === 'DELETE') {
      sent.push(path)
      signals.push(abortSignal)
      return new Promise((_resolve, reject) => {
        abortSignal.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
      })
    }
    const filtered = new URL(path, 'http://fixture.local').searchParams.has('search')
    return Promise.resolve(paged(filtered ? [rows[20]] : rows))
  })
  confirmDanger.mockResolvedValueOnce(true)
  mount()
  await screen.findByText('Video 1')
  fireEvent.click(screen.getByRole('checkbox', { name: 'Select all visible' }))
  fireEvent.click(screen.getByRole('button', { name: 'Delete selected' }))
  await waitFor(() => expect(sent.length).toBeGreaterThan(0))
  const started = sent.length
  expect(started).toBeLessThan(20)
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'Needle' } })
  await screen.findByText('Needle')
  expect(signals.every(signal => signal.aborted)).toBe(true)
  expect(screen.getByRole('checkbox', { name: 'Select item 21' })).toBeEnabled()
  expect(sent).toHaveLength(started)
})
