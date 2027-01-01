import React from 'react'
import { act, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { useContentViewerModals } from '../hooks/useContentViewerModals'
import { bgRequest } from '@/services/background-proxy'
import type { BgRequestInit } from '@/services/background-proxy'
import type { UseContentViewerModalsDeps } from '../hooks/useContentViewerModals'

vi.mock('@/services/background-proxy', () => ({ bgRequest: vi.fn() }))
afterEach(() => vi.restoreAllMocks())

const mediaDeps = (id: string): UseContentViewerModalsDeps => ({
  selectedMedia: {
    id,
    kind: 'media',
    meta: { type: 'video' },
    raw: { has_original_file: true }
  } as unknown as UseContentViewerModalsDeps['selectedMedia'],
  selectedMediaId: id,
  mediaDetail: {},
  content: '',
  isNote: false,
  editingKeywords: [],
  selectedAnalysis: null,
  collapsedSections: {},
  setCollapsedSections: vi.fn(),
  contentBodyRef: { current: null },
  t: (key) => key
})

it('unloads a detached preview player before its ref is cleared', async () => {
  vi.mocked(bgRequest).mockResolvedValue(new ArrayBuffer(4))
  vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:preview')
  const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  const load = vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {})
  const deps = mediaDeps('1')
  function Preview() {
    const modals = useContentViewerModals(deps)
    return modals.embeddedMediaUrl ? (
      <video data-testid="preview" src={modals.embeddedMediaUrl} ref={modals.setMediaPlayerRef} />
    ) : null
  }
  const view = render(<Preview />)
  const player = await screen.findByTestId('preview')
  pause.mockClear()
  load.mockClear()
  view.unmount()
  expect(pause).toHaveBeenCalledOnce()
  expect(player).not.toHaveAttribute('src')
  expect(load).toHaveBeenCalledOnce()
})

it('bounds preview requests and aborts retired downloads without creating late URLs', async () => {
  const requests: { init: BgRequestInit; resolve: (value: ArrayBuffer) => void }[] = []
  vi.mocked(bgRequest<ArrayBuffer>).mockImplementation(
    (init) => new Promise((resolve) => requests.push({ init, resolve }))
  )
  const createUrl = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:preview')
  const hook = renderHook(
    ({ id }) =>
      useContentViewerModals({
        selectedMedia: {
          id,
          kind: 'media',
          meta: { type: 'video' },
          raw: { has_original_file: true }
        } as unknown as UseContentViewerModalsDeps['selectedMedia'],
        selectedMediaId: id,
        mediaDetail: {},
        content: '',
        isNote: false,
        editingKeywords: [],
        selectedAnalysis: null,
        collapsedSections: {},
        setCollapsedSections: vi.fn(),
        contentBodyRef: { current: null },
        t: (key) => key
      }),
    { initialProps: { id: '1' } }
  )
  await waitFor(() => expect(requests).toHaveLength(1))
  expect(requests[0].init.maxResponseBytes).toBeLessThanOrEqual(64 * 1024 * 1024)
  hook.rerender({ id: '2' })
  expect(requests[0].init.abortSignal.aborted).toBe(true)
  hook.unmount()
  expect(requests[1].init.abortSignal.aborted).toBe(true)
  await act(async () => requests.forEach((request) => request.resolve(new ArrayBuffer(4))))
  expect(createUrl).not.toHaveBeenCalled()
})

it('refreshes expiring stream tokens proactively and on error while preserving currentTime, and always mints fresh download tokens', async () => {
  vi.useFakeTimers()
  try {
    let tokenCounter = 0
    vi.mocked(bgRequest).mockImplementation(async (init: BgRequestInit) => {
      if (init.method === 'POST' && String(init.path).includes('/file-token')) {
        tokenCounter += 1
        return {
          token: `tok-${tokenCounter}`,
          stream_url: `/api/v1/media/77/stream?token=tok-${tokenCounter}`,
          expires_in: 2
        } as any
      }
      if (init.method === 'GET' && String(init.path).includes('/file')) {
        throw Object.assign(new Error('Too large'), { code: 'RESPONSE_TOO_LARGE' })
      }
      return {} as any
    })
    const openSpy = vi.spyOn(window, 'open').mockImplementation(() => null)
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
    vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {})

    const largeMediaDeps: UseContentViewerModalsDeps = {
      ...mediaDeps('77'),
      mediaDetail: { file_size: 80 * 1024 * 1024 }
    }

    let latestModals: ReturnType<typeof useContentViewerModals> | null = null
    function StreamPreview() {
      const modals = useContentViewerModals(largeMediaDeps)
      React.useEffect(() => {
        latestModals = modals
      }, [modals])
      return modals.embeddedMediaUrl ? (
        <video
          data-testid="stream-preview"
          src={modals.embeddedMediaUrl}
          ref={modals.setMediaPlayerRef}
          onError={modals.handleEmbeddedMediaError}
          onLoadedMetadata={modals.handleEmbeddedMediaLoadedMetadata}
        />
      ) : null
    }

    const view = render(<StreamPreview />)
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    const videoEl = screen.getByTestId('stream-preview') as HTMLVideoElement
    expect(videoEl.getAttribute('src')).toContain('token=tok-1')

    // Simulate user playback at 42s
    Object.defineProperty(videoEl, 'currentTime', { value: 42, writable: true, configurable: true })

    // Advance past proactive refresh delay (80% of 2s = 1600ms)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1700)
    })

    expect(videoEl.getAttribute('src')).toContain('token=tok-2')

    // Simulate loadedmetadata after src swap; currentTime must be restored
    videoEl.currentTime = 0
    await act(async () => {
      videoEl.dispatchEvent(new Event('loadedmetadata'))
    })
    expect(videoEl.currentTime).toBe(42)

    // Media error triggers immediate token refresh
    await act(async () => {
      videoEl.dispatchEvent(new Event('error'))
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(videoEl.getAttribute('src')).toContain('token=tok-3')

    // Download original file MUST mint a fresh token (tok-4), never reuse cached stream URL
    await act(async () => {
      await latestModals!.handleDownloadOriginalFile()
    })
    expect(openSpy).toHaveBeenCalledWith(
      expect.stringContaining('token=tok-4'),
      '_blank',
      'noopener,noreferrer'
    )

    view.unmount()
  } finally {
    vi.useRealTimers()
  }
})
