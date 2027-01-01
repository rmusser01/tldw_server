import React from 'react'
import { render, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ContentViewerMetadataEditor } from '../ContentViewerMetadataEditor'
import type { MediaResultItem } from '../types'

const mocks = vi.hoisted(() => ({
  getMediaEmbeddingsStatus: vi.fn(),
  fetchLinkedDocumentChats: vi.fn()
}))

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string }) =>
      typeof fallback === 'string' ? fallback : fallback?.defaultValue ?? key
  })
}))

vi.mock('@/services/tldw/TldwApiClient', () => ({
  tldwClient: { getMediaEmbeddingsStatus: mocks.getMediaEmbeddingsStatus }
}))

vi.mock('@/services/tldw/media-paths', () => ({
  fetchLinkedDocumentChats: mocks.fetchLinkedDocumentChats
}))

const row = { kind: 'media', id: 7, title: 'Item 7', raw: { id: 7, title: 'Item 7' } } as MediaResultItem

describe('ContentViewerMetadataEditor requests', () => {
  beforeEach(() => {
    mocks.getMediaEmbeddingsStatus.mockReset()
    mocks.fetchLinkedDocumentChats.mockReset().mockResolvedValue([])
  })

  it('asks for embeddings status once when the uuid arrives with the detail (2026-12-11 review F13)', async () => {
    let resolveStatus: (value: unknown) => void = () => {}
    mocks.getMediaEmbeddingsStatus.mockReturnValue(
      new Promise((resolve) => {
        resolveStatus = resolve
      })
    )

    const { rerender } = render(
      <ContentViewerMetadataEditor selectedMedia={row} mediaId={7} mediaUuid={null} active />
    )
    // The list row has no uuid; the detail brings it while status is still loading.
    rerender(
      <ContentViewerMetadataEditor selectedMedia={row} mediaId={7} mediaUuid="uuid-7" active />
    )
    resolveStatus({ has_embeddings: false })

    await waitFor(() => {
      expect(mocks.fetchLinkedDocumentChats).toHaveBeenCalledWith(7, 'uuid-7', expect.anything())
    })
    expect(mocks.getMediaEmbeddingsStatus).toHaveBeenCalledTimes(1)
  })

  it('loads linked chats when the uuid arrives after the status finished', async () => {
    mocks.getMediaEmbeddingsStatus.mockResolvedValue({ has_embeddings: false })

    const { rerender } = render(
      <ContentViewerMetadataEditor selectedMedia={row} mediaId={7} mediaUuid={null} active />
    )
    await waitFor(() => expect(mocks.getMediaEmbeddingsStatus).toHaveBeenCalledTimes(1))
    await new Promise((resolve) => setTimeout(resolve, 0))
    rerender(
      <ContentViewerMetadataEditor selectedMedia={row} mediaId={7} mediaUuid="uuid-7" active />
    )

    await waitFor(() => {
      expect(mocks.fetchLinkedDocumentChats).toHaveBeenCalledWith(7, 'uuid-7', expect.anything())
    })
    expect(mocks.getMediaEmbeddingsStatus).toHaveBeenCalledTimes(1)
  })

  it('asks for the next item\'s status once when switching items', async () => {
    mocks.getMediaEmbeddingsStatus.mockResolvedValue({ has_embeddings: false })
    const next = { ...row, id: 8, title: 'Item 8', raw: { id: 8, title: 'Item 8', uuid: 'uuid-8' } } as MediaResultItem

    const { rerender } = render(
      <ContentViewerMetadataEditor selectedMedia={row} mediaId={7} mediaUuid="uuid-7" active />
    )
    await waitFor(() => expect(mocks.fetchLinkedDocumentChats).toHaveBeenCalledTimes(1))
    rerender(
      <ContentViewerMetadataEditor selectedMedia={next} mediaId={8} mediaUuid="uuid-8" active />
    )

    await waitFor(() => {
      expect(mocks.fetchLinkedDocumentChats).toHaveBeenCalledWith(8, 'uuid-8', expect.anything())
    })
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(mocks.getMediaEmbeddingsStatus.mock.calls.filter(([id]) => id === 8)).toHaveLength(1)
    expect(mocks.fetchLinkedDocumentChats.mock.calls.filter(([id]) => id === 8)).toHaveLength(1)
  })
})
