import React from 'react'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ContentViewer } from '../ContentViewer'
import {
  buildMediaFilterSearch,
  parseMediaFilterParams
} from '@/components/Review/mediaFilterParams'

const mocks = vi.hoisted(() => ({
  getMediaEmbeddingsStatus: vi.fn(),
  generateMediaEmbeddings: vi.fn(),
  updateMediaItem: vi.fn(),
  patchMediaMetadata: vi.fn(),
  getMediaClaims: vi.fn(),
  rebuildMediaClaims: vi.fn(),
  verifyClaimFva: vi.fn(),
  bgRequest: vi.fn()
}))

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallback?: string | { defaultValue?: string; count?: number },
      options?: { count?: number }
    ) => {
      if (typeof fallback === 'string') {
        return fallback.replace('{{count}}', String(options?.count ?? ''))
      }
      if (fallback?.defaultValue) {
        return fallback.defaultValue.replace('{{count}}', String(fallback.count ?? options?.count ?? ''))
      }
      return key
    }
  })
}))

vi.mock('@/services/tldw/TldwApiClient', () => ({
  tldwClient: {
    getMediaEmbeddingsStatus: mocks.getMediaEmbeddingsStatus,
    generateMediaEmbeddings: mocks.generateMediaEmbeddings,
    updateMediaItem: mocks.updateMediaItem,
    patchMediaMetadata: mocks.patchMediaMetadata,
    getMediaClaims: mocks.getMediaClaims,
    rebuildMediaClaims: mocks.rebuildMediaClaims,
    verifyClaimFva: mocks.verifyClaimFva
  }
}))

vi.mock('@/services/background-proxy', () => ({
  bgRequest: mocks.bgRequest
}))

vi.mock('@/hooks/useSetting', async () => {
  const React = await import('react')
  return {
    useSetting: (setting: { defaultValue: unknown }) => {
      const [value, setValue] = React.useState(setting.defaultValue)
      const setAsync = async (next: unknown | ((prev: unknown) => unknown)) => {
        setValue((prev) =>
          typeof next === 'function' ? (next as (prev: unknown) => unknown)(prev) : next
        )
      }
      return [value, setAsync, { isLoading: false }] as const
    }
  }
})

vi.mock('@/hooks/useMediaReadingProgress', () => ({
  useMediaReadingProgress: () => ({
    saveProgress: vi.fn(),
    clearProgress: vi.fn(),
    progressPercent: 45
  })
}))

vi.mock('../AnalysisModal', () => ({ AnalysisModal: () => null }))
vi.mock('../AnalysisEditModal', () => ({ AnalysisEditModal: () => null }))
vi.mock('../VersionHistoryPanel', () => ({ VersionHistoryPanel: () => null }))
vi.mock('../DeveloperToolsSection', () => ({ DeveloperToolsSection: () => null }))
vi.mock('../DiffViewModal', () => ({ DiffViewModal: () => null }))
vi.mock('@/components/Common/MarkdownPreview', () => ({
  MarkdownPreview: ({ content }: { content: string }) => <div>{content}</div>
}))

describe('ADR-143 Media UX Remediation (Horizons 0-2)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.getMediaEmbeddingsStatus.mockResolvedValue({
      media_id: 42,
      has_embeddings: true,
      embedding_count: 4,
      embedding_model: 'text-embedding-3-small'
    })
    mocks.getMediaClaims.mockResolvedValue([
      {
        id: 10,
        claim_text: 'Range requests reduce memory overhead.',
        verification_status: 'supported',
        confidence: 0.92
      }
    ])
    mocks.rebuildMediaClaims.mockResolvedValue({ status: 'queued' })
    mocks.updateMediaItem.mockResolvedValue({})
    mocks.patchMediaMetadata.mockResolvedValue({})
  })

  it('renders Document Reader CTA, clickable HTTP source, Listen button, and Right Inspector tabs', async () => {
    const onNavigate = vi.fn()
    render(
      <ContentViewer
        selectedMedia={{
          kind: 'media',
          id: 42,
          title: 'Research Paper PDF',
          raw: { safe_metadata: { doi: '10.1000/test' } },
          meta: {
            type: 'pdf',
            source: 'https://arxiv.org/abs/2512.07015',
            author: 'Ada Lovelace'
          }
        }}
        content="Full paper body text."
        mediaDetail={{ type: 'pdf' }}
        onNavigate={onNavigate}
      />
    )

    // Decision 4: Document Reader CTA for PDF/EPUB/document
    const readerButton = screen.getByTestId('open-in-document-reader')
    fireEvent.click(readerButton)
    expect(onNavigate).toHaveBeenCalledWith('/document-workspace?open=42')

    // Clickable safe HTTP source link
    const sourceLink = screen.getByTestId('media-source-link')
    expect(sourceLink).toHaveAttribute('href', 'https://arxiv.org/abs/2512.07015')
    expect(sourceLink).toHaveAttribute('target', '_blank')

    // One-click Listen (TTS) button
    expect(screen.getByTestId('media-listen-tts-button')).toBeInTheDocument()

    // Inspector Info tab shows Embeddings readiness
    await waitFor(() => {
      expect(mocks.getMediaEmbeddingsStatus).toHaveBeenCalledWith(42)
    })
    expect(await screen.findByText(/Indexed \(4\)/)).toBeInTheDocument()

    // Claims tab lazily fetches claims and supports rebuild
    expect(mocks.getMediaClaims).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTestId('inspector-tab-claims'))
    await waitFor(() => {
      expect(mocks.getMediaClaims).toHaveBeenCalledWith(42, { limit: 100, offset: 0 })
    })
    expect(await screen.findByText('Range requests reduce memory overhead.')).toBeInTheDocument()

    fireEvent.click(screen.getByTestId('media-claims-rebuild-button'))
    await waitFor(() => {
      expect(mocks.rebuildMediaClaims).toHaveBeenCalledWith(42)
    })

    // Inspector drawer toggle hides and restores drawer
    fireEvent.click(screen.getByTestId('media-inspector-toggle'))
    expect(screen.queryByTestId('media-inspector-drawer')).not.toBeInTheDocument()
  })

  it('wires empty-state Keyboard shortcuts button to onOpenShortcuts', () => {
    const onOpenShortcuts = vi.fn()
    render(
      <ContentViewer
        selectedMedia={null}
        content=""
        isLibraryEmpty={false}
        onOpenShortcuts={onOpenShortcuts}
      />
    )
    fireEvent.click(screen.getByRole('button', { name: 'Keyboard shortcuts' }))
    expect(onOpenShortcuts).toHaveBeenCalledTimes(1)
  })

  it('round-trips semantic mode, collection, favorites, view=compare, and boost fields in URL params', () => {
    const search = buildMediaFilterSearch('', {
      q: 'attention mechanisms',
      searchMode: 'semantic',
      collection: '7',
      favoritesOnly: true,
      view: 'compare',
      boostFields: { title: 4, content: 1.5 }
    })
    const parsed = parseMediaFilterParams(search)
    expect(parsed.q).toBe('attention mechanisms')
    expect(parsed.searchMode).toBe('semantic')
    expect(parsed.collection).toBe('7')
    expect(parsed.favoritesOnly).toBe(true)
    expect(parsed.view).toBe('compare')
    expect(parsed.boostFields).toEqual({ title: 4, content: 1.5 })
  })
})
