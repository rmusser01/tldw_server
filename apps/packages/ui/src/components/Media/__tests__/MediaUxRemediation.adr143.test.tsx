import React from 'react'
import { message } from 'antd'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { setTestViewportWidth } from '@/test-utils/viewportWidth'
import { ContentViewer } from '../ContentViewer'
import { ContentViewerClaimsTab, resolveStatusVariant } from '../ContentViewerClaimsTab'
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

// These tests use the Info inspector, which starts open at desktop widths (>= 1600 px).
setTestViewportWidth(1600)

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

  it('keeps the last verdict when verification fails and displays the final verdict on retry', async () => {
    const failed = vi.spyOn(message, 'error')
    const success = vi.spyOn(message, 'success')
    try {
      mocks.verifyClaimFva
        .mockResolvedValueOnce({
          results: [{ input_index: 0, claim_text: 'Range requests reduce memory overhead.', error: 'verification_failed' }]
        })
        .mockResolvedValueOnce({ results: [{ original_status: 'supported', final_status: 'refuted' }] })
      render(<ContentViewerClaimsTab mediaId={42} mediaTitle="Research Paper PDF" active />)
      const button = await screen.findByRole('button', { name: /Verify \(FVA\)/i })
      fireEvent.click(button)
      await waitFor(() => expect(failed).toHaveBeenCalledWith('Claim verification failed.'))
      expect(success).not.toHaveBeenCalled()
      expect(screen.getByText('supported')).toBeInTheDocument()
      fireEvent.click(button)
      expect(await screen.findByText('refuted')).toBeInTheDocument()
    } finally {
      failed.mockRestore()
      success.mockRestore()
    }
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

    // Inspector Info tab shows Embeddings readiness and properly encoded DOI href (preserving '/')
    await waitFor(() => {
      expect(mocks.getMediaEmbeddingsStatus).toHaveBeenCalledWith(42, expect.objectContaining({ signal: expect.any(AbortSignal) }))
    })
    expect(await screen.findByText(/Indexed \(4\)/)).toBeInTheDocument()
    const doiLink = screen.getByRole('link', { name: '10.1000/test' })
    expect(doiLink).toHaveAttribute('href', 'https://doi.org/10.1000/test')

    // Claims tab lazily fetches claims, supports rebuild, and omits forbidden claim_id in FVA payload
    expect(mocks.getMediaClaims).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTestId('inspector-tab-claims'))
    await waitFor(() => {
      expect(mocks.getMediaClaims).toHaveBeenCalledWith(
        42,
        { limit: 100, offset: 0 },
        expect.objectContaining({ signal: expect.any(AbortSignal) })
      )
    })
    expect(await screen.findByText('Range requests reduce memory overhead.')).toBeInTheDocument()

    mocks.verifyClaimFva.mockResolvedValue({ results: [{ status: 'verified', rationale: 'Matched source.' }] })
    fireEvent.click(screen.getByRole('button', { name: /Verify \(FVA\)/i }))
    await waitFor(() => {
      expect(mocks.verifyClaimFva).toHaveBeenCalledWith({
        claims: [{ text: 'Range requests reduce memory overhead.' }],
        query: 'Research Paper PDF',
        sources: ['media_db'],
        top_k: 8
      })
    })
    expect(mocks.verifyClaimFva.mock.calls[0][0].claims[0]).not.toHaveProperty('claim_id')

    fireEvent.click(screen.getByTestId('media-claims-rebuild-button'))
    await waitFor(() => {
      expect(mocks.rebuildMediaClaims).toHaveBeenCalledWith(42)
    })

    // Inspector drawer toggle hides and restores drawer
    fireEvent.click(screen.getByTestId('media-inspector-toggle'))
    expect(screen.queryByTestId('media-inspector-drawer')).not.toBeInTheDocument()
  })

  it('ignores stale embedding status responses when selectedMedia switches mid-flight', async () => {
    let resolveFirst!: (value: any) => void
    const firstPromise = new Promise((resolve) => {
      resolveFirst = resolve
    })
    mocks.getMediaEmbeddingsStatus
      .mockReturnValueOnce(firstPromise)
      .mockResolvedValueOnce({
        media_id: 99,
        has_embeddings: true,
        embedding_count: 12,
        embedding_model: 'model-99'
      })

    const { rerender } = render(
      <ContentViewer
        selectedMedia={{
          kind: 'media',
          id: 42,
          title: 'First Item',
          meta: { type: 'pdf' },
          raw: {}
        }}
        content="First body"
      />
    )

    rerender(
      <ContentViewer
        selectedMedia={{
          kind: 'media',
          id: 99,
          title: 'Second Item',
          meta: { type: 'pdf' },
          raw: {}
        }}
        content="Second body"
      />
    )

    expect(await screen.findByText(/Indexed \(12\)/)).toBeInTheDocument()

    // Resolve stale first request AFTER switching to 99; UI must remain on 99's status
    resolveFirst({
      media_id: 42,
      has_embeddings: true,
      embedding_count: 1,
      embedding_model: 'stale-model-42'
    })

    await waitFor(() => {
      expect(screen.getByText(/Indexed \(12\)/)).toBeInTheDocument()
      expect(screen.queryByText(/stale-model-42/)).not.toBeInTheDocument()
    })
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

  it('maps unverified/pending/refuted claim statuses without miscoloring unverified as success', () => {
    expect(resolveStatusVariant('unverified')).toBe('secondary')
    expect(resolveStatusVariant('not_verified')).toBe('secondary')
    expect(resolveStatusVariant('pending')).toBe('secondary')
    expect(resolveStatusVariant('refuted')).toBe('danger')
    expect(resolveStatusVariant('contradicted')).toBe('danger')
    expect(resolveStatusVariant('false')).toBe('danger')
    expect(resolveStatusVariant('unsupported')).toBe('danger')
    expect(resolveStatusVariant('contested')).toBe('warning')
    expect(resolveStatusVariant('uncertain')).toBe('warning')
    expect(resolveStatusVariant('verified')).toBe('success')
    expect(resolveStatusVariant('supported')).toBe('success')
    expect(resolveStatusVariant('approved')).toBe('success')
  })

  it('blocks blank title saves and skips empty update payloads in metadata editor', async () => {
    render(
      <ContentViewer
        selectedMedia={{
          kind: 'media',
          id: 42,
          title: 'Original Title',
          raw: { safe_metadata: { doi: '10.1000/test' } },
          meta: { type: 'pdf', author: 'Ada Lovelace' }
        }}
        content="Body"
        mediaDetail={{ type: 'pdf', title: 'Original Title', author: 'Ada Lovelace' }}
      />
    )

    // Enter edit mode
    fireEvent.click(screen.getByTestId('media-edit-metadata-button'))
    const titleInput = screen.getByLabelText('Title')
    expect(titleInput).toHaveValue('Original Title')

    // Clearing title to whitespace must block save and NOT send empty {} payload
    fireEvent.change(titleInput, { target: { value: '   ' } })
    fireEvent.click(screen.getByTestId('media-save-metadata-button'))

    await waitFor(() => {
      expect(screen.getByLabelText('Title')).toBeInTheDocument()
    })
    expect(mocks.updateMediaItem).not.toHaveBeenCalled()
    expect(mocks.patchMediaMetadata).not.toHaveBeenCalled()

    // Restoring original title and saving with no changes must also be a clean no-op
    fireEvent.change(titleInput, { target: { value: 'Original Title' } })
    fireEvent.click(screen.getByTestId('media-save-metadata-button'))
    await waitFor(() => {
      expect(screen.queryByLabelText('Title')).not.toBeInTheDocument()
    })
    expect(mocks.updateMediaItem).not.toHaveBeenCalled()
    expect(mocks.patchMediaMetadata).not.toHaveBeenCalled()
  })
})
