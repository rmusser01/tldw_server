import React from 'react'
import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { ContentViewerMetadataEditor } from '../ContentViewerMetadataEditor'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string | { defaultValue?: string }) =>
      typeof fallback === 'string' ? fallback : fallback?.defaultValue ?? _key
  })
}))

vi.mock('@/services/tldw/TldwApiClient', () => ({ tldwClient: {} }))
vi.mock('@/services/tldw/media-paths', () => ({ fetchLinkedDocumentChats: vi.fn() }))

describe('ContentViewerMetadataEditor saved bibliographic metadata', () => {
  // 2026-12-11 /media review F2: list rows carry no author or safe_metadata,
  // so saved values only reach the editor through the fetched detail.
  it('shows the author and DOI from the fetched detail when the list row has neither', () => {
    render(
      <ContentViewerMetadataEditor
        selectedMedia={{ kind: 'media', id: 1, title: 'Talk', raw: { id: 1, title: 'Talk', type: 'video' } } as any}
        mediaDetail={{ media_id: 1, author: 'Ux Reviewer', safe_metadata: { doi: '10.1234/ux.review.2026' } }}
        mediaId={1}
        active={false}
      />
    )

    expect(screen.getByText('Ux Reviewer')).toBeInTheDocument()
    expect(screen.getByText('10.1234/ux.review.2026')).toBeInTheDocument()
  })

  it('keeps a cleared author cleared instead of showing the stale list value', () => {
    render(
      <ContentViewerMetadataEditor
        selectedMedia={{ kind: 'media', id: 1, title: 'Talk', meta: { author: 'Old Author' }, raw: { id: 1 } } as any}
        mediaDetail={{ media_id: 1, author: null, safe_metadata: null }}
        mediaId={1}
        active={false}
      />
    )

    expect(screen.queryByText('Old Author')).not.toBeInTheDocument()
  })
})
