import React from 'react'
import { fireEvent, render, screen } from '@testing-library/react'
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

describe('ContentViewerMetadataEditor accessible names', () => {
  // 2026-12-11 /media review F10: the edit-mode cancel control was an unnamed icon.
  it('names the icon-only cancel button while editing', () => {
    render(
      <ContentViewerMetadataEditor
        selectedMedia={{ kind: 'media', id: 1, title: 'Talk', raw: { id: 1 } } as any}
        mediaId={1}
        active={false}
      />
    )
    fireEvent.click(screen.getByTestId('media-edit-metadata-button'))

    expect(screen.getByRole('button', { name: 'Cancel' })).toBeInTheDocument()
  })
})
