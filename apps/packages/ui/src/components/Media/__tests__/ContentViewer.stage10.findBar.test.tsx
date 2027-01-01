import React from 'react'
import { findTextRanges } from '../hooks/useTranscriptDisplay'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  ContentViewer,
  findInContentOffsets,
  getNextFindMatchIndex
} from '../ContentViewer'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (_key: string, fallbackOrOptions?: string | { defaultValue?: string }) => {
      if (typeof fallbackOrOptions === 'string') return fallbackOrOptions
      return fallbackOrOptions?.defaultValue || _key
    }
  })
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
  useMediaReadingProgress: vi.fn()
}))

vi.mock('../AnalysisModal', () => ({
  AnalysisModal: () => null
}))

vi.mock('../AnalysisEditModal', () => ({
  AnalysisEditModal: () => null
}))

vi.mock('../VersionHistoryPanel', () => ({
  VersionHistoryPanel: () => null
}))

vi.mock('../DeveloperToolsSection', () => ({
  DeveloperToolsSection: () => null
}))

vi.mock('../DiffViewModal', () => ({
  DiffViewModal: () => null
}))

vi.mock('@/components/Common/MarkdownPreview', () => ({
  // Like the real preview, a [text](url) link shows only its text.
  MarkdownPreview: ({ content }: { content: string }) => (
    <div>{content.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')}</div>
  )
}))

const baseSelectedMedia = {
  kind: 'media' as const,
  id: 320,
  title: 'Findable media',
  raw: {},
  meta: { type: 'document' }
}

describe('ContentViewer stage 10 find helpers', () => {
  it('keeps literal matches in the original UTF-16 positions', () => {
    expect(findInContentOffsets('İa.A🧭A', 'a')).toEqual([1, 3, 6])
    expect(findInContentOffsets('İa.A🧭A', '.')).toEqual([2])
    expect(findInContentOffsets('Aa[]aaa', '[]')).toEqual([2])
    expect(findInContentOffsets('İİ', 'İ')).toEqual([0, 1])
  })

  it('creates DOM ranges without lowercasing the source text', () => {
    const root = document.createElement('div')
    root.textContent = 'İa.A'
    const ranges = findTextRanges(root, 'a')
    expect(ranges.map(range => range.toString())).toEqual(['a', 'A'])
  })

  it('finds all case-insensitive match offsets', () => {
    expect(findInContentOffsets('Alpha beta alpha ALPHA', 'alpha')).toEqual([0, 11, 17])
    expect(findInContentOffsets('Alpha beta alpha ALPHA', '  ALPHA  ')).toEqual([
      0, 11, 17
    ])
    expect(findInContentOffsets('abc', '')).toEqual([])
    expect(findInContentOffsets('', 'abc')).toEqual([])
  })

  it('cycles next/previous match indices', () => {
    expect(getNextFindMatchIndex(-1, 3, 1)).toBe(0)
    expect(getNextFindMatchIndex(-1, 3, -1)).toBe(2)
    expect(getNextFindMatchIndex(0, 3, 1)).toBe(1)
    expect(getNextFindMatchIndex(2, 3, 1)).toBe(0)
    expect(getNextFindMatchIndex(0, 3, -1)).toBe(2)
    expect(getNextFindMatchIndex(2, 3, -1)).toBe(1)
    expect(getNextFindMatchIndex(1, 0, 1)).toBe(-1)
  })
})

describe('ContentViewer find in rendered content (2026-12-11 review F7)', () => {
  class FakeHighlight {
    ranges: Range[]
    constructor(...ranges: Range[]) {
      this.ranges = ranges
    }
  }
  let highlights: Map<string, FakeHighlight>

  beforeEach(() => {
    highlights = new Map()
    vi.stubGlobal('Highlight', FakeHighlight)
    vi.stubGlobal('CSS', Object.assign(Object.create(globalThis.CSS ?? null), { highlights }))
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  const openFindAndType = async (query: string) => {
    const user = userEvent.setup()
    document.body.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'f', ctrlKey: true, bubbles: true, cancelable: true })
    )
    await user.type(await screen.findByTestId('content-find-input'), query)
    return user
  }

  it('highlights every rendered match and moves the active highlight with Next', async () => {
    render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'Alpha beta alpha'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="markdown"
      />
    )
    const user = await openFindAndType('alpha')

    await waitFor(() => expect(highlights.get('media-find')?.ranges).toHaveLength(2))
    expect(highlights.get('media-find')!.ranges.map(String)).toEqual(['Alpha', 'alpha'])
    expect(String(highlights.get('media-find-active')!.ranges[0])).toBe('Alpha')

    await user.click(screen.getByTestId('content-find-next'))
    await waitFor(() =>
      expect(highlights.get('media-find-active')!.ranges[0].startOffset).toBe(11)
    )
  })

  it('counts the rendered matches, not matches hidden in markup', async () => {
    render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'[alpha](https://example.com/alpha) beta'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="markdown"
      />
    )
    await openFindAndType('alpha')

    await waitFor(() => expect(highlights.get('media-find')?.ranges).toHaveLength(1))
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('1/1')
  })

  it('highlights the new nodes when the rendered content is replaced (lazy preview loading)', async () => {
    render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'Alpha beta alpha'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="markdown"
      />
    )
    await openFindAndType('alpha')
    await waitFor(() => expect(highlights.get('media-find')?.ranges).toHaveLength(2))

    const root = highlights.get('media-find')!.ranges[0].startContainer.parentElement!.parentElement!
    act(() => {
      root.innerHTML = '<p>Alpha beta alpha</p>'
    })

    await waitFor(() =>
      expect(highlights.get('media-find')?.ranges.map(String)).toEqual(['Alpha', 'alpha'])
    )
  })

  it('highlights the content again after the Content section is collapsed and expanded', async () => {
    render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'Alpha beta alpha'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="markdown"
      />
    )
    const user = await openFindAndType('alpha')
    await waitFor(() => expect(highlights.get('media-find')?.ranges).toHaveLength(2))

    const contentToggle = screen
      .getAllByRole('button', { name: 'Content' })
      .find((button) => button.hasAttribute('aria-expanded'))!
    await user.click(contentToggle)
    await user.click(contentToggle)

    await waitFor(() =>
      expect(highlights.get('media-find')?.ranges.map(String)).toEqual(['Alpha', 'alpha'])
    )
  })

  it('announces the match count politely', async () => {
    render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'alpha beta alpha'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="markdown"
      />
    )
    await openFindAndType('alpha')

    expect(screen.getByTestId('content-find-count')).toHaveAttribute('aria-live', 'polite')
  })
})

describe('ContentViewer stage 10 scoped find bar', () => {
  it('opens via Ctrl+F, focuses input, and navigates matches', async () => {
    const user = userEvent.setup()
    render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'alpha beta alpha'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="plain"
      />
    )

    const openEvent = new KeyboardEvent('keydown', {
      key: 'f',
      ctrlKey: true,
      bubbles: true,
      cancelable: true
    })
    document.body.dispatchEvent(openEvent)

    expect(openEvent.defaultPrevented).toBe(true)
    const findInput = await screen.findByTestId('content-find-input')
    expect(findInput).toHaveFocus()

    await user.type(findInput, 'alpha')

    expect(screen.getByTestId('content-find-count')).toHaveTextContent('1/2')
    expect(screen.getAllByText('alpha').length).toBeGreaterThanOrEqual(2)

    await user.click(screen.getByTestId('content-find-next'))
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('2/2')

    await user.click(screen.getByTestId('content-find-next'))
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('1/2')

    await user.click(screen.getByTestId('content-find-prev'))
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('2/2')
  })

  it('does not hijack Ctrl+F for targets outside the content viewer', () => {
    render(
      <>
        <button type="button" data-testid="outside-control">
          outside
        </button>
        <ContentViewer
          selectedMedia={baseSelectedMedia}
          content={'alpha beta alpha'}
          mediaDetail={{ type: 'document' }}
        />
      </>
    )

    const outside = screen.getByTestId('outside-control')
    const openEvent = new KeyboardEvent('keydown', {
      key: 'f',
      ctrlKey: true,
      bubbles: true,
      cancelable: true
    })
    outside.dispatchEvent(openEvent)

    expect(openEvent.defaultPrevented).toBe(false)
    expect(screen.queryByTestId('content-find-bar')).not.toBeInTheDocument()
  })

  it('closes and resets find state on media switch', async () => {
    const user = userEvent.setup()
    const { rerender } = render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'alpha beta alpha'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="plain"
      />
    )

    await user.click(screen.getByTestId('content-find-toggle'))
    const findInput = await screen.findByTestId('content-find-input')
    await user.type(findInput, 'alpha')
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('1/2')

    rerender(
      <ContentViewer
        selectedMedia={{
          ...baseSelectedMedia,
          id: 321,
          title: 'New item'
        }}
        content={'gamma delta'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="plain"
      />
    )

    expect(screen.queryByTestId('content-find-bar')).not.toBeInTheDocument()
  })

  it('supports Escape and Enter navigation from find input', async () => {
    const user = userEvent.setup()
    render(
      <ContentViewer
        selectedMedia={baseSelectedMedia}
        content={'alpha beta alpha'}
        mediaDetail={{ type: 'document' }}
        contentDisplayMode="plain"
      />
    )

    await user.click(screen.getByTestId('content-find-toggle'))
    const findInput = await screen.findByTestId('content-find-input')
    await user.type(findInput, 'alpha')
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('1/2')

    fireEvent.keyDown(findInput, { key: 'Enter' })
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('2/2')

    fireEvent.keyDown(findInput, { key: 'Enter', shiftKey: true })
    expect(screen.getByTestId('content-find-count')).toHaveTextContent('1/2')

    fireEvent.keyDown(findInput, { key: 'Escape' })
    expect(screen.queryByTestId('content-find-bar')).not.toBeInTheDocument()
  })
})

describe('ContentViewer item counter', () => {
  it('shows the position when the item is in the result list', () => {
    render(<ContentViewer selectedMedia={baseSelectedMedia} content="alpha" totalResults={20} currentIndex={4} />)
    expect(screen.getByText('5/20')).toBeInTheDocument()
  })

  it('does not claim a position for an item outside the current page', () => {
    render(<ContentViewer selectedMedia={baseSelectedMedia} content="alpha" totalResults={20} currentIndex={-1} />)
    expect(screen.queryByText(/^\d+\/20$/)).not.toBeInTheDocument()
  })
})
