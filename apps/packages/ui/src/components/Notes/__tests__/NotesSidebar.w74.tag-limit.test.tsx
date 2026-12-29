/**
 * W7-4 (decision 40, #3101): a notes search takes at most 20 tags, counting
 * the Inbox tag, the saved filter's tags and the picked tags together. The
 * tag picker stops there and says why, the sidebar names any tags left out,
 * and an older saved filter trimmed to 20 tags says so.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import { buildNotesSidebarProps, translateWithDefaults } from './notes-sidebar-test-props'
import { openFilterSortPanel } from './notes-filter-sort-helpers'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

const tags = (count: number, prefix: string) =>
  Array.from({ length: count }, (_value, index) => `${prefix}${index + 1}`)

const savedFilter = (keywords: string[], droppedKeywords?: string[]) => ({
  id: 3,
  name: 'Reading',
  keywords,
  ...(droppedKeywords ? { droppedKeywords } : {})
})

const renderWithFilter = (
  keywords: string[],
  picked: string[],
  overrides: Parameters<typeof buildNotesSidebarProps>[0] = {}
) => {
  const notebook = savedFilter(keywords)
  return render(
    <NotesSidebar
      {...buildNotesSidebarProps({
        keywordTokens: picked,
        keywordOptions: [...picked, 'extra'],
        notebookOptions: [notebook],
        selectedNotebookId: notebook.id,
        selectedNotebook: notebook,
        ...overrides
      })}
    />
  )
}

const openTagOptions = async (): Promise<HTMLElement[]> => {
  await openFilterSortPanel()
  fireEvent.mouseDown(screen.getByRole('combobox', { name: 'Filter by tag' }))
  return waitFor(() => {
    const options = Array.from(
      document.querySelectorAll<HTMLElement>('.ant-select-item-option')
    )
    if (options.length === 0) throw new Error('tag options did not open')
    return options
  })
}

// The section remembers being open, so open it only when it is closed.
const openOrganize = async () => {
  await openFilterSortPanel()
  const toggle = screen.getByTestId('notes-section-organize-toggle')
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle)
}

describe('NotesSidebar tag limit (W7-4)', () => {
  afterEach(cleanup)

  it('stops picking at 20 tags with Inbox and the saved filter, and says why', async () => {
    renderWithFilter(tags(15, 's'), tags(4, 'p'), { inboxScope: true })

    expect(screen.getByTestId('notes-tag-limit-notice')).toHaveTextContent(
      'Up to 20 tags can filter the list at once, counting Inbox and the saved filter. Remove a tag to pick another.'
    )
    const options = await openTagOptions()
    const extra = options.find((option) => option.textContent === 'extra')
    expect(extra).toHaveClass('ant-select-item-option-disabled')
  })

  it('names the tags that are left out when the list is over 20', () => {
    renderWithFilter(tags(15, 's'), tags(6, 'p'))

    expect(screen.getByTestId('notes-tag-limit-notice')).toHaveTextContent(
      'Up to 20 tags can filter the list at once, counting Inbox and the saved filter. Not applied: p6.'
    )
  })

  // No picked tag to remove: the saved filter alone (with Inbox) fills the cap.
  it('says the saved filter fills the limit when no tag is picked', () => {
    renderWithFilter(tags(19, 's'), [], { inboxScope: true })

    expect(screen.getByTestId('notes-tag-limit-notice')).toHaveTextContent(
      'Up to 20 tags can filter the list at once, counting Inbox and the saved filter. The saved filter leaves no room for more, so clear it to pick tags.'
    )
  })

  it('lets the reader keep picking under the limit', async () => {
    renderWithFilter(tags(3, 's'), tags(2, 'p'))

    expect(screen.getByTestId('notes-tag-limit-notice')).toBeEmptyDOMElement()
    const options = await openTagOptions()
    const extra = options.find((option) => option.textContent === 'extra')
    expect(extra).not.toHaveClass('ant-select-item-option-disabled')
  })

  it('names the tags an older saved filter left out when it was trimmed to 20', async () => {
    const notebook = savedFilter(tags(20, 's'), ['s21', 's22', 's23'])
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          notebookOptions: [notebook],
          selectedNotebookId: notebook.id,
          selectedNotebook: notebook
        })}
      />
    )
    await openOrganize()

    expect(screen.getByTestId('notes-notebook-trimmed-notice')).toHaveTextContent(
      'This saved filter had 23 tags. Notes search takes at most 20, so it uses the first 20. Left out: s21, s22, s23.'
    )
  })

  it('shows no trimmed notice for a filter that fits', async () => {
    const notebook = savedFilter(tags(5, 's'))
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          notebookOptions: [notebook],
          selectedNotebookId: notebook.id,
          selectedNotebook: notebook
        })}
      />
    )
    await openOrganize()

    expect(screen.queryByTestId('notes-notebook-trimmed-notice')).not.toBeInTheDocument()
  })
})
