/**
 * Notes search sits above Views (NL-04, paired with NL-12 and decision 16):
 * it is the sidebar's first control after the header, so the reader reaches
 * it first by eye and by Tab, in Notes and in Trash alike.
 */
import React from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import { buildNotesSidebarProps, translateWithDefaults } from './notes-sidebar-test-props'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

const precedes = (first: Element, second: Element): boolean =>
  Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

describe('NotesSidebar search placement', () => {
  afterEach(cleanup)

  it('puts the search and sort row above Views, after New note', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)

    const newNote = screen.getByTestId('notes-new-note-button')
    const search = screen.getByRole('textbox', { name: 'Search notes' })
    const sort = screen.getByTestId('notes-sort-select')
    const views = screen.getByTestId('notes-list-mode-switch')

    expect(precedes(newNote, search)).toBe(true)
    expect(precedes(search, sort)).toBe(true)
    expect(precedes(sort, views)).toBe(true)
  })

  // The Filter & sort panel opens straight under the search it belongs to, above the views row (RN-NAV-01).
  it('keeps the filters in the panel under the search, above Views', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)

    expect(
      precedes(
        screen.getByTestId('notes-section-filters'),
        screen.getByTestId('notes-list-mode-switch')
      )
    ).toBe(true)
  })

  it('puts the Trash search above Views in Trash', () => {
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listMode: 'trash',
          trashQuery: '',
          setTrashQuery: vi.fn()
        })}
      />
    )

    expect(
      precedes(
        screen.getByTestId('notes-trash-search'),
        screen.getByTestId('notes-list-mode-switch')
      )
    ).toBe(true)
  })
})
