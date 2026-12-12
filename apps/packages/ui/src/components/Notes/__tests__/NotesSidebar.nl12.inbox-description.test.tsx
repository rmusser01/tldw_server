/**
 * NL-12 review: the Inbox view's description ("Notes saved from browser
 * capture.") was in a hover-only tooltip. It is now the View select option's
 * accessible description, so keyboard, screen-reader and touch users get it too.
 * The closed View select also carries the current view's description, as the
 * Inbox button did before NL-12 made the views a select.
 */
import React from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import { buildNotesSidebarProps, translateWithDefaults } from './notes-sidebar-test-props'
import { openNotesViewSelect } from './notes-view-select-test-utils'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

describe('NotesSidebar Inbox description', () => {
  afterEach(cleanup)

  it('describes the Inbox view without needing a hover', async () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)
    await openNotesViewSelect()

    expect(screen.getByTestId('notes-view-mode-inbox')).toHaveAccessibleDescription(
      'Notes saved from browser capture.'
    )
  })

  it('describes the current view on the closed View select', () => {
    const { rerender } = render(
      <NotesSidebar {...buildNotesSidebarProps({ listViewMode: 'inbox' })} />
    )

    expect(screen.getByRole('combobox', { name: 'View' })).toHaveAccessibleDescription(
      'Notes saved from browser capture.'
    )

    rerender(<NotesSidebar {...buildNotesSidebarProps({ listViewMode: 'timeline' })} />)
    expect(screen.getByRole('combobox', { name: 'View' })).toHaveAccessibleDescription(
      'Notes grouped by the day they last changed.'
    )
  })
})
