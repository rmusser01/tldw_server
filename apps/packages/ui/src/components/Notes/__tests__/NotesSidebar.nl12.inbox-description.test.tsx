/**
 * NL-12 review: the Inbox description ("Notes saved from browser capture.")
 * was in a hover-only tooltip. It is now the Inbox radio's accessible
 * description, so keyboard, screen-reader and touch users get it too. The
 * closed View select carries the current view's description.
 */
import React from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import { buildNotesSidebarProps, translateWithDefaults } from './notes-sidebar-test-props'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

describe('NotesSidebar Inbox description', () => {
  afterEach(cleanup)

  it('describes the Inbox without needing a hover', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)

    expect(screen.getByRole('radio', { name: 'Inbox' })).toHaveAccessibleDescription(
      'Notes saved from browser capture.'
    )
  })

  it('describes the current view on the closed View select', () => {
    render(<NotesSidebar {...buildNotesSidebarProps({ listViewMode: 'timeline' })} />)
    expect(screen.getByRole('combobox', { name: 'View' })).toHaveAccessibleDescription(
      'Notes grouped by the month they last changed.'
    )
  })
})
