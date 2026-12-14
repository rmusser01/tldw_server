/**
 * NL-12 (#3101, decision 16): the Views panel splits its two choices. Notes
 * and Trash are a segmented radio group, the view is a "View" select whose
 * options each say what the view shows, and the list header names the view.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import { buildNotesSidebarProps, translateWithDefaults } from './notes-sidebar-test-props'
import { openNotesViewSelect } from './notes-view-select-test-utils'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

describe('NotesSidebar Notes/Trash and View controls (NL-12)', () => {
  afterEach(cleanup)

  it('shows Notes and Trash as one radio group with a tinted selection', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)

    const group = screen.getByRole('radiogroup', { name: 'Notes or Trash' })
    const notes = within(group).getByRole('radio', { name: 'Notes' })
    const trash = within(group).getByRole('radio', { name: 'Trash' })
    expect(notes).toBeChecked()
    expect(trash).not.toBeChecked()
    expect(notes).toHaveAttribute('data-testid', 'notes-mode-active')
    expect(trash).toHaveAttribute('data-testid', 'notes-mode-trash')
    // The selection is tinted, not a filled primary button.
    expect(notes).toHaveClass('bg-primary/10')
    expect(notes).not.toHaveClass('ant-btn-primary')
  })

  it('keeps one tab stop in the group, on the selected choice', () => {
    render(<NotesSidebar {...buildNotesSidebarProps({ listMode: 'trash' })} />)

    expect(screen.getByRole('radio', { name: 'Trash' })).toHaveAttribute('tabindex', '0')
    expect(screen.getByRole('radio', { name: 'Notes' })).toHaveAttribute('tabindex', '-1')
  })

  it('moves between Notes and Trash with the arrow keys', () => {
    const switchListMode = vi.fn()
    const { rerender } = render(
      <NotesSidebar {...buildNotesSidebarProps({ switchListMode })} />
    )

    fireEvent.keyDown(screen.getByRole('radio', { name: 'Notes' }), { key: 'ArrowRight' })
    expect(switchListMode).toHaveBeenLastCalledWith('trash')
    expect(screen.getByRole('radio', { name: 'Trash' })).toHaveFocus()

    rerender(<NotesSidebar {...buildNotesSidebarProps({ switchListMode, listMode: 'trash' })} />)
    fireEvent.keyDown(screen.getByRole('radio', { name: 'Trash' }), { key: 'ArrowLeft' })
    expect(switchListMode).toHaveBeenLastCalledWith('active')
    expect(screen.getByRole('radio', { name: 'Notes' })).toHaveFocus()
  })

  it('switches with a click', () => {
    const switchListMode = vi.fn()
    render(<NotesSidebar {...buildNotesSidebarProps({ switchListMode })} />)

    fireEvent.click(screen.getByRole('radio', { name: 'Trash' }))

    expect(switchListMode).toHaveBeenCalledWith('trash')
  })

  it('offers the views in a View select, each with a one-line description', async () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)

    expect(screen.getByRole('combobox', { name: 'View' })).toBeInTheDocument()
    await openNotesViewSelect()

    const descriptions = Object.fromEntries(
      ['List', 'Timeline', 'Inbox', 'Collection', 'Graph', 'Tasks'].map((name) => {
        const option = screen.getByRole('option', { name })
        return [name, option.getAttribute('aria-describedby') ? 'described' : 'missing']
      })
    )
    expect(descriptions).toEqual({
      List: 'described',
      Timeline: 'described',
      Inbox: 'described',
      Collection: 'described',
      Graph: 'described',
      Tasks: 'described'
    })
    expect(screen.getByRole('option', { name: 'Inbox' })).toHaveAccessibleDescription(
      'Notes saved from browser capture.'
    )
    expect(screen.getByRole('option', { name: 'List' })).toHaveAttribute('aria-selected', 'true')
  })

  it('picks a view from the View select', async () => {
    const setListViewMode = vi.fn()
    const setPage = vi.fn()
    render(<NotesSidebar {...buildNotesSidebarProps({ setListViewMode, setPage })} />)

    await openNotesViewSelect()
    fireEvent.click(screen.getByTestId('notes-view-mode-timeline'))

    expect(setListViewMode).toHaveBeenCalledWith('timeline')
    expect(setPage).toHaveBeenCalledWith(1)
  })

  it('shows the current view in the select', () => {
    render(<NotesSidebar {...buildNotesSidebarProps({ listViewMode: 'graph' })} />)

    expect(screen.getByTestId('notes-view-select')).toHaveTextContent('Graph')
  })

  it('has no View select in Trash', () => {
    render(<NotesSidebar {...buildNotesSidebarProps({ listMode: 'trash' })} />)

    expect(screen.queryByRole('combobox', { name: 'View' })).not.toBeInTheDocument()
  })

  it('names the current view in the list header', () => {
    const { rerender } = render(
      <NotesSidebar {...buildNotesSidebarProps({ listViewMode: 'inbox' })} />
    )
    expect(screen.getByTestId('notes-sidebar-header-label')).toHaveTextContent('Notes · Inbox')

    rerender(<NotesSidebar {...buildNotesSidebarProps({ listViewMode: 'moodboard' })} />)
    expect(screen.getByTestId('notes-sidebar-header-label')).toHaveTextContent('Notes · Collection')

    rerender(<NotesSidebar {...buildNotesSidebarProps({ listMode: 'trash' })} />)
    expect(screen.getByTestId('notes-sidebar-header-label')).toHaveTextContent(/^Trash$/)
  })
})
