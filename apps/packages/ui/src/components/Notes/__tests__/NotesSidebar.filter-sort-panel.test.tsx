/**
 * RN-NAV-01: sort, saved filters, filters and page size fold into one
 * Filter & sort panel, closed by default, so the list gets the room.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import { buildNotesSidebarProps, translateWithDefaults } from './notes-sidebar-test-props'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

describe('NotesSidebar Filter & sort panel', () => {
  beforeEach(() => localStorage.clear())
  afterEach(cleanup)

  it('starts closed with the sort select hidden', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)
    const toggle = screen.getByTestId('notes-filter-sort-toggle')
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(toggle).toHaveAttribute('aria-controls', 'notes-filter-sort-panel')
    expect(toggle).toHaveAccessibleName('Filter and sort')
    expect(screen.getByTestId('notes-sort-select')).not.toBeVisible()
  })

  it('opens on click and remembers it', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)
    fireEvent.click(screen.getByTestId('notes-filter-sort-toggle'))
    expect(screen.getByTestId('notes-filter-sort-toggle')).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByTestId('notes-sort-select')).toBeVisible()
    expect(localStorage.getItem('notes-filter-sort-open')).toBe('true')
  })

  it('shows the active filter count and summary while closed', () => {
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          keywordTokens: ['rag'],
          activeFilterSummary: { countText: '1 note', detailsText: 'Tags: rag' }
        })}
      />
    )
    const toggle = screen.getByTestId('notes-filter-sort-toggle')
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(within(toggle).getByText('1')).toBeInTheDocument()
    expect(screen.getByTestId('notes-active-filter-summary')).toBeVisible()
  })

  // The toggle's aria-label hides its badge, so the count is its description.
  it('announces the active filter count with the toggle', () => {
    render(<NotesSidebar {...buildNotesSidebarProps({ keywordTokens: ['rag'] })} />)
    const toggle = screen.getByTestId('notes-filter-sort-toggle')
    expect(toggle).toHaveAccessibleName('Filter and sort')
    expect(toggle).toHaveAccessibleDescription('Active filters: 1')
  })

  it('names the open panel as a region for landmark navigation', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)
    fireEvent.click(screen.getByTestId('notes-filter-sort-toggle'))
    expect(screen.getByRole('region', { name: 'Filter and sort' })).toBe(
      screen.getByTestId('notes-filter-sort-panel')
    )
  })

  it('no longer shows the paging hint', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)
    expect(screen.queryByText('Showing notes in pages for faster loading.')).not.toBeInTheDocument()
  })

  it('holds the page size select, wired to the page change', () => {
    const setPageSize = vi.fn()
    const setPage = vi.fn()
    render(<NotesSidebar {...buildNotesSidebarProps({ setPageSize, setPage })} />)
    fireEvent.click(screen.getByTestId('notes-filter-sort-toggle'))
    const select = screen.getByTestId('notes-page-size-select')
    expect(select).toBeVisible()
    fireEvent.mouseDown(within(select).getByRole('combobox'))
    fireEvent.click(screen.getByTitle('50 / page'))
    expect(setPageSize).toHaveBeenCalledWith(50)
    expect(setPage).toHaveBeenCalledWith(1)
  })

  it('collapses Recent by default', () => {
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({ recentNotes: [{ id: '1', title: 'One' }] })}
      />
    )
    expect(screen.getByTestId('notes-section-recent-toggle')).toHaveAttribute('aria-expanded', 'false')
  })
})
