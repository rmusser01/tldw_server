/**
 * Notes search sits above Views (NL-04, paired with NL-12 and decision 16):
 * it is the sidebar's first control after the header, so the reader reaches
 * it first by eye and by Tab, in Notes and in Trash alike.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import { buildNotesSidebarProps, translateWithDefaults } from './notes-sidebar-test-props'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

const trial = vi.hoisted(() => ({ enabled: false }))
vi.mock('@plasmohq/storage/hook', () => ({
  useStorage: (key: string, fallback: unknown) => [
    key === 'ff_workspaceFilterChips' ? trial.enabled : fallback, vi.fn()
  ]
}))

const precedes = (first: Element, second: Element): boolean =>
  Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

describe('NotesSidebar search placement', () => {
  afterEach(() => {
    trial.enabled = false
    cleanup()
  })

  it('removes only picked tags and keeps focus at the remaining chip or search', () => {
    const handleKeywordFilterChange = vi.fn()
    const props = buildNotesSidebarProps({ queryInput: 'keep me', handleKeywordFilterChange })
    const panel = (keywordTokens: string[]) => <NotesSidebar {...props} keywordTokens={keywordTokens} />
    const { rerender } = render(panel(['alpha', 'beta']))
    expect(screen.queryByRole('button', { name: 'Remove filter alpha' })).toBeNull()
    trial.enabled = true
    rerender(panel(['alpha', 'beta']))
    const search = screen.getByRole('textbox', { name: 'Search notes' })
    const alpha = screen.getByRole('button', { name: 'Remove filter alpha' })
    expect(precedes(search, alpha)).toBe(true)
    alpha.focus()
    fireEvent.click(alpha)
    expect(handleKeywordFilterChange).toHaveBeenCalledWith(['beta'])
    rerender(panel(['beta']))
    const beta = screen.getByRole('button', { name: 'Remove filter beta' })
    expect(beta).toHaveFocus()
    fireEvent.click(beta)
    expect(handleKeywordFilterChange).toHaveBeenLastCalledWith([])
    rerender(panel([]))
    expect(search).toHaveFocus()
    expect(search).toHaveValue('keep me')
    expect(props.handleClearFilters).not.toHaveBeenCalled()
  })

  it('keeps required and omitted tags out of the removable controls and hides them in Trash', () => {
    trial.enabled = true
    const keywords = Array.from({ length: 19 }, (_, i) => 'tag-' + i)
    const props = buildNotesSidebarProps({
      selectedNotebook: { id: 3, name: 'Work', keywords },
      keywordTokens: ['tag-0', 'Alpha', 'omitted'],
      handleKeywordFilterChange: vi.fn()
    })
    const { rerender } = render(<NotesSidebar {...props} />)
    expect(screen.getAllByRole('button', { name: /^Remove filter / })).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: 'Remove filter Alpha' }))
    expect(props.handleKeywordFilterChange).toHaveBeenCalledWith(['tag-0', 'omitted'])
    rerender(<NotesSidebar {...props} listMode="trash" />)
    expect(screen.queryByRole('button', { name: /^Remove filter / })).toBeNull()
  })

  it('exposes the picked part of an overlapping Any filter and leaves its saved requirement intact', () => {
    trial.enabled = true
    const saved = { id: 3, name: 'Projects', keywords: ['work'] }
    const props = buildNotesSidebarProps({
      selectedNotebook: saved,
      tagMatch: 'any',
      tagMatchApplies: true,
      handleKeywordFilterChange: vi.fn()
    })
    const panel = (keywordTokens: string[]) => <NotesSidebar {...props} keywordTokens={keywordTokens} />
    const { rerender } = render(panel(['Red', 'Work', 'Blue']))
    const work = screen.getByRole('button', { name: 'Remove filter Work' })
    expect(work.closest('[role="group"]')).toHaveAccessibleDescription(/Any of these tags.*already required/)
    work.focus()
    fireEvent.click(work)
    expect(props.handleKeywordFilterChange).toHaveBeenCalledWith(['Red', 'Blue'])
    expect(saved.keywords).toEqual(['work'])
    rerender(panel(['Red', 'Blue']))
    const blue = screen.getByRole('button', { name: 'Remove filter Blue' })
    expect(blue).toHaveFocus()
    expect(blue.closest('[role="group"]')).toHaveAccessibleDescription('Any of these tags')
    rerender(<NotesSidebar {...props} keywordTokens={['Red', 'Blue']} tagMatch="all" />)
    expect(blue.closest('[role="group"]')).toHaveAccessibleDescription('All these tags')
  })

  it('keeps capped and unpicked tags out of Any, including case variants', () => {
    trial.enabled = true
    const keywords = Array.from({ length: 19 }, (_, i) => 'tag-' + i)
    const props = buildNotesSidebarProps({
      selectedNotebook: { id: 3, name: 'Work', keywords },
      keywordTokens: ['tag-0', 'TAG-0', 'Alpha', 'omitted'],
      tagMatch: 'any',
      handleKeywordFilterChange: vi.fn()
    })
    render(<NotesSidebar {...props} />)
    expect(screen.getAllByRole('button', { name: /^Remove filter / })).toHaveLength(2)
    expect(screen.queryByRole('button', { name: 'Remove filter omitted' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /^Remove filter tag-0$/i }))
    expect(props.handleKeywordFilterChange).toHaveBeenCalledWith(['Alpha', 'omitted'])
  })

  it('puts the search and sort row above Views, after New note', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)

    const newNote = screen.getByTestId('notes-new-note-button')
    const search = screen.getByRole('textbox', { name: 'Search notes' })
    const sort = screen.getByTestId('notes-sort-select')
    const views = screen.getByTestId('notes-section-view-organize')

    expect(precedes(newNote, search)).toBe(true)
    expect(precedes(search, sort)).toBe(true)
    expect(precedes(sort, views)).toBe(true)
  })

  it('keeps the filters below Views', () => {
    render(<NotesSidebar {...buildNotesSidebarProps()} />)

    expect(
      precedes(
        screen.getByTestId('notes-section-view-organize'),
        screen.getByTestId('notes-section-filters')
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
        screen.getByTestId('notes-section-view-organize')
      )
    ).toBe(true)
  })
})
