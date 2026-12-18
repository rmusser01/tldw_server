import React from 'react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import NotesSidebar from '../NotesSidebar'
import {
  buildNotesSidebarProps,
  translateWithDefaults
} from './notes-sidebar-test-props'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translateWithDefaults })
}))

const collection = { id: 7, name: 'Inspiration', description: null, version: 1 }

describe('NotesSidebar Collection view (NL-13)', () => {
  beforeEach(() => {
    localStorage.clear()
  })
  afterEach(cleanup)
  it('names a blank collection card without exposing its ID', () => {
    render(<NotesSidebar {...buildNotesSidebarProps({
      listViewMode: 'moodboard', moodboards: [collection], selectedMoodboardId: 7,
      selectedMoodboard: collection, total: 1, filteredCount: 1,
      visibleNotes: [{ id: 'internal', title: '' }]
    })} />)
    expect(screen.getByTestId('notes-moodboard-card-internal')).toHaveAccessibleName('Untitled note')
  })
  it('shows the whole cover initial without repeating it in the accessible name', () => {
    const title = '👩🏽‍💻 Research'
    render(<NotesSidebar {...buildNotesSidebarProps({
      listViewMode: 'moodboard', moodboards: [collection], selectedMoodboardId: 7,
      selectedMoodboard: collection, total: 2, filteredCount: 2,
      visibleNotes: [{ id: 1, title }, { id: 2, title: 'Map', cover_image_url: '/cover.png' }]
    })} />)
    const card = screen.getByTestId('notes-moodboard-card-1')
    expect(within(card).getByText('👩🏽‍💻')).toHaveAttribute('aria-hidden', 'true')
    expect(card).toHaveAccessibleName(title)
    expect(screen.getByTestId('notes-moodboard-card-2')).toHaveAccessibleName('Map')
  })

  it('reads collection excerpts as plain text and keeps the original note action', () => {
    const handleSelectNote = vi.fn(async () => {})
    const marker = '<!-- tldw-knowledge:v1:' + encodeURIComponent(JSON.stringify({ origin: 'knowledge_qa' })) + ' -->'
    const visibleNotes = [
      { id: 1, title: 'Sketch', content_preview: '# Sketch\n\n**Keep** the [plan](https://example.com)\n- [x] [[Draft]]', content: 'Older body' },
      { id: 2, title: 'Review', content: '## Review\nUse `total`\n' + marker },
      { id: 3, title: 'Short', content_preview: 'Summary\n<!-- tldw-knowledge:v1:%7B%22origin%22...' },
      { id: 4, title: 'Title only', content_preview: '# Title only' }
    ]
    render(<NotesSidebar {...buildNotesSidebarProps({
      listViewMode: 'moodboard', moodboards: [collection], selectedMoodboardId: 7,
      selectedMoodboard: collection, total: 4, filteredCount: 4, visibleNotes, handleSelectNote
    })} />)
    const card = screen.getByTestId('notes-moodboard-card-1')
    expect(within(card).getByText('Keep the plan Draft')).toHaveClass('line-clamp-4', '[overflow-wrap:anywhere]')
    expect(card).not.toHaveTextContent('Older body')
    expect(within(screen.getByTestId('notes-moodboard-card-2')).getByText('Use total')).toBeVisible()
    expect(within(screen.getByTestId('notes-moodboard-card-3')).getByText('Summary')).toBeVisible()
    expect(screen.getByTestId('notes-moodboard-view')).not.toHaveTextContent('tldw-knowledge')
    expect(screen.getByTestId('notes-moodboard-card-4')).not.toHaveTextContent('# Title only')
    fireEvent.click(card)
    expect(handleSelectNote).toHaveBeenCalledWith(1)
  })

  it('keeps a compact removal target on manually added notes and enlarges it for touch', () => {
    const removeNoteFromMoodboard = vi.fn(async () => {})
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection,
          total: 1,
          filteredCount: 1,
          visibleNotes: [{ id: 3, title: 'Sketch', membership_source: 'manual' }],
          removeNoteFromMoodboard
        })}
      />
    )
    const remove = screen.getByRole('button', { name: 'Remove Sketch from collection' })
    expect(remove).toHaveClass('min-h-7', 'min-w-7', '[@media(pointer:coarse)]:min-h-11', '[@media(pointer:coarse)]:min-w-11')
    fireEvent.click(remove)
    expect(removeNoteFromMoodboard).toHaveBeenCalledWith(3)
  })


  it('shows the collection picker in the Collection view without opening Organize', () => {
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection
        })}
      />
    )
    const view = screen.getByTestId('notes-moodboard-view')
    // Organize stays collapsed; the controls must not depend on it.
    expect(screen.getByTestId('notes-section-organize-toggle')).toHaveAttribute(
      'aria-expanded',
      'false'
    )
    expect(within(view).getByTestId('notes-moodboard-controls')).toBeVisible()
    expect(within(view).getByTestId('notes-moodboard-select')).toBeInTheDocument()
    expect(within(view).getByTestId('notes-moodboard-create')).toBeInTheDocument()
    expect(within(view).getByText('Collection', { exact: true })).toHaveClass('text-label')
  })

  it('uses one plain term for automatic matching (R2-ORG-03)', () => {
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection,
          updateMoodboardRules: vi.fn(async () => true)
        })}
      />
    )
    const view = screen.getByTestId('notes-moodboard-view')
    fireEvent.click(within(view).getByRole('button', { name: 'Match notes automatically' }))
    const form = screen.getByTestId('notes-moodboard-smart-rules-form')
    expect(within(form).getByRole('textbox', { name: 'Match notes containing' })).toBeInTheDocument()
    expect(view).not.toHaveTextContent(/smart rule/i)
  })

  it('keeps the Smart Rules form and its edits open when the save fails (R2-ORG-04)', async () => {
    const updateMoodboardRules = vi.fn(async () => false)
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection,
          updateMoodboardRules
        })}
      />
    )
    fireEvent.click(screen.getByTestId('notes-moodboard-smart-rules-toggle'))
    const form = screen.getByTestId('notes-moodboard-smart-rules-form')
    const query = within(form).getByRole('textbox', { name: 'Match notes containing' })
    fireEvent.change(query, { target: { value: 'design systems' } })
    fireEvent.click(within(form).getByTestId('notes-moodboard-smart-rules-save'))

    await waitFor(() => expect(updateMoodboardRules).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(screen.getByTestId('notes-moodboard-smart-rules-save')).not.toBeDisabled())
    expect(screen.getByTestId('notes-moodboard-smart-rules-form')).toBeInTheDocument()
    expect(within(screen.getByTestId('notes-moodboard-smart-rules-form')).getByRole('textbox', { name: 'Match notes containing' })).toHaveValue('design systems')
  })

  it('gives the no-collections empty state a New collection action', () => {
    const createMoodboard = vi.fn(async () => {})
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({ listViewMode: 'moodboard', createMoodboard })}
      />
    )
    const empty = screen.getByTestId('notes-moodboard-empty-selection')
    const create = within(empty).getByRole('button', { name: 'New collection' })
    fireEvent.click(create)
    expect(createMoodboard).toHaveBeenCalledTimes(1)
  })

  it('adds the open note to an empty collection', () => {
    const addNoteToMoodboard = vi.fn(async () => {})
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection,
          selectedId: 'note-42',
          addNoteToMoodboard
        })}
      />
    )
    const empty = screen.getByTestId('notes-moodboard-empty')
    // The Collection view lists only this collection's notes, so the copy
    // says where to open one.
    expect(empty).toHaveTextContent(
      'Open a note from the List view, then come back here and choose Add open note.'
    )
    fireEvent.click(screen.getByRole('button', { name: 'Add open note' }))
    expect(addNoteToMoodboard).toHaveBeenCalledWith('note-42')
  })

  it('keeps Add open note disabled when no note is open or it is already here', () => {
    const { rerender } = render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection
        })}
      />
    )
    const add = screen.getByRole('button', { name: 'Add open note' })
    expect(add).toBeDisabled()
    // The reason is on screen and read with the button, not hover-only.
    expect(add).toHaveAccessibleDescription('Open a note first')
    const reason = screen.getByText('Open a note first')
    expect(reason).toBeVisible()
    expect(reason).toHaveClass('text-caption')

    rerender(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection,
          selectedId: 3,
          total: 1,
          filteredCount: 1,
          visibleNotes: [{ id: 3, title: 'Already pinned', membership_source: 'manual' }]
        })}
      />
    )
    const alreadyIn = screen.getByRole('button', { name: 'Add open note' })
    expect(alreadyIn).toBeDisabled()
    expect(alreadyIn).toHaveAccessibleDescription('The open note is already in this collection')
  })

  it('gives an enabled Add open note no leftover reason', () => {
    render(
      <NotesSidebar
        {...buildNotesSidebarProps({
          listViewMode: 'moodboard',
          moodboards: [collection],
          selectedMoodboardId: 7,
          selectedMoodboard: collection,
          selectedId: 'note-42'
        })}
      />
    )
    const add = screen.getByRole('button', { name: 'Add open note' })
    expect(add).toBeEnabled()
    expect(add).not.toHaveAttribute('aria-describedby')
  })
})
