import React from 'react'
import { Select } from 'antd'
import { useTranslation } from 'react-i18next'
import type { NotesListViewMode } from './notes-manager-types'

/** Where the list looks: all notes, captured notes (R2-ORG-01), or the Trash. */
export type NotesScope = 'notes' | 'inbox' | 'trash'

type Translate = (key: string, options?: Record<string, unknown>) => string

type NotesViewOption = {
  value: NotesListViewMode
  label: string
  description: string
}

/** The views, in menu order, with their names and one-line descriptions (NL-12). */
export const buildNotesViewOptions = (t: Translate): NotesViewOption[] => [
  {
    value: 'list',
    label: t('option:notesSearch.viewModeList', { defaultValue: 'List' }),
    description: t('option:notesSearch.viewModeListDescription', {
      defaultValue: 'All your notes in a list you can sort and filter.'
    })
  },
  {
    value: 'timeline',
    label: t('option:notesSearch.viewModeTimeline', { defaultValue: 'Timeline' }),
    description: t('option:notesSearch.viewModeTimelineDescription', {
      defaultValue: 'Notes grouped by the month they last changed.'
    })
  },
  {
    value: 'moodboard',
    label: t('option:notesSearch.viewModeMoodboard', { defaultValue: 'Collection' }),
    description: t('option:notesSearch.viewModeMoodboardDescription', {
      defaultValue: 'Groups of notes you pick by hand.'
    })
  },
  {
    value: 'graph',
    label: t('option:notesSearch.viewModeGraph', { defaultValue: 'Graph' }),
    description: t('option:notesSearch.viewModeGraphDescription', {
      defaultValue: 'A map of how your notes link to each other.'
    })
  },
  {
    value: 'tasks',
    label: t('option:notesSearch.viewModeTasks', { defaultValue: 'Tasks' }),
    description: t('option:notesSearch.viewModeTasksDescription', {
      defaultValue: 'Checklist items from all your notes.'
    })
  }
]

const SCOPES: readonly NotesScope[] = ['notes', 'inbox', 'trash']

type NotesViewControlsProps = {
  scope: NotesScope
  listViewMode: NotesListViewMode
  isMobileViewport: boolean
  onScopeChange: (scope: NotesScope) => void
  onViewModeChange: (mode: NotesListViewMode) => void
}

/**
 * The Views panel's two choices, kept apart (NL-12): Notes, Inbox or Trash as
 * a segmented radio group, and the view as a "View" select whose options say
 * what each view shows. Trash has one view, so it shows no View select.
 */
const NotesViewControls: React.FC<NotesViewControlsProps> = ({
  scope,
  listViewMode,
  isMobileViewport,
  onScopeChange,
  onViewModeChange
}) => {
  const { t } = useTranslation(['option'])
  const idBase = React.useId()
  const radioRefs = React.useRef<Partial<Record<NotesScope, HTMLButtonElement | null>>>({})
  const viewOptions = buildNotesViewOptions(t)
  const currentDescriptionId = `${idBase}-current-description`
  const currentDescription =
    viewOptions.find((option) => option.value === listViewMode)?.description ?? ''
  const scopeLabels: Record<NotesScope, string> = {
    notes: t('option:notesSearch.modeActive', { defaultValue: 'Notes' }),
    inbox: t('option:notesSearch.viewModeInbox', { defaultValue: 'Inbox' }),
    trash: t('option:notesSearch.modeTrash', { defaultValue: 'Trash' })
  }
  const scopeTestIds: Record<NotesScope, string> = {
    notes: 'notes-mode-active',
    inbox: 'notes-view-mode-inbox',
    trash: 'notes-mode-trash'
  }
  const inboxDescriptionId = `${idBase}-inbox-description`

  // Radio group keys: the arrows move to the other choice and select it.
  const handleRadioKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, current: NotesScope) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const index = SCOPES.indexOf(current)
    const last = SCOPES.length - 1
    const nextIndex =
      event.key === 'ArrowRight' || event.key === 'ArrowDown'
        ? (index + 1) % SCOPES.length
        : event.key === 'ArrowLeft' || event.key === 'ArrowUp'
          ? (index + last) % SCOPES.length
          : event.key === 'Home'
            ? 0
            : event.key === 'End'
              ? last
              : -1
    if (nextIndex < 0) return
    event.preventDefault()
    const next = SCOPES[nextIndex]
    radioRefs.current[next]?.focus()
    if (next !== scope) onScopeChange(next)
  }

  return (
    <div className="space-y-2">
      <div
        role="radiogroup"
        aria-label={t('option:notesSearch.listModeGroupLabel', { defaultValue: 'Notes, Inbox or Trash' })}
        className="grid grid-cols-3 gap-0.5 rounded-md border border-border bg-surface2 p-0.5"
        data-testid="notes-list-mode-switch"
      >
        {SCOPES.map((option) => {
          const selected = scope === option
          return (
            <button
              key={option}
              ref={(element) => {
                radioRefs.current[option] = element
              }}
              type="button"
              role="radio"
              aria-checked={selected}
              aria-describedby={option === 'inbox' ? inboxDescriptionId : undefined}
              tabIndex={selected ? 0 : -1}
              onClick={() => {
                if (!selected) onScopeChange(option)
              }}
              onKeyDown={(event) => handleRadioKeyDown(event, option)}
              className={`rounded-lg px-2 text-control transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                isMobileViewport ? 'min-h-[40px]' : 'min-h-[28px]'
              } ${
                selected
                  ? 'bg-primary/10 font-medium text-primary shadow-sm'
                  : 'text-text-muted hover:bg-surface hover:text-text'
              }`}
              data-testid={scopeTestIds[option]}
            >
              {scopeLabels[option]}
            </button>
          )
        })}
      </div>
      <span id={inboxDescriptionId} className="sr-only">
        {t('option:notesSearch.viewModeInboxDescription', {
          defaultValue: 'Notes saved from browser capture.'
        })}
      </span>
      {scope !== 'trash' ? (
        <div className="flex items-center justify-between gap-2">
          <span className="text-control text-text-muted">
            {t('option:notesSearch.viewSelectLabel', { defaultValue: 'View' })}
          </span>
          <Select
            value={listViewMode}
            onChange={(value) => onViewModeChange(value as NotesListViewMode)}
            className="min-w-0 flex-1"
            size="small"
            // Real options (not antd's hidden copies), so each carries its description.
            virtual={false}
            popupMatchSelectWidth={260}
            aria-label={t('option:notesSearch.viewSelectLabel', { defaultValue: 'View' })}
            // The closed select still says what the current view shows.
            aria-describedby={currentDescriptionId}
            data-testid="notes-view-select"
            options={viewOptions.map((option) => ({
              value: option.value,
              label: option.label,
              'aria-label': option.label,
              'aria-describedby': `${idBase}-${option.value}-description`,
              'data-testid': `notes-view-mode-${option.value}`
            }))}
            optionRender={(option) => {
              const view = viewOptions.find((candidate) => candidate.value === option.value)
              return (
                <span className="flex flex-col py-0.5">
                  <span className="text-body text-text">{view?.label}</span>
                  <span
                    id={`${idBase}-${option.value}-description`}
                    className="whitespace-normal text-caption leading-snug text-text-muted"
                  >
                    {view?.description}
                  </span>
                </span>
              )
            }}
          />
          <span id={currentDescriptionId} className="sr-only">
            {currentDescription}
          </span>
        </div>
      ) : null}
    </div>
  )
}

export default NotesViewControls
