import React from 'react'
import { Select } from 'antd'
import { useTranslation } from 'react-i18next'
import type { NotesListViewMode } from './notes-manager-types'

type NotesListMode = 'active' | 'trash'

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
      defaultValue: 'Notes grouped by the day they last changed.'
    })
  },
  {
    value: 'inbox',
    label: t('option:notesSearch.viewModeInbox', { defaultValue: 'Inbox' }),
    description: t('option:notesSearch.viewModeInboxDescription', {
      defaultValue: 'Notes saved from browser capture.'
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

const LIST_MODES: readonly NotesListMode[] = ['active', 'trash']

type NotesViewControlsProps = {
  listMode: NotesListMode
  listViewMode: NotesListViewMode
  isMobileViewport: boolean
  onListModeChange: (mode: NotesListMode) => void
  onViewModeChange: (mode: NotesListViewMode) => void
}

/**
 * The Views panel's two choices, kept apart (NL-12): Notes or Trash as a
 * segmented radio group, and the view as a "View" select whose options say
 * what each view shows. Trash has one view, so it shows no View select.
 */
const NotesViewControls: React.FC<NotesViewControlsProps> = ({
  listMode,
  listViewMode,
  isMobileViewport,
  onListModeChange,
  onViewModeChange
}) => {
  const { t } = useTranslation(['option'])
  const idBase = React.useId()
  const radioRefs = React.useRef<Partial<Record<NotesListMode, HTMLButtonElement | null>>>({})
  const viewOptions = buildNotesViewOptions(t)
  const currentDescriptionId = `${idBase}-current-description`
  const currentDescription =
    viewOptions.find((option) => option.value === listViewMode)?.description ?? ''
  const modeLabels: Record<NotesListMode, string> = {
    active: t('option:notesSearch.modeActive', { defaultValue: 'Notes' }),
    trash: t('option:notesSearch.modeTrash', { defaultValue: 'Trash' })
  }

  // Radio group keys: the arrows move to the other choice and select it.
  const handleRadioKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, mode: NotesListMode) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const index = LIST_MODES.indexOf(mode)
    const last = LIST_MODES.length - 1
    const nextIndex =
      event.key === 'ArrowRight' || event.key === 'ArrowDown'
        ? (index + 1) % LIST_MODES.length
        : event.key === 'ArrowLeft' || event.key === 'ArrowUp'
          ? (index + last) % LIST_MODES.length
          : event.key === 'Home'
            ? 0
            : event.key === 'End'
              ? last
              : -1
    if (nextIndex < 0) return
    event.preventDefault()
    const next = LIST_MODES[nextIndex]
    radioRefs.current[next]?.focus()
    if (next !== listMode) onListModeChange(next)
  }

  return (
    <div className="space-y-2">
      <div
        role="radiogroup"
        aria-label={t('option:notesSearch.listModeGroupLabel', { defaultValue: 'Notes or Trash' })}
        className="grid grid-cols-2 gap-0.5 rounded-md border border-border bg-surface2 p-0.5"
        data-testid="notes-list-mode-switch"
      >
        {LIST_MODES.map((mode) => {
          const selected = listMode === mode
          return (
            <button
              key={mode}
              ref={(element) => {
                radioRefs.current[mode] = element
              }}
              type="button"
              role="radio"
              aria-checked={selected}
              tabIndex={selected ? 0 : -1}
              onClick={() => {
                if (!selected) onListModeChange(mode)
              }}
              onKeyDown={(event) => handleRadioKeyDown(event, mode)}
              className={`rounded px-2 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                isMobileViewport ? 'min-h-[40px]' : 'min-h-[28px]'
              } ${
                selected
                  ? 'bg-primary/10 font-medium text-primary shadow-sm'
                  : 'text-text-muted hover:bg-surface hover:text-text'
              }`}
              data-testid={mode === 'active' ? 'notes-mode-active' : 'notes-mode-trash'}
            >
              {modeLabels[mode]}
            </button>
          )
        })}
      </div>
      {listMode === 'active' ? (
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] text-text-muted">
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
                  <span className="text-sm text-text">{view?.label}</span>
                  <span
                    id={`${idBase}-${option.value}-description`}
                    className="whitespace-normal text-[11px] leading-snug text-text-muted"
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
