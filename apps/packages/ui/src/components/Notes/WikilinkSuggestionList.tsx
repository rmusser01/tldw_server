import React from 'react'
import { useTranslation } from 'react-i18next'
import type { WikilinkCandidate } from '@/components/Notes/wikilinks'
import { comboboxOptionId } from '@/hooks/useComposerCombobox'
import { SuggestionCountStatus } from '@/components/Common/SuggestionCountStatus'

type WikilinkSuggestionListProps = {
  open: boolean
  listboxId: string
  suggestions: WikilinkCandidate[]
  displayCounts: Map<string, number>
  selectionIndex: number
  onApply: (candidate: WikilinkCandidate) => void
  activeQuery?: string
  onCreateNote?: (title: string) => void
}

/**
 * The [[wikilink]] suggestions under the note editor: a listbox the editor
 * textarea points into (AX-12), with the number of matches read
 * when it opens. The keyboard stays in the textarea (useNotesWikilinks).
 */
export const WikilinkSuggestionList = ({
  open,
  listboxId,
  suggestions,
  displayCounts,
  selectionIndex,
  onApply,
  activeQuery,
  onCreateNote
}: WikilinkSuggestionListProps) => {
  const { t } = useTranslation(['option'])
  const trimmedQuery = String(activeQuery || '').trim()
  const hasExactMatch = React.useMemo(
    () =>
      trimmedQuery.length > 0 &&
      suggestions.some((candidate) => candidate.title.toLowerCase() === trimmedQuery.toLowerCase()),
    [suggestions, trimmedQuery]
  )
  const canCreateNew = Boolean(onCreateNote && trimmedQuery.length > 0 && !hasExactMatch)
  const showList = open && (suggestions.length > 0 || canCreateNew)
  const optionRefs = React.useRef<Array<HTMLDivElement | null>>([])

  React.useEffect(() => {
    if (!showList) return
    const activeEl = optionRefs.current[selectionIndex]
    if (activeEl && typeof activeEl.scrollIntoView === 'function') {
      activeEl.scrollIntoView({ block: 'nearest' })
    }
  }, [selectionIndex, showList])

  const countText = String(
    t('option:notesSearch.wikilinkSuggestionCount', {
      count: suggestions.length,
      defaultValue: '{{count}} notes',
      defaultValue_one: '{{count}} note'
    })
  )
  return (
    <>
      <SuggestionCountStatus open={showList} text={countText} />
      {showList && (
        <div className="absolute bottom-2 left-2 right-2 z-50 rounded-lg border border-border bg-surface p-1 shadow-lg">
          <div
            id={listboxId}
            className="max-h-56 overflow-y-auto"
            role="listbox"
            aria-label={t('option:notesSearch.wikilinkSuggestionsLabel', {
              defaultValue: 'Wikilink suggestions'
            })}
            data-testid="notes-wikilink-suggestions"
          >
            {suggestions.map((candidate, index) => {
              const duplicateCount = displayCounts.get(candidate.title.toLowerCase()) || 0
              const label =
                duplicateCount > 1 ? `${candidate.title} (${candidate.id})` : candidate.title
              return (
                <div
                  key={`${candidate.id}-${candidate.title}`}
                  ref={(node) => {
                    optionRefs.current[index] = node
                  }}
                  id={comboboxOptionId(listboxId, index)}
                  role="option"
                  className={`block w-full cursor-pointer rounded px-2 py-1 text-left text-xs ${
                    index === selectionIndex
                      ? 'bg-surface2 text-text'
                      : 'text-text-muted hover:bg-surface2 hover:text-text'
                  }`}
                  aria-selected={index === selectionIndex}
                  onMouseDown={(event) => {
                    event.preventDefault()
                    onApply(candidate)
                  }}
                  data-testid={`notes-wikilink-suggestion-${candidate.id.replace(/[^a-z0-9_-]/gi, '_')}`}
                >
                  {label}
                </div>
              )
            })}
          </div>
          {canCreateNew && onCreateNote && (
            <button
              type="button"
              className="mt-0.5 block w-full cursor-pointer rounded border-t border-border/60 px-2 py-1 text-left text-xs text-primary hover:bg-surface2"
              onMouseDown={(event) => {
                event.preventDefault()
                onCreateNote(trimmedQuery)
              }}
              onClick={(event) => {
                // Pointer clicks already ran on mousedown; detail === 0 handles keyboard activation.
                if (event.detail === 0) {
                  onCreateNote(trimmedQuery)
                }
              }}
              data-testid="notes-wikilink-suggestion-create"
            >
              {t('option:notesSearch.wikilinkCreateNoteOption', {
                defaultValue: '+ Create note "{{title}}"',
                title: trimmedQuery
              })}
            </button>
          )}
        </div>
      )}
    </>
  )
}

export default WikilinkSuggestionList
