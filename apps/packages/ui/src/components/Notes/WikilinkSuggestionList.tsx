import React from 'react'
import { useTranslation } from 'react-i18next'
import type { WikilinkCandidate } from '@/components/Notes/wikilinks'
import { comboboxOptionId } from '@/hooks/useComposerCombobox'
import { SuggestionCountStatus } from '@/components/Common/SuggestionCountStatus'

type WikilinkSuggestionListProps = {
  open: boolean
  listboxId: string
  suggestions: WikilinkCandidate[]
  selectionIndex: number
  onApply: (candidate: WikilinkCandidate) => void
  activeQuery?: string
  createButtonRef?: React.Ref<HTMLButtonElement>
  onCreateNote?: (title: string) => void
}

/** Room the list needs below the caret before it opens above it instead (max-h-56 plus its frame). */
const LIST_ROOM_PX = 240

/**
 * The caret line in client coordinates, or null when it can't be measured. A
 * textarea has no caret API, so a hidden mirror lays out the text before it.
 */
const caretLineRect = (editor: HTMLElement): { top: number; bottom: number } | null => {
  if (editor instanceof HTMLTextAreaElement) {
    const style = getComputedStyle(editor)
    const mirror = document.createElement('div')
    for (const prop of ['boxSizing', 'width', 'paddingTop', 'paddingRight', 'paddingLeft', 'borderTopWidth', 'borderRightWidth', 'borderLeftWidth', 'fontFamily', 'fontSize', 'fontWeight', 'letterSpacing', 'lineHeight', 'tabSize'] as const) {
      mirror.style[prop] = style[prop]
    }
    Object.assign(mirror.style, { position: 'absolute', visibility: 'hidden', top: '0', left: '-9999px', whiteSpace: 'pre-wrap', overflowWrap: 'break-word' })
    mirror.textContent = editor.value.slice(0, editor.selectionEnd ?? 0)
    const marker = mirror.appendChild(document.createElement('span'))
    marker.textContent = '\u200b'
    document.body.appendChild(mirror)
    const top = editor.getBoundingClientRect().top + marker.offsetTop - editor.scrollTop
    const height = marker.offsetHeight || parseFloat(style.lineHeight) || 20
    mirror.remove()
    return { top, bottom: top + height }
  }
  const selection = editor.ownerDocument.getSelection()
  if (!selection?.rangeCount || !editor.contains(selection.anchorNode)) return null
  const range = selection.getRangeAt(0)
  // jsdom ranges have no geometry; the list then keeps its bottom fallback.
  const caret = range.getClientRects?.()[0] ?? range.getBoundingClientRect?.()
  return caret && caret.height > 0 ? { top: caret.top, bottom: caret.bottom } : null
}

/**
 * The [[wikilink]] suggestions under the note editor: a listbox the editor
 * textarea points into (AX-12), with the number of matches read
 * when it opens. The keyboard stays in the textarea (useNotesWikilinks).
 * It opens at the caret line of the editor beside it (R2-LNK-03).
 */
export const WikilinkSuggestionList = ({
  open,
  listboxId,
  suggestions,
  selectionIndex,
  onApply,
  activeQuery,
  createButtonRef,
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
  const containerRef = React.useRef<HTMLDivElement>(null)
  const [placement, setPlacement] = React.useState<React.CSSProperties | null>(null)
  const [focusedCreate, setFocusedCreate] = React.useState<HTMLButtonElement | null>(null)

  // A late exact match replaces Create note. Return focus before removing the button.
  React.useLayoutEffect(() => {
    if (!focusedCreate || (showList && canCreateNew)) return
    if (showList && hasExactMatch && focusedCreate.ownerDocument.activeElement === focusedCreate) {
      containerRef.current?.parentElement
        ?.querySelector<HTMLElement>('textarea, [contenteditable="true"]')
        ?.focus({ preventScroll: true })
    }
    setFocusedCreate(null)
  }, [canCreateNew, focusedCreate, hasExactMatch, showList])

  // Re-measured as the query changes; scrolling the editor while the list is open does not move it.
  React.useLayoutEffect(() => {
    if (!showList) return
    const wrapper = containerRef.current?.parentElement
    const editor = wrapper?.querySelector<HTMLElement>('textarea, [contenteditable="true"]')
    const caret = editor ? caretLineRect(editor) : null
    if (!wrapper || !caret) {
      setPlacement(null)
      return
    }
    const box = wrapper.getBoundingClientRect()
    const below = box.bottom - caret.bottom
    const above = caret.top - box.top
    setPlacement(
      below >= LIST_ROOM_PX || below >= above
        ? { top: caret.bottom - box.top + 4 }
        : { bottom: box.bottom - caret.top + 4 }
    )
  }, [showList, trimmedQuery, suggestions.length])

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
        <div
          ref={containerRef}
          className={`absolute left-2 right-2 z-50 rounded-lg border border-border bg-surface p-1 shadow-lg ${placement ? '' : 'bottom-2'}`}
          style={placement ?? undefined}
        >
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
              const label = candidate.ambiguous ? `${candidate.title} (${candidate.id})` : candidate.title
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
          {(canCreateNew || focusedCreate) && onCreateNote && (
            <button
              ref={createButtonRef}
              type="button"
              onFocus={event => setFocusedCreate(event.currentTarget)}
              onBlur={() => setFocusedCreate(null)}
              className="mt-0.5 block w-full cursor-pointer rounded-lg border-t border-border/60 px-2 py-1 text-left text-xs text-primary hover:bg-surface2"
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
