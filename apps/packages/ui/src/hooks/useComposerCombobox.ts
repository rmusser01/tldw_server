import React from "react"

/** The id of a suggestion option, shared by a menu and the textarea that points at it. */
export const comboboxOptionId = (listboxId: string, index: number) =>
  `${listboxId}-option-${index}`

type ComposerComboboxOptions = {
  /** The suggestion menu is showing. */
  open: boolean
  /** How many suggestions it lists. */
  count: number
  /** The highlighted suggestion. */
  activeIndex: number
}

/**
 * A textarea with inline suggestions (slash commands, @mentions, [[wikilinks]])
 * that a screen reader can follow (AX-12). The textarea keeps its textbox
 * role: a textarea may not be a combobox, and the Notes editor must not read
 * as one. It points into the menu with attributes a textbox supports:
 * aria-autocomplete, aria-controls while the menu shows, and
 * aria-activedescendant on the highlighted option. Focus stays in the
 * textarea. Render the menu's listbox with `listboxId` and its options with
 * `comboboxOptionId(listboxId, index)`.
 */
export const useComposerCombobox = ({
  open,
  count,
  activeIndex
}: ComposerComboboxOptions) => {
  const listboxId = `composer-suggestions-${React.useId().replace(/[^A-Za-z0-9_-]/g, "")}`
  const showing = open && count > 0
  const activeDescendant =
    showing && activeIndex >= 0 && activeIndex < count
      ? comboboxOptionId(listboxId, activeIndex)
      : undefined
  return {
    listboxId,
    inputProps: {
      "aria-autocomplete": "list" as const,
      "aria-controls": showing ? listboxId : undefined,
      "aria-activedescendant": activeDescendant
    }
  }
}

/** Moving to another browser tab preserves the picker for a later tab refresh. */
export function leftSuggestionArea(event: React.FocusEvent<HTMLElement>) {
  const next = event.relatedTarget
  return next instanceof Node
    ? !event.currentTarget.contains(next)
    : event.currentTarget.ownerDocument.hasFocus()
}

/** Check before editing a collapsed draft, navigating suggestions or submitting. */
export const isComposerComposing = (event: React.KeyboardEvent | KeyboardEvent, typing = false) => {
  const native = "nativeEvent" in event ? event.nativeEvent : event
  return typing || native.isComposing || event.keyCode === 229 ||
    event.key === "Process" || event.key === "229"
}

/** Follow an explicit choice by ID while the same query refreshes or reorders. */
export function useSuggestionSelection(
  items: readonly { id: string | number }[],
  scope: string | null,
  { loading = false, selectFirst = true } = {}
) {
  type Choice = { scope: string; id: string | number }
  const [choice, setChoice] = React.useState<Choice | null>(null)
  const indexOf = (current: Choice | null) => current && current.scope === scope
    ? items.findIndex(item => item.id === current.id)
    : -1
  const fallback = selectFirst && items.length ? 0 : -1
  const index = indexOf(choice)
  // A loading list can temporarily omit every tab. A completed list retires missing IDs.
  if (choice && (choice.scope !== scope || (!loading && index < 0))) setChoice(null)
  const setIndex: React.Dispatch<React.SetStateAction<number>> = next => {
    setChoice(current => {
      const previous = indexOf(current)
      const item = items[typeof next === "function" ? next(previous < 0 ? fallback : previous) : next]
      return item && scope !== null ? { scope, id: item.id } : null
    })
  }
  const clear = React.useCallback(() => setChoice(null), [])
  return [index < 0 ? fallback : index, setIndex, clear] as const
}

export const hasSuggestionModifier = (event: React.KeyboardEvent) =>
  event.shiftKey || event.altKey || event.ctrlKey || event.metaKey

type SuggestionKeys<T> = {
  items: readonly T[]
  activeIndex: number
  setActiveIndex: React.Dispatch<React.SetStateAction<number>>
  select: (item: T) => void
  dismiss: () => void
}

/** True stops the composer's send handler. Only consumed keys cancel browser defaults. */
export function handleSuggestionKey<T>(
  event: React.KeyboardEvent,
  { items, activeIndex, setActiveIndex, select, dismiss }: SuggestionKeys<T>
): boolean {
  if (hasSuggestionModifier(event)) return true
  if (event.key === "Escape") {
    event.preventDefault()
    dismiss()
    return true
  }
  const count = items.length
  if (!count) return false
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault()
    const step = event.key === "ArrowDown" ? 1 : -1
    setActiveIndex(previous => (previous + step + count) % count)
    return true
  }
  if (event.key === "Enter" || event.key === "Tab") {
    const item = items[activeIndex]
    if (item !== undefined) {
      event.preventDefault()
      select(item)
    }
    return true
  }
  return false
}
