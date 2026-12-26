import React from "react"
import { isComposerComposing } from "./useComposerCombobox"

/** Keep candidate text visible without starting the list's search debounce. */
export function useWorkspaceSearchInput(value: string, commit: (text: string) => void) {
  const [draft, setDraft] = React.useState<{ original: string; text: string } | null>(null)
  // A reset from outside the field supersedes any pending composition.
  if (draft && draft.original !== value) setDraft(null)

  // The browser keeps composed text when focus leaves, sometimes before compositionend.
  const finishComposition = (event: React.SyntheticEvent<HTMLInputElement>) => {
    if (!draft) return
    setDraft(null)
    commit(event.currentTarget.value)
  }

  return {
    value: draft?.text ?? value,
    onCompositionStart: () => setDraft({ original: value, text: value }),
    onChange: (event: React.ChangeEvent<HTMLInputElement>) => {
      const text = event.target.value
      if (draft) setDraft({ ...draft, text })
      else commit(text)
    },
    onCompositionEnd: finishComposition,
    onBlur: finishComposition,
    onKeyDownCapture: (event: React.KeyboardEvent<HTMLInputElement>) => {
      // Leave native candidate handling intact, including Escape inside a drawer.
      if (event.key !== "Tab" && isComposerComposing(event, draft !== null)) event.stopPropagation()
    }
  }
}
