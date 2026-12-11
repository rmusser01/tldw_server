export const OPEN_INSTRUCTIONS_EVENT = "tldw:open-instructions"

export type InstructionsOpenDetail = {
  source?: string
  /** Focus goes here when the sheet closes. */
  returnFocusSelector?: string
}

export function dispatchOpenInstructions(detail: InstructionsOpenDetail = {}) {
  if (typeof window === "undefined") return
  window.dispatchEvent(
    new CustomEvent<InstructionsOpenDetail>(OPEN_INSTRUCTIONS_EVENT, { detail })
  )
}
