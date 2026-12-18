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

/** Chat settings on /chat links here instead of keeping its own prompt box. */
export const openInstructionsFromChatSettings = () =>
  dispatchOpenInstructions({ source: "chat-settings", returnFocusSelector: "#textarea-message" })
