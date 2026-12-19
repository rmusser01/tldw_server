/** A known failure with a one-click fix: what to tell the user and where to go. */
export interface FailureFix { text: string; linkLabel: string; to: string }

// ponytail: matches the server's message text (a rejected or missing provider key) until the server
// reports a reason code for credential failures (follow-up task); then switch to the code.
// Ceiling: "provider ... credential" keeps SMTP or webhook credential errors out, but the "api key"
// branch can also match non-model "API key" errors until the server sends a credential reason code.
const PROVIDER_KEY = /provider\b.*\bcredential|api[ _-]?key/i

export const knownFailureFix = (...messages: Array<string | null | undefined>): FailureFix | null =>
  messages.some((text) => text && PROVIDER_KEY.test(text))
    ? { text: "The model provider's API key is missing or was rejected. Add or update it, then run the workflow again.", linkLabel: "Open provider keys", to: "/settings/provider-keys" }
    : null
