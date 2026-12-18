import i18n from "i18next"
import { scopeChangedCode } from "./request-scope-copy"
import { translateRequestRecovery } from "./server-error-message"

/** Only replace bare codes. Callers may already supply specific recovery steps or rich actions. */
export function toastErrorCopy<T>(content: T): T | string {
  if (typeof content !== "string" || content.trim() !== scopeChangedCode) return content
  return translateRequestRecovery("scopeChanged", (key, options) =>
    i18n.t(key, options) || options.defaultValue
  )
}
