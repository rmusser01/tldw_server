import i18n from "i18next"
import { describeBareRequestCode } from "./server-error-message"

/** Only replace bare codes. Callers may already supply specific recovery steps or rich actions. */
export function toastErrorCopy<T>(content: T): T | string {
  if (typeof content !== "string") return content
  const code = content.trim()
  if (!code.includes("_")) return content
  return describeBareRequestCode(code, (key, options) =>
    i18n.t(key, options) || options.defaultValue
  ) ?? content
}
