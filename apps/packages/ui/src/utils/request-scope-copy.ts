import { getStructuredApiErrorCode } from "@/services/tldw/api-error"
import { isRequestConfigScopeChangedError } from "@/services/tldw/request-scope-change"

export const scopeChangedCode = "request_config_scope_changed"

/** For display only. Request admission still needs a verified scope-change response. */
export const reportsScopeChange = (error: unknown): boolean => {
  if (isRequestConfigScopeChangedError(error)) return true
  const record = typeof error === "object" && error !== null
    ? error as { message?: unknown; status?: unknown; statusCode?: unknown }
    : null
  const status = record?.status ?? record?.statusCode
  const structured = getStructuredApiErrorCode(error)
  if (status != null) return (status === 412 || status === "412") && structured === scopeChangedCode
  const code = structured ?? (record ? record.message : error)
  return typeof code === "string" && code.trim() === scopeChangedCode
}
