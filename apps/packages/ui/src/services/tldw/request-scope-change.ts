const SCOPE_CHANGED_CODE = "request_config_scope_changed"
const SCOPE_CHANGED_MESSAGE =
  "The server or authenticated account changed before the request was sent."

export const createServicePromptScopeChangedError = (
  message = SCOPE_CHANGED_MESSAGE
) =>
  Object.assign(new Error(message), {
    status: 412,
    details: {
      detail: { code: SCOPE_CHANGED_CODE, message }
    }
  })

const asRecord = (value: unknown): Record<string, unknown> | null =>
  value && typeof value === "object"
    ? (value as Record<string, unknown>)
    : null

export const isRequestConfigScopeChangedError = (error: unknown): boolean => {
  const seen = new Set<unknown>()
  let current: unknown = error

  while (current && !seen.has(current)) {
    seen.add(current)
    const candidate = asRecord(current)
    if (!candidate) return false

    const details = asRecord(candidate.details)
    const detail = asRecord(candidate.detail) ?? asRecord(details?.detail)
    const status = Number(candidate.status ?? candidate.statusCode)
    const code = candidate.code ?? details?.code ?? detail?.code
    if (status === 412 && code === SCOPE_CHANGED_CODE) return true

    current = candidate.cause
  }
  return false
}
