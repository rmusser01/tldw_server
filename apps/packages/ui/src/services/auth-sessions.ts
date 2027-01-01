import { bgRequest } from "@/services/background-proxy"
import { appendPathQuery, toAllowedPath } from "@/services/tldw/path-utils"
import { errorCode } from "@/services/tldw/session-identity"

export type AuthSession = {
  id: number
  ip_address: string | null
  user_agent: string | null
  device_label: string
  created_at: string
  last_activity: string
  expires_at: string
  is_current: boolean
  same_install: boolean
}

export const INTERACTIVE_REQUIRED_CODE = "interactive_session_required"

export const listAuthSessions = (): Promise<AuthSession[]> =>
  bgRequest<AuthSession[]>({
    path: toAllowedPath("/api/v1/auth/sessions"),
    method: "GET"
  })

export const revokeAuthSession = async (id: number): Promise<void> => {
  await bgRequest<unknown>({
    path: toAllowedPath(`/api/v1/auth/sessions/${id}`),
    method: "DELETE"
  })
}

export const revokeOtherAuthSessions = async (): Promise<{ sessions_revoked: number }> => {
  const res = await bgRequest<{ details?: { sessions_revoked?: number } }>({
    path: appendPathQuery(
      toAllowedPath("/api/v1/auth/sessions/revoke-all"),
      "?keep_current=true"
    ),
    method: "POST"
  })
  return { sessions_revoked: res?.details?.sessions_revoked ?? 0 }
}

export { errorCode } from "@/services/tldw/session-identity"

export const isInteractiveRequiredError = (error: unknown): boolean =>
  errorCode(error) === INTERACTIVE_REQUIRED_CODE

export type LockAvailability = { available: boolean; reason: string | null; sent_to: string[] }
export type LockResult = { locked: boolean; email_sent: boolean; sent_to: string[] }

export const LOCK_UNAVAILABLE_CODE = "lock_unavailable"

export const getLockAvailability = (): Promise<LockAvailability> =>
  bgRequest<LockAvailability>({
    path: toAllowedPath("/api/v1/auth/account/lock-availability"),
    method: "GET"
  })

// The server sends the unlock mail before it answers, so allow a minute.
export const lockAccount = (): Promise<LockResult> =>
  bgRequest<LockResult>({
    path: toAllowedPath("/api/v1/auth/account/lock"),
    method: "POST",
    timeoutMs: 60_000
  })

export const lockUnavailableReason = (error: unknown): string | undefined => {
  if (errorCode(error) !== LOCK_UNAVAILABLE_CODE) return undefined
  const reason = (error as { details?: { detail?: { reason?: unknown } } }).details?.detail?.reason
  return typeof reason === "string" ? reason : undefined
}

export type UserApiKey = {
  id: number
  name: string | null
  key_prefix: string | null
  created_at: string | null
  last_used_at: string | null
  last_used_ip: string | null
  suspended_at: string | null
}

export const API_KEY_NOT_SUSPENDED_CODE = "api_key_not_suspended"

export const listApiKeys = (): Promise<UserApiKey[]> =>
  bgRequest<UserApiKey[]>({
    path: toAllowedPath("/api/v1/users/api-keys"),
    method: "GET"
  })

export const unsuspendApiKey = (id: number): Promise<UserApiKey> =>
  bgRequest<UserApiKey>({
    path: toAllowedPath(`/api/v1/users/api-keys/${id}/unsuspend`),
    method: "POST"
  })
