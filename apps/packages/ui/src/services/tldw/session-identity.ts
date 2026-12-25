// Per-install id sent at sign-in so the server can group one browser's own
// sessions, and the "signed in elsewhere" notice. Sign-in must never fail
// because of any of this, so every storage and crypto access is guarded.
// The id is never logged.
export const INSTALL_ID_HEADER = "X-TLDW-Device-Id"
export const SESSION_REPLACED_MESSAGE =
  "You were signed out because your account was signed in on another device."

const INSTALL_ID_KEY = "tldw:install-id"
const SESSION_REPLACED_KEY = "tldw:session-replaced"
const INSTALL_ID_PATTERN = /^[A-Za-z0-9_-]{8,64}$/

export const createRandomId = (): string | null => {
  try {
    const c = globalThis.crypto
    if (typeof c?.randomUUID === "function") return c.randomUUID()
    if (typeof c?.getRandomValues === "function") {
      const bytes = c.getRandomValues(new Uint8Array(16))
      return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")
    }
  } catch {
    // fall through
  }
  return null
}

export const getInstallIdHeaders = (): Record<string, string> => {
  try {
    let id = localStorage.getItem(INSTALL_ID_KEY)
    if (!id || !INSTALL_ID_PATTERN.test(id)) {
      id = createRandomId()
      if (!id) return {}
      localStorage.setItem(INSTALL_ID_KEY, id)
    }
    return { [INSTALL_ID_HEADER]: id }
  } catch {
    return {}
  }
}

export const noteSessionReplaced = (error: unknown): void => {
  try {
    const e = error as {
      status?: number
      detail?: { code?: string }
      details?: { detail?: { code?: string } }
    } | null
    const detail = e?.details?.detail ?? e?.detail
    if (e?.status === 401 && detail?.code === "session_replaced") {
      localStorage.setItem(SESSION_REPLACED_KEY, "1")
    }
  } catch {
    // storage unavailable: the notice is best-effort
  }
}

export const hasSessionReplacedNotice = (): boolean => {
  try {
    return localStorage.getItem(SESSION_REPLACED_KEY) === "1"
  } catch {
    return false
  }
}

export const clearSessionReplacedNotice = (): void => {
  try {
    localStorage.removeItem(SESSION_REPLACED_KEY)
  } catch {
    // ignore
  }
}

/** Code from an ApiError, a bgRequest failure, or a raw `{detail:{code}}` error. */
export const errorCode = (error: unknown): string | undefined => {
  const e = error as {
    errorCode?: unknown
    details?: { detail?: { code?: unknown } }
    detail?: { code?: unknown }
  } | null
  if (typeof e?.errorCode === "string") return e.errorCode
  const code = e?.details?.detail?.code ?? e?.detail?.code
  return typeof code === "string" ? code : undefined
}

// The "account locked" notice: a 423 account_locked ended this browser's
// session, and the sign-in page says why. "mail-failed" (the unlock email
// could not be sent) is never downgraded to "locked".
export const ACCOUNT_LOCKED_CODE = "account_locked"
export type AccountLockedNotice = "locked" | "mail-failed"
// Worded to stay true after the account is unlocked elsewhere: the stored notice outlives the lock.
export const ACCOUNT_LOCKED_MESSAGE =
  'This account was locked and this browser was signed out. If it is still locked, open the link in the "Your account was locked" email, or send a new one below. If you have already unlocked it, sign in.'
export const ACCOUNT_LOCKED_MAIL_FAILED_MESSAGE =
  'This account was locked and this browser was signed out, but the unlock email could not be sent. If it is still locked, use "Send me a new link" below to get one. If you have already unlocked it, sign in.'

const ACCOUNT_LOCKED_KEY = "tldw:account-locked"

export const isAccountLockedError = (error: unknown): boolean =>
  (error as { status?: unknown } | null)?.status === 423 &&
  errorCode(error) === ACCOUNT_LOCKED_CODE

export const noteAccountLocked = (notice: AccountLockedNotice = "locked"): void => {
  try {
    if (notice === "mail-failed" || !localStorage.getItem(ACCOUNT_LOCKED_KEY)) {
      localStorage.setItem(ACCOUNT_LOCKED_KEY, notice)
    }
  } catch {
    // storage unavailable: the notice is best-effort
  }
}

export const accountLockedNotice = (): AccountLockedNotice | null => {
  try {
    const notice = localStorage.getItem(ACCOUNT_LOCKED_KEY)
    return notice === "locked" || notice === "mail-failed" ? notice : null
  } catch {
    return null
  }
}

export const clearAccountLockedNotice = (): void => {
  try {
    localStorage.removeItem(ACCOUNT_LOCKED_KEY)
  } catch {
    // ignore
  }
}

// The landing after an unlock link: /auth/magic-link records what the link
// did, and Active sessions says so once. Per tab, and only for a few minutes,
// so a tab restored later does not repeat it.
export const UNLOCK_LANDING_KEY = "tldw:unlock-landing"
export const UNLOCK_LANDING_MAX_AGE_MS = 5 * 60_000
export type UnlockLanding = "unlocked" | "taken_back"

export const noteUnlockLanding = (kind: UnlockLanding, now = Date.now()): void => {
  try {
    sessionStorage.setItem(UNLOCK_LANDING_KEY, JSON.stringify({ kind, at: now }))
  } catch {
    // storage unavailable: the notice is best-effort
  }
}

export const readUnlockLanding = (now = Date.now()): UnlockLanding | null => {
  try {
    const value = JSON.parse(sessionStorage.getItem(UNLOCK_LANDING_KEY) ?? "null") as {
      kind?: unknown
      at?: unknown
    } | null
    const kind = value?.kind
    const at = value?.at
    if (kind !== "unlocked" && kind !== "taken_back") return null
    if (typeof at !== "number" || now - at > UNLOCK_LANDING_MAX_AGE_MS) return null
    return kind
  } catch {
    return null
  }
}

export const clearUnlockLanding = (): void => {
  try {
    sessionStorage.removeItem(UNLOCK_LANDING_KEY)
  } catch {
    // ignore
  }
}
