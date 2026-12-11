import React, { useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { Button, Modal } from "antd"
import { Alert } from "@/components/ui/primitives"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import {
  LOCK_UNAVAILABLE_CODE,
  getLockAvailability,
  isInteractiveRequiredError,
  listAuthSessions,
  lockAccount,
  lockUnavailableReason,
  type LockResult
} from "@/services/auth-sessions"
import {
  errorCode,
  isAccountLockedError,
  noteAccountLocked
} from "@/services/tldw/session-identity"
import { tldwAuth } from "@/services/tldw/TldwAuth"
import { isExtensionRuntime } from "@/utils/browser-runtime"
import { decodeJwtPayload } from "@/utils/media-navigation-scope"

type View =
  | { kind: "loading" }
  | { kind: "available"; sentTo: string[] }
  | { kind: "unavailable"; reason: string | null | undefined }
  | { kind: "interactive" }
  | { kind: "check-failed" }

export const AccountLockControl = (): JSX.Element | null => {
  const { t } = useTranslation(["settings", "common"])
  const navigate = useNavigate()
  const { config } = useCanonicalConnectionConfig()
  const [view, setView] = useState<View>({ kind: "loading" })
  const [lockError, setLockError] = useState<"interactive" | "signed-out" | "generic" | null>(null)
  const pendingRef = useRef(false)

  useEffect(() => {
    let live = true
    getLockAvailability().then(
      (a) => {
        if (!live) return
        setView(a.available ? { kind: "available", sentTo: a.sent_to } : { kind: "unavailable", reason: a.reason })
      },
      (error) => {
        if (!live) return
        setView({ kind: isInteractiveRequiredError(error) ? "interactive" : "check-failed" })
      }
    )
    return () => {
      live = false
    }
  }, [])

  // The account is locked on the server, which ended every session, so a failed
  // local sign-out is dropped: it must not keep the user here with dead tokens.
  const leaveLocked = async (result?: LockResult) => {
    try {
      await tldwAuth.logout()
    } catch {
      // dropped
    }
    noteAccountLocked(result?.email_sent === false ? "mail-failed" : "locked")
    navigate(isExtensionRuntime() ? "/settings/tldw" : "/login", { replace: true })
  }

  /** Returns true when the user has left the page. */
  const handleFailure = async (error: unknown): Promise<boolean> => {
    if (isAccountLockedError(error)) {
      await leaveLocked()
      return true
    }
    if (errorCode(error) === LOCK_UNAVAILABLE_CODE) {
      setView({ kind: "unavailable", reason: lockUnavailableReason(error) })
      return false
    }
    if (isInteractiveRequiredError(error)) {
      setLockError("interactive")
      return false
    }
    const status = (error as { status?: number } | null)?.status
    if (status === 401 || status === 403) {
      setLockError("signed-out")
      return false
    }
    if (!status || status >= 500) {
      // No answer, or a server failure: the lock may have been set anyway.
      try {
        await listAuthSessions()
      } catch (checkError) {
        if (isAccountLockedError(checkError)) {
          await leaveLocked()
          return true
        }
      }
    }
    setLockError("generic")
    return false
  }

  const onOk = async () => {
    if (pendingRef.current) return
    pendingRef.current = true
    setLockError(null)
    let left = false
    try {
      let result: LockResult
      try {
        result = await lockAccount()
      } catch (error) {
        left = await handleFailure(error)
        return
      }
      await leaveLocked(result)
      left = true
    } catch {
      setLockError("generic")
    } finally {
      if (!left) pendingRef.current = false
    }
  }

  const confirmLock = (sentTo: string[]) => {
    const isAdmin = decodeJwtPayload(config?.accessToken ?? "")?.role === "admin"
    const addresses = sentTo.join(", ")
    Modal.confirm({
      title: t("settings:activeSessions.lockConfirmTitle", "Lock your account?"),
      content: (
        <ul className="list-disc space-y-1 pl-5">
          <li>
            {t(
              "settings:activeSessions.lockConfirm1",
              "Every session of this account ends, including this one."
            )}
          </li>
          <li>
            {t(
              "settings:activeSessions.lockConfirm2",
              "Its API keys stop working, including team and organisation keys it owns."
            )}
          </li>
          <li>
            {t(
              "settings:activeSessions.lockConfirm3",
              "While the account is locked, scheduled tasks are skipped and queued jobs wait. Running workflows are cancelled. A job that is already running finishes."
            )}
          </li>
          {sentTo.length > 0 && (
            <>
              <li>
                {t("settings:activeSessions.lockConfirm4", {
                  addresses,
                  defaultValue: `An unlock link goes to ${addresses}. If two addresses are listed, the second is the address the account had before its email changed; the link sent there also makes it the account's email again and removes the password.`
                })}
              </li>
              <li>
                {t(
                  "settings:activeSessions.lockConfirm5",
                  "To come back, open that link. It works once and expires; the sign-in page can send a new one."
                )}
              </li>
            </>
          )}
          <li>
            {t(
              "settings:activeSessions.lockConfirm6",
              "API keys created in the 7 days before the lock stay suspended after you unlock, until you restore them here."
            )}
          </li>
          {isAdmin && (
            <li>
              {t(
                "settings:activeSessions.lockConfirm7",
                "You are an administrator. If the unlock email cannot reach you, only an administrator with rights over this account, or the server console (reset_admin_password), can unlock it."
              )}
            </li>
          )}
        </ul>
      ),
      okText: t("settings:activeSessions.lockAccount", "Lock account"),
      okButtonProps: { danger: true },
      cancelText: t("common:cancel", "Cancel"),
      onOk
    })
  }

  if (view.kind === "loading") return null

  const unavailableLines: Record<string, string> = {
    single_user_mode: t(
      "settings:activeSessions.lockUnavailable.single_user_mode",
      "Account lock is not available in single-user mode. If someone else may have your API key, rotate it."
    ),
    mail_not_configured: t(
      "settings:activeSessions.lockUnavailable.mail_not_configured",
      "Account lock is not available because this server cannot send email. Ask your administrator to set up SMTP."
    ),
    public_url_not_configured: t(
      "settings:activeSessions.lockUnavailable.public_url_not_configured",
      "Account lock is not available because this server has no public web address for the unlock link. Ask your administrator to set PUBLIC_WEB_BASE_URL."
    ),
    email_not_verified: t(
      "settings:activeSessions.lockUnavailable.email_not_verified",
      "Account lock needs a verified email address. Sign in once with an emailed sign-in link (Settings, Magic link) to verify it."
    )
  }
  const interactive = t(
    "settings:activeSessions.lockInteractive",
    "Sign in from a browser to lock the account."
  )

  let note: string | null = null
  if (view.kind === "unavailable") {
    note =
      (view.reason ? unavailableLines[view.reason] : undefined) ??
      t(
        "settings:activeSessions.lockUnavailable.other",
        "Account lock is not available on this server. Ask your administrator."
      )
  } else if (view.kind === "interactive") {
    note = interactive
  } else if (view.kind === "check-failed") {
    note = t(
      "settings:activeSessions.lockCheckFailed",
      "Could not check whether the account can be locked. Reload the page to try again."
    )
  }

  if (note) {
    return (
      <Alert variant="info" className="text-left">
        {note}
      </Alert>
    )
  }

  return (
    <div className="flex flex-col items-end gap-2">
      <Button danger onClick={() => confirmLock(view.kind === "available" ? view.sentTo : [])}>
        {t("settings:activeSessions.lockAccount", "Lock account")}
      </Button>
      {lockError && (
        <Alert variant={lockError === "interactive" ? "warning" : "error"} className="text-left">
          {lockError === "interactive"
            ? interactive
            : lockError === "signed-out"
              ? t(
                  "settings:activeSessions.lockSignInAgain",
                  "Could not lock the account. Sign in again, then try once more."
                )
              : t("settings:activeSessions.lockFailed", "Could not lock the account. Try again.")}
        </Alert>
      )}
    </div>
  )
}

export default AccountLockControl
