import React from "react"
import Head from "next/head"
import Link from "next/link"
import { useRouter } from "next/router"

import { EmailLinkForm } from "@web/components/auth/EmailLinkForm"
import { HostedOnlyRoutePlaceholder } from "@web/components/navigation/HostedOnlyRoutePlaceholder"
import { linkConnection } from "@web/routes/link-connection"
import { useLinkToken } from "@web/routes/use-link-token"
import { isServerUnreachableError, serverDetail } from "@/services/auth-errors"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { isAccountLockedError } from "@/services/tldw/session-identity"

const PAGE_PATH = "/auth/reset-password"
const MIN_LENGTH = 8
const RULES =
  "Use a long, unique password with uppercase and lowercase letters, a number, and a symbol. Avoid your username and sequences or repeats of three characters. Your server may ask for more than 10 characters."
const NO_TOKEN_LINE =
  "This page needs the link from your password reset email. Open the link in the email again, or ask for a new one."
const BAD_TOKEN_LINE =
  "This reset link cannot be used. Reset links work once and for an hour; ask for a new one."
const LOCKED_LINE =
  'This account is locked, so its password cannot be changed yet. Open the link in the "Your account was locked" email first, then ask for a new reset link.'

type Refusal = { text: string; form?: boolean; signIn?: boolean }

// Token refusals and server faults are fixed copy. Only a password-rule 400
// shows server text: it lists rules and says nothing about the account.
const refusalFor = (error: unknown): Refusal => {
  const status = (error as { status?: unknown } | null)?.status
  const message = String((error as { message?: unknown } | null)?.message ?? "")
  // Checked before the status tests: this error can also carry status 400.
  if (/server not configured/i.test(message)) {
    return {
      text: "This browser is not connected to a tldw server yet. Connect it in Settings, then open the link again."
    }
  }
  if (status === 400) {
    const detail = serverDetail(error)
    if (detail.includes("reset token")) return { text: BAD_TOKEN_LINE, form: true }
    return { text: `Choose a different password. ${detail}`.trim() }
  }
  if (isAccountLockedError(error)) return { text: LOCKED_LINE, signIn: true }
  if (status === 429) return { text: "Too many attempts. Wait a minute and try again." }
  if (isServerUnreachableError(error)) {
    return { text: "Could not reach the server. Check your connection and try again." }
  }
  return { text: "Could not set the password. Try again." }
}

const sendNewLink = async (email: string): Promise<string> => {
  const { tldwAuth } = await import("@/services/tldw/TldwAuth")
  return tldwAuth.requestPasswordReset(email, await linkConnection())
}

const NewLinkForm = () => (
  <EmailLinkForm emailLabel="Your email address" submitLabel="Email me a reset link" send={sendNewLink} />
)

const inputClass =
  "mt-1 w-full rounded-md border border-border bg-bg px-3 py-2 text-sm text-text outline-none focus:border-primary"

const ResetPasswordLanding = () => {
  const router = useRouter()
  const { ready, token } = useLinkToken(PAGE_PATH)
  const [password, setPassword] = React.useState("")
  const [confirm, setConfirm] = React.useState("")
  const [error, setError] = React.useState<string | null>(null)
  const [refusal, setRefusal] = React.useState<Refusal | null>(null)
  const [pending, setPending] = React.useState(false)
  const busy = React.useRef(false)

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!token || busy.current) return
    setRefusal(null)
    if (password !== confirm) {
      setError("The two passwords do not match. Type the same password in both fields.")
      return
    }
    if (password.length < MIN_LENGTH) {
      setError("Use at least 8 characters.")
      return
    }
    busy.current = true
    setPending(true)
    setError(null)
    try {
      const { tldwAuth } = await import("@/services/tldw/TldwAuth")
      await tldwAuth.resetPassword(token, password, await linkConnection())
    } catch (err) {
      setRefusal(refusalFor(err))
      busy.current = false
      setPending(false)
      return
    }
    // The server ended every session; the button stays disabled while the page navigates.
    void router.replace("/login?password_reset=done")
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-bg px-4">
      <div className="w-full max-w-sm rounded-xl border border-border bg-surface p-8 shadow-sm">
        <h1 className="text-2xl font-semibold text-text">Set a new password</h1>
        {!ready ? null : !token ? (
          <div className="mt-4 space-y-3">
            <p className="text-sm text-text">{NO_TOKEN_LINE}</p>
            <NewLinkForm />
          </div>
        ) : (
          <div className="mt-4 space-y-3">
            <p className="text-sm text-text">
              Choose a new password. Setting it signs out every signed-in session of the account.
            </p>
            <p className="text-sm text-text-muted">{RULES}</p>
            <form className="space-y-3" onSubmit={handleSubmit} noValidate>
              <label className="block">
                <span className="text-sm font-medium text-text">New password</span>
                <input
                  name="new-password"
                  type="password"
                  autoComplete="new-password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  className={inputClass}
                />
              </label>
              <label className="block">
                <span className="text-sm font-medium text-text">Confirm new password</span>
                <input
                  name="confirm-password"
                  type="password"
                  autoComplete="new-password"
                  value={confirm}
                  onChange={(event) => setConfirm(event.target.value)}
                  className={inputClass}
                />
              </label>
              {error || refusal ? (
                <p role="alert" className="text-sm text-danger">
                  {error ?? refusal?.text}
                </p>
              ) : null}
              {refusal?.signIn ? (
                <p className="text-sm">
                  <Link className="underline hover:text-text" href="/login">
                    Go to sign-in
                  </Link>
                </p>
              ) : null}
              <button
                type="submit"
                disabled={pending}
                className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-white hover:bg-primaryStrong disabled:opacity-60"
              >
                {pending ? "Setting password..." : "Set password"}
              </button>
            </form>
            {refusal?.form ? <NewLinkForm /> : null}
          </div>
        )}
      </div>
    </div>
  )
}

export default function ResetPasswordPage() {
  if (isHostedTldwDeployment()) {
    return (
      <HostedOnlyRoutePlaceholder
        title="Password Reset Is Not Active Here"
        description="Hosted password recovery routes live in the private hosted distribution. Self-host deployments manage password recovery through local server configuration."
        plannedPath="/auth/reset-password"
      />
    )
  }
  return (
    <>
      <Head>
        <title>Set a new password | tldw</title>
      </Head>
      <ResetPasswordLanding />
    </>
  )
}
