import React from "react"
import Head from "next/head"
import Link from "next/link"

import { EMAIL_SHAPE, EmailLinkForm } from "@web/components/auth/EmailLinkForm"
import { HostedOnlyRoutePlaceholder } from "@web/components/navigation/HostedOnlyRoutePlaceholder"
import { EmailLinkCompletion } from "@web/routes/email-link-completion"
import { linkConnection } from "@web/routes/link-connection"
import { type LinkFlow, useEmailLinkFlow } from "@web/routes/use-link-token"
import { isServerUnreachableError, serverDetail } from "@/services/auth-errors"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { isAccountLockedError } from "@/services/tldw/session-identity"
import { decodeJwtPayload } from "@/utils/media-navigation-scope"

const PAGE_PATH = "/auth/reset-password"
const SIGN_IN_AFTER_RESET = "/login?password_reset=done"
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

const PASSWORD_RULE_HINTS = new Map([
  ["Password must contain at least one uppercase letter", "Include an uppercase letter."],
  ["Password must contain at least one lowercase letter", "Include a lowercase letter."],
  ["Password must contain at least one number", "Include a number."],
  ["Password must contain at least one special character", "Include a symbol."],
  ["Password is too common, please choose a more unique password", "Use a less common password."],
  ["Password must not contain your username", "Avoid using your username."],
  ["Password must not contain sequential or repeated characters", "Avoid sequences or repeats of three characters."]
])

// The reset endpoint returns known password requirements as a semicolon-separated string.
const passwordGuidance = (detail: string): string => {
  const hints = detail.split(";").flatMap((part) => {
    const requirement = part.trim()
    const minimum = Number(/^Password must be at least ([1-9][0-9]*) characters long$/.exec(requirement)?.[1])
    if (Number.isSafeInteger(minimum)) return [`Use at least ${minimum} characters.`]
    const hint = PASSWORD_RULE_HINTS.get(requirement)
    return hint ? [hint] : []
  })
  return hints.join(" ") || RULES
}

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
    return { text: `Choose a different password. ${passwordGuidance(detail)}` }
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

const ResetPasswordLanding = ({ ready, token, replacementPending, setRequestPending }: LinkFlow) => {
  const [password, setPassword] = React.useState("")
  const [confirm, setConfirm] = React.useState("")
  // A mismatch is the confirmation's error, a short password the first field's.
  const [error, setError] = React.useState<{ text: string; field: "password" | "confirm" } | null>(null)
  const lineId = React.useId()
  // The link's address, read unverified, only to offer it to a password manager as the account name.
  const accountEmail = React.useMemo(() => {
    const email = token ? decodeJwtPayload(token)?.email : undefined
    return typeof email === "string" && email.length <= 254 && EMAIL_SHAPE.test(email) ? email : null
  }, [token])
  const [refusal, setRefusal] = React.useState<Refusal | null>(null)
  const [pending, setPending] = React.useState(false)
  const [complete, setComplete] = React.useState(false)
  const busy = React.useRef(false)

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!token || busy.current || replacementPending) return
    setRefusal(null)
    if (password !== confirm) {
      setError({ text: "The two passwords do not match. Type the same password in both fields.", field: "confirm" })
      return
    }
    if (password.length < MIN_LENGTH) {
      setError({ text: "Use at least 8 characters.", field: "password" })
      return
    }
    busy.current = true
    setRequestPending(true)
    setPending(true)
    setError(null)
    try {
      const { tldwAuth } = await import("@/services/tldw/TldwAuth")
      await tldwAuth.resetPassword(token, password, await linkConnection())
      setPassword("")
      setConfirm("")
      setComplete(true)
    } catch (err) {
      setRefusal(refusalFor(err))
      busy.current = false
      setPending(false)
    } finally {
      setRequestPending(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-bg px-4">
      <div className="w-full max-w-sm rounded-xl border border-border bg-surface p-8 shadow-sm">
        <h1 className="text-2xl font-semibold text-text">Set a new password</h1>
        {!ready ? null : replacementPending ? (
          <p role="status" className="mt-4 text-sm text-text">
            Finishing the previous password reset. The new link will appear here.
          </p>
        ) : !token ? (
          <div className="mt-4 space-y-3">
            <p className="text-sm text-text">{NO_TOKEN_LINE}</p>
            <NewLinkForm />
          </div>
        ) : complete ? (
          <EmailLinkCompletion href={SIGN_IN_AFTER_RESET} label="Go to sign-in" submittedToken={token}>
            Your password has been reset. Sign in with your new password.
          </EmailLinkCompletion>
        ) : (
          <div className="mt-4 space-y-3">
            <p className="text-sm text-text">
              Choose a new password. Setting it signs out every signed-in session of the account.
            </p>
            <p className="text-sm text-text-muted">{RULES}</p>
            <form method="post" className="space-y-3" onSubmit={handleSubmit} noValidate>
              {accountEmail ? (
                <label className="block">
                  <span className="text-sm font-medium text-text">Account email</span>
                  <input
                    name="username"
                    type="email"
                    autoComplete="username"
                    value={accountEmail}
                    readOnly
                    className={inputClass}
                  />
                </label>
              ) : null}
              <label className="block">
                <span className="text-sm font-medium text-text">New password</span>
                <input
                  name="new-password"
                  type="password"
                  autoComplete="new-password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  aria-invalid={error?.field === "password" ? true : undefined}
                  aria-describedby={error?.field === "password" ? lineId : undefined}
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
                  aria-invalid={error?.field === "confirm" ? true : undefined}
                  aria-describedby={error?.field === "confirm" ? lineId : undefined}
                  className={inputClass}
                />
              </label>
              {error || refusal ? (
                <p id={lineId} role="alert" className="text-sm text-danger">
                  {error?.text ?? refusal?.text}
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

const ResetPasswordRoute = () => {
  const { revision, ...flow } = useEmailLinkFlow(PAGE_PATH)
  return (
    <>
      <Head>
        <title>Set a new password | tldw</title>
      </Head>
      <ResetPasswordLanding key={revision} {...flow} />
    </>
  )
}

export default function ResetPasswordPage() {
  return isHostedTldwDeployment() ? (
    <HostedOnlyRoutePlaceholder
      title="Password Reset Is Not Active Here"
      description="Hosted password recovery routes live in the private hosted distribution. Self-host deployments manage password recovery through local server configuration."
      plannedPath="/auth/reset-password"
    />
  ) : (
    <ResetPasswordRoute />
  )
}
