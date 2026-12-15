import React from "react"

import {
  isServerUnreachableError,
  serverDetail
} from "@/services/auth-errors"

/** The shape of an email address, as the sign-in and link pages read one. */
export const EMAIL_SHAPE = /^[^\s@]+@[^\s@]+$/

const EMPTY_EMAIL_MESSAGE = "Enter the email address of the account."
const SENT_FALLBACK = "If the account exists, a link has been sent."

// Fixed copy only: the raw server text is never shown.
const sendFailureMessage = (err: unknown): string => {
  const status = (err as { status?: unknown } | null)?.status
  const message = String((err as { message?: unknown } | null)?.message ?? "")
  // Checked before the status tests (the request core can answer 400 with it),
  // and before the unreachable test (classifyAuthError counts it as unreachable).
  if (/server not configured/i.test(message)) {
    return "This browser is not connected to a tldw server yet. Connect it in Settings, then try again."
  }
  if (status === 422) return "Enter a valid email address."
  if (status === 400) {
    return serverDetail(err).includes("only available in multi-user mode")
      ? "This server does not use emailed links. Sign in with your API key in Settings."
      : "Could not send the link. Check the address and try again."
  }
  if (isServerUnreachableError(err)) {
    return "Could not reach the server. Check your connection and try again."
  }
  return "Could not send the link. Try again in a minute."
}

/** One email field and one button that asks the server to mail a link. */
export function EmailLinkForm(props: {
  emailLabel: string
  submitLabel: string
  send: (email: string) => Promise<string>
  initialEmail?: string
}) {
  const { emailLabel, submitLabel, send, initialEmail = "" } = props
  const [email, setEmail] = React.useState(initialEmail)
  // The field follows the caller's address until the user types in it.
  const edited = React.useRef(false)
  React.useEffect(() => {
    if (!edited.current) setEmail(initialEmail)
  }, [initialEmail])
  const [sent, setSent] = React.useState<string | null>(null)
  const [error, setError] = React.useState<string | null>(null)
  const [pending, setPending] = React.useState(false)
  const busy = React.useRef(false)
  const lineId = React.useId()
  const field = React.useRef<HTMLInputElement>(null)
  const errorLine = React.useRef<HTMLParagraphElement>(null)

  // A refused send moves the keyboard to the message, so a screen reader user lands on it.
  // The empty-address message is tied to the field, and the keyboard goes there instead (below).
  React.useEffect(() => {
    if (error && error !== EMPTY_EMAIL_MESSAGE) errorLine.current?.focus()
  }, [error])

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (busy.current) return
    setSent(null)
    const address = email.trim()
    if (!address) {
      setError(EMPTY_EMAIL_MESSAGE)
      field.current?.focus()
      return
    }
    busy.current = true
    setPending(true)
    setError(null)
    try {
      const message = await send(address)
      setSent(message || SENT_FALLBACK)
    } catch (err) {
      setError(sendFailureMessage(err))
    } finally {
      busy.current = false
      setPending(false)
    }
  }

  return (
    <form className="space-y-3" onSubmit={handleSubmit} noValidate>
      <label className="block">
        <span className="text-sm font-medium text-text">{emailLabel}</span>
        <input
          ref={field}
          name="email"
          type="email"
          autoComplete="email"
          value={email}
          onChange={(event) => {
            edited.current = true
            setEmail(event.target.value)
          }}
          aria-invalid={error === EMPTY_EMAIL_MESSAGE ? true : undefined}
          aria-describedby={error ? lineId : undefined}
          className="mt-1 w-full rounded-md border border-border bg-bg px-3 py-2 text-sm text-text outline-none focus:border-primary"
        />
      </label>
      {error ? (
        <p id={lineId} ref={errorLine} tabIndex={-1} role="alert" className="text-sm text-danger">
          {error}
        </p>
      ) : null}
      {sent ? (
        <p role="status" className="text-sm text-text">
          {sent}
        </p>
      ) : null}
      <button
        type="submit"
        disabled={pending}
        className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-white hover:bg-primaryStrong disabled:opacity-60"
      >
        {submitLabel}
      </button>
    </form>
  )
}
