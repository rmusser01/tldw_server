import React from "react"
import Head from "next/head"
import Link from "next/link"
import SingletonRouter, { useRouter } from "next/router"

import { EMAIL_SHAPE, EmailLinkForm } from "@web/components/auth/EmailLinkForm"
import { HostedOnlyRoutePlaceholder } from "@web/components/navigation/HostedOnlyRoutePlaceholder"
import { EmailLinkCompletion } from "@web/routes/email-link-completion"
import { linkConnection } from "@web/routes/link-connection"
import { type LinkFlow, useEmailLinkFlow } from "@web/routes/use-link-token"
import { isServerUnreachableError, serverDetail } from "@/services/auth-errors"
import type { UserInfo } from "@/services/tldw/TldwAuth"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { errorCode, isAccountLockedError, noteUnlockLanding } from "@/services/tldw/session-identity"
import { decodeJwtPayload } from "@/utils/media-navigation-scope"

const PAGE_PATH = "/auth/magic-link"
let activeMagicLinkToken: string | null = null
const NEUTRAL_LINE =
  "This link does not say which account it is for. Continue only if you asked for it."
const NO_TOKEN_LINE =
  "This page needs the link from your email. Open the link in the email again; if it has expired, send yourself a new one."
const SERVER_FAILED_LINE =
  "The server could not finish signing you in. Try again, or send yourself a new link."
// Two-factor authentication: the server asks for the code before it spends the link.
const CODE_LINE =
  "This account uses two-factor authentication. Enter the code from your authenticator app, or one of your backup codes, then press Sign in."
const CODE_LABEL = "Authenticator code or backup code"
const CODE_EMPTY_LINE = "Enter the code from your authenticator app, or a backup code."
const CODE_WRONG_LINE =
  "That code did not work. Enter a new code from your authenticator app, or a backup code."
const CODE_WAIT_LINE = "Too many codes were tried. Wait a minute, then press Sign in again."

type Claims = Record<string, unknown> | null

type Refusal = {
  text: string
  /** The "Send me a new link" form follows. */
  form?: boolean
  /** The Sign in button stays. */
  retry?: boolean
  /** A link to the server settings follows. */
  settings?: boolean
}

// The link's claims are read unverified: they choose the words on this page
// and where it lands after a sign-in, nothing else. The server judges the link.
const linkLine = (claims: Claims): string => {
  const email = claims?.email
  // Only something shaped like an address is shown as "the account".
  if (!claims || typeof email !== "string" || email.length > 254 || !EMAIL_SHAPE.test(email)) return NEUTRAL_LINE
  if (claims.purpose === "account_unlock") {
    return claims.restore_email === true
      ? `This link makes ${email} the account's email address again, replaces the password with one nobody knows, turns off two-factor authentication, unlocks the account and signs you in. If this is not your address, close this page.`
      : `This link unlocks the account with the address ${email} and signs you in. If this is not your address, close this page.`
  }
  if (claims.purpose === undefined) {
    return `This link signs in to ${email}. If this is not your address, close this page.`
  }
  // Any other purpose (an administrator's step-up link) is not a sign-in link.
  return NEUTRAL_LINE
}

const claimId = (value: unknown): string | null => {
  if (typeof value === "string" && value) return value
  if (typeof value === "number" && Number.isFinite(value)) return String(value)
  return null
}

// A token without `exp` counts as live.
const expired = (token: string): boolean => {
  const exp = decodeJwtPayload(token)?.exp
  return typeof exp === "number" && exp * 1000 <= Date.now()
}

const sessionLine = (user: UserInfo, link: Claims): string | null => {
  const userId = claimId(user.id)
  if (!user.is_active || userId === null) return null
  if (userId === claimId(link?.user_id)) {
    return "This browser is already signed in to this account."
  }
  const name =
    typeof user.username === "string" && user.username ? user.username : "another account"
  return `This browser is signed in to ${name}. Continuing signs it in to the account of this link instead.`
}

// Fixed copy only: the raw server text is never shown.
const refusalFor = (error: unknown): Refusal => {
  const status = (error as { status?: unknown } | null)?.status
  const detail = serverDetail(error)
  const message = String((error as { message?: unknown } | null)?.message ?? "")
  // Checked before the status tests (the request core can answer 400 with it),
  // and before the unreachable test (classifyAuthError counts it as unreachable).
  if (/server not configured/i.test(message)) {
    return {
      text: "This browser is not connected to a tldw server yet. Connect it in Settings, then open the link again.",
      form: true,
      settings: true
    }
  }
  if (status === 400) {
    if (detail.includes("expired")) {
      return { text: "This link has expired. Send yourself a new one.", form: true }
    }
    if (detail.includes("only available in multi-user mode")) {
      return {
        text: "This server does not use emailed sign-in links. Sign in with your API key in Settings.",
        settings: true
      }
    }
    return {
      text: "This link cannot be used. It may have been used already, or it was sent to an address this account no longer has. Send yourself a new one.",
      form: true
    }
  }
  if (isAccountLockedError(error)) {
    return {
      text: 'This link cannot unlock the account. Use the newest "Your account was locked" email, or send yourself a new link.',
      form: true
    }
  }
  if (status === 401) return { text: "This account cannot sign in. Ask an administrator." }
  if (status === 403) {
    return { text: "This link cannot be used to sign in on this server. Ask an administrator." }
  }
  if (status === 503) {
    return {
      text: "Sign-in by link is unavailable right now. Try again in a minute; if this link no longer works, send yourself a new one.",
      form: true,
      retry: true
    }
  }
  if (typeof status === "number" && status >= 500) {
    return { text: SERVER_FAILED_LINE, form: true, retry: true }
  }
  if (isServerUnreachableError(error)) {
    return {
      text: "Could not reach the server. Check your connection and try again.",
      form: true,
      retry: true,
      settings: true
    }
  }
  return { text: SERVER_FAILED_LINE, form: true, retry: true }
}

const sendNewLink = async (email: string): Promise<string> => {
  const { tldwAuth } = await import("@/services/tldw/TldwAuth")
  return tldwAuth.requestMagicLink(email, await linkConnection())
}

const NewLinkForm = () => (
  <EmailLinkForm emailLabel="Your email address" submitLabel="Send me a new link" send={sendNewLink} />
)

/**
 * The page a mailed sign-in or unlock link opens. It says which account the
 * link is for and redeems it only when the button is pressed, so a mail
 * scanner that loads the page spends nothing.
 */
const MagicLinkLanding = ({ ready, token, replacementPending, setRequestPending }: LinkFlow) => {
  const claims = React.useMemo(() => (token ? decodeJwtPayload(token) : null), [token])
  const isUnlock = claims?.purpose === "account_unlock"
  // Only `replace` is used: it calls the live router, so it still works after an unmount.
  const router = useRouter()
  const mounted = React.useRef(false)
  const replaced = React.useRef(false)
  if (token) {
    activeMagicLinkToken = token
  }
  if (replacementPending || ("token" in router.query && router.query.token !== token)) {
    replaced.current = true
  }
  React.useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])
  const [session, setSession] = React.useState<string | null>(null)
  const [refusal, setRefusal] = React.useState<Refusal | null>(null)
  const [pending, setPending] = React.useState(false)
  const [signedIn, setSignedIn] = React.useState(false)
  const busy = React.useRef(false)
  // Set once the server has answered that this account needs its code.
  const [codeAsked, setCodeAsked] = React.useState(false)
  const [code, setCode] = React.useState("")
  const codeField = React.useRef<HTMLInputElement>(null)

  // When the field appears, and again after each refused code: the keyboard is in
  // the field and what is in it is selected, so the next code replaces it.
  React.useEffect(() => {
    if (!codeAsked || pending) return
    codeField.current?.focus()
    codeField.current?.select()
  }, [codeAsked, pending, refusal])

  // A refusal takes the keyboard, so a screen reader user lands on it and not at the top of the page.
  // While the code field is on screen the effect above keeps the keyboard there instead.
  const refusalLine = React.useRef<HTMLParagraphElement>(null)
  React.useEffect(() => {
    if (!refusal || (codeAsked && refusal.retry)) return
    refusalLine.current?.focus()
  }, [refusal, codeAsked])

  React.useEffect(() => {
    if (!token) return
    let cancelled = false
    void (async () => {
      try {
        const { tldwClient } = await import("@/services/tldw/TldwApiClient")
        const config = await tldwClient.getConfig()
        const accessToken = config?.authMode === "multi-user" ? config.accessToken : undefined
        if (cancelled || busy.current || typeof accessToken !== "string" || !accessToken) return
        const refreshToken = config?.refreshToken
        // An expired access token can still be renewed by the usual authenticated request flow.
        const renewable = typeof refreshToken === "string" && refreshToken !== "" && !expired(refreshToken)
        if (expired(accessToken) && !renewable) return
        const { tldwAuth } = await import("@/services/tldw/TldwAuth")
        if (cancelled || busy.current) return
        // The server can end a session before its local tokens expire.
        const user = await tldwAuth.getCurrentUser()
        if (!cancelled && !busy.current) setSession(sessionLine(user, claims))
      } catch {
        // No line: it is context, not a condition of signing in.
      }
    })()
    return () => {
      cancelled = true
    }
  }, [token, claims])

  const redeem = async () => {
    if (!token || busy.current || replacementPending) return
    // A code typed or pasted with spaces ("123 456") is sent without them.
    const sentCode = codeAsked ? code.replace(/\s+/g, "") : ""
    if (codeAsked && !sentCode) {
      setRefusal({ text: CODE_EMPTY_LINE, retry: true })
      return
    }
    busy.current = true
    setRequestPending(true)
    setPending(true)
    setRefusal(null)
    try {
      const { tldwAuth } = await import("@/services/tldw/TldwAuth")
      const connection = await linkConnection()
      await (sentCode
        ? tldwAuth.verifyMagicLink(token, connection, sentCode)
        : tldwAuth.verifyMagicLink(token, connection))
      // Signing in to another account remounts the app, so this page may be gone: land from here.
      if (!mounted.current) {
        const liveRouter = SingletonRouter.router ?? router
        const liveQuery = liveRouter.query ?? {}
        const tokenSuperseded =
          (activeMagicLinkToken !== null && activeMagicLinkToken !== token) ||
          ("token" in liveQuery && liveQuery.token !== token)
        const livePathname =
          typeof liveRouter.pathname === "string" && liveRouter.pathname !== ""
            ? liveRouter.pathname
            : typeof window !== "undefined"
              ? window.location.pathname
              : ""
        const leftPage = livePathname !== "" && livePathname !== PAGE_PATH
        if (!replaced.current && !tokenSuperseded && !leftPage) {
          if (isUnlock) noteUnlockLanding(claims.restore_email === true ? "taken_back" : "unlocked")
          void router.replace(isUnlock ? "/settings/sessions" : "/").catch(() => undefined)
        }
        return
      }
      setCode("")
      setSignedIn(true)
    } catch (error) {
      const status = (error as { status?: unknown } | null)?.status
      const reason = status === 401 ? errorCode(error) : undefined
      if (reason === "mfa_required") {
        // Not a refusal: the link is unspent and the page now asks for the code.
        setCodeAsked(true)
      } else if (reason === "mfa_invalid") {
        setRefusal({ text: CODE_WRONG_LINE, retry: true })
      } else if (status === 429 && sentCode) {
        setRefusal({ text: CODE_WAIT_LINE, retry: true })
      } else {
        setRefusal(refusalFor(error))
      }
      busy.current = false
      setPending(false)
    } finally {
      setRequestPending(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-bg px-4">
      <div className="w-full max-w-sm rounded-xl border border-border bg-surface p-8 shadow-sm">
        <h1 className="text-2xl font-semibold text-text">Sign in with your emailed link</h1>
        {!ready ? null : replacementPending ? (
          <p role="status" className="mt-4 text-sm text-text">
            Finishing the previous sign-in. The new link will appear here.
          </p>
        ) : !token ? (
          <div className="mt-4 space-y-3">
            <p className="text-sm text-text">{NO_TOKEN_LINE}</p>
            <NewLinkForm />
          </div>
        ) : signedIn ? (
          <EmailLinkCompletion
            href={isUnlock ? "/settings/sessions" : "/"}
            label={isUnlock ? "Open Active sessions" : "Continue to tldw"}
            submittedToken={token}
            beforeNavigate={isUnlock
              ? () => noteUnlockLanding(claims.restore_email === true ? "taken_back" : "unlocked")
              : undefined}
          >
            You’re signed in.
          </EmailLinkCompletion>
        ) : (
          <div className="mt-4 space-y-3">
            <p className="text-sm text-text">{linkLine(claims)}</p>
            {session ? <p className="text-sm text-text-muted">{session}</p> : null}
            {refusal ? (
              <p ref={refusalLine} tabIndex={-1} role="alert" className="text-sm text-danger">
                {refusal.text}
              </p>
            ) : null}
            {refusal?.settings ? (
              <p className="text-sm">
                <Link className="underline hover:text-text" href="/settings/tldw">
                  Open Settings
                </Link>
              </p>
            ) : null}
            {codeAsked && (!refusal || refusal.retry) ? (
              <div className="space-y-2">
                <p id="magic-link-code-help" className="text-sm text-text">
                  {CODE_LINE}
                </p>
                <label htmlFor="magic-link-code" className="block text-sm font-medium text-text">
                  {CODE_LABEL}
                </label>
                <input
                  id="magic-link-code"
                  ref={codeField}
                  type="text"
                  autoComplete="one-time-code"
                  autoCapitalize="off"
                  spellCheck={false}
                  aria-describedby="magic-link-code-help"
                  value={code}
                  onChange={(event) => setCode(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") void redeem()
                  }}
                  readOnly={pending}
                  className="w-full rounded-md border border-border bg-bg px-3 py-2 text-sm text-text"
                />
              </div>
            ) : null}
            {!refusal || refusal.retry ? (
              <button
                type="button"
                onClick={() => void redeem()}
                disabled={pending}
                className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-white hover:bg-primaryStrong disabled:opacity-60"
              >
                {pending ? "Signing in..." : "Sign in"}
              </button>
            ) : null}
            {refusal?.form ? <NewLinkForm /> : null}
          </div>
        )}
      </div>
    </div>
  )
}

const MagicLinkRoute = () => {
  const { revision, ...flow } = useEmailLinkFlow(PAGE_PATH)
  return (
    <>
      <Head>
        <title>Sign in with a link | tldw</title>
      </Head>
      <MagicLinkLanding key={revision} {...flow} />
    </>
  )
}

export default function MagicLinkPage() {
  return isHostedTldwDeployment() ? (
    <HostedOnlyRoutePlaceholder
      title="Magic Link Sign-In Is Not Active Here"
      description="Hosted magic-link routes live in the private hosted distribution. Self-host deployments keep auth inside the local server and settings surface."
      plannedPath="/auth/magic-link"
    />
  ) : (
    <MagicLinkRoute />
  )
}
