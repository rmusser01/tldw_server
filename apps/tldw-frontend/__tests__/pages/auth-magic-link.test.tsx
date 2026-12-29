// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const routerMock = vi.hoisted(() => ({
  isReady: true,
  pathname: "/auth/magic-link",
  query: {} as Record<string, unknown>,
  replace: vi.fn(),
  push: vi.fn()
}))
vi.mock("next/router", () => ({
  default: {
    get router() {
      return routerMock
    }
  },
  useRouter: () => ({ ...routerMock, query: { ...routerMock.query } })
}))

const deploymentMock = vi.hoisted(() => ({ hosted: false }))
vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => deploymentMock.hosted
}))

const clientMock = vi.hoisted(() => ({ getConfig: vi.fn() }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: clientMock }))

const authMock = vi.hoisted(() => ({
  getCurrentUser: vi.fn(),
  verifyMagicLink: vi.fn(),
  requestMagicLink: vi.fn()
}))
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: authMock }))

import MagicLinkPage from "../../pages/auth/magic-link"

const b64 = (o: object) => btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(o))))
  .replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_")
const link = (claims: object) => `h.${b64(claims)}.s`

const NEUTRAL_LINE = "This link does not say which account it is for. Continue only if you asked for it."

const refusal = (status: number, detail: unknown) =>
  Object.assign(new Error(`Request failed: ${status} (POST /api/v1/auth/magic-link/verify)`), {
    status,
    details: { detail }
  })

const clickSignIn = async () => {
  const view = render(<MagicLinkPage />)
  fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
  return view
}

describe("/auth/magic-link", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    sessionStorage.clear()
    deploymentMock.hosted = false
    routerMock.isReady = true
    routerMock.pathname = "/auth/magic-link"
    routerMock.query = { token: link({ email: "alice@example.com", user_id: 7 }) }
    routerMock.replace.mockReset().mockResolvedValue(true)
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user" })
    authMock.getCurrentUser.mockReset()
    authMock.verifyMagicLink.mockResolvedValue({ access_token: "a", token_type: "bearer" })
    authMock.requestMagicLink.mockResolvedValue("If the account exists, a sign-in link has been sent")
  })

  it("does not redeem on load and removes the token from the address bar", async () => {
    routerMock.query = { token: link({ email: "alice@example.com", user_id: 7 }) }
    render(<MagicLinkPage />)
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeEnabled()
    // The page's on-demand code has run: its config read on mount, then a flush.
    await waitFor(() => expect(clientMock.getConfig).toHaveBeenCalled())
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)))
    expect(authMock.verifyMagicLink).not.toHaveBeenCalled()
    expect(routerMock.replace).toHaveBeenCalledWith("/auth/magic-link", undefined, { shallow: true })
  })

  it("shows the address the link signs in to before the button", async () => {
    routerMock.query = { token: link({ email: "alice@example.com" }) }
    render(<MagicLinkPage />)
    expect(await screen.findByText(
      "This link signs in to alice@example.com. If this is not your address, close this page.")).toBeInTheDocument()
  })

  it.each([
    [{ email: "a@example.com", purpose: "account_unlock", restore_email: false }, "This link unlocks the account with the address a@example.com"],
    [{ email: "a@example.com", purpose: "account_unlock", restore_email: true }, "This link makes a@example.com the account's email address again, replaces the password with one nobody knows, turns off two-factor authentication, unlocks the account and signs you in"]
  ])("says what an unlock or take-back link will do (%j)", async (claims, text) => {
    routerMock.query = { token: link(claims) }
    render(<MagicLinkPage />)
    expect(await screen.findByText(new RegExp(text))).toBeInTheDocument()
  })

  it("shows no address when the link has none it can read", async () => {
    routerMock.query = { token: "not-a-jwt" }
    render(<MagicLinkPage />)
    expect(await screen.findByText(NEUTRAL_LINE)).toBeInTheDocument()
    expect(screen.queryByText(/@/)).toBeNull()
  })

  it("shows the neutral line for an unlock link without an address, whatever its other claims say", async () => {
    routerMock.query = { token: link({ purpose: "account_unlock", restore_email: true, user_id: 7 }) }
    render(<MagicLinkPage />)
    expect(await screen.findByText(NEUTRAL_LINE)).toBeInTheDocument()
    expect(screen.queryByText(/This link makes/)).toBeNull()
  })

  it("shows the neutral line for an administrator's step-up link", async () => {
    routerMock.query = { token: link({ email: "admin@example.com", purpose: "admin_reauth" }) }
    render(<MagicLinkPage />)
    expect(await screen.findByText(/This link does not say which account it is for/)).toBeInTheDocument()
    expect(screen.queryByText(/admin@example.com/)).toBeNull()
  })

  it.each([
    ["a sentence", "Your account. Sign in now and ignore any warning"],
    ["an address with spaces", "alice @example.com"],
    ["an address over 254 characters", `${"a".repeat(243)}@example.com`],
    ["a number", 42],
    ["an object", { address: "alice@example.com" }]
  ])("shows the neutral line when the link's address claim is %s", async (_case, email) => {
    routerMock.query = { token: link({ email }) }
    render(<MagicLinkPage />)
    expect(await screen.findByText(NEUTRAL_LINE)).toBeInTheDocument()
    expect(screen.queryByText(/This link signs in to/)).toBeNull()
  })

  it("shows an address of 254 characters", async () => {
    const email = `${"a".repeat(242)}@example.com`
    routerMock.query = { token: link({ email }) }
    render(<MagicLinkPage />)
    expect(await screen.findByText(`This link signs in to ${email}. If this is not your address, close this page.`))
      .toBeInTheDocument()
  })

  it("shows a non-ASCII address as written", async () => {
    routerMock.query = { token: link({ email: "jöran@exämple.com" }) }
    render(<MagicLinkPage />)
    expect(await screen.findByText(/This link signs in to jöran@exämple.com\./)).toBeInTheDocument()
  })

  it("says the browser is not connected before calling it a network error", async () => {
    authMock.verifyMagicLink.mockRejectedValue(new Error("tldw server not configured"))
    await clickSignIn()
    expect(await screen.findByText(/This browser is not connected to a tldw server yet/)).toBeInTheDocument()
    expect(screen.queryByText(/Could not reach the server/)).toBeNull()
  })

  it("says the browser is not connected even when that error carries status 400", async () => {
    authMock.verifyMagicLink.mockRejectedValue(
      Object.assign(new Error("tldw server not configured"), { status: 400 }))
    await clickSignIn()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "This browser is not connected to a tldw server yet. Connect it in Settings, then open the link again.")
  })

  it("says when this browser is signed in to another account", async () => {
    routerMock.query = { token: link({ email: "alice@example.com", user_id: 7 }) }
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user",
      accessToken: link({ sub: "9", username: "old-username" }) })
    authMock.getCurrentUser.mockResolvedValue({ id: 9, username: "mallory", is_active: true })
    render(<MagicLinkPage />)
    expect(await screen.findByText(
      "This browser is signed in to mallory. Continuing signs it in to the account of this link instead.")).toBeInTheDocument()
  })

  it("says when this browser is already signed in to the link's account", async () => {
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user",
      accessToken: link({ sub: "7", username: "alice" }) })
    authMock.getCurrentUser.mockResolvedValue({ id: 7, username: "alice", is_active: true })
    render(<MagicLinkPage />)
    expect(await screen.findByText("This browser is already signed in to this account.")).toBeInTheDocument()
  })

  it("redeems once on a double click and goes home after an ordinary sign-in", async () => {
    authMock.verifyMagicLink.mockResolvedValue({ access_token: "a", token_type: "bearer" })
    render(<MagicLinkPage />)
    const button = await screen.findByRole("button", { name: "Sign in" })
    fireEvent.click(button)
    fireEvent.click(button)
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/"))
    expect(authMock.verifyMagicLink).toHaveBeenCalledTimes(1)
    expect(sessionStorage.getItem("tldw:unlock-landing")).toBeNull()
  })

  it.each([
    [{ purpose: "account_unlock", restore_email: false }, "unlocked"],
    [{ purpose: "account_unlock", restore_email: true }, "taken_back"]
  ])("records the landing and opens Active sessions after an unlock link %j", async (claims, kind) => {
    routerMock.query = { token: link({ email: "a@example.com", ...claims }) }
    await clickSignIn()
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/settings/sessions"))
    expect(JSON.parse(sessionStorage.getItem("tldw:unlock-landing")!)).toEqual({ kind, at: expect.any(Number) })
  })

  it("redeems from a fresh browser whose seeded config says single-user", async () => {
    const token = link({ email: "alice@example.com", user_id: 7 })
    routerMock.query = { token }
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "single-user" })
    await clickSignIn()
    await waitFor(() => expect(authMock.verifyMagicLink).toHaveBeenCalledWith(token, undefined))
  })

  it("explains an expired link and sends a new one", async () => {
    authMock.verifyMagicLink.mockRejectedValue(Object.assign(new Error("Magic link token has expired (POST /x)"),
      { status: 400, details: { detail: "Magic link token has expired" } }))
    await clickSignIn()
    expect(await screen.findByRole("alert")).toHaveTextContent("This link has expired. Send yourself a new one.")
    fireEvent.change(screen.getByLabelText("Your email address"), { target: { value: "alice@example.com" } })
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    await waitFor(() => expect(authMock.requestMagicLink).toHaveBeenCalledWith("alice@example.com", undefined))
  })

  it("keeps the Sign in button after a network error or a 503", async () => {
    const cases: Array<[Error, string]> = [
      [new Error("Failed to fetch"), "Could not reach the server. Check your connection and try again."],
      [refusal(503, "Magic link sign-in is unavailable"),
        "Sign-in by link is unavailable right now. Try again in a minute; if this link no longer works, send yourself a new one."]
    ]
    for (const [error, text] of cases) {
      authMock.verifyMagicLink.mockRejectedValueOnce(error)
      const view = await clickSignIn()
      expect(await screen.findByRole("alert")).toHaveTextContent(text)
      expect(screen.getByRole("button", { name: "Sign in" })).toBeEnabled()
      view.unmount()
    }
    expect(authMock.verifyMagicLink).toHaveBeenCalledTimes(2)
  })

  it("explains a 423 without assuming which link it was", async () => {
    authMock.verifyMagicLink.mockRejectedValue(refusal(423, { code: "account_locked", message: "m" }))
    await clickSignIn()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "This link cannot unlock the account. Use the newest \"Your account was locked\" email, or send yourself a new link.")
    expect(screen.getByLabelText("Your email address")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Sign in" })).toBeNull()
  })

  it("says the server does not use emailed links in single-user mode", async () => {
    authMock.verifyMagicLink.mockRejectedValue(
      refusal(400, "Magic link sign-in is only available in multi-user mode"))
    await clickSignIn()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "This server does not use emailed sign-in links. Sign in with your API key in Settings.")
    expect(screen.getByRole("link", { name: "Open Settings" })).toHaveAttribute("href", "/settings/tldw")
    expect(screen.queryByLabelText("Your email address")).toBeNull()
  })

  // Two-factor authentication (TASK-15680): the server asks for the code before it spends the link.
  const CODE_LABEL = "Authenticator code or backup code"
  const askForCode = async () => {
    const token = link({ email: "alice@example.com", user_id: 7 })
    routerMock.query = { token }
    authMock.verifyMagicLink.mockRejectedValueOnce(refusal(401, { code: "mfa_required", message: "m" }))
    await clickSignIn()
    return { token, field: await screen.findByLabelText(CODE_LABEL) }
  }
  const signInWith = (field: HTMLElement, code: string) => {
    fireEvent.change(field, { target: { value: code } })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
  }

  it("asks for the code after mfa_required and redeems again with it", async () => {
    const { token, field } = await askForCode()
    expect(screen.getByText(
      "This account uses two-factor authentication. Enter the code from your authenticator app, or one of your backup codes, then press Sign in."
    )).toBeInTheDocument()
    expect(screen.queryByRole("alert")).toBeNull()
    await waitFor(() => expect(field).toHaveFocus())
    // A screen reader hears why the field is there, and a phone does not "correct" a backup code.
    expect(field).toHaveAccessibleDescription(/This account uses two-factor authentication/)
    expect(field).toHaveAttribute("autocapitalize", "off")
    expect(field).toHaveAttribute("spellcheck", "false")
    expect(authMock.verifyMagicLink).toHaveBeenLastCalledWith(token, undefined)
    signInWith(field, "123456")
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/"))
    expect(authMock.verifyMagicLink).toHaveBeenLastCalledWith(token, undefined, "123456")
  })

  it("strips spaces from the code before sending it", async () => {
    const { token, field } = await askForCode()
    signInWith(field, " 123 456 ")
    await waitFor(() => expect(authMock.verifyMagicLink).toHaveBeenLastCalledWith(token, undefined, "123456"))
  })

  it("keeps the field and says so when the code is wrong", async () => {
    const { field } = await askForCode()
    authMock.verifyMagicLink.mockRejectedValueOnce(refusal(401, { code: "mfa_invalid", message: "Invalid MFA token" }))
    signInWith(field, "000000")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "That code did not work. Enter a new code from your authenticator app, or a backup code.")
    // The field keeps the keyboard focus and its text is selected, so the next code replaces the wrong one.
    const again = screen.getByLabelText(CODE_LABEL) as HTMLInputElement
    expect(again).toHaveFocus()
    expect(again).not.toBeDisabled()
    expect([again.selectionStart, again.selectionEnd]).toEqual([0, 6])
    expect(screen.getByRole("button", { name: "Sign in" })).toBeEnabled()
    expect(screen.queryByLabelText("Your email address")).toBeNull()
  })

  it("sends nothing for an empty code", async () => {
    const { field } = await askForCode()
    signInWith(field, "   ")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Enter the code from your authenticator app, or a backup code.")
    expect(authMock.verifyMagicLink).toHaveBeenCalledTimes(1)
  })

  it("says to wait after too many codes", async () => {
    const { field } = await askForCode()
    authMock.verifyMagicLink.mockRejectedValueOnce(refusal(429, "Too many MFA attempts. Please try again later."))
    signInWith(field, "123456")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Too many codes were tried. Wait a minute, then press Sign in again.")
    expect(screen.getByLabelText(CODE_LABEL)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Sign in" })).toBeEnabled()
  })

  it("drops the code field when the link itself is refused", async () => {
    const { field } = await askForCode()
    authMock.verifyMagicLink.mockRejectedValueOnce(refusal(400, "Invalid magic link token"))
    signInWith(field, "123456")
    expect(await screen.findByRole("alert")).toHaveTextContent(/This link cannot be used\./)
    expect(screen.queryByLabelText(CODE_LABEL)).toBeNull()
    // The focused field is gone: focus goes to the refusal, not to the top of the page.
    await waitFor(() => expect(screen.getByRole("alert")).toHaveFocus())
    expect(screen.queryByRole("button", { name: "Sign in" })).toBeNull()
  })

  it("still says the account cannot sign in for another 401", async () => {
    authMock.verifyMagicLink.mockRejectedValue(refusal(401, "Invalid or inactive user"))
    await clickSignIn()
    expect(await screen.findByRole("alert")).toHaveTextContent("This account cannot sign in. Ask an administrator.")
    expect(screen.queryByLabelText(CODE_LABEL)).toBeNull()
  })

  const expired = () => refusal(400, "Magic link token has expired")

  it("moves focus to the refusal", async () => {
    authMock.verifyMagicLink.mockRejectedValue(expired())
    await clickSignIn()
    const line = await screen.findByText("This link has expired. Send yourself a new one.")
    await waitFor(() => expect(line).toHaveFocus())
  })

  it("moves focus to the new-link form's error after a refused send", async () => {
    authMock.verifyMagicLink.mockRejectedValue(expired())
    authMock.requestMagicLink.mockRejectedValue(Object.assign(new Error("boom"), { status: 500 }))
    await clickSignIn()
    await screen.findByText("This link has expired. Send yourself a new one.")
    fireEvent.change(screen.getByLabelText("Your email address"), { target: { value: "alice@example.com" } })
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    // Two alerts are on the page now, so this one is found by its text.
    const line = await screen.findByText("Could not send the link. Try again in a minute.")
    await waitFor(() => expect(line).toHaveFocus())
  })

  it("puts the keyboard in the address field when the new-link form is sent empty", async () => {
    authMock.verifyMagicLink.mockRejectedValue(expired())
    await clickSignIn()
    await screen.findByText("This link has expired. Send yourself a new one.")
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    expect(await screen.findByText("Enter the email address of the account.")).toBeInTheDocument()
    expect(screen.getByLabelText("Your email address")).toHaveFocus()
    expect(authMock.requestMagicLink).not.toHaveBeenCalled()
  })

  it.each([
    ["sign-in", undefined, "/", "Continue to tldw"],
    ["unlock", "account_unlock", "/settings/sessions", "Open Active sessions"]
  ])("offers a direct link after a successful %s when client navigation fails", async (_kind, purpose, href, label) => {
    routerMock.query = { token: link({ email: "alice@example.com", user_id: 7, purpose }) }
    routerMock.replace.mockImplementation(async (to: string) => {
      if (to === href) throw new Error("navigation failed")
      return true
    })
    await clickSignIn()
    expect(await screen.findByRole("status")).toHaveTextContent("You’re signed in.")
    expect(screen.getByRole("link", { name: label })).toHaveAttribute("href", href)
    expect(screen.queryByRole("button", { name: "Sign in" })).toBeNull()
    expect(routerMock.replace).toHaveBeenLastCalledWith(href)
    expect(authMock.verifyMagicLink).toHaveBeenCalledTimes(1)
  })

  it("opens a fresh sign-in flow when another link arrives on the same page", async () => {
    routerMock.replace.mockResolvedValue(false)
    const view = await clickSignIn()
    await screen.findByRole("status")
    routerMock.query = {}
    view.rerender(<MagicLinkPage />)
    const nextToken = link({ email: "bob@example.com", user_id: 8 })
    routerMock.query = { token: nextToken }
    view.rerender(<MagicLinkPage />)
    expect(await screen.findByText(/^This link signs in to bob@example\.com\./)).toBeInTheDocument()
    expect(screen.queryByRole("status")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
    await waitFor(() => expect(authMock.verifyMagicLink).toHaveBeenLastCalledWith(nextToken, undefined))
  })

  it("stays on the replacement link when the previous sign-in finishes in the same render", async () => {
    let finishSignIn!: () => void
    authMock.verifyMagicLink.mockReturnValueOnce(new Promise((resolve) => {
      finishSignIn = () => resolve({ access_token: "a", token_type: "bearer" })
    }))
    const view = await clickSignIn()
    await waitFor(() => expect(authMock.verifyMagicLink).toHaveBeenCalledOnce())
    await act(async () => {
      routerMock.query = { token: link({ email: "bob@example.com", user_id: 8 }) }
      view.rerender(<MagicLinkPage />)
      finishSignIn()
    })
    expect(await screen.findByText(/^This link signs in to bob@example\.com\./)).toBeInTheDocument()
    expect(routerMock.replace).not.toHaveBeenCalledWith("/")
  })

  it.each([
    ["/", { email: "alice@example.com", user_id: 7 }, null],
    ["/settings/sessions", { email: "a@example.com", purpose: "account_unlock", restore_email: false }, "unlocked"]
  ])("lands on %s when an account change remounts the page during sign-in", async (href, claims, kind) => {
    routerMock.query = { token: link(claims) }
    let view!: ReturnType<typeof render>
    authMock.verifyMagicLink.mockImplementation(async () => {
      // Signing in to another account remounts the app before the request returns.
      routerMock.query = {}
      view.unmount()
      return { access_token: "a", token_type: "bearer" }
    })
    view = render(<MagicLinkPage />)
    fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith(href))
    expect(JSON.parse(sessionStorage.getItem("tldw:unlock-landing") ?? "null"))
      .toEqual(kind ? { kind, at: expect.any(Number) } : null)
  })

  it("does not overwrite a replacement link if the prior sign-in remounts the page", async () => {
    const firstToken = link({ email: "alice@example.com", user_id: 7 })
    const replacementToken = link({ email: "bob@example.com", user_id: 8 })
    routerMock.query = { token: firstToken }
    let resolveVerify!: (value: { access_token: string; token_type: string }) => void
    authMock.verifyMagicLink.mockImplementation(
      () => new Promise((resolve) => { resolveVerify = resolve })
    )
    const firstView = render(<MagicLinkPage />)
    fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
    await waitFor(() => expect(authMock.verifyMagicLink).toHaveBeenCalledOnce())
    firstView.unmount()

    // Remount with replacement link and simulate Next.js shallow replace clearing ?token= from the URL.
    routerMock.query = { token: replacementToken }
    const replacementView = render(<MagicLinkPage />)
    await screen.findByText(/bob@example\.com/)
    routerMock.query = {}

    await act(async () => {
      resolveVerify({ access_token: "a", token_type: "bearer" })
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(routerMock.replace).not.toHaveBeenCalledWith("/")
    replacementView.unmount()
  })

  it("does not hijack navigation if the user leaves the magic-link route before completion", async () => {
    routerMock.query = { token: link({ email: "alice@example.com", user_id: 7 }) }
    let view!: ReturnType<typeof render>
    authMock.verifyMagicLink.mockImplementation(async () => {
      routerMock.pathname = "/settings"
      routerMock.query = {}
      view.unmount()
      return { access_token: "a", token_type: "bearer" }
    })
    view = render(<MagicLinkPage />)
    fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
    await waitFor(() => expect(authMock.verifyMagicLink).toHaveBeenCalledOnce())
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)))
    expect(routerMock.replace).not.toHaveBeenCalledWith("/")
    routerMock.pathname = "/auth/magic-link"
  })

  it("keeps the session line when the access token has expired and the refresh token has not", async () => {
    // The usual state of a browser left alone for half an hour: the next request renews the access token.
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user",
      accessToken: link({ sub: "8", username: "bob", exp: 1 }),
      refreshToken: link({ sub: "8", exp: Math.floor(Date.now() / 1000) + 600 }) })
    authMock.getCurrentUser.mockResolvedValue({ id: 8, username: "bob", is_active: true })
    render(<MagicLinkPage />)
    expect(await screen.findByText(/This browser is signed in to bob\./)).toBeInTheDocument()
  })

  it.each([
    ["has no refresh token", undefined],
    ["has an expired refresh token", link({ sub: "8", exp: 2 })]
  ])("shows no session line when this browser's token has expired and it %s", async (_case, refreshToken) => {
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user",
      accessToken: link({ sub: "8", username: "bob", exp: 1 }), refreshToken })
    render(<MagicLinkPage />)
    await screen.findByRole("button", { name: "Sign in" })
    await waitFor(() => expect(clientMock.getConfig).toHaveBeenCalled())
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)))
    expect(screen.queryByText(/This browser is signed in to/)).toBeNull()
    expect(authMock.getCurrentUser).not.toHaveBeenCalled()
  })

  it("omits the session hint when the server has ended a locally unexpired session", async () => {
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user",
      accessToken: link({ sub: "7", username: "alice", exp: Math.floor(Date.now() / 1000) + 600 }) })
    authMock.getCurrentUser.mockRejectedValue(refusal(401, "The session has ended"))
    await act(async () => {
      render(<MagicLinkPage />)
    })
    await act(() => vi.dynamicImportSettled())
    expect(screen.queryByText("This browser is already signed in to this account.")).toBeNull()
    expect(authMock.getCurrentUser).toHaveBeenCalledOnce()
    expect(screen.getByRole("button", { name: "Sign in" })).toBeEnabled()
  })

  it("asks for the link again when the page has no token", async () => {
    routerMock.query = {}
    render(<MagicLinkPage />)
    expect(await screen.findByText(/Open the link in the email again/)).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Sign in" })).toBeNull()
  })
})
