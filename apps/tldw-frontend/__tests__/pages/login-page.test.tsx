// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { PendingMfaLogin } from "@/services/tldw/TldwAuth"

const routerMock = vi.hoisted(() => ({ push: vi.fn(), query: {} as Record<string, unknown> }))
vi.mock("next/router", () => ({ useRouter: () => routerMock }))
vi.mock("next/dynamic", () => ({
  default: () => () => <div data-testid="hosted-settings" />
}))

const deploymentMock = vi.hoisted(() => ({ hosted: false }))
vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => deploymentMock.hosted
}))

const clientMock = vi.hoisted(() => ({ getConfig: vi.fn(), getFirstRunMetadata: vi.fn(), updateConfig: vi.fn() }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: clientMock }))

const authMock = vi.hoisted(() => ({ login: vi.fn(), requestMagicLink: vi.fn(), requestPasswordReset: vi.fn() }))
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: authMock }))

vi.mock("@/services/auth-errors", async (orig) => ({
  ...(await orig<typeof import("@/services/auth-errors")>()),
  mapMultiUserLoginErrorMessage: () => "Login failed. Check your credentials."
}))

vi.mock("@web/components/navigation/RouteRedirect", () => ({
  RouteRedirect: ({ title }: { title: string }) => (
    <div data-testid="route-redirect">{title}</div>
  )
}))

import LoginPage from "../../pages/login"

async function openChallenge(verify: PendingMfaLogin["verify"]) {
  authMock.login.mockResolvedValueOnce({ mfa_required: true, verify })
  const view = render(<LoginPage key="first" />)
  fireEvent.change(await screen.findByLabelText("Username"), { target: { value: "enrolled" } })
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: "fixture-password" } })
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
  const code = await screen.findByLabelText("Authenticator or backup code")
  return { code, view }
}

describe("LoginPage (#2919)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    routerMock.query = {}
    localStorage.clear()
    deploymentMock.hosted = false
    clientMock.getFirstRunMetadata.mockReset().mockRejectedValue(new Error("Discovery unavailable"))
    clientMock.getConfig.mockResolvedValue({
      serverUrl: "http://127.0.0.1:8001",
      authMode: "multi-user"
    })
    authMock.login.mockResolvedValue(undefined)
  })

  it("renders a focused sign-in screen for configured multi-user servers", async () => {
    render(<LoginPage />)

    expect(
      await screen.findByRole("heading", { name: "Sign in to tldw" })
    ).toBeInTheDocument()
    expect(screen.getByText("http://127.0.0.1:8001", { exact: false })).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Change server" })).toHaveAttribute(
      "href",
      "/settings/tldw"
    )
  })

  it("signs in and navigates home", async () => {
    render(<LoginPage />)
    await screen.findByRole("heading", { name: "Sign in to tldw" })

    fireEvent.change(screen.getByLabelText("Username"), {
      target: { value: "audit-admin" }
    })
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "secret" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))

    await waitFor(() => {
      expect(authMock.login).toHaveBeenCalledWith({
        username: "audit-admin",
        password: "secret"
      })
    })
    await waitFor(() => {
      expect(routerMock.push).toHaveBeenCalledWith("/")
    })
  })

  it("shows a friendly error on failed login and stays put", async () => {
    authMock.login.mockRejectedValue(new Error("401"))
    render(<LoginPage />)
    await screen.findByRole("heading", { name: "Sign in to tldw" })

    fireEvent.change(screen.getByLabelText("Username"), {
      target: { value: "audit-admin" }
    })
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "wrong" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Login failed. Check your credentials."
    )
    expect(routerMock.push).not.toHaveBeenCalled()
  })

  it("waits for the second factor, accepts a retry and navigates home once", async () => {
    const verify = vi.fn().mockRejectedValueOnce(Object.assign(new Error("Invalid MFA token"), { status: 401 })).mockResolvedValueOnce(undefined)
    const { code } = await openChallenge(verify)
    expect(routerMock.push).not.toHaveBeenCalled()
    fireEvent.change(code, { target: { value: "incorrect" } })
    fireEvent.click(screen.getByRole("button", { name: "Verify code" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Incorrect code")
    expect(routerMock.push).not.toHaveBeenCalled()
    fireEvent.change(code, { target: { value: "fixture-backup" } })
    fireEvent.keyDown(code, { key: "Enter", code: "Enter" })
    await waitFor(() => expect(routerMock.push).toHaveBeenCalledWith("/"))
    expect(routerMock.push).toHaveBeenCalledTimes(1)
    expect(authMock.login).toHaveBeenCalledTimes(1)
  })

  it("returns to password sign-in when a pending second factor is cancelled", async () => {
    const verify = vi.fn()
    await openChallenge(verify)
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByLabelText("Authenticator or backup code")).toBeNull())
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeEnabled()
    expect(verify).not.toHaveBeenCalled()
    expect(routerMock.push).not.toHaveBeenCalled()
  })

  it("dismisses an outstanding prompt when the account changes", async () => {
    const verify = vi.fn()
    await openChallenge(verify)
    fireEvent(window, new CustomEvent("tldw:auth-principal-changed"))
    await waitFor(() => expect(screen.queryByLabelText("Authenticator or backup code")).toBeNull())
    expect(verify).not.toHaveBeenCalled()
    expect(routerMock.push).not.toHaveBeenCalled()
  })

  it.each([false, true])("keeps the verified navigation through a form remount only after its session was saved (%s)", async saved => {
    let release!: () => void
    let signal: AbortSignal | undefined
    const held = new Promise<void>(resolve => { release = resolve })
    const verify = vi.fn(async (_code: string, lifetime: AbortSignal, onSessionSaved?: () => void) => {
      signal = lifetime
      if (saved) onSessionSaved?.()
      await held
      if (lifetime.aborted) throw new Error("Cancelled")
    })
    const { code, view } = await openChallenge(verify)
    fireEvent.change(code, { target: { value: "fixture-code" } })
    fireEvent.click(screen.getByRole("button", { name: "Verify code" }))
    await waitFor(() => expect(verify).toHaveBeenCalledOnce())
    view.rerender(<LoginPage key="replacement" />)
    expect(signal?.aborted).toBe(!saved)
    await act(async () => { release(); await held })
    if (saved) await waitFor(() => expect(routerMock.push).toHaveBeenCalledWith("/"))
    else expect(routerMock.push).not.toHaveBeenCalled()
  })

  it("cancels while verification is pending and stays on sign-in when its reply arrives", async () => {
    let release!: () => void
    const held = new Promise<void>(resolve => { release = resolve })
    const verify = vi.fn((_code: string, _signal: AbortSignal) => held)
    const { code } = await openChallenge(verify)
    fireEvent.change(code, { target: { value: "fixture-code" } })
    fireEvent.click(screen.getByRole("button", { name: "Verify code" }))
    await waitFor(() => expect(verify).toHaveBeenCalledOnce())
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByLabelText("Authenticator or backup code")).toBeNull())
    expect(verify.mock.calls[0][1].aborted).toBe(true)
    await act(async () => { release(); await held })
    expect(routerMock.push).not.toHaveBeenCalled()
  })

  it("says the server did not answer when the code check times out", async () => {
    const { code } = await openChallenge(vi.fn().mockRejectedValue(Object.assign(new Error("Request timed out. (POST /api/v1/auth/mfa/login)"), { status: 0, code: "REQUEST_TIMEOUT" })))
    fireEvent.change(code, { target: { value: "fixture-code" } })
    fireEvent.click(screen.getByRole("button", { name: "Verify code" }))
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("The server did not answer in time. Cancel and sign in again.")
    expect(alert).not.toHaveTextContent("Could not verify the code")
  })

  it("redirects to settings when no multi-user server is configured", async () => {
    clientMock.getConfig.mockResolvedValue({
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user"
    })

    render(<LoginPage />)

    expect(await screen.findByTestId("route-redirect")).toHaveTextContent(
      "Connect a server first"
    )
  })

  it("discovers a fresh multi-user server before rendering sign-in", async () => {
    clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8001", authMode: "single-user" })
    clientMock.getFirstRunMetadata.mockResolvedValue({ auth_mode: "multi_user" })
    render(<LoginPage />)
    expect(await screen.findByRole("heading", { name: "Sign in to tldw" })).toBeInTheDocument()
    expect(clientMock.updateConfig).toHaveBeenCalledWith({ authMode: "multi-user" })
  })

  it("explains a sign-out caused by a newer sign-in", async () => {
    localStorage.setItem("tldw:session-replaced", "1")
    render(<LoginPage />)
    expect(
      await screen.findByText(
        "You were signed out because your account was signed in on another device."
      )
    ).toBeInTheDocument()
  })

  it("shows no sign-out notice by default", async () => {
    render(<LoginPage />)
    await screen.findByRole("heading", { name: "Sign in to tldw" })
    expect(screen.queryByText(/signed in on another device/)).toBeNull()
  })

  const lockedError = () =>
    Object.assign(new Error("Locked (POST /api/v1/auth/login)"), {
      status: 423,
      details: { detail: { code: "account_locked", message: "m" } }
    })
  const lockedSignIn = async (name: string) => {
    authMock.login.mockRejectedValue(lockedError())
    render(<LoginPage />)
    await screen.findByRole("heading", { name: "Sign in to tldw" })
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: name } })
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "secret" } })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
    await screen.findByRole("alert")
  }

  it("shows the locked panel with the typed email and sends a new link", async () => {
    authMock.requestMagicLink.mockResolvedValue(
      "If the account exists, a sign-in link has been sent"
    )
    await lockedSignIn("alice@example.com")
    expect(screen.getByRole("alert")).toHaveTextContent("This account was locked and this browser was signed out.")
    expect(screen.getByLabelText("Email address of the account")).toHaveValue(
      "alice@example.com"
    )
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    expect(
      await screen.findByText("If the account exists, a sign-in link has been sent")
    ).toBeInTheDocument()
    expect(authMock.requestMagicLink).toHaveBeenCalledWith("alice@example.com")
  })

  it("asks for the address when the typed username is not an email", async () => {
    await lockedSignIn("alice")
    const input = screen.getByLabelText("Email address of the account")
    expect(input).toHaveValue("")
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    expect(
      await screen.findByText("Enter the email address of the account.")
    ).toBeInTheDocument()
    expect(input).toHaveAttribute("aria-invalid", "true")
    expect(authMock.requestMagicLink).not.toHaveBeenCalled()
  })

  it("shows the stored locked notice before any sign-in", async () => {
    localStorage.setItem("tldw:account-locked", "locked")
    render(<LoginPage />)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      'This account was locked and this browser was signed out. If it is still locked, open the link in the "Your account was locked" email, or send a new one below. If you have already unlocked it, sign in.'
    )
  })

  it("says when the unlock email could not be sent", async () => {
    localStorage.setItem("tldw:account-locked", "mail-failed")
    render(<LoginPage />)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      'This account was locked and this browser was signed out, but the unlock email could not be sent. If it is still locked, use "Send me a new link" below to get one. If you have already unlocked it, sign in.'
    )
  })

  it("sends one request when Send me a new link is clicked twice", async () => {
    authMock.requestMagicLink.mockReturnValue(new Promise(() => {}))
    await lockedSignIn("alice@example.com")
    const button = screen.getByRole("button", { name: "Send me a new link" })
    fireEvent.click(button)
    fireEvent.click(button)
    await waitFor(() => expect(authMock.requestMagicLink).toHaveBeenCalledTimes(1))
  })

  it("says the server is unreachable when the new-link request fails to connect", async () => {
    authMock.requestMagicLink.mockRejectedValue(new Error("Failed to fetch"))
    await lockedSignIn("alice@example.com")
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    expect(
      await screen.findByText("Could not reach the server. Check your connection and try again.")
    ).toBeInTheDocument()
  })

  it("asks for a valid address when the server answers 422", async () => {
    authMock.requestMagicLink.mockRejectedValue(
      Object.assign(new Error("Unprocessable (POST /x)"), { status: 422 })
    )
    await lockedSignIn("alice@example.com")
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    expect(await screen.findByText("Enter a valid email address.")).toBeInTheDocument()
  })

  it.each([
    [Object.assign(new Error("tldw server not configured"), { status: 400 }),
      "This browser is not connected to a tldw server yet. Connect it in Settings, then try again."],
    [Object.assign(new Error("Bad Request (POST /x)"), { status: 400,
      details: { detail: "Magic link sign-in is only available in multi-user mode" } }),
    "This server does not use emailed links. Sign in with your API key in Settings."],
    [Object.assign(new Error("Bad Request (POST /x)"), { status: 400, details: { detail: "Something else" } }),
      "Could not send the link. Check the address and try again."]
  ])("words a 400 from the new-link request by its cause (%#)", async (error, text) => {
    authMock.requestMagicLink.mockRejectedValue(error)
    await lockedSignIn("alice@example.com")
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    expect(await screen.findByText(text)).toBeInTheDocument()
  })

  it("fills the shown locked panel with the address typed at a later refused sign-in", async () => {
    localStorage.setItem("tldw:account-locked", "locked")
    await lockedSignIn("alice@example.com")
    await waitFor(() => expect(authMock.login).toHaveBeenCalled())
    expect(screen.getByLabelText("Email address of the account")).toHaveValue("alice@example.com")
  })

  it("keeps an address typed into the locked panel itself", async () => {
    localStorage.setItem("tldw:account-locked", "locked")
    authMock.login.mockRejectedValue(lockedError())
    render(<LoginPage />)
    const field = await screen.findByLabelText("Email address of the account")
    fireEvent.change(field, { target: { value: "owner@example.com" } })
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "alice@example.com" } })
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "secret" } })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
    await waitFor(() => expect(authMock.login).toHaveBeenCalled())
    expect(field).toHaveValue("owner@example.com")
  })

  it("Forgot password? mails a reset link and shows the server's answer", async () => {
    authMock.requestPasswordReset.mockResolvedValue("If the email exists, a reset link has been sent")
    render(<LoginPage />)
    fireEvent.click(await screen.findByRole("button", { name: "Forgot password?" }))
    fireEvent.change(screen.getByLabelText("Your email address"), { target: { value: "alice@example.com" } })
    fireEvent.click(screen.getByRole("button", { name: "Email me a reset link" }))
    expect(await screen.findByText("If the email exists, a reset link has been sent")).toBeInTheDocument()
    expect(authMock.requestPasswordReset).toHaveBeenCalledWith("alice@example.com")
  })

  it("shows the success line after a password reset", async () => {
    routerMock.query = { password_reset: "done" }
    render(<LoginPage />)
    expect(await screen.findByRole("status")).toHaveTextContent("Your password was changed.")
  })

  it("posts its form", async () => {
    render(<LoginPage />)
    expect((await screen.findByLabelText("Password")).closest("form")).toHaveAttribute("method", "post")
  })
})
