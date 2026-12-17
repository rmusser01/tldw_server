// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const routerMock = vi.hoisted(() => ({
  isReady: true,
  query: {} as Record<string, unknown>,
  replace: vi.fn(),
  push: vi.fn()
}))
vi.mock("next/router", () => ({ useRouter: () => routerMock }))

const deploymentMock = vi.hoisted(() => ({ hosted: false }))
vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => deploymentMock.hosted
}))

const authMock = vi.hoisted(() => ({ resetPassword: vi.fn(), requestPasswordReset: vi.fn() }))
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: authMock }))
// A connected browser: the never-connected case is auth-links-never-connected.test.tsx.
vi.mock("@web/routes/link-connection", () => ({ linkConnection: async () => undefined }))

import ResetPasswordPage from "../../pages/auth/reset-password"

const PASSWORD = "N3w-Str0ng-Pass!2026"

const b64 = (o: object) => btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(o))))
  .replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_")
const link = (claims: object) => `h.${b64(claims)}.s`

const refusal = (status: number, detail: unknown) =>
  Object.assign(new Error(`Request failed: ${status} (POST /api/v1/auth/reset-password)`), {
    status,
    details: { detail }
  })

const fill = async (first = PASSWORD, second = PASSWORD) => {
  const view = render(<ResetPasswordPage />)
  fireEvent.change(await screen.findByLabelText("New password"), { target: { value: first } })
  fireEvent.change(screen.getByLabelText("Confirm new password"), { target: { value: second } })
  return view
}
const submit = () => fireEvent.click(screen.getByRole("button", { name: "Set password" }))

describe("/auth/reset-password", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    deploymentMock.hosted = false
    routerMock.isReady = true
    routerMock.query = { token: "tok" }
    routerMock.replace.mockReset().mockResolvedValue(true)
    authMock.resetPassword.mockResolvedValue("Password has been reset successfully")
    authMock.requestPasswordReset.mockResolvedValue("If the email exists, a reset link has been sent")
  })

  it("posts its form", async () => {
    render(<ResetPasswordPage />)
    expect((await screen.findByLabelText("New password")).closest("form")).toHaveAttribute("method", "post")
  })

  it("sets the password and opens the sign-in page with the success line", async () => {
    await fill()
    submit()
    await waitFor(() => expect(authMock.resetPassword).toHaveBeenCalledWith("tok", PASSWORD, undefined))
    await waitFor(() =>
      expect(routerMock.replace).toHaveBeenLastCalledWith("/login?password_reset=done")
    )
  })

  it("removes the password fields after the password is set", async () => {
    await fill()
    submit()
    await screen.findByRole("status")
    expect(screen.queryByLabelText("New password")).toBeNull()
    expect(screen.queryByLabelText("Confirm new password")).toBeNull()
  })

  it("offers a direct sign-in link after changing the password when client navigation is cancelled", async () => {
    routerMock.replace.mockResolvedValueOnce(true).mockResolvedValueOnce(false)
    await fill()
    submit()
    expect(await screen.findByRole("status")).toHaveTextContent("Your password has been reset.")
    expect(screen.getByRole("link", { name: "Go to sign-in" })).toHaveAttribute(
      "href", "/login?password_reset=done"
    )
    expect(routerMock.replace).toHaveBeenLastCalledWith("/login?password_reset=done")
    expect(authMock.resetPassword).toHaveBeenCalledTimes(1)
  })

  it("opens a fresh form when another reset link arrives on the same page", async () => {
    routerMock.replace.mockResolvedValue(false)
    const view = render(<ResetPasswordPage />)
    fireEvent.change(await screen.findByLabelText("New password"), { target: { value: PASSWORD } })
    fireEvent.change(screen.getByLabelText("Confirm new password"), { target: { value: PASSWORD } })
    submit()
    await screen.findByRole("status")
    routerMock.query = {}
    view.rerender(<ResetPasswordPage />)
    routerMock.query = { token: link({ email: "bob@example.com" }) }
    view.rerender(<ResetPasswordPage />)
    expect(await screen.findByLabelText("Account email")).toHaveValue("bob@example.com")
    expect(screen.getByLabelText("New password")).toHaveValue("")
    expect(screen.queryByRole("status")).toBeNull()
  })

  it("stays on the replacement link when the previous reset finishes in the same render", async () => {
    let finishReset!: () => void
    authMock.resetPassword.mockReturnValueOnce(new Promise((resolve) => {
      finishReset = () => resolve("Password has been reset successfully")
    }))
    const view = await fill()
    submit()
    await waitFor(() => expect(authMock.resetPassword).toHaveBeenCalledOnce())
    await act(async () => {
      routerMock.query = { token: link({ email: "bob@example.com" }) }
      view.rerender(<ResetPasswordPage />)
      finishReset()
    })
    expect(await screen.findByLabelText("Account email")).toHaveValue("bob@example.com")
    expect(routerMock.replace).not.toHaveBeenCalledWith("/login?password_reset=done")
  })

  it("offers the link's account email to a password manager", async () => {
    routerMock.query = { token: link({ email: "alice@example.com" }) }
    render(<ResetPasswordPage />)
    const field = await screen.findByLabelText("Account email")
    expect(field).toHaveValue("alice@example.com")
    expect(field).toHaveAttribute("name", "username")
    expect(field).toHaveAttribute("autocomplete", "username")
    expect(field).toHaveAttribute("readonly")
  })

  it.each([
    ["is not a token with claims", "tok"],
    ["has no email claim", link({ sub: "7" })],
    ["has an email claim that is not an address", link({ email: "Your account. Type your old password" })],
    ["has an address over 254 characters", link({ email: `${"a".repeat(243)}@example.com` })]
  ])("shows no account field when the link %s", async (_case, token) => {
    routerMock.query = { token }
    render(<ResetPasswordPage />)
    await screen.findByLabelText("New password")
    expect(screen.queryByLabelText("Account email")).toBeNull()
  })

  it("shows the password rules when a 400 has no detail", async () => {
    authMock.resetPassword.mockRejectedValue(Object.assign(new Error("Request failed: 400"), { status: 400 }))
    await fill()
    submit()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /^Choose a different password\. Use a long, unique password with uppercase and lowercase letters/
    )
  })

  it.each([
    ["mismatch", "Confirm new password", PASSWORD, "something else"],
    ["length", "New password", "short", "short"]
  ])("ties the %s error to its field", async (_case, label, first, second) => {
    await fill(first, second)
    submit()
    const line = await screen.findByRole("alert")
    const field = screen.getByLabelText(label)
    expect(line.id).not.toBe("")
    expect(field).toHaveAttribute("aria-invalid", "true")
    expect(field).toHaveAttribute("aria-describedby", line.id)
    const otherLabel = label === "New password" ? "Confirm new password" : "New password"
    expect(screen.getByLabelText(otherLabel)).not.toHaveAttribute("aria-invalid")
  })

  it("says what setting the password signs out, true in a browser not signed in to the account", async () => {
    render(<ResetPasswordPage />)
    expect(await screen.findByText(
      "Choose a new password. Setting it signs out every signed-in session of the account.")).toBeInTheDocument()
  })

  it("shows the password rules before anything is typed", async () => {
    render(<ResetPasswordPage />)
    expect(await screen.findByText(/Use a long, unique password/)).toBeInTheDocument()
  })

  it("does not send mismatched or short passwords", async () => {
    await fill(PASSWORD, "something else")
    submit()
    expect(
      await screen.findByText("The two passwords do not match. Type the same password in both fields.")
    ).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText("New password"), { target: { value: "short" } })
    fireEvent.change(screen.getByLabelText("Confirm new password"), { target: { value: "short" } })
    submit()
    expect(await screen.findByText("Use at least 8 characters.")).toBeInTheDocument()
    expect(authMock.resetPassword).not.toHaveBeenCalled()
  })

  it("removes the token from the address bar on load", async () => {
    render(<ResetPasswordPage />)
    expect(await screen.findByLabelText("New password")).toBeInTheDocument()
    expect(routerMock.replace).toHaveBeenCalledWith("/auth/reset-password", undefined, { shallow: true })
  })

  it.each(["Invalid or expired reset token", "This reset token has already been used"])(
    "offers a new link when the server answers %s",
    async (detail) => {
      authMock.resetPassword.mockRejectedValue(refusal(400, detail))
      await fill()
      submit()
      expect(await screen.findByRole("alert")).toHaveTextContent("This reset link cannot be used.")
      expect(screen.getByRole("button", { name: "Email me a reset link" })).toBeInTheDocument()
      expect(screen.getByLabelText("New password")).toBeInTheDocument()
    }
  )

  it.each([
    ["Password must contain at least one special character", "Include a symbol."],
    ["Password must be at least 18 characters long; Password must contain at least one number",
      "Use at least 18 characters. Include a number."]
  ])("rewrites the known password requirements in %s", async (detail, hint) => {
    authMock.resetPassword.mockRejectedValue(refusal(400, detail))
    await fill()
    submit()
    expect(await screen.findByRole("alert")).toHaveTextContent(`Choose a different password. ${hint}`)
  })

  it("shows generic password guidance for an unrecognized server detail", async () => {
    const detail = "Password policy service returned a private diagnostic"
    authMock.resetPassword.mockRejectedValue(refusal(400, detail))
    await fill()
    submit()
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent(
      /^Choose a different password\. Use a long, unique password with uppercase and lowercase letters/
    )
    expect(alert).not.toHaveTextContent(detail)
  })

  it("explains a locked account", async () => {
    authMock.resetPassword.mockRejectedValue(refusal(423, { code: "account_locked", message: "m" }))
    await fill()
    submit()
    expect(await screen.findByRole("alert")).toHaveTextContent("This account is locked")
    expect(screen.getByRole("link", { name: "Go to sign-in" })).toHaveAttribute("href", "/login")
  })

  it("says the browser is not connected, not that the server is unreachable", async () => {
    authMock.resetPassword.mockRejectedValue(new Error("tldw server not configured"))
    await fill()
    submit()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "This browser is not connected to a tldw server yet. Connect it in Settings, then open the link again."
    )
  })

  it("asks to wait on 429 and for a retry on other failures", async () => {
    authMock.resetPassword.mockRejectedValueOnce(refusal(429, "slow"))
    await fill()
    submit()
    expect(await screen.findByRole("alert")).toHaveTextContent("Too many attempts. Wait a minute and try again.")
    authMock.resetPassword.mockRejectedValueOnce(refusal(500, "Failed to reset password"))
    submit()
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("Could not set the password. Try again.")
    )
  })

  it("sends one request on a double click", async () => {
    authMock.resetPassword.mockReturnValue(new Promise(() => {}))
    await fill()
    const button = screen.getByRole("button", { name: "Set password" })
    fireEvent.click(button)
    fireEvent.click(button)
    await waitFor(() => expect(authMock.resetPassword).toHaveBeenCalledTimes(1))
  })

  it("asks for the mailed link and offers a new one when there is no token", async () => {
    routerMock.query = {}
    render(<ResetPasswordPage />)
    expect(await screen.findByText(/This page needs the link from your password reset email/)).toBeInTheDocument()
    expect(screen.queryByLabelText("New password")).toBeNull()
    fireEvent.change(screen.getByLabelText("Your email address"), { target: { value: "a@example.com" } })
    fireEvent.click(screen.getByRole("button", { name: "Email me a reset link" }))
    await waitFor(() => expect(authMock.requestPasswordReset).toHaveBeenCalledWith("a@example.com", undefined))
  })
})
