// @vitest-environment jsdom
// The real TldwAuth and tldwClient use browser storage with a stubbed network.
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const routerMock = vi.hoisted(() => ({
  isReady: true,
  query: {} as Record<string, unknown>,
  replace: vi.fn(),
  push: vi.fn()
}))
vi.mock("next/router", () => ({ useRouter: () => routerMock }))

const network = vi.hoisted(() => ({ bgRequest: vi.fn() }))
vi.mock("@/services/background-proxy", async (original) => ({
  ...(await original<typeof import("@/services/background-proxy")>()),
  bgRequest: network.bgRequest
}))

import { createSafeStorage } from "@/utils/safe-storage"
import MagicLinkPage from "../../pages/auth/magic-link"
import ResetPasswordPage from "../../pages/auth/reset-password"

const b64 = (o: object) => btoa(JSON.stringify(o)).replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_")
const jwt = (claims: object) => `h.${b64(claims)}.s`

const BUILD_TIME_URL = "http://127.0.0.1:8000"
const ACCESS = jwt({ sub: "7", username: "alice" })
const storage = createSafeStorage()
const ORIGINAL_MODE = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE

// What the start-up seeding writes in the default mode: a URL hint, no connection.
const seedUrlHint = (url: string) => storage.set("tldwServerUrl", url)
const storedConfig = () => storage.get<Record<string, unknown>>("tldwConfig")
const requestPaths = () => network.bgRequest.mock.calls.map(([request]) => request.path)

const pressSignIn = async () => {
  render(<MagicLinkPage />)
  fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
}

describe("mailed links and browser connection state", () => {
  beforeEach(async () => {
    vi.clearAllMocks()
    // A fresh tldwClient each time: it caches the config it last read.
    vi.resetModules()
    localStorage.clear()
    sessionStorage.clear()
    delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    routerMock.replace.mockResolvedValue(true)
    routerMock.query = { token: jwt({ email: "alice@example.com", user_id: 7 }) }
    network.bgRequest.mockImplementation(async ({ path }: { path: string }) =>
      path.endsWith("/magic-link/verify")
        ? { access_token: ACCESS, refresh_token: "refresh-1", token_type: "bearer" }
        : { message: "If the account exists, a sign-in link has been sent" })
    // Finish loading the real auth client before starting the DOM assertion timer.
    await import("@/services/tldw/TldwAuth")
  })

  afterEach(() => {
    if (ORIGINAL_MODE === undefined) delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    else process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = ORIGINAL_MODE
  })

  it("signs in to the build-time server and stores the connected multi-user config", async () => {
    await seedUrlHint(BUILD_TIME_URL)
    await pressSignIn()
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/"))
    expect(requestPaths()).toEqual([`${BUILD_TIME_URL}/api/v1/auth/magic-link/verify`])
    expect(await storedConfig()).toMatchObject({
      serverUrl: BUILD_TIME_URL,
      authMode: "multi-user",
      accessToken: ACCESS,
      refreshToken: "refresh-1"
    })
  })

  it("lands on Active sessions with the unlock notice after an unlock link", async () => {
    await seedUrlHint(BUILD_TIME_URL)
    routerMock.query = { token: jwt({ email: "alice@example.com", user_id: 7, purpose: "account_unlock" }) }
    await pressSignIn()
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/settings/sessions"))
    expect(JSON.parse(sessionStorage.getItem("tldw:unlock-landing")!)).toMatchObject({ kind: "unlocked" })
    expect(await storedConfig()).toMatchObject({ authMode: "multi-user", accessToken: ACCESS })
  })

  it.each(["multi-user", "single-user"])(
    "finishes the previous sign-in before opening a replacement link on a configured %s browser",
    async (authMode) => {
      await storage.set("tldwConfig", { serverUrl: BUILD_TIME_URL, authMode })
      const firstLink = jwt({ email: "alice@example.com", user_id: 7, purpose: "account_unlock" })
      const secondLink = jwt({ email: "bob@example.com", user_id: 8 })
      const secondAccess = jwt({ sub: "8", username: "bob" })
      routerMock.query = { token: firstLink }
      let finishFirst!: () => void
      const firstReply = new Promise((resolve) => {
        finishFirst = () => resolve({ access_token: ACCESS, token_type: "bearer" })
      })
      network.bgRequest.mockImplementation(async ({ path, body }) => {
        if (path.endsWith("/magic-link/verify")) {
          return body.token === firstLink
            ? firstReply
            : { access_token: secondAccess, token_type: "bearer" }
        }
        return { id: 7, username: "alice", is_active: true }
      })
      const submittedLinks = () => network.bgRequest.mock.calls
        .map(([request]) => request)
        .filter((request) => request.path.endsWith("/magic-link/verify"))
        .map((request) => request.body.token)
      const view = render(<MagicLinkPage />)
      fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
      await waitFor(() => expect(submittedLinks()).toEqual([firstLink]))
      routerMock.query = { token: secondLink }
      try {
        view.rerender(<MagicLinkPage />)
        expect(screen.queryByRole("status")).toHaveTextContent("Finishing the previous sign-in")
        expect(screen.queryByRole("button", { name: "Sign in" })).toBeNull()
      } finally {
        await act(async () => finishFirst())
        await waitFor(async () => expect(await storedConfig()).toMatchObject({ accessToken: ACCESS }))
      }
      expect(await screen.findByText(/^This link signs in to bob@example\.com\./)).toBeInTheDocument()
      expect(routerMock.replace).not.toHaveBeenCalledWith("/settings/sessions")
      expect(sessionStorage.getItem("tldw:unlock-landing")).toBeNull()
      fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
      await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/"))
      expect(submittedLinks()).toEqual([firstLink, secondLink])
      expect(await storedConfig()).toMatchObject({ authMode: "multi-user", accessToken: secondAccess })
    }
  )

  it("signs in through the app's own origin in quickstart mode", async () => {
    process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "quickstart"
    await pressSignIn()
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/"))
    expect(requestPaths()).toEqual([`${window.location.origin}/api/v1/auth/magic-link/verify`])
    expect(await storedConfig()).toMatchObject({
      serverUrl: window.location.origin,
      authMode: "multi-user",
      accessToken: ACCESS
    })
  })

  it("sends the new-link form's request to the build-time server", async () => {
    await seedUrlHint(BUILD_TIME_URL)
    routerMock.query = {}
    render(<MagicLinkPage />)
    fireEvent.change(await screen.findByLabelText("Your email address"), { target: { value: "alice@example.com" } })
    fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
    expect(await screen.findByText("If the account exists, a sign-in link has been sent")).toBeInTheDocument()
    expect(requestPaths()).toEqual([`${BUILD_TIME_URL}/api/v1/auth/magic-link/request`])
  })

  it("sets a password and leaves the browser connected, so /login can show the change", async () => {
    await seedUrlHint(BUILD_TIME_URL)
    routerMock.query = { token: "reset-token" }
    network.bgRequest.mockResolvedValue({ message: "Password has been reset successfully" })
    render(<ResetPasswordPage />)
    fireEvent.change(await screen.findByLabelText("New password"), { target: { value: "N3w-Str0ng-Pass!2026" } })
    fireEvent.change(screen.getByLabelText("Confirm new password"), { target: { value: "N3w-Str0ng-Pass!2026" } })
    fireEvent.click(screen.getByRole("button", { name: "Set password" }))
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/login?password_reset=done"))
    expect(requestPaths()).toEqual([`${BUILD_TIME_URL}/api/v1/auth/reset-password`])
    expect(await storedConfig()).toMatchObject({ serverUrl: BUILD_TIME_URL, authMode: "multi-user" })
  })

  it("finishes a password reset before opening a replacement link for the same account", async () => {
    await storage.set("tldwConfig", { serverUrl: BUILD_TIME_URL, authMode: "multi-user" })
    const firstLink = jwt({ email: "alice@example.com", link: 1 })
    const secondLink = jwt({ email: "alice@example.com", link: 2 })
    routerMock.query = { token: firstLink }
    let finishFirst!: () => void
    const firstReply = new Promise<void>((resolve) => { finishFirst = resolve })
    const appliedLinks: string[] = []
    network.bgRequest.mockImplementation(async ({ body }) => {
      if (body.token === firstLink) await firstReply
      appliedLinks.push(body.token)
      return { message: "Password has been reset successfully" }
    })
    const enterPassword = async (password: string) => {
      fireEvent.change(await screen.findByLabelText("New password"), { target: { value: password } })
      fireEvent.change(screen.getByLabelText("Confirm new password"), { target: { value: password } })
      fireEvent.click(screen.getByRole("button", { name: "Set password" }))
    }
    const view = render(<ResetPasswordPage />)
    await enterPassword("N3w-Str0ng-Pass!2026")
    await waitFor(() => expect(network.bgRequest).toHaveBeenCalledTimes(1))
    routerMock.query = { token: secondLink }
    try {
      view.rerender(<ResetPasswordPage />)
      expect(screen.queryByRole("status")).toHaveTextContent("Finishing the previous password reset")
      expect(screen.queryByLabelText("New password")).toBeNull()
    } finally {
      await act(async () => finishFirst())
    }
    expect(appliedLinks).toEqual([firstLink])
    expect(routerMock.replace).not.toHaveBeenCalledWith("/login?password_reset=done")
    await enterPassword("N3w-Str0ng-Pass!2027")
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/login?password_reset=done"))
    expect(appliedLinks).toEqual([firstLink, secondLink])
  })

  it("sends the reset page's new-link form to the build-time server", async () => {
    await seedUrlHint(BUILD_TIME_URL)
    routerMock.query = {}
    network.bgRequest.mockResolvedValue({ message: "If the email exists, a reset link has been sent" })
    render(<ResetPasswordPage />)
    fireEvent.change(await screen.findByLabelText("Your email address"), { target: { value: "alice@example.com" } })
    fireEvent.click(screen.getByRole("button", { name: "Email me a reset link" }))
    expect(await screen.findByText("If the email exists, a reset link has been sent")).toBeInTheDocument()
    expect(requestPaths()).toEqual([`${BUILD_TIME_URL}/api/v1/auth/forgot-password`])
  })

  it("says the browser is not connected and sends nothing when no address resolves", async () => {
    await pressSignIn()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "This browser is not connected to a tldw server yet. Connect it in Settings, then open the link again.")
    expect(network.bgRequest).not.toHaveBeenCalled()
    expect(await storedConfig()).toBeUndefined()
  })

  const ELSEWHERE = "https://elsewhere.example"
  const openLinkNamingElsewhere = () => {
    routerMock.query = {
      token: jwt({ email: "alice@example.com", user_id: 7, iss: ELSEWHERE, server_url: ELSEWHERE }),
      server: ELSEWHERE,
      serverUrl: ELSEWHERE,
      tldwServerUrl: ELSEWHERE
    }
  }
  const storedText = () =>
    Array.from({ length: localStorage.length }, (_, i) => localStorage.getItem(localStorage.key(i)!)).join("\n")

  it("does not take a server address from the query string or the link", async () => {
    openLinkNamingElsewhere()
    await pressSignIn()
    expect(await screen.findByRole("alert")).toHaveTextContent("This browser is not connected")
    expect(network.bgRequest).not.toHaveBeenCalled()
    expect(storedText()).not.toContain(ELSEWHERE)
  })

  it("uses only the deployment's address when the query string and the link name another", async () => {
    await seedUrlHint(BUILD_TIME_URL)
    openLinkNamingElsewhere()
    await pressSignIn()
    await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/"))
    expect(requestPaths()).toEqual([`${BUILD_TIME_URL}/api/v1/auth/magic-link/verify`])
    expect(storedText()).not.toContain(ELSEWHERE)
  })
})
