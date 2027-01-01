import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { TldwAuthService } from "@/services/tldw/TldwAuth"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import { clearRuntimeAuthOverride, getRuntimeSingleUserApiKeyOverride, setRuntimeSingleUserApiKeyOverride } from "@/services/tldw/runtime-auth-override"
import { ACPPlayground } from "../index"
import { useACPSessionsStore } from "@/store/acp-sessions"
import type { UseACPSessionOptions } from "@/hooks/useACPSession"

const fixture = vi.hoisted(() => ({
  user: "alice" as string | null,
  denied: false,
  config: { serverUrl: "https://one.test", authMode: "multi-user", authSource: "cookie-session" } as TldwConfig,
  list: vi.fn(), detail: vi.fn(), socket: null as UseACPSessionOptions | null
}))
vi.mock("@plasmohq/storage", () => import("../../../../../../../tldw-frontend/extension/shims/plasmo-storage"))
vi.mock("@plasmohq/storage/hook", () => ({ useStorage: (_key: string, value: unknown) => [value, vi.fn()] }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: async () => {},
    getConfig: async () => fixture.config,
    ensureConfigForRequest: async () => getRuntimeSingleUserApiKeyOverride()
      ? { ...fixture.config, apiKey: getRuntimeSingleUserApiKeyOverride() } : fixture.config,
    updateConfig: async () => { fixture.user = null }
  }
}))
vi.mock("@/services/background-proxy", async original => ({
  ...await original<typeof import("@/services/background-proxy")>(),
  bgRequest: async ({ path }: { path: string }) => {
    if (path === "/api/auth/session") return { authenticated: Boolean(fixture.user), user: { id: fixture.user } }
    if (path === "/api/v1/users/me/profile") {
      if (!fixture.user) throw Object.assign(new Error("Signed out"), { status: 401 })
      if (fixture.denied) throw Object.assign(new Error("Access denied"), { status: 403 })
      return { user: { id: fixture.user } }
    }
    return {}
  }
}))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({ useCanonicalConnectionConfig: () => ({ config: fixture.config }) }))
vi.mock("@/hooks/useMediaQuery", () => ({ useMobile: () => false, useDesktop: () => true }))
vi.mock("react-i18next", () => ({ useTranslation: () => ({
  t: (key: string, fallback?: string | { defaultValue?: string }) => typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
}) }))
vi.mock("@/services/acp/client", () => ({
  ACPRestClient: class {
    listSessions = (...args: unknown[]) => fixture.list(...args)
    getSessionDetail = (...args: unknown[]) => fixture.detail(...args)
    getSessionUsage = async () => ({})
  },
  fetchACPRequest: async () => new Response(JSON.stringify({ overall: "ok" }))
}))
vi.mock("@/hooks/useACPSession", () => ({
  useACPSession: (options: UseACPSessionOptions) => {
    fixture.socket = options
    return { state: "disconnected", isConnected: false, connect: vi.fn(), sendPrompt: vi.fn(), cancel: vi.fn() }
  }
}))
vi.mock("../ACPToolsPanel", () => ({ ACPToolsPanel: () => null }))
vi.mock("../ACPWorkspacePanel", () => ({ ACPWorkspacePanel: () => null }))
vi.mock("../ACPPermissionModal", () => ({ ACPPermissionModal: () => null }))
vi.mock("../ACPSessionPanel", () => ({
  ACPSessionPanel: ({ onRefreshSessions }: { onRefreshSessions: () => void }) => {
    const sessions = useACPSessionsStore(state => state.sessions)
    const create = useACPSessionsStore(state => state.createSession)
    const rename = useACPSessionsStore(state => state.replaceSessionId)
    const append = useACPSessionsStore(state => state.addUpdate)
    return <section><ul>{Object.values(sessions).map(session => <li key={session.id}>{session.name}</li>)}</ul>
      <button onClick={() => {
        const name = fixture.user + " local session"
        const id = create({ name, cwd: "/fixture" })
        rename(id, "collision")
        append("collision", { type: "assistant_text", data: { text: fixture.user + " transcript" } })
      }}>Create fixture session</button>
      <button onClick={onRefreshSessions}>Refresh fixture sessions</button>
    </section>
  }
}))

const open = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><ACPPlayground /></QueryClientProvider>)
}
const changeOwner = (user: string | null, server = "https://one.test") => act(() => {
  fixture.user = user
  fixture.config = { ...fixture.config, serverUrl: server }
  window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed", { detail: { kind: user ? "login" : "logout" } }))
})
const create = async () => fireEvent.click(await screen.findByRole("button", { name: "Create fixture session" }))
const deferred = <T,>() => {
  let done!: (value: T) => void
  const promise = new Promise<T>(resolve => { done = resolve })
  return { promise, done }
}

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
  useACPSessionsStore.getState().reset()
  localStorage.clear()
  fixture.user = "alice"
  fixture.denied = false
  fixture.config = { serverUrl: "https://one.test", authMode: "multi-user", authSource: "cookie-session" }
  fixture.list.mockReset().mockResolvedValue({ sessions: [] })
  fixture.detail.mockReset().mockRejectedValue(new Error("Local-only session"))
})

afterEach(() => {
  clearRuntimeAuthOverride()
  vi.unstubAllEnvs()
})

it("hides a denied current profile and restores its transcript after an explicit retry succeeds", async () => {
  open()
  await create()
  expect(await screen.findByText("alice transcript")).toBeVisible()
  fixture.denied = true
  act(() => window.dispatchEvent(new Event("focus")))
  const retry = await screen.findByRole("button", { name: "Retry" })
  expect(screen.queryByText("alice transcript")).toBeNull()
  fixture.denied = false
  fireEvent.click(retry)
  expect(await screen.findByText("alice transcript")).toBeVisible()
})

it("requires a manual JWT subject to match the server profile before showing its transcript", async () => {
  const token = (sub: string) => `${btoa("{}")}.${btoa(JSON.stringify({ sub }))}.fixture`
  fixture.config = { serverUrl: "https://one.test", authMode: "multi-user", accessToken: token("alice") }
  open()
  await create()
  expect(await screen.findByText("alice transcript")).toBeVisible()
  fixture.config = { ...fixture.config, accessToken: token("bob") }
  changeOwner("alice")
  expect(await screen.findByRole("button", { name: "Retry" })).toBeVisible()
  expect(screen.queryByText("alice transcript")).toBeNull()
  changeOwner("bob")
  await screen.findByRole("button", { name: "Create fixture session" })
  expect(screen.queryByText("alice transcript")).toBeNull()
})

it.each(["quickstart", "hosted"])("verifies the %s cookie principal without a browser-visible credential", async mode => {
  vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", mode)
  fixture.config = {
    serverUrl: "https://one.test", authMode: mode === "quickstart" ? "single-user" : "multi-user",
    ...(mode === "quickstart" && { authSource: "cookie-session" as const })
  }
  open()
  await create()
  expect(await screen.findByText("alice transcript")).toBeVisible()
  changeOwner("bob")
  await screen.findByRole("button", { name: "Create fixture session" })
  expect(screen.queryByText("alice transcript")).toBeNull()
  changeOwner(null)
  expect(await screen.findByRole("button", { name: "Retry" })).toBeVisible()
  expect(screen.queryByText("alice transcript")).toBeNull()
})

it("opens the verified runtime single-user key used by the ACP transport", async () => {
  fixture.config = { serverUrl: "https://one.test", authMode: "single-user", authSource: "manual" }
  setRuntimeSingleUserApiKeyOverride("local-runtime-fixture")
  open()
  await create()
  expect(await screen.findByText("alice transcript")).toBeVisible()
  clearRuntimeAuthOverride()
  changeOwner(null)
  expect(await screen.findByRole("button", { name: "Retry" })).toBeVisible()
})

it("opens only the configured single-user key's history and keeps credentials out of persistent locators", async () => {
  fixture.config = { serverUrl: "https://one.test", authMode: "single-user", authSource: "manual" }
  open()
  expect(await screen.findByRole("button", { name: "Retry" })).toBeVisible()
  expect(screen.queryByRole("button", { name: "Create fixture session" })).toBeNull()
  const switchKey = (label: string, apiKey: string) => {
    fixture.config = { ...fixture.config, apiKey }
    changeOwner(label)
  }
  switchKey("first", "local-fixture-key-one")
  await create()
  expect(await screen.findByText("first transcript")).toBeVisible()
  switchKey("second", "local-fixture-key-two")
  await screen.findByRole("button", { name: "Create fixture session" })
  expect(screen.queryByText("first transcript")).toBeNull()
  await create()
  expect(await screen.findByText("second transcript")).toBeVisible()
  switchKey("first", "local-fixture-key-one")
  expect(await screen.findByText("first transcript")).toBeVisible()
  expect(screen.queryByText("second transcript")).toBeNull()
  const locators = Object.keys(localStorage).filter(key => key.startsWith("tldw-acp-sessions"))
  expect(locators).toHaveLength(2)
  expect(locators.every(key => /^tldw-acp-sessions:v2:[a-f0-9]{64}$/.test(key))).toBe(true)
})

it("isolates colliding sessions across logout, accounts and servers, then restores the offline owner's transcript", async () => {
  const first = open()
  await create()
  expect(await screen.findByText("alice transcript")).toBeVisible()
  await act(async () => { await new TldwAuthService().logout() })
  expect(screen.queryByText("alice transcript")).toBeNull()
  changeOwner("bob")
  await screen.findByRole("button", { name: "Create fixture session" })
  expect(screen.queryByText("alice local session")).toBeNull()
  await create()
  expect(await screen.findByText("bob transcript")).toBeVisible()
  first.unmount()
  const next = open()
  expect(await screen.findByText("bob transcript")).toBeVisible()
  expect(screen.queryByText("alice transcript")).toBeNull()
  changeOwner("alice", "https://two.test")
  await screen.findByRole("button", { name: "Create fixture session" })
  expect(screen.queryByText("alice transcript")).toBeNull()
  expect(screen.queryByText("bob transcript")).toBeNull()
  fixture.list.mockRejectedValueOnce(new Error("Session service offline"))
  changeOwner("alice")
  expect(await screen.findByText("alice transcript")).toBeVisible()
  expect(screen.queryByText("bob transcript")).toBeNull()
  next.unmount()
})

it("keeps a late list, detail and socket update from an earlier visit out of a reopened owner", async () => {
  const list = deferred<{ sessions: Array<Record<string, string>> }>()
  const detail = deferred<Record<string, unknown>>()
  fixture.detail.mockReturnValueOnce(detail.promise)
  open()
  await create()
  await waitFor(() => expect(fixture.detail).toHaveBeenCalledWith("collision"))
  const oldSocket = fixture.socket!
  fixture.list.mockReturnValueOnce(list.promise)
  fireEvent.click(screen.getByRole("button", { name: "Refresh fixture sessions" }))
  changeOwner("bob")
  await screen.findByRole("button", { name: "Create fixture session" })
  await create()
  expect(await screen.findByText("bob transcript")).toBeVisible()
  changeOwner("alice")
  expect(await screen.findByText("alice transcript")).toBeVisible()
  await act(async () => {
    list.done({ sessions: [{ session_id: "late", name: "Late list row" }] })
    detail.done({ session_id: "collision", status: "active", name: "Late detail", messages: [{ role: "assistant", text: "Late detail transcript" }] })
    oldSocket.onUpdate?.({ type: "update", session_id: "collision", update_type: "assistant_text", data: { text: "Late socket turn" } })
    await Promise.all([list.promise, detail.promise])
  })
  expect(screen.getByText("alice transcript")).toBeVisible()
  expect(screen.queryByText(/Late (?:list|detail|socket)/)).toBeNull()
  changeOwner("bob")
  expect(await screen.findByText("bob transcript")).toBeVisible()
})
