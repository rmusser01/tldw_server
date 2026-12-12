import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { App, ConfigProvider } from "antd"
import { Storage } from "@plasmohq/storage"
import { afterEach, beforeEach, expect, it, vi } from "vitest"

// Enable the real motion state machine. JSDOM does not emit transitionend,
// which models an interrupted browser transition without mocking Ant's icon.
vi.hoisted(() => {
  vi.stubGlobal("AnimationEvent", Event)
  vi.stubGlobal("TransitionEvent", Event)
})

vi.mock("@plasmohq/storage", async () =>
  import("../../../../../../../tldw-frontend/extension/shims/plasmo-storage")
)
const mocks = vi.hoisted(() => ({ bgRequest: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: mocks.bgRequest }))
vi.mock("@/services/tldw-server", () => ({ DEFAULT_TLDW_API_KEY: "default-key" }))
vi.mock("@/services/api-send", () => ({ apiSend: vi.fn() }))
vi.mock("@/store/connection", () => ({ useConnectionStore: Object.assign(() => false, { getState: () => ({ checkOnce: vi.fn() }) }) }))
vi.mock("@/components/Common/ServerOverviewHint", () => ({ ServerOverviewHint: () => null }))
vi.mock("../server-health-probe", () => ({ probeServerHealth: vi.fn() }))
vi.mock("react-i18next", () => ({ useTranslation: () => ({
  t: (key: string, fallback: unknown) => typeof fallback === "string" ? fallback : key
}) }))
vi.mock("react-router-dom", async (importOriginal) => ({
  ...await importOriginal<typeof import("react-router-dom")>(),
  Link: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  useNavigate: () => vi.fn(),
  useBlocker: () => ({ state: "unblocked", proceed: undefined, reset: undefined }),
  unstable_usePrompt: vi.fn()
}))

import { tldwClient } from "@/services/tldw/TldwApiClient"
import { TldwSettings } from "../tldw"
import { COOKIE_SESSION_CONFIG_KEY } from "@/services/tldw/browser-networking"
import { activateCookieSessionConfig } from "@/services/tldw/runtime-auth-override"
import { MANUAL_SESSION_KEY } from "@/services/tldw/single-user-credential"

beforeEach(async () => {
  localStorage.clear()
  sessionStorage.clear()
  mocks.bgRequest.mockReset().mockResolvedValue({ authenticated: false })
  // The preference owner lookup verifies against the captured transport directly.
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    if (!String(input).endsWith("/api/v1/auth/me")) throw new Error("Unexpected fetch in logout fixture")
    return Response.json({ id: 1 })
  })
  vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "extension")
  vi.stubEnv("NEXT_PUBLIC_X_API_KEY", "")
  let tail = Promise.resolve()
  const locks = { request: (_name: string, operation: () => unknown) => {
      const next = tail.then(operation)
      tail = next.then(() => undefined, () => undefined)
      return next
    } }
  vi.stubGlobal("navigator", new Proxy(window.navigator, {
    get: (target, key) => key === "locks" ? locks : Reflect.get(target, key, target)
  }))
  await tldwClient.initialize()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
})

it.for(["device", "session"] as const)("settles the real %s credential Disconnect while retaining the server", async (persistence, { signal }) => {
  const serverUrl = "https://disconnect.example.test"
  await tldwClient.saveManualSingleUserCredential({ serverUrl, apiKey: "synthetic-disconnect-key", persistence })
  const observed: unknown[] = []
  const storage = new Storage({ area: "local" })
  const callbacks: Parameters<Storage["watch"]>[0] = { tldwConfig: (change) => observed.push(change.newValue) }
  storage.watch(callbacks)
  try {
    render(<React.StrictMode><ConfigProvider theme={{ token: { motion: false } }}><App><TldwSettings /></App></ConfigProvider></React.StrictMode>)
    const disconnect = await screen.findByRole("button", { name: "Disconnect" })
    await waitFor(() => expect(screen.getByLabelText("API Key")).toHaveValue("synthetic-disconnect-key"))
    fireEvent.click(disconnect)
    await waitFor(() => expect(screen.getByLabelText("API Key")).toHaveValue(""))
    await waitFor(() => expect(disconnect).toHaveAttribute("aria-busy", "false"))
    expect(disconnect).toBeEnabled()
    expect(disconnect.querySelector("svg")).toBeNull()
    expect(await screen.findByText("Logged out successfully")).toBeInTheDocument()
    const server = screen.getByLabelText("Server URL", { selector: "input" })
    expect(server).toHaveRole("textbox")
    expect(server).toHaveAccessibleName("Server URL")
    expect(server).toBeVisible()
    expect(server.closest('[aria-hidden="true"]')).toBeNull()
    expect(server).toHaveValue(serverUrl)
    expect((await tldwClient.getConfig())?.apiKey).toBeUndefined()
    expect(await new Storage({ area: "session" }).get(MANUAL_SESSION_KEY)).toBeUndefined()
    expect(observed).toContainEqual(expect.objectContaining({ serverUrl }))
    expect(mocks.bgRequest).not.toHaveBeenCalled()
    // Vitest timeouts do not cancel this async body or its later storage writes.
    signal.throwIfAborted()
    await act(async () => tldwClient.saveManualSingleUserCredential({ serverUrl, apiKey: "synthetic-reconnect-key", persistence }))
    expect((await tldwClient.getConfig())?.apiKey).toBe("synthetic-reconnect-key")
  } finally {
    storage.unwatch(callbacks)
  }
})


it.each([false, true])("settles cookie logout with remote failure=%s", async (fail) => {
  vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
  activateCookieSessionConfig()
  const storage = new Storage({ area: "local" })
  await storage.set(COOKIE_SESSION_CONFIG_KEY, {
    serverUrl: window.location.origin, authMode: "single-user", authSource: "cookie-session"
  })
  await tldwClient.initialize()
  let release!: () => void
  mocks.bgRequest.mockImplementation(() => new Promise((resolve, reject) => {
    release = () => fail ? reject(new Error("remote logout unavailable")) : resolve({ authenticated: false })
  }))
  const errors = vi.spyOn(console, "error").mockImplementation(() => {})
  render(<ConfigProvider theme={{ token: { motion: false } }}><App><TldwSettings /></App></ConfigProvider>)
  const logout = await screen.findByRole("button", { name: "Logout" })
  fireEvent.click(logout)
  await waitFor(() => expect(logout).toHaveAttribute("aria-busy", "true"))
  await waitFor(() => expect(release).toBeDefined())
  expect(await storage.get(COOKIE_SESSION_CONFIG_KEY)).toBeDefined()
  await act(async () => release())
  await screen.findByText(fail ? "Logout failed" : "Logged out successfully", { exact: true })
  if (fail) {
    expect(logout).toHaveAttribute("aria-busy", "false")
    expect(logout.querySelector('[aria-label="loading"]')).toBeNull()
    expect((await tldwClient.getConfig())?.authSource).toBe("cookie-session")
    expect(await storage.get(COOKIE_SESSION_CONFIG_KEY)).toBeDefined()
  } else {
    expect(screen.queryByRole("button", { name: /Logout/ })).not.toBeInTheDocument()
    expect(await storage.get(COOKIE_SESSION_CONFIG_KEY)).toBeUndefined()
  }
  expect(errors.mock.calls.length).toBe(fail ? 1 : 0)
})

it.each([false, true])("removes the settled Disconnect indicator with transition-end delivered=%s", async (deliverTransitionEnd) => {
  await tldwClient.saveManualSingleUserCredential({
    serverUrl: "https://disconnect.example.test",
    apiKey: "synthetic-disconnect-key",
    persistence: "device"
  })
  render(<ConfigProvider><App><TldwSettings /></App></ConfigProvider>)
  const disconnect = await screen.findByRole("button", { name: "Disconnect" })
  await waitFor(() => expect(screen.getByLabelText("API Key")).toHaveValue("synthetic-disconnect-key"))

  let release!: () => void
  const held = navigator.locks.request("tldw:manual-session-credential", () =>
    new Promise<void>(resolve => { release = resolve })
  )
  await waitFor(() => expect(release).toBeDefined())
  try {
    fireEvent.click(disconnect)
    await waitFor(() => expect(disconnect.querySelector("svg")).not.toBeNull())
    expect(disconnect).toHaveAttribute("aria-busy", "true")
    expect(disconnect).toBeDisabled()
    expect(screen.getByLabelText("API Key")).toHaveValue("synthetic-disconnect-key")
  } finally {
    await act(async () => { release(); await held })
  }

  await screen.findByText("Logged out successfully")
  await waitFor(() => expect(screen.getByLabelText("API Key")).toHaveValue(""))
  await waitFor(() => expect(disconnect).toHaveAttribute("aria-busy", "false"))
  expect(disconnect).toBeEnabled()
  if (deliverTransitionEnd && disconnect.querySelector("svg")) {
    // Positive control for the original Ant icon: the same completed logout
    // does remove it when the browser delivers the transition's end event.
    await waitFor(() => expect(disconnect.querySelector(".ant-btn-loading-icon-motion-leave-active")).not.toBeNull())
    fireEvent.transitionEnd(disconnect.querySelector(".ant-btn-loading-icon")!)
  }
  await waitFor(() => expect(disconnect.querySelector("svg")).toBeNull())
})


it.each([false, true])(
  "distinguishes multi-user local sign-out after remote failure=%s",
  async (fail) => {
    const serverUrl = "https://logout.example.test";
    await tldwClient.updateConfig({
      serverUrl,
      authMode: "multi-user",
      apiKey: undefined,
      accessToken: "synthetic-logout-access",
      refreshToken: "synthetic-logout-refresh",
    });
    mocks.bgRequest.mockImplementation(async ({ path }: { path: string }) => {
      if (path === "/api/v1/auth/logout") {
        if (fail) throw new TypeError("Declared remote sign-out failure");
        return { message: "Successfully logged out" };
      }
      if (path === "/api/v1/auth/me")
        return { id: 1, username: "alice", role: "user" };
      return {};
    });
    vi.spyOn(console, "warn").mockImplementation(() => {});
    render(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <App>
          <TldwSettings />
        </App>
      </ConfigProvider>,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Logout" }));
    await screen.findByText(
      fail
        ? "The server did not confirm sign-out. This session may still be active."
        : "Logged out successfully",
      { exact: true },
    );
    if (fail)
      expect(
        screen.queryByText("Logged out successfully", { exact: true }),
      ).not.toBeInTheDocument();
    const config = await tldwClient.getConfig();
    expect(config?.accessToken).toBeUndefined();
    expect(config?.refreshToken).toBeUndefined();
    expect(config?.serverUrl).toBe(serverUrl);
    expect(
      mocks.bgRequest.mock.calls.filter(
        ([request]) => request.path === "/api/v1/auth/logout",
      ),
    ).toHaveLength(1);
  },
);
