// @vitest-environment jsdom
import React from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { App, message } from "antd"
import { QueryClientProvider, type QueryClient } from "@tanstack/react-query"
import ServerAdminPage from "../ServerAdminPage"
import { createAdminQueryClient } from "../AdminQueryProvider"

/**
 * Render the page under a fresh admin query client so each test owns its
 * cache (B-S4): system stats now flow through react-query.
 */
const adminQueryClients: QueryClient[] = []
const renderPage = (ui: React.ReactElement) => {
  const client = createAdminQueryClient()
  adminQueryClients.push(client)
  return render(
    <QueryClientProvider client={client}>{ui}</QueryClientProvider>
  )
}

const apiMock = vi.hoisted(() => ({
  getConfig: vi.fn(),
  getSystemStats: vi.fn(),
  listAdminUsers: vi.fn(),
  createAdminUser: vi.fn(),
  listAdminRoles: vi.fn(),
  getMediaIngestionBudgetDiagnostics: vi.fn(),
  updateAdminUser: vi.fn(),
  resetAdminUserPassword: vi.fn(),
  createAdminRole: vi.fn(),
  deleteAdminRole: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      fallbackOrOptions?: string | { defaultValue?: string },
      maybeOptions?: { defaultValue?: string }
    ) => {
      if (typeof fallbackOrOptions === "string") return fallbackOrOptions
      if (fallbackOrOptions?.defaultValue) return fallbackOrOptions.defaultValue
      if (maybeOptions?.defaultValue) return maybeOptions.defaultValue
      return _key
    }
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: apiMock
}))

vi.mock("@/components/Common/PageShell", () => ({
  PageShell: ({ children }: { children: React.ReactNode }) => <div>{children}</div>
}))

vi.mock("../AdminAudioInstallerCard", () => ({
  AdminAudioInstallerCard: () => <div>Audio installer</div>
}))

const mockMatchMedia = () => {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    }))
  })
}

const resolveBaseAdminCalls = () => {
  apiMock.getConfig.mockResolvedValue({
    serverUrl: "http://127.0.0.1:8000",
    authMode: "single-user"
  })
  apiMock.getSystemStats.mockResolvedValue({
    users: { total: 1, active: 1, admins: 1, verified: 1, new_last_30d: 0 },
    storage: {
      total_used_mb: 10,
      total_quota_mb: 100,
      average_used_mb: 10,
      max_used_mb: 10
    },
    sessions: { active: 1, unique_users: 1 }
  })
  apiMock.listAdminUsers.mockResolvedValue({
    users: [
      {
        id: 11,
        uuid: "user-11",
        username: "admin",
        email: "admin@example.com",
        role: "admin",
        is_active: true,
        is_verified: true,
        created_at: "2026-02-01T00:00:00Z",
        storage_quota_mb: 1024,
        storage_used_mb: 128
      }
    ],
    total: 1,
    page: 1,
    limit: 20,
    pages: 1
  })
  apiMock.listAdminRoles.mockResolvedValue([])
  apiMock.getMediaIngestionBudgetDiagnostics.mockResolvedValue({
    status: "ok",
    entity: "user:11",
    policy_id: "media.default",
    limits: {},
    usage: {},
    retry_after: null
  })
}

const expectDesignSystemAlertForTitle = async (titleText: string) => {
  const title = await screen.findByText(titleText)
  const alert = title.closest('[data-ds-component="Alert"]')

  expect(alert).not.toBeNull()
  const alertEl = alert as HTMLElement
  expect(alertEl).toHaveAttribute("role", "alert")
  return alertEl
}

describe("ServerAdminPage design-system states", () => {
  const docsUrl = "https://github.com/rmusser01/tldw_server#documentation--resources"

  beforeEach(() => {
    vi.resetAllMocks()
    apiMock.getConfig.mockReset()
    mockMatchMedia()
    resolveBaseAdminCalls()
    vi.spyOn(window, "open").mockImplementation(() => null)
  })

  afterEach(() => {
    adminQueryClients.splice(0).forEach(client => client.clear())
    vi.restoreAllMocks()
  })

  it("loads multi-user creation controls under Strict Mode", async () => {
    apiMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user" })
    let resolveRetired!: (value: unknown) => void
    const currentStats = {
      users: { total: 41, active: 2, admins: 1, verified: 2, new_last_30d: 0 },
      storage: {}, sessions: {}
    }
    apiMock.getSystemStats
      .mockImplementationOnce(() => new Promise(resolve => { resolveRetired = resolve }))
      .mockResolvedValueOnce(currentStats)
    await act(async () => {
      renderPage(<React.StrictMode><ServerAdminPage /></React.StrictMode>)
    })
    expect(await screen.findByRole("button", { name: "Create user" })).toBeVisible()
    await waitFor(() => expect(apiMock.getSystemStats).toHaveBeenCalledTimes(2))
    const [retired, current] = apiMock.getSystemStats.mock.calls.map(([options]) => options)
    const configSnapshot = {
      serverUrl: "http://127.0.0.1:8000", authMode: "multi-user",
      apiKey: undefined, accessToken: undefined, refreshToken: undefined,
      orgId: undefined, authSource: undefined
    }
    for (const options of [retired, current]) {
      expect(options).toEqual({ timeoutMs: 10000, configSnapshot, abortSignal: expect.any(AbortSignal) })
    }
    expect(retired.abortSignal.aborted).toBe(true)
    expect(current.abortSignal).not.toBe(retired.abortSignal)
    expect(current.abortSignal.aborted).toBe(false)
    const statsCard = (await screen.findByText("System statistics")).closest(".ant-card") as HTMLElement
    expect(await within(statsCard).findByText("41")).toBeVisible()
    await act(async () => { resolveRetired({ ...currentStats, users: { total: 999 } }) })
    expect(within(statsCard).getByText("41")).toBeVisible()
    expect(within(statsCard).queryByText("999")).not.toBeInTheDocument()
  })

  it("does not start dashboard requests when a config lookup resolves after unmount", async () => {
    let resolveConfig!: (value: unknown) => void
    apiMock.getConfig.mockImplementation(() => new Promise((resolve) => { resolveConfig = resolve }))
    const view = renderPage(<ServerAdminPage />)
    view.unmount()
    const callsBeforeResolution = apiMock.getSystemStats.mock.calls.length
    await act(async () => {
      resolveConfig({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user" })
    })
    expect(apiMock.getSystemStats).toHaveBeenCalledTimes(callsBeforeResolution)
  })

  it("creates an ordinary user from the admin modal and refreshes the list", async () => {
    let resolveConfig!: (value: { serverUrl: string; authMode: "multi-user" }) => void
    apiMock.getConfig.mockImplementationOnce(
      () => new Promise((resolve) => { resolveConfig = resolve })
    )
    apiMock.createAdminUser.mockResolvedValue({ id: 22, username: "alice", role: "user" })
    const staticSuccess = vi.spyOn(message, "success")
    renderPage(<App><ServerAdminPage /></App>)
    await waitFor(() => expect(apiMock.getConfig).toHaveBeenCalledOnce())
    await act(async () => {
      resolveConfig({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user" })
    })
    fireEvent.click(await screen.findByRole("button", { name: "Create user" }))
    // Test setup supplies identical useId values; find the sole open dialog.
    const dialog = await screen.findByRole("dialog")
    fireEvent.change(within(dialog).getByLabelText("Username"), { target: { value: "alice" } })
    fireEvent.change(within(dialog).getByLabelText("Email"), { target: { value: "alice@example.com" } })
    fireEvent.change(within(dialog).getByLabelText("Password"), { target: { value: "A-strong-password-21!" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Create user" }))
    await waitFor(() => expect(apiMock.createAdminUser).toHaveBeenCalledWith({
      username: "alice", email: "alice@example.com", password: "A-strong-password-21!", role: "user"
    }))
    await waitFor(() => expect(apiMock.listAdminUsers).toHaveBeenCalledTimes(2))
    expect(await screen.findByText("User created")).toBeVisible()
    expect(staticSuccess).not.toHaveBeenCalled()
  })

  it("keeps create-user errors inside the modal without losing the form", async () => {
    apiMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user" })
    apiMock.createAdminUser.mockRejectedValue(new Error("Username already exists"))
    renderPage(<ServerAdminPage />)
    fireEvent.click(await screen.findByRole("button", { name: "Create user" }))
    const dialog = await screen.findByRole("dialog")
    fireEvent.change(within(dialog).getByLabelText("Username"), { target: { value: "alice" } })
    fireEvent.change(within(dialog).getByLabelText("Email"), { target: { value: "alice@example.com" } })
    fireEvent.change(within(dialog).getByLabelText("Password"), { target: { value: "A-strong-password-21!" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Create user" }))
    expect(await within(dialog).findByText("Username already exists")).toBeInTheDocument()
    expect(within(dialog).getByLabelText("Username")).toHaveValue("alice")
    expect(apiMock.listAdminUsers).toHaveBeenCalledTimes(1)
  })

  it("uses PermissionNotice with an actionable recovery path for forbidden admin APIs", async () => {
    apiMock.listAdminUsers.mockRejectedValueOnce(
      Object.assign(new Error("Request failed: 403 Forbidden"), { status: 403 })
    )

    renderPage(<ServerAdminPage />)

    expect(await screen.findByText("Permission denied")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Request access" }))

    expect(window.open).toHaveBeenCalledWith(
      docsUrl,
      "_blank",
      "noopener,noreferrer"
    )
  })

  it("uses a blocked callout with an actionable recovery path when admin APIs are missing", async () => {
    let rejectUsers!: (error: Error) => void
    apiMock.listAdminUsers.mockImplementationOnce(() =>
      new Promise((_, reject) => { rejectUsers = reject })
    )

    renderPage(<ServerAdminPage />)
    await waitFor(() => expect(apiMock.listAdminUsers).toHaveBeenCalledOnce())
    expect(screen.queryByText("Blocked")).not.toBeInTheDocument()

    await act(async () => {
      rejectUsers(Object.assign(new Error("Request failed: 404 Not Found"), { status: 404 }))
    })
    expect(await screen.findByText("Blocked")).toBeInTheDocument()
    expect(apiMock.listAdminUsers).toHaveBeenCalledOnce()
    fireEvent.click(screen.getByRole("button", { name: "Review server configuration" }))

    expect(window.open).toHaveBeenCalledWith(
      docsUrl,
      "_blank",
      "noopener,noreferrer"
    )
  })

  it("uses an Error state panel with a retry path for system stats failures", async () => {
    apiMock.getSystemStats
      .mockRejectedValueOnce(new Error("Request timed out"))
      .mockResolvedValueOnce({
        users: { total: 2, active: 2, admins: 1, verified: 2, new_last_30d: 1 },
        storage: {
          total_used_mb: 20,
          total_quota_mb: 200,
          average_used_mb: 10,
          max_used_mb: 15
        },
        sessions: { active: 2, unique_users: 2 }
      })

    await act(async () => {
      renderPage(<ServerAdminPage />)
    })

    const errorLabel = await screen.findByText("Error")
    expect(errorLabel).toBeInTheDocument()

    const retryButton = within(
      errorLabel.closest("section") as HTMLElement
    ).getByRole("button", { name: "Retry" })
    fireEvent.click(retryButton)

    await waitFor(() => {
      expect(apiMock.getSystemStats).toHaveBeenCalledTimes(2)
    })
  })

  it("uses an Empty state panel when no media budget user can be selected", async () => {
    apiMock.listAdminUsers.mockResolvedValueOnce({
      users: [],
      total: 0,
      page: 1,
      limit: 20,
      pages: 0
    })

    renderPage(<ServerAdminPage />)

    const budgetMessage = await screen.findByText("Select a user to inspect media ingestion limits and usage.")
    expect(within(budgetMessage.closest("section") as HTMLElement).getByText("Empty")).toBeInTheDocument()
    expect(
      screen.getByText("Select a user to inspect media ingestion limits and usage.")
    ).toBeInTheDocument()
  })

  it("renders user-load errors as an error state with retry, without a false empty panel", async () => {
    apiMock.listAdminUsers.mockRejectedValueOnce(new Error("Users exploded"))

    renderPage(<ServerAdminPage />)

    expect(await screen.findByText("Unable to load users")).toBeInTheDocument()
    expect(screen.getByText("Users exploded")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument()
    // Regression (2026-09 audit S4): a failed fetch must not additionally
    // render the filters-blaming empty state.
    expect(screen.queryByText("No users found")).not.toBeInTheDocument()
    expect(
      screen.queryByText("No user diagnostics match the current filters.")
    ).not.toBeInTheDocument()
  })

  it("renders role-load errors through the design-system Alert primitive", async () => {
    apiMock.listAdminRoles.mockRejectedValueOnce(new Error("Roles exploded"))

    renderPage(<ServerAdminPage />)

    const alert = await expectDesignSystemAlertForTitle("Unable to load roles")
    expect(alert).toHaveTextContent("Roles exploded")
  })

  it("renders media budget diagnostic errors through the design-system Alert primitive", async () => {
    apiMock.getMediaIngestionBudgetDiagnostics.mockRejectedValueOnce(
      new Error("Budget exploded")
    )

    renderPage(<ServerAdminPage />)

    // Diagnostics only fire after an explicit user selection (B-S5); the
    // mousedown handler lives on the `.ant-select` root in antd v6.
    const mediaBudgetCard = (await screen.findByText("Media ingestion budget")).closest(
      ".ant-card"
    ) as HTMLElement
    const userSelect = (
      within(mediaBudgetCard).getByText("User").closest(".ant-select") as HTMLElement
    )
    fireEvent.mouseDown(userSelect)
    fireEvent.click(await screen.findByText("admin (#11)"))

    const alert = await expectDesignSystemAlertForTitle(
      "Unable to load media ingestion budget diagnostics"
    )
    expect(alert).toHaveTextContent("Budget exploded")
  })

  // This test drives the heaviest admin page through a full mount plus two
  // table interactions (popconfirm + reveal modal). That flow legitimately
  // takes >5s of wall time on loaded CI runners (measured 8.4s on a loaded
  // host: ~3.7s jsdom mount alone), so vitest's 5s default killed it
  // mid-flow and read as a flake. The interaction itself is deterministic.
  it(
    "resets a user's password with a generated secret and reveals it once (#2918)",
    async () => {
      apiMock.resetAdminUserPassword.mockResolvedValue({
        user_id: 7,
        force_password_change: true,
        message: "ok"
      })

      renderPage(<ServerAdminPage />)

      const rowButton = (
        await screen.findAllByRole("button", { name: "Reset password" })
      )[0]
      fireEvent.click(rowButton)
      // Popconfirm opens with a verb-labeled confirm of the same name. Wait
      // for it explicitly: findAllByRole resolves as soon as the row button
      // exists, so grabbing "the last match" without this could re-click the
      // row button if the popconfirm portal has not landed yet.
      await waitFor(() => {
        expect(
          screen.getAllByRole("button", { name: "Reset password" }).length
        ).toBeGreaterThan(1)
      })
      const confirmButtons = screen.getAllByRole("button", {
        name: "Reset password"
      })
      fireEvent.click(confirmButtons[confirmButtons.length - 1])

      await waitFor(() => {
        expect(apiMock.resetAdminUserPassword).toHaveBeenCalledTimes(1)
      })
      const [, payload] = apiMock.resetAdminUserPassword.mock.calls[0]
      expect(payload.temporary_password.length).toBeGreaterThanOrEqual(10)
      expect(payload.reason.length).toBeGreaterThanOrEqual(8)
      expect(payload.force_password_change).toBe(true)

      // The generated secret is revealed exactly once for the admin to share.
      const reveal = await screen.findByTestId("admin-reset-password-result")
      expect(reveal).toHaveTextContent(payload.temporary_password)
    },
    20000
  )
})
