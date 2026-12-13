import { QueryClientProvider, type QueryClient } from "@tanstack/react-query"
import { createAdminQueryClient } from "../AdminQueryProvider"
// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, render as renderWithQueries, screen, waitFor, within } from "@testing-library/react"
import { App, ConfigProvider } from "antd"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import ServerAdminPage from "../ServerAdminPage"
import { adminMethods } from "@/services/tldw/domains/admin"
import { formatAdminDateTime } from "../admin-format"


const adminQueryClients: QueryClient[] = []
const render = (ui: React.ReactElement) => {
  const client = createAdminQueryClient()
  adminQueryClients.push(client)
  return renderWithQueries(ui, {
    wrapper: ({ children }: React.PropsWithChildren) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  })
}
afterEach(() => adminQueryClients.splice(0).forEach(client => client.clear()))

const mocks = vi.hoisted(() => ({
  canonical: vi.fn(),
  getConfig: vi.fn(), getSystemStats: vi.fn(), listAdminUsers: vi.fn(),
  listAdminRoles: vi.fn(), getMediaIngestionBudgetDiagnostics: vi.fn(), request: vi.fn()
}))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({ useCanonicalConnectionConfig: mocks.canonical }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: mocks.request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {
  ...mocks,
  securityUnlockAdminUser: (...args: Parameters<typeof adminMethods.securityUnlockAdminUser>) => adminMethods.securityUnlockAdminUser(...args)
} }))
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string, vars?: Record<string, string>) => fallback.replace(/\{\{(\w+)\}\}|\{(\w+)\}/g, (_match, legacy, icu) => vars?.[legacy ?? icu] ?? "") }) }))
vi.mock("@/components/Common/PageShell", () => ({ PageShell: ({ children }: { children: React.ReactNode }) => <div>{children}</div> }))
vi.mock("../AdminAudioInstallerCard", () => ({ AdminAudioInstallerCard: () => null }))

const bob = { id: 22, username: "bob", email: "bob@example.com", role: "user", is_active: true, is_verified: true }
const userPage = (user = bob) => ({ users: [user], total: 1, page: 1, pages: 1, limit: 20 })
const password = "Synthetic-acting-admin-742!"
const reason = "Reviewed the account access request"
const row = async () => (await screen.findByText("bob")).closest("tr")!
const locked = { ...bob, security_locked_at: "2026-11-28T10:00:00Z" }
const renderPage = () => render(<ConfigProvider theme={{ token: { motion: false } }}><App><ServerAdminPage /></App></ConfigProvider>)
const openUnlock = async () => {
  fireEvent.click(within(await row()).getByRole("button", { name: "Unlock bob" }))
  const dialog = await screen.findByRole("dialog")
  await waitFor(() => expect(dialog).toBeVisible())
  return dialog
}
const fill = (dialog: HTMLElement, text = reason, secret = password) => {
  fireEvent.change(within(dialog).getByLabelText("Audit reason"), { target: { value: text } })
  fireEvent.change(within(dialog).getByLabelText("Your current admin password"), { target: { value: secret } })
}
const submit = (dialog: HTMLElement) => fireEvent.click(within(dialog).getByRole("button", { name: "Confirm change" }))

beforeEach(() => {
  vi.resetAllMocks()
  mocks.canonical.mockReturnValue({ config: { serverUrl: "http://localhost:8000", authMode: "multi-user" }, authorityLoading: false })
  mocks.getConfig.mockResolvedValue({ serverUrl: "http://localhost:8000", authMode: "multi-user" })
  mocks.getSystemStats.mockResolvedValue({ users: {}, storage: {}, sessions: {} })
  mocks.listAdminUsers.mockResolvedValue(userPage())
  mocks.listAdminRoles.mockResolvedValue([{ id: 1, name: "user" }, { id: 2, name: "admin" }, { id: 3, name: "service" }])
  mocks.getMediaIngestionBudgetDiagnostics.mockResolvedValue({ status: "ok", entity: "user:22", limits: {}, usage: {} })
  mocks.request.mockResolvedValue({ unlocked: true })
})
afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe("Admin security unlock", () => {
  it("shows Locked and Unlock only on a locked row", async () => {
    mocks.listAdminUsers.mockResolvedValue(userPage(locked))
    renderPage()
    const lockedRow = await row()
    expect(within(lockedRow).getByText("Locked")).toBeVisible()
    expect(within(lockedRow).getByRole("button", { name: "Unlock bob" })).toBeEnabled()
    cleanup()
    mocks.listAdminUsers.mockResolvedValue(userPage(bob))
    renderPage()
    const plainRow = await row()
    expect(within(plainRow).queryByText("Locked")).not.toBeInTheDocument()
    expect(within(plainRow).queryByRole("button", { name: "Unlock bob" })).not.toBeInTheDocument()
  })

  it("unlocks with the audit reason and the admin password", async () => {
    mocks.listAdminUsers.mockResolvedValue(userPage(locked))
    renderPage()
    const dialog = await openUnlock()
    expect(dialog).toHaveTextContent("Unlock: bob")
    expect(dialog).toHaveTextContent(/may have been compromised.*existing password can be used again/i)
    fill(dialog, `  ${reason}  `)
    submit(dialog)
    await waitFor(() => expect(mocks.request).toHaveBeenCalledWith({
      path: "/api/v1/admin/users/22/security-unlock", method: "POST", headers: { "Content-Type": "application/json" },
      body: { reason, admin_password: password },
      configSnapshot: expect.objectContaining({ serverUrl: "http://localhost:8000" }),
      abortSignal: expect.any(AbortSignal)
    }))
    expect(await screen.findByText("Account unlocked")).toBeVisible()
    await waitFor(() => expect(mocks.listAdminUsers).toHaveBeenCalledTimes(2))
  })

  it("says the account was not locked when the server answers unlocked: false", async () => {
    mocks.listAdminUsers.mockResolvedValue(userPage(locked))
    mocks.request.mockResolvedValue({ unlocked: false })
    renderPage()
    const dialog = await openUnlock()
    fill(dialog)
    submit(dialog)
    expect(await screen.findByText("This account was not locked.")).toBeVisible()
    expect(screen.queryByText("Account unlocked")).not.toBeInTheDocument()
  })

  it("keeps a refused unlock in the dialog", async () => {
    mocks.listAdminUsers.mockResolvedValue(userPage(locked))
    mocks.request.mockRejectedValueOnce(Object.assign(new Error("Admin reauthentication failed"), { status: 403 }))
    renderPage()
    const dialog = await openUnlock()
    fill(dialog)
    submit(dialog)
    expect(await within(dialog).findByText("Admin reauthentication failed")).toBeVisible()
    expect(within(dialog).getByLabelText("Audit reason")).toHaveValue(reason)
    expect(mocks.request).toHaveBeenCalledTimes(1)
    expect(mocks.listAdminUsers).toHaveBeenCalledTimes(1)
  })

  it("formats the lock time in the Locked badge's screen-reader text", async () => {
    mocks.listAdminUsers.mockResolvedValue(userPage(locked))
    renderPage()
    const lockedRow = await row()
    expect(within(lockedRow).getByText(`since ${formatAdminDateTime(locked.security_locked_at)}`)).toBeInTheDocument()
    expect(lockedRow).not.toHaveTextContent("T10:00:00Z")
  })

  it("shows an unreadable lock time as it is", async () => {
    const unreadable = { ...locked, security_locked_at: "garbage" }
    mocks.listAdminUsers.mockResolvedValue(userPage(unreadable))
    renderPage()
    expect(within(await row()).getByText("since garbage")).toBeInTheDocument()
  })

  // coverage: these pass before the change; they pin what the dialog shows for each kind of refusal
  it.each([
    [404, "User not found", "User not found"],
    [422, "Reason must be at least 8 characters", "Reason must be at least 8 characters"],
    [500, "Request failed: 500 (POST /api/v1/admin/users/22/security-unlock)", "Request failed: 500"]
  ])("keeps a %i refusal in the dialog", async (status, message, shown) => {
    mocks.listAdminUsers.mockResolvedValue(userPage(locked))
    mocks.request.mockRejectedValueOnce(Object.assign(new Error(message), { status }))
    renderPage()
    const dialog = await openUnlock()
    fill(dialog)
    submit(dialog)
    expect(await within(dialog).findByText(shown)).toBeVisible()
    expect(within(dialog).getByLabelText("Audit reason")).toHaveValue(reason)
    expect(mocks.request).toHaveBeenCalledTimes(1)
    expect(mocks.listAdminUsers).toHaveBeenCalledTimes(1)
  })

  it("does not send an unlock with a reason under 8 characters", async () => {
    mocks.listAdminUsers.mockResolvedValue(userPage(locked))
    renderPage()
    const dialog = await openUnlock()
    fill(dialog, "too few")
    submit(dialog)
    await waitFor(() => expect(dialog.querySelector(".ant-form-item-explain-error")).not.toBeNull())
    expect(mocks.request).not.toHaveBeenCalled()
  })
})
