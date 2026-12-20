import React from "react"
import { App, ConfigProvider } from "antd"
import { MemoryRouter } from "react-router-dom"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import ServerAdminRoute from "@/routes/option-admin-server"
import { getAdminQueryClient } from "../AdminQueryProvider"

const api = vi.hoisted(() => ({
  getSystemStats: vi.fn(), listAdminUsers: vi.fn(), createAdminUser: vi.fn(),
  listAdminRoles: vi.fn(), createAdminRole: vi.fn(), deleteAdminRole: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: api }))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({ config, loading: false, authorityLoading: false })
}))
vi.mock("~/components/Layouts/Layout", () => ({ default: ({ children }: React.PropsWithChildren) => children }))
vi.mock("../AdminAudioInstallerCard", () => ({ AdminAudioInstallerCard: () => null }))
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string) => fallback }) }))

const config = { serverUrl: "http://localhost:8000", authMode: "multi-user" }
const userPage = (name: string, page = 1, active = true) => ({
  users: [{ id: page, username: name, email: name + "@example.invalid", role: "user", is_active: active }],
  total: 45, page, pages: 3, limit: 20
})
const role = { id: 47, name: "Fixture reviewers", description: "Synthetic role", is_system: false }
const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const renderRoute = () => render(
  <MemoryRouter initialEntries={["/admin/server"]}>
    <ConfigProvider theme={{ token: { motion: false } }}><App><ServerAdminRoute /></App></ConfigProvider>
  </MemoryRouter>
)
const selectFilter = async (current: string, option: string) => {
  const select = screen.getByText(current, {
    selector: ".ant-select-placeholder, .ant-select-content-value"
  }).closest(".ant-select")!
  fireEvent.mouseDown(select)
  fireEvent.click(await screen.findByText(option, { selector: ".ant-select-item-option-content" }))
}

beforeEach(() => {
  vi.resetAllMocks()
  api.getSystemStats.mockResolvedValue({ users: {}, storage: {}, sessions: {} })
  api.listAdminUsers.mockResolvedValue(userPage("Original"))
  api.listAdminRoles.mockResolvedValue([role])
})
afterEach(() => {
  cleanup()
  getAdminQueryClient().clear()
  vi.restoreAllMocks()
})

describe("Server Admin user results", () => {
  it.each(["success", "denial"])("keeps the new filter after an obsolete page %s", async (outcome) => {
    const oldPage = deferred<ReturnType<typeof userPage>>()
    api.listAdminUsers.mockImplementation(({ page, is_active }) => {
      if (page === 2) return oldPage.promise
      return Promise.resolve(is_active === false ? userPage("Inactive", 1, false) : userPage("Original"))
    })
    renderRoute()
    await screen.findByText("Original")
    fireEvent.click(screen.getByTitle("2"))
    await waitFor(() => expect(api.listAdminUsers.mock.calls.some(([args]) => args.page === 2)).toBe(true))
    await selectFilter("Status", "Inactive only")
    expect(await screen.findByText("Inactive")).toBeVisible()
    await act(async () => {
      if (outcome === "denial") oldPage.reject(Object.assign(new Error("Previous page denied"), { status: 403 }))
      else oldPage.resolve(userPage("Old page", 2))
    })
    expect(screen.getByText("Inactive")).toBeVisible()
    expect(screen.queryByText("Old page")).not.toBeInTheDocument()
    expect(screen.queryByText("Permission denied")).not.toBeInTheDocument()
    expect(screen.getByText("Inactive only", { selector: ".ant-select-content-value" })).toBeVisible()
  })

  it("refreshes the current filter after creating a user and discards its older read", async () => {
    const oldFilter = deferred<ReturnType<typeof userPage>>()
    api.listAdminUsers.mockResolvedValueOnce(userPage("Original")).mockReturnValueOnce(oldFilter.promise)
      .mockResolvedValueOnce(userPage("Fresh filtered"))
    api.createAdminUser.mockResolvedValue({ id: 61 })
    renderRoute()
    await screen.findByText("Original")
    await selectFilter("Role", "admin")
    await waitFor(() => expect(api.listAdminUsers).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole("button", { name: "Create user" }))
    const dialog = await screen.findByRole("dialog")
    fireEvent.change(within(dialog).getByLabelText("Username"), { target: { value: "new-fixture" } })
    fireEvent.change(within(dialog).getByLabelText("Email"), { target: { value: "fixture@example.invalid" } })
    fireEvent.change(within(dialog).getByLabelText("Password"), { target: { value: "Fixture-only-passphrase42!" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Create user" }))
    expect(await screen.findByText("Fresh filtered")).toBeVisible()
    expect(api.listAdminUsers.mock.calls[2][0]).toMatchObject({ role: "admin", page: 1 })
    await act(async () => oldFilter.resolve(userPage("Retired filtered")))
    expect(screen.getByText("Fresh filtered")).toBeVisible()
    expect(screen.queryByText("Retired filtered")).not.toBeInTheDocument()
  })

  it("removes controls for previous rows while a new selection is loading", async () => {
    const next = deferred<ReturnType<typeof userPage>>()
    api.listAdminUsers.mockResolvedValueOnce(userPage("Original")).mockReturnValueOnce(next.promise)
    renderRoute()
    await screen.findByText("Original")
    await selectFilter("Status", "Inactive only")
    await waitFor(() => expect(api.listAdminUsers).toHaveBeenCalledTimes(2))
    expect(screen.queryByText("Original")).not.toBeInTheDocument()
    expect(screen.queryByText("No users found")).not.toBeInTheDocument()
    await act(async () => next.resolve(userPage("Inactive", 1, false)))
    expect(await screen.findByText("Inactive")).toBeVisible()
  })

  it("keeps the current request pending when previous visits to the same filter settle", async () => {
    const first = deferred<ReturnType<typeof userPage>>()
    const second = deferred<ReturnType<typeof userPage>>()
    const current = deferred<ReturnType<typeof userPage>>()
    api.listAdminUsers.mockResolvedValueOnce(userPage("Original"))
      .mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise).mockReturnValueOnce(current.promise)
    renderRoute()
    await screen.findByText("Original")
    await selectFilter("Status", "Active only")
    await waitFor(() => expect(api.listAdminUsers).toHaveBeenCalledTimes(2))
    await selectFilter("Active only", "Inactive only")
    await waitFor(() => expect(api.listAdminUsers).toHaveBeenCalledTimes(3))
    await selectFilter("Inactive only", "Active only")
    await waitFor(() => expect(api.listAdminUsers).toHaveBeenCalledTimes(4))
    await act(async () => {
      first.resolve(userPage("Old active"))
      second.reject(Object.assign(new Error("Retired selection"), { status: 403 }))
    })
    expect(screen.queryByText("Old active")).not.toBeInTheDocument()
    expect(screen.queryByText("Permission denied")).not.toBeInTheDocument()
    expect(screen.queryByText("No users found")).not.toBeInTheDocument()
    await act(async () => current.resolve(userPage("Current active")))
    expect(await screen.findByText("Current active")).toBeVisible()
  })
})

describe("Server Admin custom role feedback", () => {
  it("shows the sanitized creation error, retains both fields and clears it on successful retry", async () => {
    api.createAdminRole.mockRejectedValueOnce(new Error("Name in use (POST /api/v1/admin/roles)\nTrace detail"))
      .mockResolvedValueOnce({ id: 48 })
    renderRoute()
    const name = await screen.findByPlaceholderText("Role name (e.g. analyst)")
    const description = screen.getByPlaceholderText("Optional description")
    const create = screen.getByRole("button", { name: "Create role" })
    fireEvent.change(name, { target: { value: "analyst" } })
    fireEvent.change(description, { target: { value: "Reviews documents" } })
    fireEvent.click(create)
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Failed to create role")
    expect(alert).toHaveTextContent("Name in use")
    expect(alert).not.toHaveTextContent(/\/api\/|Trace detail/)
    expect(name).toHaveValue("analyst")
    expect(description).toHaveValue("Reviews documents")
    expect(create).toHaveAttribute("aria-busy", "false")
    fireEvent.click(create)
    await waitFor(() => expect(screen.getByPlaceholderText("Role name (e.g. analyst)")).toHaveValue(""))
    expect(api.createAdminRole).toHaveBeenCalledTimes(2)
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("identifies the failed deletion on its role row and lets the administrator confirm a retry", async () => {
    api.deleteAdminRole.mockRejectedValueOnce(Object.assign(new Error("Role is in use"), { status: 409 }))
      .mockResolvedValueOnce({})
    api.listAdminRoles.mockResolvedValueOnce([role]).mockResolvedValueOnce([])
    renderRoute()
    const row = (await screen.findByText(role.name)).closest("tr")!
    const remove = async () => {
      fireEvent.click(within(row).getByRole("button", { name: "Delete" }))
      fireEvent.click(await screen.findByRole("button", { name: "Confirm" }))
    }
    await remove()
    const alert = await within(row).findByRole("alert")
    expect(alert).toHaveTextContent("Failed to delete role")
    expect(alert).toHaveTextContent("Role is in use")
    expect(within(row).getByRole("button", { name: "Delete" })).toHaveAttribute("aria-busy", "false")
    expect(api.deleteAdminRole).toHaveBeenCalledTimes(1)
    // The alert can render before Ant clears loading and closes the first confirmation.
    await waitFor(() => {
      const retry = within(row).getByRole("button", { name: "Delete" })
      expect(retry).toBeEnabled()
      expect(retry).not.toHaveClass("ant-btn-loading")
      expect(screen.queryByRole("button", { name: "Confirm" })).not.toBeInTheDocument()
    })
    await remove()
    await waitFor(() => expect(screen.queryByText(role.name)).not.toBeInTheDocument())
    expect(api.deleteAdminRole).toHaveBeenCalledTimes(2)
  })

  it("retires a role write when its workspace closes", async () => {
    const write = deferred<{ id: number }>()
    api.createAdminRole.mockReturnValueOnce(write.promise)
    const view = renderRoute()
    fireEvent.change(await screen.findByPlaceholderText("Role name (e.g. analyst)"), { target: { value: "analyst" } })
    fireEvent.click(screen.getByRole("button", { name: "Create role" }))
    await waitFor(() => expect(api.createAdminRole).toHaveBeenCalledOnce())
    const request = api.createAdminRole.mock.calls[0][2]
    expect(request.configSnapshot).toMatchObject(config)
    view.unmount()
    expect(request.abortSignal.aborted).toBe(true)
    await act(async () => write.resolve({ id: 48 }))
    expect(api.listAdminRoles).toHaveBeenCalledTimes(1)
  })
})
