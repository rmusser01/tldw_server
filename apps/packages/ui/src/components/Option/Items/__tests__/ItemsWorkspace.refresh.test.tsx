import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { Modal, message } from "antd"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { MemoryRouter } from "react-router-dom"
import { afterEach, expect, it, vi } from "vitest"
import { ItemsWorkspace } from "../ItemsWorkspace"

const requestMock = vi.hoisted(() => vi.fn())

vi.mock("wxt/browser", () => ({ browser: { runtime: {} } }))

vi.mock("@/utils/safe-storage", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/utils/safe-storage")>(),
  createSafeStorage: () => ({
    get: async (key: string) => key === "tldwConfig" ? {
      serverUrl: "https://items.example.test",
      authMode: "multi-user",
      authSource: "manual",
      accessToken: "header.eyJzdWIiOiI0MiJ9.signature"
    } : null,
    set: vi.fn(),
    remove: vi.fn()
  })
}))

vi.mock("@/services/tldw/request-core", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/services/tldw/request-core")>(),
  tldwRequest: requestMock
}))

vi.mock("@/hooks/useTldwApiClient", async () => {
  const { collectionsMethods } = await import("@/services/tldw/domains/collections")
  return { useTldwApiClient: () => collectionsMethods }
})
vi.mock("@/hooks/useServerOnline", () => ({ useServerOnline: () => true }))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionUxState: () => ({ uxState: "connected_ok", hasCompletedFirstRun: true })
}))
vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({ showUndoNotification: vi.fn() })
}))

afterEach(() => {
  Modal.destroyAll()
  message.destroy()
})

it("refreshes the active search after deleting without reusing its pre-write response", async () => {
  const visible = { items: [{ id: "101", content_item_id: "101", uid: "article-101", title: "Shared Item", status: "saved", tags: [] }], total: 1 }
  const empty = { items: [], total: 0 }
  const deleted = { total: 1, succeeded: 1, failed: 0, results: [{ item_id: "101", success: true }] }
  const ok = (data: unknown) => ({ ok: true, status: 200, data })
  let completeSearch!: (result: ReturnType<typeof ok>) => void
  let completeDelete!: (result: ReturnType<typeof ok>) => void
  const oldSearch = new Promise<ReturnType<typeof ok>>((resolve) => { completeSearch = resolve })
  const deleting = new Promise<ReturnType<typeof ok>>((resolve) => { completeDelete = resolve })
  const searchReads: string[] = []

  requestMock.mockImplementation(({ path, method }: { path: string; method: string }) => {
    const url = new URL(path, "https://items.example.test")
    if (method === "POST" && url.pathname === "/api/v1/items/bulk") return deleting
    if (method === "GET" && url.pathname === "/api/v1/items") {
      if (!url.searchParams.has("q")) return ok(visible)
      searchReads.push(path)
      return searchReads.length === 1 ? oldSearch : ok(empty)
    }
    throw new Error(`Unexpected request: ${method} ${path}`)
  })

  const i18n = createInstance()
  await i18n.init({ lng: "en", fallbackLng: false, resources: { en: { common: {} } } })
  render(
    <I18nextProvider i18n={i18n}>
      <MemoryRouter initialEntries={["/items"]}>
        <ItemsWorkspace />
      </MemoryRouter>
    </I18nextProvider>
  )
  try {
    expect(await screen.findByText("Shared Item")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: /^Select$/i }))
    fireEvent.click(screen.getByLabelText("Toggle selection for Shared Item"))
    fireEvent.click(screen.getByRole("button", { name: /^Delete permanently$/i }))
    const dialog = (await screen.findByText(/This permanently deletes selected items/i)).closest('[role="dialog"]') as HTMLElement
    fireEvent.click(within(dialog).getByRole("button", { name: /^Delete permanently$/i }))
    await waitFor(() => expect(requestMock).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/items/bulk",
      method: "POST",
      body: expect.objectContaining({ item_ids: [101], action: "delete", hard: true })
    }), expect.anything()))

    fireEvent.change(screen.getByPlaceholderText("Search items..."), { target: { value: "shared" } })
    const searchPath = "/api/v1/items?page=1&size=25&q=shared"
    await waitFor(() => expect(searchReads).toEqual([searchPath]))
    await act(async () => { completeDelete(ok(deleted)) })

    await waitFor(() => expect(searchReads).toEqual([searchPath, searchPath]))
    await waitFor(() => expect(screen.queryByText("Shared Item")).not.toBeInTheDocument())
    await act(async () => { completeSearch(ok(visible)) })
    expect(screen.queryByText("Shared Item")).not.toBeInTheDocument()
  } finally {
    await act(async () => {
      completeDelete(ok(deleted))
      completeSearch(ok(visible))
    })
  }
})
