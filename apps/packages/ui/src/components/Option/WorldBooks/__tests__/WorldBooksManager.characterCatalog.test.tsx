// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { WorldBooksManager } from "../Manager"

type Request = { method: string; path: string; body?: { world_book_id: number }; abortSignal?: AbortSignal }
const controls = vi.hoisted(() => ({ request: vi.fn(), desktop: true }))

vi.mock("@/services/background-proxy", async importOriginal => ({
  ...await importOriginal<typeof import("@/services/background-proxy")>(),
  bgRequest: (request: Request) => controls.request(request)
}))
vi.mock("antd", async importOriginal => {
  const actual = await importOriginal<typeof import("antd")>()
  return { ...actual, Grid: { ...actual.Grid, useBreakpoint: () => ({ md: controls.desktop }) } }
})
vi.mock("@/hooks/useServerOnline", () => ({ useServerOnline: () => true }))
vi.mock("@/hooks/useAntdNotification", () => ({ useAntdNotification: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }) }))
vi.mock("@/hooks/useUndoNotification", () => ({ useUndoNotification: () => ({ showUndoNotification: vi.fn() }) }))
vi.mock("@/components/Common/confirm-danger", () => ({ useConfirmDanger: () => vi.fn(async () => true) }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, value?: string | { defaultValue?: string }) =>
    typeof value === "string" ? value : value?.defaultValue ?? key })
}))

const book = { id: 1, name: "Arcana", enabled: true, entry_count: 0, version: 1 }
function serveCharacters(count: number, intercept?: (request: Request) => Promise<unknown> | undefined) {
  const characters = Array.from({ length: count }, (_, i) => ({ id: i + 1, name: `Character ${i + 1}` }))
  const attached = new Set<number>()
  controls.request.mockImplementation(async (request: Request) => {
    const intercepted = intercept?.(request)
    if (intercepted) return intercepted
    const url = new URL(request.path, "https://fixture.invalid")
    if (url.pathname === "/api/v1/characters/world-books") return { world_books: [book] }
    if (url.pathname === "/api/v1/characters/world-books/config") return { max_recursive_depth: 2 }
    if (/^\/api\/v1\/characters\/?$/.test(url.pathname)) {
      const offset = Number(url.searchParams.get("offset") ?? 0)
      const limit = Number(url.searchParams.get("limit") ?? 100)
      return characters.slice(offset, offset + limit)
    }
    const relationship = url.pathname.match(/^\/api\/v1\/characters\/(\d+)\/world-books(?:\/1)?$/)
    if (relationship) {
      const id = Number(relationship[1])
      if (request.method === "GET") return attached.has(id) ? [{ world_book_id: 1, attachment_enabled: true }] : []
      if (request.method === "POST") attached.add(id)
      if (request.method === "DELETE") attached.delete(id)
      return {}
    }
    throw new Error(`Unexpected fixture request: ${request.method} ${request.path}`)
  })
}
const requests = (): Request[] => controls.request.mock.calls.map(([request]) => request)
const catalogRequests = () => requests().filter(r => /^\/api\/v1\/characters\/?(?:\?|$)/.test(r.path))
const relationshipReads = () => requests().filter(r => r.method === "GET" && /\/\d+\/world-books/.test(r.path))

function mountManager() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><WorldBooksManager /></QueryClientProvider>)
}

async function openMatrix() {
  const user = userEvent.setup()
  await user.click(await screen.findByRole("button", { name: "Tools" }))
  await user.click(await screen.findByText("Relationship Matrix"))
  return user
}

describe("World Books character catalog", () => {
  beforeEach(() => {
    controls.desktop = true
    controls.request.mockReset()
    vi.spyOn(tldwClient, "initialize").mockResolvedValue(undefined)
    vi.spyOn(tldwClient, "resolveApiPath").mockResolvedValue("/api/v1/characters/")
  })
  afterEach(() => { cleanup(); vi.restoreAllMocks() })

  it.each(["desktop", "mobile"])("attaches and detaches character 101 on %s", async viewport => {
    controls.desktop = viewport === "desktop"
    serveCharacters(101)
    mountManager()
    await screen.findByText("Arcana")
    expect(catalogRequests()).toHaveLength(0)
    expect(relationshipReads()).toHaveLength(0)
    const user = await openMatrix()
    await screen.findByText("List view active (101 characters).")
    await waitFor(() => expect(relationshipReads()).toHaveLength(101))
    const filter = screen.getByPlaceholderText("Filter characters…")
    fireEvent.change(filter, { target: { value: "Character 101" } })
    if (controls.desktop) {
      const toggle = await screen.findByLabelText("Toggle attachment Arcana / Character 101")
      await user.click(toggle)
      await waitFor(() => expect(toggle).toBeChecked())
      await user.click(toggle)
    } else {
      const picker = screen.getByLabelText("Attachment selector for Arcana")
      await user.click(picker)
      await user.click(await screen.findByText("Character 101", { selector: ".ant-select-item-option-content" }))
      const detach = screen.getByRole("button", { name: "Detach all characters from Arcana" })
      await waitFor(() => expect(detach).toBeEnabled())
      await user.click(detach)
    }
    const writes = () => requests().filter(r => r.method !== "GET")
    await waitFor(() => expect(writes().map(r => [r.method, r.path])).toEqual([
      ["POST", "/api/v1/characters/101/world-books"], ["DELETE", "/api/v1/characters/101/world-books/1"]
    ]))
    expect(writes()[0].body).toEqual({ world_book_id: 1 })
  }, 20000)

  it("loads a small catalog once and keeps disabled links in the relationship read", async () => {
    serveCharacters(2)
    mountManager()
    await openMatrix()
    await screen.findByText("Matrix view active (2 characters).")
    await waitFor(() => expect(relationshipReads()).toHaveLength(2))
    expect(catalogRequests()).toHaveLength(1)
    expect(relationshipReads().map(r => r.path)).toEqual([
      "/api/v1/characters/1/world-books?enabled_only=false", "/api/v1/characters/2/world-books?enabled_only=false"
    ])
  })

  it("does not start another character relationship request after leaving", async () => {
    let complete!: (rows: unknown[]) => void
    serveCharacters(3, request => request.path.includes("/1/world-books?") ?
      new Promise(resolve => { complete = resolve }) : undefined)
    const view = mountManager()
    await openMatrix()
    await waitFor(() => expect(relationshipReads()).toHaveLength(1))
    view.unmount()
    await act(async () => complete([]))
    expect(relationshipReads()).toHaveLength(1)
    expect(relationshipReads()[0].abortSignal?.aborted).toBe(true)
  })
})
