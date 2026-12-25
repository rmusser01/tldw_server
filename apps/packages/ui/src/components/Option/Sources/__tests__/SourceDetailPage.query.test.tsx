import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { Link, MemoryRouter, Route, Routes } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { ingestionSourceKeys } from "@/hooks/use-ingestion-sources"
import OptionSourcesDetail from "@/routes/option-sources-detail"
import { SourcesWorkspacePage } from "../SourcesWorkspacePage"

const { request } = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock("@/hooks/useTldwApiClient", async () => {
  const { collectionsMethods } = await vi.importActual<typeof import("@/services/tldw/domains/collections")>("@/services/tldw/domains/collections")
  const client = { ...collectionsMethods, request }
  return { useTldwApiClient: () => client }
})
vi.mock("@/components/Layouts/Layout", () => ({ default: ({ children }: React.PropsWithChildren) => children }))
vi.mock("@/hooks/useServerCapabilities", () => ({ useServerCapabilities: () => ({ loading: false, capabilities: { hasIngestionSources: true } }) }))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionUxState: () => ({ uxState: "connected_ok", hasCompletedFirstRun: true }),
}))
vi.mock("@/components/Option/Sources/SourceForm", () => ({ SourceForm: () => <form aria-label="Edit source" /> }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback?: any, values?: Record<string, unknown>) => {
    const translated = typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
    return translated.replace(/\{\{(\w+)\}\}/g, (_: string, token: string) => String((values ?? fallback)?.[token] ?? token))
  } }),
}))

const detailPath = "/api/v1/ingestion-sources/42"
const itemsPath = detailPath + "/items?limit=50"
const source = { id: 42, source_type: "archive_snapshot", sink_type: "notes", enabled: true, config: { label: "Archive notes" } }
const item = (id: number, sync_status = "synced") => ({
  id, source_id: 42, normalized_relative_path: "path/" + id, sync_status, present_in_source: true,
})
const failure = (status: number) => Object.assign(new Error("Request failed"), { status })
const pending = <T,>() => {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => { resolve = done })
  return { promise, resolve }
}
function openRoute(path = "/sources/42") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/sources/:sourceId" element={<><OptionSourcesDetail /><Link to="/sources/43">Open another source</Link></>} />
          <Route path="/sources" element={<SourcesWorkspacePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  )
  return client
}
beforeEach(() => { request.mockReset() })

describe("Sources detail query recovery", () => {
  it.each([
    [401, /sign in/i], [403, /do not have access/i], [404, /source not found/i], [503, /unable to load source details/i],
  ] as const)("distinguishes a %s detail response and recovers through the route", async (status, message) => {
    let failed = true
    request.mockImplementation(({ path }) => {
      if (path === itemsPath) return []
      if (failed) throw failure(status)
      return source
    })
    openRoute()
    expect(await screen.findByRole("heading", { name: message })).toBeVisible()
    expect(screen.queryByText("No tracked items match this filter.")).toBeNull()
    expect(request.mock.calls.some(([call]) => call.path === itemsPath)).toBe(false)
    failed = false
    screen.getByRole("button", { name: "Try again" }).focus()
    await userEvent.keyboard("{Enter}")
    expect(await screen.findByRole("heading", { name: "Archive notes" })).toBeVisible()
    expect(await screen.findByText("No tracked items match this filter.")).toBeVisible()
  })

  it.each([
    [401, /sign in/i], [403, /do not have access/i], [404, /source not found/i], [503, /unable to load tracked items/i],
  ] as const)("retries only the tracked-item read after a %s response", async (status, message) => {
    let failed = true
    request.mockImplementation(({ path }) => {
      if (path === detailPath) return source
      if (failed) throw failure(status)
      return [item(97)]
    })
    openRoute()
    expect(await screen.findByRole("heading", { name: message })).toBeVisible()
    expect(screen.getByRole("heading", { name: "Archive notes" })).toBeVisible()
    expect(screen.queryByText("No tracked items match this filter.")).toBeNull()
    const detailCalls = () => request.mock.calls.filter(([call]) => call.path === detailPath).length
    const beforeRetry = detailCalls()
    failed = false
    screen.getByRole("button", { name: "Try again" }).focus()
    await userEvent.keyboard("{Enter}")
    expect(await screen.findByText("path/97")).toBeVisible()
    expect(detailCalls()).toBe(beforeRetry)
  })

  it("shows each pending read before rendering a successful empty response", async () => {
    const detail = pending<typeof source>(), entries = pending<unknown[]>()
    request.mockImplementation(({ path }) => path === detailPath ? detail.promise : entries.promise)
    openRoute()
    expect(await screen.findByRole("status", { name: "Loading source details" })).toBeVisible()
    await act(async () => detail.resolve(source))
    expect(await screen.findByRole("status", { name: "Loading tracked items" })).toBeVisible()
    expect(screen.queryByText("No tracked items match this filter.")).toBeNull()
    await act(async () => entries.resolve([]))
    expect(await screen.findByText("No tracked items match this filter.")).toBeVisible()
  })

  it.each([
    ["detail", 403], ["detail", 404], ["items", 403], ["items", 404],
  ] as const)("retains cached %s data on transient refresh and clears it on %i", async (subject, finalStatus) => {
    let status = 200
    const retryPath = subject === "detail" ? detailPath : itemsPath
    request.mockImplementation(({ path }) => {
      if (path === retryPath && status !== 200) throw failure(status)
      return path === detailPath ? source : [item(71)]
    })
    const client = openRoute()
    expect(await screen.findByText("path/71")).toBeVisible()
    const queryKey = subject === "detail" ? ingestionSourceKeys.detail("42") : ingestionSourceKeys.itemsRoot("42")
    status = 503
    await act(async () => { await client.invalidateQueries({ queryKey }) })
    expect(await screen.findByText(/Showing the last loaded/i)).toBeVisible()
    expect(screen.getByText("path/71")).toBeVisible()
    status = finalStatus
    await act(async () => { await client.invalidateQueries({ queryKey }) })
    const heading = finalStatus === 403 ? /do not have access/i : /source not found/i
    expect(await screen.findByRole("heading", { name: heading })).toBeVisible()
    expect(screen.queryByText("path/71")).toBeNull()
    expect(Boolean(screen.queryByRole("heading", { name: "Archive notes" }))).toBe(subject === "items")
    status = 503
    await userEvent.click(screen.getByRole("button", { name: "Try again" }))
    expect(await screen.findByRole("heading", { name: /unable to load/i })).toBeVisible()
    expect(screen.queryByText("path/71")).toBeNull()
    expect(screen.queryByText(/Showing the last loaded/i)).toBeNull()
    status = 200
    await userEvent.click(screen.getByRole("button", { name: "Try again" }))
    expect(await screen.findByText("path/71")).toBeVisible()
  })

  it("recovers the Sources index from a denied read and opens the selected detail", async () => {
    let failed = true
    request.mockImplementation(({ path }) => {
      if (path === "/api/v1/ingestion-sources/?limit=50") {
        if (failed) throw failure(403)
        return [source]
      }
      return path === detailPath ? source : []
    })
    openRoute("/sources")
    expect(await screen.findByRole("heading", { name: /do not have access/i })).toBeVisible()
    failed = false
    await userEvent.click(screen.getByRole("button", { name: "Try again" }))
    await userEvent.click(await screen.findByRole("button", { name: "Open detail" }))
    expect(await screen.findByRole("heading", { name: "Archive notes" })).toBeVisible()
  })
})

describe("Sources tracked-path pagination", () => {
  it("requests the next source definitions only when the reader advances", async () => {
    request.mockImplementation(({ path }) => {
      const { searchParams } = new URL(path, "http://test")
      if (searchParams.get("cursor") === "42") {
        return { sources: [{ ...source, id: 43, config: { label: "Later archive" } }], next_cursor: null }
      }
      return { sources: [source], next_cursor: 42 }
    })
    openRoute("/sources")
    expect(await screen.findByText("Archive notes")).toBeVisible()
    expect(screen.queryByText("Later archive")).toBeNull()
    await userEvent.click(screen.getByRole("button", { name: "Next page" }))
    expect(await screen.findByText("Later archive")).toBeVisible()
    await userEvent.click(screen.getByRole("button", { name: "Previous page" }))
    expect(await screen.findByText("Archive notes")).toBeVisible()
  })

  it("loads the next server page on demand and starts filtered browsing from the first path", async () => {
    request.mockImplementation(({ path }) => {
      if (path === detailPath) return source
      const params = new URL(path, "http://test").searchParams
      if (params.get("sync_status") === "conflict_detached" && !params.has("cursor")) {
        return { items: [item(3, "conflict_detached")], next_cursor: null }
      }
      if (params.get("cursor") === "path/1") return { items: [item(2)], next_cursor: null }
      return { items: [item(1)], next_cursor: "path/1" }
    })
    openRoute()
    expect(await screen.findByText("path/1")).toBeVisible()
    expect(screen.queryByText("path/2")).toBeNull()
    await userEvent.click(screen.getByRole("button", { name: "Next page" }))
    expect(await screen.findByText("path/2")).toBeVisible()
    await userEvent.click(screen.getByRole("button", { name: "Previous page" }))
    expect(await screen.findByText("path/1")).toBeVisible()
    await userEvent.click(screen.getByRole("button", { name: "Detached" }))
    expect(await screen.findByText("path/3")).toBeVisible()
  })

  it("returns to the previous server page when reattaching the last detached path empties the page", async () => {
    let detached = true
    request.mockImplementation(({ path, method }) => {
      if (path === detailPath) return source
      if (method === "POST") {
        detached = false
        return item(2)
      }
      const params = new URL(path, "http://test").searchParams
      if (params.has("cursor")) return { items: detached ? [item(2, "conflict_detached")] : [], next_cursor: null }
      return { items: [item(1, "conflict_detached")], next_cursor: detached ? "path/1" : null }
    })
    openRoute()
    await userEvent.click(await screen.findByRole("button", { name: "Detached" }))
    await userEvent.click(await screen.findByRole("button", { name: "Next page" }))
    expect(await screen.findByText("path/2")).toBeVisible()
    await userEvent.click(screen.getByRole("button", { name: "Reattach" }))
    expect(await screen.findByText("path/1")).toBeVisible()
  })

  it.each([500, 5000])("bounds %i matching paths and reaches the final path by keyboard", async (count) => {
    const rows = Array.from({ length: count }, (_, i) => item(i + 1, i === count - 1 ? "conflict_detached" : "synced"))
    request.mockImplementation(({ path }) => path === detailPath ? source : rows)
    openRoute()
    expect(await screen.findByText("path/1")).toBeVisible()
    expect(screen.getAllByText(/^path\//)).toHaveLength(50)
    expect(screen.getByText("Showing 1-50 of " + count)).toBeVisible()
    const lastPage = screen.getByRole("button", { name: "Go to page " + count / 50 })
    lastPage.focus()
    await userEvent.keyboard("{Enter}")
    expect(await screen.findByText("path/" + count)).toBeVisible()
    expect(screen.getAllByText(/^path\//)).toHaveLength(50)
    expect(screen.getByRole("button", { name: "Reattach" })).toBeEnabled()
    await userEvent.click(screen.getByRole("button", { name: "Detached" }))
    expect(screen.getAllByText(/^path\//)).toHaveLength(1)
    expect(screen.getByText("path/" + count)).toBeVisible()
    await userEvent.click(screen.getByRole("button", { name: "Degraded" }))
    expect(screen.getByText("No tracked items match this filter.")).toBeVisible()
    expect(request.mock.calls.filter(([call]) => call.path === itemsPath)).toHaveLength(1)
  })

  it("clamps the last filtered page and restores focus after its final detached path is reattached", async () => {
    const rows = Array.from({ length: 51 }, (_, i) => item(i + 1, "conflict_detached"))
    request.mockImplementation(({ path, method }) => {
      if (path === detailPath) return source
      if (path === detailPath + "/items/51/reattach" && method === "POST") {
        rows[50] = item(51)
        return rows[50]
      }
      return rows
    })
    openRoute()
    await userEvent.click(await screen.findByRole("button", { name: "Detached" }))
    await userEvent.click(screen.getByRole("button", { name: "Next page" }))
    const action = screen.getByRole("button", { name: "Reattach" })
    action.focus()
    await userEvent.keyboard("{Enter}")
    await waitFor(() => expect(screen.queryByText("path/51")).toBeNull())
    expect(screen.getByText("path/1")).toBeVisible()
    expect(screen.getAllByText(/^path\//)).toHaveLength(50)
    expect(screen.getByRole("region", { name: "Tracked items" })).toHaveFocus()
    expect(request).toHaveBeenCalledWith(expect.objectContaining({ path: detailPath + "/items/51/reattach", method: "POST" }))
  })

  it("opens another source on its first unfiltered page when the previous source refresh completes late", async () => {
    const refresh = pending<ReturnType<typeof item>[]>()
    let refreshing = false
    const firstRows = Array.from({ length: 51 }, (_, i) => item(i + 1, "conflict_detached"))
    request.mockImplementation(({ path }) => {
      if (path === detailPath) return source
      if (path === itemsPath) return refreshing ? refresh.promise : firstRows
      if (path.endsWith("/items?limit=50")) return [item(701)]
      return { ...source, id: 43, config: { label: "New archive" } }
    })
    const client = openRoute()
    await userEvent.click(await screen.findByRole("button", { name: "Detached" }))
    await userEvent.click(screen.getByRole("button", { name: "Next page" }))
    expect(screen.getByText("path/51")).toBeVisible()
    refreshing = true
    void client.invalidateQueries({ queryKey: ingestionSourceKeys.itemsRoot("42") })
    await userEvent.click(screen.getByRole("link", { name: "Open another source" }))
    expect(await screen.findByText("path/701")).toBeVisible()
    await act(async () => refresh.resolve([item(999)]))
    expect(screen.getByRole("button", { name: "All items" })).toHaveAttribute("aria-pressed", "true")
    expect(screen.getByText("path/701")).toBeVisible()
    expect(screen.queryByText("path/999")).toBeNull()
  })

  it("keeps the target actionable after a rejected reattachment", async () => {
    const rows = [item(22, "conflict_detached")]
    let reject = true
    request.mockImplementation(({ path, method }) => {
      if (path === detailPath) return source
      if (method === "POST") {
        if (reject) throw failure(409)
        rows[0] = item(22)
        return rows[0]
      }
      return rows
    })
    openRoute()
    await userEvent.click(await screen.findByRole("button", { name: "Reattach" }))
    expect(await screen.findByText("Could not reattach this item. Try again.")).toBeVisible()
    expect(screen.getByText("path/22")).toBeVisible()
    reject = false
    await userEvent.click(screen.getByRole("button", { name: "Reattach" }))
    await waitFor(() => expect(screen.queryByRole("button", { name: "Reattach" })).toBeNull())
    expect(screen.queryByText("Could not reattach this item. Try again.")).toBeNull()
    expect(screen.getByText("path/22")).toBeVisible()
  })
})
