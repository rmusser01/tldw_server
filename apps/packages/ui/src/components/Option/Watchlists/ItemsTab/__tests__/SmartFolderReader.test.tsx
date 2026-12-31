// @vitest-environment jsdom
import React from "react"
import type { StorageAreaName, StorageCallbackMap } from "@plasmohq/storage"
import { Modal } from "antd"
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useWatchlistsStore } from "@/store/watchlists"
import * as safeStorage from "@/utils/safe-storage"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { ItemsTab } from "../ItemsTab"
import { SmartFolderReader } from "../SmartFolderReader"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("../../shared", () => ({}))
vi.mock("react-i18next", () => {
  const t = (key: string, fallback?: string, values?: Record<string, unknown>) =>
    typeof fallback === "string"
      ? fallback.replace(/\{\{(\w+)\}\}/g, (_, name) => String(values?.[name] ?? ""))
      : key
  return { useTranslation: () => ({ t }) }
})

const base = "/api/v1/watchlists/smart-folders"
const currentWatchlistScope = { mode: "selected", watchlist_uids: ["w1"] }
const allSourcesScope = { mode: "all" }
const health = { state: "completed", complete: true, processed: 3, total: 3 }
const reason = { field: "title", operator: "contains", truth: true, path: [], issue: null }
const folder = {
  uid: "folder-a", revision: 2, name: "Research", scope: allSourcesScope, unread: 0,
  rule: { type: "predicate", field: reason.field, operator: reason.operator, value: "science" },
  history: { mode: "all" }, grouping: "exact", health, scope_version: 4
}
const updating = {
  ...folder, uid: "folder-b", name: "Space", health: { ...health, state: "running", complete: false }
}
const article = (uid: string) => ({
  uid, source_uid: uid, title: "Story " + uid, source_name: "Feed " + uid, summary: "Summary " + uid,
  shared_read: false, reviewed: false, is_read: false, reasons: [reason], url: "https://example.org/" + uid
})
const group = (uid: string, copies = [article(uid)]) => ({
  uid, version: "opaque+version", representative: copies[0], copies, reasons: [reason],
  copy_count: copies.length, unread: true, next_cursor: null
})
const page = {
  groups: [group("a", [article("a"), article("b")]), group("c")],
  revision: 2, unread: 2, page_token: "first+page", next_cursor: "another?cursor", health, scope_version: 4
}

const saveView = vi.fn()
const savedScopes: unknown[] = []
let folders: (typeof folder)[] = []
const responses = async ({ method, path, body }: { method: string; path: string; body?: Record<string, unknown> }) => {
  if (path === base + "/capabilities") return { reader_ready: true, enabled: true, unavailable_fields: ["author", "language", "categories"] }
  if (path === base + "/selectors") return {
    watchlists: [{ id: 1, uid: "w1", name: "Science" }], groups: [{ id: 1, uid: "g1", name: "Journals" }],
    sources: [{ id: 7, uid: "a", name: "Feed A" }, { id: 8, uid: "b", name: "Feed B" }]
  }
  if (path === base && method === "POST") {
    savedScopes.push(body?.scope)
    const saved = { ...folder, ...body, uid: "created-" + savedScopes.length }
    folders = [...folders, saved]
    return saved
  }
  if (path === base) return { folders }
  if (path.startsWith(base) && path.includes("/items?")) return page
  if (path.endsWith("/read-selections")) return {
    selection_id: "frozen", group_count: 1, entry_count: body?.selection === "entry" ? 1 : 2, article_count: 1,
    skipped_count: 0, feeds: [{ uid: "b", name: "Feed b" }]
  }
  if (path.endsWith("/read-actions")) return { changed: ["b"], unchanged: [], skipped: [], pending: [], failed: [] }
  if (path.endsWith("/reading-sync")) return { mode: "unified", version: 1, reader_ready: true }
  if (path.endsWith("/item-views") && method !== "GET") saveView()
  if (path.includes("/items/smart-counts")) return { all: 60, unread: 3, reviewed: 1 }
  if (path.includes("/sources?")) return { items: [{ id: 7, name: "Feed A" }], total: 1 }
  if (path.includes("/items?")) return { items: [{
    ...article("a"), id: 12, source_id: 7, reader_ready: true, reader_eligible: true,
    status: "ingested", created_at: "2026-12-01T00:00:00Z"
  }], total: 60 }
  return { items: [], total: 0 }
}

const openFolder = async (name = "Research") => {
  fireEvent.click(await screen.findByText(name))
}
const createFolder = async (name: string) => {
  fireEvent.click(await screen.findByText("New Smart Folder"))
  const dialog = within(await screen.findByRole("dialog"))
  fireEvent.change(dialog.getByLabelText("Folder name"), { target: { value: name } })
  fireEvent.change(dialog.getByLabelText("Topic"), { target: { value: "laboratory" } })
  fireEvent.click(dialog.getByText("Save folder"))
  await screen.findByRole("heading", { name })
}

const renderTopics = () => {
  useWatchlistsStore.getState().setSelectedWatchlistId(null)
  return render(<SmartFolderReader globalOnly>{() => null}</SmartFolderReader>)
}

describe("Smart Folder reader", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    useWatchlistsStore.getState().resetStore()
    useWatchlistsStore.getState().setSelectedWatchlistId(1)
    folders = [folder, updating]
    savedScopes.length = 0
    request.mockImplementation(responses)
  })

  it("restores the previous source and keeps Saved Views separate", { timeout: 30000 }, async () => {
    render(<ItemsTab />)
    fireEvent.click(await screen.findByTestId("watchlists-items-source-row-7"))
    fireEvent.change(screen.getByPlaceholderText("Search updates..."), { target: { value: "temporary" } })
    await waitFor(() => expect(request.mock.calls.some(([{ path }]) =>
      path.includes("/items?") && new URL(path, "https://local.test").searchParams.get("q") === "temporary"
    )).toBe(true))
    fireEvent.click(await screen.findByText("2", { selector: "li[title] > a" }))
    await waitFor(() => expect(screen.getByTitle("2")).toHaveClass("ant-pagination-item-active"))
    await createFolder("Local")
    expect(screen.queryByText("Save view")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "All sources" }))
    await createFolder("Global")
    await act(async () => { window.dispatchEvent(new Event("tldw:reader-changed")) })
    request.mockClear()
    fireEvent.click(screen.getByRole("button", { name: "Science" }))
    expect(await screen.findByPlaceholderText("Search updates...")).toHaveValue("temporary")
    expect(useWatchlistsStore.getState().itemsSelectedSourceId).toBe(7)
    await waitFor(() => expect(request.mock.calls.some(([{ path }]) => {
      const params = new URL(path, "https://local.test").searchParams
      return path.includes("/items?") && params.get("page") === "2" && params.get("q") === "temporary" &&
        params.get("source_id") === "7" && params.get("watchlist_id") === "1"
    })).toBe(true))
    expect(savedScopes).toEqual([currentWatchlistScope, allSourcesScope])
    expect(saveView).not.toHaveBeenCalled()
  })

  it("bypasses a coalesced pre-save list when refreshing a new folder", { timeout: 20000 }, async () => {
    const initial = folders
    let release!: () => void
    const pending = new Promise<{ folders: typeof folders }>((resolve) => {
      release = () => resolve({ folders: initial })
    })
    let staleSignal: AbortSignal | undefined
    let calls = 0
    request.mockImplementation((req) => {
      if (req.path === base && req.method === "GET") {
        calls++
        if (calls === 2) {
          staleSignal = req.abortSignal
          return pending
        }
        // The real proxy reuses in-flight GETs by path unless the effect carries a signal.
        if (calls === 3 && !req.abortSignal) return pending
      }
      return responses(req)
    })
    renderTopics()
    await screen.findByText("Research")
    act(() => { window.dispatchEvent(new Event("tldw:reader-changed")) })
    await waitFor(() => expect(calls).toBe(2))
    await createFolder("Saved during refresh")
    await act(async () => { release() })
    expect(screen.queryByText("This folder is unavailable.")).toBeNull()
    expect(staleSignal?.aborted).toBe(true)
    expect(screen.getByRole("heading", { name: "Saved during refresh" })).toBeInTheDocument()
  })

  it("drops owner data and cancels an old page on an account or server change", { timeout: 15000 }, async () => {
    type Config = { serverUrl: string; authMode: "single-user"; apiKey: string }
    let listener: ((change: { oldValue: Config; newValue: Config }) => void) | undefined
    const storage = safeStorage.createSafeStorage()
    vi.spyOn(storage, "watch").mockImplementation((map) => {
      listener = (change) => map.tldwConfig(change, "local" as StorageAreaName)
      return true
    })
    vi.spyOn(storage, "unwatch").mockImplementation(() => true)
    vi.spyOn(safeStorage, "createSafeStorage").mockReturnValue(storage)
    let release!: (value: typeof page) => void
    let previous: AbortSignal | undefined
    request.mockImplementation((req) => {
      if (req.path.includes("/folder-a/items?")) {
        previous = req.abortSignal
        return new Promise((resolve) => { release = resolve })
      }
      return responses(req)
    })
    renderTopics()
    await openFolder()
    await waitFor(() => expect(release).toBeDefined())
    expect(listener).toBeDefined()
    const initial: Config = { serverUrl: "https://one.test", apiKey: "fixture-a", authMode: "single-user" }
    const next = { ...initial, apiKey: "fixture-b" }
    folders = [updating]
    await act(async () => { listener!({ oldValue: initial, newValue: next }); release(page) })
    expect(previous?.aborted).toBe(true)
    expect(useWatchlistsStore.getState().readerContext.kind).toBe("source")
    expect(screen.queryByText("Research")).toBeNull()
    expect(screen.queryByText("Summary c")).toBeNull()
    expect(await screen.findByText("Space")).toBeInTheDocument()
    folders = []
    await act(async () => { listener!({ oldValue: next, newValue: { ...next, serverUrl: "https://two.test" } }) })
    expect(screen.queryByText("Space")).toBeNull()
  })

  it.each([false, true])("abandons All filtered when opening a folder from global=%s", { timeout: 15000 }, async (globalOnly) => {
    let finish!: () => void
    request.mockImplementation(async (req) => {
      if (req.path.includes("size=200") && req.path.includes("include_alert_summary=false")) {
        await new Promise<void>((resolve) => { finish = resolve })
        return { items: [{ ...article("a"), reader_ready: true, reader_eligible: true }], total: 1 }
      }
      return responses(req)
    })
    render(<ItemsTab globalOnly={globalOnly} />)
    await screen.findByTestId("watchlists-item-row-12")
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))
    await waitFor(() => expect(finish).toBeDefined())
    await openFolder()
    await act(async () => { finish() })
    expect(request.mock.calls.some(([req]) => req.path.endsWith("/read-selections"))).toBe(false)
    expect(request.mock.calls.some(([req]) => req.path.endsWith("/read-actions"))).toBe(false)
  })

  it("invalidates completed and pending preview totals after reading settings change", { timeout: 20000 }, async () => {
    let preference = { mode: "unified", version: 1, reader_ready: true }
    let release!: () => void
    let finishSetting!: () => void
    const sample = {
      matched: 1, processed: 1, total: 1, pending: 0, added: 1, removed: 0, unchanged: 0,
      unread_sources: 1, unread_articles: 1, unresolved_articles: 0, protected_sources: 0,
      protected_articles: 0, results: []
    }
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/reading-sync")) {
        if (req.method === "PUT") {
          if (preference.version === 2) await new Promise<void>((resolve) => { finishSetting = resolve })
          preference = { ...preference, mode: req.body.mode, version: preference.version + 1 }
        }
        return preference
      }
      if (req.path.endsWith("/preview?full=true")) {
        if (preference.version === 2) await new Promise<void>((resolve) => { release = resolve })
        return { sample, articles: [], operation_uid: "full", complete: false }
      }
      if (req.path.endsWith("/operations/full")) return {
        operation_uid: "full", state: "completed", preview: { ...sample, complete: true }
      }
      return responses(req)
    })
    renderTopics()
    await openFolder()
    fireEvent.click(await screen.findByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(dialog.getByText("Preview changes"))
    await dialog.findByText("Complete preview")
    fireEvent.click(dialog.getByText("Reading settings"))
    const toggle = await dialog.findByRole("switch", { name: "Unified reading" }, { timeout: 7000 })
    await waitFor(() => expect(toggle).toBeEnabled())
    fireEvent.click(toggle)
    await waitFor(() => expect(toggle).toHaveAttribute("aria-checked", "false"))
    expect(dialog.queryByText("Complete preview")).toBeNull()
    expect(dialog.queryByText("Read decisions also sync with verified Collections articles.")).toBeNull()
    fireEvent.click(dialog.getByText("Preview changes"))
    await waitFor(() => expect(release).toBeDefined())
    fireEvent.click(toggle)
    await waitFor(() => expect(finishSetting).toBeDefined())
    fireEvent.click(dialog.getByRole("button", { name: "Reading settings" }))
    await act(async () => { finishSetting() })
    await act(async () => { release() })
    expect(dialog.queryByText("Complete preview")).toBeNull()
    expect(dialog.getByText("Read decisions also sync with verified Collections articles.")).toBeInTheDocument()
  })

  it("distinguishes zero from partial counts and ignores a stale page", { timeout: 15000 }, async () => {
    let finish!: (value: typeof page) => void
    request.mockImplementation((req) => req.path.includes("/folder-a/items")
      ? new Promise((resolve) => { finish = resolve }) : responses(req))
    renderTopics()
    expect((await screen.findByText("Research")).closest("button")).toHaveAccessibleName(/Research.*0 unread/)
    expect(screen.getByText("Space").closest("button")).toHaveAccessibleName(/Space.*Updating/)
    expect(screen.getByText("Space").closest("button")).not.toHaveTextContent("0 unread")
    await openFolder()
    await waitFor(() => expect(finish).toBeDefined())
    await openFolder("Space")
    await screen.findByText("Summary c")
    await act(async () => finish({ ...page, groups: [group("stale")] }))
    expect(screen.queryByText("Story stale")).toBeNull()
    expect(screen.getByText("Summary c")).toBeVisible()
  })

  it.each([false, true])("destroys an open folder confirmation on owner change, navigated away=%s", async (away) => {
    type Config = { serverUrl: string; authMode: "single-user"; apiKey: string }
    const listeners = new Set<StorageCallbackMap>()
    const storage = safeStorage.createSafeStorage()
    vi.spyOn(storage, "watch").mockImplementation((map) => {
      listeners.add(map)
      return true
    })
    vi.spyOn(storage, "unwatch").mockImplementation((map) => listeners.delete(map))
    vi.spyOn(safeStorage, "createSafeStorage").mockReturnValue(storage)
    const initial: Config = { serverUrl: "https://one.test", apiKey: "fixture-a", authMode: "single-user" }
    const destroy = vi.fn()
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy }))
    const view = render(<React.StrictMode><ItemsTab globalOnly /></React.StrictMode>)
    await openFolder()
    await screen.findByText("Summary c")
    fireEvent.click(screen.getByText("2 copies"))
    const copy = within(await screen.findByRole("article", { name: "Story b" }))
    fireEvent.click(copy.getByText("Mark reviewed"))
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    if (away) view.unmount()
    await act(async () => {
      for (const { tldwConfig } of listeners) {
        tldwConfig({ oldValue: initial, newValue: { ...initial, apiKey: "fixture-b" } }, "local" as StorageAreaName)
      }
    })
    expect(destroy).toHaveBeenCalledOnce()
    await act(async () => { confirm.mock.calls[0][0].onOk?.() })
    expect(request.mock.calls.some(([req]) => req.path.endsWith("/read-actions"))).toBe(false)
    if (!away) view.unmount()
    expect(listeners.size).toBe(0)
  })

  it("loads summaries together and reviews only the inspected copy across Watchlists", { timeout: 15000 }, async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    render(<ItemsTab globalOnly />)
    await openFolder()
    await screen.findByText("Summary c")
    expect(request.mock.calls.filter(([req]) => req.path.includes("/folder-a/"))).toHaveLength(1)
    fireEvent.click(screen.getByText("2 copies"))
    const copy = within(await screen.findByRole("article", { name: "Story b" }))
    expect(copy.getByRole("link")).toHaveAttribute("href", "https://example.org/b")
    fireEvent.click(copy.getByText("Mark reviewed"))
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    expect(confirm.mock.calls[0][0].content).toContain("Feed entries (1)")
    expect(confirm.mock.calls[0][0].content).toContain("Folder articles (1)")
    expect(confirm.mock.calls[0][0].content).toContain("Feed b")
    expect(request).toHaveBeenCalledWith(expect.objectContaining({ body: {
      origin: "folder", folder_uid: folder.uid, revision: 2, selection: "entry", ids: ["b"], action: "review"
    } }))
    await act(async () => { confirm.mock.calls[0][0].onOk?.() })
    expect(request).toHaveBeenCalledWith(expect.objectContaining({ body: {
      folder_uid: folder.uid, operation_id: expect.any(String), selection_id: "frozen", action: "review"
    } }))
    expect(screen.queryByText("Select a Watchlist first")).toBeNull()
    await waitFor(() => expect(screen.getByRole("article", { name: "Story b" })).toHaveFocus())
  })

  it.each([false, true])("reopens the inspected copy after keyboard review, removed=%s", { timeout: 15000 }, async (removed) => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    let changed = false
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/read-actions")) changed = true
      const version = changed ? "new" : "old"
      if (req.path.includes("/folder-a/items?")) return { ...page, groups: [{
        ...group("a"), version, copy_count: 2, next_cursor: "more+" + version
      }] }
      if (req.path.includes("/groups/a/copies?")) return {
        ...group("a", [article(changed && removed ? "d" : "b")]), version, copy_count: 2
      }
      return responses(req)
    })
    renderTopics()
    await openFolder()
    const heading = await screen.findByRole("article", { name: "Story a" })
    heading.focus()
    fireEvent.keyDown(heading, { key: " " })
    expect(confirm).not.toHaveBeenCalled()
    fireEvent.click(await screen.findByText("Load more copies"))
    const copy = await screen.findByRole("article", { name: "Story b" })
    copy.focus()
    fireEvent.keyDown(copy, { key: " " })
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    await act(async () => { confirm.mock.calls[0][0].onOk?.() })
    await waitFor(() => expect(request.mock.calls.some(([req]) => req.path.includes("cursor=more%2Bnew"))).toBe(true))
    const articles = screen.getAllByRole("article")
    await waitFor(() => expect(articles[removed ? 0 : 2]).toHaveFocus())
    expect(articles[2]).toHaveAccessibleName(removed ? "Story d" : "Story b")
  })

  it("shows the frozen article count in Watchlists-only confirmations", async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    request.mockImplementation(async (req) => req.path.endsWith("/read-selections") ? {
      selection_id: "frozen", group_count: 3, entry_count: 8, article_count: 0, skipped_count: 0, feeds: []
    } : responses(req))
    renderTopics()
    await openFolder()
    await screen.findByText("Summary c")
    fireEvent.click(screen.getAllByText("Mark read")[0])
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    expect(confirm.mock.calls[0][0].content).toContain("Folder articles (3) · Feed entries (8) · Collections articles (0)")
    await act(async () => { confirm.mock.calls[0][0].onCancel?.() })
  })

  it("keeps global entry points unavailable until both capability checks pass", async () => {
    request.mockResolvedValueOnce({ enabled: true, reader_ready: false })
    await act(async () => { renderTopics() })
    expect(screen.queryByText("New Smart Folder")).toBeNull()
    expect(request).toHaveBeenCalledTimes(1)
  })

  it("keeps a newer incomplete page provisional until the folder list catches up", async () => {
    request.mockImplementation(async (req) => req.path.includes("/folder-a/items")
      ? { ...page, groups: [], unread: 0, health: updating.health } : responses(req))
    renderTopics()
    await openFolder()
    await screen.findByText("Results are incomplete.")
    expect(screen.getByRole("button", { name: /Research.*Updating/ })).not.toHaveTextContent("0 unread")
    expect(screen.getByRole("status")).toHaveTextContent("Updating")
    expect(screen.getByRole("status")).not.toHaveTextContent("0 unread")
  })

  it("retries failed work, rebuilds and deletes only the observed revision", { timeout: 15000 }, async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    const failed = {
      ...folder, operation_uid: "failed-scan",
      health: { ...health, state: "failed", complete: false, retryable: true, reason_code: "worker_unavailable" }
    }
    folders = [failed]
    request.mockImplementation((req) => {
      if (req.method === "DELETE") folders = []
      if (req.path.endsWith("/retry")) folders = [folder]
      return responses(req)
    })
    renderTopics()
    await openFolder()
    fireEvent.click(await screen.findByText("Retry"))
    await waitFor(() => expect(request).toHaveBeenCalledWith({
      method: "POST", path: base + "/operations/failed-scan/retry"
    }))
    await waitFor(() => expect(screen.queryByText("Retry")).toBeNull())
    fireEvent.click(screen.getByText("Rebuild"))
    await waitFor(() => expect(request).toHaveBeenCalledWith({ method: "POST", path: base + "/folder-a/rebuild" }))
    fireEvent.click(screen.getByText("Delete folder"))
    expect(request.mock.calls.some(([req]) => req.method === "DELETE")).toBe(false)
    await act(async () => { await confirm.mock.calls[0][0].onOk?.() })
    expect(request).toHaveBeenCalledWith({ method: "DELETE", path: base + "/folder-a?expected_revision=2" })
    expect(request.mock.calls.some(([req]) => req.path.endsWith("/read-actions"))).toBe(false)
  })

  it("builds nested rules and converts a local history window to UTC", { timeout: 20000 }, async () => {
    renderTopics()
    fireEvent.click(await screen.findByText("New Smart Folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.change(dialog.getByLabelText("Folder name"), { target: { value: "Fieldwork" } })
    fireEvent.change(dialog.getByLabelText("Topic"), { target: { value: "climate" } })
    fireEvent.click(dialog.getByText("Add condition"))
    fireEvent.change(dialog.getAllByLabelText("Condition value")[1], { target: { value: "sponsored" } })
    fireEvent.click(dialog.getAllByText("Exclude")[1])
    fireEvent.mouseDown(dialog.getByLabelText("History"))
    fireEvent.click(await screen.findByText("Date range"))
    expect(dialog.getByText("Save folder").closest("button")).toBeDisabled()
    const start = "2026-02-01T10:00"
    const end = "2026-05-01T16:30"
    fireEvent.change(dialog.getByLabelText("Start (inclusive)"), { target: { value: start } })
    fireEvent.change(dialog.getByLabelText("End (exclusive)"), { target: { value: end } })
    fireEvent.click(dialog.getByText("Save folder"))
    await waitFor(() => expect(request).toHaveBeenCalledWith({
      method: "POST", path: base, body: expect.objectContaining({
        scope: allSourcesScope, history: {
          mode: "range", start: new Date(start).toISOString(), end: new Date(end).toISOString()
        },
        rule: { type: "group", operator: "and", children: [
          { ...folder.rule, value: "climate" },
          { type: "group", operator: "not", children: [{ ...folder.rule, value: "sponsored" }] }
        ] }
      })
    }))
  })

  it("moves focus by keyboard, preserves unreviewed after read and restores focus on return", { timeout: 15000 }, async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    let read = false
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/read-actions")) read = true
      if (read && req.path.includes("/folder-a/items")) return {
        ...page, groups: [group("c", [{ ...article("c"), is_read: true, shared_read: true }])]
      }
      return responses(req)
    })
    renderTopics()
    await openFolder()
    const first = await screen.findByRole("article", { name: "Story a" })
    const second = screen.getByRole("article", { name: "Story c" })
    first.focus()
    fireEvent.keyDown(first, { key: "j" })
    expect(second).toHaveFocus()
    const button = within(second).getByText("Mark read")
    fireEvent.keyDown(button, { key: " " })
    expect(confirm).not.toHaveBeenCalled()
    fireEvent.click(button)
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    await act(async () => { confirm.mock.calls[0][0].onOk?.() })
    const item = await screen.findByRole("article", { name: "Story c" })
    expect(item).toHaveTextContent("Read · Needs review")
    await waitFor(() => expect(item).toHaveFocus())
    fireEvent.keyDown(item, { key: " " })
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(2))
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      body: expect.objectContaining({ selection: "entry", ids: ["c"], action: "review" })
    }))
    await act(async () => { confirm.mock.calls[1][0].onCancel?.() })
    fireEvent.click(screen.getByText("Back"))
    await waitFor(() => expect(screen.getByRole("button", { name: "All sources" })).toHaveFocus())
  })

  it("restores focus on page two with fresh cursors and clears the old selection", async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    let changed = false
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/read-actions")) changed = true
      if (req.path.includes("/folder-a/items?")) {
        if (!req.path.includes("cursor=")) return { ...page, next_cursor: changed ? "new" : "old" }
        if (changed && !req.path.endsWith("cursor=new")) throw { status: 409 }
        return { ...page, next_cursor: null, groups: [group("later", [{ ...article("later"), reviewed: changed }])] }
      }
      return responses(req)
    })
    renderTopics()
    await openFolder()
    fireEvent.click(await screen.findByText("Next"))
    const later = await screen.findByRole("article", { name: "Story later" })
    fireEvent.click(within(later).getByRole("checkbox"))
    fireEvent.click(within(later).getByText("Mark reviewed"))
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    await act(async () => { confirm.mock.calls[0][0].onOk?.() })
    await waitFor(() => expect(screen.getByRole("article", { name: "Story later" })).toHaveFocus())
    expect(screen.getByRole("checkbox")).not.toBeChecked()
    expect(screen.getByText("Previous").closest("button")).toBeEnabled()
  })

  it("sends only observed group and page tokens and preserves the filter across opaque cursors", { timeout: 15000 }, async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    renderTopics()
    await openFolder()
    const first = await screen.findByRole("article", { name: "Story a" })
    fireEvent.click(within(first).getByText("Mark read"))
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      body: { origin: "folder", action: "read", folder_uid: folder.uid, revision: 2,
        selection: "group", group_uid: "a", group_version: "opaque+version" }
    }))
    await act(async () => { confirm.mock.calls[0][0].onCancel?.() })
    fireEvent.click(screen.getAllByText("Mark unread")[0])
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(2))
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      body: { origin: "folder", action: "unread", folder_uid: folder.uid, revision: 2,
        selection: "page", page_token: "first+page" }
    }))
    await act(async () => { confirm.mock.calls[1][0].onCancel?.() })
    fireEvent.click(screen.getAllByText("Unread")[0])
    fireEvent.click(await screen.findByText("Next"))
    await waitFor(() => expect(request).toHaveBeenCalledWith({
      method: "GET", path: base + "/folder-a/items?limit=50&unread_only=true&cursor=another%3Fcursor",
      abortSignal: expect.any(AbortSignal)
    }))
    expect(request.mock.calls.some(([{ path }]) => path.endsWith("/read-actions"))).toBe(false)
  })

  it("ignores stale search results, tests one article and shows the complete operation diff", { timeout: 30000 }, async () => {
    const sample = {
      matched: 1, processed: 1, total: 120, pending: 0, added: 1, removed: 0, unchanged: 0,
      unread_sources: 1, unread_articles: 1, unresolved_articles: 0, protected_sources: 0, protected_articles: 0,
      results: [{ entry_uid: "a", truth: true, reasons: [reason] }]
    }
    let release!: (response: unknown) => void
    request.mockImplementation(async (req) => {
      if (req.path.includes("q=old")) return new Promise((resolve) => { release = resolve })
      if (req.path.startsWith(base + "/preview")) return {
        articles: [article("a")], sample, complete: false, operation_uid: req.path.includes("full=true") ? "full" : null
      }
      if (req.path.endsWith("/operations/full")) return {
        operation_uid: "full", state: "completed",
        preview: { ...sample, processed: 120, matched: 70, group_count: 51, unread_groups: 34,
          added: 40, removed: 12, unchanged: 30, complete: true, results: [] }
      }
      if (req.method === "PATCH") return { ...folder, ...req.body }
      return responses(req)
    })
    renderTopics()
    await openFolder()
    fireEvent.click(await screen.findByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    const search = dialog.getByLabelText("Find an article")
    fireEvent.mouseDown(search)
    fireEvent.change(search, { target: { value: "old" } })
    await waitFor(() => expect(release).toBeDefined())
    fireEvent.change(search, { target: { value: "new" } })
    const option = await screen.findByText("Story a · Feed A")
    await act(async () => release({
      items: [{ ...article("old"), source_id: 7, reader_ready: true, reader_eligible: true }]
    }))
    expect(screen.queryByText("Story old · Feed A")).toBeNull()
    fireEvent.click(option)
    fireEvent.click(dialog.getByText("Test rule"))
    await dialog.findByText("Partial sample")
    expect(request).toHaveBeenCalledWith(expect.objectContaining({ method: "POST", path: base + "/preview?entry_uid=a" }))
    expect(request.mock.calls.some(([req]) => req.path.includes("/operations/"))).toBe(false)
    fireEvent.click(dialog.getByText("Preview changes"))
    await dialog.findByText("Complete preview")
    expect(dialog.getByRole("status")).toHaveTextContent("40 added · 12 removed · 30 unchanged")
    expect(dialog.getByRole("status")).toHaveTextContent("51 groups · 34 unread")
    fireEvent.change(dialog.getByLabelText("Topic"), { target: { value: "biology" } })
    expect(dialog.queryByText("Complete preview")).toBeNull()
    fireEvent.click(dialog.getByText("Save folder"))
    await waitFor(() => expect(request).toHaveBeenCalledWith({
      method: "PATCH", path: base + "/folder-a?expected_revision=2",
      body: { uid: folder.uid, name: folder.name, scope: allSourcesScope, history: { mode: "all" },
        grouping: "exact", rule: { ...folder.rule, value: "biology" } }
    }))
  })
})
