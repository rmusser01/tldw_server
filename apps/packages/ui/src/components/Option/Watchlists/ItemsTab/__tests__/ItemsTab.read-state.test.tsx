// @vitest-environment jsdom

import React from "react"
import type { StorageAreaName } from "@plasmohq/storage"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { Modal, message } from "antd"
import { act, fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { ItemsTab } from "../ItemsTab"
import { ReadingSettings } from "../../SettingsTab/SettingsTab"
import { ArticleReadActions, articleIdentifiers } from "../../shared/ReaderActions"
import { ReadingItemDetail } from "../../../Collections/ReadingList/ReadingItemDetail"
import { useCollectionsStore } from "@/store/collections"
import { useWatchlistsStore } from "@/store/watchlists"
import * as safeStorage from "@/utils/safe-storage"

const request = vi.hoisted(() => vi.fn())
const api = vi.hoisted(() => ({
  getReadingItem: vi.fn(),
  getHighlights: vi.fn(async () => []),
  listReadingItemNoteLinks: vi.fn(async () => []),
  updateReadingItem: vi.fn()
}))
vi.mock("@/hooks/useTldwApiClient", () => ({ useTldwApiClient: () => api }))
vi.mock("../../shared", () => ({}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("react-i18next", () => {
  const t = (key: string, fallback?: string, values?: Record<string, unknown>) =>
    typeof fallback === "string"
      ? fallback.replace(/\{\{(\w+)\}\}/g, (_, name) => String(values?.[name] ?? ""))
      : key
  return { useTranslation: () => ({ t }) }
})

const entry = {
  id: 101,
  reader_ready: true,
  reader_eligible: true,
  uid: "abcd0000-0000-4000-8000-000000000001",
  run_id: 1,
  job_id: 1,
  source_id: 1,
  title: "Automatically filed",
  status: "ingested",
  is_read: true,
  reviewed: false,
  read_version: 2,
  review_version: 0,
  tags: [],
  created_at: "2026-02-18T08:20:00Z"
}

describe("independent reader decisions", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    useWatchlistsStore.getState().resetStore()
    const item = { ...entry }
    request.mockImplementation(async ({ path, body }) => {
      if (path.endsWith("/read-selections")) {
        return { selection_id: "snapshot", entry_count: 1, article_count: 0, skipped_count: 0, feeds: [] }
      }
      if (path.endsWith("/read-actions")) {
        if (body.action === "review") item.reviewed = true
        if (body.action === "unread") item.is_read = false
        return { changed: [entry.uid], unchanged: [], skipped: [], pending: [], failed: [] }
      }
      if (path.includes("/items/smart-counts")) return { all: 1, unread: 0, reviewed: 0 }
      if (path.includes("/items?")) return { items: [{ ...item }], total: 1 }
      return { items: [], total: 0 }
    })
  })

  it.each([
    ["unified", "watchlists_only"],
    ["watchlists_only", "unified"]
  ])("changes only the account preference from %s", async (mode, nextMode) => {
    request.mockResolvedValueOnce({ mode, version: 5, reader_ready: true }).mockResolvedValueOnce({ mode: nextMode, version: 6, reader_ready: true })
    render(<ReadingSettings />)
    const toggle = await screen.findByRole("switch", { name: "Unified reading" })
    await waitFor(() => expect(toggle).toBeEnabled())
    expect(toggle).toHaveAttribute("aria-checked", String(mode === "unified"))
    fireEvent.click(toggle)
    await waitFor(() => expect(toggle).toHaveAttribute("aria-checked", String(nextMode === "unified")))
    expect(request.mock.calls).toEqual([
      [{ method: "GET", path: "/api/v1/watchlists/reading-sync", abortSignal: expect.any(AbortSignal) }],
      [{ method: "PUT", path: "/api/v1/watchlists/reading-sync", body: { mode: nextMode, version: 5 } }]
    ])
  })

  it("does not enable the account switch until cutover completes", async () => {
    request.mockResolvedValueOnce({ mode: "unified", version: 0, reader_ready: false })
    render(<ReadingSettings />)
    await screen.findByText("Reading synchronization is unavailable until setup finishes.")
    expect(screen.getByRole("switch")).toBeDisabled()
    expect(request).toHaveBeenCalledTimes(1)
  })

  it.each(["notes", "read"])("merges note and read updates when %s finishes last", { timeout: 20000 }, async (last) => {
    const article = {
      id: "8", uid: "article-8", title: "Read while editing", status: "saved",
      favorite: false, tags: [], notes: "", read_version: 3, is_read: false
    }
    useCollectionsStore.getState().resetStore()
    useCollectionsStore.getState().openItemDetail(article.id)
    let save!: () => void
    let refresh!: (value: typeof article) => void
    api.updateReadingItem.mockReturnValueOnce(new Promise<void>((resolve) => { save = resolve }))
    api.getReadingItem.mockResolvedValueOnce(article).mockReturnValueOnce(
      new Promise<typeof article>((resolve) => { refresh = resolve })
    )
    render(<ReadingItemDetail />)
    fireEvent.click(await screen.findByText("Notes"))
    fireEvent.click(await screen.findByText("Add Notes"))
    fireEvent.change(screen.getByPlaceholderText("Add your notes..."), { target: { value: "Edited" } })
    fireEvent.click(screen.getByText("Save"))
    await waitFor(() => expect(api.updateReadingItem).toHaveBeenCalledWith("8", { notes: "Edited" }))
    window.dispatchEvent(new Event("tldw:reader-changed"))
    const read = () => refresh({ ...article, read_version: 4, is_read: true })
    await act(async () => { if (last === "notes") read(); else save() })
    await act(async () => { if (last === "notes") save(); else read() })
    expect(useCollectionsStore.getState().currentItem).toMatchObject({
      notes: "Edited", is_read: true, read_version: 4
    })
  })

  it("uses the stable article and content ID even if media ID names another article", () => {
    const items = [
      { id: "42", content_item_id: "8", media_id: "42", uid: "article-8" },
      { id: "43", content_item_id: "42", media_id: "43", uid: "article-42" }
    ]
    expect(articleIdentifiers(items, ["42"])).toEqual({ item_ids: ["8"], item_uids: { 8: "article-8" } })
    expect(() => articleIdentifiers([{ id: "42", media_id: "42" }], ["42"])).toThrow("Missing content item ID")
  })

  it("opens the live linked filing in Collections and refreshes its attribution after undo", async () => {
    const row = { folder_uid: "topic", folder_name: "Research", batch_uid: "first" }
    const article = {
      id: "8", uid: "article-8", title: "Linked story", status: "saved", favorite: false, tags: [],
      read_version: 3, is_read: true, automatic_filings: [row]
    }
    const batch = {
      ...row, uid: row.batch_uid, source_count: 2, article_count: 1, target_count: 3, skipped_count: 0,
      pending_count: 0, affected: [], created_at: "2026-01-01T00:00:00Z", revision: 1, undone: false
    }
    useCollectionsStore.getState().resetStore()
    useCollectionsStore.getState().openItemDetail(article.id)
    api.getReadingItem.mockResolvedValueOnce(article).mockResolvedValue({
      ...article, read_version: 4, is_read: false, automatic_filings: []
    })
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/undo")) {
        batch.undone = true
        return { changed: ["article-8"], unchanged: [], skipped: [], pending: [], failed: [] }
      }
      return { ...batch }
    })
    render(<ReadingItemDetail />)
    await screen.findByText("Automatically filed · Research")
    fireEvent.click(screen.getByText("Review and undo filing"))
    fireEvent.click(await screen.findByText("Undo filing"))
    await screen.findByText("Filing undone")
    expect(screen.queryByText("Automatically filed · Research")).toBeNull()
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/watchlists/smart-folders/topic/filing/first/undo", abortSignal: expect.any(AbortSignal)
    }))
  })

  it("cancels the Collections filing inspector when the connection changes owner", async () => {
    type Config = { serverUrl: string; authMode: "single-user"; apiKey: string }
    let changeOwner!: (change: { oldValue: Config; newValue: Config }) => void
    const storage = safeStorage.createSafeStorage()
    vi.spyOn(storage, "watch").mockImplementation((map) => {
      changeOwner = (change) => map.tldwConfig(change, "local" as StorageAreaName)
      return true
    })
    vi.spyOn(storage, "unwatch").mockImplementation(() => true)
    vi.spyOn(safeStorage, "createSafeStorage").mockReturnValue(storage)
    useCollectionsStore.getState().resetStore()
    useCollectionsStore.getState().openItemDetail("8")
    api.getReadingItem.mockResolvedValueOnce({
      id: "8", uid: "article-8", title: "Linked story", status: "saved", favorite: false, tags: [],
      read_version: 3, is_read: true,
      automatic_filings: [{ folder_uid: "topic", folder_name: "Research", batch_uid: "first" }]
    })
    let finish!: () => void
    request.mockImplementation(() => new Promise<void>((resolve) => { finish = resolve }))
    render(<ReadingItemDetail />)
    fireEvent.click(await screen.findByText("Review and undo filing"))
    await waitFor(() => expect(finish).toBeDefined())
    const signal = request.mock.calls[0][0].abortSignal
    const oldValue: Config = { serverUrl: "https://one.test", authMode: "single-user", apiKey: "first" }
    await act(async () => { changeOwner({ oldValue, newValue: { ...oldValue, apiKey: "next" } }) })
    expect(signal.aborted).toBe(true)
    await act(async () => { finish() })
    expect(useCollectionsStore.getState().currentItem).toBeNull()
    expect(screen.queryByText("Automatically filed · Research")).toBeNull()
    expect(screen.queryByText("Filing history")).toBeNull()
  })

  it("generates a v4 operation ID on self-hosted HTTP origins without randomUUID", async () => {
    vi.stubGlobal("crypto", { getRandomValues: crypto.getRandomValues.bind(crypto) })
    request.mockResolvedValueOnce({
      selection_id: "verified", entry_count: 0, article_count: 1, skipped_count: 0, feeds: []
    }).mockResolvedValueOnce({
      changed: ["article-8"], unchanged: [], skipped: [], pending: [], failed: []
    })
    render(<ArticleReadActions articles={[{ uid: "article-8" }]} />)
    fireEvent.click(screen.getByText("Mark unread"))
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
    expect(request.mock.calls[1][0].body.operation_id).toMatch(
      /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i
    )
  })

  it("confirms verified copies in the detail editor and reloads unchanged read intent", { timeout: 30000 }, async () => {
    const article = {
      id: "8", uid: "article-8", media_id: "42", title: "Archived article", tags: [],
      status: "archived", favorite: true, read_version: 3, is_read: true, read_at: "2026-02-18T08:20:00Z"
    }
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    const warning = vi.spyOn(message, "warning").mockImplementation(vi.fn())
    useCollectionsStore.getState().resetStore()
    useCollectionsStore.getState().openItemDetail(article.id)
    api.getReadingItem.mockResolvedValueOnce(article).mockResolvedValue({ ...article, read_version: 4 })
    request.mockResolvedValueOnce({
      selection_id: "verified", entry_count: 2, article_count: 1, skipped_count: 1,
      feeds: [{ uid: "a", name: "Feed A" }, { uid: "b", name: "Feed B" }]
    }).mockResolvedValueOnce({
      changed: [], unchanged: [article.uid], skipped: ["missing"], pending: ["queued"], failed: ["failed"]
    })
    render(<ReadingItemDetail />)
    fireEvent.click(await screen.findByText("Mark read"))
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    expect(request).toHaveBeenCalledTimes(1)
    expect(request.mock.calls[0][0].body).toEqual({ action: "read", origin: "collections", ids: [article.uid] })
    const modal = confirm.mock.calls[0][0]
    expect(modal.content).toBe("Feed entries (2) · Collections articles (1) · Skipped links (1) · Feed A, Feed B")
    await act(async () => { modal.onOk?.() })
    expect(request.mock.calls[1][0].body).toEqual({
      action: "read", selection_id: "verified", operation_id: expect.any(String)
    })
    expect(warning).toHaveBeenCalledWith("1 skipped, 1 pending, 1 failed.")
    expect(api.updateReadingItem).not.toHaveBeenCalled()
    expect(useCollectionsStore.getState().currentItem).toEqual({ ...article, read_version: 4 })
  })

  it.each(["preview", "confirm", "response"])("fences Collections %s on owner change", async (phase) => {
    type Config = { serverUrl: string; authMode: "single-user"; apiKey: string }
    let listener!: (change: { oldValue: Config; newValue: Config }) => void
    const storage = safeStorage.createSafeStorage()
    vi.spyOn(storage, "watch").mockImplementation((map) => {
      listener = (change) => map.tldwConfig(change, "local" as StorageAreaName)
      return true
    })
    vi.spyOn(storage, "unwatch").mockImplementation(() => true)
    vi.spyOn(safeStorage, "createSafeStorage").mockReturnValue(storage)
    const initial: Config = { serverUrl: "https://one.test", apiKey: "fixture-a", authMode: "single-user" }
    const destroy = vi.fn()
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy }))
    let release!: () => void
    const delayed = new Promise<void>((resolve) => { release = resolve })
    const complete = vi.fn()
    const warning = vi.spyOn(message, "warning").mockImplementation(vi.fn())
    request.mockImplementationOnce(async () => {
      if (phase === "preview") await delayed
      return { selection_id: "verified", entry_count: 2, article_count: 1, skipped_count: 0, feeds: [] }
    }).mockImplementationOnce(async () => {
      await delayed
      return { skipped: ["old"], pending: [], failed: [] }
    })
    render(<ArticleReadActions articles={[{ uid: "article-8" }]} onComplete={complete} />)
    fireEvent.click(screen.getByText("Mark unread"))
    if (phase !== "preview") await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    if (phase === "response") await act(async () => { confirm.mock.calls[0][0].onOk?.() })
    await act(async () => {
      listener({ oldValue: initial, newValue: { ...initial, serverUrl: "https://two.test" } })
      release()
    })
    if (phase === "preview") expect(confirm).not.toHaveBeenCalled()
    if (phase === "confirm") {
      expect(destroy).toHaveBeenCalledOnce()
      await act(async () => { confirm.mock.calls[0][0].onOk?.() })
    }
    expect(request).toHaveBeenCalledTimes(phase === "response" ? 2 : 1)
    expect(warning).not.toHaveBeenCalled()
    expect(complete).not.toHaveBeenCalled()
    request.mockReset()
  })

  it("never acts on a cancelled multi-copy confirmation", async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    request.mockResolvedValueOnce({
      selection_id: "verified", entry_count: 2, article_count: 1, skipped_count: 0, feeds: []
    })
    render(<ArticleReadActions articles={[{ uid: "article-8" }]} />)
    fireEvent.click(screen.getByText("Mark unread"))
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    await act(async () => { confirm.mock.calls[0][0].onCancel?.() })
    expect(request).toHaveBeenCalledTimes(1)
  })

  it("refreshes stale selections without resubmitting", async () => {
    const error = vi.spyOn(message, "error").mockImplementation(vi.fn())
    const refresh = vi.fn()
    window.addEventListener("tldw:reader-changed", refresh, { once: true })
    request.mockResolvedValueOnce({
      selection_id: "stale", entry_count: 0, article_count: 1, skipped_count: 0, feeds: []
    }).mockRejectedValueOnce({ status: 409 })
    render(<ArticleReadActions articles={[{ uid: "article-8" }]} />)
    fireEvent.click(screen.getByText("Mark unread"))
    await waitFor(() => expect(error).toHaveBeenCalledWith(expect.stringContaining("Check the refreshed values")))
    expect(request).toHaveBeenCalledTimes(2)
    expect(refresh).toHaveBeenCalledOnce()
  })

  it("drops checked updates when a refreshed row has a different UID at the same ID", async () => {
    render(<ItemsTab />)
    fireEvent.click(await screen.findByTestId("watchlists-item-select-101"))
    await waitFor(() => expect(screen.getByTestId("watchlists-items-mark-selected")).toBeEnabled())
    request.mockImplementation(async ({ path }) => path.includes("/items?")
      ? { items: [{ ...entry, title: "Replacement", uid: "new-entry" }], total: 1 }
      : { items: [], total: 0 })
    act(() => { window.dispatchEvent(new Event("tldw:reader-changed")) })
    await waitFor(() => expect(screen.getByTestId("watchlists-item-row-101")).toHaveTextContent("Replacement"))
    expect(screen.getByTestId("watchlists-item-select-101")).not.toBeChecked()
    expect(screen.queryByTestId("watchlists-items-mark-selected")).not.toBeEnabled()
  })

  it("shares the local midnight instant across badge requests and displayed rows", async () => {
    render(<ItemsTab />)
    fireEvent.click(await screen.findByTestId("watchlists-items-smart-feed-todayUnread"))
    await waitFor(() => {
      const paths = request.mock.calls.map(([req]) => new URL(req.path, "https://local.test"))
      const rows = paths.find((url) => url.pathname.endsWith("/items") && url.searchParams.has("since"))
      const counts = paths.filter((url) => url.pathname.endsWith("/smart-counts"))
      expect(rows?.searchParams.get("is_read")).toBe("false")
      expect(counts.length).toBeGreaterThanOrEqual(2)
      counts.forEach((url) => expect(url.searchParams.get("today_since")).toBe(rows?.searchParams.get("since")))
    })
  })

  it("drops delayed upgrade recovery data after the owner changes", async () => {
    type Config = { serverUrl: string; authMode: "single-user"; apiKey: string }
    let listener!: (change: { oldValue: Config; newValue: Config }) => void
    const storage = safeStorage.createSafeStorage()
    vi.spyOn(storage, "watch").mockImplementation((map) => {
      listener = (change) => map.tldwConfig(change, "local" as StorageAreaName)
      return true
    })
    vi.spyOn(storage, "unwatch").mockImplementation(() => true)
    vi.spyOn(safeStorage, "createSafeStorage").mockReturnValue(storage)
    const initial: Config = { serverUrl: "https://one.test", apiKey: "fixture-a", authMode: "single-user" }
    let release!: () => void
    let blocked = true
    request.mockImplementation(async ({ path }) => {
      if (path.includes("/reader-upgrade")) {
        await new Promise<void>((resolve) => { release = resolve })
        return {
          blocked: true, unresolved_groups: 0, unresolved_items: 1, history_acknowledged: false,
          groups: [], history: [{ uid: "old", title: "Old private article", created_at: "2020" }]
        }
      }
      if (path.includes("/items?")) {
        if (blocked) throw Object.assign(new Error("Review /reader-upgrade"), { status: 409 })
        return { items: [entry], total: 1 }
      }
      return { enabled: false, items: [], total: 0 }
    })
    render(<ItemsTab />)
    await waitFor(() => expect(release).toBeDefined())
    blocked = false
    await act(async () => {
      listener({ oldValue: initial, newValue: { ...initial, apiKey: "fixture-b" } })
      release()
    })
    expect(await screen.findByTestId("watchlists-item-row-101")).toBeVisible()
    expect(screen.queryByText("Old private article")).toBeNull()
  })

  it.each([false, true])("recovers Updates and checks folder availability after review (enabled %s)", async (enabled) => {
    useWatchlistsStore.setState({ selectedWatchlistId: 1 })
    const group = { source_uid: "feed", group_uid: "group", source_url: "https://one.test/rss", group_name: "News" }
    const history = [{ uid: "historical", title: "Archived story", status: "ingested", created_at: "2024-01-01" }]
    const watchlist = { source_uid: "feed", watchlist_uid: "list", source_url: "https://one.test/rss", watchlist_name: "Science" }
    let binds = 0
    let discards = 0
    let blocked = true
    request.mockImplementation(async ({ path, method, body }) => {
      if (path.endsWith("/smart-folders/capabilities")) return { enabled: enabled && !blocked, reader_ready: !blocked }
      if (path.endsWith("/smart-folders/selectors")) return {
        watchlists: [{ id: 1, uid: "list", name: "Science" }], groups: [], sources: []
      }
      if (path.endsWith("/smart-folders")) return { folders: [] }
      if (path.includes("/reader-upgrade")) {
        if (method === "POST" && body.decision === "bind") binds++
        if (method === "POST" && body.decision === "discard") discards++
        if (method === "POST" && body.decision === "acknowledge_history") blocked = false
        return {
          blocked, unresolved_groups: binds ? 0 : 1, unresolved_items: 1,
          watchlists: discards ? [] : [watchlist], unresolved_watchlists: discards ? 0 : 1,
          history_acknowledged: !blocked, groups: binds ? [] : [group], history
        }
      }
      if (path.includes("/items?")) {
        if (blocked) throw Object.assign(new Error("Review /reader-upgrade"), { status: 409 })
        return { items: [entry], total: 1 }
      }
      return { enabled: false, items: [], total: 0 }
    })
    render(<ItemsTab />)
    expect(await screen.findByText("Review historical Updates")).toBeVisible()
    expect(screen.queryByText("New Smart Folder")).toBeNull()
    expect(screen.getByText("Group links to review (1)")).toBeVisible()
    expect(screen.getByText("Historical Updates (1)")).toBeVisible()
    expect(screen.getByText("Archived story")).toBeVisible()
    expect(screen.queryByText("Mark read")).toBeNull()
    expect(screen.getByText("Watchlist links to review (1)")).toBeVisible()
    fireEvent.click(screen.getAllByRole("button", { name: "Link feed" })[0])
    await screen.findByText("Group links to review (0)")
    fireEvent.click(screen.getByRole("button", { name: "Discard link" }))
    await screen.findByText("Watchlist links to review (0)")
    fireEvent.click(screen.getByRole("button", { name: "Keep history read-only" }))
    expect(await screen.findByTestId("watchlists-item-row-101")).toBeVisible()
    if (enabled) expect(await screen.findByText("New Smart Folder")).toBeVisible()
    else expect(screen.queryByText("New Smart Folder")).toBeNull()
    expect(request.mock.calls.map(([req]) => req).filter((req) => req.method === "POST").map((req) => req.body)).toEqual([
      { decision: "bind", source_uid: "feed", group_uid: "group" },
      { decision: "discard", source_uid: "feed", watchlist_uid: "list" },
      { decision: "acknowledge_history", count: 1 }
    ])
  })

  it("keeps review available on an automatically cleared entry", { timeout: 60000 }, async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    expect(screen.getByRole("button", {name: "Mark reviewed"})).toBeEnabled()
    fireEvent.click(screen.getAllByText("Mark reviewed").at(-1)!)
    await screen.findByText("Remove review")
    fireEvent.click(screen.getByText("Mark unread"))
    await waitFor(() => {
      const commands = request.mock.calls.map(([request]) => request)
        .filter(({ path }) => path.includes("/read-"))
      expect(commands).toEqual(["review", "unread"].flatMap((action) => [
        {
          method: "POST", path: "/api/v1/watchlists/read-selections", abortSignal: expect.any(AbortSignal),
          body: { action, origin: "source", ids: [entry.uid] }
        },
        {
          method: "POST", path: "/api/v1/watchlists/read-actions", abortSignal: expect.any(AbortSignal),
          body: { action, selection_id: "snapshot", operation_id: expect.any(String) }
        }
      ]))
    })
    await waitFor(() => expect(screen.getByTestId("watchlists-item-row-101")).toHaveTextContent("Unread · Reviewed"))
  })
})
