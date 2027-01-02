// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useWatchlistsStore } from "@/store/watchlists"
import { AutomaticFiling, FilingInspector } from "../FilingHistory"
import { SmartFolderReader } from "../SmartFolderReader"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("react-i18next", () => {
  const t = (key: string, fallback?: string, values?: Record<string, unknown>) =>
    typeof fallback === "string"
      ? fallback.replace(/\{\{(\w+)\}\}/g, (_, name) => String(values?.[name] ?? ""))
      : key
  return { useTranslation: () => ({ t }) }
})

const base = "/api/v1/watchlists/smart-folders"
const filing = base + "/topic/filing"
const health = { state: "completed", complete: true, processed: 2, total: 2 }
const folder = {
  uid: "topic", name: "Research", revision: 2, rule_revision: 1, active_revision: 1, scope_version: 4,
  scope: { mode: "all" }, history: { mode: "all" }, health, pause: "none", grouping: "exact", unread: 1,
  file_on_match: true, independent: true,
  rule: { type: "predicate", field: "title", operator: "contains", value: "Science" }
}
const entry = {
  uid: "source", source_name: "Feed A", title: "Science weekly", shared_read: false, local_read: false,
  is_read: false, source_read: true, reasons: [], reviewed: false,
  automatic_filings: [{ folder_uid: "topic", folder_name: "Research", batch_uid: "first" }]
}
const copies = [entry, { ...entry, uid: "other", source_name: "Feed B", automatic_filings: [] }]
const scan = {
  ...health, state: "ready", scan_uid: "work", snapshot_uid: "snapshot", matched: 2, pending: 0,
  group_count: 1, unread_groups: 1, unread_sources: 2, unread_articles: 1, protected_sources: 1,
  protected_articles: 0, unresolved_articles: 0, estimated: false, results: [], expires_at: "2099-01-01T00:00:00Z"
}
const operation = { operation_uid: "work", folder_uid: "topic", mode: "preview", state: "completed", preview: scan }
const batch = {
  uid: "first", folder_uid: "topic", created_at: "2026-05-01T00:00:00Z", revision: 1,
  source_count: 2, article_count: 1, target_count: 4, skipped_count: 1, pending_count: 1, next_offset: 2,
  eligible: ["source"], pending: ["article"], skipped: {}, undone: false,
  affected: [{ uid: "source", kind: "source", source_name: "Feed A", title: "Science weekly" },
    { uid: "article", kind: "article", title: "Linked article" }]
}
const preference = { reader_ready: true, version: 1, mode: "unified" }
let saved = folder
let undone = false
const respond = async ({ method, path, body }: { method: string; path: string; body?: Record<string, unknown> }) => {
  if (path.endsWith("/capabilities")) return {
    enabled: true, reader_ready: true, independent: true, filing: true, unavailable_fields: []
  }
  if (path.endsWith("/selectors")) return { watchlists: [], groups: [], sources: [] }
  if (path.endsWith("/reading-sync")) return preference
  if (path === base) return { folders: [saved] }
  if (path.includes("/topic/items?")) return {
    revision: saved.revision, scope_version: 4, health: saved.health, page_token: "page", unread: 1,
    groups: [{ uid: "group", version: "1", representative: entry, copies, copy_count: 2, unread: true, reasons: [] }]
  }
  if (path.startsWith(filing + "/preview?")) return { ...operation, state: "queued", preview: null }
  if (path === base + "/operations/work") return operation
  if (path === base + "/preview?full=true") return { sample: scan, articles: [], operation_uid: "work" }
  if (path === filing && method === "POST") return batch
  if (path.startsWith(filing + "/first/undo")) {
    undone = true
    return { changed: ["source"], unchanged: [], pending: [], skipped: ["other"], failed: [] }
  }
  if (path.startsWith(filing + "/first")) return path.includes("offset=2")
    ? { ...batch, undone, next_offset: null, skipped: { other: "protected" }, affected: [
      { uid: "other", kind: "source", title: "Protected copy", source_name: "Feed B" },
      { uid: "extra", kind: "source", title: "Later copy", source_name: "Feed C" }
    ] }
    : { ...batch, undone, pending_count: undone ? 0 : 1 }
  if (path.startsWith(filing)) return [{ ...batch, undone }]
  if (method === "PATCH") {
    saved = { ...saved, ...body, revision: saved.revision + 1 }
    return saved
  }
}

const open = async () => {
  render(<SmartFolderReader globalOnly>{() => null}</SmartFolderReader>)
  fireEvent.click(await screen.findByText("Research"))
  await screen.findByText("2 copies")
}
const posted = () => request.mock.calls.filter(([req]) => req.path === filing && req.method === "POST")

describe("Smart Folder filing", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    useWatchlistsStore.getState().resetStore()
    saved = folder
    undone = false
    request.mockImplementation(respond)
  })

  it("requires a fresh, complete saved preview and two separate choices", async () => {
    await open()
    fireEvent.click(screen.getByText("Preview existing matches"))
    await screen.findByText("Complete preview")
    expect(screen.getByText(/Unread matches/)).toHaveTextContent("2 feed entries · 1 Collections articles")
    expect(screen.getByText(/Protected ·/)).toHaveTextContent("1 feed entries · 0 Collections articles")
    const retroactiveCheckbox = screen.getByLabelText("File existing matches once")
    expect(retroactiveCheckbox).not.toBeChecked()
    const protectedTargets = screen.getByLabelText("Include protected unread entries and articles")
    expect(protectedTargets).not.toBeChecked()
    expect(screen.getByText("Confirm filing").closest("button")).toBeDisabled()
    fireEvent.click(retroactiveCheckbox)
    fireEvent.click(protectedTargets)
    fireEvent.click(screen.getByText("Confirm filing"))
    await screen.findByText("View affected articles")
    expect(posted()).toHaveLength(1)
    expect(posted()[0][0].body).toEqual({ preview_uid: "snapshot", include_protected: true })
    expect(screen.queryByText("Confirm filing")).toBeNull()
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      path: filing + "/preview?expected_revision=2", abortSignal: expect.any(AbortSignal)
    }))
  })

  it("withholds approval on partial scans and invalidates a conflict", async () => {
    let partial = true
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/operations/work") && partial) return {
        ...operation, preview: { ...scan, complete: false, pending: 1 }
      }
      if (req.path === filing && req.method === "POST") throw { status: 409 }
      return respond(req)
    })
    await open()
    fireEvent.click(screen.getByText("Preview existing matches"))
    await screen.findByText(/1 pending/)
    expect(screen.queryByText("File existing matches once")).toBeNull()
    partial = false
    fireEvent.click(screen.getByText("Preview existing matches"))
    fireEvent.click(await screen.findByLabelText("File existing matches once"))
    fireEvent.click(screen.getByText("Confirm filing"))
    await screen.findByText(/Folder changed/)
    expect(screen.queryByText("Confirm filing")).toBeNull()
    expect(posted()[0][0].body).toEqual({ preview_uid: "snapshot", include_protected: false })
    expect(request.mock.calls.filter(([req]) => req.path === base).length).toBeGreaterThan(1)
  })

  it("clears a failed history request while retrying and waits for the latest batch before deletion", async () => {
    let release!: () => void
    let attempts = 0
    request.mockImplementation(async (req) => {
      if (req.path.startsWith(filing + "?")) {
        if (++attempts === 1) throw { status: 500 }
        await new Promise<void>((resolve) => { release = resolve })
      }
      return respond(req)
    })
    await open()
    fireEvent.click(screen.getByText("Delete folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(await dialog.findByText("Retry"))
    expect(dialog.queryByRole("alert")).toBeNull()
    const remove = dialog.getByText("Delete and keep reads").closest("button")
    expect(remove).toBeDisabled()
    await act(async () => { release() })
    await dialog.findByText("View affected articles")
    expect(remove).toBeEnabled()
  })

  it("does not offer an earlier batch's undo action while loading a different attribution", async () => {
    let release!: () => void
    request.mockImplementation(async (req) => {
      if (req.path.startsWith(filing + "/second?")) {
        await new Promise<void>((resolve) => { release = resolve })
        return { ...batch, uid: "second", undone: true }
      }
      return respond(req)
    })
    const first = entry.automatic_filings[0]
    render(<FilingInspector><AutomaticFiling filings={[first, { ...first, batch_uid: "second" }]} /></FilingInspector>)
    const [one, two] = screen.getAllByText("Review and undo filing")
    fireEvent.click(one)
    await screen.findByText("Undo filing")
    fireEvent.click(two)
    expect(screen.queryByText("Undo filing")).toBeNull()
    await act(async () => { release() })
    expect(await screen.findByText("Filing undone")).toBeInTheDocument()
  })

  it("offers paged outcomes and undo before deletion, preserving article decisions", async () => {
    await open()
    fireEvent.click(screen.getByText("2 copies"))
    const copy = document.querySelector<HTMLElement>('article[data-entry="source"]')!
    expect(copy).toHaveTextContent("Automatically filed · Research")
    expect(copy).toHaveTextContent("Source · Read")
    expect(copy).toHaveTextContent("Unread")
    fireEvent.click(screen.getByText("Delete folder"))
    const dialog = within(await screen.findByRole("dialog"))
    expect(dialog.getByText(/Deleting this folder keeps/)).toBeInTheDocument()
    fireEvent.click(await dialog.findByText("View affected articles"))
    expect(dialog.getByText(/4 targets/)).toHaveTextContent("recorded skips (1) · 1 pending")
    expect(dialog.getByText("Current undo eligibility")).toBeInTheDocument()
    expect(await dialog.findByText(/Linked article/)).toBeInTheDocument()
    fireEvent.click(dialog.getByText("Show more articles"))
    expect(await dialog.findByText(/Protected copy/)).toHaveTextContent(/Protected unread/)
    fireEvent.click(dialog.getByText("Undo filing"))
    await dialog.findByText("Filing undone")
    expect(undone).toBe(true)
    expect(request.mock.calls.some(([req]) => req.method === "DELETE")).toBe(false)
    fireEvent.click(dialog.getByText("Delete and keep reads"))
    await waitFor(() => expect(request).toHaveBeenCalledWith(expect.objectContaining({
      method: "DELETE", path: base + "/topic?expected_revision=2&expected_latest_batch_uid=first"
    })))
  })

  it("counts a newer manual decision as a recorded skip only after undo", async () => {
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/first/undo")) {
        undone = true
        return { changed: [], unchanged: [], pending: [], skipped: ["source"], failed: [] }
      }
      if (req.path.startsWith(filing)) {
        const current = {
          ...batch, undone, source_count: 1, article_count: 0, target_count: 1, pending_count: 0,
          pending: [], eligible: [], next_offset: null, affected: batch.affected.slice(0, 1),
          skipped_count: undone ? 1 : 0, skipped: { source: "newer_decision" }
        }
        return req.path.startsWith(filing + "/first") ? current : [current]
      }
      return respond(req)
    })
    await open()
    fireEvent.click(screen.getByText("Delete folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(await dialog.findByText("View affected articles"))
    expect(dialog.getByText(/Science weekly/)).toHaveTextContent("A newer read decision applies")
    expect(dialog.getByText(/targets/)).toHaveTextContent("recorded skips (0)")
    fireEvent.click(dialog.getByText("Undo filing"))
    await dialog.findByText("Filing undone")
    expect(dialog.getByText(/targets/)).toHaveTextContent("recorded skips (1)")
    fireEvent.click(dialog.getByText("View affected articles"))
    expect(dialog.queryByText("Current undo eligibility")).toBeNull()
    expect(dialog.getByText(/Science weekly/)).toHaveTextContent("A newer read decision applies")
  })

  it("reloads unseen history on conflict and blocks deletion during an outstanding undo", async () => {
    let latest = "first"
    let pending = false
    request.mockImplementation(async (req) => {
      if (req.method === "DELETE") {
        latest = "new"
        throw { status: 409 }
      }
      if (req.path.startsWith(filing + "?")) return [
        { ...batch, uid: latest, revision: latest === "new" ? 3 : 1, undone, pending_count: pending ? 1 : 0 }
      ]
      if (req.path.endsWith("/new/undo")) {
        pending = true
        undone = true
        return { changed: [], pending: ["article"], unchanged: [], skipped: [], failed: [] }
      }
      if (req.path.includes("/new?")) return { ...batch, uid: "new", undone, pending_count: 1 }
      return respond(req)
    })
    await open()
    fireEvent.click(screen.getByText("Delete folder"))
    const dialog = within(await screen.findByRole("dialog"))
    await dialog.findByText(/Revision 1/)
    const remove = dialog.getByText("Delete and keep reads").closest("button")!
    fireEvent.click(remove)
    await dialog.findByText(/Revision 3/)
    fireEvent.click(dialog.getByText("Undo filing"))
    await dialog.findByText("Filing undone")
    expect(remove).toBeDisabled()
    pending = false
    fireEvent.click(dialog.getByText("Refresh history"))
    await waitFor(() => expect(remove).toBeEnabled())
    expect(request.mock.calls.filter(([req]) => req.method === "DELETE")).toHaveLength(1)
  })

  it("keeps both pauses independent of membership actions and restores heading focus", async () => {
    await open()
    fireEvent.click(screen.getByText("Pause automatic filing"))
    await screen.findByText("Resume")
    expect(screen.queryByText("Preview existing matches")).toBeNull()
    fireEvent.click(screen.getByText("Pause processing"))
    await waitFor(() => expect(saved.pause).toBe("processing"))
    await waitFor(() => expect(screen.getByRole("heading", { name: "Research" })).toHaveFocus())
    fireEvent.click(screen.getByText("Resume"))
    await screen.findByText("Preview existing matches")
    expect(request.mock.calls.filter(([req]) => req.method === "PATCH").map(([req]) => req.body))
      .toEqual([{ pause: "filing" }, { pause: "processing" }, { pause: "none" }])
    expect(posted()).toHaveLength(0)
  })

  it("keeps attribution undo results visible when refreshing the source and folder rows", async () => {
    await open()
    fireEvent.click(screen.getByText("2 copies"))
    fireEvent.click(screen.getByText("Review and undo filing"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(await dialog.findByText("Undo filing"))
    await waitFor(() => expect(screen.getByRole("dialog")).toHaveTextContent("1 restored"))
    expect(within(screen.getByRole("dialog")).getByText("Filing undone")).toBeInTheDocument()
    expect(request.mock.calls.filter(([req]) => req.path.includes("/topic/items?")).length).toBeGreaterThan(1)
  })

  it("resets approval after cancellation, retry and a changed reading preference", async () => {
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/operations/work")) return { ...operation, state: "running", preview: null }
      if (req.path.endsWith("/work/cancel")) return { ...operation, state: "cancelled", preview: null }
      if (req.path.endsWith("/work/retry")) return { ...operation, operation_uid: "next", state: "queued", preview: null }
      if (req.path.endsWith("/operations/next")) return { ...operation, operation_uid: "next",
        preview: { ...scan, scan_uid: "next", snapshot_uid: "second" } }
      return respond(req)
    })
    await open()
    fireEvent.click(screen.getByText("Preview existing matches"))
    fireEvent.click(await screen.findByText("Cancel preview"))
    fireEvent.click(await screen.findByText("Retry preview"))
    const approval = await screen.findByLabelText("File existing matches once")
    expect(approval).not.toBeChecked()
    fireEvent.click(approval)
    act(() => useWatchlistsStore.getState().setReadingPreference({
      mode: "watchlists_only", reader_ready: true, version: 2
    }))
    expect(screen.queryByText("Confirm filing")).toBeNull()
    expect(posted()).toHaveLength(0)
  })

  it("keeps an editing preview through initial preference loading without offering filing", async () => {
    let release!: () => void
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/reading-sync")) await new Promise<void>((resolve) => { release = resolve })
      return respond(req)
    })
    await open()
    fireEvent.click(screen.getByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(dialog.getByText("Preview changes"))
    await dialog.findByText("Complete preview")
    await act(async () => { release() })
    expect(dialog.getByText("Complete preview")).toBeInTheDocument()
    expect(dialog.queryByText("Confirm filing")).toBeNull()
    expect(dialog.getByLabelText("Mark the source read on filing")).toBeChecked()
    const tracking = dialog.getByLabelText("Track reads independently in this folder")
    expect(tracking).toBeChecked()
    fireEvent.click(tracking)
    fireEvent.click(dialog.getByText("Save folder"))
    await waitFor(() => expect(request).toHaveBeenCalledWith(expect.objectContaining({
      method: "PATCH", body: expect.objectContaining({ independent: false, file_on_match: true })
    })))
    expect(posted()).toHaveLength(0)
  })
})
