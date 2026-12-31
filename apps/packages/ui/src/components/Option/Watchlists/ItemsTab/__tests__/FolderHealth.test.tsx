// @vitest-environment jsdom
import React from "react"
import { ConfigProvider } from "antd"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useWatchlistsStore } from "@/store/watchlists"
import { SmartFolderReader } from "../SmartFolderReader"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("react-i18next", () => {
  const t = (key: string, fallback?: string, values?: Record<string, unknown>) =>
    typeof fallback === "string" ? fallback.replace(/\{\{(\w+)\}\}/g, (_, name) => String(values?.[name] ?? "")) : key
  return { useTranslation: () => ({ t }) }
})

const base = "/api/v1/watchlists/smart-folders"
const health = {
  state: "failed", complete: false, retryable: true, processed: 4, total: 9,
  last_success_at: "2026-12-29T16:00:00Z", reason_code: "folder_provider_unavailable"
}
const complete = { ...health, complete: true, state: "completed", reason_code: "", retryable: false }
const saved = {
  name: "Astronomy", uid: "stars", revision: 3, scope_version: 1, scope: { mode: "all" }, history: { mode: "all" },
  rule: { type: "predicate", field: "title", operator: "contains", value: "sky" },
  health, pause: "none", operation_uid: "scan", unread: 0, unread_articles: 0, grouping: "similar",
  similarity_threshold: 0.8, manual_exact_groups: 0, grouping_incomplete: false
}
const article = (uid: string) => ({
  uid, title: "Sky " + uid, source_uid: "source-" + uid, source_name: "Journal " + uid,
  reasons: [{ field: "exception", operator: "include_entry", truth: true, path: [] }], shared_read: false
})
let current = saved
let copies: ReturnType<typeof article>[]
const page = () => ({
  ...current, page_token: "page-" + current.revision,
  groups: copies.length ? [{ uid: "exact", version: String(current.revision), representative: copies[0],
    reasons: copies[0].reasons, copies, copy_count: copies.length, unread: true }] : []
})
const reply = async ({ path, method }: { path: string; method: string }) => {
  if (path.endsWith("/capabilities")) return { enabled: true, reader_ready: true, semantic: true, unavailable_fields: [] }
  if (path.endsWith("/selectors")) return { watchlists: [], groups: [], sources: [] }
  if (path.endsWith("/providers")) return []
  if (path.endsWith("/reading-sync")) return { mode: "unified", version: 1, reader_ready: true }
  if (path === base) return { folders: [current] }
  if (path.includes("/items?")) return page()
  if (method === "PUT") {
    if (path.includes("/exceptions/a?")) copies = [article("b")]
    current = { ...current, revision: current.revision + 1 }
    return current
  }
  if (path.includes("/exceptions?")) return {
    revision: current.revision, scope_version: current.scope_version, next_cursor: null,
    items: current.revision === 3 ? [{ target_uid: "entry-abc", kind: "include_entry",
      source_uid: "source-a", source_name: null, title: null, dormant_reason: "unavailable" }] : []
  }
  if (path.endsWith("/preview")) return {
    articles: [article("miss")], sample: { results: [{ entry_uid: "miss", truth: false, reasons: [] }] }
  }
  if (path.endsWith("/retry") || path.endsWith("/rebuild")) {
    current = { ...current, health: complete }
    return { state: "completed", operation_uid: "new" }
  }
}
const reader = () => render(
  <ConfigProvider theme={{ token: { motion: false } }}>
    <SmartFolderReader globalOnly>{() => null}</SmartFolderReader>
  </ConfigProvider>
)
const open = async () => {
  const view = reader()
  fireEvent.click(await screen.findByText("Astronomy"))
  await screen.findByText("Edit folder")
  return view
}
const writes = () => request.mock.calls.map(([input]) => input).filter(({ method }) => method === "PUT")

describe("Smart Folder health and corrections", () => {
  beforeEach(() => {
    request.mockReset().mockImplementation(reply)
    useWatchlistsStore.getState().resetStore()
    current = saved
    copies = []
  })
  afterEach(() => { vi.useRealTimers() })

  it("does not report an incomplete queue as empty", async () => {
    reader()
    await screen.findByText("Astronomy")
    expect(screen.getByText("Provider unavailable")).toBeVisible()
    expect(screen.queryByText("0 unread")).toBeNull()
    fireEvent.click(screen.getByText("Astronomy"))
    expect(await screen.findByText("Results are incomplete.")).toBeVisible()
    const status = screen.getByRole("status")
    expect(status).toHaveAttribute("aria-live", "polite")
    expect(status).toHaveTextContent("4 of 9 checked")
    expect(status).toHaveTextContent("Last successful update")
    expect(status).not.toHaveTextContent("0 unread")
  })

  it.each([
    ["paused", "", "processing", "Processing paused"],
    ["failed", "folder_permission_required", "none", "Awaiting permission"],
    ["failed", "evaluation_pending", "none", "Evaluation incomplete"],
    ["cancelled", "cancelled", "none", "Update stopped"],
    ["failed", "sensitive error", "none", "Update stopped"],
    ["pending", "grouping_incomplete", "none", "Partial grouping"],
    ["completed", "", "filing", "Filing paused"]
  ])("stops polling for %s %s %s", async (state, reason_code, pause, label) => {
    current = { ...saved, pause, health: { ...health, state, reason_code, retryable: state === "failed",
      complete: state === "completed" } }
    vi.useFakeTimers()
    await act(async () => { reader() })
    expect(screen.getByRole("navigation")).toHaveTextContent(label)
    expect(screen.getByRole("navigation")).not.toHaveTextContent(/sensitive error|0 unread/)
    await act(async () => { await vi.advanceTimersByTimeAsync(60000) })
    expect(request.mock.calls.filter(([input]) => input.path === base)).toHaveLength(1)
  })

  it("follows an active scan through failure, then stops and ignores an older response", async () => {
    vi.useFakeTimers()
    current = { ...saved, health: { ...health, state: "queued", reason_code: "", retryable: false } }
    await act(async () => { reader() })
    expect(screen.getByRole("navigation")).toHaveTextContent("Updating")
    let release!: () => void
    request.mockImplementationOnce(() => new Promise((resolve) => {
      const old = current
      release = () => resolve({ folders: [old] })
    }))
    await act(async () => { await vi.advanceTimersByTimeAsync(3100) })
    current = saved
    await act(async () => { window.dispatchEvent(new Event("tldw:reader-changed")) })
    await act(async () => { release() })
    expect(screen.getByRole("navigation")).toHaveTextContent("Provider unavailable")
    request.mockClear()
    await act(async () => { await vi.advanceTimersByTimeAsync(60000) })
    expect(request).not.toHaveBeenCalled()
  })

  it.each([false, true])("rechecks a transient capability failure on reconnect, unsupported=%s", async (unsupported) => {
    request.mockRejectedValueOnce(unsupported ? { status: 404 } : new Error("offline"))
    await act(async () => { reader() })
    expect(screen.queryByRole("navigation")).toBeNull()
    await act(async () => { window.dispatchEvent(new Event("online")) })
    if (unsupported) {
      expect(screen.queryByRole("navigation")).toBeNull()
      expect(request).toHaveBeenCalledTimes(1)
    } else {
      expect(await screen.findByText("Astronomy")).toBeVisible()
    }
  })

  it("polls between correction batches without checking or cancelling a prior job", async () => {
    current = { ...saved, operation_uid: "prior", health: {
      ...health, state: "pending", processed: 100, total: 100, retryable: false, reason_code: ""
    } }
    vi.useFakeTimers()
    await act(async () => { reader() })
    await act(async () => { fireEvent.click(screen.getByText("Astronomy")) })
    expect(screen.getByRole("navigation")).toHaveTextContent("Updating")
    expect(screen.queryByText("Cancel update")).toBeNull()
    current = { ...saved, operation_uid: "next", health: complete, unread: 101 }
    await act(async () => { await vi.advanceTimersByTimeAsync(3100) })
    expect(screen.getByRole("button", { name: "Astronomy 101 unread" })).toHaveTextContent("101")
    expect(request.mock.calls.some(([input]) => input.path.includes("/operations/"))).toBe(false)
    request.mockClear()
    await act(async () => { await vi.advanceTimersByTimeAsync(30000) })
    expect(request).not.toHaveBeenCalled()
  })

  it("never diagnoses a provider outage from ambiguous pending work", async () => {
    current = { ...saved, health: { ...health, reason_code: "evaluation_pending" } }
    await open()
    expect(screen.getByRole("status")).toHaveTextContent("Evaluation incomplete")
    expect(screen.getByRole("status")).not.toHaveTextContent(/provider/i)
    expect(screen.getByText("Retry")).toBeVisible()
  })

  it("recovers from a failed list request when the connection returns", async () => {
    let online = false
    request.mockImplementation((req) => req.path === base && !online ? Promise.reject(new Error("private")) : reply(req))
    reader()
    await screen.findByRole("alert")
    online = true
    act(() => { window.dispatchEvent(new Event("online")) })
    expect(await screen.findByText("Astronomy")).toBeVisible()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("rechecks a page that discovers a scan after the list was complete", async () => {
    current = { ...saved, health: complete }
    request.mockImplementation((req) => {
      if (req.path.includes("/items?")) current = saved
      return reply(req)
    })
    await open()
    expect(await screen.findByText("Retry")).toBeVisible()
    expect(screen.getByRole("status")).toHaveTextContent("Provider unavailable")
    expect(screen.queryByText("0 unread")).toBeNull()
  })

  it("reloads a failed article page on reconnect and aborts a live job check on unmount", async () => {
    let online = false
    let observation: AbortSignal | undefined
    copies = [article("a")]
    current = { ...saved, health: { ...health, state: "running", retryable: false, reason_code: "" } }
    request.mockImplementation((req) => {
      if (req.path.includes("/items?") && !online) return Promise.reject(new Error("offline"))
      if (req.path.includes("/operations/")) {
        observation = req.abortSignal
        return new Promise(() => {})
      }
      return reply(req)
    })
    const view = await open()
    await screen.findByRole("alert")
    online = true
    act(() => { window.dispatchEvent(new Event("online")) })
    expect(await screen.findByText("Sky a")).toBeVisible()
    view.unmount()
    expect(observation?.aborted).toBe(true)
  })

  it("does not mistake an active rebuild of incomplete grouping for stopped work", async () => {
    current = { ...saved, grouping_incomplete: true, manual_exact_groups: 1, health: {
      ...health, state: "running", retryable: false, reason_code: "grouping_incomplete"
    } }
    request.mockImplementation((req) => req.path.endsWith("/operations/scan")
      ? Promise.resolve({ operation_uid: "scan", state: "running" }) : reply(req))
    await open()
    expect(screen.getByRole("status")).toHaveTextContent("Updating")
    expect(screen.getByRole("status")).toHaveTextContent("Manually included articles keep exact grouping.")
    expect(screen.getByRole("status")).toHaveTextContent("Similarity grouping is incomplete.")
    expect(screen.queryByText("Rebuild")).toBeNull()
    expect(screen.getByText("Cancel update")).toBeVisible()
  })

  it("pauses processing controls without hiding prior results or manual grouping", async () => {
    current = { ...saved, pause: "processing", manual_exact_groups: 1,
      health: { ...health, state: "paused", reason_code: "", retryable: false } }
    copies = [article("a")]
    await open()
    expect(await screen.findByText("Sky a")).toBeVisible()
    expect(screen.getByText(/Manually included articles keep exact grouping/)).toBeVisible()
    expect(screen.queryByText(/Similarity grouping is incomplete/)).toBeNull()
    expect(screen.getByRole("button", { name: "Rebuild" })).toBeDisabled()
    expect(screen.queryByText("Retry")).toBeNull()
    expect(screen.queryByText("Cancel update")).toBeNull()
  })

  it("retains prior results across a failed retry, recovers and returns focus", async () => {
    copies = [article("a")]
    let offline = true
    request.mockImplementation((req) => req.path.endsWith("/retry") && offline
      ? Promise.reject(new Error("sensitive error")) : reply(req))
    await open()
    fireEvent.click(await screen.findByText("Retry"))
    await screen.findByRole("alert")
    expect(screen.getByText("Sky a")).toBeVisible()
    expect(screen.queryByText("sensitive error")).toBeNull()
    offline = false
    fireEvent.click(screen.getByText("Retry"))
    await waitFor(() => expect(screen.queryByText("Retry")).toBeNull())
    expect(screen.getByRole("heading", { name: "Astronomy" })).toHaveFocus()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("keeps permission optional and rebuilds without issuing a new grant or filing", async () => {
    current = { ...saved, health: { ...health, reason_code: "folder_permission_required" } }
    copies = [article("a")]
    await open()
    expect(screen.getByRole("status")).toHaveTextContent("Awaiting permission")
    fireEvent.click(screen.getByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(dialog.getByRole("button", { name: "Close" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(screen.getByText("Sky a")).toBeVisible()
    expect(request.mock.calls.every(([input]) => input.method === "GET")).toBe(true)
    fireEvent.click(screen.getByText("Rebuild"))
    await waitFor(() => expect(screen.queryByText("Awaiting permission")).toBeNull())
    expect(request.mock.calls.map(([input]) => input).filter((input) => input.method !== "GET")).toMatchObject([
      { method: "POST", path: base + "/stars/rebuild" }
    ])
  })

  it("excludes one displayed copy and leaves the other visible", async () => {
    copies = [article("a"), article("b")]
    await open()
    fireEvent.click(await screen.findByText("2 copies"))
    const row = within(screen.getAllByRole("article", { name: "Sky a" })[1])
    fireEvent.click(row.getByText("Why matched?"))
    expect(row.getByText("Manually included")).toBeVisible()
    fireEvent.click(row.getByText("Exclude this article"))
    await waitFor(() => expect(screen.queryByText("Sky a")).toBeNull())
    expect(writes()).toMatchObject([{ path: base + "/stars/exceptions/a?expected_revision=3", body: { kind: "exclude_entry" } }])
    expect(await screen.findByText("Sky b")).toBeVisible()
  })

  it("removes a dormant correction and restores keyboard focus", async () => {
    await open()
    fireEvent.click(screen.getByText("Exceptions"))
    expect(await screen.findByText(/Dormant/)).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: /Remove exception.*entry-ab/ }))
    expect(await screen.findByText("No exceptions")).toBeVisible()
    expect(writes()).toMatchObject([{ path: base + "/stars/exceptions/entry-abc?expected_revision=3", body: { kind: null } }])
    expect(screen.getByRole("button", { name: "Exceptions" })).toHaveFocus()
  })

  it("warns about later arrivals and sends only the selected source identity", async () => {
    copies = [article("a"), article("b")]
    await open()
    fireEvent.click(await screen.findByText("2 copies"))
    const row = within(screen.getByRole("article", { name: "Sky b" }))
    fireEvent.click(row.getByText("Why matched?"))
    expect(row.getByText(/current and future copies from Journal b/)).toBeVisible()
    fireEvent.click(row.getByText("Exclude this source"))
    await waitFor(() => expect(writes()).toMatchObject([{
      path: base + "/stars/exceptions/source-b?expected_revision=3", body: { kind: "exclude_source" }
    }]))
  })

  it.each(["continue", "refresh", "online", "tldw:reader-changed"])(
    "discards expired exception titles and controls on %s without a revision change", async (event) => {
      let expired = false
      request.mockImplementation((req) => {
        if (!req.path.includes("/exceptions?")) return reply(req)
        return Promise.resolve({
          revision: saved.revision, scope_version: saved.scope_version, next_cursor: expired ? null : "next",
          items: [{ kind: "exclude_entry", target_uid: expired ? "retained" : "expired", source_name: "Science",
            title: expired ? "Surviving title" : "Expired title" }]
        })
      })
      await open()
      fireEvent.click(screen.getByText("Exceptions"))
      expect(await screen.findByText(/Expired title/)).toBeVisible()
      expired = true
      if (event === "continue") fireEvent.click(screen.getByText("Load more exceptions"))
      else if (event === "refresh") fireEvent.click(screen.getByText("Refresh"))
      else act(() => { window.dispatchEvent(new Event(event)) })
      expect(await screen.findByText(/Surviving title/)).toBeVisible()
      expect(screen.queryByText(/Expired title/)).toBeNull()
      expect(screen.getAllByText("Remove exception")).toHaveLength(1)
    }
  )

  it("keeps Previous on an empty continuation without claiming there are no exceptions", async () => {
    request.mockImplementation(async (req) => {
      if (!req.path.includes("/exceptions?")) return reply(req)
      return req.path.includes("cursor=")
        ? { revision: saved.revision, scope_version: 1, items: [], next_cursor: null }
        : { ...await reply(req), next_cursor: "later" }
    })
    await open()
    fireEvent.click(screen.getByText("Exceptions"))
    fireEvent.click(await screen.findByText("Load more exceptions"))
    const previous = await screen.findByText("Previous exceptions")
    expect(screen.queryByText("No exceptions")).toBeNull()
    fireEvent.click(previous)
    expect(await screen.findByText(/Dormant/)).toBeVisible()
  })

  it("uses the exception cursor and drops stale labels when scope changes", async () => {
    let next = ""
    request.mockImplementation(async (req) => {
      if (req.path.includes("/exceptions?")) {
        next = req.path
        return req.path.includes("cursor=")
          ? { revision: current.revision, items: [{ kind: "exclude_source", source_name: "Old scope",
            target_uid: "foreign" }], next_cursor: null, scope_version: 7 }
          : { ...await reply(req), scope_version: 1, next_cursor: "opaque+cursor" }
      }
      return reply(req)
    })
    await open()
    fireEvent.click(screen.getByText("Exceptions"))
    fireEvent.click(await screen.findByText("Load more exceptions"))
    await screen.findByRole("alert")
    expect(next).toContain("cursor=opaque%2Bcursor")
    expect(screen.queryByText(/Old scope|Dormant/)).toBeNull()
  })

  it("does not let source exclusion or an unsaved scope become an inclusion", async () => {
    current = { ...saved, grouping: "exact", health: complete }
    request.mockImplementation((req) => req.path.endsWith("/preview") ? Promise.resolve({
      articles: [article("blocked"), article("miss")], sample: { results: [
        { entry_uid: "blocked", truth: false, reasons: [{ field: "exception", operator: "exclude_source", path: [] }] },
        { entry_uid: "miss", truth: false, reasons: [] }
      ] }
    }) : reply(req))
    await open()
    fireEvent.click(screen.getByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(dialog.getByText("Test rule"))
    fireEvent.click(await dialog.findByText(/No match · Sky blocked/))
    await waitFor(() => expect(dialog.getByText("Source excluded")).toBeVisible())
    expect(dialog.getAllByText("Always include this article")).toHaveLength(1)
    fireEvent.change(dialog.getByLabelText("Topic"), { target: { value: "New subject" } })
    fireEvent.click(dialog.getByText("Test rule"))
    await dialog.findByText(/No match · Sky miss/)
    expect(dialog.queryByText("Always include this article")).toBeNull()
    expect(writes()).toHaveLength(0)
  })

  it("includes a saved rule miss without saving an edit or retaining its preview", async () => {
    current = { ...saved, grouping: "exact", health: complete }
    await open()
    fireEvent.click(screen.getByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.click(dialog.getByText("Test rule"))
    fireEvent.click(await dialog.findByText(/No match · Sky miss/))
    fireEvent.click(dialog.getByText("Always include this article"))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(writes()).toMatchObject([{ path: base + "/stars/exceptions/miss?expected_revision=3", body: { kind: "include_entry" } }])
    expect(request.mock.calls.some(([input]) => input.method === "PATCH")).toBe(false)
  })
})
