// @vitest-environment jsdom
import React from "react"
import { ConfigProvider, Modal } from "antd"
import type { StorageAreaName } from "@plasmohq/storage"
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useWatchlistsStore } from "@/store/watchlists"
import * as safeStorage from "@/utils/safe-storage"
import { useFolderConsent } from "../FolderProviderConsent"
import { PreviewCleanup } from "../FolderPreview"
import { SmartFolderReader } from "../SmartFolderReader"

const request = vi.hoisted(() => vi.fn())
const language = vi.hoisted(() => ({ changed: false }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("react-i18next", () => {
  const t = (key: string, fallback?: string, values?: Record<string, unknown>) =>
    typeof fallback === "string"
      ? fallback.replace(/\{\{(\w+)\}\}/g, (_, name) => String(values?.[name] ?? ""))
      : key
  const translated = t.bind(null)
  return { useTranslation: () => ({ t: language.changed ? translated : t }) }
})

const base = "/api/v1/watchlists/smart-folders"
const remote = {
  id: "a".repeat(64), provider: "local", model: "embed-a", endpoint: "https://one.test/v1/embeddings",
  local: false, max_characters: 8000
}
const other = { ...remote, id: "b".repeat(64), endpoint: "https://two.test/embeddings" }
const offline = { ...remote, id: "c".repeat(64), model: "offline-model", local: true, endpoint: null }
const grant = vi.fn()
const remotePreview = vi.fn()
const health = { state: "completed", complete: true, processed: 3, total: 3 }
const draft = {
  uid: "folder", name: "Physics", scope: { mode: "selected", watchlist_uids: ["research"] },
  history: { mode: "all" }, grouping: "similar", similarity_threshold: 0.9, independent: false, file_on_match: true,
  rule: { type: "semantic", topic: "optics", threshold: 0.8 }
}
const ongoing = {
  uid: "saved-grant", folder_uid: "folder", purpose: "ongoing", allow_future: true,
  provider: remote, fields: ["title"], expires_at: null
}
const saved = {
  ...draft, health, unread: 1, unread_articles: 2, revision: 2, active_revision: 2,
  rule_revision: 2, scope_version: 1, pause: "none", grant: ongoing, grant_uid: ongoing.uid
}
const reason = { path: [], field: "semantic", operator: "similarity", threshold: 0.8, score: 0.86, truth: true }
const article = (uid: string) => ({
  uid, title: "Story " + uid, source_name: "Feed " + uid, reasons: [reason],
  shared_read: false, is_read: false, reviewed: false
})
const group = (uid: string, copies = [article(uid)]) => ({
  uid, version: uid + "-version", representative: copies[0], copies, reasons: [reason],
  unread: true, copy_count: copies.length, next_cursor: null
})
const groups = [group("a"), group("b", [article("b"), article("c")])]
const page = {
  groups, clusters: [{ uid: "cluster", groups, representative: groups[0], unread_articles: 2 }],
  unread: 1, unread_articles: 2, page_token: "page", revision: 2, scope_version: 1, health
}
const sample = {
  ...health, matched: 1, pending: 1, scan_uid: "work", snapshot_uid: "snapshot",
  group_count: 1, unread_groups: 1, cluster_count: 1, unread_clusters: 1,
  expires_at: "2099-01-01T00:00:00Z", results: [
    { entry_uid: "a", truth: false, reasons: [{ ...reason, truth: false, score: 0.5 }] },
    { entry_uid: "b", truth: null, reasons: [{ ...reason, truth: null, score: null, issue: "unavailable" }] }
  ]
}
const preview = { sample, articles: [article("a"), article("b")] }
const operation = {
  operation_uid: "work", folder_uid: "folder", mode: "preview", state: "completed", preview: { ...sample, pending: 0 }
}
let semantic = true
let partial = false
let revoked = false
let providers: (typeof remote | typeof offline)[] = []
const reply = async ({ method, path, body }: { method: string; path: string; body?: Record<string, unknown> }) => {
  if (path.endsWith("/capabilities")) return { enabled: true, reader_ready: true, filing: true, independent: true, semantic, unavailable_fields: [] }
  if (path.endsWith("/selectors")) return { watchlists: [{ id: 1, uid: "research", name: "Research" }], groups: [], sources: [] }
  if (path.endsWith("/reading-sync")) return { mode: "unified", version: 1, reader_ready: true }
  if (path === base + "/providers") return providers
  if (path === base + "/grants") return grant(body)
  if (path === base + "/grants/saved-grant" && method === "DELETE") { revoked = true; return }
  if (path === base && method === "GET") return { folders: [{
    ...saved, ...(revoked && { grant: null, grant_uid: null }), ...(partial && {
      grouping_incomplete: true, operation_uid: "done",
      health: { ...health, complete: false, state: "pending", reason_code: "grouping_incomplete" }
    })
  }] }
  if (path.includes("/folder/items?")) return { ...page, grouping_incomplete: partial }
  if (path.includes("/preview") && path.includes("grant_uid=")) return remotePreview(path)
  if (path.includes("/preview")) return preview
  if (path.endsWith("/operations/work")) return operation
  if (path.endsWith("/read-selections")) return {
    selection_id: "frozen", group_count: 1, entry_count: 2, article_count: 1, skipped_count: 0, feeds: []
  }
  if (method === "PATCH" || method === "POST") return saved
}

const readerTree = () => (
  <ConfigProvider theme={{ token: { motion: false } }}>
    <SmartFolderReader globalOnly>{() => null}</SmartFolderReader>
  </ConfigProvider>
)
const renderReader = () => render(readerTree())
const open = async () => {
  renderReader()
  fireEvent.click(await screen.findByText("Physics"))
  await screen.findByText("Edit folder")
}
const create = async () => {
  renderReader()
  fireEvent.click(await screen.findByText("New Smart Folder"))
  const dialog = within(await screen.findByRole("dialog"))
  fireEvent.change(dialog.getByLabelText("Folder name"), { target: { value: "New topic" } })
  fireEvent.change(dialog.getByLabelText("Topic"), { target: { value: "optics" } })
  return dialog
}
const enterTopic = async () => {
  const dialog = await create()
  fireEvent.click(dialog.getByText("Match by meaning"))
  fireEvent.change(dialog.getByLabelText("Topic description"), { target: { value: "quantum optics" } })
  await dialog.findByText(/No local model/)
  return dialog
}
const selectRemote = async (id = remote.id) => {
  await screen.findAllByRole("option", { name: /embed-a/ })
  fireEvent.change(screen.getByLabelText("Embedding provider"), { target: { value: id } })
}
const approvePreview = async () => {
  await selectRemote()
  fireEvent.click(screen.getByLabelText("Title"))
  fireEvent.click(screen.getByLabelText("Allow one remote preview"))
}

const cancelPath = base + "/operations/work/cancel"
const revokePath = base + "/grants/new-grant"
const running = { ...operation, state: "running", preview: null }
const runningPreview = { ...preview, operation_uid: "work" }
const keepRunning = async (req: Parameters<typeof reply>[0]) => {
  if (req.path.endsWith("/operations/work")) return running
  if (req.path === cancelPath) return { ...running, state: "cancelled" }
  return reply(req)
}
const expectStopped = async () => {
  await waitFor(() => expect(request).toHaveBeenCalledWith(expect.objectContaining({ method: "POST", path: cancelPath })))
  expect(request).toHaveBeenCalledWith(expect.objectContaining({ method: "DELETE", path: revokePath }))
  expect(revoked).toBe(false)
}

describe("Smart Folder semantic processing", () => {
  beforeEach(() => {
    vi.resetAllMocks()
    useWatchlistsStore.getState().resetStore()
    semantic = true
    partial = false
    revoked = false
    providers = [remote]
    request.mockImplementation(reply)
    grant.mockImplementation(({ purpose, fields, allow_future, draft: definition }) => ({
      uid: "new-grant", purpose, fields, allow_future, folder_uid: definition.uid ?? null,
      provider: remote, expires_at: "2099-01-01T00:00:00Z"
    }))
    remotePreview.mockImplementation((path) => path.includes("/filing/") ? operation : preview)
  })

  it("never commits an old approval or destination after a disclosure or lookup change", async () => {
    const selectors = { watchlists: [], groups: [], sources: [] }
    const commits: { approved: boolean; provider?: string }[] = []
    const { result, rerender } = renderHook(({ enabled, context }) => {
      const consent = useFolderConsent(enabled, context, selectors)
      React.useLayoutEffect(() => {
        commits.push({ approved: !!consent.approved.preview, provider: consent.remote?.id })
      })
      return consent
    }, { initialProps: { enabled: true, context: "first" }, wrapper: PreviewCleanup })
    await waitFor(() => expect(result.current.providers).toEqual([remote]))
    act(() => {
      result.current.setDestination(remote.id)
      result.current.setSelected(["title"])
    })
    act(() => result.current.approve("preview", true))
    expect(result.current.canUse("preview")).toBe(true)
    commits.length = 0
    rerender({ enabled: true, context: "second" })
    expect(commits).toContainEqual({ approved: false, provider: remote.id })
    expect(commits.some(({ approved }) => approved)).toBe(false)
    expect(result.current.canUse("preview")).toBe(false)

    let finish!: (items: typeof providers) => void
    request.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve }))
    commits.length = 0
    act(() => result.current.reload())
    expect(commits.every(({ provider }) => !provider)).toBe(true)
    rerender({ enabled: false, context: "second" })
    providers = [other]
    rerender({ enabled: true, context: "second" })
    await waitFor(() => expect(result.current.providers).toEqual([other]))
    await act(async () => { finish([remote]) })
    expect(result.current.providers).toEqual([other])
    expect(result.current.selected).toEqual([])
    expect(result.current.remote).toBeUndefined()
  })

  it("requires separate consent for preview and ongoing processing", async () => {
    const dialog = await enterTopic()
    expect(grant).not.toHaveBeenCalled()
    expect(remotePreview).not.toHaveBeenCalled()
    await selectRemote()
    await waitFor(() => expect(dialog.getByText(remote.endpoint)).toBeVisible())
    expect(dialog.getByText("All sources · All retained history")).toBeVisible()
    const once = dialog.getByLabelText("Allow one remote preview")
    const ongoing = dialog.getByLabelText("Allow ongoing remote processing on save") as HTMLInputElement
    expect(once).not.toBeChecked()
    expect(ongoing).not.toBeChecked()
    expect(dialog.getByText("Test rule").closest("button")).toBeDisabled()
    expect(dialog.getByText("Save folder").closest("button")).toBeDisabled()
    fireEvent.click(dialog.getByLabelText("Title"))
    once.focus()
    await userEvent.keyboard("[Space]")
    fireEvent.click(dialog.getByText("Test rule"))
    await dialog.findByText("Partial sample")
    const ongoingEnabled = ongoing.checked
    expect(ongoingEnabled).toBe(false)
    expect(once).not.toBeChecked()
    expect(grant).toHaveBeenCalledWith(expect.objectContaining({
      approved: true, purpose: "preview", fields: ["title"], provider_id: remote.id, allow_future: false,
      draft: expect.objectContaining({ rule: { type: "semantic", topic: "quantum optics", threshold: 0.8 } })
    }))
    expect(remotePreview).toHaveBeenCalledWith(base + "/preview?grant_uid=new-grant")
    expect(dialog.getByText("Test rule").closest("button")).toBeDisabled()
    fireEvent.click(ongoing)
    fireEvent.click(dialog.getByText("Save folder"))
    await waitFor(() => expect(request).toHaveBeenCalledWith(expect.objectContaining({
      method: "POST", path: base + "?grant_uid=new-grant", body: grant.mock.calls[1][0].draft
    })))
    expect(grant).toHaveBeenLastCalledWith(expect.objectContaining({ purpose: "ongoing", allow_future: true }))
  }, 20000)

  it("drops consent on edits, field and destination changes, including stale responses", async () => {
    providers.push(other)
    const dialog = await enterTopic()
    await approvePreview()
    const once = dialog.getByLabelText("Allow one remote preview")
    fireEvent.change(dialog.getByLabelText("Relevance threshold"), { target: { value: "0.67" } })
    expect(once).not.toBeChecked()
    fireEvent.click(once)
    fireEvent.click(dialog.getByLabelText("Summary"))
    expect(once).not.toBeChecked()
    fireEvent.click(once)
    await selectRemote(other.id)
    expect(once).not.toBeChecked()
    await waitFor(() => expect(dialog.getByText(other.endpoint)).toBeVisible())
    fireEvent.click(once)
    fireEvent.click(dialog.getByText("Preview changes"))
    await dialog.findByRole("alert")
    expect(remotePreview).not.toHaveBeenCalled()
    expect(once).not.toBeChecked()
  }, 15000)

  it("refuses expired grants and hides provider error text when retrying", async () => {
    const dialog = await enterTopic()
    await approvePreview()
    grant.mockResolvedValueOnce({ ...ongoing, purpose: "preview", folder_uid: null, allow_future: false,
      expires_at: "2000-01-01T00:00:00Z" })
    fireEvent.click(dialog.getByText("Test rule"))
    await dialog.findByRole("alert")
    expect(remotePreview).not.toHaveBeenCalled()
    remotePreview.mockRejectedValueOnce(new Error("private article or topic"))
    fireEvent.click(dialog.getByLabelText("Allow one remote preview"))
    fireEvent.click(dialog.getByText("Preview changes"))
    await waitFor(() => expect(remotePreview).toHaveBeenCalledWith(base + "/preview?full=true&grant_uid=new-grant"))
    expect(await dialog.findByRole("alert")).not.toHaveTextContent("private article or topic")
    expect(dialog.getByLabelText("Allow one remote preview")).not.toBeChecked()
  }, 15000)

  it("discards in-flight grants when the user edits the topic", async () => {
    const dialog = await enterTopic()
    await approvePreview()
    let release!: () => void
    grant.mockImplementationOnce(() => new Promise((resolve) => {
      release = () => resolve({ ...ongoing, uid: "new-grant", purpose: "preview", folder_uid: null, allow_future: false,
        expires_at: "2099-01-01T00:00:00Z" })
    }))
    fireEvent.click(dialog.getByText("Preview changes"))
    await waitFor(() => expect(grant).toHaveBeenCalledOnce())
    fireEvent.change(dialog.getByLabelText("Topic description"), { target: { value: "lasers" } })
    await act(async () => { release() })
    expect(remotePreview).not.toHaveBeenCalled()
    expect(request).toHaveBeenCalledWith(expect.objectContaining({ method: "DELETE", path: revokePath }))
    expect(dialog.getByText("Preview changes").closest("button")).toBeDisabled()
    expect(dialog.queryByText("Partial sample")).toBeNull()
  }, 15000)

  it("disambiguates same-name feeds and Watchlists in both the source picker and disclosure", async () => {
    request.mockImplementation((req) => req.path.endsWith("/selectors") ? Promise.resolve({
      watchlists: [{ id: 1, uid: "research", name: "Research" }, { id: 3, uid: "other", name: "Research" }],
      groups: [], sources: [{ id: 5, uid: "feed-a-12345678", name: "Daily" }, { id: 6, uid: "feed-b-12345678", name: "Daily" }]
    }) : reply(req))
    await open()
    fireEvent.click(screen.getByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    expect(dialog.getByText("Research (research)")).toBeInTheDocument()
    fireEvent.mouseDown(dialog.getByLabelText("Individual feeds"))
    await screen.findByText("Daily (feed-a-12345678)")
    fireEvent.click(await screen.findByText("Daily (feed-b-12345678)"))
    await approvePreview()
    const disclosure = dialog.getByRole("group", { name: "Model and privacy" })
    expect(disclosure).toHaveTextContent("Watchlists · Research (research)")
    expect(disclosure).toHaveTextContent("Individual feeds · Daily (feed-b-12345678)")
    expect(disclosure).not.toHaveTextContent("Daily (feed-a-12345678)")
    fireEvent.click(dialog.getByText("Test rule"))
    await dialog.findByText("Partial sample")
    expect(grant.mock.calls[0][0].draft.scope).toEqual({
      mode: "selected", watchlist_uids: ["research"], source_uids: ["feed-b-12345678"]
    })
  }, 15000)

  it.each(["edit", "close"])("stops accepted remote previews on %s without touching ongoing access", async (action) => {
    request.mockImplementation(keepRunning)
    remotePreview.mockResolvedValue(runningPreview)
    const dialog = await enterTopic()
    await approvePreview()
    fireEvent.click(dialog.getByText("Preview changes"))
    await dialog.findByText("Cancel preview")
    if (action === "edit") fireEvent.change(dialog.getByLabelText("Topic description"), { target: { value: "lasers" } })
    else fireEvent.click(dialog.getByRole("button", { name: "Close" }))
    await expectStopped()
  }, 15000)

  it("keeps a preview active through a language change and still stops it on close", async () => {
    request.mockImplementation(keepRunning)
    remotePreview.mockResolvedValue(runningPreview)
    const view = renderReader()
    fireEvent.click(await screen.findByText("New Smart Folder"))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.change(dialog.getByLabelText("Folder name"), { target: { value: "New topic" } })
    fireEvent.click(dialog.getByText("Match by meaning"))
    fireEvent.change(dialog.getByLabelText("Topic description"), { target: { value: "quantum optics" } })
    await approvePreview()
    fireEvent.click(dialog.getByText("Preview changes"))
    await dialog.findByText("Cancel preview")
    try {
      language.changed = true
      view.rerender(readerTree())
      expect(request.mock.calls.some(([req]) => req.path === cancelPath || req.path === revokePath)).toBe(false)
      fireEvent.click(dialog.getByRole("button", { name: "Close" }))
      await expectStopped()
    } finally {
      language.changed = false
    }
  }, 15000)

  it("revokes immediately on close and cancels a late operation when its response arrives", async () => {
    request.mockImplementation(keepRunning)
    let release!: () => void
    remotePreview.mockImplementation(() => new Promise((resolve) => { release = () => resolve(runningPreview) }))
    const dialog = await enterTopic()
    await approvePreview()
    fireEvent.click(dialog.getByText("Preview changes"))
    await waitFor(() => expect(release).toBeDefined())
    fireEvent.click(dialog.getByRole("button", { name: "Close" }))
    await waitFor(() => expect(request).toHaveBeenCalledWith(expect.objectContaining({ method: "DELETE", path: revokePath })))
    await act(async () => { release() })
    await expectStopped()
    expect(screen.queryByText("Partial sample")).toBeNull()
  }, 15000)

  it("stops a saved filing preview when reopening setup and never revokes ongoing permission", async () => {
    request.mockImplementation(keepRunning)
    remotePreview.mockResolvedValue(running)
    await open()
    fireEvent.click(await screen.findByText("Preview existing matches"))
    await approvePreview()
    fireEvent.click(screen.getByText("Start preview"))
    await screen.findByText("Cancel preview")
    fireEvent.click(screen.getByText("Preview existing matches"))
    await expectStopped()
    expect(screen.getByText("Revoke remote access")).toBeInTheDocument()
  }, 15000)

  it.each([true, false])("stops an abandoned preview only on same-owner reader exit, same owner=%s", async (sameOwner) => {
    const storage = safeStorage.createSafeStorage()
    let switchOwner!: () => void
    vi.spyOn(storage, "watch").mockImplementation((map) => {
      const initial = { serverUrl: "https://owner.test", authMode: "single-user", apiKey: "fixture-a" }
      switchOwner = () => map.tldwConfig({
        oldValue: initial, newValue: { ...initial, apiKey: "fixture-b" }
      }, "local" as StorageAreaName)
      return true
    })
    vi.spyOn(storage, "unwatch").mockImplementation(() => true)
    vi.spyOn(safeStorage, "createSafeStorage").mockReturnValue(storage)
    request.mockImplementation(keepRunning)
    remotePreview.mockResolvedValue(running)
    const view = renderReader()
    fireEvent.click(await screen.findByText("Physics"))
    fireEvent.click(await screen.findByText("Preview existing matches"))
    await approvePreview()
    fireEvent.click(screen.getByText("Start preview"))
    await screen.findByText("Cancel preview")
    if (sameOwner) {
      view.unmount()
      await expectStopped()
    } else {
      await act(async () => { switchOwner() })
      expect(screen.queryByText("Cancel preview")).toBeNull()
      expect(request.mock.calls.find(([req]) => req.path.includes("/filing/preview"))?.[0].abortSignal.aborted).toBe(true)
      expect(request.mock.calls.some(([req]) => req.path === cancelPath || req.method === "DELETE")).toBe(false)
    }
  }, 15000)

  it("retains retry controls after closing if preview cancellation and revocation both fail", async () => {
    request.mockImplementation(async (req) => {
      if (req.path === cancelPath || req.path === revokePath) throw new Error("private article")
      return keepRunning(req)
    })
    remotePreview.mockResolvedValue(runningPreview)
    const dialog = await enterTopic()
    await approvePreview()
    fireEvent.click(dialog.getByText("Preview changes"))
    await dialog.findByText("Cancel preview")
    fireEvent.click(dialog.getByRole("button", { name: "Close" }))
    await screen.findByText("Retry cancellation")
    await screen.findByText("Retry revocation")
    expect(screen.queryByText(/private article/)).toBeNull()
    request.mockImplementation(keepRunning)
    fireEvent.click(screen.getByText("Retry cancellation"))
    fireEvent.click(screen.getByText("Retry revocation"))
    await waitFor(() => expect(screen.queryByText("Retry cancellation")).toBeNull())
    expect(screen.queryByText("Retry revocation")).toBeNull()
    expect(request.mock.calls.filter(([req]) => req.path === cancelPath)).toHaveLength(2)
    expect(request.mock.calls.filter(([req]) => req.path === revokePath)).toHaveLength(2)
    expect(revoked).toBe(false)
  }, 15000)

  it("discloses the source selector type and clears approval when its label changes", async () => {
    await open()
    fireEvent.click(await screen.findByText("Renew permission"))
    const dialog = within(await screen.findByRole("dialog"))
    expect(dialog.getByText(/A local preview keeps ongoing access/)).toHaveTextContent(remote.endpoint)
    expect(dialog.getByText(/Renaming this folder also keeps/)).toBeInTheDocument()
    await approvePreview()
    const disclosure = within(dialog.getByRole("group", { name: "Model and privacy" }))
    expect(disclosure.getByText(/Watchlists · Research/)).toBeInTheDocument()
    request.mockImplementation((req) => req.path.endsWith("/selectors")
      ? Promise.resolve({ watchlists: [{ id: 1, uid: "research", name: "Science" }], groups: [], sources: [] })
      : reply(req))
    act(() => { window.dispatchEvent(new Event("tldw:reader-changed")) })
    await disclosure.findByText(/Watchlists · Science/)
    expect(dialog.getByLabelText("Allow one remote preview")).not.toBeChecked()
    expect(dialog.getByText("Test rule").closest("button")).toBeDisabled()
    expect(grant).not.toHaveBeenCalled()
  }, 15000)

  it("keeps an offline-only hybrid rule's relevance and grouping thresholds separate", async () => {
    providers = []
    const dialog = await create()
    fireEvent.click(dialog.getByText("Add condition"))
    fireEvent.click(dialog.getAllByText("Match by meaning")[1])
    fireEvent.change(dialog.getByLabelText("Topic description"), { target: { value: "lasers" } })
    fireEvent.change(dialog.getByLabelText("Relevance threshold"), { target: { value: "0.65" } })
    fireEvent.mouseDown(dialog.getByLabelText("Duplicate coverage"))
    fireEvent.click(await screen.findByText("Group similar articles"))
    fireEvent.change(dialog.getByLabelText("Grouping threshold"), { target: { value: "0.95" } })
    expect(dialog.queryByLabelText("Allow one remote preview")).toBeNull()
    fireEvent.click(dialog.getByText("Test rule"))
    await dialog.findByText("Partial sample")
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      method: "POST", path: base + "/preview", body: expect.objectContaining({
        grouping: "similar", similarity_threshold: 0.95,
        rule: { type: "group", operator: "and", children: [
          { type: "predicate", field: "title", operator: "contains", value: "optics" },
          { type: "semantic", topic: "lasers", threshold: 0.65 }
        ] }
      })
    }))
    expect(grant).not.toHaveBeenCalled()
  }, 15000)

  it("keeps offline processing local, explains misses and offers text rules", async () => {
    providers.push(offline)
    const dialog = await create()
    fireEvent.click(dialog.getByText("Match by meaning"))
    await dialog.findByText(/offline-model/)
    fireEvent.click(dialog.getByText("Test rule"))
    fireEvent.click(await dialog.findByText(/No match · Story a/))
    fireEvent.click(dialog.getByText(/Unknown · Story b/))
    await waitFor(() => expect(dialog.getByText(/Score 0\.5 · threshold 0\.8/)).toBeVisible())
    expect(dialog.getByText(/Score unavailable/)).toBeVisible()
    expect(remotePreview).not.toHaveBeenCalled()
    expect(grant).not.toHaveBeenCalled()
    fireEvent.click(dialog.getByText("Use text rules"))
    expect(dialog.getByLabelText("Topic")).toHaveValue("optics")
    expect(dialog.queryByLabelText("Embedding provider")).toBeNull()
  }, 15000)

  it("does not offer semantic controls without the capability", async () => {
    semantic = false
    const dialog = await create()
    expect(dialog.queryByText("Match by meaning")).toBeNull()
    expect(request.mock.calls.some(([req]) => req.path.endsWith("/providers"))).toBe(false)
    expect(grant).not.toHaveBeenCalled()
  })

  it("revokes ongoing access and renews with the exact authored revision on save", async () => {
    await open()
    fireEvent.click(await screen.findByText("Revoke remote access"))
    await waitFor(() => expect(screen.queryByText("Revoke remote access")).toBeNull())
    expect(revoked).toBe(true)
    fireEvent.click(screen.getByText("Edit folder"))
    const dialog = within(await screen.findByRole("dialog"))
    expect(dialog.getByLabelText("Grouping threshold")).toHaveValue("0.90")
    await selectRemote()
    fireEvent.click(dialog.getByLabelText("Title"))
    fireEvent.click(dialog.getByLabelText("Allow ongoing remote processing on save"))
    fireEvent.click(dialog.getByText("Save folder"))
    await waitFor(() => expect(request).toHaveBeenCalledWith(expect.objectContaining({
      method: "PATCH", path: base + "/folder?expected_revision=2&grant_uid=new-grant", body: draft
    })))
    expect(grant).toHaveBeenCalledWith(expect.objectContaining({ purpose: "ongoing", expected_revision: 2, draft }))
  }, 15000)

  it("uses a separate preview grant for saved historical filing and still needs confirmation", async () => {
    await open()
    fireEvent.click(await screen.findByText("Preview existing matches"))
    await approvePreview()
    expect(screen.queryByLabelText("Allow ongoing remote processing on save")).toBeNull()
    fireEvent.click(screen.getByText("Start preview"))
    await screen.findByText("Complete preview")
    expect(grant).toHaveBeenCalledWith(expect.objectContaining({
      draft, expected_revision: 2, purpose: "preview", allow_future: false
    }))
    expect(remotePreview).toHaveBeenCalledWith(base + "/folder/filing/preview?expected_revision=2&grant_uid=new-grant")
    expect(screen.getByLabelText("File existing matches once")).not.toBeChecked()
    expect(screen.getByText("Confirm filing").closest("button")).toBeDisabled()
  }, 15000)

  it("drops saved preview approval if the reader refreshes while reading settings load", async () => {
    await open()
    fireEvent.click(await screen.findByText("Preview existing matches"))
    await approvePreview()
    let release!: () => void
    request.mockImplementation(async (req) => {
      if (req.path.endsWith("/reading-sync")) await new Promise<void>((resolve) => { release = resolve })
      return reply(req)
    })
    fireEvent.click(screen.getByText("Start preview"))
    await waitFor(() => expect(release).toBeDefined())
    act(() => { window.dispatchEvent(new Event("tldw:reader-changed")) })
    await waitFor(() => expect(screen.queryByText("Start preview")).toBeNull())
    await act(async () => { release() })
    expect(grant).not.toHaveBeenCalled()
    expect(remotePreview).not.toHaveBeenCalled()
  }, 15000)

  it("expands clusters by keyboard without reading, targets exact groups and reviews only selected copies", async () => {
    const confirm = vi.spyOn(Modal, "confirm").mockImplementation(() => ({ update: vi.fn(), destroy: vi.fn() }))
    await open()
    const expand = await screen.findByRole("button", { name: /2 similar articles/ })
    expect(screen.queryByRole("article")).toBeNull()
    expand.focus()
    await userEvent.keyboard("[Enter]")
    const overview = screen.getByRole("article", { name: "Story b" })
    fireEvent.click(within(overview).getByText("Why matched?"))
    expect(within(overview).getByText(/Score 0\.86 · threshold 0\.8/)).toBeVisible()
    expect(request.mock.calls.some(([req]) => req.path.includes("/read-"))).toBe(false)
    fireEvent.click(within(overview).getByText("Mark read"))
    await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      body: { origin: "folder", folder_uid: "folder", revision: 2, selection: "group",
        group_uid: "b", group_version: "b-version", action: "read" }
    }))
    await act(async () => { confirm.mock.calls[0][0].onCancel?.() })
    fireEvent.click(within(overview).getByText("2 copies"))
    fireEvent.click(screen.getByLabelText("Select Story b from Feed b"))
    fireEvent.click(screen.getByLabelText("Select Story c from Feed c"))
    fireEvent.click(screen.getAllByText("Mark reviewed")[0])
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(2))
    expect(request).toHaveBeenCalledWith(expect.objectContaining({
      body: { origin: "folder", folder_uid: "folder", revision: 2, selection: "entry", ids: ["b", "c"], action: "review" }
    }))
    await act(async () => { confirm.mock.calls[1][0].onCancel?.() })
  }, 15000)

  it("keeps exact groups available and offers rebuild for incomplete grouping", async () => {
    partial = true
    await open()
    expect(await screen.findByText(/Similarity grouping is incomplete/)).toBeVisible()
    fireEvent.click(await screen.findByText("Rebuild"))
    expect(request).toHaveBeenCalledWith(expect.objectContaining({ method: "POST", path: base + "/folder/rebuild" }))
    expect(grant).not.toHaveBeenCalled()
  })
})
