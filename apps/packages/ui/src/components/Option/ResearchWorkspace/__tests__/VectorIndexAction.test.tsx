import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { ConfigProvider } from "antd"
import i18next from "i18next"
import { I18nextProvider } from "react-i18next"
import { describe, expect, it, vi } from "vitest"
import playground from "@/assets/locale/en/playground.json"
import { normalizeWorkspaceSourceStatus } from "@/services/workspace-context/normalizers"
import type { VectorIndexCommand, WorkspaceSource, WorkspaceVectorIndex } from "@/types/workspace"
import VectorIndexAction from "../SourcesPane/VectorIndexAction"

const i18n = i18next.createInstance()
void i18n.init({
  lng: "en",
  resources: { en: { playground } },
  interpolation: { escapeValue: false }
})

const offer_revision = "a".repeat(64)
const predecessor_uuid = "bcc776c8-d3fe-4fb8-a595-ddaeb08e38ba"
const initial: WorkspaceVectorIndex = {
  availability: "needs_indexing",
  activity: "idle",
  reason: "needs_indexing",
  action: "initial",
  offer_revision,
  provider: "Example",
  model: "text-model",
  destination: "remote"
}
const source: WorkspaceSource = {
  id: "report",
  mediaId: 12,
  title: "Harbor report",
  type: "pdf",
  addedAt: new Date(0)
}
const submit = () =>
  vi.fn<(command: VectorIndexCommand) => Promise<void>>().mockResolvedValue(undefined)
const view = (
  onSubmit: ReturnType<typeof submit>,
  vectorIndex?: WorkspaceVectorIndex,
  scopeKey = "server/account/workspace",
  overrides: Partial<WorkspaceSource> = {}
) => (
  <I18nextProvider i18n={i18n}>
    <ConfigProvider theme={{ token: { motion: false } }}>
      <VectorIndexAction
        source={{ ...source, ...overrides, statusDetails: { vectorIndex } }}
        scopeKey={scopeKey}
        onSubmit={onSubmit}
      />
    </ConfigProvider>
  </I18nextProvider>
)
const work = (
  onCancel: () => Promise<void>,
  activity: WorkspaceVectorIndex["activity"],
  overrides: Partial<WorkspaceVectorIndex> = {},
  jobType = "workspace_source_reindex"
) => (
  <I18nextProvider i18n={i18n}>
    <VectorIndexAction
      source={{
        ...source,
        statusDetails: {
          vectorIndex: {
            availability: "needs_indexing", activity, reason: `vector_${activity}`, ...overrides
          },
          job: {
            id: 31, uuid: predecessor_uuid, status: "queued", jobType,
            progressPercent: null, progressMessage: null, errorMessage: null
          }
        }
      }}
      scopeKey="server/account/workspace"
      onSubmit={submit()}
      onCancel={onCancel}
    />
  </I18nextProvider>
)
const index = "Index for vector search"
const trigger = () => screen.getByRole("button", { name: index })
const confirm = (name = index) => within(screen.getByRole("dialog")).getByRole("button", { name })

describe("VectorIndexAction", () => {
  it.each([
    [index, { action: "initial", offer_revision }],
    ["Retry", { action: "retry", offer_revision, predecessor_uuid }],
    ["Rebuild", { action: "rebuild", offer_revision, predecessor_uuid, generation: 2 }]
  ] as const)(
    "requires reviewed consent for %s and submits only command fields",
    async (label, command) => {
      const onSubmit = submit()
      const local = command.action === "retry"
      render(
        view(onSubmit, {
          ...initial,
          ...command,
          activity: local ? "failed" : "idle",
          availability: command.action === "rebuild" ? "repair_required" : "needs_indexing",
          destination: local ? "local" : "remote"
        })
      )
      const user = userEvent.setup()
      await user.click(screen.getByRole("button", { name: label }))
      const dialog = screen.getByRole("dialog", { name: /Harbor report/ })
      expect(dialog).toHaveAccessibleDescription(/Example.*text-model.*Charges may apply/)
      expect(dialog).toHaveTextContent("Example")
      expect(dialog).toHaveTextContent("text-model")
      expect(dialog).toHaveTextContent(local ? /local/i : /remote/i)
      expect(dialog).toHaveTextContent(/source's text/)
      expect(dialog).toHaveTextContent(/charges may apply/i)
      expect(dialog).toHaveTextContent(/other references.*this account/i)
      expect(onSubmit).not.toHaveBeenCalled()
      await user.click(confirm(label))
      expect(onSubmit.mock.calls).toEqual([[command]])
    }
  )

  it("cancels by keyboard and restores focus without sending anything", async () => {
    const onSubmit = submit()
    const user = userEvent.setup()
    render(view(onSubmit, initial))
    trigger().focus()
    await user.keyboard("{Enter}")
    await waitFor(() => expect(screen.getByRole("button", { name: "Cancel" })).toHaveFocus())
    await user.keyboard("{Escape}")
    await waitFor(() => expect(trigger()).toHaveFocus())
    expect(screen.queryByRole("dialog")).toBeNull()
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it.each([
    undefined,
    { ...initial, action: null },
    { ...initial, destination: null },
    { ...initial, offer_revision: "malformed" },
    { ...initial, provider: null },
    { ...initial, model: "https://secret.example" },
    { ...initial, action: "retry" },
    { ...initial, action: "rebuild", predecessor_uuid },
    { ...initial, action: "recheck", generation: 0 }
  ] as const)("hides absent or incomplete offer %#", (offer) => {
    render(view(submit(), offer))
    expect(screen.queryByRole("button")).toBeNull()
  })

  it("checks storage directly without provider, payment or job fields", async () => {
    const onSubmit = submit()
    render(
      view(onSubmit, {
        availability: "unknown",
        activity: "idle",
        reason: "vector_storage_unavailable",
        action: "recheck",
        offer_revision,
        generation: 3
      })
    )
    const check = screen.getByRole("button", { name: "Check index" })
    expect(check).toHaveAccessibleDescription(/no provider.*free/i)
    await userEvent.setup().click(check)
    expect(screen.queryByRole("dialog")).toBeNull()
    expect(onSubmit.mock.calls).toEqual([[{ action: "recheck", offer_revision, generation: 3 }]])
  })

  it.each([
    { offer: { offer_revision: "b".repeat(64) } },
    { offer: { model: "new-model" } },
    { offer: { action: null } },
    { scope: "server/other/workspace" },
    { scope: "other/account/workspace" },
    { scope: "server/account/other" },
    { source: { id: "other" } },
    { source: { mediaId: 13 } }
  ])("discards stale consent permanently on change %#", async (change) => {
    const onSubmit = submit()
    const { rerender } = render(view(onSubmit, initial))
    fireEvent.click(trigger())
    expect(confirm()).toBeEnabled()
    rerender(view(onSubmit, { ...initial, ...change.offer }, change.scope, change.source))
    rerender(view(onSubmit, initial))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it("locks through refresh and recovers a lost response only with the identical command", async () => {
    let reject!: (error: Error) => void
    const onSubmit = submit().mockImplementationOnce(
      () =>
        new Promise((_, fail) => {
          reject = fail
        })
    )
    render(view(onSubmit, initial))
    fireEvent.click(trigger())
    const ok = confirm()
    fireEvent.click(ok)
    fireEvent.click(ok)
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(trigger()).toBeDisabled()
    await act(async () => reject(new Error("secret")))
    expect(screen.getByRole("status")).toHaveTextContent(/same request/i)
    expect(document.body).not.toHaveTextContent("secret")
    fireEvent.click(trigger())
    await userEvent.setup().click(confirm())
    expect(onSubmit.mock.calls[1]).toEqual(onSubmit.mock.calls[0])
  })

  it("does not offer replay after failed refresh or carry it to a new revision", async () => {
    const onSubmit = submit().mockRejectedValueOnce(new Error("refresh_failed"))
    const { rerender } = render(view(onSubmit, initial))
    fireEvent.click(trigger())
    await userEvent.setup().click(confirm())
    expect(screen.getByRole("status")).toHaveTextContent(/reload/i)
    expect(screen.queryByRole("button", { name: index })).toBeNull()
    rerender(view(onSubmit, { ...initial, offer_revision: "c".repeat(64) }))
    expect(trigger()).toBeEnabled()
    expect(screen.queryByText(/reload/i)).toBeNull()
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it("does not transfer late errors to another account", async () => {
    let reject!: (error: Error) => void
    const onSubmit = submit().mockImplementationOnce(
      () =>
        new Promise((_, fail) => {
          reject = fail
        })
    )
    const { rerender } = render(view(onSubmit, initial))
    fireEvent.click(trigger())
    fireEvent.click(confirm())
    rerender(view(onSubmit, initial, "other"))
    await act(async () => reject(new Error("refresh_failed")))
    expect(screen.queryByText(/reload/i)).toBeNull()
    expect(trigger()).toBeEnabled()
  })

  it("keeps consent across unchanged polls, then drops recovery when refresh finds live work", async () => {
    let reject!: (error: Error) => void
    const onSubmit = submit().mockImplementationOnce(
      () =>
        new Promise((_, fail) => {
          reject = fail
        })
    )
    const { rerender } = render(view(onSubmit, initial))
    fireEvent.click(trigger())
    rerender(view(onSubmit, { ...initial }))
    fireEvent.click(confirm())
    rerender(
      view(onSubmit, {
        ...initial,
        activity: "processing",
        action: null,
        reason: "vector_worker_unavailable"
      })
    )
    await act(async () => reject(new Error("lost response")))
    expect(screen.getByRole("status")).toHaveTextContent(/delayed/i)
    expect(screen.queryByText(/same request/i)).toBeNull()
    expect(screen.queryByRole("button")).toBeNull()
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it.each(["queued", "processing"] as const)("cancels %s work by keyboard and announces the result", async activity => {
    let finish!: () => void
    const onCancel = vi.fn(() => new Promise<void>(resolve => { finish = resolve }))
    const { rerender } = render(work(onCancel, activity))
    const user = userEvent.setup()
    await user.tab()
    if (document.activeElement === screen.getByRole("status")) await user.tab()
    expect(screen.getByRole("button", { name: "Cancel indexing" })).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(screen.getByRole("button", { name: "Cancel indexing" })).toBeDisabled()
    expect(screen.getByRole("status")).toHaveFocus()
    expect(screen.getByRole("status")).toHaveTextContent(/waiting for the server/i)
    rerender(work(onCancel, "cancelled", { reason: "vector_dispatch_uncertain" }))
    await act(async () => finish())
    expect(onCancel).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole("button")).toBeNull()
    expect(screen.getByRole("status")).toHaveTextContent(/cancelled.*already have charged/i)
    expect(screen.getByRole("status")).toHaveFocus()
  })

  it("explains a failed cancellation and allows another attempt", async () => {
    const onCancel = vi.fn(async () => { throw new Error("secret") })
    render(work(onCancel, "queued"))
    await userEvent.setup().click(screen.getByRole("button", { name: "Cancel indexing" }))
    expect(screen.getByRole("status")).toHaveTextContent(/could not cancel/i)
    expect(document.body).not.toHaveTextContent("secret")
    expect(screen.getByRole("button", { name: "Cancel indexing" })).toBeEnabled()
  })

  it("never offers to cancel saving, finished work or an ingest", () => {
    const onCancel = vi.fn(async () => {})
    const { rerender } = render(work(onCancel, "verifying"))
    expect(screen.queryByRole("button")).toBeNull()
    rerender(work(onCancel, "failed"))
    expect(screen.queryByRole("button")).toBeNull()
    rerender(work(onCancel, "queued", {}, "media_ingest_item"))
    expect(screen.queryByRole("button")).toBeNull()
  })

  it("announces verification without announcing timestamp changes on every poll", () => {
    const onSubmit = submit()
    const verified_at = "2026-12-19T10:30:00Z"
    const { rerender } = render(view(onSubmit, initial))
    rerender(
      view(onSubmit, { availability: "ready", activity: "idle", reason: "verified", verified_at })
    )
    const status = screen.getByRole("status")
    expect(status).toHaveTextContent(/ready/i)
    expect(screen.getByText(/Last verified/)).toBeInTheDocument()
    expect(status).not.toHaveTextContent(/Last verified/)
  })

  const renderBlockedRetry = (blocked_reason: string) => {
    const { statusDetails } = normalizeWorkspaceSourceStatus({
      id: source.id,
      workspace_id: "workspace",
      media_id: source.mediaId,
      title: source.title,
      source_type: source.type,
      url: null,
      selected: true,
      state: "partially_queryable",
      status_reason: "fts_ready",
      readiness: {
        metadata_ready: true,
        text_extracted: true,
        fts_ready: true,
        vector_ready: false,
        citation_ready: true,
        summary_ready: false,
        tool_accessible: true
      },
      progress_percent: null,
      progress_message: null,
      job: null,
      updated_at: null,
      vector_index: {
        availability: "unknown",
        activity: "failed",
        reason: "vector_dispatch_uncertain",
        action: null,
        blocked_reason
      }
    })
    render(view(submit(), statusDetails.vectorIndex))
  }

  it.each([
    ["vector_queue_paused", /queue is paused/i],
    ["vector_worker_unavailable", /no indexing worker is available/i]
  ] as const)("shows the prior-charge warning alongside %s", (blocked_reason, expected) => {
    renderBlockedRetry(blocked_reason)
    const status = screen.getByRole("status")
    expect(status).toHaveTextContent(/already have charged/i)
    expect(status).toHaveTextContent(expected)
    expect(screen.queryByRole("button")).toBeNull()
  })

  it("keeps the prior-charge warning without echoing an unknown blocker", () => {
    renderBlockedRetry("private server detail")
    expect(screen.getByRole("status")).toHaveTextContent(/already have charged/i)
    expect(document.body).not.toHaveTextContent("private server detail")
  })

  it("requires fresh consent including possible prior charges after uncertain dispatch", () => {
    render(
      view(submit(), {
        ...initial,
        activity: "failed",
        action: "retry",
        predecessor_uuid,
        reason: "vector_dispatch_uncertain"
      })
    )
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(screen.getByRole("dialog")).toHaveTextContent(/already have charged/i)
  })

  it.each([
    ["vector_worker_unavailable", "queued", /delayed/i],
    ["vector_worker_unavailable", "idle", /worker/i],
    ["vector_dispatch_uncertain", "failed", /charged/i],
    ["vector_permission_denied", "idle", /permission/i],
    ["vector_storage_unavailable", "idle", /storage/i]
  ] as const)("explains %s while %s", (reason, activity, expected) => {
    render(view(submit(), { availability: "unknown", reason, activity }))
    expect(screen.getByRole("status")).toHaveTextContent(expected)
    expect(screen.queryByRole("button")).toBeNull()
  })

  it("maps only safe command errors and never echoes the status reason", async () => {
    const onSubmit = submit().mockRejectedValueOnce({
      details: { detail: { code: "vector_queue_paused", message: "secret" } }
    })
    render(view(onSubmit, { ...initial, reason: "secret" }))
    fireEvent.click(trigger())
    await userEvent.setup().click(confirm())
    expect(screen.getByRole("status")).toHaveTextContent(/queue.*paused/i)
    expect(document.body).not.toHaveTextContent("secret")
  })
})
