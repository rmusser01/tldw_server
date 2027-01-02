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

// Every string of this component falls back to its default here; the rest of the locale stays.
const { vectorAction, ...otherSources } = playground.sources
const defaults = i18next.createInstance()
void defaults.init({
  lng: "en",
  resources: { en: { playground: { ...playground, sources: otherSources } } },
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
  overrides: Partial<WorkspaceSource> = {},
  locale = i18n
) => (
  <I18nextProvider i18n={locale}>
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
      expect(dialog).toHaveTextContent(/shared.*your other workspaces/i)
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
    { ...initial, model: "sk-secret:latest" },
    { ...initial, model: "Bearer secret@v1" },
    { ...initial, model: ":latest" },
    { ...initial, provider: "@provider" },
    { ...initial, model: "user:hunter2@10.0.0.5:11434/v1" },
    { ...initial, model: "Authorization: Bearer abc123" },
    { ...initial, model: "key:sk-abc123" },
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
    ["vector_storage_unavailable", "idle", /storage/i],
    ["vector_status_unavailable", "unknown", /could not be read.*refresh the workspace/i],
    ["vector_repair_required", "idle", /missing or damaged.*rebuild/i],
    ["vector_chunk_too_long", "idle", /too long for the embedding model.*smaller chunks/i]
  ] as const)("explains %s while %s", (reason, activity, expected) => {
    render(view(submit(), { availability: "unknown", reason, activity }))
    expect(screen.getByRole("status")).toHaveTextContent(expected)
    expect(screen.queryByRole("button")).toBeNull()
  })

  const reviewed = "b".repeat(64)
  const refusal = (status: number, code: string) => ({ status, details: { detail: { code } } })
  const settleAfterChange = async (
    next: WorkspaceVectorIndex,
    outcome: unknown,
    from: WorkspaceVectorIndex = initial
  ) => {
    let settle!: () => void
    const onSubmit = submit().mockImplementationOnce(() => new Promise((resolve, reject) => {
      settle = () => outcome === "accepted" ? resolve() : reject(outcome)
    }))
    const { rerender } = render(view(onSubmit, from))
    if (from.action === "recheck") fireEvent.click(screen.getByRole("button", { name: "Check index" }))
    else {
      fireEvent.click(trigger())
      fireEvent.click(confirm())
    }
    rerender(view(onSubmit, next))
    await act(async () => settle())
    expect(onSubmit).toHaveBeenCalledTimes(1)
    return (index: WorkspaceVectorIndex) => rerender(view(onSubmit, index))
  }

  it("confirms an accepted request although its status changed, until the next change", async () => {
    const queued = { ...initial, activity: "queued", action: null, reason: "vector_queued" } as const
    const update = await settleAfterChange(queued, "accepted")
    expect(screen.getByRole("status")).toHaveTextContent("Indexing request confirmed.")
    update({ ...queued, activity: "processing", reason: "vector_processing" })
    expect(screen.queryByText(/request confirmed/i)).toBeNull()
  })

  it("reports a finished check although it changed the offer", async () => {
    await settleAfterChange(
      { ...initial, availability: "repair_required", action: "rebuild", predecessor_uuid, generation: 3 },
      "accepted",
      { availability: "unknown", activity: "idle", reason: "vector_storage_unavailable",
        action: "recheck", offer_revision, generation: 3 }
    )
    expect(screen.getByRole("status")).toHaveTextContent("Index check complete.")
  })

  it.each([
    ["a stale offer", refusal(409, "vector_refresh_required"), /details changed/i],
    ["an unknown refusal", refusal(422, "vector_invalid_command"), /details changed/i],
    ["a specific refusal", refusal(413, "vector_limit"), /exceeds the indexing limit/i],
    ["an ended session", refusal(401, "authentication_required"), /sign in again/i],
    ["a lost reply", new Error("lost"), /details changed/i],
    ["a server failure", refusal(503, "vector_unavailable"), /details changed/i],
    ["a failed refresh", new Error("refresh_failed"), /details changed/i]
  ])("explains %s against the changed offer without inviting or blocking it", async (_, error, expected) => {
    const update = await settleAfterChange({ ...initial, offer_revision: reviewed }, error)
    const status = screen.getByRole("status")
    expect(status).toHaveTextContent(expected)
    expect(status).not.toHaveTextContent(/same request|reload/i)
    expect(trigger()).toBeEnabled()
    update({ ...initial, offer_revision: "c".repeat(64) })
    expect(status).not.toHaveTextContent(expected)
  })

  it("explains a failed cancellation although the job moved on", async () => {
    let fail!: () => void
    const onCancel = () => new Promise<void>((_, reject) => { fail = () => reject(new Error("lost")) })
    const { rerender } = render(work(onCancel, "queued"))
    fireEvent.click(screen.getByRole("button", { name: "Cancel indexing" }))
    rerender(work(onCancel, "processing"))
    await act(async () => fail())
    expect(screen.getByRole("status")).toHaveTextContent(/could not cancel/i)
  })

  it.each([
    [refusal(422, "vector_invalid_command"), /refused.*not sent for indexing/i, false],
    [refusal(401, "authentication_required"), /sign in again/i, false],
    [refusal(408, "timeout"), /same request/i, true],
    [refusal(409, "vector_already_indexed"), /same request/i, true],
    [refusal(503, "vector_unavailable"), /same request.*not start a second paid run/i, true],
    [new Error("offline"), /same request/i, true],
    [refusal(429, "vector_quota_exceeded"), /too many requests/i, false]
  ])("separates refusals from uncertain results %#", async (error, expected, uncertain) => {
    render(view(submit().mockRejectedValueOnce(error), initial))
    fireEvent.click(trigger())
    await userEvent.setup().click(confirm())
    const status = screen.getByRole("status")
    expect(status).toHaveTextContent(expected)
    if (!uncertain) expect(status).not.toHaveTextContent(/uncertain|same request/i)
  })

  it.each(["nomic-embed-text:latest", "text-model@v1", "task-embed:latest"])("offers a model tagged like %s", model => {
    render(view(submit(), { ...initial, model }))
    fireEvent.click(trigger())
    expect(screen.getByRole("dialog")).toHaveTextContent(model)
  })

  it.each(["2026-12-19T10:30:00Z", "not a date"])("keeps %s readable without commands", verified_at => {
    render(
      <VectorIndexAction source={{ ...source, statusDetails: { vectorIndex: { ...initial, verified_at } } }} />
    )
    expect(screen.queryAllByText(/Last verified/)).toHaveLength(verified_at === "not a date" ? 0 : 1)
    expect(screen.queryByRole("button")).toBeNull()
    expect(screen.queryByRole("status")).toBeNull()
  })

  it.each([
    ...Object.keys(vectorAction.reasons).map(reason => ({ ...initial, reason, action: null })),
    { ...initial, reason: "vector_dispatch_uncertain" },
    { ...initial, action: "recheck", generation: 3 } as const
  ])("keeps default text identical to the English locale %#", offer => {
    const read = (locale: typeof i18n) => {
      const { unmount } = render(view(submit(), offer, undefined, undefined, locale))
      const review = screen.queryByRole("button", { name: index })
      if (review) fireEvent.click(review)
      const text = document.body.textContent
      unmount()
      return text
    }
    expect(read(defaults)).toBe(read(i18n))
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
