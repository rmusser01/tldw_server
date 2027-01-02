import { describe, expect, it } from "vitest"
import {
  matchWorkspaceSourceStatuses,
  normalizeWorkspaceSourceStatus,
  selectedWorkspaceVectorSummary
} from "@/services/workspace-context/normalizers"
import type { WorkspaceSourceStatusApiResponse } from "@/services/tldw/domains/workspace-api"
import type { WorkspaceSource } from "@/types/workspace"
import {
  applyWorkspaceSnapshot,
  buildWorkspaceBundleSnapshot,
  buildWorkspaceSnapshot,
  buildWorkspaceUndoSnapshot,
  reviveSources,
  useWorkspaceStore
} from "../workspace"

const evidence = {
  availability: "repair_required",
  activity: "idle",
  reason: "missing",
  verified_at: null
} as const
const offer = {
  ...evidence,
  action: "rebuild",
  offer_revision: "b".repeat(64),
  predecessor_uuid: "bd09beef-7597-48fb-acaf-15d1a135ff97",
  generation: 4,
  provider: "example",
  model: "model-1",
  destination: "remote"
} as const
const source: WorkspaceSource = {
  id: "source", mediaId: 7, title: "Source", type: "text", addedAt: new Date(),
  statusDetails: { vectorIndex: offer }
}
const row = {
  id: source.id, workspace_id: "ws", media_id: 7, state: "queryable",
  vector_index: { ...offer, secret: "not-for-display" }
} as unknown as WorkspaceSourceStatusApiResponse

describe("workspace vector offer lifetime", () => {
  it("projects only known offer fields from live status and never invents legacy actions", () => {
    expect(normalizeWorkspaceSourceStatus(row).statusDetails.vectorIndex).toEqual(offer)
    for (const vector_index of [null, undefined, evidence]) {
      expect(normalizeWorkspaceSourceStatus({ ...row, vector_index }).statusDetails.vectorIndex?.action)
        .toBeUndefined()
    }
  })

  it("matches evidence but not offers through local media aliases", () => {
    const aliases = matchWorkspaceSourceStatuses(
      { workspace_id: "ws", sources: [row], summary: {
        total: 1, selected: 1, queryable: 1, partially_queryable: 0, processing: 0, failed: 0, missing: 0
      } },
      [{ ...source, id: "local" }], true
    )
    expect(aliases.get("local")?.vector_index).toEqual(evidence)
  })

  it("recounts a command response before a new server summary arrives", () => {
    const summary = { selected: 1, verified: 1, availability: "ready" } as const
    const matches = new Map([[source.id, { ...row, selected: true }]])
    expect(selectedWorkspaceVectorSummary(summary, matches, [source], false))
      .toEqual({ selected: 1, verified: 0, availability: "repair_required" })
  })

  it("keeps only evidence in snapshots, exports, storage and rehydration", () => {
    const state = { ...useWorkspaceStore.getState(), workspaceId: "ws", sources: [source] }
    const snapshot = buildWorkspaceSnapshot(state)
    const cached = { ...snapshot, workspaceId: "other", sources: [source] }
    const partialize = useWorkspaceStore.persist.getOptions().partialize!
    const persisted = partialize({ ...state, workspaceSnapshots: { other: cached } })
    for (const sources of [
      snapshot.sources,
      applyWorkspaceSnapshot(cached).sources,
      buildWorkspaceUndoSnapshot(state).sources,
      buildWorkspaceBundleSnapshot(cached).sources,
      persisted.workspaceSnapshots.ws.sources,
      persisted.workspaceSnapshots.other.sources,
      reviveSources([source])
    ]) {
      expect(sources[0].statusDetails?.vectorIndex).toEqual(evidence)
    }
    expect(source.statusDetails?.vectorIndex).toEqual(offer)
  })
})
