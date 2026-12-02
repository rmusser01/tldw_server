import { describe, expect, it, vi } from "vitest"
import {
  buildResearchWorkspaceServerSourceSignature,
  matchesHydratedWorkspaceBaseline,
  reconcileResearchWorkspaceServerState
} from "../workspace-server-reconcile"
import type { WorkspaceSource } from "@/types/workspace"
import { hydrateWorkspaceFromServer } from "@/store/workspace-api"
import { useWorkspaceStore } from "@/store/workspace"
import { serverWorkspacePayload } from "@/store/__tests__/workspace-activation.fixtures"

const makeSource = (
  overrides: Partial<WorkspaceSource> = {}
): WorkspaceSource => ({
  id: "source-1",
  mediaId: 101,
  title: "Source 1",
  type: "pdf",
  addedAt: new Date("2026-05-23T12:00:00.000Z"),
  ...overrides
})

const makeClient = (existingSources: Array<Record<string, unknown>> = []) => ({
  upsertWorkspace: vi.fn().mockResolvedValue({
    id: "workspace-1",
    name: "Notebook import",
    study_materials_policy: "workspace"
  }),
  getWorkspaceSources: vi.fn().mockResolvedValue(existingSources),
  addWorkspaceSource: vi.fn().mockImplementation(
    async (_workspaceId: string, source: Record<string, unknown>) => ({
      ...source,
      workspace_id: "workspace-1",
      added_at: "2026-05-23T12:00:00Z",
      version: 1
    })
  ),
  updateWorkspaceSourceSelection: vi.fn().mockResolvedValue(undefined)
})

describe("research workspace server reconciliation", () => {
  it("recognizes a fully hydrated baseline without initiating initial writes", async () => {
    useWorkspaceStore.getState().reset()
    const hydrated = await hydrateWorkspaceFromServer("server-research", { fetch: async () => serverWorkspacePayload() })
    useWorkspaceStore.getState().installServerWorkspace(hydrated, { scopeKey: "owner-a", expectedWorkspaceId: useWorkspaceStore.getState().workspaceId })
    const state = useWorkspaceStore.getState()
    const input = { workspaceId: state.workspaceId, workspaceName: state.workspaceName,
      studyMaterialsPolicy: state.studyMaterialsPolicy,
      sourceSignature: buildResearchWorkspaceServerSourceSignature(state.sources),
      selectedSourceSignature: state.selectedSourceIds.join("|"), baseline: state.serverWorkspace }
    expect(matchesHydratedWorkspaceBaseline(input)).toBe(true)
    expect(matchesHydratedWorkspaceBaseline({ ...input, workspaceName: "Changed" })).toBe(false)
    expect(matchesHydratedWorkspaceBaseline({ ...input, selectedSourceSignature: "server-source" })).toBe(false)
    expect(matchesHydratedWorkspaceBaseline({ ...input, studyMaterialsPolicy: "workspace" })).toBe(false)
  })
  it("keeps fetched general policy when a hydrated workspace is renamed (unit double)", async () => {
    const client = makeClient()
    await reconcileResearchWorkspaceServerState({
      client, workspaceId: "workspace-1", workspaceName: "Renamed", sources: [],
      studyMaterialsPolicy: "general"
    })
    expect(client.upsertWorkspace).toHaveBeenCalledWith("workspace-1", {
      name: "Renamed", study_materials_policy: "general"
    })
  })
  it("upserts the workspace and adds missing local sources with valid media ids", async () => {
    const client = makeClient()
    const sources = [
      makeSource({
        id: "source-ready",
        mediaId: 101,
        title: "Ready Source",
        type: "pdf",
        url: "https://example.test/ready.pdf"
      }),
      makeSource({
        id: "source-web",
        mediaId: 102,
        title: "Web Source",
        type: "website",
        url: "https://example.test/web"
      })
    ]

    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      workspaceName: "Notebook import",
      sources,
      selectedSourceIds: ["source-web"]
    })

    expect(client.upsertWorkspace).toHaveBeenCalledWith("workspace-1", {
      name: "Notebook import",
      study_materials_policy: "workspace"
    })
    expect(client.getWorkspaceSources).toHaveBeenCalledWith("workspace-1")
    expect(client.addWorkspaceSource).toHaveBeenNthCalledWith(1, "workspace-1", {
      id: "source-ready",
      media_id: 101,
      title: "Ready Source",
      source_type: "pdf",
      url: "https://example.test/ready.pdf",
      position: 0,
      selected: false
    })
    expect(client.addWorkspaceSource).toHaveBeenNthCalledWith(2, "workspace-1", {
      id: "source-web",
      media_id: 102,
      title: "Web Source",
      source_type: "website",
      url: "https://example.test/web",
      position: 1,
      selected: true
    })
    expect(client.updateWorkspaceSourceSelection).toHaveBeenCalledWith(
      "workspace-1",
      ["source-web"]
    )
    expect(result).toMatchObject({
      workspaceReady: true,
      sourceRowsChecked: true,
      addedSourceIds: ["source-ready", "source-web"],
      skippedSourceIds: [],
      errors: []
    })
  })

  it("skips sources already present by source id or media id and ignores invalid media ids", async () => {
    const client = makeClient([
      {
        id: "source-existing-id",
        media_id: 201
      },
      {
        id: "source-existing-media",
        media_id: 202
      }
    ])
    const sources = [
      makeSource({ id: "source-existing-id", mediaId: 999 }),
      makeSource({ id: "source-new-duplicate-media", mediaId: 202 }),
      makeSource({ id: "source-negative-media", mediaId: -1 }),
      makeSource({ id: "source-nan-media", mediaId: Number.NaN }),
      makeSource({ id: "source-new", mediaId: 203 })
    ]

    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      workspaceName: "Notebook import",
      sources
    })

    expect(client.addWorkspaceSource).toHaveBeenCalledTimes(1)
    expect(client.addWorkspaceSource).toHaveBeenCalledWith(
      "workspace-1",
      expect.objectContaining({
        id: "source-new",
        media_id: 203,
        position: 4
      })
    )
    expect(result.addedSourceIds).toEqual(["source-new"])
    expect(result.skippedSourceIds).toEqual([
      "source-existing-id",
      "source-new-duplicate-media",
      "source-negative-media",
      "source-nan-media"
    ])
    expect(result.errors).toEqual([])
  })

  it("recognizes an already selected server row for multiple local media aliases without changing its version", async () => {
    const client = makeClient([{ id: "server-22", media_id: 77, selected: true }])
    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      sources: [
        makeSource({ id: "local-11", mediaId: 77 }),
        makeSource({ id: "local-copy", mediaId: 77 })
      ],
      selectedSourceIds: ["local-11", "local-copy", "server-22"]
    })

    expect(client.addWorkspaceSource).not.toHaveBeenCalled()
    expect(client.updateWorkspaceSourceSelection).not.toHaveBeenCalled()
    expect(result.skippedSourceIds).toEqual(["local-11", "local-copy"])
    expect(result.errors).toEqual([])
  })

  it("uses a returned creation ID for every alias while retaining unresolved IDs and partial errors", async () => {
    const client = makeClient()
    client.addWorkspaceSource
      .mockResolvedValueOnce({ id: "server-created", media_id: 77, selected: false })
      .mockRejectedValueOnce(new Error("source unavailable"))
    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      sources: [
        makeSource({ id: "local-created", mediaId: 77 }),
        makeSource({ id: "local-copy", mediaId: 77 }),
        makeSource({ id: "local-failed", mediaId: 99 })
      ],
      selectedSourceIds: ["local-copy", "local-created", "local-failed", "unresolved"]
    })

    expect(client.addWorkspaceSource).toHaveBeenCalledTimes(2)
    expect(client.updateWorkspaceSourceSelection).toHaveBeenCalledExactlyOnceWith(
      "workspace-1", ["server-created", "local-failed", "unresolved"]
    )
    expect(result.addedSourceIds).toEqual(["local-created"])
    expect(result.skippedSourceIds).toEqual(["local-copy"])
    expect(result.errors).toEqual(["Failed to add source local-failed: source unavailable"])
  })

  it("prefers an exact source ID over a conflicting media match and includes each selected row once", async () => {
    const client = makeClient([
      { id: "server-by-media", media_id: 77, selected: false },
      { id: "server-exact", media_id: 99, selected: false }
    ])
    await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      sources: [
        makeSource({ id: "server-exact", mediaId: 77 }),
        makeSource({ id: "local-alias", mediaId: 77 })
      ],
      selectedSourceIds: ["server-exact", "local-alias", "server-by-media"]
    })
    expect(client.addWorkspaceSource).not.toHaveBeenCalled()
    expect(client.updateWorkspaceSourceSelection).toHaveBeenCalledExactlyOnceWith(
      "workspace-1", ["server-exact", "server-by-media"]
    )
  })

  it("resolves a selected source after another local alias successfully adds its media", async () => {
    const client = makeClient()
    client.addWorkspaceSource
      .mockRejectedValueOnce(new Error("temporarily unavailable"))
      .mockResolvedValueOnce({ id: "server-retry", media_id: 77, selected: false })
    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      sources: [
        makeSource({ id: "local-first", mediaId: 77 }),
        makeSource({ id: "local-retry", mediaId: 77 })
      ],
      selectedSourceIds: ["local-first"]
    })
    expect(client.updateWorkspaceSourceSelection).toHaveBeenCalledExactlyOnceWith("workspace-1", ["server-retry"])
    expect(result.errors).toEqual(["Failed to add source local-first: temporarily unavailable"])
  })

  it("retains the selected server row when an imported media alias has several existing matches", async () => {
    const client = makeClient([
      { id: "server-unselected", media_id: 77, selected: false },
      { id: "server-selected", media_id: 77, selected: true }
    ])
    await reconcileResearchWorkspaceServerState({
      client, workspaceId: "workspace-1",
      sources: [makeSource({ id: "local-11", mediaId: 77 })],
      selectedSourceIds: ["local-11"]
    })
    expect(client.addWorkspaceSource).not.toHaveBeenCalled()
    expect(client.updateWorkspaceSourceSelection).not.toHaveBeenCalled()
  })

  it("sends needs-review only for sources explicitly added for review", async () => {
    const client = makeClient()

    await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      sources: [
        makeSource({ id: "source-default", mediaId: 601 }),
        makeSource({
          id: "source-review",
          mediaId: 602,
          reviewState: "needs_review"
        })
      ]
    })

    expect(client.addWorkspaceSource).toHaveBeenNthCalledWith(
      1,
      "workspace-1",
      expect.not.objectContaining({ review_state: expect.anything() })
    )
    expect(client.addWorkspaceSource).toHaveBeenNthCalledWith(
      2,
      "workspace-1",
      expect.objectContaining({ review_state: "needs_review" })
    )
  })

  it.each([
    ["all selected", true, true, ["source-b", "source-a", "source-a"]],
    ["none selected", false, false, []],
    ["mixed selection", true, false, ["source-a"]]
  ] as const)(
    "preserves existing source versions during unchanged %s bootstrap",
    async (_name, a, b, selection) => {
      const existing = [
        { id: "source-a", media_id: 501, selected: a, version: 7 },
        { id: "source-b", media_id: 502, selected: b, version: 11 }
      ]
      const client = makeClient(existing)
      const result = await reconcileResearchWorkspaceServerState({
        client,
        workspaceId: "workspace-1",
        sources: [
          makeSource({ id: "source-a", mediaId: 501 }),
          makeSource({ id: "source-b", mediaId: 502 })
        ],
        selectedSourceIds: [...selection]
      })
      expect(client.updateWorkspaceSourceSelection).not.toHaveBeenCalled()
      expect(client.addWorkspaceSource).not.toHaveBeenCalled()
      expect(result.errors).toEqual([])
    }
  )

  it.each([
    { existing: [] },
    { existing: [{ id: "source-a", media_id: 501, selected: false }] }
  ])(
    "retains the selection write for missing desired IDs in %j",
    async ({ existing }) => {
      const client = makeClient(existing)
      await reconcileResearchWorkspaceServerState({
        client,
        workspaceId: "workspace-1",
        sources: [],
        selectedSourceIds: ["missing"]
      })
      expect(
        client.updateWorkspaceSourceSelection
      ).toHaveBeenCalledExactlyOnceWith("workspace-1", ["missing"])
    }
  )

  it("still clears selected server-only rows when local selection otherwise matches", async () => {
    const client = makeClient([
      { id: "source-a", media_id: 501, selected: true },
      { id: "server-only", media_id: 502, selected: true }
    ])
    await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      sources: [makeSource({ id: "source-a", mediaId: 501 })],
      selectedSourceIds: ["source-a"]
    })
    expect(
      client.updateWorkspaceSourceSelection
    ).toHaveBeenCalledExactlyOnceWith("workspace-1", ["source-a"])
  })

  it("reconciles existing backend rows to the canonical local selected source ids", async () => {
    const client = makeClient([
      {
        id: "source-existing-a",
        media_id: 501,
        selected: true
      },
      {
        id: "source-existing-b",
        media_id: 502,
        selected: false
      }
    ])

    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      workspaceName: "Notebook import",
      sources: [
        makeSource({ id: "source-existing-a", mediaId: 501 }),
        makeSource({ id: "source-existing-b", mediaId: 502 })
      ],
      selectedSourceIds: ["source-existing-b"]
    })

    expect(client.addWorkspaceSource).not.toHaveBeenCalled()
    expect(client.updateWorkspaceSourceSelection).toHaveBeenCalledWith(
      "workspace-1",
      ["source-existing-b"]
    )
    expect(result.errors).toEqual([])
  })

  it("reports source add failures and continues adding later sources", async () => {
    const client = makeClient()
    client.addWorkspaceSource
      .mockRejectedValueOnce(new Error("duplicate source row"))
      .mockResolvedValueOnce({
        id: "source-later",
        media_id: 302,
        workspace_id: "workspace-1",
        added_at: "2026-05-23T12:00:00Z",
        version: 1
      })

    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      workspaceName: "Notebook import",
      sources: [
        makeSource({ id: "source-fails", mediaId: 301 }),
        makeSource({ id: "source-later", mediaId: 302 })
      ]
    })

    expect(client.addWorkspaceSource).toHaveBeenCalledTimes(2)
    expect(result.workspaceReady).toBe(true)
    expect(result.sourceRowsChecked).toBe(true)
    expect(result.addedSourceIds).toEqual(["source-later"])
    expect(result.errors).toEqual([
      "Failed to add source source-fails: duplicate source row"
    ])
  })

  it("bounds repeated source add errors while continuing later source attempts", async () => {
    const client = makeClient()
    client.addWorkspaceSource.mockRejectedValue(new Error("source add unavailable"))
    const sources = Array.from({ length: 8 }, (_, index) =>
      makeSource({ id: `source-${index}`, mediaId: 400 + index })
    )

    const result = await reconcileResearchWorkspaceServerState({
      client,
      workspaceId: "workspace-1",
      workspaceName: "Notebook import",
      sources
    })

    expect(client.addWorkspaceSource).toHaveBeenCalledTimes(8)
    expect(result.errors).toHaveLength(5)
    expect(result.errors[0]).toBe(
      "Failed to add source source-0: source add unavailable"
    )
    expect(result.errors.at(-1)).toBe("Additional workspace sync errors omitted.")
  })

  it("builds a stable signature from source identity fields only", () => {
    const first = buildResearchWorkspaceServerSourceSignature([
      makeSource({ id: "source-a", mediaId: 1, title: "A", type: "pdf" }),
      makeSource({ id: "source-b", mediaId: 2, title: "B", type: "website" })
    ])
    const second = buildResearchWorkspaceServerSourceSignature([
      makeSource({
        id: "source-a",
        mediaId: 1,
        title: "A",
        type: "pdf",
        status: "error",
        statusMessage: "Changed status"
      }),
      makeSource({
        id: "source-b",
        mediaId: 2,
        title: "B",
        type: "website",
        status: "ready"
      })
    ])

    expect(second).toBe(first)
  })
})
