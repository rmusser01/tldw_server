import { describe, expect, it, vi } from "vitest"
import {
  buildResearchWorkspaceServerSourceSignature,
  reconcileResearchWorkspaceServerState
} from "../workspace-server-reconcile"
import type { WorkspaceSource } from "@/types/workspace"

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
  addWorkspaceSource: vi
    .fn()
    .mockImplementation(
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
  it.each(["before", "upsert", "read", "add"])(
    "stops dispatch after its view expires at %s",
    async (boundary) => {
      const client = makeClient()
      let current = boundary !== "before"
      const ready = vi.fn()
      if (boundary === "upsert")
        client.upsertWorkspace.mockImplementationOnce(async () => {
          current = false
          return { id: "workspace-1" }
        })
      if (boundary === "read")
        client.getWorkspaceSources.mockImplementationOnce(async () => {
          current = false
          return []
        })
      if (boundary === "add")
        client.addWorkspaceSource.mockImplementationOnce(async () => {
          current = false
          return { id: "source-1" }
        })
      await reconcileResearchWorkspaceServerState({
        client,
        workspaceId: "workspace-1",
        sources: [makeSource(), makeSource({ id: "source-2", mediaId: 102 })],
        selectedSourceIds: ["source-1"],
        onWorkspaceReady: ready,
        isCurrent: () => current
      })
      expect(client.upsertWorkspace).toHaveBeenCalledTimes(
        boundary === "before" ? 0 : 1
      )
      expect(ready).toHaveBeenCalledTimes(
        ["before", "upsert"].includes(boundary) ? 0 : 1
      )
      expect(client.getWorkspaceSources).toHaveBeenCalledTimes(
        ["before", "upsert"].includes(boundary) ? 0 : 1
      )
      expect(client.addWorkspaceSource).toHaveBeenCalledTimes(
        boundary === "add" ? 1 : 0
      )
      expect(client.updateWorkspaceSourceSelection).not.toHaveBeenCalled()
    }
  )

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
    expect(client.addWorkspaceSource).toHaveBeenNthCalledWith(
      1,
      "workspace-1",
      {
        id: "source-ready",
        media_id: 101,
        title: "Ready Source",
        source_type: "pdf",
        url: "https://example.test/ready.pdf",
        position: 0,
        selected: false
      }
    )
    expect(client.addWorkspaceSource).toHaveBeenNthCalledWith(
      2,
      "workspace-1",
      {
        id: "source-web",
        media_id: 102,
        title: "Web Source",
        source_type: "website",
        url: "https://example.test/web",
        position: 1,
        selected: true
      }
    )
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
    client.addWorkspaceSource.mockRejectedValue(
      new Error("source add unavailable")
    )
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
    expect(result.errors.at(-1)).toBe(
      "Additional workspace sync errors omitted."
    )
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

it("opens an owned native graph read-only and persists a witnessed unlink and reorder", async () => {
  const sources = [1, 2, 3].map(mediaId => makeSource({ id: "local-" + mediaId, mediaId }))
  const native = sources.map(s => ({ id: "server-" + s.mediaId, media_id: s.mediaId, selected: true }))
  const client = {
    ...makeClient(native),
    getWorkspace: vi.fn().mockResolvedValue({ id: "w", source_revision: "rev-1" }),
    applyWorkspaceSourceLayout: vi.fn().mockResolvedValue(undefined),
  }
  const remember = vi.fn()
  const layout = { restored: true, scopeKey: "account", options: {}, previous: null, remember }
  const initial = await reconcileResearchWorkspaceServerState({ client, workspaceId: "w", sources, selectedSourceIds: sources.map(s => s.id), layout })
  expect(initial.errors).toEqual([])
  expect(client.upsertWorkspace).not.toHaveBeenCalled()
  expect(client.updateWorkspaceSourceSelection).not.toHaveBeenCalled()
  const result = await reconcileResearchWorkspaceServerState({
    client, workspaceId: "w", sources: [sources[2], sources[0]], selectedSourceIds: [sources[2].id, sources[0].id],
    layout: { ...layout, previous: remember.mock.calls[0][0] },
  })
  expect(result.errors).toEqual([])
  expect(client.applyWorkspaceSourceLayout).toHaveBeenCalledWith("w", {
    expected_revision: "rev-1", ordered_ids: ["server-3", "server-1"], remove_ids: ["server-2"],
  }, {})
  expect(client.updateWorkspaceSourceSelection).not.toHaveBeenCalled()
})

it("pins a browser selection to the fresh revision and keeps a peer's selected addition", async () => {
  const local = makeSource({ id: "one", mediaId: 1 })
  const remote = { id: "one", media_id: 1, selected: true }
  const addition = { id: "peer", media_id: 2, selected: true }
  const client = {
    ...makeClient(),
    getWorkspace: vi.fn().mockResolvedValueOnce({ source_revision: "old" }).mockResolvedValueOnce({ source_revision: "fresh" }),
    getWorkspaceSources: vi.fn().mockResolvedValueOnce([remote]).mockResolvedValueOnce([remote, addition]),
  }
  const result = await reconcileResearchWorkspaceServerState({
    client, workspaceId: "w", sources: [local], selectedSourceIds: [],
    layout: {
      restored: true, scopeKey: "account", options: {}, remember: vi.fn(),
      previous: { scopeKey: "account", workspaceId: "w", local: [local], selected: ["one"], native: [remote] },
    },
  })
  expect(result.errors).toEqual([])
  expect(client.updateWorkspaceSourceSelection).toHaveBeenCalledWith("w", ["peer"], { expectedRevision: "fresh" })
})
