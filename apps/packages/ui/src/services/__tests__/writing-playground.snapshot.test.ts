import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args),
  bgStream: vi.fn(),
  bgUpload: vi.fn()
}))

import {
  exportWritingSnapshot,
  getWritingDefaults,
  importWritingSnapshot,
  listManuscriptAnalyses,
  listManuscriptCharacters,
  listManuscriptCitations,
  listManuscriptPlotHoles,
  listManuscriptPlotLines,
  listManuscriptProjects,
  listManuscriptRelationships,
  listManuscriptWorldInfo,
  listSceneCharacters
} from "@/services/writing-playground"

describe("writing-playground snapshot service wiring", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it.each([
    [listManuscriptCharacters, "characters", { id: "character-1", project_id: "project-1", name: "Ari", role: "hero" }],
    [listManuscriptWorldInfo, "items", { id: "world-1", project_id: "project-1", name: "Harbor", kind: "location" }],
    [listManuscriptRelationships, "relationships", { id: "r1", from_character_id: "c1", to_character_id: "c2", relationship_type: "sibling" }],
    [listManuscriptPlotLines, "plot_lines", { id: "line-1", title: "The return", status: "active" }],
    [listManuscriptPlotHoles, "plot_holes", { id: "hole-1", title: "Missing key", severity: "high" }]
  ] as const)("normalizes manuscript list payloads for %s", async (list, key, item) => {
    mocks.bgRequest.mockResolvedValueOnce([item])
    expect(await list("project-1")).toEqual({ [key]: [item], total: 1 })
    mocks.bgRequest.mockResolvedValueOnce([])
    expect(await list("project-1")).toEqual({ [key]: [], total: 0 })
    const wrapped = { [key]: [item], total: 4 }
    mocks.bgRequest.mockResolvedValueOnce(wrapped)
    expect(await list("project-1")).toEqual(wrapped)
  })

  it("keeps scene-link and citation arrays and the separate project and analysis envelopes", async () => {
    const links = [{ scene_id: "s1", character_id: "c1" }]
    const citations = [{ id: "ref1", scene_id: "s1" }]
    const projects = { projects: [{ id: "p1", title: "My manuscript" }], total: 4 }
    const analyses = { analyses: [{ id: "a1" }], total: 1 }
    mocks.bgRequest.mockResolvedValueOnce(links).mockResolvedValueOnce(citations)
      .mockResolvedValueOnce(projects).mockResolvedValueOnce(analyses)
    expect(await listSceneCharacters("s1")).toEqual(links)
    expect(await listManuscriptCitations("s1")).toEqual(citations)
    expect(await listManuscriptProjects()).toEqual(projects)
    expect(await listManuscriptAnalyses("p1")).toEqual(analyses)
  })

  it("calls snapshot export endpoint", async () => {
    const response = {
      version: 1,
      counts: { sessions: 1, templates: 1, themes: 1 },
      sessions: [{ id: "s1", name: "Session 1", payload: {}, schema_version: 1 }],
      templates: [{ name: "Template 1", payload: {}, schema_version: 1, is_default: false }],
      themes: [{ name: "Theme 1", schema_version: 1, is_default: false, order: 0 }]
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const result = await exportWritingSnapshot()

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/writing/snapshot/export",
        method: "GET"
      })
    )
  })

  it("calls snapshot import endpoint with mode and snapshot payload", async () => {
    const payload = {
      mode: "replace" as const,
      snapshot: {
        sessions: [
          {
            id: "session-restore-1",
            name: "Restored Session",
            payload: { text: "restored" },
            schema_version: 1
          }
        ],
        templates: [
          {
            name: "Restored Template",
            payload: { inst_pre: "<U>" },
            schema_version: 1,
            is_default: true
          }
        ],
        themes: [
          {
            name: "Restored Theme",
            class_name: "restored-theme",
            css: ".restored-theme { color: #123; }",
            schema_version: 1,
            is_default: true,
            order: 0
          }
        ]
      }
    }
    const response = {
      mode: "replace" as const,
      imported: { sessions: 1, templates: 1, themes: 1 }
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const result = await importWritingSnapshot(payload)

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/writing/snapshot/import",
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload
      })
    )
  })

  it("calls defaults catalog endpoint", async () => {
    const response = {
      version: 1,
      templates: [{ name: "default", payload: {}, schema_version: 1, is_default: true }],
      themes: [
        {
          name: "default",
          class_name: "",
          css: "",
          schema_version: 1,
          is_default: true,
          order: 0
        }
      ]
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const result = await getWritingDefaults()

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/writing/defaults",
        method: "GET"
      })
    )
  })
})
