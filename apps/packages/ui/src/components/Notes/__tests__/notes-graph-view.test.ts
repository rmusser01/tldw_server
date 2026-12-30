import type {
  NotesGraphEdge,
  NotesGraphEdgeType,
  NotesGraphNode,
  NotesGraphResponse
} from "@/services/note-graph-suggestions"
import { describe, expect, it } from "vitest"

import {
  NOTES_GRAPH_TREE_LAYOUT_LIMIT,
  graphTagPositions,
  keepLinkedNotes,
  resolveNotesGraphCanvasLayout
} from "../notes-graph-view"

const node = (id: string): NotesGraphNode => ({
  id,
  type: id.startsWith("note:") ? "note" : id.startsWith("tag:") ? "tag" : "source",
  label: id,
  created_at: null,
  deleted: false,
  degree: null,
  tag_count: null,
  primary_source_id: null
})

const edge = (
  source: string,
  target: string,
  type: NotesGraphEdgeType
): NotesGraphEdge => ({
  id: `${type}:${source}:${target}`,
  source,
  target,
  type,
  directed: false,
  weight: null,
  label: null
})

const graph = (nodes: string[], edges: NotesGraphEdge[]): NotesGraphResponse => ({
  nodes: nodes.map(node),
  edges,
  truncated: false,
  truncated_by: [],
  has_more: false,
  cursor: null,
  limits: { max_nodes: 625, max_edges: 1200, max_degree: 40 },
  radius_cap_applied: false,
  active_note_count: nodes.length,
  all_notes_note_cap: 500,
  all_notes_eligible: true,
  manual_link_authorized: false
})

describe("graphTagPositions", () => {
  it("groups by the first tag regardless of response order, keeping all nodes distinct", () => {
    const data = graph(
      ["note:z", "note:a", "note:both", "tag:z", "tag:a", "note:free", "source:web"],
      [
        edge("note:both", "tag:z", "tag_membership"),
        edge("note:both", "tag:a", "tag_membership"),
        edge("note:a", "tag:a", "tag_membership"),
        edge("note:z", "tag:z", "tag_membership"),
        edge("note:free", "tag:missing", "tag_membership")
      ]
    )
    const ids = data.nodes.map(n => n.id).concat("suggestion:1")
    const positions = graphTagPositions(data, ids)
    expect(Object.keys(positions).sort()).toEqual([...ids].sort())
    expect(new Set(Object.values(positions).map(p => JSON.stringify(p))).size).toBe(ids.length)
    const distance = (id: string, tag: string) => Math.hypot(
      positions[id].x - positions[tag].x, positions[id].y - positions[tag].y
    )
    expect(distance("note:both", "tag:a")).toBeLessThan(distance("note:both", "tag:z"))
    expect(distance("note:z", "tag:z")).toBeLessThan(distance("note:z", "tag:a"))
    expect(graphTagPositions({
      ...data, nodes: [...data.nodes].reverse(), edges: [...data.edges].reverse()
    }, [...ids].reverse())).toEqual(positions)
  })

  it("packs a library with no tag data without dropping or overlapping notes", () => {
    const ids = Array.from({ length: 500 }, (_, i) => `note:${i}`)
    const positions = graphTagPositions(graph(ids, []), ids)
    expect(new Set(Object.values(positions).map(p => JSON.stringify(p))).size).toBe(500)
  })
})

const ALL_EDGES = new Set<NotesGraphEdgeType>([
  "manual",
  "wikilink",
  "backlink",
  "tag_membership",
  "source_membership"
])

describe("keepLinkedNotes (NL-11 'Linked notes only')", () => {
  const library = graph(
    ["note:a", "note:b", "note:lonely", "tag:reading", "tag:orphan-tag", "source:web"],
    [
      edge("note:a", "note:b", "wikilink"),
      edge("note:a", "tag:reading", "tag_membership"),
      edge("note:lonely", "tag:orphan-tag", "tag_membership"),
      edge("note:b", "source:web", "source_membership")
    ]
  )

  it("keeps notes joined to another note, with their tags and sources", () => {
    const filtered = keepLinkedNotes(library, ALL_EDGES)

    expect(filtered.nodes.map((entry) => entry.id)).toEqual([
      "note:a",
      "note:b",
      "tag:reading",
      "source:web"
    ])
    expect(filtered.edges.map((entry) => entry.id)).toEqual([
      "wikilink:note:a:note:b",
      "tag_membership:note:a:tag:reading",
      "source_membership:note:b:source:web"
    ])
  })

  it("does not count a hidden link type or a shared tag as a link", () => {
    const filtered = keepLinkedNotes(
      library,
      new Set<NotesGraphEdgeType>(["tag_membership"])
    )

    expect(filtered.nodes).toEqual([])
  })

  it("keeps the focus note even when it has no links", () => {
    const filtered = keepLinkedNotes(library, ALL_EDGES, ["note:lonely"])

    expect(filtered.nodes.map((entry) => entry.id)).toContain("note:lonely")
    expect(filtered.nodes.map((entry) => entry.id)).toContain("tag:orphan-tag")
  })

  it("counts distinct neighboring notes before pruning, ignoring hidden and reciprocal links", () => {
    const loaded = graph(
      ["note:a", "note:b", "note:c", "note:d", "tag:work"],
      [
        edge("note:a", "note:b", "wikilink"),
        edge("note:b", "note:a", "backlink"),
        edge("note:c", "note:a", "manual"),
        edge("note:b", "note:b", "manual"),
        edge("note:b", "tag:work", "tag_membership"),
        edge("note:a", "tag:work", "tag_membership")
      ]
    )
    loaded.nodes[1].has_note_links = true
    const result = keepLinkedNotes(loaded, ALL_EDGES, ["note:d"], 2)
    expect(result.nodes.map(({ id }) => id)).toEqual(["note:a", "note:d", "tag:work"])
    expect(result.edges.map(({ id }) => id)).toEqual(["tag_membership:note:a:tag:work"])
    expect(keepLinkedNotes(loaded, new Set(["wikilink", "backlink"]), [], 2).nodes).toEqual([])
  })
})

describe("keepLinkedNotes with the server's link status (NL-11 review)", () => {
  it("keeps a note the server says is linked, even when the degree cap dropped its edges", () => {
    const hub = graph(["note:hub", "note:spoke", "note:alone"], [])
    hub.nodes[0].has_note_links = true
    hub.nodes[1].has_note_links = true
    hub.nodes[2].has_note_links = false

    expect(keepLinkedNotes(hub, ALL_EDGES).nodes.map((entry) => entry.id)).toEqual([
      "note:hub",
      "note:spoke"
    ])
  })

  it("does not count semantic similarity as a link when the server sends no status", () => {
    const similar = graph(
      ["note:a", "note:b"],
      [edge("note:a", "note:b", "semantic")]
    )

    expect(
      keepLinkedNotes(similar, new Set<NotesGraphEdgeType>([...ALL_EDGES, "semantic"])).nodes
    ).toEqual([])
  })
})

describe("resolveNotesGraphCanvasLayout", () => {
  it("keeps Tree for a graph it lays out quickly", () => {
    expect(resolveNotesGraphCanvasLayout("dagre", 120, 300)).toBe("dagre")
  })

  it("uses Rings instead of Tree above the measured size limits", () => {
    expect(
      resolveNotesGraphCanvasLayout("dagre", NOTES_GRAPH_TREE_LAYOUT_LIMIT.nodes + 1, 10)
    ).toBe("concentric")
    expect(
      resolveNotesGraphCanvasLayout("dagre", 10, NOTES_GRAPH_TREE_LAYOUT_LIMIT.edges + 1)
    ).toBe("concentric")
  })

  it("leaves the other layouts alone at any size", () => {
    expect(resolveNotesGraphCanvasLayout("grid", 625, 1200)).toBe("grid")
    expect(resolveNotesGraphCanvasLayout("circle", 625, 1200)).toBe("circle")
  })
})
