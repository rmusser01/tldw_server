import type { NotesGraphResponse } from "@/services/note-graph-suggestions"
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within
} from "@testing-library/react"
import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import NotesGraphCanvas, {
  type NotesGraphCanvasHandle
} from "../NotesGraphCanvas"
import NotesGraphToolbar from "../NotesGraphToolbar"

type CytoscapeTestEvent = {
  target: {
    id: () => string
    data: (key: string) => unknown
    hasClass: (name: string) => boolean
  }
}

type CytoscapeTestElement = {
  data: Record<string, unknown>
  classes?: string
  selectable?: boolean
}

type CytoscapeTestStyle = {
  selector: string
  style: Record<string, unknown>
}

type CytoscapeTestConfig = {
  elements: CytoscapeTestElement[]
  style: CytoscapeTestStyle[]
  layout: Record<string, unknown>
}

const { cyHandlers, mockCytoscapeFactory, mockCyInstance, resetCyState } =
  vi.hoisted(() => {
    const handlers: Record<string, (event: CytoscapeTestEvent) => void> = {}
    let zoomLevel = 1
    let minZoom = 0.2
    let panPosition = { x: 0, y: 0 }
    const nodes = { toggleClass: vi.fn() }
    const instance = {
      nodes: () => nodes,
      on: vi.fn(),
      fit: vi.fn(),
      minZoom: vi.fn((next?: number) => {
        if (next !== undefined) minZoom = next
        return minZoom
      }),
      destroy: vi.fn(),
      zoom: vi.fn(),
      pan: vi.fn()
    }
    instance.on.mockImplementation(
      (
        event: string,
        selectorOrHandler: string | ((event: CytoscapeTestEvent) => void),
        maybeHandler?: (event: CytoscapeTestEvent) => void
      ) => {
        handlers[
          typeof selectorOrHandler === "string"
            ? `${event}:${selectorOrHandler}`
            : event
        ] =
          typeof selectorOrHandler === "string"
            ? (maybeHandler as (event: CytoscapeTestEvent) => void)
            : selectorOrHandler
        return instance
      }
    )
    instance.zoom.mockImplementation((requested?: number) => {
      const next = requested === undefined ? undefined : Math.max(minZoom, requested)
      if (typeof next === "number") {
        zoomLevel = next
        instance.on.mock.calls.find(([event]) => event === "zoom")?.[1]()
        return instance
      }
      return zoomLevel
    })
    instance.pan.mockImplementation((next?: { x: number; y: number }) => {
      if (next) {
        panPosition = next
        return instance
      }
      return panPosition
    })

    const factory = Object.assign(
      vi.fn((_config: CytoscapeTestConfig) => instance),
      { use: vi.fn() }
    )

    return {
      cyHandlers: handlers,
      mockCytoscapeFactory: factory,
      mockCyInstance: instance,
      resetCyState: () => {
        zoomLevel = 1
        minZoom = 0.2
        panPosition = { x: 0, y: 0 }
        Object.keys(handlers).forEach((key) => delete handlers[key])
      }
    }
  })

const translationState = vi.hoisted(() => ({ language: "en" }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      options?: string | { defaultValue?: string; [key: string]: unknown }
    ) => {
      const labels: Record<string, Record<string, string>> = {
        en: {
          "notesSearch.graphEdgeType.manual": "Manual link",
          "notesSearch.graphEdgeType.wikilink": "Note link",
          "notesSearch.graphEdgeType.backlink": "Backlink",
          "notesSearch.graphEdgeType.semantic": "Similar content",
          "notesSearch.graphPassageSimilarityShort": "passage similarity",
          "notesSearch.graphSuggestions": "Suggestions"
        },
        fr: {
          "notesSearch.graphEdgeType.manual": "Lien manuel",
          "notesSearch.graphEdgeType.wikilink": "Lien de note",
          "notesSearch.graphEdgeType.backlink": "Lien retour",
          "notesSearch.graphEdgeType.semantic": "Contenu similaire",
          "notesSearch.graphPassageSimilarityShort": "similarite de passage",
          "notesSearch.graphSuggestions": "Suggestions FR"
        }
      }
      return (
        labels[translationState.language]?.[key] ??
        (typeof options === "string" ? options : options?.defaultValue ?? key)
      )
    },
    i18n: {
      get resolvedLanguage() {
        return translationState.language
      },
      get language() {
        return translationState.language
      }
    }
  })
}))

vi.mock("cytoscape", () => ({
  default: mockCytoscapeFactory
}))

vi.mock("cytoscape-dagre", () => ({
  default: {}
}))

vi.mock("@/themes/runtime-tokens", () => ({
  getComputedTokens: () => ({
    bg: "#101010",
    surface: "#202020",
    surface2: "#303030",
    elevated: "#404040",
    primary: "#505050",
    primaryStrong: "#606060",
    accent: "#707070",
    success: "#808080",
    warn: "#909090",
    danger: "#a0a0a0",
    muted: "#b0b0b0",
    border: "#c0c0c0",
    borderStrong: "#d0d0d0",
    text: "#e0e0e0",
    textMuted: "#e1e1e1",
    textSubtle: "#e2e2e2",
    focus: "#f0f0f0"
  })
}))

const graph = {
  nodes: [
    {
      id: "note:a",
      type: "note" as const,
      label: "Current note",
      created_at: null,
      deleted: false,
      degree: 2,
      tag_count: 1,
      primary_source_id: null
    },
    {
      id: "note:b",
      type: "note" as const,
      label: "Linked note",
      created_at: null,
      deleted: false,
      degree: 1,
      tag_count: 0,
      primary_source_id: null
    },
    {
      id: "tag:research",
      type: "tag" as const,
      label: "Research",
      created_at: null,
      deleted: null,
      degree: 1,
      tag_count: 2,
      primary_source_id: null
    }
  ],
  edges: [
    {
      id: "edge:manual",
      source: "note:a",
      target: "note:b",
      type: "manual" as const,
      directed: false,
      weight: 1,
      label: null
    },
    {
      id: "edge:wikilink",
      source: "note:b",
      target: "note:a",
      type: "wikilink" as const,
      directed: true,
      weight: 1,
      label: null
    }
  ],
  truncated: false,
  truncated_by: [],
  has_more: false,
  cursor: null,
  limits: { max_nodes: 120, max_edges: 480, max_degree: 40 },
  radius_cap_applied: false,
  active_note_count: 2,
  all_notes_note_cap: 100,
  all_notes_eligible: true,
  manual_link_authorized: false
} satisfies NotesGraphResponse

const overlays = [
  {
    edge: {
      id: "suggestion-edge:s1",
      suggestionId: "s1",
      source: "note:a",
      target: "suggestion-node:s1",
      type: "provisional_suggestion" as const,
      directed: false as const
    },
    node: {
      id: "suggestion-node:s1",
      suggestionId: "s1",
      type: "provisional_note" as const,
      label: "Suggested note" as const
    }
  }
]

describe("NotesGraphCanvas graph view", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    resetCyState()
    translationState.language = "en"
  })

  it("preserves the Cytoscape lifecycle, readable labels, zoom, fit, and note selection", async () => {
    const onSelectNode = vi.fn()
    const ref = React.createRef<NotesGraphCanvasHandle>()
    const { unmount } = render(
      <NotesGraphCanvas
        ref={ref}
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[]}
        showProvisional
        onSelectNode={onSelectNode}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    const config = mockCytoscapeFactory.mock.calls[0]?.[0]
    const edgeElements = config.elements.filter(
      (element) => element.data.source && element.data.target
    )
    expect(edgeElements).toHaveLength(1)
    expect(edgeElements[0].data.displayLabel).toBe("Manual link · Note link")
    expect(edgeElements[0].data.edgeIds).toEqual([
      "edge:manual",
      "edge:wikilink"
    ])
    expect(config.layout).toMatchObject({ name: "dagre", animate: false })

    const baseNodeStyle = config.style.find(
      (entry) => entry.selector === "node"
    )
    const visibleLabelStyle = config.style.find((entry) =>
      String(entry.selector).includes("graph-label-visible")
    )
    const baseEdgeStyle = config.style.find(
      (entry) => entry.selector === "edge"
    )
    const directedEdgeStyle = config.style.find(
      (entry) => entry.selector === 'edge[directed="true"]'
    )
    expect(baseNodeStyle.style.label).toBe("")
    expect(visibleLabelStyle.style.label).toBe("data(label)")
    expect(baseEdgeStyle.style["target-arrow-shape"]).toBe("none")
    expect(directedEdgeStyle.style["target-arrow-shape"]).toBe("triangle")

    await act(async () => {
      cyHandlers["tap:node"]?.({
        target: {
          id: () => "note:b",
          data: (key: string) => (key === "type" ? "note" : undefined),
          hasClass: () => false
        }
      })
    })
    expect(onSelectNode).toHaveBeenCalledWith("note:b")

    const fitCount = mockCyInstance.fit.mock.calls.length
    act(() => {
      ref.current?.zoomIn()
      ref.current?.zoomOut()
      ref.current?.fit()
    })
    expect(mockCyInstance.zoom).toHaveBeenCalled()
    expect(mockCyInstance.fit.mock.calls.length).toBeGreaterThan(fitCount)

    unmount()
    expect(mockCyInstance.destroy).toHaveBeenCalled()
  })

  it("fits oversized layouts and restores the usual zoom floor when space allows", () => {
    const ref = React.createRef<NotesGraphCanvasHandle>()
    mockCyInstance.fit
      .mockImplementationOnce(() => mockCyInstance.zoom(0.08))
      .mockImplementationOnce(() => mockCyInstance.zoom(0.05))
      .mockImplementationOnce(() => mockCyInstance.zoom(0.9))
    render(
      <NotesGraphCanvas
        ref={ref}
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId="note:a"
        visibleEdgeTypes={new Set(["manual"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )
    expect(mockCyInstance.zoom()).toBe(0.08)
    ref.current?.zoomOut()
    expect(mockCyInstance.zoom()).toBe(0.08)
    ref.current?.zoomIn()
    expect(mockCyInstance.zoom()).toBeGreaterThan(0.08)
    ref.current?.fit()
    expect(mockCyInstance.zoom()).toBe(0.05)
    ref.current?.fit()
    expect(mockCyInstance.minZoom()).toBe(0.2)
    expect(mockCyInstance.zoom()).toBe(0.9)
  })

  it("labels tag nodes and explains the node shapes (NL-14)", async () => {
    render(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    const config = mockCytoscapeFactory.mock.calls[0]?.[0]
    const tagStyle = config.style.find(
      (entry) => entry.selector === 'node[type="tag"]'
    )
    // Tag nodes were unlabelled squares; only the focused note had a name.
    expect(tagStyle?.style.label).toBe("data(label)")

    const legend = screen.getByTestId("notes-graph-node-legend")
    expect(legend).toHaveAccessibleName("Node shapes")
    expect(within(legend).getByText("Note")).toBeInTheDocument()
    expect(within(legend).getByText("Tag")).toBeInTheDocument()
    // This graph has no source nodes, so the legend does not list them.
    expect(within(legend).queryByText("Source")).not.toBeInTheDocument()
  })

  it("reveals dense graph labels only when crossing the zoom threshold without rebuilding the canvas", () => {
    const nodes = Array.from({ length: 41 }, (_, i) => ({
      ...graph.nodes[0], id: `note:n${i}`, label: `Note ${i}`
    }))
    render(
      <NotesGraphCanvas
        graph={{ ...graph, nodes, edges: [] }}
        layout="grid"
        focusNoteId="n0"
        selectedNodeId="note:n1"
        visibleEdgeTypes={new Set()}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )
    mockCyInstance.zoom(1.1)
    expect(mockCyInstance.nodes().toggleClass).not.toHaveBeenCalled()
    mockCyInstance.zoom(1.4)
    mockCyInstance.zoom(1.6)
    mockCyInstance.zoom(0.8)
    expect(mockCyInstance.nodes().toggleClass.mock.calls).toEqual([
      ["graph-label-zoomed", true],
      ["graph-label-zoomed", false]
    ])
    const styles = mockCytoscapeFactory.mock.calls[0][0].style
    expect(styles.find(({ selector }) => selector.includes("node.graph-label-zoomed"))?.style.label).toBe("data(label)")
    expect(mockCytoscapeFactory).toHaveBeenCalledTimes(1)
  })

  it("labels links on hover or selection only, and hides them while panning, in a large graph (NL-11)", async () => {
    const notes = Array.from({ length: 160 }, (_, index) => ({
      ...graph.nodes[0],
      id: `note:n${index}`,
      label: `Note ${index}`
    }))
    const links = notes.slice(1).map((note, index) => ({
      ...graph.edges[0],
      id: `edge:${index}`,
      source: "note:n0",
      target: note.id
    }))
    render(
      <NotesGraphCanvas
        graph={{ ...graph, nodes: notes, edges: links }}
        layout="concentric"
        focusNoteId="n0"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    const config = mockCytoscapeFactory.mock.calls[0]?.[0] as CytoscapeTestConfig & {
      hideEdgesOnViewport?: boolean
    }
    const edgeStyle = config.style.find((entry) => entry.selector === "edge")
    const shownLabel = config.style.find(
      (entry) => entry.selector === "edge.graph-label-hovered, edge:selected"
    )
    expect(edgeStyle?.style.label).toBe("")
    expect(shownLabel?.style.label).toBe("data(displayLabel)")
    expect(config.hideEdgesOnViewport).toBe(true)
  })

  it("never hands Cytoscape an edge whose ends it does not draw (NL-11 review)", async () => {
    const orphanOverlay = {
      edge: {
        ...overlays[0].edge,
        id: "suggestion-edge:orphan",
        suggestionId: "orphan",
        source: "note:hidden",
        target: "note:b"
      },
      node: null
    }
    render(
      <NotesGraphCanvas
        graph={{
          ...graph,
          edges: [
            ...graph.edges,
            { ...graph.edges[0], id: "edge:dangling", target: "note:gone" }
          ]
        }}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[...overlays, orphanOverlay]}
        showProvisional
        onSelectNode={vi.fn()}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    const config = mockCytoscapeFactory.mock.calls[0]?.[0] as CytoscapeTestConfig
    const nodeIds = new Set(
      config.elements
        .filter((element) => element.data.source === undefined)
        .map((element) => String(element.data.id))
    )
    const edges = config.elements.filter((element) => element.data.source !== undefined)
    expect(edges.length).toBeGreaterThan(0)
    for (const edge of edges) {
      expect(nodeIds.has(String(edge.data.source))).toBe(true)
      expect(nodeIds.has(String(edge.data.target))).toBe(true)
    }
    expect(edges.map((edge) => edge.data.id)).toContain("suggestion-edge:s1")
  })

  it("keeps every link labelled in a small graph", async () => {
    render(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    const config = mockCytoscapeFactory.mock.calls[0]?.[0] as CytoscapeTestConfig & {
      hideEdgesOnViewport?: boolean
    }
    const edgeStyle = config.style.find((entry) => entry.selector === "edge")
    expect(edgeStyle?.style.label).toBe("data(displayLabel)")
    expect(config.hideEdgesOnViewport).toBe(false)
  })

  it("filters authoritative edges and renders provisional nodes and edges with non-color styling", async () => {
    render(
      <NotesGraphCanvas
        graph={graph}
        layout="grid"
        focusNoteId="a"
        selectedNodeId="suggestion-node:s1"
        visibleEdgeTypes={new Set(["manual"])}
        provisionalOverlays={overlays}
        showProvisional
        onSelectNode={vi.fn()}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    const config = mockCytoscapeFactory.mock.calls[0]?.[0]
    const elementIds = config.elements.map((element) => element.data.id)
    const authoritativeEdge = config.elements.find(
      (element) => element.data.edgeIds
    )
    expect(authoritativeEdge?.data.edgeIds).toEqual(["edge:manual"])
    expect(elementIds).not.toContain("edge:wikilink")
    expect(elementIds).toContain("suggestion-edge:s1")
    expect(elementIds).toContain("suggestion-node:s1")

    const provisionalEdgeStyle = config.style.find(
      (entry) => entry.selector === "edge.provisional"
    )
    const provisionalNodeStyle = config.style.find(
      (entry) => entry.selector === "node.provisional"
    )
    expect(provisionalEdgeStyle.style["line-style"]).toBe("dashed")
    expect(provisionalEdgeStyle.style["target-arrow-shape"]).toBe("none")
    expect(provisionalNodeStyle.style["border-style"]).toBe("dashed")
    expect(provisionalEdgeStyle.style["line-color"]).toBe("#909090")
    expect(
      config.style.find((entry) => entry.selector === 'node[type="note"]')
        ?.style?.["background-color"]
    ).toBe("#505050")
  })

  it("keeps provisional nodes inert while authoritative nodes remain selectable", async () => {
    const onSelectNode = vi.fn()
    render(
      <NotesGraphCanvas
        graph={graph}
        layout="grid"
        focusNoteId="a"
        selectedNodeId="note:a"
        visibleEdgeTypes={new Set(["manual"])}
        provisionalOverlays={overlays}
        showProvisional
        onSelectNode={onSelectNode}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    act(() => {
      cyHandlers["tap:node"]?.({
        target: {
          id: () => "suggestion-node:s1",
          data: () => undefined,
          hasClass: (name) => name === "provisional"
        }
      })
    })
    expect(onSelectNode).not.toHaveBeenCalled()
    expect(
      mockCytoscapeFactory.mock.calls[0]?.[0].elements.find(
        (element) => element.data.id === "suggestion-node:s1"
      )
    ).toMatchObject({ selectable: false })

    act(() => {
      cyHandlers["tap:node"]?.({
        target: {
          id: () => "note:b",
          data: () => undefined,
          hasClass: () => false
        }
      })
    })
    expect(onSelectNode).toHaveBeenCalledTimes(1)
    expect(onSelectNode).toHaveBeenCalledWith("note:b")
  })

  it("re-runs a session layout without animated decorative motion", async () => {
    const { rerender } = render(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )
    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalledTimes(1))

    rerender(
      <NotesGraphCanvas
        graph={graph}
        layout="circle"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalledTimes(2))
    expect(mockCyInstance.destroy).toHaveBeenCalled()
    expect(mockCytoscapeFactory.mock.calls[1]?.[0]?.layout).toMatchObject({
      name: "circle",
      animate: false
    })
  })

  it("keeps the current Cytoscape canvas when sidebar selection changes", async () => {
    const onSelectNode = vi.fn()
    const visibleEdgeTypes = new Set(["manual", "wikilink"] as const)
    const provisionalOverlays: [] = []
    const { rerender } = render(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId="note:a"
        visibleEdgeTypes={visibleEdgeTypes}
        provisionalOverlays={provisionalOverlays}
        showProvisional={false}
        onSelectNode={onSelectNode}
      />
    )
    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalledTimes(1))

    rerender(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId="note:b"
        visibleEdgeTypes={visibleEdgeTypes}
        provisionalOverlays={provisionalOverlays}
        showProvisional={false}
        onSelectNode={onSelectNode}
      />
    )

    expect(mockCytoscapeFactory).toHaveBeenCalledTimes(1)
  })

  it("keeps zoom and pan while a fresh parent callback reaches the existing canvas", async () => {
    const firstCallback = vi.fn()
    const latestCallback = vi.fn()
    const visibleEdgeTypes = new Set(["manual", "wikilink"] as const)
    const provisionalOverlays: [] = []
    const { rerender } = render(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId="note:a"
        visibleEdgeTypes={visibleEdgeTypes}
        provisionalOverlays={provisionalOverlays}
        showProvisional={false}
        onSelectNode={firstCallback}
      />
    )
    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalledTimes(1))
    mockCyInstance.zoom(1.6)
    mockCyInstance.pan({ x: 24, y: 12 })

    rerender(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId="note:a"
        visibleEdgeTypes={visibleEdgeTypes}
        provisionalOverlays={provisionalOverlays}
        showProvisional={false}
        onSelectNode={latestCallback}
      />
    )

    expect(mockCytoscapeFactory).toHaveBeenCalledTimes(1)
    expect(mockCyInstance.zoom()).toBe(1.6)
    expect(mockCyInstance.pan()).toEqual({ x: 24, y: 12 })
    act(() => {
      cyHandlers["tap:node"]?.({
        target: {
          id: () => "note:b",
          data: () => undefined,
          hasClass: () => false
        }
      })
    })
    expect(firstCallback).not.toHaveBeenCalled()
    expect(latestCallback).toHaveBeenCalledWith("note:b")
  })

  it("fills its responsive parent without defining a second minimum height", () => {
    render(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )

    expect(screen.getByTestId("notes-graph-canvas")).toHaveClass(
      "h-full",
      "w-full"
    )
    expect(screen.getByTestId("notes-graph-canvas").className).not.toContain(
      "min-h-"
    )
  })

  it("uses dotted semantic edges, preserves grouped identities, and shows a visible legend", async () => {
    const semanticEdge = {
      id: "edge:semantic",
      source: "note:a",
      target: "note:b",
      type: "semantic" as const,
      directed: false,
      weight: 0.87,
      label: null,
      evidence: {
        similarity: 0.87,
        qualitative_band: "high" as const,
        source_note_id: "note:a",
        target_note_id: "note:b",
        source_content_version: 4,
        target_content_version: 6,
        generation_id: "generation-a",
        semantic_index_revision: 8,
        configuration_revision: 5,
        normalization_version: "normalize-v1",
        chunker_version: "chunk-v1",
        provider_label: "Local provider",
        model_label: "Embedding model",
        model_revision: null,
        excerpt_pairs: []
      }
    }
    render(
      <NotesGraphCanvas
        graph={{ ...graph, edges: [...graph.edges, semanticEdge] }}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink", "semantic"])}
        provisionalOverlays={overlays}
        showProvisional
        onSelectNode={vi.fn()}
        onSelectEdge={vi.fn()}
      />
    )

    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    const config = mockCytoscapeFactory.mock.calls[0]?.[0]
    const grouped = config.elements.find(
      (element) =>
        element.data.source === "note:a" && element.data.target === "note:b"
    )
    expect(grouped?.data.edgeIds).toEqual([
      "edge:manual",
      "edge:wikilink",
      "edge:semantic"
    ])
    expect(grouped?.data.edgeTypes).toEqual(["manual", "wikilink", "semantic"])
    expect(grouped?.data.displayLabel).toContain("Manual link")
    expect(grouped?.data.displayLabel).not.toContain("passage similarity")
    expect(
      config.style.find((entry) => entry.selector === "edge.semantic")?.style[
        "line-style"
      ]
    ).toBe("dotted")
    expect(
      config.style.find((entry) => entry.selector === "edge.provisional")
        ?.style["line-style"]
    ).toBe("dashed")
    expect(screen.getByTestId("notes-graph-edge-legend")).toHaveTextContent(
      /Saved links.*Similar content.*Suggestions/
    )
    expect(screen.getByTestId("notes-graph-edge-legend")).not.toHaveTextContent(
      "Authoritative"
    )
  })

  it("labels a standalone semantic edge with passage similarity", async () => {
    const semantic = {
      ...graph.edges[0],
      id: "edge:semantic-only",
      type: "semantic" as const,
      weight: 0.875,
      evidence: {
        similarity: 0.875,
        qualitative_band: "high" as const,
        source_note_id: "note:a",
        target_note_id: "note:b",
        source_content_version: 1,
        target_content_version: 1,
        generation_id: "generation-a",
        semantic_index_revision: 1,
        configuration_revision: 1,
        normalization_version: "normalize-v1",
        chunker_version: "chunk-v1",
        provider_label: "Provider",
        model_label: "Model",
        model_revision: null,
        excerpt_pairs: []
      }
    }
    render(
      <NotesGraphCanvas
        graph={{ ...graph, edges: [semantic] }}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["semantic"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
        onSelectEdge={vi.fn()}
      />
    )
    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())
    expect(
      mockCytoscapeFactory.mock.calls[0][0].elements[3].data.displayLabel
    ).toBe("0.875 passage similarity")
  })

  it("groups backlinks with structural and semantic Note edges using structural precedence", async () => {
    const semantic = {
      ...graph.edges[0],
      id: "edge:semantic",
      type: "semantic" as const,
      weight: 0.875,
      evidence: {
        similarity: 0.875,
        qualitative_band: "high" as const,
        source_note_id: "note:a",
        target_note_id: "note:b",
        source_content_version: 1,
        target_content_version: 1,
        generation_id: "generation-a",
        semantic_index_revision: 1,
        configuration_revision: 1,
        normalization_version: "normalize-v1",
        chunker_version: "chunk-v1",
        provider_label: "Provider",
        model_label: "Model",
        model_revision: null,
        excerpt_pairs: []
      }
    }
    const backlink = {
      ...graph.edges[0],
      id: "edge:backlink",
      source: "note:b",
      target: "note:a",
      type: "backlink" as const
    }
    render(
      <NotesGraphCanvas
        graph={{
          ...graph,
          edges: [graph.edges[1], backlink, semantic]
        }}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["wikilink", "backlink", "semantic"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )
    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalled())

    const edges = mockCytoscapeFactory.mock.calls[0][0].elements.filter(
      (element) => element.data.edgeIds
    )
    expect(edges).toHaveLength(1)
    expect(edges[0].data.edgeIds).toEqual([
      "edge:wikilink",
      "edge:backlink",
      "edge:semantic"
    ])
    expect(edges[0].data.edgeTypes).toEqual([
      "wikilink",
      "backlink",
      "semantic"
    ])
    expect(edges[0].classes).not.toBe("semantic")
  })

  it("rebuilds grouped labels from i18n when the language changes", async () => {
    const { rerender } = render(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )
    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalledTimes(1))
    expect(
      mockCytoscapeFactory.mock.calls[0][0].elements.find(
        (element) => element.data.edgeIds
      )?.data.displayLabel
    ).toBe("Manual link · Note link")

    translationState.language = "fr"
    rerender(
      <NotesGraphCanvas
        graph={graph}
        layout="dagre"
        focusNoteId="a"
        selectedNodeId={null}
        visibleEdgeTypes={new Set(["manual", "wikilink"])}
        provisionalOverlays={[]}
        showProvisional={false}
        onSelectNode={vi.fn()}
      />
    )
    await waitFor(() => expect(mockCytoscapeFactory).toHaveBeenCalledTimes(2))
    expect(
      mockCytoscapeFactory.mock.calls[1][0].elements.find(
        (element) => element.data.edgeIds
      )?.data.displayLabel
    ).toBe("Lien manuel · Lien de note")
  })
})

describe("NotesGraphToolbar controls", () => {
  const toolbarProps = {
    viewMode: "canvas" as const,
    suggestionsAuthorized: true,
    search: "load",
    searchResults: [
      { id: "note:a", label: "Loaded alpha" },
      { id: "note:b", label: "Loaded beta" }
    ],
    radius: 1 as const,
    maxNodes: 120,
    maxNodeCap: 300,
    layout: "dagre" as const,
    scope: "focused" as const,
    allNotes: { activeNoteCount: 8, effectiveNoteCap: 7, eligible: false },
    visibleEdgeTypes: new Set([
      "manual",
      "wikilink",
      "backlink",
      "tag_membership",
      "source_membership"
    ] as const),
    showProvisional: true,
    semanticAvailable: true,
    semanticEnabled: false,
    semanticFocusRequired: false,
    semanticTopK: 10,
    semanticMaxTopK: 20,
    semanticThreshold: 0.75,
    canExpand: true,
    isRefreshing: false,
    onSearchChange: vi.fn(),
    onViewModeChange: vi.fn(),
    onSelectSearchResult: vi.fn(),
    onRadiusChange: vi.fn(),
    onMaxNodesChange: vi.fn(),
    onLayoutChange: vi.fn(),
    onShowFocused: vi.fn(),
    onShowAllNotes: vi.fn(),
    onToggleEdgeType: vi.fn(),
    onToggleProvisional: vi.fn(),
    onSemanticEnabledChange: vi.fn(),
    onSemanticTopKChange: vi.fn(),
    onSemanticThresholdChange: vi.fn(),
    onSemanticReset: vi.fn(),
    onFocusCurrent: vi.fn(),
    onExpand: vi.fn(),
    onRefresh: vi.fn(),
    onZoomIn: vi.fn(),
    onZoomOut: vi.fn(),
    onFit: vi.fn()
  }

  beforeEach(() => vi.clearAllMocks())

  it("browses loaded nodes without moving focus or accepting a composing Enter", () => {
    render(<NotesGraphToolbar {...toolbarProps} />)
    const input = screen.getByRole("combobox", { name: "Search loaded nodes" })
    const list = screen.getByRole("listbox", { name: "Search loaded nodes" })
    const [alpha, beta] = within(list).getAllByRole("option")
    input.focus()
    expect(input).toHaveAttribute("aria-controls", list.id)
    expect(input).toHaveAttribute("aria-expanded", "true")
    fireEvent.keyDown(input, { key: "ArrowDown" })
    expect(input).toHaveAttribute("aria-activedescendant", alpha.id)
    fireEvent.keyDown(input, { key: "ArrowUp" })
    expect(input).toHaveAttribute("aria-activedescendant", beta.id)
    expect(beta).toHaveAttribute("aria-selected", "true")
    expect(input).toHaveFocus()
    fireEvent.keyDown(input, { key: "Enter", isComposing: true })
    expect(toolbarProps.onSelectSearchResult).not.toHaveBeenCalled()
    fireEvent.keyDown(input, { key: "Enter" })
    expect(toolbarProps.onSelectSearchResult).toHaveBeenCalledWith("note:b")
    expect(input).toHaveAttribute("aria-expanded", "false")
    expect(input).not.toHaveAttribute("aria-activedescendant")
    expect(input).not.toHaveAttribute("aria-controls")
  })

  it("keeps editing and composition keys out of graph navigation", () => {
    render(<NotesGraphToolbar {...toolbarProps} />)
    const input = screen.getByRole("combobox", { name: "Search loaded nodes" })
    input.focus()
    fireEvent.keyDown(input, { key: "ArrowDown" })
    const first = input.getAttribute("aria-activedescendant")
    for (const init of [{ shiftKey: true }, { ctrlKey: true }, { altKey: true }, { metaKey: true }, { keyCode: 229 }]) {
      for (const key of ["ArrowDown", "Enter", "Escape"]) {
        expect(fireEvent.keyDown(input, { key, ...init })).toBe(true)
      }
    }
    fireEvent.compositionStart(input)
    for (const key of ["ArrowUp", "Enter", "Escape"]) {
      expect(fireEvent.keyDown(input, { key })).toBe(true)
    }
    fireEvent.compositionEnd(input)
    expect(input).toHaveAttribute("aria-activedescendant", first)
    expect(toolbarProps.onSelectSearchResult).not.toHaveBeenCalled()
    fireEvent.keyDown(input, { key: "Enter" })
    expect(toolbarProps.onSelectSearchResult).toHaveBeenCalledExactlyOnceWith("note:a")
  })

  it("tracks reordered graph results but retires a removed choice", () => {
    const { rerender } = render(<NotesGraphToolbar {...toolbarProps} />)
    const input = screen.getByRole("combobox", { name: "Search loaded nodes" })
    input.focus()
    fireEvent.keyDown(input, { key: "ArrowUp" })
    const [alpha, beta] = toolbarProps.searchResults
    rerender(<NotesGraphToolbar {...toolbarProps} searchResults={[beta, alpha]} />)
    expect(input).toHaveAttribute("aria-activedescendant", screen.getByText(beta.label).id)
    rerender(<NotesGraphToolbar {...toolbarProps} searchResults={[alpha]} />)
    rerender(<NotesGraphToolbar {...toolbarProps} />)
    expect(input).not.toHaveAttribute("aria-activedescendant")
    fireEvent.keyDown(input, { key: "Enter" })
    expect(toolbarProps.onSelectSearchResult).not.toHaveBeenCalled()
  })

  it("dismisses results, reopens for keyboard or pointer use and announces no matches", () => {
    const { rerender } = render(<NotesGraphToolbar {...toolbarProps} />)
    const input = screen.getByRole("combobox", { name: "Search loaded nodes" })
    input.focus()
    fireEvent.keyDown(input, { key: "ArrowDown" })
    expect(fireEvent.keyDown(input, { key: "Escape" })).toBe(false)
    expect(screen.queryByRole("listbox")).toBeNull()
    expect(input).toHaveValue("load")
    fireEvent.keyDown(input, { key: "ArrowUp" })
    expect(input).toHaveAttribute("aria-activedescendant", screen.getByText("Loaded beta").id)
    fireEvent.blur(input)
    expect(screen.queryByRole("listbox")).toBeNull()
    fireEvent.focus(input)
    fireEvent.click(screen.getByRole("option", { name: "Loaded alpha" }))
    expect(toolbarProps.onSelectSearchResult).toHaveBeenCalledWith("note:a")
    rerender(<NotesGraphToolbar {...toolbarProps} search="absent" searchResults={[]} />)
    expect(screen.getByTestId("notes-graph-search-empty")).toHaveAttribute("role", "status")
    expect(input).not.toHaveAttribute("aria-controls")
    expect(input).not.toHaveAttribute("aria-activedescendant")
  })

  it("keeps icon controls stable and exposes labels for search, focus, expansion, zoom, refresh, and fit", () => {
    render(<NotesGraphToolbar {...toolbarProps} />)

    expect(
      screen.getByRole("combobox", { name: "Search loaded nodes" })
    ).toHaveClass("min-h-11", "sm:min-h-8", "text-control")
    for (const name of ["Canvas", "Relationships", "Graph controls", "Focused", "All notes", "Graph settings"]) {
      expect(screen.getByRole("button", { name })).toHaveClass(
        "text-control", "min-h-11", "sm:min-h-8", "[@media(pointer:coarse)]:min-h-11"
      )
    }
    const iconLabels = [
      "Focus current note",
      "Expand graph",
      "Refresh graph",
      "Zoom in",
      "Zoom out",
      "Fit graph to view"
    ]
    iconLabels.forEach((label) => {
      expect(screen.getByRole("button", { name: label })).toHaveClass(
        "h-11", "w-11", "sm:h-8", "sm:w-8", "rounded-lg",
        "[@media(pointer:coarse)]:h-11", "[@media(pointer:coarse)]:w-11"
      )
      expect(screen.getByRole("button", { name: label })).toHaveAttribute(
        "title",
        label
      )
    })
    expect(screen.getByText("Loaded alpha")).toBeInTheDocument()
    expect(screen.queryByText("Unloaded library note")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Focus current note" }))
    fireEvent.click(screen.getByRole("button", { name: "Expand graph" }))
    fireEvent.click(screen.getByRole("button", { name: "Refresh graph" }))
    fireEvent.click(screen.getByRole("button", { name: "Fit graph to view" }))
    expect(toolbarProps.onFocusCurrent).toHaveBeenCalled()
    expect(toolbarProps.onExpand).toHaveBeenCalled()
    expect(toolbarProps.onRefresh).toHaveBeenCalled()
    expect(toolbarProps.onFit).toHaveBeenCalled()
  })

  it("returns Escape from edge checkboxes to their trigger before closing graph controls", () => {
    render(<NotesGraphToolbar {...toolbarProps} search="" />)
    const controls = screen.getByRole("button", { name: "Graph controls" })
    Object.defineProperty(controls, "offsetWidth", { value: 44 })
    fireEvent.click(controls)
    const edges = screen.getByRole("button", { name: "Edge visibility" })
    fireEvent.click(edges)
    const manual = screen.getByRole("checkbox", { name: "Manual links" })
    manual.focus()
    fireEvent.keyDown(manual, { key: "Escape" })
    expect(edges).toHaveFocus()
    expect(edges).toHaveAttribute("aria-expanded", "false")
    expect(controls).toHaveAttribute("aria-expanded", "true")
    fireEvent.keyDown(edges, { key: "Escape" })
    expect(controls).toHaveFocus()
    expect(controls).toHaveAttribute("aria-expanded", "false")
  })

  it("keeps edge checkboxes open for internal navigation and dismisses on exit", () => {
    render(<NotesGraphToolbar {...toolbarProps} search="" />)
    const edges = screen.getByRole("button", { name: "Edge visibility" })
    const outside = screen.getByRole("button", { name: "Fit graph to view" })
    fireEvent.click(edges)
    screen.getByRole("checkbox", { name: "Manual links" }).focus()
    screen.getByRole("checkbox", { name: "Suggestions" }).focus()
    expect(edges).toHaveAttribute("aria-expanded", "true")
    act(() => outside.focus())
    expect(outside).toHaveFocus()
    expect(edges).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(edges)
    fireEvent.pointerDown(outside)
    expect(edges).toHaveAttribute("aria-expanded", "false")
  })

  it("uses bounded radius, node-limit, layout, and edge-filter controls", () => {
    render(<NotesGraphToolbar {...toolbarProps} />)

    fireEvent.click(screen.getByRole("button", { name: "Graph settings" }))
    fireEvent.change(
      screen.getByRole("combobox", { name: "Distance from focus note" }),
      {
        target: { value: "2" }
      }
    )
    fireEvent.change(
      screen.getByRole("spinbutton", { name: "Most items shown in the graph" }),
      {
        target: { value: "280" }
      }
    )
    fireEvent.change(screen.getByRole("combobox", { name: "Graph layout" }), {
      target: { value: "grid" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Edge visibility" }))
    expect(
      screen.getByRole("button", { name: "Edge visibility" })
    ).not.toHaveAttribute("aria-haspopup")
    expect(
      screen.getByRole("button", { name: "Edge visibility" })
    ).toHaveAttribute("aria-expanded", "true")
    expect(
      screen.getByRole("button", { name: "Edge visibility" })
    ).toHaveAttribute("aria-controls", "notes-graph-edge-menu")
    expect(document.getElementById("notes-graph-edge-menu")).toBeInTheDocument()
    expect(
      screen.getByRole("group", { name: "Edge visibility filters" })
    ).toHaveAttribute("id", "notes-graph-edge-menu")
    fireEvent.click(screen.getByRole("checkbox", { name: "Manual links" }))
    fireEvent.click(
      screen.getByRole("checkbox", {
        name: "Suggestions"
      })
    )

    expect(toolbarProps.onRadiusChange).toHaveBeenCalledWith(2)
    expect(toolbarProps.onMaxNodesChange).toHaveBeenCalledWith(280)
    expect(toolbarProps.onLayoutChange).toHaveBeenCalledWith("grid")
    expect(toolbarProps.onToggleEdgeType).toHaveBeenCalledWith("manual")
    expect(toolbarProps.onToggleProvisional).toHaveBeenCalled()
  })

  it("keeps distance, item limit and layout in a Graph settings popover with plain labels (NL-14)", () => {
    render(<NotesGraphToolbar {...toolbarProps} />)

    // Radius, Max nodes and Layout no longer sit inline in the toolbar.
    expect(
      screen.queryByRole("combobox", { name: "Graph layout" })
    ).not.toBeInTheDocument()
    expect(screen.queryByText("Radius")).not.toBeInTheDocument()
    expect(screen.queryByText("Max nodes")).not.toBeInTheDocument()

    const settings = screen.getByRole("button", { name: "Graph settings" })
    expect(settings).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(settings)
    expect(settings).toHaveAttribute("aria-expanded", "true")

    const panel = screen.getByRole("group", { name: "Graph settings" })
    expect(settings).toHaveAttribute("aria-controls", panel.id)
    expect(within(panel).getByText("Distance from focus")).toBeInTheDocument()
    expect(within(panel).getByText("Most items shown")).toBeInTheDocument()
    for (const field of panel.querySelectorAll("select, input")) {
      expect(field).toHaveClass("rounded-lg", "text-control", "min-h-11", "sm:min-h-8", "[@media(pointer:coarse)]:min-h-11")
    }
    const distanceOptions = within(
      within(panel).getByRole("combobox", { name: "Distance from focus note" })
    ).getAllByRole("option")
    expect(distanceOptions.map((option) => option.textContent)).toEqual([
      "1 link away",
      "2 links away"
    ])
    const layoutOptions = within(
      within(panel).getByRole("combobox", { name: "Graph layout" })
    ).getAllByRole("option")
    expect(layoutOptions.map((option) => option.textContent)).toEqual([
      "Tree",
      "Circle",
      "Grid",
      "Rings",
      "By tag"
    ])

    fireEvent.keyDown(panel, { key: "Escape" })
    expect(settings).toHaveAttribute("aria-expanded", "false")
    expect(
      screen.queryByRole("group", { name: "Graph settings" })
    ).not.toBeInTheDocument()
    expect(settings).toHaveFocus()
  })

  it("closes Graph settings when focus moves out of it, not within it", () => {
    render(<NotesGraphToolbar {...toolbarProps} />)
    const settings = screen.getByRole("button", { name: "Graph settings" })
    fireEvent.click(settings)
    const panel = screen.getByRole("group", { name: "Graph settings" })
    const layout = within(panel).getByRole("combobox", { name: "Graph layout" })
    const distance = within(panel).getByRole("combobox", { name: "Distance from focus note" })

    // Within the popover, and a blur with nowhere to go (a click on the panel), keep it open.
    fireEvent.blur(layout, { relatedTarget: distance })
    fireEvent.blur(layout, { relatedTarget: null })
    expect(settings).toHaveAttribute("aria-expanded", "true")

    // Tabbing on to the next toolbar control closes it.
    fireEvent.blur(layout, { relatedTarget: screen.getByRole("button", { name: "Focused" }) })
    expect(settings).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByRole("group", { name: "Graph settings" })).not.toBeInTheDocument()
  })

  it("uses the semantic foreground token for the selected scope", () => {
    render(<NotesGraphToolbar {...toolbarProps} />)

    expect(screen.getByRole("button", { name: "Focused" })).toHaveClass(
      "text-primary-foreground"
    )
    expect(screen.getByRole("button", { name: "Focused" })).not.toHaveClass(
      "text-white"
    )
  })
})
