import type {
  NotesGraphEdgeType,
  NotesGraphResponse
} from "@/services/note-graph-suggestions"
import { getComputedTokens } from "@/themes/runtime-tokens"
import cytoscape, { type Core, type ElementDefinition } from "cytoscape"
import dagre from "cytoscape-dagre"
import React from "react"
import { useTranslation } from "react-i18next"

import NotesGraphLegend from "./NotesGraphLegend"
import { graphTagPositions, NOTES_GRAPH_EDGE_LABEL_LIMIT } from "./notes-graph-view"
import type { ProvisionalNotesGraphOverlay } from "./hooks/useNotesGraphSuggestions"
import type { NotesGraphLayout } from "./hooks/useNotesGraphWorkspace"
import {
  groupNotesGraphEdgesByPair,
  normalizeGraphNoteId
} from "./notes-manager-utils"

cytoscape.use(dagre)

// At 1.4× the graph's 10px node names render at 14 CSS pixels.
const NODE_LABEL_ZOOM = 1.4

export type NotesGraphCanvasHandle = {
  zoomIn: () => void
  zoomOut: () => void
  fit: () => void
  focusNode: (nodeId: string) => void
}

type NotesGraphCanvasProps = {
  graph: NotesGraphResponse
  layout: NotesGraphLayout
  focusNoteId: string | null
  selectedNodeId: string | null
  visibleEdgeTypes: ReadonlySet<NotesGraphEdgeType>
  provisionalOverlays: ProvisionalNotesGraphOverlay[]
  showProvisional: boolean
  onSelectNode: (nodeId: string) => void
  onSelectEdge?: (edgeId: string) => void
  onSelectProvisional?: () => void
}

// Let Cytoscape measure the entire layout before clamping the zoom floor.
const FIT_MIN_ZOOM = 0.0001

const applyZoomFloor = (cy: Core) => {
  cy.minZoom(Math.min(0.2, cy.zoom()))
}

const layoutOptions = (layout: NotesGraphLayout) =>
  layout === "dagre"
    ? {
        name: "dagre",
        rankDir: "LR",
        nodeSep: 45,
        rankSep: 120,
        animate: false
      }
    : { name: layout, animate: false, padding: 40 }

const NotesGraphCanvas = React.forwardRef<
  NotesGraphCanvasHandle,
  NotesGraphCanvasProps
>(
  (
    {
      graph,
      layout,
      focusNoteId,
      selectedNodeId,
      visibleEdgeTypes,
      provisionalOverlays,
      showProvisional,
      onSelectNode,
      onSelectEdge,
      onSelectProvisional
    },
    ref
  ) => {
    const containerRef = React.useRef<HTMLDivElement | null>(null)
    const cyRef = React.useRef<Core | null>(null)
    const focusNoteIdRef = React.useRef(focusNoteId)
    const selectedNodeIdRef = React.useRef(selectedNodeId)
    const onSelectNodeRef = React.useRef(onSelectNode)
    const onSelectEdgeRef = React.useRef(onSelectEdge)
    const onSelectProvisionalRef = React.useRef(onSelectProvisional)
    const [themeTick, setThemeTick] = React.useState(0)
    const { t, i18n } = useTranslation("option")
    const language = i18n?.resolvedLanguage ?? i18n?.language
    const translationRef = React.useRef(t)
    const summaryId = React.useId()
    focusNoteIdRef.current = focusNoteId
    selectedNodeIdRef.current = selectedNodeId
    onSelectNodeRef.current = onSelectNode
    onSelectEdgeRef.current = onSelectEdge
    onSelectProvisionalRef.current = onSelectProvisional
    translationRef.current = t

    // React to runtime Light/Dark theme and preset changes on <html> so Cytoscape
    // repaints with fresh semantic tokens without breaking getComputedTokens mocks.
    React.useEffect(() => {
      if (typeof document === "undefined" || typeof MutationObserver === "undefined") {
        return
      }
      const root = document.documentElement
      const observer = new MutationObserver(() => {
        setThemeTick((current) => current + 1)
      })
      observer.observe(root, {
        attributes: true,
        attributeFilter: ["class", "data-theme", "data-preset", "style"]
      })
      return () => observer.disconnect()
    }, [])

    const compactNodeLabels = graph.nodes.length <= 40
    const syncNodeState = React.useCallback((cy: Core) => {
      if (typeof cy.$id !== "function") return
      cy.nodes().removeClass("graph-focus-node graph-label-visible").unselect()
      if (compactNodeLabels) {
        cy.nodes().addClass("graph-label-visible")
      }
      if (focusNoteIdRef.current) {
        cy.$id(`note:${normalizeGraphNoteId(focusNoteIdRef.current)}`).addClass(
          "graph-focus-node graph-label-visible"
        )
      }
      if (selectedNodeIdRef.current) cy.$id(selectedNodeIdRef.current).select()
    }, [compactNodeLabels])

    React.useImperativeHandle(
      ref,
      () => ({
        zoomIn: () => {
          const cy = cyRef.current
          if (cy) cy.zoom(Math.min(2, cy.zoom() * 1.2))
        },
        zoomOut: () => {
          const cy = cyRef.current
          if (cy) cy.zoom(cy.zoom() / 1.2)
        },
        fit: () => {
          const cy = cyRef.current
          if (!cy) return
          cy.minZoom(FIT_MIN_ZOOM)
          cy.fit(undefined, 40)
          applyZoomFloor(cy)
        },
        focusNode: (nodeId) => {
          const cy = cyRef.current
          if (!cy) return
          const node = cy.getElementById(nodeId)
          if (node.nonempty()) {
            node.select()
            cy.center(node)
          }
        }
      }),
      []
    )

    React.useEffect(() => {
      if (!containerRef.current) return

      const tokens = getComputedTokens()
      const translate = translationRef.current
      const elements: ElementDefinition[] = graph.nodes.map((node) => ({
        data: { ...node }
      }))

      groupNotesGraphEdgesByPair(
        graph.edges.filter((edge) => visibleEdgeTypes.has(edge.type))
      ).forEach((group) => {
        const edgeTypes = group.edges.map((edge) => edge.type)
        const edgeIds = group.edges.map((edge) => edge.id)
        const manual = group.edges.find((edge) => edge.type === "manual")
        const structural =
          manual ??
          group.edges.find(
            (edge) => edge.type === "wikilink" || edge.type === "backlink"
          )
        const semantic = group.edges.find((edge) => edge.type === "semantic")
        const representative = structural ?? semantic ?? group.edges[0]
        const displayTypes = manual
          ? group.edges.filter((edge) => edge.type !== "semantic")
          : group.edges
        const displayLabel =
          displayTypes.length === 1 && semantic && !manual
            ? `${semantic.evidence?.similarity.toFixed(3) ?? semantic.weight?.toFixed(3) ?? ""} ${translate(
                "notesSearch.graphPassageSimilarityShort",
                { defaultValue: "passage similarity" }
              )}`
            : displayTypes
                .map(
                  (edge) =>
                    edge.label?.trim() ||
                    translate(`notesSearch.graphEdgeType.${edge.type}`)
                )
                .join(" · ")
        elements.push({
          data: {
            ...representative,
            id: group.id,
            source: representative.source,
            target: representative.target,
            directed: String(representative.directed),
            displayLabel,
            edgeIds,
            edgeTypes,
            primaryEdgeId: representative.id
          },
          classes: semantic && !structural ? "semantic" : undefined
        })
      })

      if (showProvisional) {
        provisionalOverlays.forEach((overlay) => {
          if (overlay.node) {
            elements.push({
              data: { ...overlay.node },
              classes: "provisional",
              selectable: false
            })
          }
          elements.push({
            data: {
              ...overlay.edge,
              directed: "false",
              displayLabel: translate("notesSearch.graphSuggestions")
            },
            classes: "provisional"
          })
        })
      }

      // Never hand Cytoscape an edge with a missing end: it throws, and the
      // route error boundary replaces the page (NL-11 review).
      const drawnNodeIds = new Set(
        elements
          .filter((element) => element.data.source === undefined)
          .map((element) => String(element.data.id))
      )
      for (let index = elements.length - 1; index >= 0; index -= 1) {
        const { source, target } = elements[index].data
        if (
          source !== undefined &&
          (!drawnNodeIds.has(String(source)) || !drawnNodeIds.has(String(target)))
        ) {
          elements.splice(index, 1)
        }
      }
      // A large graph (All notes holds up to 500 notes, NL-11) labels a link
      // only on hover or selection, and skips links while panning or zooming.
      const largeGraph =
        elements.length - graph.nodes.length > NOTES_GRAPH_EDGE_LABEL_LIMIT
      cyRef.current?.destroy()
      const cy = cytoscape({
        container: containerRef.current,
        elements,
        style: [
          {
            selector: "node",
            style: {
              label: "",
              width: 34,
              height: 34,
              "background-color": tokens.muted,
              "border-color": tokens.borderStrong,
              "border-width": 1,
              color: tokens.text,
              "font-size": "10px",
              "text-wrap": "ellipsis",
              "text-max-width": "120px",
              "text-background-color": tokens.surface,
              "text-background-opacity": 0.92,
              "text-background-padding": "3px"
            }
          },
          {
            selector: 'node[type="note"]',
            style: { "background-color": tokens.primary }
          },
          {
            // Tag names are short, so tags stay labelled (NL-14).
            selector: 'node[type="tag"]',
            style: {
              "background-color": tokens.accent,
              shape: "round-rectangle",
              label: "data(label)"
            }
          },
          {
            selector: 'node[type="source"]',
            style: {
              "background-color": tokens.surface2,
              "border-color": tokens.accent,
              "border-width": 2,
              shape: "diamond"
            }
          },
          {
            selector:
              "node.graph-label-visible, node.graph-label-hovered, node.graph-label-zoomed, node:selected",
            style: { label: "data(label)" }
          },
          {
            selector: "node.graph-focus-node",
            style: { "border-width": 3, "border-style": "double" }
          },
          {
            selector: "node:selected",
            style: { "border-width": 4, "border-color": tokens.focus }
          },
          {
            selector: "edge",
            style: {
              width: 1.75,
              "line-color": tokens.textMuted,
              "curve-style": "bezier",
              "target-arrow-shape": "none",
              "target-arrow-color": tokens.textMuted,
              label: largeGraph ? "" : "data(displayLabel)",
              "font-size": "9px",
              color: tokens.textMuted,
              "text-background-color": tokens.surface,
              "text-background-opacity": 0.92
            }
          },
          {
            selector: "edge.graph-label-hovered, edge:selected",
            style: { label: "data(displayLabel)" }
          },
          {
            selector: "edge.semantic",
            style: {
              "line-color": tokens.primary,
              "line-style": "dotted",
              width: 2
            }
          },
          {
            selector: 'edge[directed="true"]',
            style: { "target-arrow-shape": "triangle" }
          },
          {
            selector: "node.provisional",
            style: {
              "background-color": tokens.surface2,
              "border-color": tokens.warn,
              "border-style": "dashed",
              "border-width": 2
            }
          },
          {
            selector: "edge.provisional",
            style: {
              "line-color": tokens.warn,
              "line-style": "dashed",
              "target-arrow-shape": "none"
            }
          }
        ] as cytoscape.StylesheetJson,
        layout: layout === "tags"
          ? { name: "preset", positions: graphTagPositions(graph, drawnNodeIds), animate: false }
          : layoutOptions(layout) as cytoscape.LayoutOptions,
        minZoom: 0.2,
        maxZoom: 2,
        wheelSensitivity: 0.2,
        boxSelectionEnabled: false,
        autounselectify: false,
        hideEdgesOnViewport: largeGraph
      })

      cy.on("tap", "node", (event) => {
        if (event.target.hasClass("provisional")) {
          onSelectProvisionalRef.current?.()
          return
        }
        onSelectNodeRef.current(event.target.id())
      })
      cy.on("tap", "edge", (event) => {
        if (event.target.hasClass("provisional")) {
          onSelectProvisionalRef.current?.()
          return
        }
        const edgeId = event.target.data("primaryEdgeId")
        if (typeof edgeId === "string") onSelectEdgeRef.current?.(edgeId)
      })
      cy.on("mouseover", "node", (event) =>
        event.target.addClass("graph-label-hovered")
      )
      cy.on("mouseout", "node", (event) =>
        event.target.removeClass("graph-label-hovered")
      )
      cy.on("mouseover", "edge", (event) =>
        event.target.addClass("graph-label-hovered")
      )
      cy.on("mouseout", "edge", (event) =>
        event.target.removeClass("graph-label-hovered")
      )
      syncNodeState(cy)
      cy.minZoom(FIT_MIN_ZOOM)
      cy.fit(undefined, 40)
      if (!compactNodeLabels) {
        let labelsShown = false
        const syncZoomLabels = () => {
          const show = cy.zoom() >= NODE_LABEL_ZOOM
          if (show === labelsShown) return
          labelsShown = show
          cy.nodes().toggleClass("graph-label-zoomed", show)
        }
        syncZoomLabels()
        cy.on("zoom", syncZoomLabels)
      }
      cyRef.current = cy
      applyZoomFloor(cy)

      return () => {
        cy.destroy()
        if (cyRef.current === cy) cyRef.current = null
      }
    }, [
      graph,
      compactNodeLabels,
      language,
      layout,
      provisionalOverlays,
      showProvisional,
      syncNodeState,
      themeTick,
      visibleEdgeTypes
    ])

    React.useEffect(() => {
      const cy = cyRef.current
      if (cy) syncNodeState(cy)
    }, [focusNoteId, selectedNodeId, syncNodeState])

    const nodeTypes = React.useMemo(
      () => new Set<string>(graph.nodes.map((node) => node.type)),
      [graph.nodes]
    )

    return (
      <div className="relative h-full min-w-0">
        <div
          ref={containerRef}
          className="h-full w-full bg-bg"
          data-testid="notes-graph-canvas"
          role="img"
          aria-describedby={summaryId}
          aria-label={t("notesSearch.graphCanvasAria", {
            defaultValue: "Notes graph canvas"
          })}
        />
        <p id={summaryId} className="sr-only">
          {t("notesSearch.graphCanvasSummary", {
            defaultValue:
              "Interactive graph with {{nodes}} items and {{edges}} links. Switch to Relationships view for full keyboard navigation.",
            nodes: graph.nodes.length,
            edges: graph.edges.length
          })}
        </p>
        <NotesGraphLegend nodeTypes={nodeTypes} />
      </div>
    )
  }
)

NotesGraphCanvas.displayName = "NotesGraphCanvas"

export default NotesGraphCanvas
