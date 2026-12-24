/**
 * The Graph toolbar's Updated filter (#3558, #3101). It narrows the library
 * graph to recently updated notes, and on a server that ignores the filter
 * it is switched off and says so, rather than looking applied.
 */
import type {
  NotesGraphNode,
  NotesGraphResponse
} from "@/services/note-graph-suggestions"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import React from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import NotesGraphWorkspace from "../NotesGraphWorkspace"

const { mockCanvas, mockFocusNode, mockUseNotesGraphWorkspace } = vi.hoisted(() => ({
  mockCanvas: vi.fn(),
  mockFocusNode: vi.fn(),
  mockUseNotesGraphWorkspace: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      options?: string | { defaultValue?: string; [key: string]: unknown }
    ) => {
      const fallback =
        typeof options === "string" ? options : options?.defaultValue ?? key
      if (typeof options !== "object") return fallback
      return Object.entries(options).reduce(
        (value, [name, replacement]) =>
          value.replace(`{{${name}}}`, String(replacement)),
        fallback
      )
    }
  })
}))

vi.mock("../hooks/useNotesGraphWorkspace", () => ({
  useNotesGraphWorkspace: mockUseNotesGraphWorkspace
}))

vi.mock("../hooks/useNotesGraphSuggestions", () => ({
  useNotesGraphSuggestions: () => ({ provisionalBySuggestionId: {} })
}))

vi.mock("../NotesGraphInspector", () => ({
  default: () => <div data-testid="notes-graph-inspector" />
}))

vi.mock("../NotesGraphCanvas", async () => {
  const ReactModule = await import("react")
  return {
    default: ReactModule.forwardRef((props: Record<string, unknown>, ref) => {
      mockCanvas(props)
      ReactModule.useImperativeHandle(ref, () => ({
        zoomIn: vi.fn(),
        zoomOut: vi.fn(),
        fit: vi.fn(),
        focusNode: mockFocusNode
      }))
      return <div data-testid="notes-graph-canvas" />
    })
  }
})

const noteNode = (id: string, label = id): NotesGraphNode => ({
  id,
  type: "note",
  label,
  created_at: null,
  deleted: false,
  degree: 0,
  tag_count: 0,
  primary_source_id: null
})

const baseGraph: NotesGraphResponse = {
  nodes: [noteNode("note:a", "Alpha note"), noteNode("note:b", "Beta note"), noteNode("note:c", "Lonely note")],
  edges: [
    {
      id: "wikilink:a:b",
      source: "note:a",
      target: "note:b",
      type: "wikilink",
      directed: true,
      weight: null,
      label: null
    }
  ],
  truncated: false,
  truncated_by: [],
  has_more: false,
  cursor: null,
  limits: { max_nodes: 120, max_edges: 480, max_degree: 40 },
  radius_cap_applied: false,
  active_note_count: 3,
  all_notes_note_cap: 500,
  all_notes_eligible: true,
  manual_link_authorized: false
}

const workspaceState = (overrides: Record<string, unknown> = {}) => ({
  graph: baseGraph,
  graphQuery: { isFetching: false },
  focusNoteId: "a",
  scope: "focused" as const,
  tagFilter: null,
  filterByTag: vi.fn(),
  layout: "dagre" as const,
  setLayout: vi.fn(),
  search: "",
  setSearch: vi.fn(),
  searchResults: [],
  visibleEdgeTypes: new Set(["manual", "wikilink", "backlink", "tag_membership", "source_membership"]),
  toggleEdgeType: vi.fn(),
  semantic: {
    enabled: false,
    setEnabled: vi.fn(),
    threshold: 0.75,
    setThreshold: vi.fn(),
    topK: 10,
    maxTopK: 50,
    setTopK: vi.fn(),
    focusRequired: false,
    reset: vi.fn()
  },
  semanticIndex: undefined,
  allNotes: { activeNoteCount: 3, effectiveNoteCap: 500, eligible: true },
  canExpand: false,
  expand: vi.fn(),
  focus: vi.fn(),
  showAllNotes: vi.fn(() => true),
  refresh: vi.fn(),
  isPermissionDenied: false,
  createManualLink: vi.fn(),
  manualLinkPendingEdgeIds: new Set<string>(),
  queryIdentity: "q",
  isOffline: false,
  isLoading: false,
  error: null,
  ...overrides
})

type WorkspaceProps = React.ComponentProps<typeof NotesGraphWorkspace>

const renderWorkspace = (props: Partial<WorkspaceProps> = {}) => {
  const client = new QueryClient()
  const view = (next: Partial<WorkspaceProps>) => (
    <QueryClientProvider client={client}>
      <NotesGraphWorkspace
        authorityScope="authority-a"
        isOnline
        initialFocusNoteId="a"
        selectedNoteId="a"
        hasActiveNotes
        onSelectNote={vi.fn()}
        onCreateNote={vi.fn()}
        {...props}
        {...next}
      />
    </QueryClientProvider>
  )
  const rendered = render(view({}))
  return { ...rendered, rerenderWith: (next: Partial<WorkspaceProps>) => rendered.rerender(view(next)) }
}

const recencyState = (overrides: Record<string, unknown> = {}) => {
  const filterByRecency = vi.fn(() => true)
  const state = workspaceState({
    recencyFilter: null,
    recencyUnsupported: false,
    filterByRecency,
    ...overrides
  })
  return { ...state, filterByRecency }
}

describe("NotesGraphWorkspace Updated filter (#3558)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  afterEach(() => cleanup())

  it("narrows the graph to a recency window once the select settles", async () => {
    const state = recencyState()
    mockUseNotesGraphWorkspace.mockReturnValue(state)
    renderWorkspace()

    const select = screen.getByRole("combobox", { name: "Updated" })
    expect(select).toHaveValue("")
    expect(
      within(select).getAllByRole("option").map((option) => option.textContent)
    ).toEqual(["Any time", "Past week", "Past month", "Past 3 months", "Past year"])

    fireEvent.change(select, { target: { value: "month" } })

    await waitFor(() => expect(state.filterByRecency).toHaveBeenCalledWith("month"))
    expect(state.filterByRecency).toHaveBeenCalledTimes(1)
  })

  it("shows the active window and clears it with Any time", async () => {
    const state = recencyState({ recencyFilter: "week", scope: "all" })
    mockUseNotesGraphWorkspace.mockReturnValue(state)
    renderWorkspace()

    const select = screen.getByRole("combobox", { name: "Updated" })
    expect(select).toHaveValue("week")
    // A filtered library graph is neither Focused nor All notes.
    expect(screen.getByRole("button", { name: "All notes" })).toHaveAttribute("aria-pressed", "false")
    expect(screen.getByRole("button", { name: "Focused" })).toHaveAttribute("aria-pressed", "false")

    fireEvent.change(select, { target: { value: "" } })

    await waitFor(() => expect(state.filterByRecency).toHaveBeenCalledWith(null))
  })

  it("switches the filter off and says why on a server that ignores it", () => {
    mockUseNotesGraphWorkspace.mockReturnValue(
      recencyState({ recencyUnsupported: true })
    )
    renderWorkspace()

    const select = screen.getByRole("combobox", { name: "Updated" })
    expect(select).toBeDisabled()
    expect(select).toHaveValue("")
    expect(screen.getByTestId("notes-graph-recency-unsupported")).toHaveTextContent(
      "This server can't filter the graph by date, so the Updated filter is off."
    )
  })

  it("points to the Updated filter too when the library is over the All-notes cap", () => {
    mockUseNotesGraphWorkspace.mockReturnValue(
      recencyState({
        allNotes: { activeNoteCount: 2000, effectiveNoteCap: 500, eligible: false }
      })
    )
    renderWorkspace()

    expect(screen.getByTestId("notes-graph-all-disabled-reason")).toHaveTextContent(
      "Pick a tag or an Updated range to see part of it."
    )
  })

  it("does not repeat the over-the-cap reason while a window shows part of the library", () => {
    mockUseNotesGraphWorkspace.mockReturnValue(
      recencyState({
        recencyFilter: "week",
        scope: "all",
        allNotes: { activeNoteCount: 2000, effectiveNoteCap: 500, eligible: false }
      })
    )
    renderWorkspace()

    expect(screen.queryByTestId("notes-graph-all-disabled-reason")).not.toBeInTheDocument()
  })

  it("keeps the tag-only hint on a server that ignores the Updated filter", () => {
    mockUseNotesGraphWorkspace.mockReturnValue(
      recencyState({
        recencyUnsupported: true,
        allNotes: { activeNoteCount: 2000, effectiveNoteCap: 500, eligible: false }
      })
    )
    renderWorkspace()

    expect(screen.getByTestId("notes-graph-all-disabled-reason")).toHaveTextContent(
      "This library has 2000. Pick a tag under Filters to see part of it."
    )
  })
})
