// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, cleanup, renderHook } from "@testing-library/react"
import React from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { useNotesGraphWorkspace } from "../hooks/useNotesGraphWorkspace"
import { NOTES_GRAPH_LIBRARY_REQUEST } from "../notes-graph-view"

/**
 * The Graph's Updated filter (#3558, #3101): a recency window narrows the
 * library graph, however large the library is. The server echoes the window
 * it applied; an older server ignores time_start, and the graph must then
 * not claim to be filtered.
 */
const mocks = vi.hoisted(() => ({
  createSemanticManualLink: vi.fn(),
  fetchNotesGraph: vi.fn()
}))

vi.mock("@/services/note-graph-suggestions", () => ({
  NOTES_GRAPH_SEMANTIC_MAX_TOP_K: 50,
  NotesGraphSuggestionClientError: class extends Error {},
  createSemanticManualLink: mocks.createSemanticManualLink,
  fetchNotesGraph: mocks.fetchNotesGraph
}))

const NOW = new Date("2026-03-10T12:00:00.000Z")
const DAY_MS = 24 * 60 * 60 * 1000

/** The window start a pick made now asks for; the fake clock moves as queries settle. */
const startFor = (days: number) =>
  new Date(Date.now() - days * DAY_MS).toISOString()

type GraphInput = { centerNoteId?: string; tag?: string; timeStart?: string }

const graph = (overrides: Record<string, unknown> = {}) => ({
  nodes: [
    { id: "note:a", type: "note", label: "Alpha note" },
    { id: "note:b", type: "note", label: "Beta note" }
  ],
  edges: [],
  truncated: false,
  truncated_by: [],
  has_more: false,
  cursor: null,
  limits: { max_nodes: 120, max_edges: 480, max_degree: 40 },
  radius_cap_applied: false,
  active_note_count: 300,
  all_notes_note_cap: 500,
  all_notes_eligible: true,
  ...overrides
})

/** A current server: it applies time_start and says so. */
const currentServer =
  (overrides: Record<string, unknown> = {}) =>
  async (input: GraphInput) =>
    graph({
      ...overrides,
      ...(input.timeStart
        ? { time_filter: { field: "updated_at", start: input.timeStart, end: null } }
        : {})
    })

const wrapper =
  (client: QueryClient) =>
  ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

const flush = async () => {
  for (let step = 0; step < 4; step += 1) {
    await act(async () => {
      await Promise.resolve()
      await vi.runAllTimersAsync()
    })
  }
}

const renderWorkspace = () =>
  renderHook(
    () =>
      useNotesGraphWorkspace({
        authorityScope: "authority-a",
        enabled: true,
        isOnline: true,
        initialFocusNoteId: "a",
        radius: 1,
        maxNodes: 120,
        maxEdges: 480
      }),
    {
      wrapper: wrapper(
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      )
    }
  )

const lastInput = () =>
  mocks.fetchNotesGraph.mock.calls.at(-1)?.[0] as GraphInput

describe("useNotesGraphWorkspace Updated filter (#3558)", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(NOW)
    vi.resetAllMocks()
  })

  afterEach(() => {
    cleanup()
    vi.runOnlyPendingTimers()
    vi.useRealTimers()
  })

  it("narrows the library graph to notes updated in the chosen window", async () => {
    mocks.fetchNotesGraph.mockImplementation(currentServer())
    const { result } = renderWorkspace()
    await flush()

    const weekAgo = startFor(7)
    act(() => {
      expect(result.current.filterByRecency("week")).toBe(true)
    })
    await flush()

    expect(result.current.scope).toBe("all")
    expect(result.current.recencyFilter).toBe("week")
    expect(result.current.recencyUnsupported).toBe(false)
    expect(mocks.fetchNotesGraph).toHaveBeenLastCalledWith(
      expect.objectContaining({
        centerNoteId: undefined,
        radius: 1,
        maxNodes: NOTES_GRAPH_LIBRARY_REQUEST.maxNodes,
        timeStart: weekAgo
      })
    )
    expect(result.current.graph?.time_filter?.start).toBe(weekAgo)
  })

  it("narrows a library that is over the All-notes cap", async () => {
    mocks.fetchNotesGraph.mockImplementation(
      currentServer({ active_note_count: 2_000, all_notes_eligible: false })
    )
    const { result } = renderWorkspace()
    await flush()
    expect(result.current.allNotes.eligible).toBe(false)

    const monthAgo = startFor(30)
    act(() => {
      result.current.filterByRecency("month")
    })
    await flush()

    expect(result.current.scope).toBe("all")
    expect(lastInput()).toMatchObject({ centerNoteId: undefined, timeStart: monthAgo })
  })

  it("combines with the tag filter, each surviving the other's changes", async () => {
    mocks.fetchNotesGraph.mockImplementation(currentServer())
    const { result } = renderWorkspace()
    await flush()

    act(() => result.current.filterByTag("reading"))
    await flush()
    const weekAgo = startFor(7)
    act(() => {
      result.current.filterByRecency("week")
    })
    await flush()
    expect(lastInput()).toMatchObject({ tag: "reading", timeStart: weekAgo })

    act(() => result.current.filterByTag(null))
    await flush()

    expect(result.current.scope).toBe("all")
    expect(result.current.recencyFilter).toBe("week")
    expect(lastInput()).toMatchObject({ tag: undefined, timeStart: weekAgo })
  })

  it("clearing the window returns to the focus note when All notes is over the cap", async () => {
    mocks.fetchNotesGraph.mockImplementation(
      currentServer({ active_note_count: 2_000, all_notes_eligible: false })
    )
    const { result } = renderWorkspace()
    await flush()
    act(() => {
      result.current.filterByRecency("week")
    })
    await flush()

    act(() => {
      result.current.filterByRecency(null)
    })
    await flush()

    expect(result.current.scope).toBe("focused")
    expect(result.current.recencyFilter).toBeNull()
    expect(lastInput()).toMatchObject({ centerNoteId: "a", timeStart: undefined })
  })

  it("clearing a window that is not set leaves a focused graph alone", async () => {
    mocks.fetchNotesGraph.mockImplementation(currentServer())
    const { result } = renderWorkspace()
    await flush()

    act(() => {
      result.current.filterByRecency(null)
    })
    await flush()

    expect(result.current.scope).toBe("focused")
  })

  it("Focused and All notes drop the window", async () => {
    mocks.fetchNotesGraph.mockImplementation(currentServer())
    const { result } = renderWorkspace()
    await flush()

    act(() => {
      result.current.filterByRecency("week")
    })
    await flush()
    act(() => {
      result.current.showAllNotes()
    })
    await flush()
    expect(result.current.recencyFilter).toBeNull()
    expect(lastInput()).toMatchObject({ centerNoteId: undefined, timeStart: undefined })

    act(() => {
      result.current.filterByRecency("week")
    })
    await flush()
    act(() => result.current.focus("b"))
    await flush()

    expect(result.current.scope).toBe("focused")
    expect(result.current.recencyFilter).toBeNull()
    expect(lastInput()).toMatchObject({ centerNoteId: "b", timeStart: undefined })
  })

  it("does not claim a window that an older server ignored", async () => {
    // An older server ignores time_start and returns the whole library.
    mocks.fetchNotesGraph.mockImplementation(async () => graph())
    const { result } = renderWorkspace()
    await flush()

    act(() => {
      result.current.filterByRecency("week")
    })
    await flush()

    expect(result.current.recencyUnsupported).toBe(true)
    expect(result.current.recencyFilter).toBeNull()
    expect(result.current.scope).toBe("all")
    expect(result.current.error).toBeNull()
    expect(lastInput().timeStart).toBeUndefined()

    const calls = mocks.fetchNotesGraph.mock.calls.length
    act(() => {
      expect(result.current.filterByRecency("month")).toBe(false)
    })
    await flush()
    expect(result.current.recencyFilter).toBeNull()
    expect(mocks.fetchNotesGraph.mock.calls.slice(calls).every(([input]) => !input.timeStart)).toBe(true)
  })

  it("falls back to the focus note when an older server refuses a library over the cap", async () => {
    mocks.fetchNotesGraph.mockImplementation(async (input: GraphInput) => {
      if (!input.centerNoteId && !input.tag) {
        throw Object.assign(new Error("Too many notes"), { status: 400 })
      }
      return graph({ active_note_count: 2_000, all_notes_eligible: false })
    })
    const { result } = renderWorkspace()
    await flush()

    act(() => {
      result.current.filterByRecency("week")
    })
    await flush()

    expect(result.current.recencyUnsupported).toBe(true)
    expect(result.current.recencyFilter).toBeNull()
    expect(result.current.scope).toBe("focused")
    expect(result.current.error).toBeNull()
    expect(lastInput()).toMatchObject({ centerNoteId: "a", timeStart: undefined })
  })

  it("keeps the filter and reports the error once the server has honored a window", async () => {
    const honoring = currentServer()
    const honored = new Set<string>()
    mocks.fetchNotesGraph.mockImplementation(async (input: GraphInput) => {
      // The first window is honored; a later one fails like any bad request.
      if (input.timeStart && honored.size && !honored.has(input.timeStart)) {
        throw Object.assign(new Error("Bad request"), { status: 400 })
      }
      if (input.timeStart) honored.add(input.timeStart)
      return honoring(input)
    })
    const { result } = renderWorkspace()
    await flush()
    act(() => {
      result.current.filterByRecency("week")
    })
    await flush()

    act(() => {
      result.current.filterByRecency("month")
    })
    await flush()

    expect(result.current.recencyUnsupported).toBe(false)
    expect(result.current.recencyFilter).toBe("month")
    expect(result.current.error).toBeTruthy()
  })
})
