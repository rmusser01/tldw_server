import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { TimelineModal } from "../TimelineModal"

const timelineState = vi.hoisted(() => ({
  isOpen: true,
  isLoading: false,
  error: null as string | null,
  graph: null as { nodes: unknown[]; edges: unknown[] } | null,
  selectedNodeId: null as string | null,
  closeTimeline: vi.fn(),
  selectNode: vi.fn(),
  settings: {
    showLegend: false,
    userNodeColor: "rgb(59 130 246)",
    assistantNodeColor: "rgb(255 255 255)",
    systemNodeColor: "rgb(107 114 128)",
  },
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_: string, options: { defaultValue: string }) => options.defaultValue })
}))

vi.mock("../GraphCanvas", () => ({
  GraphCanvas: () => <div data-testid="timeline-graph" />,
}))

vi.mock("../NodeInfoPanel", () => ({
  NodeInfoPanel: () => <aside data-testid="timeline-node-info" />,
}))

vi.mock("../TimelineToolbar", () => ({
  TimelineToolbar: () => <nav data-testid="timeline-toolbar" />,
}))

vi.mock("@/store/timeline", () => ({
  useTimelineStore: () => timelineState,
}))

describe("TimelineModal product states", () => {
  beforeEach(() => {
    timelineState.isOpen = true
    timelineState.isLoading = false
    timelineState.error = null
    timelineState.graph = null
    timelineState.selectedNodeId = null
    timelineState.settings.showLegend = false
    timelineState.closeTimeline.mockClear()
    timelineState.selectNode.mockClear()
  })

  afterEach(() => {
    cleanup()
  })

  it("renders loading state without timeline alerts", () => {
    timelineState.isLoading = true

    render(<TimelineModal />)

    expect(screen.getByRole("dialog", { name: "Chat timeline" })).toBeInTheDocument()
    expect(screen.getByRole("status")).toHaveTextContent(
      "Loading chat timeline…"
    )
    expect(screen.queryByText("Could not load the chat timeline")).not.toBeInTheDocument()
    expect(screen.queryByText("No messages yet")).not.toBeInTheDocument()
  })

  it("renders the timeline error through the design-system Alert primitive", () => {
    timelineState.error = "scopeChanged"

    render(<TimelineModal />)

    const title = screen.getByText("Could not load the chat timeline")
    const alert = title.closest('[data-ds-component="Alert"]')
    expect(alert).toBeInTheDocument()
    expect(alert).toHaveAttribute("role", "alert")
    expect(alert).toHaveTextContent("The active server or account changed. Reopen the page and try again.")
    expect(alert).not.toHaveTextContent("scopeChanged")
  })

  it("renders the empty timeline through the design-system Alert primitive", () => {
    render(<TimelineModal />)

    const title = screen.getByText("No messages yet")
    const alert = title.closest('[data-ds-component="Alert"]')
    expect(alert).toBeInTheDocument()
    expect(alert).toHaveAttribute("role", "status")
    expect(alert).toHaveAttribute("aria-live", "polite")
    expect(
      screen.getByText("Send a message in this chat to start the timeline.")
    ).toBeInTheDocument()
  })

  it("renders the graph state and preserves close behavior", () => {
    timelineState.graph = { nodes: [{ type: "message" }], edges: [] }

    render(<TimelineModal />)

    expect(screen.getByTestId("timeline-graph")).toBeInTheDocument()
    expect(screen.queryByText("No messages yet")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    expect(timelineState.closeTimeline).toHaveBeenCalledTimes(1)
  })
})
