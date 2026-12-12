import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import type { WorkspaceSource } from "@/types/workspace"

import { describe, expect, it, vi } from "vitest"
import { numberedChapterNodes, SectionScopePicker } from "../SectionScopePicker"
import type { MediaNavigationNode } from "@/hooks/useMediaNavigation"

const node = (id: string, title: string, level = 2): MediaNavigationNode => ({
  id, title, level, parent_id: null, order: 0, path_label: null, target_type: "page",
  target_start: 1, target_end: null, target_href: null, source: "generated_toc", confidence: 0.85
})

describe("reviewed numbered chapter proposals", () => {
  it("selects the consecutive chapter level while retaining contribution children in the outline", () => {
    const nodes = [node("group", "SECTION I", 1), node("first", "1. First chapter"),
      node("for", "Case for retention", 3), node("against", "Case for closure", 3), node("last", "2. Last chapter")]
    expect(numberedChapterNodes(nodes).map(item => item.id)).toEqual(["first", "last"])
    expect(nodes).toHaveLength(5)
  })
  it("does not claim a fragmented or untrusted heading series is a chapter list", () => {
    expect(numberedChapterNodes([node("first", "1. First"), node("third", "3. Third")])).toEqual([])
    expect(numberedChapterNodes([node("first", "1. First"), { ...node("last", "2. Last"), source: "generated" }])).toEqual([])
  })
})

vi.mock("@/components/Media/MediaSectionNavigator", () => ({ MediaSectionNavigator: () => null }))
vi.mock("@/hooks/useMediaNavigation", () => ({
  useMediaNavigation: (_id: number, options: { vectorReady?: boolean }) => ({
    data: { nodes: [node("first", "1. First")], navigation_version: options.vectorReady ? "after" : "before" }
  }),
  useMediaSectionContent: () => ({})
}))

it("shows indexing separately and asks before updating selected chapter versions", () => {
  const source = {
    id: "doc", mediaId: 1, title: "Book", statusDetails: { lifecycleState: "indexing", progressPercent: 61 },
    readiness: { vector_ready: false }
  } as WorkspaceSource
  const selection = { source_id: "doc", node_id: "first", navigation_version: "before" }
  const props = { disabled: false, onChange: vi.fn(), selections: [selection] }
  const view = render(<SectionScopePicker {...props} source={source} />)
  expect(screen.getByText(/Vector indexing.*61%/)).toBeTruthy()
  const ready = { ...source, readiness: { ...source.readiness!, vector_ready: true } }
  view.rerender(<SectionScopePicker {...props} source={ready} />)
  expect(props.onChange).not.toHaveBeenCalled()
  fireEvent.click(screen.getByText("Use reviewed sections"))
  expect(props.onChange).toHaveBeenCalledWith("doc", [{ ...selection, navigation_version: "after" }])
  view.rerender(<SectionScopePicker {...props} selections={[{ ...selection, node_id: "gone" }]} source={ready} />)
  expect(screen.queryByText("Use reviewed sections")).toBeNull()
})

it("distinguishes pending vector search from a failed index without showing a synthetic percentage", () => {
  const source = {
    id: "doc", mediaId: 1, title: "Book",
    statusDetails: { lifecycleState: "partially_queryable", statusReason: "vector_index_pending", progressPercent: 75 }
  } as WorkspaceSource
  const props = { disabled: false, onChange: vi.fn(), selections: [] }
  const view = render(<SectionScopePicker {...props} source={source} />)
  expect(screen.getByText(/Text search is available/).textContent).not.toContain("75%")
  view.rerender(<SectionScopePicker {...props} source={{
    ...source, statusDetails: { ...source.statusDetails, statusReason: "vector_index_failed" }
  }} />)
  expect(screen.getByText(/Vector indexing failed/)).toBeTruthy()
})
