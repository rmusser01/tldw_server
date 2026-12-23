import { describe, expect, it } from "vitest"
import type { MediaNavigationNode } from "@/hooks/useMediaNavigation"
import { groupTranscriptSegments } from "../transcriptNavigationBlocks"

const segment = (idx: number, start: number, end: number): MediaNavigationNode => ({
  id: `transcript_segment:${idx}`,
  parent_id: null,
  level: 1,
  title: `Sentence ${idx}`,
  order: idx,
  path_label: String(idx + 1),
  target_type: "time_range",
  target_start: start,
  target_end: end,
  target_href: null,
  source: "transcript_segment",
  confidence: 0.8
})

describe("groupTranscriptSegments (2026-12-11 review F14)", () => {
  it("turns one-sentence transcript segments into minute blocks labelled by start time", () => {
    const nodes = [
      segment(0, 0, 4),
      segment(1, 4, 30),
      segment(2, 30, 59.5),
      segment(3, 61, 70),
      segment(4, 70, 125),
      segment(5, 3725, 3730)
    ]

    expect(groupTranscriptSegments(nodes)).toEqual([
      { ...nodes[0], order: 0, path_label: "0:00", target_end: 59.5 },
      { ...nodes[3], order: 1, path_label: "1:01", target_end: 125 },
      { ...nodes[5], order: 2, path_label: "1:02:05", target_end: 3730 }
    ])
  })

  it("starts a new block when timestamps restart, as in a second chunk", () => {
    const nodes = [segment(0, 0, 30), segment(1, 50, 80), segment(2, 0, 20), segment(3, 30, 45)]

    expect(groupTranscriptSegments(nodes)).toEqual([
      { ...nodes[0], order: 0, path_label: "0:00", target_end: 80 },
      { ...nodes[2], order: 1, path_label: "0:00", target_end: 45 }
    ])
  })

  it("leaves real chapters and mixed sources untouched", () => {
    const chapter = { ...segment(0, 0, 10), id: "toc:1", source: "generated_toc" }
    const nodes = [chapter, segment(1, 10, 20)]

    expect(groupTranscriptSegments(nodes)).toBe(nodes)
    expect(groupTranscriptSegments([])).toEqual([])
  })
})
