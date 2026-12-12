import type { MediaNavigationNode } from "@/hooks/useMediaNavigation"

const formatClock = (seconds: number): string => {
  const total = Math.max(0, Math.floor(seconds))
  const h = Math.floor(total / 3600)
  const mm = Math.floor((total % 3600) / 60)
  const ss = String(total % 60).padStart(2, "0")
  return h > 0 ? `${h}:${String(mm).padStart(2, "0")}:${ss}` : `${mm}:${ss}`
}

// Transcript "sections" are one Whisper segment each, roughly one sentence
// (2026-12-11 review F14). Merge them into blocks labelled by start time.
// ponytail: fixed one-minute blocks; real chapters need detection on the server.
const TRANSCRIPT_BLOCK_SECONDS = 60

export const groupTranscriptSegments = (nodes: MediaNavigationNode[]): MediaNavigationNode[] => {
  const allSegments = nodes.every(
    (node) => node.source === "transcript_segment" && typeof node.target_start === "number"
  )
  if (nodes.length === 0 || !allSegments) return nodes
  const blocks: MediaNavigationNode[] = []
  for (const node of nodes) {
    const block = blocks[blocks.length - 1]
    if (block && (node.target_start as number) - (block.target_start as number) < TRANSCRIPT_BLOCK_SECONDS) {
      blocks[blocks.length - 1] = { ...block, target_end: node.target_end ?? block.target_end }
      continue
    }
    blocks.push({ ...node, order: blocks.length, path_label: formatClock(node.target_start as number) })
  }
  return blocks
}
