import { removeReasoning } from "@/libs/reasoning"

const COLLAPSE_WHITESPACE = /\s+/g
const SENTENCE_BOUNDARY = /(?<=[.!?])\s+/

const collapseWhitespace = (value: string): string =>
  value.replace(COLLAPSE_WHITESPACE, " ").trim()

const normalizeSegment = (value: string): string =>
  collapseWhitespace(value).toLowerCase()

const truncateSegment = (value: string, maxChars = 160): string => {
  const collapsed = collapseWhitespace(value)
  if (!collapsed) return ""
  // Read at most two UTF-16 units per code point, plus one point to detect clipping.
  const characters = Array.from(collapsed.slice(0, 2 * (maxChars + 1)))
  if (characters.length <= maxChars) return collapsed
  if (maxChars <= 3) return "..."
  return `${characters.slice(0, maxChars - 3).join("")}...`
}

const segmentResponse = (value: string): string[] => {
  // Reasoning can span lines and sentences, so remove it before counting differences.
  return removeReasoning(value)
    .split(/\n+/)
    .flatMap((line) => line.split(SENTENCE_BOUNDARY))
    .map(collapseWhitespace)
    .filter(Boolean)
}

const uniqueSegmentsByKey = (segments: string[]): Map<string, string> => {
  const map = new Map<string, string>()
  segments.forEach((segment) => {
    const key = normalizeSegment(segment)
    if (!key || map.has(key)) return
    map.set(key, segment)
  })
  return map
}

export type CompareResponseDiff = {
  baselineSegments: number
  candidateSegments: number
  sharedSegments: number
  overlapRatio: number
  addedHighlights: string[]
  removedHighlights: string[]
  hasMeaningfulDifference: boolean
}

export const computeResponseDiffPreview = (params: {
  baseline: string
  candidate: string
  maxHighlights?: number
}): CompareResponseDiff => {
  const { baseline, candidate, maxHighlights = 2 } = params
  const safeHighlightLimit =
    Number.isFinite(maxHighlights) && maxHighlights > 0
      ? Math.floor(maxHighlights)
      : 2

  const baselineMap = uniqueSegmentsByKey(segmentResponse(baseline))
  const candidateMap = uniqueSegmentsByKey(segmentResponse(candidate))

  const baselineKeys = Array.from(baselineMap.keys())
  const candidateKeys = Array.from(candidateMap.keys())

  const sharedSegments = candidateKeys.reduce((acc, key) => {
    if (baselineMap.has(key)) return acc + 1
    return acc
  }, 0)

  const addedHighlights = candidateKeys
    .filter((key) => !baselineMap.has(key))
    .slice(0, safeHighlightLimit)
    .map((key) => truncateSegment(candidateMap.get(key) || ""))

  const removedHighlights = baselineKeys
    .filter((key) => !candidateMap.has(key))
    .slice(0, safeHighlightLimit)
    .map((key) => truncateSegment(baselineMap.get(key) || ""))

  const denominator = Math.max(candidateMap.size, baselineMap.size, 1)
  const overlapRatio = Math.max(
    0,
    Math.min(1, Number((sharedSegments / denominator).toFixed(4)))
  )

  return {
    baselineSegments: baselineMap.size,
    candidateSegments: candidateMap.size,
    sharedSegments,
    overlapRatio,
    addedHighlights,
    removedHighlights,
    hasMeaningfulDifference:
      addedHighlights.length > 0 || removedHighlights.length > 0
  }
}
