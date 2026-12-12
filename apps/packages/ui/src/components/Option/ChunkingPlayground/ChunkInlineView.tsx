import React, { useMemo } from "react"
import { useTranslation } from "react-i18next"
import { Tooltip } from "antd"
import { Alert } from "@/components/ui/primitives/Alert"
import { useDarkMode } from "@/hooks/useDarkmode"
import { getChunkColor, type Chunk } from "@/services/chunking"

interface ChunkInlineViewProps {
  originalText: string
  chunks: Chunk[]
  highlightedIndex: number | null
  onChunkClick?: (index: number | null) => void
}

interface TextSegment {
  text: string
  chunkIndices: number[] // Can belong to multiple chunks if overlap
}

const adjustColorOpacity = (color: string, delta: number): string => {
  const match = color.match(
    /rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/
  )
  if (!match) return color
  const [, r, g, b, a = "1"] = match
  const alpha = Number.parseFloat(a)
  if (Number.isNaN(alpha)) return color
  const newAlpha = Math.min(1, Math.max(0, alpha + delta))
  return `rgba(${r}, ${g}, ${b}, ${newAlpha})`
}

const resolveStart = (chunk: Chunk): number | null => {
  const start =
    chunk.metadata.start_char ??
    chunk.metadata.start_index ??
    chunk.metadata.start ??
    chunk.metadata.offset_start
  return typeof start === "number" && Number.isFinite(start) ? start : null
}

const resolveEnd = (chunk: Chunk): number | null => {
  const end =
    chunk.metadata.end_char ??
    chunk.metadata.end_index ??
    chunk.metadata.end ??
    chunk.metadata.offset_end
  return typeof end === "number" && Number.isFinite(end) ? end : null
}

function buildInlinePreview(text: string, chunks: Chunk[]) {
  if (!text || chunks.length === 0) return null

  const boundaries = new Set([0, text.length])
  const ranges: [number, number][] = []
  for (const chunk of chunks) {
    const start = resolveStart(chunk)
    const end = resolveEnd(chunk)
    if (start === null || end === null || start < 0 || end < start || end > text.length) {
      return null
    }
    ranges.push([start, end])
    boundaries.add(start)
    boundaries.add(end)
  }

  const sorted = [...boundaries].sort((a, b) => a - b)
  const boundaryIndex = new Map(sorted.map((offset, index) => [offset, index]))
  const segments: TextSegment[] = sorted.slice(1).map((end, index) => ({
    text: text.slice(sorted[index], end),
    chunkIndices: []
  }))
  const wordCounts: number[] = []
  // Visit only the segments each chunk covers. Input order determines stripe and click order.
  ranges.forEach(([start, end], index) => {
    if (start === end) return
    const chunk = chunks[index]
    wordCounts[index] = chunk.metadata.word_count ?? chunk.text.split(/\s+/).filter(Boolean).length
    const first = boundaryIndex.get(start)!
    const afterLast = boundaryIndex.get(end)!
    for (let i = first; i < afterLast; i++) {
      segments[i].chunkIndices.push(index)
    }
  })

  return { segments, wordCounts }
}

export const ChunkInlineView: React.FC<ChunkInlineViewProps> = ({
  originalText,
  chunks,
  highlightedIndex,
  onChunkClick
}) => {
  const { t } = useTranslation(["settings"])
  const { mode } = useDarkMode()
  const isDark = mode === "dark"

  const preview = useMemo(() => buildInlinePreview(originalText, chunks), [originalText, chunks])

  if (!originalText || chunks.length === 0) {
    return null
  }

  if (!preview) {
    return (
      <Alert
        variant="info"
        title={t(
          "settings:chunkingPlayground.inlineUnavailable",
          "Inline view requires character offsets; switch to Cards to inspect chunks."
        )}
      />
    )
  }

  const { segments, wordCounts } = preview

  const getSegmentStyle = (
    segment: TextSegment
  ): React.CSSProperties => {
    if (segment.chunkIndices.length === 0) {
      return {}
    }

    const isHighlighted = segment.chunkIndices.includes(highlightedIndex ?? -1)

    if (segment.chunkIndices.length === 1) {
      // Single chunk - solid color
      const color = getChunkColor(segment.chunkIndices[0], isDark)
      return {
        backgroundColor: isHighlighted
          ? adjustColorOpacity(color, 0.3)
          : color,
        cursor: "pointer",
        transition: "background-color 0.2s"
      }
    }

    // Overlap region - use striped pattern
    const colors = segment.chunkIndices.map((idx) => getChunkColor(idx, isDark))
    const stripeWidth = 4 // pixels

    // Create a diagonal stripe gradient
    const gradientStops = colors.flatMap((color, i) => [
      `${color} ${i * stripeWidth}px`,
      `${color} ${(i + 1) * stripeWidth}px`
    ])

    return {
      backgroundImage: `repeating-linear-gradient(
        45deg,
        ${gradientStops.join(", ")}
      )`,
      backgroundSize: `${stripeWidth * colors.length * 2}px ${stripeWidth * colors.length * 2}px`,
      cursor: "pointer",
      transition: "opacity 0.2s",
      opacity: isHighlighted ? 1 : 0.8,
      border: isHighlighted ? "1px solid rgba(0,0,0,0.3)" : "none"
    }
  }

  const renderSegment = (segment: TextSegment, idx: number) => {
    if (segment.chunkIndices.length === 0) {
      // Not part of any chunk - render as plain text
      return (
        <span key={idx} className="text-text-subtle">
          {segment.text}
        </span>
      )
    }

    const chunkInfo = segment.chunkIndices.map((chunkIdx) => {
      return t(
        "settings:chunkingPlayground.chunkInfo",
        "Chunk {{index}}: {{words}} words",
        {
          index: chunkIdx + 1,
          words: wordCounts[chunkIdx]
        }
      )
    })

    const isOverlap = segment.chunkIndices.length > 1

    return (
      <Tooltip
        key={idx}
        title={
          <div>
            {isOverlap && (
              <div className="font-bold text-warn mb-1">
                {t("settings:chunkingPlayground.overlapRegion", "Overlap Region")}
              </div>
            )}
            {chunkInfo.map((info, i) => (
              <div key={i}>{info}</div>
            ))}
          </div>
        }
        placement="top">
        <span
          style={getSegmentStyle(segment)}
          className="rounded-sm px-0.5"
          onClick={() => {
            // Click to highlight the first chunk in this segment
            onChunkClick?.(segment.chunkIndices[0])
          }}>
          {segment.text}
        </span>
      </Tooltip>
    )
  }

  return (
    <div className="space-y-4">
      {/* Legend */}
      <div className="flex flex-wrap gap-2 text-xs">
        {chunks.slice(0, 8).map((_, idx) => (
          <div
            key={idx}
            className="flex items-center gap-1 px-2 py-1 rounded"
            style={{ backgroundColor: getChunkColor(idx, isDark) }}>
            <span>
              {t("settings:chunkingPlayground.chunkIndex", "Chunk {{index}}", {
                index: idx + 1
              })}
            </span>
          </div>
        ))}
        {chunks.length > 8 && (
          <span className="text-text-muted">
            {t("settings:chunkingPlayground.additionalChunks", "+{{count}} more", {
              count: chunks.length - 8
            })}
          </span>
        )}
      </div>

      {/* Text with highlights */}
      <div
        className="p-4 rounded-lg bg-surface2 font-mono text-sm whitespace-pre-wrap break-words max-h-[500px] overflow-y-auto custom-scrollbar"
        style={{ lineHeight: 1.8 }}>
        {segments.map((segment, idx) => renderSegment(segment, idx))}
      </div>

      {/* Click hint */}
      <p className="text-xs text-text-muted text-center">
        {t(
          "settings:chunkingPlayground.clickHint",
          "Click on a highlighted section to focus on that chunk"
        )}
      </p>
    </div>
  )
}
