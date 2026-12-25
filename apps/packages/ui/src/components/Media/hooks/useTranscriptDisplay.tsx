import React, { useState, useEffect, useMemo, useCallback, useRef } from 'react'
import { smoothScrollBehavior } from '@/utils/reduced-motion'
import type { MediaResultItem } from '../types'
import { buildReadAlongSegments } from '../read-along/media-read-along-segments'
import type { ReadAlongSegment } from '../read-along/types'
import { parseLeadingTranscriptTiming } from '@/utils/media-transcript-display'
import { isEditableTarget } from "@/utils/editable-target"

export const LARGE_PLAIN_CONTENT_THRESHOLD_CHARS = 120_000
export const LARGE_PLAIN_CONTENT_CHUNK_CHARS = 32_000
const LARGE_PLAIN_CONTENT_PREFETCH_MARGIN_PX = 640

const normalizeFindQuery = (value: string): string => value.trim()

export const findInContentOffsets = (text: string, query: string): number[] => {
  const needle = normalizeFindQuery(query)
  if (!text || !needle) return []
  // Match the original string. Lowercasing can expand a single code point (e.g. İ)
  // and move every subsequent offset away from the DOM's UTF-16 positions.
  const literal = needle.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const pattern = new RegExp(literal, 'giu')
  return Array.from(text.matchAll(pattern), match => match.index)
}

/** Case-insensitive literal matches within each text node under the root. */
export const findTextRanges = (root: Node, query: string): Range[] => {
  const ranges: Range[] = []
  const needle = normalizeFindQuery(query)
  if (!needle) return ranges
  const doc = root.ownerDocument ?? document
  const walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (const index of findInContentOffsets(node.nodeValue ?? '', needle)) {
      const range = doc.createRange()
      range.setStart(node, index)
      range.setEnd(node, index + needle.length)
      ranges.push(range)
    }
  }
  return ranges
}

export const getNextFindMatchIndex = (
  currentIndex: number,
  totalMatches: number,
  direction: 1 | -1
): number => {
  if (!Number.isFinite(totalMatches) || totalMatches <= 0) return -1
  if (!Number.isFinite(currentIndex) || currentIndex < 0 || currentIndex >= totalMatches) {
    return direction === -1 ? totalMatches - 1 : 0
  }
  if (direction === 1) {
    return (currentIndex + 1) % totalMatches
  }
  return (currentIndex - 1 + totalMatches) % totalMatches
}

const parseTimestampToSeconds = (value: string): number | null => {
  const trimmed = value.trim()
  if (!trimmed) return null
  const parts = trimmed.split(':').map((part) => Number(part))
  if (parts.some((part) => !Number.isFinite(part) || part < 0)) return null
  if (parts.length === 2) {
    const [minutes, seconds] = parts
    return Math.floor(minutes * 60 + seconds)
  }
  if (parts.length === 3) {
    const [hours, minutes, seconds] = parts
    return Math.floor(hours * 3600 + minutes * 60 + seconds)
  }
  return null
}

const scrollToCharOffset = (
  container: HTMLElement,
  targetStart: number,
  contentLength: number
): boolean => {
  if (!Number.isFinite(targetStart) || targetStart < 0) return false
  if (!Number.isFinite(contentLength) || contentLength <= 0) return false

  const ratio = Math.min(
    1,
    Math.max(0, targetStart / Math.max(1, contentLength - 1))
  )
  const containerMaxScroll = container.scrollHeight - container.clientHeight
  if (Number.isFinite(containerMaxScroll) && containerMaxScroll > 0) {
    const top = Math.round(containerMaxScroll * ratio)
    if (typeof container.scrollTo === 'function') {
      container.scrollTo({ top, behavior: smoothScrollBehavior() })
    } else {
      container.scrollTop = top
    }
    return true
  }

  if (typeof document === 'undefined') return false
  const docScroller =
    document.scrollingElement instanceof HTMLElement
      ? document.scrollingElement
      : document.documentElement instanceof HTMLElement
        ? document.documentElement
        : null
  if (!docScroller) return false

  const docMaxScroll = docScroller.scrollHeight - docScroller.clientHeight
  if (!Number.isFinite(docMaxScroll) || docMaxScroll <= 0) return false
  const top = Math.round(docMaxScroll * ratio)

  if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
    window.scrollTo({ top, behavior: smoothScrollBehavior() })
  } else if (typeof docScroller.scrollTo === 'function') {
    docScroller.scrollTo({ top, behavior: smoothScrollBehavior() })
  } else {
    docScroller.scrollTop = top
  }
  return true
}

export interface UseTranscriptDisplayDeps {
  displayContent: string
  content: string
  selectedMedia: MediaResultItem | null
  effectiveRenderMode: string
  shouldHideTranscriptTimings: boolean
  hasClickableTranscriptTimestamps: boolean
  activeReadAlongSegmentId?: string | null
  contentScrollContainerRef: React.RefObject<HTMLDivElement | null>
  rootContainerRef: React.RefObject<HTMLDivElement | null>
  mediaPlayerRef: React.RefObject<HTMLMediaElement | null>
  t: (key: string, opts?: Record<string, any>) => string
}

const renderReadAlongWrappedText = (
  text: string,
  segments: ReadAlongSegment[],
  activeReadAlongSegmentId: string | null | undefined
): React.ReactNode => {
  if (!text || segments.length === 0) return text

  const visibleSegments = segments
    .filter(
      (segment) =>
        segment.displayStart != null &&
        segment.displayEnd != null &&
        segment.displayStart >= 0 &&
        segment.displayEnd > segment.displayStart &&
        segment.displayStart < text.length &&
        segment.displayEnd <= text.length
    )
    .sort((left, right) => left.displayStart! - right.displayStart!)

  if (visibleSegments.length === 0) return text

  const parts: React.ReactNode[] = []
  let cursor = 0
  visibleSegments.forEach((segment) => {
    const start = segment.displayStart!
    const end = segment.displayEnd!
    if (start < cursor) return
    if (start > cursor) {
      parts.push(text.slice(cursor, start))
    }
    const isActive = segment.id === activeReadAlongSegmentId
    parts.push(
      <span
        key={`read-along-segment-${segment.id}`}
        data-read-along-segment-id={segment.id}
        data-read-along-active={isActive ? 'true' : undefined}
        className={isActive ? 'rounded bg-primary/20 px-0.5 text-text' : undefined}
      >
        {text.slice(start, end)}
      </span>
    )
    cursor = end
  })

  if (cursor < text.length) {
    parts.push(text.slice(cursor))
  }

  return <>{parts}</>
}

const getReadAlongSegmentEndOffset = (
  segmentId: string | null | undefined
): number | null => {
  if (!segmentId) return null
  const idParts = segmentId.split(':')
  const endValue = idParts[idParts.length - 1]
  if (!endValue) return null
  const endOffset = Number(endValue)
  return Number.isFinite(endOffset) && endOffset >= 0 ? endOffset : null
}

const normalizeTranscriptSource = (value: string): string => value.replace(/\r\n/g, '\n')

const getVisibleTranscriptLine = (line: string): string => {
  const parsed = parseLeadingTranscriptTiming(line)
  return parsed ? `${parsed.leadingWhitespace}${parsed.text}` : line
}

const getDisplayOffsetForSourceOffset = (
  sourceContent: string,
  displayContent: string,
  sourceOffset: number
): number => {
  if (!Number.isFinite(sourceOffset) || sourceOffset <= 0) return 0
  const normalizedSource = normalizeTranscriptSource(sourceContent)
  if (normalizedSource === displayContent) {
    return Math.min(displayContent.length, sourceOffset)
  }
  if (sourceOffset >= normalizedSource.length) return displayContent.length

  const lines = normalizedSource.split('\n')
  let currentSourceOffset = 0
  let currentDisplayOffset = 0

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]
    const hasLineBreak = index < lines.length - 1
    const sourceLineLength = line.length + (hasLineBreak ? 1 : 0)
    const displayLineLength =
      getVisibleTranscriptLine(line).length + (hasLineBreak ? 1 : 0)
    const nextSourceOffset = currentSourceOffset + sourceLineLength
    const nextDisplayOffset = currentDisplayOffset + displayLineLength

    if (sourceOffset <= nextSourceOffset) {
      return Math.min(displayContent.length, nextDisplayOffset)
    }

    currentSourceOffset = nextSourceOffset
    currentDisplayOffset = nextDisplayOffset
  }

  return displayContent.length
}

const getChunkBoundaryEnd = (requiredEnd: number, totalLength: number): number => {
  const boundedEnd = Math.max(0, Math.min(totalLength, requiredEnd))
  if (boundedEnd <= 0) return 0
  return Math.min(
    totalLength,
    Math.ceil(boundedEnd / LARGE_PLAIN_CONTENT_CHUNK_CHARS) *
      LARGE_PLAIN_CONTENT_CHUNK_CHARS
  )
}

const getSourceWindowForDisplayWindow = (
  sourceContent: string,
  displayContent: string,
  displayWindowLength: number
): string => {
  const normalizedSource = normalizeTranscriptSource(sourceContent)
  const targetDisplayLength = Math.max(
    0,
    Math.min(displayContent.length, displayWindowLength)
  )

  if (targetDisplayLength >= displayContent.length) return normalizedSource
  if (normalizedSource === displayContent) {
    return normalizedSource.slice(0, targetDisplayLength)
  }

  const lines = normalizedSource.split('\n')
  let sourceEnd = 0
  let displayEnd = 0

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]
    const hasLineBreak = index < lines.length - 1
    sourceEnd += line.length + (hasLineBreak ? 1 : 0)
    displayEnd += getVisibleTranscriptLine(line).length + (hasLineBreak ? 1 : 0)

    if (displayEnd >= targetDisplayLength) {
      return normalizedSource.slice(0, sourceEnd)
    }
  }

  return normalizedSource
}

export function useTranscriptDisplay(deps: UseTranscriptDisplayDeps) {
  const {
    displayContent,
    content,
    selectedMedia,
    effectiveRenderMode,
    shouldHideTranscriptTimings,
    hasClickableTranscriptTimestamps,
    activeReadAlongSegmentId,
    contentScrollContainerRef,
    rootContainerRef,
    mediaPlayerRef,
    t
  } = deps

  const [visiblePlainContentChars, setVisiblePlainContentChars] = useState(
    () => Math.min(displayContent.length, LARGE_PLAIN_CONTENT_CHUNK_CHARS)
  )
  const [findBarOpen, setFindBarOpen] = useState(false)
  const [findQuery, setFindQuery] = useState('')
  const [findMatchOffsets, setFindMatchOffsets] = useState<number[]>([])
  const [activeFindMatchIndex, setActiveFindMatchIndex] = useState(-1)
  const findInputRef = useRef<HTMLInputElement | null>(null)
  const findMatchElementRefs = useRef<Array<HTMLElement | null>>([])
  // A callback ref, so collapsing and re-expanding the content (a new root)
  // re-runs the highlight effect.
  const [richFindRoot, richFindRootRef] = useState<HTMLDivElement | null>(null)
  const [richFindDomVersion, setRichFindDomVersion] = useState(0)
  const [richFindMatchCount, setRichFindMatchCount] = useState(0)

  const normalizedFindQuery = useMemo(() => normalizeFindQuery(findQuery), [findQuery])
  const richFindActive = effectiveRenderMode !== 'plain' && Boolean(normalizedFindQuery)

  const shouldRenderTranscriptTimestampChips =
    hasClickableTranscriptTimestamps &&
    !shouldHideTranscriptTimings &&
    !normalizedFindQuery

  const shouldUseChunkedPlainRendering = useMemo(
    () =>
      effectiveRenderMode === 'plain' &&
      !shouldRenderTranscriptTimestampChips &&
      !normalizedFindQuery &&
      displayContent.length > LARGE_PLAIN_CONTENT_THRESHOLD_CHARS,
    [
      displayContent.length,
      effectiveRenderMode,
      normalizedFindQuery,
      shouldRenderTranscriptTimestampChips
    ]
  )

  const visiblePlainContent = useMemo(() => {
    if (!displayContent) return ''
    if (!shouldUseChunkedPlainRendering) return displayContent
    return displayContent.slice(
      0,
      Math.max(0, Math.min(displayContent.length, visiblePlainContentChars))
    )
  }, [displayContent, shouldUseChunkedPlainRendering, visiblePlainContentChars])

  useEffect(() => {
    if (!shouldUseChunkedPlainRendering) return
    const activeSourceEndOffset = getReadAlongSegmentEndOffset(activeReadAlongSegmentId)
    if (activeSourceEndOffset == null) return
    const activeDisplayEndOffset = getDisplayOffsetForSourceOffset(
      content,
      displayContent,
      activeSourceEndOffset
    )
    const nextVisibleEnd = getChunkBoundaryEnd(activeDisplayEndOffset, displayContent.length)

    setVisiblePlainContentChars((prev) => {
      const next = Math.min(displayContent.length, Math.max(prev, nextVisibleEnd))
      return next > prev ? next : prev
    })
  }, [
    activeReadAlongSegmentId,
    content,
    displayContent.length,
    displayContent,
    shouldUseChunkedPlainRendering
  ])

  const readAlongContentWindow = useMemo(() => {
    if (!shouldUseChunkedPlainRendering) return content
    return getSourceWindowForDisplayWindow(
      content,
      displayContent,
      visiblePlainContentChars
    )
  }, [
    content,
    displayContent,
    shouldUseChunkedPlainRendering,
    visiblePlainContentChars
  ])

  const readAlongDisplayContentWindow = shouldUseChunkedPlainRendering
    ? visiblePlainContent
    : displayContent

  const readAlongSegments = useMemo(
    () =>
      buildReadAlongSegments({
        mediaId: selectedMedia?.id != null ? String(selectedMedia.id) : 'unknown-media',
        content: readAlongContentWindow,
        displayContent: readAlongDisplayContentWindow,
        renderMode: effectiveRenderMode,
        hideTranscriptTimings: shouldHideTranscriptTimings
      }),
    [
      effectiveRenderMode,
      readAlongContentWindow,
      readAlongDisplayContentWindow,
      selectedMedia?.id,
      shouldHideTranscriptTimings
    ]
  )

  const hasUnrenderedPlainContent =
    shouldUseChunkedPlainRendering && visiblePlainContentChars < displayContent.length

  const loadMorePlainContent = useCallback(() => {
    if (!shouldUseChunkedPlainRendering) return
    setVisiblePlainContentChars((prev) =>
      Math.min(
        displayContent.length,
        Math.max(0, prev) + LARGE_PLAIN_CONTENT_CHUNK_CHARS
      )
    )
  }, [displayContent.length, shouldUseChunkedPlainRendering])

  // Rendered views count what is on screen: markup and link URLs hide source matches.
  const findMatchCount =
    effectiveRenderMode === 'plain' ? findMatchOffsets.length : richFindMatchCount

  const moveFindMatch = useCallback(
    (direction: 1 | -1) => {
      setActiveFindMatchIndex((prev) =>
        getNextFindMatchIndex(prev, findMatchCount, direction)
      )
    },
    [findMatchCount]
  )

  const closeFindBar = useCallback(() => {
    setFindBarOpen(false)
    setFindQuery('')
    setFindMatchOffsets([])
    setActiveFindMatchIndex(-1)
    findMatchElementRefs.current = []
  }, [])

  const highlightedPlainContent = useMemo<React.ReactNode>(() => {
    findMatchElementRefs.current = []
    if (!displayContent) {
      return t('review:mediaPage.noContent', {
        defaultValue: 'No content available'
      })
    }
    const plainText = shouldUseChunkedPlainRendering ? visiblePlainContent : displayContent
    if (!normalizedFindQuery) {
      return renderReadAlongWrappedText(
        plainText,
        readAlongSegments,
        activeReadAlongSegmentId
      )
    }
    if (findMatchOffsets.length === 0) {
      return plainText
    }

    const parts: React.ReactNode[] = []
    const queryLength = normalizedFindQuery.length
    let cursor = 0

    findMatchOffsets.forEach((start, index) => {
      if (start < cursor) return
      if (start > cursor) {
        parts.push(displayContent.slice(cursor, start))
      }
      const end = Math.min(displayContent.length, start + queryLength)
      const isActive = index === activeFindMatchIndex
      parts.push(
        <mark
          key={`find-match-${index}-${start}`}
          ref={(node) => {
            findMatchElementRefs.current[index] = node
          }}
          data-find-match-index={index}
          className={
            isActive
              ? 'rounded bg-primary/30 text-text px-0.5'
              : 'rounded bg-warn/20 text-text px-0.5'
          }
        >
          {displayContent.slice(start, end)}
        </mark>
      )
      cursor = end
    })

    if (cursor < displayContent.length) {
      parts.push(displayContent.slice(cursor))
    }

    return <>{parts}</>
  }, [
    activeFindMatchIndex,
    activeReadAlongSegmentId,
    displayContent,
    findMatchOffsets,
    normalizedFindQuery,
    readAlongSegments,
    shouldUseChunkedPlainRendering,
    t,
    visiblePlainContent
  ])

  // Reset visible chars when content changes
  useEffect(() => {
    if (!displayContent) {
      setVisiblePlainContentChars(0)
      return
    }
    if (!shouldUseChunkedPlainRendering) {
      setVisiblePlainContentChars(displayContent.length)
      return
    }
    setVisiblePlainContentChars(
      Math.min(displayContent.length, LARGE_PLAIN_CONTENT_CHUNK_CHARS)
    )
  }, [displayContent.length, selectedMedia?.id, shouldUseChunkedPlainRendering])

  // Infinite scroll for chunked content
  useEffect(() => {
    if (!hasUnrenderedPlainContent) return
    const container = contentScrollContainerRef.current
    if (!container) return

    const maybeLoadMore = () => {
      if (container.clientHeight <= 0 || container.scrollHeight <= 0) {
        return
      }
      if (
        container.scrollTop + container.clientHeight <
        container.scrollHeight - LARGE_PLAIN_CONTENT_PREFETCH_MARGIN_PX
      ) {
        return
      }
      setVisiblePlainContentChars((prev) =>
        Math.min(
          displayContent.length,
          Math.max(0, prev) + LARGE_PLAIN_CONTENT_CHUNK_CHARS
        )
      )
    }

    if (
      visiblePlainContentChars === LARGE_PLAIN_CONTENT_CHUNK_CHARS &&
      container.scrollTop > 0
    ) {
      maybeLoadMore()
    }
    container.addEventListener('scroll', maybeLoadMore, { passive: true })
    return () => {
      container.removeEventListener('scroll', maybeLoadMore)
    }
  }, [displayContent.length, hasUnrenderedPlainContent, visiblePlainContentChars, contentScrollContainerRef])

  // Update find match offsets
  useEffect(() => {
    const offsets = findInContentOffsets(displayContent, findQuery)
    setFindMatchOffsets(offsets)
    setActiveFindMatchIndex(offsets.length > 0 ? 0 : -1)
  }, [displayContent, findQuery])

  // Reset find bar on media change
  useEffect(() => {
    setFindBarOpen(false)
    setFindQuery('')
    setFindMatchOffsets([])
    setActiveFindMatchIndex(-1)
    findMatchElementRefs.current = []
  }, [selectedMedia?.id])

  // Auto-focus find input
  useEffect(() => {
    if (!findBarOpen) return
    const timer = window.setTimeout(() => {
      findInputRef.current?.focus()
      findInputRef.current?.select()
    }, 0)
    return () => window.clearTimeout(timer)
  }, [findBarOpen])

  // Scroll to active match
  useEffect(() => {
    if (activeFindMatchIndex < 0 || findMatchOffsets.length === 0) return

    const activeNode = findMatchElementRefs.current[activeFindMatchIndex]
    if (activeNode && typeof activeNode.scrollIntoView === 'function') {
      activeNode.scrollIntoView({ behavior: smoothScrollBehavior(), block: 'center' })
      return
    }

    const container = contentScrollContainerRef.current
    const offset = findMatchOffsets[activeFindMatchIndex]
    if (effectiveRenderMode === 'plain' && container && Number.isFinite(offset) && displayContent.length > 0) {
      scrollToCharOffset(container, offset, displayContent.length)
    }
  }, [activeFindMatchIndex, displayContent.length, effectiveRenderMode, findMatchOffsets, contentScrollContainerRef])

  // Rendered (markdown/HTML) views have no <mark>s: paint matches with the CSS
  // Custom Highlight API, which leaves the rendered DOM untouched, and scroll
  // the active match itself (not its paragraph) to the middle of the scroller.
  // The lazy preview swaps its fallback for the rendered nodes under the same
  // root, which leaves the ranges on removed text: recount on DOM changes.
  useEffect(() => {
    if (!richFindRoot || !richFindActive || typeof MutationObserver === 'undefined') return
    const observer = new MutationObserver(() => setRichFindDomVersion((version) => version + 1))
    observer.observe(richFindRoot, { childList: true, subtree: true, characterData: true })
    return () => observer.disconnect()
  }, [richFindRoot, richFindActive])

  useEffect(() => {
    const ranges = richFindActive && richFindRoot ? findTextRanges(richFindRoot, normalizedFindQuery) : []
    setRichFindMatchCount(ranges.length)
    if (ranges.length === 0) return
    const active = ranges[Math.min(Math.max(activeFindMatchIndex, 0), ranges.length - 1)]
    const registry = typeof CSS !== 'undefined' ? (CSS as any).highlights : undefined
    const HighlightCtor = (globalThis as any).Highlight
    if (registry && HighlightCtor) {
      registry.set('media-find', new HighlightCtor(...ranges))
      registry.set('media-find-active', new HighlightCtor(active))
    }
    const container = contentScrollContainerRef.current
    if (container && typeof active.getBoundingClientRect === 'function' && typeof container.scrollTo === 'function') {
      const top = active.getBoundingClientRect().top - container.getBoundingClientRect().top
      container.scrollTo({
        top: container.scrollTop + top - container.clientHeight / 2,
        behavior: smoothScrollBehavior()
      })
    }
    return () => {
      registry?.delete('media-find')
      registry?.delete('media-find-active')
    }
  }, [activeFindMatchIndex, contentScrollContainerRef, normalizedFindQuery, richFindActive, richFindDomVersion, richFindRoot])

  // Ctrl+F handler
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey)) return
      if (event.key.toLowerCase() !== 'f') return

      const target = event.target as HTMLElement | null
      if (isEditableTarget(target)) return

      const root = rootContainerRef.current
      if (
        root &&
        target &&
        target !== document.body &&
        !root.contains(target)
      ) {
        return
      }

      event.preventDefault()
      setFindBarOpen(true)
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [rootContainerRef])

  const handleTranscriptTimestampSeek = useCallback((timestamp: string) => {
    const seconds = parseTimestampToSeconds(timestamp)
    if (seconds == null) return
    const player = mediaPlayerRef.current
    if (!player) return
    player.currentTime = seconds
  }, [mediaPlayerRef])

  return {
    // State
    visiblePlainContentChars,
    findBarOpen,
    setFindBarOpen,
    findQuery,
    setFindQuery,
    findMatchOffsets,
    activeFindMatchIndex,
    findInputRef,
    findMatchElementRefs,
    richFindRootRef,
    // Computed
    normalizedFindQuery,
    shouldRenderTranscriptTimestampChips,
    shouldUseChunkedPlainRendering,
    visiblePlainContent,
    hasUnrenderedPlainContent,
    readAlongSegments,
    findMatchCount,
    highlightedPlainContent,
    // Callbacks
    loadMorePlainContent,
    moveFindMatch,
    closeFindBar,
    handleTranscriptTimestampSeek
  }
}
