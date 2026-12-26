import { isTranscriptNavigationKey, retainTranscriptRows, useRetainedReplyRow, useTranscriptSkipTarget } from "@/components/Common/ChatTranscriptNavigation"
import React from "react"
import { defaultRangeExtractor, observeElementOffset, useVirtualizer } from "@tanstack/react-virtual"
import { isEditableTarget } from "@/utils/editable-target"

export type ChatTimelineNavigation = {
  reveal: (messageIndex: number) => Promise<boolean>
}

const blockSelector = (index: number) =>
  `:scope > [data-timeline-block="${index}"]`

// Compare nests replies inside model cards that are themselves articles.
const nextMessage = (turn: HTMLElement, direction: number, origin = turn) => {
  const messages = Array.from(turn.querySelectorAll<HTMLElement>("[data-transcript-message]"))
    .filter(message => message.closest('[role="log"]') === turn.parentElement)
  if (origin === turn) return messages.at(direction === 1 ? 0 : -1)
  const current = messages.indexOf(origin)
  return current >= 0 ? messages[current + direction] : undefined
}

const focusTurn = (turn: HTMLElement, direction: number) => {
  const edge = nextMessage(turn, direction)
  if (edge) {
    edge.focus()
    return edge
  }
  // Unmarked custom turns may contain a single article alongside a macro card.
  const messages = turn.querySelectorAll<HTMLElement>(
    ':scope > :is(article, [role="article"])'
  )
  const target = messages.length === 1 && messages[0].hasAttribute("tabindex") ? messages[0] : turn
  target.focus()
  return target
}

/** Window rendering only. Selection, search and provider input retain every row. */
export function VirtualChatTimeline<T>({
  blocks,
  getKey,
  messageBlocks,
  scrollParentRef,
  navigationRef,
  renderBlock,
  log
}: {
  blocks: T[]
  getKey: (index: number) => string
  messageBlocks: Map<number, number>
  scrollParentRef?: React.RefObject<HTMLDivElement>
  navigationRef?: React.MutableRefObject<ChatTimelineNavigation | null>
  renderBlock: (block: T, index: number) => React.ReactNode
  /**
   * Make the rows the transcript's log (AX-11): only messages, a polite log
   * of additions, busy while a reply streams so the reply is read once it
   * settles.
   */
  log?: {
    label: string
    busy: boolean
    formatTurnLabel: (position: number, total: number) => string
    isTurn?: (block: T) => boolean
    onNavigate?: () => void
  }
}) {
  // The scroll ancestor attaches after the first child layout pass. Mounting
  // the log gives the virtualizer another pass with that parent available.
  const [container, setContainer] = React.useState<HTMLDivElement | null>(null)
  const pending = React.useRef<{
    index: number
    blockKey?: string
    resolve: (mounted: boolean) => void
  } | null>(null)
  const [scrollMargin, setScrollMargin] = React.useState(0)
  const isTurn = log?.isTurn
  const { turnIndices, turnPositions } = React.useMemo(() => {
    // Navigation follows visible turns. A message may also appear in a
    // later Compare group, which is where its search result leads.
    const turnIndices: number[] = []
    const turnPositions = new Map<number, number>()
    blocks.forEach((block, index) => {
      if (isTurn && !isTurn(block)) return
      turnPositions.set(index, turnIndices.length)
      turnIndices.push(index)
    })
    return { turnIndices, turnPositions }
  }, [blocks, isTurn])
  const enabled = Boolean(scrollParentRef) && blocks.length > 100
  const lastTurn = turnIndices.at(-1)
  const replyIndex = useRetainedReplyRow(
    enabled && Boolean(log?.busy), lastTurn, lastTurn === undefined ? undefined : getKey(lastTurn)
  )
  const virtualizer = useVirtualizer({
    count: blocks.length,
    enabled,
    getScrollElement: () => scrollParentRef?.current ?? null,
    observeElementOffset: (instance, report) => {
      // TanStack's debounced scroll reset can run after its listener is removed.
      let active = true
      const detach = observeElementOffset(instance, (offset, scrolling) => {
        if (active) report(offset, scrolling)
      })
      return () => {
        active = false
        detach?.()
      }
    },
    getItemKey: getKey,
    rangeExtractor: range => retainTranscriptRows(
      container, defaultRangeExtractor(range), blocks.length, getKey, replyIndex
    ),
    estimateSize: () => 160,
    overscan: 4,
    scrollMargin
  })
  const rows = virtualizer.getVirtualItems()
  React.useLayoutEffect(() => {
    const parent = scrollParentRef?.current
    const element = container
    if (!parent || !element || !enabled) return
    const measure = () =>
      setScrollMargin(
        element.getBoundingClientRect().top -
          parent.getBoundingClientRect().top +
          parent.scrollTop
      )
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(parent)
    if (element.parentElement) observer.observe(element.parentElement)
    return () => observer.disconnect()
  }, [container, enabled, scrollParentRef])
  const stopAlignment = React.useRef<(() => void) | null>(null)
  const cancelPendingReveal = React.useCallback(() => {
    stopAlignment.current?.()
    pending.current?.resolve(false)
    pending.current = null
  }, [])
  React.useLayoutEffect(() => cancelPendingReveal, [cancelPendingReveal])
  React.useEffect(() => {
    const request = pending.current
    if (!request) return
    if (request.blockKey !== undefined && (
      request.index >= blocks.length || getKey(request.index) !== request.blockKey
    )) {
      cancelPendingReveal()
    } else if (container?.querySelector(blockSelector(request.index))) {
      pending.current = null
      request.resolve(true)
    }
  })
  const revealBlock = React.useCallback(async (index: number, blockKey?: string) => {
    cancelPendingReveal()
    if (!enabled) return true
    const offset = virtualizer.getOffsetForIndex(index, "center")
    if (!offset) return false
    if (container?.querySelector(blockSelector(index))) {
      // Coarse mounting only; the caller aligns the mounted message after
      // checking its view fence. No old index retry can undo a later scroll.
      virtualizer.scrollToOffset(offset[0], { align: "start" })
      return true
    }
    return new Promise<boolean>((resolve) => {
      pending.current = { index, blockKey, resolve }
      virtualizer.scrollToOffset(offset[0], { align: "start" })
    })
  }, [cancelPendingReveal, container, enabled, virtualizer])
  React.useLayoutEffect(() => {
    if (!navigationRef) return
    navigationRef.current = {
      reveal: async (messageIndex) => {
        const index = messageBlocks.get(messageIndex)
        return index === undefined ? false : revealBlock(index)
      }
    }
    return () => {
      navigationRef.current = null
      // The message index can change while a reply streams. A keyboard
      // reveal is tied to the turn's key and can survive that refresh.
      if (pending.current && pending.current.blockKey === undefined) cancelPendingReveal()
    }
  }, [cancelPendingReveal, messageBlocks, navigationRef, revealBlock])

  const navigableLog = turnIndices.length > 0
  const transcriptId = useTranscriptSkipTarget(Boolean(log && navigableLog))
  const handleTurnKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (!isTranscriptNavigationKey(event)) return

    const transcript = event.currentTarget
    const origin = event.target
    if (!(origin instanceof HTMLElement) || isEditableTarget(origin) ||
        origin.closest('[role="log"]') !== transcript) return
    const turn = origin.closest<HTMLElement>("[data-timeline-block]")
    if (origin !== transcript && (
      turn?.parentElement !== transcript ||
      (origin !== turn && !origin.matches('article, [role="article"]'))
    )) return

    event.preventDefault()
    event.stopPropagation()
    const direction = event.key === "ArrowUp" ? -1 : 1
    if (turn) {
      // A lazy Compare block may finish loading after its group received focus.
      const next = nextMessage(turn, direction, origin)
      if (next) {
        cancelPendingReveal()
        log?.onNavigate?.()
        next.focus()
        return
      }
    }
    const position = turn
      ? turnPositions.get(Number(turn.dataset.timelineBlock))
      : direction === 1 ? -1 : turnIndices.length
    if (position === undefined) return
    const index = turnIndices[position + direction]
    if (index === undefined) return

    log?.onNavigate?.()
    const target = transcript.querySelector<HTMLElement>(blockSelector(index))
    if (target) {
      cancelPendingReveal()
      focusTurn(target, direction)
      return
    }

    const key = getKey(index)
    void revealBlock(index, key).then((mounted) => {
      if (!mounted || !transcript.isConnected) return
      const { activeElement, body } = transcript.ownerDocument
      // Scrolling can unmount the focused row. Still finish the move unless
      // the reader moved focus somewhere else.
      if (activeElement !== origin && (origin.isConnected || activeElement !== body)) return
      const destination = transcript.querySelector<HTMLElement>(blockSelector(index))
      if (destination?.dataset.timelineKey !== key) return
      const focused = focusTurn(destination, direction)
      const parent = scrollParentRef?.current
      if (!parent || focused.ownerDocument.activeElement !== focused) return
      // Late measurements can push the focused reply past the old scroll limit.
      // Follow its first position correction only while the reader stays put.
      const { scrollTop } = parent
      const observer = new ResizeObserver(() => {
        if (parent.scrollTop !== scrollTop || focused.ownerDocument.activeElement !== focused) {
          stop()
          return
        }
        const bounds = parent.getBoundingClientRect()
        const row = focused.getBoundingClientRect()
        if (row.top < bounds.bottom && row.bottom > bounds.top) return
        stop()
        focused.scrollIntoView({ block: "nearest" })
      })
      const stop = () => {
        observer.disconnect()
        focused.removeEventListener("blur", stop)
        stopAlignment.current = null
      }
      stopAlignment.current = stop
      focused.addEventListener("blur", stop)
      observer.observe(transcript)
    })
  }

  return (
    <div
      ref={setContainer}
      id={transcriptId}
      className={log
        ? "relative w-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus"
        : "relative w-full"}
      style={enabled ? { height: virtualizer.getTotalSize() } : undefined}
      {...(log
        ? {
            role: "log",
            "aria-label": log.label,
            "aria-live": "polite" as const,
            "aria-relevant": "additions" as const,
            "aria-busy": log.busy || undefined,
            "aria-keyshortcuts": navigableLog ? "Alt+ArrowUp Alt+ArrowDown" : undefined,
            tabIndex: navigableLog ? 0 : undefined,
            onKeyDown: navigableLog ? handleTurnKeyDown : undefined
          }
        : {})}
    >
      {(enabled
        ? rows.map((row) => ({ index: row.index, row }))
        : blocks.map((_, index) => ({ index, row: null }))
      ).map(({ index, row }) => {
        const turnPosition = turnPositions.get(index)
        const navigable = log !== undefined && turnPosition !== undefined
        return (
          <div
            key={getKey(index)}
            data-index={index}
            data-timeline-block={index}
            data-timeline-key={getKey(index)}
            ref={enabled ? virtualizer.measureElement : undefined}
            role={navigable ? "group" : undefined}
            aria-label={navigable ? log.formatTurnLabel(turnPosition + 1, turnIndices.length) : undefined}
            tabIndex={navigable ? -1 : undefined}
            className={navigable
              ? "flex w-full flex-col items-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus"
              : "flex w-full flex-col items-center"}
            style={
              row
                ? {
                    position: "absolute",
                    top: 0,
                    left: 0,
                    transform: `translateY(${row.start - scrollMargin}px)`
                  }
                : undefined
            }
          >
            {renderBlock(blocks[index], index)}
          </div>
        )
      })}
    </div>
  )
}
