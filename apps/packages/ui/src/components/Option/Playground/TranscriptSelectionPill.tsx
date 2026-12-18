import React from "react"
import { useTranslation } from "react-i18next"
import { MessageSquarePlus, MessageSquareQuote, Quote, StickyNote } from "lucide-react"

export interface TranscriptSelectionPayload {
  excerpt: string
  messageId: string | null
  serverMessageId: string | null
  role: string | null
  surroundingText: string
}

export interface TranscriptSelectionPillProps {
  containerRef: React.RefObject<HTMLElement | null>
  disabled?: boolean
  onSaveToNote: (payload: TranscriptSelectionPayload) => void | Promise<void>
  onAskSideChat: (payload: TranscriptSelectionPayload) => void
  onAnnotate?: (payload: TranscriptSelectionPayload) => void
}

const actionClassName =
  "inline-flex min-h-8 max-w-full items-center gap-1.5 rounded-md px-2.5 text-start font-medium hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"

export const formatQuotedMarkdown = (text: string): string =>
  text
    .trim()
    .split(/\r?\n/)
    .map((line) => `> ${line}`)
    .join("\n")

const findMessageBodyAncestor = (node: Node | null): HTMLElement | null => {
  let current: Node | null = node
  while (current) {
    if (
      current.nodeType === Node.ELEMENT_NODE &&
      (current as HTMLElement).getAttribute("data-message-body") === "true"
    ) {
      return current as HTMLElement
    }
    current = current.parentNode
  }
  return null
}

const isInsideEditableControl = (node: Node | null): boolean => {
  let current: Node | null = node
  while (current) {
    if (current.nodeType === Node.ELEMENT_NODE) {
      const el = current as HTMLElement
      const tag = el.tagName
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        el.isContentEditable ||
        el.hasAttribute("data-chat-message-editor")
      ) {
        return true
      }
    }
    current = current.parentNode
  }
  return false
}

export const TranscriptSelectionPill: React.FC<
  TranscriptSelectionPillProps
> = ({
  containerRef,
  disabled = false,
  onSaveToNote,
  onAskSideChat,
  onAnnotate
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [selectionState, setSelectionState] = React.useState<{
    payload: TranscriptSelectionPayload
    range: Range
  } | null>(null)
  const pillRef = React.useRef<HTMLDivElement | null>(null)

  const dismiss = React.useCallback(() => {
    setSelectionState(null)
  }, [])

  const evaluateSelection = React.useCallback(() => {
    if (disabled || typeof window === "undefined") {
      setSelectionState(null)
      return
    }
    const container = containerRef.current
    if (!container) {
      setSelectionState(null)
      return
    }
    const selection = window.getSelection()
    if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
      setSelectionState(null)
      return
    }
    const text = selection.toString().trim()
    if (text.length < 2) {
      setSelectionState(null)
      return
    }
    const range = selection.getRangeAt(0)
    if (
      !container.contains(range.commonAncestorContainer) ||
      isInsideEditableControl(range.commonAncestorContainer)
    ) {
      setSelectionState(null)
      return
    }
    const bodyEl =
      findMessageBodyAncestor(range.commonAncestorContainer) ||
      findMessageBodyAncestor(range.startContainer)
    if (!bodyEl) {
      setSelectionState(null)
      return
    }
    const rect = range.getBoundingClientRect()
    if (!rect || (rect.width === 0 && rect.height === 0)) {
      setSelectionState(null)
      return
    }

    const surroundingText = (bodyEl.textContent || "").trim().slice(0, 1200)

    setSelectionState({
      payload: {
        excerpt: text,
        messageId: bodyEl.getAttribute("data-message-id"),
        serverMessageId: bodyEl.getAttribute("data-server-message-id"),
        role: bodyEl.getAttribute("data-message-role"),
        surroundingText
      },
      range
    })
  }, [containerRef, disabled])

  React.useLayoutEffect(() => {
    const pill = pillRef.current
    if (!pill || !selectionState) return
    const { range } = selectionState

    const positionToolbar = () => {
      const gap = 8
      const viewport = document.documentElement
      const viewportWidth = viewport.clientWidth || window.innerWidth
      const viewportHeight = viewport.clientHeight || window.innerHeight
      pill.style.maxWidth = `${viewportWidth - 2 * gap}px`
      pill.style.maxHeight = `${viewportHeight - 2 * gap}px`

      const anchor = range.getBoundingClientRect()
      const { width, height } = pill.getBoundingClientRect()
      const centeredLeft = anchor.left + (anchor.width - width) / 2
      const above = anchor.top - height - gap
      const preferredTop = above >= gap ? above : anchor.bottom + gap
      const left = Math.max(gap, Math.min(centeredLeft, viewportWidth - width - gap))
      const top = Math.max(gap, Math.min(preferredTop, viewportHeight - height - gap))
      pill.style.left = `${left}px`
      pill.style.top = `${top}px`
    }

    positionToolbar()
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(positionToolbar)
    observer?.observe(pill)
    window.addEventListener("resize", positionToolbar)
    return () => {
      observer?.disconnect()
      window.removeEventListener("resize", positionToolbar)
    }
  }, [selectionState])

  React.useEffect(() => {
    if (disabled || typeof document === "undefined") {
      setSelectionState(null)
      return
    }
    const onPointerUp = (event: MouseEvent) => {
      if (pillRef.current?.contains(event.target as Node)) return
      evaluateSelection()
    }
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setSelectionState(null)
        return
      }
      if (event.shiftKey || event.key === "Shift") {
        evaluateSelection()
      }
    }
    const onSelectionChange = () => {
      const sel = window.getSelection()
      if (!sel || sel.isCollapsed) {
        setSelectionState(null)
      }
    }
    document.addEventListener("mouseup", onPointerUp)
    document.addEventListener("keyup", onKeyUp)
    document.addEventListener("selectionchange", onSelectionChange)
    return () => {
      document.removeEventListener("mouseup", onPointerUp)
      document.removeEventListener("keyup", onKeyUp)
      document.removeEventListener("selectionchange", onSelectionChange)
    }
  }, [disabled, evaluateSelection])

  if (!selectionState) {
    return null
  }

  const { payload } = selectionState

  const clearBrowserSelection = () => {
    try {
      window.getSelection()?.removeAllRanges()
    } catch {
      // Ignore selection clear errors in restricted environments.
    }
    dismiss()
  }

  const handleQuote = () => {
    const quoted = formatQuotedMarkdown(payload.excerpt)
    if (typeof window !== "undefined") {
      window.dispatchEvent(
        new CustomEvent("tldw:set-composer-message", {
          detail: {
            message: quoted,
            append: true,
            focus: true
          }
        })
      )
    }
    clearBrowserSelection()
  }

  const handleSaveToNote = () => {
    void onSaveToNote(payload)
    clearBrowserSelection()
  }

  const handleAskSideChat = () => {
    onAskSideChat(payload)
    clearBrowserSelection()
  }

  const handleAnnotate = () => {
    onAnnotate?.(payload)
    clearBrowserSelection()
  }

  return (
    <div
      ref={pillRef}
      role="toolbar"
      aria-label={t(
        "playground:selection.toolbarAria",
        "Selected text actions"
      )}
      data-testid="transcript-selection-pill"
      className="fixed z-50 flex w-max flex-wrap items-center gap-1 overflow-auto rounded-lg border border-border bg-elevated px-1.5 py-1 text-caption shadow-lg"
    >
      <button
        type="button"
        data-testid="selection-action-quote"
        onMouseDown={(event) => event.preventDefault()}
        onClick={handleQuote}
        className={`${actionClassName} text-text`}
      >
        <Quote className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
        <span className="min-w-0 break-words">{t("playground:selection.quote", "Quote")}</span>
      </button>
      <button
        type="button"
        data-testid="selection-action-save-note"
        onMouseDown={(event) => event.preventDefault()}
        onClick={handleSaveToNote}
        className={`${actionClassName} text-text`}
      >
        <StickyNote className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
        <span className="min-w-0 break-words">{t("playground:selection.saveToNote", "Save to Note")}</span>
      </button>
      <button
        type="button"
        data-testid="selection-action-side-chat"
        onMouseDown={(event) => event.preventDefault()}
        onClick={handleAskSideChat}
        className={`${actionClassName} text-primary`}
      >
        <MessageSquareQuote className="size-3.5 shrink-0" aria-hidden="true" />
        <span className="min-w-0 break-words">{t("playground:selection.askSideChat", "Ask side-chat")}</span>
      </button>
      {onAnnotate ? (
        <button
          type="button"
          data-testid="selection-action-annotate"
          onMouseDown={(event) => event.preventDefault()}
          onClick={handleAnnotate}
          className={`${actionClassName} text-text`}
        >
          <MessageSquarePlus className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          <span className="min-w-0 break-words">{t("playground:selection.annotate", "Annotate")}</span>
        </button>
      ) : null}
    </div>
  )
}
