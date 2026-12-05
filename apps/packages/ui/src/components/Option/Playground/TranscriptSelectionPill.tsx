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
    top: number
    left: number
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

    const viewportWidth =
      typeof window !== "undefined" ? window.innerWidth : 1024
    const centerX = rect.left + rect.width / 2
    const clampedLeft = Math.max(140, Math.min(viewportWidth - 140, centerX))
    const clampedTop = Math.max(12, rect.top - 48)

    const surroundingText = (bodyEl.textContent || "").trim().slice(0, 1200)

    setSelectionState({
      payload: {
        excerpt: text,
        messageId: bodyEl.getAttribute("data-message-id"),
        serverMessageId: bodyEl.getAttribute("data-server-message-id"),
        role: bodyEl.getAttribute("data-message-role"),
        surroundingText
      },
      top: clampedTop,
      left: clampedLeft
    })
  }, [containerRef, disabled])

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

  const { payload, top, left } = selectionState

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
      style={{
        position: "fixed",
        top: `${top}px`,
        left: `${left}px`,
        transform: "translateX(-50%)"
      }}
      className="z-50 inline-flex items-center gap-1 rounded-full border border-border bg-elevated px-1.5 py-1 shadow-lg"
    >
      <button
        type="button"
        data-testid="selection-action-quote"
        onMouseDown={(event) => event.preventDefault()}
        onClick={handleQuote}
        className="inline-flex min-h-8 items-center gap-1.5 rounded-full px-2.5 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        <Quote className="size-3.5 text-text-muted" aria-hidden="true" />
        <span>{t("playground:selection.quote", "Quote")}</span>
      </button>
      <span className="h-4 w-px bg-border" aria-hidden="true" />
      <button
        type="button"
        data-testid="selection-action-save-note"
        onMouseDown={(event) => event.preventDefault()}
        onClick={handleSaveToNote}
        className="inline-flex min-h-8 items-center gap-1.5 rounded-full px-2.5 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        <StickyNote className="size-3.5 text-text-muted" aria-hidden="true" />
        <span>{t("playground:selection.saveToNote", "Save to Note")}</span>
      </button>
      <span className="h-4 w-px bg-border" aria-hidden="true" />
      <button
        type="button"
        data-testid="selection-action-side-chat"
        onMouseDown={(event) => event.preventDefault()}
        onClick={handleAskSideChat}
        className="inline-flex min-h-8 items-center gap-1.5 rounded-full px-2.5 text-xs font-medium text-primaryStrong hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        <MessageSquareQuote className="size-3.5" aria-hidden="true" />
        <span>{t("playground:selection.askSideChat", "Ask side-chat")}</span>
      </button>
      {onAnnotate ? (
        <>
          <span className="h-4 w-px bg-border" aria-hidden="true" />
          <button
            type="button"
            data-testid="selection-action-annotate"
            onMouseDown={(event) => event.preventDefault()}
            onClick={handleAnnotate}
            className="inline-flex min-h-8 items-center gap-1.5 rounded-full px-2.5 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <MessageSquarePlus className="size-3.5 text-text-muted" aria-hidden="true" />
            <span>{t("playground:selection.annotate", "Annotate")}</span>
          </button>
        </>
      ) : null}
    </div>
  )
}
