import { useState, useEffect, useCallback } from "react"

export interface AnnotationRect {
  x: number
  y: number
  width: number
  height: number
}

export interface TextSelection {
  text: string
  rect: DOMRect
  page?: number
  /** Optional normalized (0..1) PDF page rectangles for visual highlights */
  rects?: AnnotationRect[]
  quotePrefix?: string
  quoteSuffix?: string
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0
  return Math.max(0, Math.min(1, value))
}

function mergeSameLineRects(rects: AnnotationRect[]): AnnotationRect[] {
  if (rects.length <= 1) return rects
  const sorted = [...rects].sort((a, b) =>
    Math.abs(a.y - b.y) <= 0.004 ? a.x - b.x : a.y - b.y
  )
  const merged: AnnotationRect[] = []
  for (const rect of sorted) {
    const prev = merged[merged.length - 1]
    if (
      prev &&
      Math.abs(prev.y - rect.y) <= 0.004 &&
      Math.abs(prev.height - rect.height) <= 0.008 &&
      rect.x <= prev.x + prev.width + 0.006
    ) {
      const x0 = Math.min(prev.x, rect.x)
      const y0 = Math.min(prev.y, rect.y)
      const x1 = Math.max(prev.x + prev.width, rect.x + rect.width)
      const y1 = Math.max(prev.y + prev.height, rect.y + rect.height)
      merged[merged.length - 1] = {
        x: Number(x0.toFixed(4)),
        y: Number(y0.toFixed(4)),
        width: Number((x1 - x0).toFixed(4)),
        height: Number((y1 - y0).toFixed(4))
      }
    } else {
      merged.push(rect)
    }
  }
  return merged
}

function resolvePdfReferenceBox(pageEl: Element | null): DOMRect | null {
  if (!pageEl) return null
  const canvasEl = pageEl.querySelector?.(".react-pdf__Page__canvas") ?? null
  if (canvasEl) {
    const canvasBox = canvasEl.getBoundingClientRect()
    if (canvasBox && canvasBox.width > 0 && canvasBox.height > 0) {
      return canvasBox
    }
  }
  const pageBox = pageEl.getBoundingClientRect()
  if (pageBox && pageBox.width > 0 && pageBox.height > 0) {
    return pageBox
  }
  return null
}

function captureNormalizedPageRects(
  range: Range,
  pageEl: Element | null
): AnnotationRect[] | undefined {
  const pageBox = resolvePdfReferenceBox(pageEl)
  if (!pageBox) return undefined
  const clientRects = typeof range.getClientRects === "function" ? Array.from(range.getClientRects()) : []
  const rawRects = clientRects.length > 0 ? clientRects : [range.getBoundingClientRect()]
  const normalized: AnnotationRect[] = []
  for (const r of rawRects) {
    if (!r || r.width <= 0.5 || r.height <= 0.5) continue
    const x0 = clamp01((r.left - pageBox.left) / pageBox.width)
    const y0 = clamp01((r.top - pageBox.top) / pageBox.height)
    const x1 = clamp01((r.right - pageBox.left) / pageBox.width)
    const y1 = clamp01((r.bottom - pageBox.top) / pageBox.height)
    const width = Number((x1 - x0).toFixed(4))
    const height = Number((y1 - y0).toFixed(4))
    if (width > 0.001 && height > 0.001) {
      normalized.push({
        x: Number(x0.toFixed(4)),
        y: Number(y0.toFixed(4)),
        width,
        height
      })
    }
    if (normalized.length >= 64) break
  }
  const merged = mergeSameLineRects(normalized)
  return merged.length > 0 ? merged : undefined
}

function captureQuoteContext(
  range: Range,
  pageEl: Element | null,
  selectedText: string
): { quotePrefix?: string; quoteSuffix?: string } {
  const fullText = pageEl?.textContent
  if (!fullText || !selectedText) return {}
  const idx = fullText.indexOf(selectedText)
  if (idx < 0) return {}
  const prefix = fullText.slice(Math.max(0, idx - 48), idx).trim()
  const suffix = fullText.slice(idx + selectedText.length, idx + selectedText.length + 48).trim()
  return {
    ...(prefix ? { quotePrefix: prefix } : {}),
    ...(suffix ? { quoteSuffix: suffix } : {})
  }
}

/** Keep the captured PDF passage when focus moves from the viewer to an action. */
export function useTextSelection(containerRef: React.RefObject<HTMLElement | null>) {
  const [selection, setSelection] = useState<TextSelection | null>(null)

  const clearSelection = useCallback(() => {
    setSelection(null)
    const native = window.getSelection()
    if (native?.anchorNode && containerRef.current?.contains(native.anchorNode)) {
      native.removeAllRanges()
    }
  }, [containerRef])

  useEffect(() => {
    let selectingWithMouse = false

    const readSelection = () => {
      const native = window.getSelection()
      const viewer = containerRef.current
      if (selectingWithMouse || !viewer || !native || native.isCollapsed || !native.rangeCount ||
          !viewer.contains(native.anchorNode) || !viewer.contains(native.focusNode)) return

      const range = native.getRangeAt(0)
      const start = range.startContainer
      const element = start instanceof Element ? start : start.parentElement
      if (element?.closest("[data-selection-popover]")) return

      const text = native.toString().trim()
      if (!text) return
      const pageEl = element?.closest("[data-page-number]") ?? null
      const page = Number(pageEl?.getAttribute("data-page-number"))
      const rects = captureNormalizedPageRects(range, pageEl)
      const context = captureQuoteContext(range, pageEl, text)
      setSelection({
        text,
        rect: range.getBoundingClientRect(),
        page: page > 0 ? page : undefined,
        ...(rects ? { rects } : {}),
        ...context
      })
    }

    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target
      selectingWithMouse = event.pointerType === "mouse" && target instanceof Element &&
        Boolean(containerRef.current?.contains(target)) && !target.closest("[data-selection-popover]")
    }
    const handlePointerUp = () => {
      if (!selectingWithMouse) return
      selectingWithMouse = false
      readSelection()
    }
    const handlePointerCancel = () => { selectingWithMouse = false }

    document.addEventListener("selectionchange", readSelection)
    document.addEventListener("pointerdown", handlePointerDown)
    document.addEventListener("pointerup", handlePointerUp)
    document.addEventListener("pointercancel", handlePointerCancel)

    return () => {
      document.removeEventListener("selectionchange", readSelection)
      document.removeEventListener("pointerdown", handlePointerDown)
      document.removeEventListener("pointerup", handlePointerUp)
      document.removeEventListener("pointercancel", handlePointerCancel)
    }
  }, [containerRef])

  return { selection, clearSelection }
}
