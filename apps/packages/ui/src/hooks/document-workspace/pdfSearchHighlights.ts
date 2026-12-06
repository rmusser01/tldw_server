/** Paint the visible portions of indexed matches in one PDF.js text layer. */
export function highlightPdfPage(
  layer: Element,
  items: ReadonlyArray<{ str: string }>,
  positions: number[],
  queryLength: number,
  activeMatch: number,
  highlights: HTMLElement[]
): HTMLElement | undefined {
  // PDF.js wraps tagged content in extra spans and omits empty text items.
  const spans = layer.querySelectorAll<HTMLElement>("span:not(.markedContent)")
  let spanIndex = 0
  let pageOffset = 0
  let nextMatch = 0
  let activeElement: HTMLElement | undefined

  for (const { str } of items) {
    const start = pageOffset
    const end = start + str.length
    pageOffset = end + 1 // The search index inserts one space between items.
    if (!str) continue
    const span = spans[spanIndex++]
    if (!span || span.textContent !== str) continue

    while (
      nextMatch < positions.length &&
      positions[nextMatch] + queryLength <= start
    )
      nextMatch++
    let fragment: DocumentFragment | undefined
    let consumed = 0
    for (let i = nextMatch; i < positions.length && positions[i] < end; i++) {
      const from = Math.max(0, positions[i] - start)
      const to = Math.min(str.length, positions[i] + queryLength - start)
      let marker = span
      if (from > 0 || to < str.length) {
        fragment ??= document.createDocumentFragment()
        marker = document.createElement("mark")
        marker.style.color = "inherit" // The canvas paints the glyphs.
        marker.textContent = str.slice(from, to)
        fragment.append(str.slice(consumed, from), marker)
        consumed = to
      }
      marker.classList.add("pdf-search-match")
      if (i === activeMatch) {
        marker.classList.add("pdf-search-match-active")
        activeElement ??= marker
      }
      highlights.push(marker)
    }
    if (fragment) {
      fragment.append(str.slice(consumed))
      span.replaceChildren(fragment)
    }
  }
  return activeElement
}

export function clearPdfHighlights(highlights: HTMLElement[]) {
  const changedSpans = new Set<HTMLElement>()
  for (const element of highlights) {
    element.classList.remove("pdf-search-match", "pdf-search-match-active")
    if (element.tagName === "MARK" && element.parentElement) {
      changedSpans.add(element.parentElement)
      element.replaceWith(...element.childNodes)
    }
  }
  for (const span of changedSpans) span.normalize()
}
