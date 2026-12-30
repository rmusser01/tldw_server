// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from "vitest"
import DOMPurify from "dompurify"
import {
  clearSanitizedArticleHtmlCache,
  sanitizeWatchlistArticleHtml
} from "../article-html-sanitize"

describe("sanitizeWatchlistArticleHtml", () => {
  beforeEach(() => {
    clearSanitizedArticleHtmlCache()
  })

  it("memoizes repeated sanitization calls for the same article", () => {
    const spy = vi.spyOn(DOMPurify, "sanitize")
    const raw = '<p>Hello</p><img src="https://example.com/a.jpg">'

    const first = sanitizeWatchlistArticleHtml(raw, "Article image", 42)
    const second = sanitizeWatchlistArticleHtml(raw, "Article image", 42)

    expect(first).toBe(second)
    expect(spy).toHaveBeenCalledTimes(1)
    spy.mockRestore()
  })

  it("injects lazy loading, async decoding, and localized fallback alt without overriding existing alt", () => {
    const raw =
      '<p>Lead</p><img src="https://example.com/a.jpg"><img src="https://example.com/b.jpg" alt="Custom chart"><script>alert(1)</script>'

    const result = sanitizeWatchlistArticleHtml(raw, "Fallback title", 7)

    expect(result).not.toContain("<script")
    expect(result).toContain('loading="lazy"')
    expect(result).toContain('decoding="async"')
    expect(result).toContain('alt="Fallback title"')
    expect(result).toContain('alt="Custom chart"')
  })
})
