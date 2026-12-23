import type { ReactNode } from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { Chunk, ChunkMetadata } from "@/services/chunking"
import { ChunkInlineView } from "../ChunkInlineView"

vi.mock("@/hooks/useDarkmode", () => ({ useDarkMode: () => ({ mode: "light" }) }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, values: Record<string, number> = {}) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_, key: string) => String(values[key]))
  })
}))
vi.mock("antd", async (importOriginal) => ({
  ...(await importOriginal<typeof import("antd")>()),
  // Expose each tooltip next to its trigger so the ordered memberships are observable.
  Tooltip: ({ children, title }: { children: ReactNode; title: ReactNode }) => (
    <span>
      <span hidden>{title}</span>
      {children}
    </span>
  )
}))

const spans = (container: HTMLElement) =>
  Array.from(container.querySelectorAll<HTMLElement>(".whitespace-pre-wrap > span"))

const trigger = (span: HTMLElement) => (span.lastElementChild as HTMLElement | null) ?? span

const chunk = (metadata: ChunkMetadata, text = "two words"): Chunk => ({ metadata, text })

describe("inline chunk preview", () => {
  it.each([32, 64, 128, 256])(
    "reads one pair of offsets for each of %i adjacent chunks",
    (size) => {
      const reads = { start: 0, end: 0 }
      const chunks = Array.from({ length: size }, (_, index) =>
        chunk({
          get start_char() {
            reads.start++
            return index
          },
          get end_char() {
            reads.end++
            return index + 1
          }
        })
      )
      const originalText = "a".repeat(size)
      const { container, rerender } = render(
        <ChunkInlineView originalText={originalText} chunks={chunks} highlightedIndex={null} />
      )

      expect(spans(container).map((span) => trigger(span).textContent)).toEqual(
        Array(size).fill("a")
      )
      expect(reads).toEqual({ start: size, end: size })

      rerender(<ChunkInlineView originalText={originalText} chunks={chunks} highlightedIndex={1} />)
      expect(reads).toEqual({ start: size, end: size })
    }
  )

  it("reads each chunk's text once for overlapping tooltip word counts", () => {
    const size = 32
    const width = 4
    let textReads = 0
    const chunks = Array.from({ length: size }, (_, index) => ({
      metadata: { start: index, end: index + width },
      get text() {
        textReads++
        return "two words"
      }
    }))
    const originalText = "x".repeat(size + width - 1)
    const { container, rerender } = render(
      <ChunkInlineView originalText={originalText} chunks={chunks} highlightedIndex={null} />
    )
    const tooltipLabels = spans(container).map(
      (span) => span.querySelector("[hidden]")?.textContent ?? ""
    )
    expect(tooltipLabels.join("").match(/2 words/g)).toHaveLength(size * width)
    expect(textReads).toBe(size)
    rerender(<ChunkInlineView originalText={originalText} chunks={chunks} highlightedIndex={1} />)
    expect(textReads).toBe(size)
  })

  it("matches a direct membership check for gaps, ties, empty ranges and crossing overlaps", () => {
    const text = "abcdefghijklmn"
    const ranges = [
      [5, 9],
      [2, 8],
      [4, 8],
      [4, 8],
      [11, 11],
      [8, 9],
      [9, 11],
      [0, 1]
    ]
    const chunks = ranges.map(([start, end]) => chunk({ start_char: start, end_char: end }))
    const select = vi.fn()
    const { container, rerender } = render(
      <ChunkInlineView
        originalText={text}
        chunks={chunks}
        highlightedIndex={null}
        onChunkClick={select}
      />
    )
    const boundaries = [...new Set([0, text.length, ...ranges.flat()])].sort((a, b) => a - b)
    const displayed = spans(container)
    expect(displayed).toHaveLength(boundaries.length - 1)

    for (const [index, span] of displayed.entries()) {
      const start = boundaries[index]
      const end = boundaries[index + 1]
      const owners = ranges.flatMap(([from, to], i) => (from <= start && end <= to ? [i] : []))
      const tooltip = span.querySelector("[hidden]")?.textContent ?? ""
      const labels = Array.from(tooltip.matchAll(/Chunk (\d+):/g), (match) => Number(match[1]) - 1)
      expect(trigger(span).textContent).toBe(text.slice(start, end))
      expect(labels).toEqual(owners)
      select.mockClear()
      fireEvent.click(trigger(span))
      expect(select.mock.calls).toEqual(owners.length ? [[owners[0]]] : [])
    }

    const overlap = screen.getByText("fgh")
    expect(overlap).toHaveStyle({ opacity: "0.8" })
    rerender(
      <ChunkInlineView
        originalText={text}
        chunks={chunks}
        highlightedIndex={3}
        onChunkClick={select}
      />
    )
    expect(overlap).toHaveStyle({ opacity: "1" })
    rerender(
      <ChunkInlineView
        originalText={text}
        chunks={chunks}
        highlightedIndex={7}
        onChunkClick={select}
      />
    )
    expect(overlap).toHaveStyle({ opacity: "0.8" })
  })

  it("uses legacy offsets and word counts and preserves fractional boundaries", () => {
    const chunks = [
      chunk({ start_char: 0, end_char: 2, start_index: 9, end_index: 9, word_count: 7 }),
      chunk({ start_index: 2, end_index: 3 }),
      chunk({ start: 3, end: 4 }),
      chunk({ offset_start: 4, offset_end: 5.5 }),
      chunk({ start: 5.5, end: 5.75 }),
      chunk({ start: 5.75, end: 6 })
    ]
    const { container } = render(
      <ChunkInlineView originalText="😀ABCD" chunks={chunks} highlightedIndex={null} />
    )
    expect(spans(container).map((span) => trigger(span).textContent)).toEqual([
      "😀",
      "A",
      "B",
      "C",
      "",
      "D"
    ])
    expect(screen.getByText("Chunk 1: 7 words")).toBeInTheDocument()
    expect(screen.getByText("Chunk 2: 2 words")).toBeInTheDocument()
  })

  it.each([
    {},
    { start: -1, end: 2 },
    { start: 4, end: 3 },
    { start: 1, end: 7 },
    { start: Number.NaN, end: 2 },
    { start: 1, end: Infinity },
    { start_char: "invalid", start_index: 1, end_index: 3 }
  ])("shows the existing fallback when any chunk has invalid offsets: %o", (invalid) => {
    const chunks = [chunk({ start: 0, end: 2 }), chunk(invalid as ChunkMetadata)]
    const { container, rerender } = render(
      <ChunkInlineView originalText="abcdef" chunks={chunks} highlightedIndex={null} />
    )
    const notice = screen.getByRole("status")
    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveTextContent(/inline view requires character offsets/i)
    expect(spans(container)).toHaveLength(0)
    rerender(<ChunkInlineView originalText="abcdef" chunks={[chunks[0]]} highlightedIndex={null} />)
    expect(spans(container).map((span) => trigger(span).textContent)).toEqual(["ab", "cdef"])
  })

  it("preserves gaps split by zero-width ranges and hides empty results", () => {
    const chunks = [chunk({ start: 3, end: 3 })]
    const { container, rerender } = render(
      <ChunkInlineView originalText="abcde" chunks={chunks} highlightedIndex={null} />
    )
    expect(spans(container).map((span) => trigger(span).textContent)).toEqual(["abc", "de"])
    expect(container.querySelector("[hidden]")).toBeNull()
    rerender(<ChunkInlineView originalText="ab" chunks={chunks} highlightedIndex={null} />)
    expect(screen.getByText(/inline view requires character offsets/i)).toBeInTheDocument()
    rerender(<ChunkInlineView originalText="" chunks={chunks} highlightedIndex={null} />)
    expect(container).toBeEmptyDOMElement()
    rerender(<ChunkInlineView originalText="abc" chunks={[]} highlightedIndex={null} />)
    expect(container).toBeEmptyDOMElement()
  })
})
