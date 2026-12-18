import { expect, it } from "vitest"
import { evaluatePreviewItems } from "../filter-preview"

const sample = [{ source_id: 1, source_type: "rss", title: "Science", decision: "ingest" }] as const
const include = { type: "keyword", action: "include", value: { keywords: ["news"] } } as const
const exclude = { type: "all", action: "exclude", value: {} } as const

it("distinguishes required, optional and unknown inherited inclusion", () => {
  expect(evaluatePreviewItems([...sample], [include], { requireInclude: true }).filtered).toBe(1)
  expect(evaluatePreviewItems([...sample], [include], { requireInclude: false }).ingestable).toBe(1)
  expect(evaluatePreviewItems([...sample], [include]).dependent).toBe(1)
  expect(evaluatePreviewItems([...sample], [], { requireInclude: true }).ingestable).toBe(1)
})

it("uses the first priority match before applying the inclusion policy", () => {
  const high = { ...include, priority: 1, value: { keywords: ["science"] } }
  expect(evaluatePreviewItems([...sample], [exclude, high], { requireInclude: true }).ingestable).toBe(1)
  expect(evaluatePreviewItems([...sample], [exclude, { ...high, priority: 0 }], { requireInclude: false }).filtered).toBe(1)
  const flag = { ...high, action: "flag" } as const
  expect(evaluatePreviewItems([...sample], [flag, include], { requireInclude: true }).filtered).toBe(1)
  expect(evaluatePreviewItems([...sample], [flag, include], { requireInclude: false }).items[0].preview_flagged).toBe(true)
})
