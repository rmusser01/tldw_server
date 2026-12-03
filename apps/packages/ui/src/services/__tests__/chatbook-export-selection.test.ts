import { beforeEach, expect, it, vi } from "vitest"
import { collectExportIds } from "../chatbook-export-selection"

const list = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", () => ({ bgRequest: list }))
const incomplete = "The export list is incomplete."

beforeEach(() => list.mockReset())

it("follows a server-provided offset when a short page still has more documents", async () => {
  list
    .mockResolvedValueOnce({
      documents: [{ id: 1 }],
      pagination: { has_more: true, next_offset: 7 }
    })
    .mockResolvedValueOnce({
      documents: [{ id: 2 }],
      pagination: { has_more: false }
    })
  await expect(collectExportIds("generated_document", incomplete)).resolves.toEqual(["1", "2"])
  expect(list).toHaveBeenNthCalledWith(2, {
    path: "/api/v1/chat/documents?limit=200&offset=7",
    method: "GET"
  })
})

it("stops when an unpaged response repeats a full page of already seen characters", async () => {
  list.mockResolvedValue(Array.from({ length: 200 }, (_, id) => ({ id })))
  await expect(collectExportIds("character", incomplete)).rejects.toThrow(incomplete)
  expect(list).toHaveBeenCalledTimes(2)
})

it.each([
  { skipped_count: 1, items: [{ id: 1 }] },
  { items: [{ id: 1 }, {}] },
  { items: [{ id: 1 }], pagination: { total: 2, has_more: false } },
  {}
])("blocks an archive when the media response cannot account for every ID", async (response) => {
  list.mockResolvedValue(response)
  await expect(collectExportIds("media", incomplete)).rejects.toThrow(incomplete)
  expect(list).toHaveBeenCalledOnce()
})
