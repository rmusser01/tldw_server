import { describe, expect, it } from "vitest"
import { findActiveSourceUsage, mapActiveSourceUsage } from "../source-usage"

describe("source usage dependency checks", () => {
  it("returns active monitors that directly reference a feed", () => {
    const usage = findActiveSourceUsage(
      [
        {
          id: 1,
          name: "Daily Monitor",
          active: true,
          scope: { sources: [11, 22] }
        },
        {
          id: 2,
          name: "Inactive Monitor",
          active: false,
          scope: { sources: [11] }
        }
      ] as any,
      11
    )

    expect(usage).toEqual([{ id: 1, name: "Daily Monitor" }])
  })

  it("maps usage for multiple feeds in a single pass", () => {
    const usageMap = mapActiveSourceUsage(
      [
        {
          id: 10,
          name: "Morning Brief",
          active: true,
          scope: { sources: [1, 2] }
        },
        {
          id: 11,
          name: "Evening Brief",
          active: true,
          scope: { sources: [2] }
        }
      ] as any,
      [1, 2, 3]
    )

    expect(usageMap.get(1)).toEqual([{ id: 10, name: "Morning Brief" }])
    expect(usageMap.get(2)).toEqual([
      { id: 10, name: "Morning Brief" },
      { id: 11, name: "Evening Brief" }
    ])
    expect(usageMap.get(3)).toEqual([])
  })
})

it("counts any matching group or all requested tags and deduplicates overlapping scopes", () => {
  const jobs = [
    { id: 7, active: true, name: "Group", scope: { groups: [2, 5], sources: [3] } },
    { id: 8, active: true, name: "Tags", scope: { tags: ["news", "AI"] } }
  ]
  const feeds = [{ id: 3, group_ids: [5], tags: ["news"] }, { id: 4, group_ids: [2], tags: ["ai", "news"] }]
  const result = mapActiveSourceUsage(jobs, feeds)
  expect(result.get(3)).toEqual([{ id: 7, name: "Group" }])
  expect(result.get(4)).toEqual([{ id: 7, name: "Group" }, { id: 8, name: "Tags" }])
  expect(findActiveSourceUsage(jobs, feeds[1])).toEqual(result.get(4))
})
