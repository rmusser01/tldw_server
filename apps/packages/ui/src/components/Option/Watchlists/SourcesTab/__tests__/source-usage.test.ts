import { describe, expect, it } from "vitest"
import {
  findActiveSourceUsage,
  findScheduledSourceUsage,
  mapActiveSourceUsage,
  mapScheduledSourceUsage
} from "../source-usage"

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

describe("all_watchlist_sources and scheduled source usage", () => {
  it("includes active monitors scoped to all_watchlist_sources", () => {
    const jobs = [
      { id: 1, name: "All Feeds", active: true, scope: { all_watchlist_sources: true } },
      { id: 2, name: "Paused All Feeds", active: false, scope: { all_watchlist_sources: true } },
      { id: 3, name: "Empty Scope", active: true, scope: {} }
    ]

    expect(findActiveSourceUsage(jobs, { id: 99, group_ids: [], tags: [] })).toEqual([
      { id: 1, name: "All Feeds" }
    ])
    expect(findActiveSourceUsage(jobs, 99)).toEqual([{ id: 1, name: "All Feeds" }])
  })

  it("matches only active monitors with a non-empty schedule across all scope types", () => {
    const jobs = [
      {
        id: 1,
        name: "Scheduled All",
        active: true,
        schedule_expr: "0 8 * * *",
        scope: { all_watchlist_sources: true }
      },
      {
        id: 2,
        name: "Scheduled Source",
        active: true,
        schedule_expr: "*/30 * * * *",
        scope: { sources: [10] }
      },
      {
        id: 3,
        name: "Scheduled Group",
        active: true,
        schedule_expr: "0 9 * * 1-5",
        scope: { groups: [5] }
      },
      {
        id: 4,
        name: "Scheduled Tag",
        active: true,
        schedule_expr: "0 12 * * *",
        scope: { tags: ["news", "AI"] }
      },
      {
        id: 5,
        name: "Manual Only",
        active: true,
        schedule_expr: null,
        scope: { all_watchlist_sources: true }
      },
      {
        id: 6,
        name: "Whitespace Schedule",
        active: true,
        schedule_expr: "   ",
        scope: { sources: [10] }
      },
      {
        id: 7,
        name: "Inactive Scheduled",
        active: false,
        schedule_expr: "0 8 * * *",
        scope: { all_watchlist_sources: true }
      }
    ]

    const feed = { id: 10, group_ids: [5], tags: ["ai", "news"] }
    expect(findScheduledSourceUsage(jobs, feed)).toEqual([
      { id: 1, name: "Scheduled All" },
      { id: 2, name: "Scheduled Source" },
      { id: 3, name: "Scheduled Group" },
      { id: 4, name: "Scheduled Tag" }
    ])

    const usageMap = mapScheduledSourceUsage(jobs, [feed, 99])
    expect(usageMap.get(10)).toEqual([
      { id: 1, name: "Scheduled All" },
      { id: 2, name: "Scheduled Source" },
      { id: 3, name: "Scheduled Group" },
      { id: 4, name: "Scheduled Tag" }
    ])
    expect(usageMap.get(99)).toEqual([{ id: 1, name: "Scheduled All" }])
  })

  it("scopes all_watchlist_sources matching to feeds belonging to the job's watchlist", () => {
    const jobs = [
      {
        id: 1,
        name: "Watchlist 1 All Feeds",
        active: true,
        watchlist_id: 1,
        schedule_expr: "0 8 * * *",
        scope: { all_watchlist_sources: true }
      }
    ]
    const matchingFeed = { id: 10, group_ids: [], tags: [], watchlist_ids: [1, 2] }
    const otherWatchlistFeed = { id: 11, group_ids: [], tags: [], watchlist_ids: [2] }
    const unscopedFeed = { id: 12, group_ids: [], tags: [] }

    expect(findActiveSourceUsage(jobs, matchingFeed)).toEqual([
      { id: 1, name: "Watchlist 1 All Feeds" }
    ])
    expect(findActiveSourceUsage(jobs, otherWatchlistFeed)).toEqual([])
    expect(findActiveSourceUsage(jobs, unscopedFeed)).toEqual([
      { id: 1, name: "Watchlist 1 All Feeds" }
    ])

    expect(findScheduledSourceUsage(jobs, matchingFeed)).toEqual([
      { id: 1, name: "Watchlist 1 All Feeds" }
    ])
    expect(findScheduledSourceUsage(jobs, otherWatchlistFeed)).toEqual([])
    expect(findScheduledSourceUsage(jobs, unscopedFeed)).toEqual([
      { id: 1, name: "Watchlist 1 All Feeds" }
    ])
  })
})
