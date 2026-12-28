import type { WatchlistJob, WatchlistSource } from "@/types/watchlists"

export interface SourceUsage {
  id: number
  name: string
}

type Monitor = Pick<WatchlistJob, "id" | "name" | "active" | "scope">
type ScheduledMonitor = Monitor & { schedule_expr?: string | null }
type Feed = Pick<WatchlistSource, "id" | "group_ids" | "tags"> | number
const tagKey = (tag: string) => tag.trim().normalize("NFC").toLowerCase()

const normalizeFeed = (source: Feed): { id: number; group_ids?: number[]; tags: Set<string> } => {
  const feed = typeof source === "number" ? { id: source, tags: [], group_ids: [] } : source
  return {
    id: feed.id,
    group_ids: feed.group_ids,
    tags: new Set((feed.tags ?? []).map(tagKey))
  }
}

// The pipeline unions all watchlist feeds, explicit feeds, any selected group, and the intersection of all tags.
const matchesScope = (
  scope: WatchlistJob["scope"] | undefined,
  feed: { id: number; group_ids?: number[]; tags: Set<string> }
): boolean =>
  Boolean(
    scope?.all_watchlist_sources ||
    scope?.sources?.includes(feed.id) ||
    scope?.groups?.some((id) => feed.group_ids?.includes(id)) ||
    (scope?.tags?.length && scope.tags.every((tag) => feed.tags.has(tagKey(tag))))
  )

export const findActiveSourceUsage = (jobs: Monitor[], source: Feed): SourceUsage[] => {
  const feed = normalizeFeed(source)
  return jobs
    .filter(({ active, scope }) => active && matchesScope(scope, feed))
    .map(({ id, name }) => ({ id, name }))
}

export const mapActiveSourceUsage = (jobs: Monitor[], feeds: Feed[]): Map<number, SourceUsage[]> =>
  new Map(feeds.map((feed) => [
    typeof feed === "number" ? feed : feed.id,
    findActiveSourceUsage(jobs, feed)
  ]))

export const findScheduledSourceUsage = (
  jobs: ScheduledMonitor[],
  source: Feed
): SourceUsage[] => {
  const feed = normalizeFeed(source)
  return jobs
    .filter(
      ({ active, schedule_expr, scope }) =>
        active && Boolean(schedule_expr?.trim()) && matchesScope(scope, feed)
    )
    .map(({ id, name }) => ({ id, name }))
}

export const mapScheduledSourceUsage = (
  jobs: ScheduledMonitor[],
  feeds: Feed[]
): Map<number, SourceUsage[]> =>
  new Map(feeds.map((feed) => [
    typeof feed === "number" ? feed : feed.id,
    findScheduledSourceUsage(jobs, feed)
  ]))
