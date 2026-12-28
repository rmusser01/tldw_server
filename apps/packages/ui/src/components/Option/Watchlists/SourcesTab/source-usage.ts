import type { WatchlistJob, WatchlistSource } from "@/types/watchlists"

export interface SourceUsage {
  id: number
  name: string
}

type Monitor = Pick<WatchlistJob, "id" | "name" | "active" | "scope" | "watchlist_id">
type ScheduledMonitor = Monitor & { schedule_expr?: string | null }
type Feed = Pick<WatchlistSource, "id" | "group_ids" | "tags" | "watchlist_ids"> | number
const tagKey = (tag: string) => tag.trim().normalize("NFC").toLowerCase()

interface NormalizedFeed {
  id: number
  group_ids?: number[]
  watchlist_ids?: number[]
  tags: Set<string>
}

const normalizeFeed = (source: Feed): NormalizedFeed => {
  const feed =
    typeof source === "number"
      ? { id: source, tags: [], group_ids: [], watchlist_ids: undefined }
      : source
  return {
    id: feed.id,
    group_ids: feed.group_ids,
    watchlist_ids: feed.watchlist_ids,
    tags: new Set((feed.tags ?? []).map(tagKey))
  }
}

// The pipeline unions all watchlist feeds, explicit feeds, any selected group, and the intersection of all tags.
const matchesScope = (
  scope: WatchlistJob["scope"] | undefined,
  jobWatchlistId: WatchlistJob["watchlist_id"],
  feed: NormalizedFeed
): boolean =>
  Boolean(
    (scope?.all_watchlist_sources &&
      (jobWatchlistId == null ||
        !Array.isArray(feed.watchlist_ids) ||
        feed.watchlist_ids.includes(jobWatchlistId))) ||
    scope?.sources?.includes(feed.id) ||
    scope?.groups?.some((id) => feed.group_ids?.includes(id)) ||
    (scope?.tags?.length && scope.tags.every((tag) => feed.tags.has(tagKey(tag))))
  )

export const findActiveSourceUsage = (jobs: Monitor[], source: Feed): SourceUsage[] => {
  const feed = normalizeFeed(source)
  return jobs
    .filter(({ active, scope, watchlist_id }) => active && matchesScope(scope, watchlist_id, feed))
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
      ({ active, schedule_expr, scope, watchlist_id }) =>
        active && Boolean(schedule_expr?.trim()) && matchesScope(scope, watchlist_id, feed)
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
