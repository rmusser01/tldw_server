import type { WatchlistJob, WatchlistSource } from "@/types/watchlists"

export interface SourceUsage {
  id: number
  name: string
}

type Monitor = Pick<WatchlistJob, "id" | "name" | "active" | "scope">
type Feed = Pick<WatchlistSource, "id" | "group_ids" | "tags"> | number
const tagKey = (tag: string) => tag.trim().normalize("NFC").toLowerCase()

// The pipeline unions explicit feeds, any selected group and the intersection of all tags.
export const findActiveSourceUsage = (jobs: Monitor[], source: Feed): SourceUsage[] => {
  const feed = typeof source === "number" ? { id: source, tags: [], group_ids: [] } : source
  const tags = new Set((feed.tags ?? []).map(tagKey))
  return jobs
    .filter(({ active, scope }) => active && (
      scope?.sources?.includes(feed.id) ||
      scope?.groups?.some(id => feed.group_ids?.includes(id)) ||
      (scope?.tags?.length && scope.tags.every(tag => tags.has(tagKey(tag))))
    ))
    .map(({ id, name }) => ({ id, name }))
}

export const mapActiveSourceUsage = (jobs: Monitor[], feeds: Feed[]): Map<number, SourceUsage[]> =>
  new Map(feeds.map(feed => [
    typeof feed === "number" ? feed : feed.id,
    findActiveSourceUsage(jobs, feed)
  ]))
