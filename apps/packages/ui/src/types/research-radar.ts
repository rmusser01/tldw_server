export type RadarProvider = "openalex" | "arxiv"

export interface RadarQuery {
  text: string
  providers: RadarProvider[]
  cites?: string
  orcid?: string
  issn?: string
  category?: string
}

export interface RadarTarget {
  provider: string
  model: string
}

export interface RadarSettings extends RadarTarget {
  cards_per_day: number
  citations_enabled?: boolean
  ranking_enabled?: boolean
  trends_enabled?: boolean
  exploration_enabled?: boolean
  inspection_enabled?: boolean
  external_passages_enabled?: boolean
}

export interface RadarSearch {
  query: RadarQuery
  limits: { initial_days: number; works_per_run: number; cards_per_day: number }
  schedule: { timezone: string; local_time: string }
}

export interface RadarSpec extends RadarSearch {
  citation?: RadarSelection & { openalex_id: string; direction: "citers"; depth: 1 }
  watchlist_id: number
  confirmed_ids: string[]
  analysis_enabled: boolean
  analysis_target?: RadarTarget
  delivery?: { max_items: number; email: boolean; audio: boolean; chatbook: boolean }
}

export interface RadarSample {
  status: string
  truncated: boolean
  identities: Record<string, string>
  identity_token?: string
  results: { title: string; abstract?: string | null; aliases: Record<string, string> }[]
}

export interface RadarPreview {
  query: RadarQuery
  providers: Partial<Record<RadarProvider, RadarSample>>
  next_run_at: string | null
}

export interface RadarCoverage {
  status: string
  start?: string
  end?: string
  count: number
  new_count: number
  skipped?: number
  retry_at?: string
  baseline?: boolean
}

export interface RadarCheck {
  status: string
  run_id: number
  revision: number
  new_count: number
  complete_empty: boolean
  providers: Partial<Record<RadarProvider, RadarCoverage>>
}

export interface RadarMonitor {
  id: string
  watchlist_id: number
  watchlist_name?: string
  job_id: number
  revision: number
  status: "active" | "pending" | "paused" | "deleted"
  spec: RadarSpec
  next_run_at: string | null
  health: {
    last_check?: RadarCheck
    last_success?: string
    overdue?: { slot: string; since: string }
    missed?: { slot: string; reason: string }
  }
}

export interface RadarMonitors {
  items: RadarMonitor[]
  settings: RadarSettings
}

export interface RadarSelection {
  match_id: string
  observation_id: string
}

export interface RadarOutcome extends RadarSelection {
  status: "existing" | "added" | "processing" | "metadata_only" | "restricted" | "failed"
  media_id?: number | null
  source_id?: string | null
  observation_href?: string | null
  reason?: string | null
}
