import type { ReaderAction } from "./watchlists"

export type ReaderContext = { kind: "source" } | { kind: "all" } |
  { kind: "folder"; uid: string; returnTo: "source" | "all" }

export type RuleField = "title" | "summary" | "content" | "url" | "tags" | "source_uid" |
  "published_at" | "author" | "language" | "categories"
export type RuleOperator = "contains" | "equals" | "phrase" | "prefix" | "suffix" |
  "regex" | "before" | "after" | "on_or_before" | "on_or_after"
export type Rule =
  | { type: "predicate"; field: RuleField; operator: RuleOperator; value: string }
  | { type: "semantic"; topic: string; threshold: number }
  | { type: "group"; operator: "and" | "or" | "not"; children: Rule[] }

export type ExceptionKind = "include_entry" | "exclude_entry" | "exclude_source"

export interface ExceptionChange {
  target_uid: string
  expected_revision: number
  kind: ExceptionKind | null
}

export interface FolderException {
  target_uid: string
  kind: ExceptionKind
  source_uid: string
  source_name: string | null
  title: string | null
  dormant_reason: "unavailable" | "outside_history" | "source_excluded" | null
}

export interface ExceptionPage {
  revision: number
  scope_version: number
  items: FolderException[]
  next_cursor: string | null
}

export type RuleReason = {
  path: number[]
  threshold: number | null
  score: number | null
  truth: boolean | null
  issue: "missing" | "unavailable" | "timeout" | null
} & (
  | { field: RuleField; operator: RuleOperator }
  | { field: "semantic"; operator: "similarity" }
  | { field: "exception"; operator: ExceptionKind }
)

export interface FolderCapabilities {
  enabled: boolean
  reader_ready: boolean
  unavailable_fields: RuleField[]
  filing: boolean
  independent: boolean
  semantic: boolean
}

export type Selector = { id: number; uid: string; name: string }
export type FolderSelectors = Record<"watchlists" | "groups" | "sources", Selector[]>
export type FolderScope = { mode: "all" } | {
  mode: "selected"
  watchlist_uids?: string[]
  group_uids?: string[]
  source_uids?: string[]
}
export type FolderHistory = { mode: "all" | "future" } | { mode: "range"; start: string; end: string }

export interface FolderDraft {
  uid?: string
  name: string
  scope: FolderScope
  rule: Rule
  history?: FolderHistory
  grouping?: "exact" | "separate" | "similar"
  similarity_threshold?: number | null
  file_on_match?: boolean
  independent?: boolean
}

export type EmbeddingField = "title" | "summary" | "content"
export type GrantPurpose = "preview" | "ongoing"

export interface FolderProvider {
  id: string
  provider: string
  model: string
  endpoint: string | null
  local: boolean
  max_characters: number
}

export interface GrantRequest {
  purpose: GrantPurpose
  provider_id: string
  draft: FolderDraft
  expected_revision?: number
  fields: EmbeddingField[]
  allow_future: boolean
  approved: true
}

export interface Grant {
  uid: string
  purpose: GrantPurpose
  provider: FolderProvider
  folder_uid: string | null
  fields: EmbeddingField[]
  allow_future: boolean
  expires_at: string | null
}

export type FolderPause = "none" | "filing" | "processing"

export interface FilingAttribution {
  folder_uid: string
  folder_name: string
  batch_uid: string
}

export interface FilingBatch {
  uid: string
  folder_uid: string
  revision: number
  created_at: string
  source_count: number
  article_count: number
  target_count: number
  skipped_count: number
  pending_count: number
  entry_uids: string[]
  article_uids: string[]
  eligible: string[]
  pending: string[]
  skipped: Record<string, string>
  affected: {
    uid: string
    kind: "source" | "article" | "unavailable"
    title: string | null
    source_name: string | null
  }[]
  undone: boolean
  next_offset: number | null
}

export interface FolderHealth {
  state: string
  complete: boolean
  processed: number
  total: number
  last_success_at: string | null
  reason_code: string | null
  retryable: boolean
}

export interface FolderSummary extends FolderDraft {
  uid: string
  grant_uid: string | null
  grant: Grant | null
  unread_articles: number
  grouping_incomplete: boolean
  manual_exact_groups: number
  pause: FolderPause
  pending_historical_confirmation: boolean
  owner: string
  revision: number
  rule_revision: number
  active_revision: number | null
  cutoff_seq: number
  filing_from_seq: number | null
  scope_version: number
  unread: number
  health: FolderHealth
  operation_uid: string | null
}

/** A write returns the owner's saved definition together with current health. */
export type Folder = FolderSummary

export interface ArticleSummary {
  uid: string
  source_uid: string
  source_name: string
  title: string | null
  url: string | null
  summary: string | null
  published_at: string | null
  arrival_seq: number
  is_read: boolean
  source_read: boolean
  automatic_filings: FilingAttribution[]
  shared_read: boolean
  local_read: boolean | null
  reviewed: boolean
  read_version: number
  review_version: number
  period: number
  reasons: RuleReason[]
  stale: boolean
}

export interface ArticleGroup {
  uid: string
  entry_uids: string[]
  unread: boolean
  version: string
  representative: ArticleSummary
  copies: ArticleSummary[]
  reasons: RuleReason[]
  copy_count: number
  next_cursor: string | null
}

export interface ArticleCluster {
  uid: string
  representative: ArticleGroup
  groups: ArticleGroup[]
  unread_articles: number
}

export interface FolderPage {
  clusters: ArticleCluster[]
  unread_articles: number
  grouping_incomplete: boolean
  manual_exact_groups: number
  groups: ArticleGroup[]
  next_cursor: string | null
  page_token: string
  unread: number
  revision: number
  scope_version: number
  health: FolderHealth
}

export interface ScanPage {
  scan_uid: string
  snapshot_uid: string
  cutoff_seq: number
  next_cursor: string | null
  state: string
  reason_code: "folder_provider_unavailable" | "evaluation_pending" | null
  processed: number
  total: number
  matched: number
  group_count: number
  unread_groups: number
  cluster_count: number
  unread_clusters: number
  grouping_incomplete: boolean
  manual_exact_groups: number
  pending: number
  added: number
  removed: number
  unchanged: number
  complete: boolean
  estimated: boolean
  warning: boolean
  protected_sources: number
  protected_articles: number
  unread_sources: number
  unread_articles: number
  unresolved_articles: number
  expires_at: string
  results: Array<{
    entry_uid: string
    source_uid: string
    period: number
    arrival_seq: number
    read_version: number
    is_history: boolean
    stale: boolean
    truth: boolean | null
    reasons: RuleReason[]
    pending: string[]
  }>
}

export interface Preview {
  sample: ScanPage
  articles: ArticleSummary[]
  operation_uid: string | null
  complete: boolean
}

export interface FolderOperation {
  operation_uid: string
  folder_uid: string | null
  mode: string
  state: string
  processed: number
  total: number
  reason_code: string | null
  updated_at: string
  preview: ScanPage | null
}

export type FolderTarget =
  | { selection: "page"; page_token: string }
  | { selection: "filtered"; unread_only: boolean }
  | { selection: "folder" }
  | { selection: "group"; group_uid: string; group_version: string }

export type FolderSelection = { origin: "folder"; folder_uid: string; revision: number } & (
  | { action: ReaderAction; selection: "entry"; ids: string[] }
  | ({ action: "read" | "unread" } & FolderTarget)
)
