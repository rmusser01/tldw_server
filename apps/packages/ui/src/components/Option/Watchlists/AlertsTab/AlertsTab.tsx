import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Checkbox,
  Empty,
  Input,
  Modal,
  Pagination,
  Segmented,
  Select,
  Skeleton,
  Switch,
  Tooltip,
  message
} from "antd"
import {
  Bell,
  BellRing,
  CheckCircle2,
  Edit2,
  ExternalLink,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
  XCircle
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import {
  createWatchlistContentAlertRule,
  deleteWatchlistContentAlertRule,
  fetchClaimClusters,
  fetchJobClaimClusters,
  fetchWatchlistContentAlertRules,
  fetchWatchlistContentAlerts,
  fetchWatchlistJobs,
  fetchWatchlistSources,
  subscribeJobToCluster,
  unsubscribeJobFromCluster,
  updateWatchlistContentAlert,
  updateWatchlistContentAlertRule
} from "@/services/watchlists"
import { useWatchlistsCatalog, WatchlistsCatalogPagination } from "../shared/WatchlistsCatalog"
import { useWatchlistDraftGuard } from "../shared/useWatchlistDraftGuard"
import { EvaluationHistory, ExpiryInput, NotificationOutcome, RuleExpiry, storedExpiry } from "./AlertLifecycle"
import { RuleAssistant } from "./RuleAssistant"
import { useWatchlistDraft } from "../shared/useWatchlistDraft"
import { RuleTrial } from "./RuleTrial"
import { Alert, Badge, type BadgeVariant } from "@/components/ui/primitives"
import { useInvalidateWatchlists, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useDebounce } from "@/hooks/useDebounce"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { useWatchlistsStore } from "@/store/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import type {
  ClaimCluster,
  WatchlistClusterSubscription,
  WatchlistContentAlert,
  WatchlistContentAlertMatchMode,
  WatchlistContentAlertRule,
  WatchlistContentAlertRuleCreate,
  WatchlistContentAlertRuleKind,
  WatchlistContentAlertSeverity,
  WatchlistContentAlertStatus,
  WatchlistJob
} from "@/types/watchlists"

type AlertStatusFilter = WatchlistContentAlertStatus | "all"
type SeverityFilter = WatchlistContentAlertSeverity | "all"
type RuleKindFilter = WatchlistContentAlertRuleKind | "all"
type RuleEnabledFilter = "all" | "enabled" | "disabled"
type AlertsSubView = "inbox" | "rules" | "topics"

const ALERTS_PAGE_SIZE = 50
const ALERTS_FILTER_DEBOUNCE_MS = 300
const EMPTY_RULES: WatchlistContentAlertRule[] = []
const EMPTY_ALERTS: WatchlistContentAlert[] = []
const EMPTY_JOBS: WatchlistJob[] = []
const EMPTY_CLUSTERS: ClaimCluster[] = []
const EMPTY_SUBSCRIPTIONS: WatchlistClusterSubscription[] = []

interface RuleFormState {
  id: number | null
  name: string
  rule_kind: WatchlistContentAlertRuleKind
  match_mode: WatchlistContentAlertMatchMode
  pattern: string
  severity: WatchlistContentAlertSeverity
  sourceTags: string[]
  constraints?: WatchlistContentAlertRule["source_constraints"]
  metadata?: WatchlistContentAlertRule["metadata"]
  snoozeUntil?: string | null
  expiresUtc?: string
}

const DEFAULT_RULE_FORM: RuleFormState = {
  id: null,
  name: "",
  rule_kind: "keyword",
  match_mode: "contains",
  pattern: "",
  severity: "medium",
  sourceTags: []
}

const RULE_KIND_VALUES: WatchlistContentAlertRuleKind[] = [
  "keyword",
  "descriptor",
  "classification",
  "entity",
  "ioc",
  "cve",
  "regex"
]

const MATCH_MODE_VALUES: WatchlistContentAlertMatchMode[] = ["contains", "exact", "regex"]

const SEVERITY_VALUES: WatchlistContentAlertSeverity[] = [
  "info",
  "low",
  "medium",
  "high",
  "critical"
]

const STATUS_VALUES: AlertStatusFilter[] = ["unread", "read", "dismissed", "all"]

const normalizeSourceTags = (value: unknown): string[] => {
  if (Array.isArray(value)) {
    return Array.from(
      new Set(
        value
          .flatMap((entry) => String(entry).split(","))
          .map((entry) => entry.trim())
          .filter(Boolean)
      )
    )
  }
  if (typeof value === "string") {
    return Array.from(
      new Set(
        value
          .split(",")
          .map((entry) => entry.trim())
          .filter(Boolean)
      )
    )
  }
  return []
}

const getScope = (form: RuleFormState) => {
  if (JSON.stringify(form.sourceTags) === JSON.stringify(normalizeSourceTags(form.constraints?.source_tags))) return form.constraints
  const scope = { ...form.constraints }
  const tags = form.sourceTags
  if (tags.length) scope.source_tags = tags
  else delete scope.source_tags
  return Object.keys(scope).length ? scope : null
}

const draftRule = (form: RuleFormState): WatchlistContentAlertRuleCreate => ({
  name: form.name.trim(),
  pattern: form.pattern.trim(),
  rule_kind: form.rule_kind,
  match_mode: form.rule_kind === "regex" ? "regex" : form.match_mode,
  severity: form.severity,
  source_constraints: getScope(form)
})

const FixedScope = ({ scope }: { scope: RuleFormState["constraints"] }) => {
  const { t } = useTranslation("watchlists")
  const labels: Record<string, string> = {
    source_ids: t("alerts.feedIds", "Feed IDs"),
    source_types: t("alerts.feedTypes", "Feed types"),
    url_contains: t("alerts.urlContains", "Feed URL contains")
  }
  const entries = Object.entries(scope ?? {}).filter(([key]) => key !== "source_tags")
  if (!entries.length) return null
  return (
    <div className="mt-2 break-words text-sm">
      {t("alerts.fixedScope", "Feed restrictions (read-only)")}
      {entries.map(([key, value]) => (
        <div key={key}>{Object.hasOwn(labels, key) ? labels[key] : key} · {Array.isArray(value) ? value.join(", ") : JSON.stringify(value)}</div>
      ))}
    </div>
  )
}

const snoozeValue = (metadata: RuleFormState["metadata"]) => {
  const value = metadata?.notification_snooze_until
  return typeof value === "string" && Date.parse(value) > Date.now() ? value : null
}

const formatTimestamp = (value: string | null | undefined): string => {
  if (!value) return ""
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return value
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit"
  }).format(parsed)
}

export const alertSeverityBadgeVariant = (
  severity: WatchlistContentAlertSeverity
): BadgeVariant => {
  if (severity === "critical" || severity === "high") return "danger"
  if (severity === "medium") return "warning"
  if (severity === "low") return "info"
  return "secondary"
}

export const validateRuleRegex = (
  ruleKind: WatchlistContentAlertRuleKind,
  matchMode: WatchlistContentAlertMatchMode,
  pattern: string
): string | null => {
  if (ruleKind !== "regex" && matchMode !== "regex") return null
  const trimmed = pattern.trim()
  if (!trimmed) return null
  try {
    // eslint-disable-next-line no-new
    new RegExp(trimmed, "i")
    return null
  } catch (err) {
    return err instanceof Error ? err.message : "Invalid regular expression"
  }
}

export const testRulePatternMatch = (
  ruleKind: WatchlistContentAlertRuleKind,
  matchMode: WatchlistContentAlertMatchMode,
  pattern: string,
  sampleText: string
): { matched: boolean; matchText?: string; error?: string } => {
  const trimmedPattern = pattern.trim()
  if (!trimmedPattern || !sampleText.trim()) {
    return { matched: false }
  }
  if (ruleKind === "regex" || matchMode === "regex") {
    try {
      const regex = new RegExp(trimmedPattern, "i")
      const match = regex.exec(sampleText)
      return match ? { matched: true, matchText: match[0] } : { matched: false }
    } catch (err) {
      return {
        matched: false,
        error: err instanceof Error ? err.message : "Invalid regular expression"
      }
    }
  }
  const lowerPattern = trimmedPattern.toLowerCase()
  const lowerSample = sampleText.toLowerCase()
  if (matchMode === "exact") {
    const matched = sampleText === trimmedPattern
    return matched ? { matched: true, matchText: sampleText } : { matched: false }
  }
  const idx = lowerSample.indexOf(lowerPattern)
  if (idx === -1) return { matched: false }
  return {
    matched: true,
    matchText: sampleText.slice(idx, idx + trimmedPattern.length)
  }
}

const useSafeNavigate = () => {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

export const AlertsTab: React.FC<{ onDirtyChange?: (dirty: boolean) => void }> = ({ onDirtyChange }) => {
  const { t } = useTranslation(["watchlists", "common"])
  const navigate = useSafeNavigate()
  const [modal, modalContextHolder] = Modal.useModal()

  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const alertSeed = useWatchlistsStore(s => s.alertSeed)
  const setAlertSeed = useWatchlistsStore(s => s.setAlertSeed)
  const alertsItemFilter = useWatchlistsStore((s) => s.alertsItemFilter ?? null)
  const alertsRuleFilter = useWatchlistsStore((s) => s.alertsRuleFilter ?? null)
  const setAlertsItemFilter = useWatchlistsStore((s) => s.setAlertsItemFilter)
  const setAlertsRuleFilter = useWatchlistsStore((s) => s.setAlertsRuleFilter)
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setItemsSelectedSourceId = useWatchlistsStore((s) => s.setItemsSelectedSourceId)
  const setItemsSearchQuery = useWatchlistsStore((s) => s.setItemsSearchQuery)
  const setSourcesSearch = useWatchlistsStore((s) => s.setSourcesSearch)
  const setRunsJobFilter = useWatchlistsStore((s) => s.setRunsJobFilter)
  const setRunsStatusFilter = useWatchlistsStore((s) => s.setRunsStatusFilter)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)

  const invalidateWatchlists = useInvalidateWatchlists()

  const [subView, setSubView] = useState<AlertsSubView>("inbox")
  const [retryError, setRetryError] = useState<{ watchlistId: number; title: string } | null>(null)
  const [ruleFormOwner, setRuleFormOwner] = useState<number | null>(null)
  const [savedRule, setSavedRule] = useState<{ owner: number; name: string } | null>(null)
  const receipt = useRef<HTMLParagraphElement>(null)
  const opener = useRef<HTMLElement | null>(null)
  const editorSession = useRef<object | null>(null)
  const [ruleSaving, setRuleSaving] = useState(false)
  const [ruleForm, setRuleForm] = useState<RuleFormState>(DEFAULT_RULE_FORM)
  const [originalForm, setOriginalForm] = useState<RuleFormState>(DEFAULT_RULE_FORM)
  const editing = selectedWatchlistId != null && ruleFormOwner === selectedWatchlistId
  const dirty = editing && JSON.stringify(originalForm) !== JSON.stringify(ruleForm)
  useWatchlistDraftGuard(dirty)
  useEffect(() => { onDirtyChange?.(dirty) }, [dirty, onDirtyChange])
  const formRef = useRef<HTMLDivElement>(null)
  const [ruleFormError, setRuleFormError] = useState<string | null>(null)
  const [ruleTestSample, setRuleTestSample] = useState("")

  // Alert inbox filters & selection
  const [statusFilter, setStatusFilter] = useState<AlertStatusFilter>("unread")
  const [severityFilter, setSeverityFilter] = useState<SeverityFilter>("all")
  const [selectedRule, setSelectedRule] = useState<WatchlistContentAlertRule | null>(null)
  const activeRule = selectedRule?.watchlist_id === selectedWatchlistId ? selectedRule : null
  const ruleFilter = activeRule
    ? String(activeRule.id)
    : alertsRuleFilter != null
      ? String(alertsRuleFilter)
      : "all"
  const [sourceFilter, setSourceFilter] = useState("all")
  const [searchText, setSearchText] = useState("")
  const [alertsPage, setAlertsPage] = useState(1)
  const [updatingAlertId, setUpdatingAlertId] = useState<number | null>(null)
  const [selectedAlertIds, setSelectedAlertIds] = useState<number[]>([])
  const [bulkAlertUpdating, setBulkAlertUpdating] = useState(false)

  // Rule management filters & selection
  const [ruleSearchText, setRuleSearchText] = useState("")
  const [ruleSeverityFilter, setRuleSeverityFilter] = useState<SeverityFilter>("all")
  const [ruleKindFilter, setRuleKindFilter] = useState<RuleKindFilter>("all")
  const [ruleEnabledFilter, setRuleEnabledFilter] = useState<RuleEnabledFilter>("all")
  const [selectedRuleIds, setSelectedRuleIds] = useState<number[]>([])
  const [bulkRulesUpdating, setBulkRulesUpdating] = useState(false)

  // Tracked topics (claim clusters) sub-view state
  const [topicMonitorSelection, setTopicMonitorSelection] = useState<number | null | "auto">("auto")
  const [topicSearch, setTopicSearch] = useState("")
  const [updatingTopicIds, setUpdatingTopicIds] = useState<number[]>([])
  const debouncedTopicSearch = useDebounce(topicSearch, ALERTS_FILTER_DEBOUNCE_MS)

  const debouncedSearchText = useDebounce(searchText, ALERTS_FILTER_DEBOUNCE_MS)

  // When navigating from an item's "Open Alerts" banner, switch to inbox and show all statuses for that item.
  useEffect(() => {
    if (alertsItemFilter != null) {
      setSubView("inbox")
      setStatusFilter("all")
      setAlertsPage(1)
    }
  }, [alertsItemFilter])

  useEffect(() => {
    if (alertsRuleFilter != null) {
      setSubView("inbox")
      setAlertsPage(1)
    }
  }, [alertsRuleFilter])

  const ruleKindLabels: Record<WatchlistContentAlertRuleKind, string> = useMemo(
    () => ({
      keyword: t("watchlists:alerts.ruleKinds.keyword", "Keyword"),
      descriptor: t("watchlists:alerts.ruleKinds.descriptor", "Descriptor"),
      classification: t("watchlists:alerts.ruleKinds.classification", "Classification"),
      entity: t("watchlists:alerts.ruleKinds.entity", "Entity"),
      ioc: t("watchlists:alerts.ruleKinds.ioc", "IOC"),
      cve: t("watchlists:alerts.ruleKinds.cve", "CVE"),
      regex: t("watchlists:alerts.ruleKinds.regex", "Regex")
    }),
    [t]
  )

  const ruleKindGuidance: Record<
    WatchlistContentAlertRuleKind,
    { placeholder: string }
  > = useMemo(
    () => ({
      keyword: {
        placeholder: t("watchlists:alerts.ruleGuidance.keywordPlaceholder", "e.g., supply chain compromise")
      },
      descriptor: {
        placeholder: t("watchlists:alerts.ruleGuidance.descriptorPlaceholder", "e.g., active exploitation")
      },
      classification: {
        placeholder: t("watchlists:alerts.ruleGuidance.classificationPlaceholder", "e.g., ransomware, zero-day")
      },
      entity: {
        placeholder: t("watchlists:alerts.ruleGuidance.entityPlaceholder", "e.g., OpenSSL, APT29")
      },
      ioc: {
        placeholder: t("watchlists:alerts.ruleGuidance.iocPlaceholder", "e.g., 198.51.100.42 or evil.example")
      },
      cve: {
        placeholder: t("watchlists:alerts.ruleGuidance.cvePlaceholder", "e.g., CVE-2026-12345")
      },
      regex: {
        placeholder: t("watchlists:alerts.ruleGuidance.regexPlaceholder", "e.g., CVE-202[56]-\\d{4,}")
      }
    }),
    [t]
  )

  const matchModeLabels: Record<WatchlistContentAlertMatchMode, string> = useMemo(
    () => ({
      contains: t("watchlists:alerts.matchModes.contains", "Contains"),
      exact: t("watchlists:alerts.exactHint", "Entire combined text, case-sensitive"),
      regex: t("watchlists:alerts.matchModes.regex", "Regex")
    }),
    [t]
  )

  const severityLabels: Record<WatchlistContentAlertSeverity, string> = useMemo(
    () => ({
      info: t("watchlists:alerts.severities.info", "Info"),
      low: t("watchlists:alerts.severities.low", "Low"),
      medium: t("watchlists:alerts.severities.medium", "Medium"),
      high: t("watchlists:alerts.severities.high", "High"),
      critical: t("watchlists:alerts.severities.critical", "Critical")
    }),
    [t]
  )

  const statusLabels: Record<AlertStatusFilter, string> = useMemo(
    () => ({
      unread: t("watchlists:alerts.statuses.unread", "Unread"),
      read: t("watchlists:alerts.statuses.read", "Read"),
      dismissed: t("watchlists:alerts.statuses.dismissed", "Dismissed"),
      all: t("watchlists:alerts.statuses.all", "All")
    }),
    [t]
  )

  const ruleKindOptions = useMemo(
    () => RULE_KIND_VALUES.map((value) => ({ value, label: ruleKindLabels[value] })),
    [ruleKindLabels]
  )

  const matchModeOptions = useMemo(
    () =>
      MATCH_MODE_VALUES.map((value) => ({
        value,
        label: matchModeLabels[value],
        disabled: ruleForm.rule_kind === "regex" && value !== "regex"
      })),
    [matchModeLabels, ruleForm.rule_kind]
  )

  const severityOptions = useMemo(
    () => SEVERITY_VALUES.map((value) => ({ value, label: severityLabels[value] })),
    [severityLabels]
  )

  const statusOptions = useMemo(
    () => STATUS_VALUES.map((value) => ({ value, label: statusLabels[value] })),
    [statusLabels]
  )

  const alertParams = {
    status: statusFilter === "all" ? undefined : statusFilter,
    severity: severityFilter === "all" ? undefined : severityFilter,
    rule_id: ruleFilter === "all" ? undefined : Number(ruleFilter),
    source_id: sourceFilter === "all" ? undefined : Number(sourceFilter),
    item_id: alertsItemFilter ?? undefined,
    q: debouncedSearchText.trim() || undefined,
    page: alertsPage,
    size: ALERTS_PAGE_SIZE
  }

  const catalog = useWatchlistsCatalog(
    "alert-rules",
    selectedWatchlistId,
    (params, signal) => fetchWatchlistContentAlertRules(selectedWatchlistId!, params, signal),
    selectedWatchlistId != null
  )
  const rulesQuery = catalog.query
  const alertsQuery = useWatchlistsQuery(
    "alerts",
    { watchlist_id: selectedWatchlistId, ...alertParams },
    ({ signal }) => fetchWatchlistContentAlerts(selectedWatchlistId!, alertParams, signal),
    { enabled: selectedWatchlistId != null }
  )
  const sourcesParams = { watchlist_id: selectedWatchlistId ?? undefined, page: 1, size: 200 }
  const { data: sourcesPage } = useWatchlistsQuery(
    "sources",
    sourcesParams,
    ({ signal }) => fetchWatchlistSources(sourcesParams, signal),
    { enabled: selectedWatchlistId != null }
  )

  // Tracked Topics queries (loaded when viewing topics sub-view)
  const topicJobsParams = useMemo(
    () => ({ watchlist_id: selectedWatchlistId ?? undefined, page: 1, size: 200 }),
    [selectedWatchlistId]
  )
  const topicJobsQuery = useWatchlistsQuery(
    "jobs",
    topicJobsParams,
    ({ signal }) => fetchWatchlistJobs(topicJobsParams, signal),
    { enabled: selectedWatchlistId != null && subView === "topics" }
  )
  const topicJobs = useMemo(() => {
    const raw = Array.isArray(topicJobsQuery.data?.items) ? topicJobsQuery.data.items : EMPTY_JOBS
    if (selectedWatchlistId == null) return raw
    return raw.filter((job) => job.watchlist_id == null || job.watchlist_id === selectedWatchlistId)
  }, [selectedWatchlistId, topicJobsQuery.data])

  const selectedTopicJobId = useMemo(() => {
    if (topicMonitorSelection === null) return null
    if (typeof topicMonitorSelection === "number") {
      return topicJobs.some((job) => job.id === topicMonitorSelection)
        ? topicMonitorSelection
        : topicJobs[0]?.id ?? null
    }
    return topicJobs[0]?.id ?? null
  }, [topicJobs, topicMonitorSelection])

  const topicClustersParams = useMemo(
    () => ({ limit: 200, offset: 0, keyword: debouncedTopicSearch.trim() || undefined }),
    [debouncedTopicSearch]
  )
  const topicClustersQuery = useWatchlistsQuery(
    "claim-clusters",
    topicClustersParams,
    ({ signal }) => fetchClaimClusters(topicClustersParams, signal),
    { enabled: selectedWatchlistId != null && subView === "topics" }
  )
  const topicClusters = Array.isArray(topicClustersQuery.data)
    ? topicClustersQuery.data
    : EMPTY_CLUSTERS

  const topicSubscriptionsQuery = useWatchlistsQuery(
    "job-clusters",
    selectedTopicJobId,
    ({ signal }) =>
      selectedTopicJobId == null
        ? Promise.resolve(EMPTY_SUBSCRIPTIONS)
        : fetchJobClaimClusters(selectedTopicJobId, signal),
    { enabled: selectedWatchlistId != null && subView === "topics" && selectedTopicJobId != null }
  )
  const topicSubscriptions = Array.isArray(topicSubscriptionsQuery.data)
    ? topicSubscriptionsQuery.data
    : EMPTY_SUBSCRIPTIONS
  const subscribedTopicIds = useMemo(
    () => new Set(topicSubscriptions.map((entry) => entry.cluster_id)),
    [topicSubscriptions]
  )

  const { isFetching: rulesLoading, refetch: reloadRules } = rulesQuery
  const { isFetching: alertsLoading, refetch: reloadAlerts } = alertsQuery
  const rules = Array.isArray(rulesQuery.data?.items) ? rulesQuery.data.items : EMPTY_RULES
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    const future = rules.map(rule => storedExpiry(rule.metadata)?.getTime() ?? 0).filter(time => time > now)
    if (!future.length) return
    const delay = Math.min(86400000, Math.max(0, Math.min(...future) - Date.now()))
    const timer = window.setTimeout(() => setNow(Date.now()), delay)
    return () => window.clearTimeout(timer)
  }, [rules, now])
  const rulesTotal = Number(catalog.first.data?.total ?? rulesQuery.data?.total ?? rules.length)
  const alerts = Array.isArray(alertsQuery.data?.items) ? alertsQuery.data.items : EMPTY_ALERTS
  const evaluations = alertsQuery.data?.evaluations ?? []
  const alertsTotal = Number(alertsQuery.data?.total ?? alerts.length)
  const error = alertsQuery.isError
    ? t("watchlists:alerts.loadAlertsError", "Failed to load content alerts")
    : rulesQuery.isError
      ? t("watchlists:alerts.loadRulesError", "Failed to load content alert rules")
      : null

  const availableSourceTagOptions = useMemo(() => {
    const tagSet = new Set<string>()
    for (const source of sourcesPage?.items ?? []) {
      for (const tag of source.tags ?? []) {
        const clean = String(tag).trim()
        if (clean) tagSet.add(clean)
      }
    }
    for (const tag of ruleForm.sourceTags) {
      if (tag) tagSet.add(tag)
    }
    return Array.from(tagSet)
      .sort((a, b) => a.localeCompare(b))
      .map((tag) => ({ value: tag, label: tag }))
  }, [ruleForm.sourceTags, sourcesPage?.items])

  const filteredRules = useMemo(() => {
    const needle = ruleSearchText.trim().toLowerCase()
    return rules.filter((entry) => {
      if (ruleSeverityFilter !== "all" && entry.severity !== ruleSeverityFilter) return false
      if (ruleKindFilter !== "all" && entry.rule_kind !== ruleKindFilter) return false
      if (ruleEnabledFilter === "enabled" && !entry.enabled) return false
      if (ruleEnabledFilter === "disabled" && entry.enabled) return false
      if (needle) {
        const hay = `${entry.name} ${entry.pattern} ${entry.rule_kind}`.toLowerCase()
        if (!hay.includes(needle)) return false
      }
      return true
    })
  }, [ruleEnabledFilter, ruleKindFilter, ruleSearchText, ruleSeverityFilter, rules])

  const retryFailedLoads = async () => {
    if (selectedWatchlistId == null || !error) return
    const retrying = { watchlistId: selectedWatchlistId, title: error }
    setRetryError(retrying)
    await Promise.all([reloadRules(), reloadAlerts()])
    setRetryError((current) => (current === retrying ? null : current))
  }

  useEffect(() => {
    setAlertsPage(1)
  }, [alertsItemFilter, debouncedSearchText, sourceFilter, ruleFilter, selectedWatchlistId, severityFilter, statusFilter])

  useEffect(() => {
    editorSession.current = null
    setRuleFormOwner(null)
    setRuleSaving(false)
    setSelectedRule(null)
    setSelectedAlertIds([])
    setSelectedRuleIds([])
    setTopicMonitorSelection("auto")
  }, [selectedWatchlistId])

  useEffect(() => {
    const visibleIds = new Set(alerts.map((entry) => entry.id))
    setSelectedAlertIds((prev) => {
      const next = prev.filter((id) => visibleIds.has(id))
      return next.length === prev.length ? prev : next
    })
  }, [alerts])

  useEffect(() => {
    const visibleIds = new Set(filteredRules.map((entry) => entry.id))
    setSelectedRuleIds((prev) => {
      const next = prev.filter((id) => visibleIds.has(id))
      return next.length === prev.length ? prev : next
    })
  }, [filteredRules])

  const ruleNames = useMemo(() => {
    const names = new Map(catalog.first.data?.items.map((rule) => [rule.id, rule.name]))
    if (activeRule) names.set(activeRule.id, activeRule.name)
    for (const rule of rules) names.set(rule.id, rule.name)
    return names
  }, [activeRule, catalog.first.data, rules])

  const ruleOptions = useMemo(() => {
    const items =
      activeRule && !rules.some((rule) => rule.id === activeRule.id) ? [activeRule, ...rules] : rules
    return [
      { value: "all", label: t("watchlists:alerts.filters.allRules", "All rules") },
      ...items.map((rule) => ({ value: String(rule.id), label: rule.name }))
    ]
  }, [activeRule, rules, t])

  const regexValidationError = useMemo(
    () => validateRuleRegex(ruleForm.rule_kind, ruleForm.match_mode, ruleForm.pattern),
    [ruleForm.match_mode, ruleForm.pattern, ruleForm.rule_kind]
  )

  const sampleTestResult = useMemo(
    () =>
      testRulePatternMatch(
        ruleForm.rule_kind,
        ruleForm.match_mode,
        ruleForm.pattern,
        ruleTestSample
      ),
    [ruleForm.match_mode, ruleForm.pattern, ruleForm.rule_kind, ruleTestSample]
  )

  const updateRuleField = <K extends keyof RuleFormState>(field: K, value: RuleFormState[K]) => {
    setRuleFormError(null)
    setRuleForm((current) => {
      const next = { ...current, [field]: value }
      if (field === "rule_kind" && value === "regex") {
        next.match_mode = "regex"
      }
      return next
    })
  }

  const openCreateRule = useCallback(() => {
    setSubView("rules")
    setRuleTestSample("")
    setOriginalForm(DEFAULT_RULE_FORM)
    setRuleForm(DEFAULT_RULE_FORM)
    setRuleFormError(null)
    setSavedRule(null)
    editorSession.current = {}
    setRuleSaving(false)
    setRuleFormOwner(selectedWatchlistId)
  }, [selectedWatchlistId])

  useEffect(() => {
    if (!alertSeed || selectedWatchlistId == null) return
    if (dirty) {
      setSubView("rules")
      setAlertSeed(null)
      message.info(t("watchlists:alerts.finishDraft", "Finish or cancel your current rule before starting one from an update."))
      return
    }
    openCreateRule()
    setRuleForm({
      ...DEFAULT_RULE_FORM,
      name: alertSeed.title.slice(0, 200),
      pattern: alertSeed.title.slice(0, 1000),
      constraints: { source_ids: [alertSeed.sourceId] }
    })
    setAlertSeed(null)
  }, [alertSeed, dirty, openCreateRule, selectedWatchlistId, setAlertSeed, t])

  const openEditRule = useCallback((rule: WatchlistContentAlertRule) => {
    setSubView("rules")
    setRuleTestSample("")
    const form: RuleFormState = {
      id: rule.id,
      name: rule.name,
      rule_kind: rule.rule_kind,
      match_mode: rule.rule_kind === "regex" ? "regex" : rule.match_mode,
      pattern: rule.pattern,
      severity: rule.severity,
      metadata: rule.metadata,
      constraints: rule.source_constraints,
      sourceTags: normalizeSourceTags(rule.source_constraints?.source_tags)
    }
    setOriginalForm(form)
    setRuleForm(form)
    setRuleFormError(null)
    setSavedRule(null)
    editorSession.current = {}
    setRuleSaving(false)
    setRuleFormOwner(selectedWatchlistId)
  }, [selectedWatchlistId])

  useEffect(() => {
    if (savedRule) receipt.current?.focus()
  }, [savedRule])

  const cancelRule = () => {
    if (ruleSaving) return
    setRuleFormOwner(null)
    const target = opener.current
    requestAnimationFrame(() => {
      if (target?.isConnected) target.focus()
    })
  }

  const { controls: ruleDraft, discard: discardRuleDraft } = useWatchlistDraft({
    open: editing,
    watchlistId: selectedWatchlistId,
    editor: "alerts",
    // Never apply an article-specific draft to a rule with a different feed scope.
    recordId: ruleForm.id ?? (ruleForm.constraints?.source_ids ? "feed-" + ruleForm.constraints.source_ids.join(",") : "new"),
    busy: ruleSaving,
    getDraft: () => ({
      name: ruleForm.name, pattern: ruleForm.pattern, severity: ruleForm.severity,
      rule_kind: ruleForm.rule_kind, match_mode: ruleForm.match_mode,
      sourceTagsText: ruleForm.sourceTags.join(", "), expiresUtc: ruleForm.expiresUtc
    }),
    restore: ({ name, pattern, severity, rule_kind, match_mode, sourceTagsText, expiresUtc }) => {
      if (typeof name !== "string" || name.length > 200 || typeof pattern !== "string" ||
          pattern.length > 1000 || typeof sourceTagsText !== "string" ||
          !RULE_KIND_VALUES.includes(rule_kind) ||
          !MATCH_MODE_VALUES.includes(match_mode) ||
          !SEVERITY_VALUES.includes(severity) ||
          (expiresUtc !== undefined && (typeof expiresUtc !== "string" ||
            (expiresUtc && !/^\d{4}-\d\d-\d\dT\d\d:\d\d$/.test(expiresUtc))))) return false
      setRuleForm(current => ({
        ...current, name, pattern, severity, rule_kind, match_mode, sourceTags: normalizeSourceTags(sourceTagsText), expiresUtc
      }))
      setRuleFormError(null)
    }
  })


  const saveRule = useCallback(async () => {
    if (selectedWatchlistId == null || ruleFormOwner !== selectedWatchlistId || ruleSaving) return
    const session = editorSession.current
    const name = ruleForm.name.trim()
    const pattern = ruleForm.pattern.trim()
    if (!name || !pattern) {
      setRuleFormError(t("watchlists:alerts.validation.required", "Name and pattern are required"))
      formRef.current?.querySelector<HTMLInputElement>(name ? "[data-rule-pattern]" : "[data-rule-name]")?.focus()
      return
    }
    const effectiveMatchMode: WatchlistContentAlertMatchMode =
      ruleForm.rule_kind === "regex" ? "regex" : ruleForm.match_mode
    const liveRegexError = validateRuleRegex(ruleForm.rule_kind, effectiveMatchMode, pattern)
    if (liveRegexError) {
      setRuleFormError(
        t("watchlists:alerts.validation.invalidRegex", "Invalid regular expression: {{reason}}", {
          reason: liveRegexError
        })
      )
      return
    }

    const changes = draftRule(ruleForm)
    if (ruleForm.id != null && changes.source_constraints === ruleForm.constraints) {
      delete changes.source_constraints
    }
    if (ruleForm.snoozeUntil !== undefined || ruleForm.expiresUtc !== undefined) {
      const metadata = { ...ruleForm.metadata }
      if (ruleForm.snoozeUntil !== undefined) metadata.notification_snooze_until = ruleForm.snoozeUntil
      if (ruleForm.expiresUtc !== undefined) {
        const expiry = new Date(ruleForm.expiresUtc + "Z")
        if (ruleForm.expiresUtc && (!Number.isFinite(expiry.getTime()) || expiry.getTime() <= Date.now())) {
          setRuleFormError(t("watchlists:alerts.invalidExpiry", "Choose a future time in UTC or clear the end date."))
          return
        }
        metadata.alert_expires_at = ruleForm.expiresUtc ? expiry.toISOString() : null
      }
      changes.metadata = metadata
    }

    setRuleSaving(true)
    setRuleFormError(null)
    try {
      if (ruleForm.id != null) {
        const updated = await updateWatchlistContentAlertRule(selectedWatchlistId, ruleForm.id, changes)
        setSelectedRule(current => current?.watchlist_id === selectedWatchlistId && current.id === ruleForm.id
          ? { ...current, name: updated?.name ?? name } : current)
      } else {
        await createWatchlistContentAlertRule(selectedWatchlistId, changes)
      }
      if (editorSession.current === session) {
        setRuleFormOwner(null)
        discardRuleDraft()
        setSavedRule({ owner: selectedWatchlistId, name })
      }
      await invalidateWatchlists("alert-rules", "alerts")
    } catch {
      if (editorSession.current === session) {
        setRuleFormError(t("watchlists:alerts.validation.saveFailed", "Failed to save content alert rule"))
      }
    } finally {
      if (editorSession.current === session) setRuleSaving(false)
    }
  }, [discardRuleDraft, invalidateWatchlists, ruleForm, ruleFormOwner, ruleSaving, selectedWatchlistId, t])

  const toggleRule = useCallback(
    async (rule: WatchlistContentAlertRule, enabled: boolean) => {
      if (selectedWatchlistId == null) return
      try {
        await updateWatchlistContentAlertRule(selectedWatchlistId, rule.id, { enabled })
        await invalidateWatchlists("alert-rules")
        message.success(
          t("watchlists:alerts.updateRuleSuccess", "Content alert rule updated.")
        )
      } catch (err) {
        console.error("Failed to update content alert rule:", err)
        message.error(
          t("watchlists:alerts.updateRuleError", "Failed to update content alert rule.")
        )
      }
    },
    [invalidateWatchlists, selectedWatchlistId, t]
  )

  const bulkToggleRules = useCallback(
    async (enabled: boolean) => {
      if (selectedWatchlistId == null || selectedRuleIds.length === 0) return
      setBulkRulesUpdating(true)
      try {
        await Promise.all(
          selectedRuleIds.map((ruleId) =>
            updateWatchlistContentAlertRule(selectedWatchlistId, ruleId, { enabled })
          )
        )
        setSelectedRuleIds([])
        await invalidateWatchlists("alert-rules")
        message.success(
          enabled
            ? t("watchlists:alerts.bulkEnableSuccess", "Enabled {{count}} rules.", {
                count: selectedRuleIds.length
              })
            : t("watchlists:alerts.bulkDisableSuccess", "Disabled {{count}} rules.", {
                count: selectedRuleIds.length
              })
        )
      } catch (err) {
        console.error("Failed to bulk update content alert rules:", err)
        message.error(
          t("watchlists:alerts.updateRuleError", "Failed to update content alert rule.")
        )
      } finally {
        setBulkRulesUpdating(false)
      }
    },
    [invalidateWatchlists, selectedRuleIds, selectedWatchlistId, t]
  )

  const deleteRule = useCallback(
    async (rule: WatchlistContentAlertRule) => {
      if (selectedWatchlistId == null) return
      modal.confirm({
        title: t("watchlists:alerts.deleteConfirmTitle", "Delete content alert rule?"),
        content: t(
          "watchlists:alerts.deleteConfirmContent",
          "This removes the rule and keeps existing alert history.",
          { name: rule.name }
        ),
        okText: t("common:delete", "Delete"),
        okButtonProps: { danger: true },
        cancelText: t("common:cancel", "Cancel"),
        onOk: async () => {
          try {
            await deleteWatchlistContentAlertRule(selectedWatchlistId, rule.id)
            setSelectedRule((current) =>
              current?.watchlist_id === selectedWatchlistId && current.id === rule.id
                ? null
                : current
            )
            await invalidateWatchlists("alert-rules", "alerts")
            message.success(t("watchlists:alerts.deleteSuccess", "Content alert rule deleted."))
          } catch (err) {
            console.error("Failed to delete content alert rule:", err)
            message.error(t("watchlists:alerts.deleteError", "Failed to delete content alert rule."))
          }
        }
      })
    },
    [invalidateWatchlists, modal, selectedWatchlistId, t]
  )

  const updateAlertStatus = useCallback(
    async (alert: WatchlistContentAlert, status: WatchlistContentAlertStatus) => {
      if (selectedWatchlistId == null) return
      setUpdatingAlertId(alert.id)
      try {
        await updateWatchlistContentAlert(selectedWatchlistId, alert.id, { status })
        void invalidateWatchlists("items", "overview")
        await invalidateWatchlists("alerts")
        message.success(t("watchlists:alerts.updateAlertSuccess", "Alert updated."))
      } catch (err) {
        console.error("Failed to update content alert:", err)
        message.error(t("watchlists:alerts.updateAlertError", "Failed to update alert."))
      } finally {
        setUpdatingAlertId(null)
      }
    },
    [invalidateWatchlists, selectedWatchlistId, t]
  )

  const bulkUpdateAlertStatus = useCallback(
    async (targetIds: number[], status: WatchlistContentAlertStatus) => {
      if (selectedWatchlistId == null || targetIds.length === 0) return
      setBulkAlertUpdating(true)
      try {
        await Promise.all(
          targetIds.map((alertId) =>
            updateWatchlistContentAlert(selectedWatchlistId, alertId, { status })
          )
        )
        setSelectedAlertIds((prev) => prev.filter((id) => !targetIds.includes(id)))
        void invalidateWatchlists("items", "overview")
        await invalidateWatchlists("alerts")
        message.success(
          status === "dismissed"
            ? t("watchlists:alerts.bulkDismissSuccess", "Dismissed {{count}} alerts.", {
                count: targetIds.length
              })
            : t("watchlists:alerts.bulkMarkReadSuccess", "Marked {{count}} alerts as read.", {
                count: targetIds.length
              })
        )
      } catch (err) {
        console.error("Failed to bulk update alerts:", err)
        message.error(t("watchlists:alerts.updateAlertError", "Failed to update alert."))
      } finally {
        setBulkAlertUpdating(false)
      }
    },
    [invalidateWatchlists, selectedWatchlistId, t]
  )

  const handleToggleTopicSubscription = useCallback(
    async (cluster: ClaimCluster, enabled: boolean) => {
      if (!selectedTopicJobId || updatingTopicIds.includes(cluster.id)) return
      setUpdatingTopicIds((prev) => [...prev, cluster.id])
      try {
        if (enabled) {
          await subscribeJobToCluster(selectedTopicJobId, cluster.id)
        } else {
          await unsubscribeJobFromCluster(selectedTopicJobId, cluster.id)
        }
        await invalidateWatchlists("job-clusters")
      } catch (err) {
        console.error("Failed to update tracked topic subscription:", err)
        message.error(
          t("watchlists:settings.clusters.updateError", "Failed to update tracked topic subscription")
        )
      } finally {
        setUpdatingTopicIds((prev) => prev.filter((id) => id !== cluster.id))
      }
    },
    [invalidateWatchlists, selectedTopicJobId, t, updatingTopicIds]
  )

  const handleNavigateToSource = useCallback(
    (sourceName: string) => {
      setSourcesSearch?.(sourceName)
      setActiveTab?.("sources")
    },
    [setActiveTab, setSourcesSearch]
  )

  const handleNavigateToItem = useCallback(
    (alertItem: WatchlistContentAlert) => {
      setItemsSelectedSourceId?.(alertItem.source_id)
      setItemsSearchQuery?.(alertItem.title || "")
      setActiveTab?.("items")
    },
    [setActiveTab, setItemsSearchQuery, setItemsSelectedSourceId]
  )

  const handleNavigateToRun = useCallback(
    (alertItem: WatchlistContentAlert) => {
      setRunsJobFilter?.(alertItem.job_id)
      setRunsStatusFilter?.(null)
      setActiveTab?.("runs")
      openRunDetail?.(alertItem.run_id)
    },
    [openRunDetail, setActiveTab, setRunsJobFilter, setRunsStatusFilter]
  )

  const handleNavigateToMonitor = useCallback(
    (alertItem: WatchlistContentAlert) => {
      setActiveTab?.("jobs")
      openJobForm?.(alertItem.job_id)
    },
    [openJobForm, setActiveTab]
  )

  const handleOpenNotifications = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (navigate) {
      event.preventDefault()
      navigate("/notifications")
    }
  }

  if (selectedWatchlistId == null) {
    return (
      <Empty
        description={t(
          "watchlists:alerts.noWatchlist",
          "Select a Watchlist to manage content alert rules and review matching items."
        )}
      />
    )
  }

  const snooze = ruleForm.snoozeUntil === undefined ? snoozeValue(ruleForm.metadata) : ruleForm.snoozeUntil
  const draft = draftRule(ruleForm)
  const visibleError =
    error ??
    (retryError?.watchlistId === selectedWatchlistId && (rulesLoading || alertsLoading)
      ? retryError.title
      : null)

  const inboxFiltered = statusFilter !== "all" || severityFilter !== "all" || ruleFilter !== "all" ||
    sourceFilter !== "all" || alertsItemFilter != null || !!debouncedSearchText.trim()
  const showAllAlerts = () => {
    setStatusFilter("all")
    setSeverityFilter("all")
    setSourceFilter("all")
    setSelectedRule(null)
    setAlertsItemFilter?.(null)
    setAlertsRuleFilter?.(null)
    setSearchText("")
    setAlertsPage(1)
  }

  const unreadAlertIds = alerts
    .filter((entry) => entry.status === "unread")
    .map((entry) => entry.id)
  const selectedAlertIdSet = new Set(selectedAlertIds)
  const allAlertsSelected =
    alerts.length > 0 && alerts.every((entry) => selectedAlertIdSet.has(entry.id))
  const someAlertsSelected = !allAlertsSelected && selectedAlertIds.length > 0

  const selectedRuleIdSet = new Set(selectedRuleIds)
  const allRulesSelected =
    filteredRules.length > 0 && filteredRules.every((entry) => selectedRuleIdSet.has(entry.id))
  const someRulesSelected = !allRulesSelected && selectedRuleIds.length > 0

  const activeGuidance = ruleKindGuidance[ruleForm.rule_kind]

  return (
    <div className="space-y-4" data-testid="watchlists-alerts-tab">
      {modalContextHolder}
      {visibleError && (
        <Alert
          variant="error"
          title={visibleError}
          action={{
            label: t("common:refresh", "Refresh"),
            loading: rulesLoading || alertsLoading,
            onClick: () => void retryFailedLoads()
          }}
        />
      )}

      {/* Sub-view switcher header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <Segmented<AlertsSubView>
          value={subView}
          onChange={(value) => setSubView(value)}
          className="max-w-full [&_.ant-segmented-item]:min-w-0 [&_.ant-segmented-item-label]:!h-auto [&_.ant-segmented-item-label]:!whitespace-normal [&_.ant-segmented-item-label]:!leading-5 [&_.ant-segmented-item-label]:py-1"
          data-testid="watchlists-alerts-subview-toggle"
          aria-label={t("watchlists:alerts.subViewAria", "Alerts views")}
          options={[
            {
              value: "inbox",
              label: t("watchlists:alerts.subViews.inbox", "Alert inbox")
            },
            {
              value: "rules",
              label: t("watchlists:alerts.subViews.rules", "Alert rules ({{count}})", {
                count: rulesTotal
              })
            },
            {
              value: "topics",
              label: t("watchlists:alerts.subViews.topics", "Tracked topics")
            }
          ]}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Button
            type="primary"
            icon={<Plus className="h-4 w-4" />}
            disabled={dirty}
            onClick={event => { opener.current = event.currentTarget; openCreateRule() }}
            data-testid="watchlists-alerts-create-rule-button"
            data-tutorial-prompt-blocker
            aria-expanded={editing && subView === "rules"}
          >
            {t("watchlists:alerts.createRule", "Create rule")}
          </Button>
        </div>
      </div>

      {/* 1. Alert Inbox (default primary sub-view) */}
      {subView === "inbox" && (
        <section
          id="watchlist-alert-history" tabIndex={-1}
          className="rounded-lg border border-border bg-surface p-4"
          aria-label={t("watchlists:alerts.inboxTitle", "Alert inbox")}
          data-testid="watchlists-alerts-inbox-section"
        >
          <div className="flex flex-col gap-3 xl:flex-row xl:items-start xl:justify-between">
            <div>
              <h3 className="m-0 inline-flex items-center gap-2 text-base font-semibold text-text">
                <BellRing className="h-4 w-4" />
                {t("watchlists:alerts.inboxTitle", "Alert inbox")}
              </h3>
              <p className="mt-1 max-w-3xl text-sm text-text-muted">
                {t(
                  "watchlists:alerts.inboxDescription",
                  "Review why a new item matched, then mark it read or dismiss it from the active queue."
                )}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Button
                icon={<CheckCircle2 className="h-4 w-4" />}
                disabled={unreadAlertIds.length === 0 || bulkAlertUpdating}
                loading={bulkAlertUpdating}
                onClick={() => void bulkUpdateAlertStatus(unreadAlertIds, "read")}
                data-testid="watchlists-alerts-mark-all-read"
              >
                {t("watchlists:alerts.actions.markAllRead", "Mark all read")}
              </Button>
              <Button
                icon={<RefreshCw className="h-4 w-4" />}
                onClick={() => void reloadAlerts()}
                loading={alertsLoading}
              >
                {t("common:refresh", "Refresh")}
              </Button>
            </div>
          </div>

          <EvaluationHistory rows={evaluations} />

          {/* Active context filter chips from Updates/store */}
          {(alertsItemFilter != null || alertsRuleFilter != null) && (
            <div
              className="mt-3 flex flex-wrap items-center gap-2"
              data-testid="watchlists-alerts-context-chips"
            >
              {alertsItemFilter != null && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-primary/30 bg-primary/10 px-2.5 py-1 text-xs font-medium text-primary">
                  <span>
                    {t("watchlists:alerts.filteredByItem", "Filtered by Item #{{id}}", {
                      id: alertsItemFilter
                    })}
                  </span>
                  <button
                    type="button"
                    aria-label={t("watchlists:alerts.clearItemFilter", "Clear item filter")}
                    onClick={() => setAlertsItemFilter?.(null)}
                    className="rounded-full p-0.5 hover:bg-primary/20"
                    data-testid="watchlists-alerts-clear-item-filter"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              )}
              {alertsRuleFilter != null && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-primary/30 bg-primary/10 px-2.5 py-1 text-xs font-medium text-primary">
                  <span>
                    {t("watchlists:alerts.filteredByRule", "Filtered by Rule #{{id}}", {
                      id: alertsRuleFilter
                    })}
                  </span>
                  <button
                    type="button"
                    aria-label={t("watchlists:alerts.clearRuleFilter", "Clear rule filter")}
                    onClick={() => {
                      setAlertsRuleFilter?.(null)
                      setSelectedRule(null)
                    }}
                    className="rounded-full p-0.5 hover:bg-primary/20"
                    data-testid="watchlists-alerts-clear-rule-filter"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              )}
            </div>
          )}

          {/* Filter controls */}
          <div className="mt-4 grid gap-3 lg:grid-cols-[160px_160px_minmax(180px,1fr)_160px_minmax(200px,1fr)]">
            <Select
              aria-label={t("watchlists:alerts.filters.status", "Alert status")}
              value={statusFilter}
              options={statusOptions}
              onChange={(value) => {
                setAlertsPage(1)
                setStatusFilter(value as AlertStatusFilter)
              }}
            />
            <Select
              aria-label={t("watchlists:alerts.filters.severity", "Severity")}
              value={severityFilter}
              options={[
                { value: "all", label: t("watchlists:alerts.filters.allSeverity", "All severity") },
                ...severityOptions
              ]}
              onChange={(value) => {
                setAlertsPage(1)
                setSeverityFilter(value as SeverityFilter)
              }}
            />
            <Select
              aria-label={t("watchlists:alerts.filters.rule", "Rule")}
              value={ruleFilter}
              options={ruleOptions}
              onChange={(value) => {
                setAlertsPage(1)
                if (String(value) === "all") {
                  setSelectedRule(null)
                  setAlertsRuleFilter?.(null)
                  return
                }
                if (String(value) !== ruleFilter) {
                  setAlertsRuleFilter?.(null)
                  setSelectedRule(rules.find((rule) => String(rule.id) === String(value)) ?? null)
                }
              }}
            />
            <Select
              aria-label={t("watchlists:alerts.filters.feed", "Feed")}
              value={sourceFilter}
              options={[
                { value: "all", label: t("watchlists:alerts.filters.allFeeds", "All feeds") },
                ...(sourcesPage?.items ?? []).map((source) => ({
                  value: String(source.id),
                  label: source.name
                }))
              ]}
              onChange={(value) => {
                setAlertsPage(1)
                setSourceFilter(String(value))
              }}
            />
            <Input
              aria-label={t("watchlists:alerts.filters.search", "Search alerts")}
              value={searchText}
              onChange={(event) => {
                setAlertsPage(1)
                setSearchText(event.currentTarget.value)
              }}
              placeholder={t("watchlists:alerts.filters.search", "Search alerts")}
            />
          </div>

          {/* Bulk triage bar */}
          {alerts.length > 0 && (
            <div
              className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-background px-3 py-2"
              data-testid="watchlists-alerts-bulk-bar"
            >
              <div className="flex items-center gap-3">
                <Checkbox
                  checked={allAlertsSelected}
                  indeterminate={someAlertsSelected}
                  onChange={(event) =>
                    setSelectedAlertIds(
                      event.target.checked ? alerts.map((entry) => entry.id) : []
                    )
                  }
                  data-testid="watchlists-alerts-select-all"
                >
                  {selectedAlertIds.length > 0
                    ? t("watchlists:alerts.bulkSelectedCount", "{{count}} selected", {
                        count: selectedAlertIds.length
                      })
                    : t("watchlists:alerts.selectPage", "Select page")}
                </Checkbox>
              </div>
              {selectedAlertIds.length > 0 && (
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    size="small"
                    loading={bulkAlertUpdating}
                    onClick={() => void bulkUpdateAlertStatus(selectedAlertIds, "read")}
                    data-testid="watchlists-alerts-bulk-mark-read"
                  >
                    {t("watchlists:alerts.actions.markSelectedRead", "Mark selected read")}
                  </Button>
                  <Button
                    size="small"
                    loading={bulkAlertUpdating}
                    onClick={() => void bulkUpdateAlertStatus(selectedAlertIds, "dismissed")}
                    data-testid="watchlists-alerts-bulk-dismiss"
                  >
                    {t("watchlists:alerts.actions.dismissSelected", "Dismiss selected")}
                  </Button>
                </div>
              )}
            </div>
          )}

          {/* Alert cards */}
          <div className="mt-4 grid gap-3">
            {alerts.length === 0 && !alertsLoading ? (
              <Empty
                image={Empty.PRESENTED_IMAGE_SIMPLE}
                description={
                  catalog.first.data?.total === 0
                    ? t(
                        "watchlists:alerts.emptyInboxNoRules",
                        "Alerts appear here when an update matches one of your rules."
                      )
                    : (
                      <div className="space-y-2 text-sm text-text">
                        <p>{inboxFiltered
                          ? t("watchlists:alerts.emptyInbox", "No content alerts match these filters.")
                          : t("watchlists:alerts.noRecordedAlerts", "No alerts recorded for this Watchlist.")}</p>
                        {inboxFiltered && !error && (
                          <Button size="small" onClick={showAllAlerts}>
                            {t("watchlists:alerts.showAllAlerts", "Show all alerts")}
                          </Button>
                        )}
                        {!error && rulesTotal > 0 && (
                          <>
                            {!evaluations.length && (
                              <p>{t("watchlists:alerts.historyUnavailable", "Evaluation history unavailable. Check Activity for recent feed runs or review your rules and filters.")}</p>
                            )}
                            <Button size="small" onClick={() => setActiveTab("runs")}>
                              {t("watchlists:alerts.checkActivity", "Review Activity")}
                            </Button>
                          </>
                        )}
                      </div>
                    )
                }
              />
            ) : (
              alerts.map((alert) => {
                const sourceName = alert.evidence?.source_name || `Source ${alert.source_id}`
                const sourceUrl = safeExternalUrl(alert.evidence?.source_url)
                const itemUrl = safeExternalUrl(alert.evidence?.url)
                const ruleName = ruleNames.get(alert.rule_id)
                const nextReadStatus: WatchlistContentAlertStatus =
                  alert.status === "read" ? "unread" : "read"
                const isSelected = selectedAlertIdSet.has(alert.id)

                return (
                  <article
                    key={alert.id}
                    className={`rounded-md border p-3 transition ${
                      isSelected ? "border-primary bg-primary/5" : "border-border bg-background"
                    }`}
                    data-testid={`watchlists-alert-${alert.id}`}
                  >
                    <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
                      <div className="flex min-w-0 items-start gap-3">
                        <div className="pt-0.5">
                          <Checkbox
                            checked={isSelected}
                            aria-label={t(
                              "watchlists:alerts.selectAlertAria",
                              "Select alert: {{title}}",
                              { title: alert.title || `#${alert.id}` }
                            )}
                            onChange={(event) => {
                              setSelectedAlertIds((prev) =>
                                event.target.checked
                                  ? Array.from(new Set([...prev, alert.id]))
                                  : prev.filter((id) => id !== alert.id)
                              )
                            }}
                            data-testid={`watchlists-alert-select-${alert.id}`}
                          />
                        </div>
                        <div className="min-w-0 space-y-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge variant={alertSeverityBadgeVariant(alert.severity)} size="sm">
                              {severityLabels[alert.severity]}
                            </Badge>
                            <Badge variant={alert.status === "unread" ? "primary" : "secondary"} size="sm">
                              {statusLabels[alert.status]}
                            </Badge>
                            {ruleName && (
                              <Badge variant="secondary" size="sm" outline>
                                {ruleName}
                              </Badge>
                            )}
                            <span className="text-xs text-text-muted">
                              {formatTimestamp(alert.created_at)}
                            </span>
                          </div>
                          <h4 className="m-0 break-words text-base font-semibold text-text">
                            {alert.title || t("watchlists:alerts.untitled", "Untitled alert")}
                          </h4>
                          <NotificationOutcome value={alert.evidence?.notification} />
                          {alert.snippet && (
                            <p className="m-0 max-w-4xl break-words text-sm text-text-muted">
                              {alert.snippet}
                            </p>
                          )}
                          <div className="flex flex-wrap items-center gap-2 text-sm text-text-muted">
                            <button
                              type="button"
                              onClick={() => handleNavigateToSource(sourceName)}
                              className="font-medium text-primary hover:underline"
                              data-testid={`watchlists-alert-nav-source-${alert.id}`}
                            >
                              {sourceName}
                            </button>
                            {sourceUrl && (
                              <a
                                href={sourceUrl}
                                target="_blank"
                                rel="noreferrer"
                                aria-label={t("watchlists:alerts.sourceLink", "Source")}
                                title={t("watchlists:alerts.sourceLink", "Source")}
                                className="inline-flex items-center gap-1 text-xs text-text-muted hover:text-primary"
                              >
                                <ExternalLink className="h-3.5 w-3.5" />
                              </a>
                            )}
                            {itemUrl && (
                              <a
                                href={itemUrl}
                                target="_blank"
                                rel="noreferrer"
                                className="inline-flex items-center gap-1 text-xs text-primary hover:underline"
                              >
                                {t("watchlists:alerts.itemLink", "Original article")}
                                <ExternalLink className="h-3.5 w-3.5" />
                              </a>
                            )}
                          </div>
                          <div className="flex flex-wrap gap-3 text-xs text-text-muted">
                            <button
                              type="button"
                              onClick={() => handleNavigateToItem(alert)}
                              className="text-primary hover:underline"
                              data-testid={`watchlists-alert-nav-item-${alert.id}`}
                            >
                              {t("watchlists:alerts.ids.item", "Item #{{id}}", { id: alert.item_id })}
                            </button>
                            <button
                              type="button"
                              onClick={() => handleNavigateToRun(alert)}
                              className="text-primary hover:underline"
                              data-testid={`watchlists-alert-nav-run-${alert.id}`}
                            >
                              {t("watchlists:alerts.ids.run", "Run #{{id}}", { id: alert.run_id })}
                            </button>
                            <button
                              type="button"
                              onClick={() => handleNavigateToMonitor(alert)}
                              className="text-primary hover:underline"
                              data-testid={`watchlists-alert-nav-job-${alert.id}`}
                            >
                              {t("watchlists:alerts.ids.job", "Monitor #{{id}}", { id: alert.job_id })}
                            </button>
                          </div>
                        </div>
                      </div>
                      <div className="flex shrink-0 flex-wrap gap-2">
                        <Button
                          icon={
                            alert.status === "read" ? (
                              <XCircle className="h-4 w-4" />
                            ) : (
                              <CheckCircle2 className="h-4 w-4" />
                            )
                          }
                          loading={updatingAlertId === alert.id}
                          onClick={() => void updateAlertStatus(alert, nextReadStatus)}
                        >
                          {alert.status === "read"
                            ? t("watchlists:alerts.actions.markUnread", "Mark unread")
                            : t("watchlists:alerts.actions.markRead", "Mark read")}
                        </Button>
                        {alert.status !== "dismissed" && (
                          <Button
                            loading={updatingAlertId === alert.id}
                            onClick={() => void updateAlertStatus(alert, "dismissed")}
                          >
                            {t("watchlists:alerts.actions.dismiss", "Dismiss")}
                          </Button>
                        )}
                      </div>
                    </div>
                  </article>
                )
              })
            )}
          </div>
          {alertsTotal > ALERTS_PAGE_SIZE && (
            <Pagination
              className="mt-4"
              current={alertsPage}
              pageSize={ALERTS_PAGE_SIZE}
              total={alertsTotal}
              showSizeChanger={false}
              showTotal={(total) =>
                t("watchlists:alerts.totalItems", "{{total}} alerts", { total, count: total })
              }
              onChange={setAlertsPage}
            />
          )}
        </section>
      )}

      {/* 2. Alert Rules sub-view */}
      {subView === "rules" && (
        <section
          className="rounded-lg border border-border bg-surface p-4"
          aria-label={t("watchlists:alerts.rulesTitle", "Content alert rules")}
          data-testid="watchlists-alerts-rules-section"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <h3 className="m-0 inline-flex items-center gap-2 text-base font-semibold text-text">
                <SlidersHorizontal className="h-4 w-4" />
                {t("watchlists:alerts.rulesTitle", "Content alert rules")}
              </h3>
              <p className="mt-1 max-w-3xl text-sm text-text-muted">
                {t(
                  "watchlists:alerts.monitoringDescription",
                  "Rules check new items as they are collected. Severity indicates importance and does not change the schedule. An inbox match does not confirm delivery. Pausing stops new matches until you enable the rule again."
                )}
              </p>
              <div className="flex flex-wrap gap-2">
                <Button disabled={dirty} onClick={() => setActiveTab("jobs")}>{t("watchlists:alerts.checkMonitors", "Check monitor schedules")}</Button>
                <Button disabled={dirty} onClick={() => setActiveTab("runs")}>{t("watchlists:alerts.checkActivity", "Review Activity")}</Button>
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button
                icon={<RefreshCw className="h-4 w-4" />}
                onClick={() => void reloadRules()}
                loading={rulesLoading}
              >
                {t("common:refresh", "Refresh")}
              </Button>
            </div>
          </div>

          {savedRule && savedRule.owner === selectedWatchlistId && (
            <p ref={receipt} tabIndex={-1} role="status" className="mt-3 break-words text-sm text-text">
              {t("watchlists:alerts.ruleSaved", "Rule saved · {{name}}", { name: savedRule.name })}
            </p>
          )}
          {ruleFormOwner === selectedWatchlistId && (
            <div
              className="mt-4 rounded-md border border-border bg-background p-3 text-text"
              ref={formRef}
              data-testid="watchlists-alert-rule-form"
            >
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-[minmax(0,1fr)_160px_minmax(0,1fr)_140px] [&>label]:min-w-0">
                <label className="text-sm font-medium text-text">
                  {t("watchlists:alerts.form.name", "Rule name")}
                  <Input
                    aria-label={t("watchlists:alerts.form.name", "Rule name")}
                    className="mt-1"
                    autoFocus
                    data-rule-name
                    maxLength={200}
                    aria-invalid={!!ruleFormError && !ruleForm.name.trim()}
                    aria-describedby={ruleFormError ? "rule-error" : undefined}
                    value={ruleForm.name}
                    placeholder={t("watchlists:alerts.form.namePlaceholder", "e.g., Critical CVE Watcher")}
                    onChange={(event) => updateRuleField("name", event.currentTarget.value)}
                  />
                </label>
                <label className="text-sm font-medium text-text">
                  {t("watchlists:alerts.form.kind", "Rule kind")}
                  <Select
                    aria-label={t("watchlists:alerts.form.kind", "Rule kind")}
                    className="mt-1 w-full"
                    value={ruleForm.rule_kind}
                    options={ruleKindOptions}
                    onChange={(value) =>
                      updateRuleField("rule_kind", value as WatchlistContentAlertRuleKind)
                    }
                  />
                </label>
                <label className="text-sm font-medium text-text">
                  {t("watchlists:alerts.form.matchMode", "Match mode")}
                  <Select
                    aria-label={t("watchlists:alerts.form.matchMode", "Match mode")}
                    className="mt-1 !h-auto min-h-8 w-full [&_.ant-select-content-value]:!whitespace-normal"
                    value={ruleForm.rule_kind === "regex" ? "regex" : ruleForm.match_mode}
                    aria-describedby="alert-match-description"
                    virtual={false}
                    optionRender={option => <span className="block whitespace-normal break-words">{option.label}</span>}
                    options={matchModeOptions}
                    disabled={ruleForm.rule_kind === "regex"}
                    onChange={(value) =>
                      updateRuleField("match_mode", value as WatchlistContentAlertMatchMode)
                    }
                  />
                  <span id="alert-match-description" className="mt-1 block whitespace-normal text-xs font-normal text-text">
                    {ruleForm.rule_kind !== "regex" && ruleForm.match_mode === "exact"
                      ? matchModeLabels.exact
                      : t("watchlists:alerts.caseHint", "Ignores case by default.")}
                  </span>
                </label>
                <label className="text-sm font-medium text-text">
                  {t("watchlists:alerts.form.severity", "Severity")}
                  <Select
                    aria-label={t("watchlists:alerts.form.severity", "Severity")}
                    className="mt-1 w-full"
                    value={ruleForm.severity}
                    options={severityOptions}
                    onChange={(value) =>
                      updateRuleField("severity", value as WatchlistContentAlertSeverity)
                    }
                  />
                </label>
              </div>
              <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(220px,320px)]">
                <label className="text-sm font-medium text-text">
                  {t("watchlists:alerts.form.pattern", "Pattern")}
                  <Input
                    data-rule-pattern
                    aria-label={t("watchlists:alerts.form.pattern", "Pattern")}
                    className="mt-1"
                    id="watchlists-alert-pattern"
                    maxLength={1000}
                    aria-invalid={!!regexValidationError || (!!ruleFormError && !ruleForm.pattern.trim())}
                    aria-describedby={regexValidationError ? "rule-regex-error rule-help" : ruleFormError ? "rule-error rule-help" : "rule-help"}
                    value={ruleForm.pattern}
                    placeholder={activeGuidance.placeholder}
                    status={regexValidationError ? "error" : undefined}
                    onChange={(event) => updateRuleField("pattern", event.currentTarget.value)}
                  />
                </label>
                <label className="text-sm font-medium text-text">
                  {t("watchlists:alerts.form.sourceTags", "Source tags")}
                  <Select
                    mode="tags"
                    aria-label={t("watchlists:alerts.form.sourceTags", "Source tags")}
                    className="mt-1 w-full"
                    value={ruleForm.sourceTags}
                    options={availableSourceTagOptions}
                    placeholder={t("watchlists:alerts.form.sourceTagsPlaceholder", "advisory, cti")}
                    onChange={(value) => updateRuleField("sourceTags", normalizeSourceTags(value))}
                  />
                </label>
              </div>

              <p id="rule-help" className="mt-2 text-sm text-text-muted">
                {t("watchlists:alerts.matchHelp", "Entity and Classification are text labels. Regex in either field activates regular expressions. Contains and Regex ignore case by default. Matching joins title, summary, content, URL and item tags with line breaks. Separate feed tags with commas to allow any one of them.")}
              </p>
              <FixedScope scope={ruleForm.constraints} />
              {!ruleForm.pattern && ruleForm.id == null && (
                <div className="flex flex-wrap gap-2">
                  {["release notes", "security update", "public consultation"].map(phrase => (
                    <Button key={phrase} onClick={() => setRuleForm(current => ({
                      ...current, name: current.name || phrase, pattern: phrase, rule_kind: "keyword", match_mode: "contains"
                    }))}>{phrase}</Button>
                  ))}
                </div>
              )}
              {!ruleSaving && <RuleAssistant key={ruleForm.id ?? "new"} onApply={phrase => {
                setRuleForm(current => ({
                  ...current, name: current.name.trim() ? current.name : phrase,
                  rule_kind: "keyword", match_mode: "contains", pattern: phrase
                }))
                setRuleFormError(null)
                document.getElementById("watchlists-alert-pattern")?.focus()
              }} />}
              {/* Inline live pattern tester */}
              <div className="mt-3 rounded-md border border-border bg-surface/60 p-2.5">
                <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                  <label className="flex-1 text-xs font-medium text-text-muted">
                    {t("watchlists:alerts.form.testSampleLabel", "Test pattern against sample text")}
                    <Input
                      size="small"
                      className="mt-1"
                      aria-label={t("watchlists:alerts.form.testSampleLabel", "Test pattern against sample text")}
                      value={ruleTestSample}
                      onChange={(event) => setRuleTestSample(event.currentTarget.value)}
                      placeholder={t(
                        "watchlists:alerts.form.testSamplePlaceholder",
                        "Paste a sample headline or snippet to preview matches..."
                      )}
                      data-testid="watchlists-alert-rule-test-input"
                    />
                  </label>
                  <div className="shrink-0 pt-4 sm:pt-5" data-testid="watchlists-alert-rule-test-result">
                    {regexValidationError ? (
                      <Badge variant="danger" size="sm">
                        {t("watchlists:alerts.form.invalidRegexBadge", "Invalid regex")}
                      </Badge>
                    ) : ruleTestSample.trim() && ruleForm.pattern.trim() ? (
                      sampleTestResult.matched ? (
                        <Badge variant="success" size="sm">
                          {t("watchlists:alerts.form.sampleMatched", "Matches: {{match}}", {
                            match: sampleTestResult.matchText || ruleForm.pattern.trim()
                          })}
                        </Badge>
                      ) : (
                        <Badge variant="secondary" size="sm">
                          {t("watchlists:alerts.form.sampleNoMatch", "No match")}
                        </Badge>
                      )
                    ) : null}
                  </div>
                </div>
              </div>

              <RuleTrial key={JSON.stringify(draft)} watchlistId={selectedWatchlistId} draft={draft} />
              <div className="mt-3 flex flex-wrap items-center gap-2 text-sm">
                <Button onClick={() => updateRuleField("snoozeUntil", snooze ? null : new Date(Date.now() + 86400000).toISOString())}>
                  {snooze ? t("watchlists:alerts.resume", "Resume notifications") : t("watchlists:alerts.snooze", "Snooze for 24 hours")}
                </Button>
                {snooze && t("watchlists:alerts.until", "Notifications muted until {{time}}", { time: formatTimestamp(snooze) })}
                {t("watchlists:alerts.muteHint", "Save to apply. Matches still appear in the inbox during snooze.")}
              </div>
              <ExpiryInput
                value={ruleForm.expiresUtc ?? storedExpiry(ruleForm.metadata)?.toISOString().slice(0, 16) ?? ""}
                onChange={value => updateRuleField("expiresUtc", value)}
              />
              {regexValidationError && (
                <div
                  className="mt-2 text-sm text-danger"
                  role="alert"
                  id="rule-regex-error"
                  data-testid="watchlists-alert-rule-regex-error"
                >
                  {t("watchlists:alerts.validation.invalidRegex", "Invalid regular expression: {{reason}}", {
                    reason: regexValidationError
                  })}
                </div>
              )}
              {ruleFormError && !regexValidationError && (
                <div id="rule-error" className="mt-2 text-sm text-danger" role="alert">
                  {ruleFormError}
                </div>
              )}
              {ruleDraft}
              <div className="mt-3 flex flex-wrap gap-2">
                <Button
                  type="primary"
                  onClick={() => void saveRule()}
                  loading={ruleSaving}
                  disabled={Boolean(regexValidationError)}
                >
                  {t("watchlists:alerts.saveRule", "Save rule")}
                </Button>
                <Button disabled={ruleSaving} onClick={cancelRule}>
                  {t("common:cancel", "Cancel")}
                </Button>
              </div>
            </div>
          )}

          {/* Rules search, filters & bulk enable/disable */}
          <div className="mt-4 grid gap-2 lg:grid-cols-[minmax(180px,1fr)_150px_150px_150px]">
            <Input
              aria-label={t("watchlists:alerts.filters.searchRules", "Search rules")}
              placeholder={t("watchlists:alerts.filters.searchRules", "Search rules...")}
              value={ruleSearchText}
              onChange={(event) => setRuleSearchText(event.currentTarget.value)}
              data-testid="watchlists-alerts-rules-search"
            />
            <Select
              aria-label={t("watchlists:alerts.filters.ruleSeverity", "Filter rules by severity")}
              value={ruleSeverityFilter}
              options={[
                { value: "all", label: t("watchlists:alerts.filters.allSeverity", "All severity") },
                ...severityOptions
              ]}
              onChange={(value) => setRuleSeverityFilter(value as SeverityFilter)}
            />
            <Select
              aria-label={t("watchlists:alerts.filters.ruleKind", "Filter rules by kind")}
              value={ruleKindFilter}
              options={[
                { value: "all", label: t("watchlists:alerts.filters.allKinds", "All kinds") },
                ...ruleKindOptions
              ]}
              onChange={(value) => setRuleKindFilter(value as RuleKindFilter)}
            />
            <Select
              aria-label={t("watchlists:alerts.filters.ruleState", "Filter rules by state")}
              value={ruleEnabledFilter}
              options={[
                { value: "all", label: t("watchlists:alerts.filters.allStates", "All states") },
                { value: "enabled", label: t("watchlists:alerts.enabled", "Enabled") },
                { value: "disabled", label: t("watchlists:alerts.disabled", "Disabled") }
              ]}
              onChange={(value) => setRuleEnabledFilter(value as RuleEnabledFilter)}
            />
          </div>

          {filteredRules.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-background px-3 py-2">
              <Checkbox
                checked={allRulesSelected}
                indeterminate={someRulesSelected}
                onChange={(event) =>
                  setSelectedRuleIds(
                    event.target.checked ? filteredRules.map((entry) => entry.id) : []
                  )
                }
                data-testid="watchlists-alerts-rules-select-all"
              >
                {selectedRuleIds.length > 0
                  ? t("watchlists:alerts.bulkSelectedCount", "{{count}} selected", {
                      count: selectedRuleIds.length
                    })
                  : t("watchlists:alerts.selectAllRules", "Select rules")}
              </Checkbox>
              {selectedRuleIds.length > 0 && (
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    size="small"
                    loading={bulkRulesUpdating}
                    onClick={() => void bulkToggleRules(true)}
                    data-testid="watchlists-alerts-rules-bulk-enable"
                  >
                    {t("watchlists:alerts.actions.enableSelected", "Enable selected")}
                  </Button>
                  <Button
                    size="small"
                    loading={bulkRulesUpdating}
                    onClick={() => void bulkToggleRules(false)}
                    data-testid="watchlists-alerts-rules-bulk-disable"
                  >
                    {t("watchlists:alerts.actions.disableSelected", "Disable selected")}
                  </Button>
                </div>
              )}
            </div>
          )}

          <div className="mt-4 grid gap-2">
            {filteredRules.length === 0 && !rulesLoading && !rulesQuery.isError ? (
              <Empty
                image={Empty.PRESENTED_IMAGE_SIMPLE}
                description={
                  rules.length === 0
                    ? t("watchlists:alerts.emptyRules", "No content alert rules yet.")
                    : t("watchlists:alerts.emptyFilteredRules", "No rules match these filters.")
                }
              />
            ) : (
              filteredRules.map((rule) => {
                const isSelected = selectedRuleIdSet.has(rule.id)
                const expiry = storedExpiry(rule.metadata)
                const expired = expiry != null && expiry.getTime() <= now
                return (
                  <div
                    key={rule.id}
                    className={`flex flex-col gap-3 rounded-md border p-3 md:flex-row md:items-start md:justify-between ${
                      isSelected ? "border-primary bg-primary/5" : "border-border bg-background"
                    }`}
                    data-testid={`watchlists-alert-rule-${rule.id}`}
                  >
                    <div className="flex min-w-0 items-start gap-3">
                      <div className="pt-0.5">
                        <Checkbox
                          checked={isSelected}
                          aria-label={t("watchlists:alerts.selectRuleAria", "Select rule {{name}}", {
                            name: rule.name
                          })}
                          onChange={(event) => {
                            setSelectedRuleIds((prev) =>
                              event.target.checked
                                ? Array.from(new Set([...prev, rule.id]))
                                : prev.filter((id) => id !== rule.id)
                            )
                          }}
                        />
                      </div>
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-medium text-text">{rule.name}</span>
                          <Badge variant={alertSeverityBadgeVariant(rule.severity)} size="sm">
                            {severityLabels[rule.severity]}
                          </Badge>
                          <Badge variant="secondary" size="sm">
                            {ruleKindLabels[rule.rule_kind]}
                          </Badge>
                          <Badge variant="secondary" size="sm" outline>
                            {matchModeLabels[rule.rule_kind === "regex" ? "regex" : rule.match_mode]}
                          </Badge>
                          {snoozeValue(rule.metadata) && <Badge variant="secondary" size="sm">{t("watchlists:alerts.until", "Notifications muted until {{time}}", { time: formatTimestamp(snoozeValue(rule.metadata)) })}</Badge>}
                          {expiry && <RuleExpiry value={expiry} expired={expired} />}
                          {!rule.enabled && (
                            <Badge variant="secondary" size="sm">
                              {t("watchlists:alerts.disabled", "Disabled")}
                            </Badge>
                          )}
                        </div>
                        <div className="mt-1 break-words text-sm text-text-muted">
                          {rule.pattern}
                        </div>
                        <FixedScope scope={rule.source_constraints} />
                        {Array.isArray(rule.source_constraints?.source_tags) &&
                          rule.source_constraints.source_tags.length > 0 && (
                            <div className="mt-2 flex flex-wrap gap-1 text-xs text-text-muted">
                              {rule.source_constraints.source_tags.map((tag) => (
                                <Badge key={tag} variant="secondary" size="sm" outline>
                                  {tag}
                                </Badge>
                              ))}
                            </div>
                          )}
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <Button onClick={() => {
                        setSelectedRule(rule)
                        setSourceFilter("all")
                        setSeverityFilter("all")
                        setStatusFilter("all")
                        setSearchText("")
                        setAlertsPage(1)
                        setAlertsItemFilter?.(null)
                        setAlertsRuleFilter?.(null)
                        setSubView("inbox")
                        requestAnimationFrame(() => document.getElementById("watchlist-alert-history")?.focus())
                      }}>{t("watchlists:alerts.history", "Match history")}</Button>
                      <Tooltip
                        title={t(
                          "watchlists:alerts.enabledTooltip",
                          "Enable or pause this content alert rule"
                        )}
                      >
                        <Switch
                          aria-label={t("watchlists:alerts.toggleRuleAria", "Toggle rule {{name}}", {
                            name: rule.name
                          })}
                          disabled={expired}
                          checked={rule.enabled && !expired}
                          onChange={(checked) => void toggleRule(rule, checked)}
                        />
                      </Tooltip>
                      <Button
                        icon={<Edit2 className="h-4 w-4" />}
                        aria-label={t("watchlists:alerts.editRuleAria", "Edit rule {{name}}", {
                          name: rule.name
                        })}
                        disabled={dirty}
                        onClick={event => { opener.current = event.currentTarget; openEditRule(rule) }}
                      >
                        {t("common:edit", "Edit")}
                      </Button>
                      <Button
                        icon={<Trash2 className="h-4 w-4" />}
                        aria-label={t("watchlists:alerts.deleteRuleAria", "Delete rule {{name}}", {
                          name: rule.name
                        })}
                        danger
                        onClick={() => void deleteRule(rule)}
                      >
                        {t("common:delete", "Delete")}
                      </Button>
                    </div>
                  </div>
                )
              })
            )}
          </div>
          <WatchlistsCatalogPagination
            label={t("watchlists:catalog.rulePages", "Rule pages")}
            {...catalog.pagination}
          />
        </section>
      )}

      {/* 3. Tracked Topics (Claim Clusters) sub-view scoped to active Watchlist */}
      {subView === "topics" && (
        <section
          className="rounded-lg border border-border bg-surface p-4"
          aria-label={t("watchlists:alerts.subViews.topics", "Tracked topics")}
          data-testid="watchlists-alerts-topics-section"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <h3 className="m-0 inline-flex items-center gap-2 text-base font-semibold text-text">
                <Sparkles className="h-4 w-4" />
                {t("watchlists:settings.clusters.trackedTopicsTitle", "Tracked topics")}
              </h3>
              <p className="mt-1 max-w-3xl text-sm text-text-muted">
                {t(
                  "watchlists:settings.clusters.help",
                  "A tracked topic groups similar statements found across your feeds. Turn a tracked topic on for a monitor to include it in that monitor's briefings."
                )}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <a
                href="/notifications"
                onClick={handleOpenNotifications}
                className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background px-3 py-1.5 text-sm font-medium text-primary hover:bg-surface-hover"
                data-testid="alerts-topics-notifications-link"
              >
                <Bell className="h-4 w-4" aria-hidden="true" />
                {t("watchlists:settings.notificationsLink", "Notification preferences")}
              </a>
              <Button
                icon={<RefreshCw className="h-4 w-4" />}
                onClick={() => void topicClustersQuery.refetch()}
                loading={topicClustersQuery.isFetching}
              >
                {t("common:refresh", "Refresh")}
              </Button>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <Select
              data-testid="alerts-topics-monitor-select"
              aria-label={t("watchlists:settings.clusters.jobPlaceholder", "Select monitor")}
              placeholder={t("watchlists:settings.clusters.jobPlaceholder", "Select monitor")}
              value={selectedTopicJobId ?? undefined}
              onChange={(value: number | string | null | undefined) => {
                const parsed = value == null || value === "" ? null : Number(value)
                setTopicMonitorSelection(parsed != null && Number.isFinite(parsed) ? parsed : null)
              }}
              onClear={() => setTopicMonitorSelection(null)}
              loading={topicJobsQuery.isFetching}
              allowClear
              className="w-60"
              options={topicJobs.map((job) => ({ label: job.name, value: job.id }))}
            />
            <Input
              data-testid="alerts-topics-search"
              aria-label={t("watchlists:settings.clusters.searchPlaceholder", "Search tracked topics")}
              placeholder={t("watchlists:settings.clusters.searchPlaceholder", "Search tracked topics")}
              value={topicSearch}
              onChange={(event) => setTopicSearch(event.currentTarget.value)}
              className="w-64"
            />
          </div>

          {!selectedTopicJobId && (
            <Alert
              className="mt-3"
              variant="info"
              title={t(
                "watchlists:settings.clusters.selectJob",
                "Choose a monitor to turn tracked topics on or off."
              )}
            />
          )}

          <div className="mt-4 grid gap-2">
            {topicClustersQuery.isError ? (
              <Alert
                variant="warning"
                title={
                  topicClustersQuery.error?.message ||
                  t("watchlists:settings.clusters.fetchError", "Failed to load tracked topics")
                }
              />
            ) : topicClustersQuery.isFetching && topicClusters.length === 0 ? (
              <Skeleton active paragraph={{ rows: 3 }} />
            ) : topicClusters.length === 0 ? (
              <Empty
                image={Empty.PRESENTED_IMAGE_SIMPLE}
                description={t(
                  "watchlists:settings.clusters.empty",
                  "No tracked topics yet. They appear as your monitors collect updates."
                )}
              />
            ) : (
              topicClusters.map((cluster) => {
                const label = cluster.summary || cluster.canonical_claim_text || `#${cluster.id}`
                return (
                  <div
                    key={cluster.id}
                    className="flex items-start justify-between gap-3 rounded-md border border-border bg-background p-3"
                    data-testid={`alerts-topic-row-${cluster.id}`}
                  >
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-text">{label}</div>
                      <div className="mt-1 flex flex-wrap gap-3 text-xs text-text-muted">
                        <span>
                          {t("watchlists:settings.clusters.idLabel", "ID {{id}}", { id: cluster.id })}
                        </span>
                        <span>
                          {t("watchlists:settings.clusters.columns.members", "Members")}:{" "}
                          {cluster.member_count ?? "-"}
                        </span>
                        <span>
                          {t("watchlists:settings.clusters.columns.updated", "Updated")}:{" "}
                          {cluster.updated_at ? formatRelativeTime(cluster.updated_at, t) : "-"}
                        </span>
                      </div>
                    </div>
                    <Switch
                      size="small"
                      checked={subscribedTopicIds.has(cluster.id)}
                      onChange={(checked) => void handleToggleTopicSubscription(cluster, checked)}
                      disabled={!selectedTopicJobId}
                      loading={updatingTopicIds.includes(cluster.id)}
                      aria-label={t(
                        "watchlists:settings.clusters.toggleAria",
                        "Toggle subscription for {{cluster}}",
                        { cluster: label }
                      )}
                      checkedChildren={t("common:yes", "Yes")}
                      unCheckedChildren={t("common:no", "No")}
                    />
                  </div>
                )
              })
            )}
          </div>
        </section>
      )}
    </div>
  )
}
