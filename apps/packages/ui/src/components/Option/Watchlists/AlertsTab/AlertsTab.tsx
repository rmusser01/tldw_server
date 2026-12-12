import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Button, Empty, Input, Modal, Pagination, Select, Switch, Tag, Tooltip, message } from "antd"
import {
  BellRing,
  CheckCircle2,
  Edit2,
  ExternalLink,
  Plus,
  RefreshCw,
  Trash2,
  XCircle
} from "lucide-react"
import { useTranslation } from "react-i18next"
import {
  createWatchlistContentAlertRule,
  deleteWatchlistContentAlertRule,
  fetchWatchlistContentAlertRules,
  fetchWatchlistContentAlerts,
  fetchWatchlistSources,
  updateWatchlistContentAlert,
  updateWatchlistContentAlertRule
} from "@/services/watchlists"
import { useWatchlistsCatalog, WatchlistsCatalogPagination } from "../shared/WatchlistsCatalog"
import { useWatchlistDraftGuard } from "../shared/useWatchlistDraftGuard"
import { ExpiryInput, NotificationOutcome, RuleExpiry, storedExpiry } from "./AlertLifecycle"
import { RuleAssistant } from "./RuleAssistant"
import { useWatchlistDraft } from "../shared/useWatchlistDraft"
import { RuleTrial } from "./RuleTrial"
import { Alert } from "@/components/ui/primitives"
import { useInvalidateWatchlists, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useDebounce } from "@/hooks/useDebounce"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { useWatchlistsStore } from "@/store/watchlists"
import type {
  WatchlistContentAlert,
  WatchlistContentAlertMatchMode,
  WatchlistContentAlertRule,
  WatchlistContentAlertRuleCreate,
  WatchlistContentAlertRuleKind,
  WatchlistContentAlertSeverity,
  WatchlistContentAlertStatus
} from "@/types/watchlists"

type AlertStatusFilter = WatchlistContentAlertStatus | "all"
type SeverityFilter = WatchlistContentAlertSeverity | "all"
const ALERTS_PAGE_SIZE = 50
const ALERTS_FILTER_DEBOUNCE_MS = 300
const EMPTY_RULES: WatchlistContentAlertRule[] = []
const EMPTY_ALERTS: WatchlistContentAlert[] = []

interface RuleFormState {
  id: number | null
  name: string
  rule_kind: WatchlistContentAlertRuleKind
  match_mode: WatchlistContentAlertMatchMode
  pattern: string
  severity: WatchlistContentAlertSeverity
  sourceTagsText: string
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
  sourceTagsText: ""
}

const RULE_KIND_OPTIONS: Array<{ value: WatchlistContentAlertRuleKind; label: string }> = [
  { value: "keyword", label: "Keyword" },
  { value: "descriptor", label: "Descriptor" },
  { value: "classification", label: "Classification" },
  { value: "entity", label: "Entity" },
  { value: "ioc", label: "IOC" },
  { value: "cve", label: "CVE" },
  { value: "regex", label: "Regex" }
]

const MATCH_MODE_OPTIONS: Array<{ value: WatchlistContentAlertMatchMode; label: string }> = [
  { value: "contains", label: "Contains" },
  { value: "exact", label: "Entire combined text, case-sensitive" },
  { value: "regex", label: "Regex" }
]

const SEVERITY_OPTIONS: Array<{ value: WatchlistContentAlertSeverity; label: string }> = [
  { value: "info", label: "Info" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
  { value: "critical", label: "Critical" }
]

const STATUS_OPTIONS: Array<{ value: AlertStatusFilter; label: string }> = [
  { value: "unread", label: "Unread" },
  { value: "read", label: "Read" },
  { value: "dismissed", label: "Dismissed" },
  { value: "all", label: "All" }
]

const toCsv = (values: unknown): string => {
  if (!Array.isArray(values)) return ""
  return values.map((value) => String(value).trim()).filter(Boolean).join(", ")
}

const toSourceTags = (value: string): string[] =>
  value
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean)

const getScope = (form: RuleFormState) => {
  if (form.sourceTagsText === toCsv(form.constraints?.source_tags)) return form.constraints
  const scope = { ...form.constraints }
  const tags = toSourceTags(form.sourceTagsText)
  if (tags.length) scope.source_tags = tags
  else delete scope.source_tags
  return Object.keys(scope).length ? scope : null
}

const draftRule = (form: RuleFormState): WatchlistContentAlertRuleCreate => ({
  name: form.name.trim(),
  pattern: form.pattern.trim(),
  rule_kind: form.rule_kind,
  match_mode: form.match_mode,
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

const severityColor = (severity: WatchlistContentAlertSeverity): string => {
  if (severity === "critical") return "red"
  if (severity === "high") return "volcano"
  if (severity === "medium") return "orange"
  if (severity === "low") return "blue"
  return "default"
}

export const AlertsTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const exactHint = t("watchlists:alerts.exactHint", "Entire combined text, case-sensitive")
  const matchModes = MATCH_MODE_OPTIONS.map(mode => mode.value === "exact" ? { ...mode, label: exactHint } : mode)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const setActiveTab = useWatchlistsStore(s => s.setActiveTab)
  const alertSeed = useWatchlistsStore(s => s.alertSeed)
  const setAlertSeed = useWatchlistsStore(s => s.setAlertSeed)
  const invalidateWatchlists = useInvalidateWatchlists()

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
  const [ruleFormError, setRuleFormError] = useState<string | null>(null)
  const [statusFilter, setStatusFilter] = useState<AlertStatusFilter>("unread")
  const [severityFilter, setSeverityFilter] = useState<SeverityFilter>("all")
  const [selectedRule, setSelectedRule] = useState<WatchlistContentAlertRule | null>(null)
  const activeRule = selectedRule?.watchlist_id === selectedWatchlistId ? selectedRule : null
  const ruleFilter = activeRule ? String(activeRule.id) : "all"
  const [sourceFilter, setSourceFilter] = useState("all")
  const [searchText, setSearchText] = useState("")
  const [alertsPage, setAlertsPage] = useState(1)
  const [updatingAlertId, setUpdatingAlertId] = useState<number | null>(null)
  const debouncedSearchText = useDebounce(searchText, ALERTS_FILTER_DEBOUNCE_MS)

  const alertParams = {
    status: statusFilter === "all" ? undefined : statusFilter,
    severity: severityFilter === "all" ? undefined : severityFilter,
    rule_id: ruleFilter === "all" ? undefined : Number(ruleFilter),
    source_id: sourceFilter === "all" ? undefined : Number(sourceFilter),
    q: debouncedSearchText.trim() || undefined,
    page: alertsPage,
    size: ALERTS_PAGE_SIZE
  }
  const catalog = useWatchlistsCatalog(
    "alert-rules", selectedWatchlistId,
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
  const alerts = Array.isArray(alertsQuery.data?.items) ? alertsQuery.data.items : EMPTY_ALERTS
  const alertsTotal = Number(alertsQuery.data?.total || 0)
  const error = alertsQuery.isError
    ? t("watchlists:alerts.loadAlertsError", "Failed to load content alerts")
    : rulesQuery.isError
      ? t("watchlists:alerts.loadRulesError", "Failed to load content alert rules")
      : null

  const retryFailedLoads = async () => {
    if (selectedWatchlistId == null || !error) return
    const retrying = { watchlistId: selectedWatchlistId, title: error }
    setRetryError(retrying)
    await Promise.all([reloadRules(), reloadAlerts()])
    setRetryError((current) => current === retrying ? null : current)
  }

  useEffect(() => {
    setAlertsPage(1)
  }, [debouncedSearchText, sourceFilter, ruleFilter, selectedWatchlistId, severityFilter, statusFilter])

  useEffect(() => {
    setSavedRule(null)
    editorSession.current = null
    setRuleFormOwner(null)
    setRuleSaving(false)
    setSelectedRule(null)
  }, [selectedWatchlistId])

  const ruleNames = useMemo(() => {
    const names = new Map(catalog.first.data?.items.map(rule => [rule.id, rule.name]))
    if (activeRule) names.set(activeRule.id, activeRule.name)
    for (const rule of rules) names.set(rule.id, rule.name)
    return names
  }, [activeRule, catalog.first.data, rules])

  const ruleOptions = useMemo(() => {
    const items = activeRule && !rules.some(rule => rule.id === activeRule.id) ? [activeRule, ...rules] : rules
    return [
      { value: "all", label: t("watchlists:alerts.filters.allRules", "All rules") },
      ...items.map(rule => ({ value: String(rule.id), label: rule.name }))
    ]
  }, [activeRule, rules, t])

  const updateRuleField = <K extends keyof RuleFormState>(field: K, value: RuleFormState[K]) => {
    setRuleFormError(null)
    setRuleForm(current => ({ ...current, [field]: value }))
  }

  const openCreateRule = useCallback(() => {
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
    openCreateRule()
    setRuleForm({
      ...DEFAULT_RULE_FORM,
      name: alertSeed.title.slice(0, 200),
      pattern: alertSeed.title.slice(0, 1000),
      constraints: { source_ids: [alertSeed.sourceId] }
    })
    setAlertSeed(null)
  }, [alertSeed, openCreateRule, selectedWatchlistId, setAlertSeed])

  const openEditRule = useCallback((rule: WatchlistContentAlertRule) => {
    const form = {
      id: rule.id,
      name: rule.name,
      rule_kind: rule.rule_kind,
      match_mode: rule.match_mode,
      pattern: rule.pattern,
      severity: rule.severity,
      metadata: rule.metadata,
      constraints: rule.source_constraints,
      sourceTagsText: toCsv(rule.source_constraints?.source_tags)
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
    recordId: ruleForm.id ?? ruleForm.constraints?.source_ids?.join(",") ?? "new",
    busy: ruleSaving,
    getDraft: () => ({
      name: ruleForm.name, pattern: ruleForm.pattern, severity: ruleForm.severity,
      rule_kind: ruleForm.rule_kind, match_mode: ruleForm.match_mode,
      sourceTagsText: ruleForm.sourceTagsText, expiresUtc: ruleForm.expiresUtc
    }),
    restore: ({ name, pattern, severity, rule_kind, match_mode, sourceTagsText, expiresUtc }) => {
      if (typeof name !== "string" || name.length > 200 || typeof pattern !== "string" ||
          pattern.length > 1000 || typeof sourceTagsText !== "string" ||
          !RULE_KIND_OPTIONS.some(option => option.value === rule_kind) ||
          !MATCH_MODE_OPTIONS.some(option => option.value === match_mode) ||
          !SEVERITY_OPTIONS.some(option => option.value === severity) ||
          (expiresUtc !== undefined && (typeof expiresUtc !== "string" ||
            (expiresUtc && !/^\d{4}-\d\d-\d\dT\d\d:\d\d$/.test(expiresUtc))))) return false
      setRuleForm(current => ({
        ...current, name, pattern, severity, rule_kind, match_mode, sourceTagsText, expiresUtc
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

  const toggleRule = useCallback(async (rule: WatchlistContentAlertRule, enabled: boolean) => {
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
  }, [invalidateWatchlists, selectedWatchlistId, t])

  const deleteRule = useCallback(async (rule: WatchlistContentAlertRule) => {
    if (selectedWatchlistId == null) return
    Modal.confirm({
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
          setSelectedRule(current => current?.watchlist_id === selectedWatchlistId && current.id === rule.id ? null : current)
          await invalidateWatchlists("alert-rules", "alerts")
          message.success(t("watchlists:alerts.deleteSuccess", "Content alert rule deleted."))
        } catch (err) {
          console.error("Failed to delete content alert rule:", err)
          message.error(t("watchlists:alerts.deleteError", "Failed to delete content alert rule."))
        }
      }
    })
  }, [invalidateWatchlists, selectedWatchlistId, t])

  const updateAlertStatus = useCallback(async (alert: WatchlistContentAlert, status: WatchlistContentAlertStatus) => {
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
  }, [invalidateWatchlists, selectedWatchlistId, t])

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
  const visibleError = error ?? (retryError?.watchlistId === selectedWatchlistId && (rulesLoading || alertsLoading)
    ? retryError.title
    : null)

  return (
    <div className="space-y-4" data-testid="watchlists-alerts-tab">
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

      <section className="rounded-lg border border-border bg-surface p-4" aria-label={t("watchlists:alerts.rulesTitle", "Content alert rules")}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="m-0 text-base font-semibold text-text">
            {t("watchlists:alerts.rulesTitle", "Content alert rules")}
          </h3>
          <div className="flex flex-wrap gap-2">
            <Button type="primary" icon={<Plus className="h-4 w-4" />} disabled={dirty} onClick={event => { opener.current = event.currentTarget; openCreateRule() }}>
              {t("watchlists:alerts.createRule", "Create rule")}
            </Button>
            <Button icon={<RefreshCw className="h-4 w-4" />} onClick={() => void reloadRules()} loading={rulesLoading}>
              {t("common:refresh", "Refresh")}
            </Button>
          </div>
        </div>
        <div className="mt-2 space-y-2">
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

        {savedRule && savedRule.owner === selectedWatchlistId && (
          <p ref={receipt} tabIndex={-1} role="status" className="mt-3 break-words text-sm text-text">
            {t("watchlists:alerts.ruleSaved", "Rule saved · {{name}}", { name: savedRule.name })}
          </p>
        )}
        {ruleFormOwner === selectedWatchlistId && (
          <div className="mt-4 rounded-md border border-border bg-background p-3 text-text" data-testid="watchlists-alert-rule-form">
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-[minmax(0,1fr)_160px_minmax(240px,1fr)_140px]">
              <label className="text-sm font-medium text-text">
                {t("watchlists:alerts.form.name", "Rule name")}
                <Input
                  autoFocus
                  aria-label={t("watchlists:alerts.form.name", "Rule name")}
                  className="mt-1"
                  maxLength={200}
                  aria-invalid={!!ruleFormError && !ruleForm.name.trim()}
                  aria-describedby={ruleFormError ? "rule-error" : undefined}
                  value={ruleForm.name}
                  onChange={event => updateRuleField("name", event.currentTarget.value)}
                />
              </label>
              <label className="text-sm font-medium text-text">
                {t("watchlists:alerts.form.kind", "Rule kind")}
                <Select
                  aria-label={t("watchlists:alerts.form.kind", "Rule kind")}
                  className="mt-1 w-full"
                  value={ruleForm.rule_kind}
                  options={RULE_KIND_OPTIONS}
                  onChange={value => updateRuleField("rule_kind", value as WatchlistContentAlertRuleKind)}
                />
              </label>
              <label className="text-sm font-medium text-text">
                {t("watchlists:alerts.form.matchMode", "Match mode")}
                <Select
                  aria-label={t("watchlists:alerts.form.matchMode", "Match mode")}
                  className="mt-1 w-full"
                  disabled={ruleForm.rule_kind === "regex"}
                  value={ruleForm.rule_kind === "regex" ? "regex" : ruleForm.match_mode}
                  aria-describedby="alert-match-description"
                  virtual={false}
                  optionRender={option => <span className="block whitespace-normal break-words">{option.label}</span>}
                  options={matchModes}
                  onChange={value => updateRuleField("match_mode", value as WatchlistContentAlertMatchMode)}
                />
                <span id="alert-match-description" className="mt-1 block whitespace-normal text-xs font-normal text-text">
                  {ruleForm.rule_kind !== "regex" && ruleForm.match_mode === "exact"
                    ? exactHint
                    : t("watchlists:alerts.caseHint", "Ignores case by default.")}
                </span>
              </label>
              <label className="text-sm font-medium text-text">
                {t("watchlists:alerts.form.severity", "Severity")}
                <Select
                  aria-label={t("watchlists:alerts.form.severity", "Severity")}
                  className="mt-1 w-full"
                  value={ruleForm.severity}
                  options={SEVERITY_OPTIONS}
                  onChange={value => updateRuleField("severity", value as WatchlistContentAlertSeverity)}
                />
              </label>
            </div>
            <div className="mt-3 grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(220px,320px)]">
              <label className="text-sm font-medium text-text">
                {t("watchlists:alerts.form.pattern", "Pattern")}
                <Input
                  aria-label={t("watchlists:alerts.form.pattern", "Pattern")}
                  className="mt-1"
                  id="watchlists-alert-pattern"
                  maxLength={1000}
                  aria-invalid={!!ruleFormError && !ruleForm.pattern.trim()}
                  aria-describedby={ruleFormError ? "rule-error rule-help" : "rule-help"}
                  value={ruleForm.pattern}
                  onChange={event => updateRuleField("pattern", event.currentTarget.value)}
                />
              </label>
              <label className="text-sm font-medium text-text">
                {t("watchlists:alerts.form.sourceTags", "Source tags")}
                <Input
                  aria-label={t("watchlists:alerts.form.sourceTags", "Source tags")}
                  className="mt-1"
                  value={ruleForm.sourceTagsText}
                  onChange={event => updateRuleField("sourceTagsText", event.currentTarget.value)}
                  placeholder={t("watchlists:alerts.form.sourceTagsPlaceholder", "advisory, cti")}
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
            {ruleFormError && (
              <div role="alert" id="rule-error" className="mt-2 text-sm text-danger">{ruleFormError}</div>
            )}
            {ruleDraft}
            <div className="mt-3 flex flex-wrap gap-2">
              <Button type="primary" onClick={() => void saveRule()} loading={ruleSaving}>
                {t("watchlists:alerts.saveRule", "Save rule")}
              </Button>
              <Button disabled={ruleSaving} onClick={cancelRule}>
                {t("common:cancel", "Cancel")}
              </Button>
            </div>
          </div>
        )}

        <div className="mt-4 grid gap-2">
          {rules.length === 0 && !rulesLoading && !rulesQuery.isError ? (
            <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={t("watchlists:alerts.emptyRules", "No content alert rules yet.")} />
          ) : (
            rules.map((rule) => {
              const expiry = storedExpiry(rule.metadata)
              const expired = expiry != null && expiry.getTime() <= now
              return (
                <div
                  key={rule.id}
                  className="flex flex-col gap-3 rounded-md border border-border bg-background p-3 md:flex-row md:items-start md:justify-between"
                >
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-medium text-text">{rule.name}</span>
                      <Tag color={severityColor(rule.severity)}>{rule.severity}</Tag>
                      <Tag>{rule.rule_kind}</Tag>
                      <Tag>{rule.rule_kind === "regex" ? "regex" : matchModes.find(mode => mode.value === rule.match_mode)?.label}</Tag>
                      {snoozeValue(rule.metadata) && <Tag>{t("watchlists:alerts.until", "Notifications muted until {{time}}", { time: formatTimestamp(snoozeValue(rule.metadata)) })}</Tag>}
                      {expiry && <RuleExpiry value={expiry} expired={expired} />}
                      {!rule.enabled && <Tag>{t("watchlists:alerts.disabled", "Disabled")}</Tag>}
                    </div>
                    <div className="mt-1 break-words text-sm text-text-muted">{rule.pattern}</div>
                    <FixedScope scope={rule.source_constraints} />
                    {Array.isArray(rule.source_constraints?.source_tags) && rule.source_constraints.source_tags.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1 text-xs text-text-muted">
                        {rule.source_constraints.source_tags.map((tag) => (
                          <Tag key={tag}>{tag}</Tag>
                        ))}
                      </div>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Button onClick={() => {
                      setSelectedRule(rule)
                      setSourceFilter("all")
                      setSeverityFilter("all")
                      setStatusFilter("all")
                      setSearchText("")
                      setAlertsPage(1)
                      document.getElementById("watchlist-alert-history")?.focus()
                    }}>{t("watchlists:alerts.history", "Match history")}</Button>
                    <Tooltip title={t("watchlists:alerts.enabledTooltip", "Enable or pause this content alert rule")}>
                      <Switch
                        aria-label={t("watchlists:alerts.enabledTooltip", "Enable or pause this content alert rule")}
                        disabled={expired}
                        checked={rule.enabled && !expired}
                        onChange={(checked) => void toggleRule(rule, checked)}
                      />
                    </Tooltip>
                    <Button icon={<Edit2 className="h-4 w-4" />} disabled={dirty} onClick={event => { opener.current = event.currentTarget; openEditRule(rule) }}>
                      {t("common:edit", "Edit")}
                    </Button>
                    <Button icon={<Trash2 className="h-4 w-4" />} danger onClick={() => void deleteRule(rule)}>
                      {t("common:delete", "Delete")}
                    </Button>
                  </div>
                </div>
              )
            })
          )}
        </div>
        <WatchlistsCatalogPagination label={t("watchlists:catalog.rulePages", "Rule pages")} {...catalog.pagination} />
      </section>

      <section id="watchlist-alert-history" tabIndex={-1} className="rounded-lg border border-border bg-surface p-4" aria-label={t("watchlists:alerts.inboxTitle", "Alert inbox")}>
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
          <Button icon={<RefreshCw className="h-4 w-4" />} onClick={() => void reloadAlerts()} loading={alertsLoading}>
            {t("common:refresh", "Refresh")}
          </Button>
        </div>

        <div className="mt-4 grid gap-3 lg:grid-cols-[160px_160px_minmax(180px,1fr)_160px_minmax(200px,1fr)]">
          <Select
            aria-label={t("watchlists:alerts.filters.status", "Alert status")}
            value={statusFilter}
            options={STATUS_OPTIONS}
            onChange={(value) => {
              setAlertsPage(1)
              setStatusFilter(value as AlertStatusFilter)
            }}
          />
          <Select
            aria-label={t("watchlists:alerts.filters.severity", "Severity")}
            value={severityFilter}
            options={[{ value: "all", label: t("watchlists:alerts.filters.allSeverity", "All severity") }, ...SEVERITY_OPTIONS]}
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
              if (String(value) !== ruleFilter) {
                setSelectedRule(rules.find(rule => String(rule.id) === String(value)) ?? null)
              }
            }}
          />
          <Select
            aria-label={t("watchlists:alerts.filters.feed", "Feed")}
            value={sourceFilter}
            options={[
              { value: "all", label: t("watchlists:alerts.filters.allFeeds", "All feeds") },
              ...(sourcesPage?.items ?? []).map((source) => ({ value: String(source.id), label: source.name }))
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

        <div className="mt-4 grid gap-3">
          {alerts.length === 0 && !alertsLoading ? (
            <Empty
              image={Empty.PRESENTED_IMAGE_SIMPLE}
              description={catalog.first.data?.total === 0
                ? t("watchlists:alerts.emptyInboxNoRules", "Alerts appear here when an update matches one of your rules.")
                : t("watchlists:alerts.emptyInbox", "No content alerts match these filters.")}
            />
          ) : (
            alerts.map((alert) => {
              const sourceName = alert.evidence?.source_name || `Source ${alert.source_id}`
              const sourceUrl = safeExternalUrl(alert.evidence?.source_url)
              const itemUrl = safeExternalUrl(alert.evidence?.url)
              const ruleName = ruleNames.get(alert.rule_id)
              const nextReadStatus: WatchlistContentAlertStatus = alert.status === "read" ? "unread" : "read"
              return (
                <article
                  key={alert.id}
                  className="rounded-md border border-border bg-background p-3"
                  data-testid={`watchlists-alert-${alert.id}`}
                >
                  <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
                    <div className="min-w-0 space-y-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <Tag color={severityColor(alert.severity)}>{alert.severity}</Tag>
                        <Tag>{alert.status}</Tag>
                        {ruleName && <Tag>{ruleName}</Tag>}
                        <span className="text-xs text-text-muted">{formatTimestamp(alert.created_at)}</span>
                      </div>
                      <h4 className="m-0 break-words text-base font-semibold text-text">
                        {alert.title || t("watchlists:alerts.untitled", "Untitled alert")}
                      </h4>
                      <NotificationOutcome value={alert.evidence?.notification} />
                      {alert.snippet && (
                        <p className="m-0 max-w-4xl break-words text-sm text-text-muted">{alert.snippet}</p>
                      )}
                      <div className="flex flex-wrap items-center gap-2 text-sm text-text-muted">
                        <span>{sourceName}</span>
                        {sourceUrl && (
                          <a href={sourceUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-primary">
                            {t("watchlists:alerts.sourceLink", "Source")}
                            <ExternalLink className="h-3.5 w-3.5" />
                          </a>
                        )}
                        {itemUrl && (
                          <a href={itemUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-primary">
                            {t("watchlists:alerts.itemLink", "Item")}
                            <ExternalLink className="h-3.5 w-3.5" />
                          </a>
                        )}
                      </div>
                      <div className="flex flex-wrap gap-2 text-xs text-text-muted">
                        <span>{t("watchlists:alerts.ids.item", "Item #{{id}}", { id: alert.item_id })}</span>
                        <span>{t("watchlists:alerts.ids.run", "Run #{{id}}", { id: alert.run_id })}</span>
                        <span>{t("watchlists:alerts.ids.job", "Monitor #{{id}}", { id: alert.job_id })}</span>
                      </div>
                    </div>
                    <div className="flex shrink-0 flex-wrap gap-2">
                      <Button
                        icon={alert.status === "read" ? <XCircle className="h-4 w-4" /> : <CheckCircle2 className="h-4 w-4" />}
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
            showTotal={(total) => t("watchlists:alerts.totalItems", "{{total}} alerts", { total, count: total })}
            onChange={setAlertsPage}
          />
        )}
      </section>
    </div>
  )
}
