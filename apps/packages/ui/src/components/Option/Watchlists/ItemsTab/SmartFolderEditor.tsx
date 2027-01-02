import React, { useEffect, useRef, useState } from "react"
import { Button, Checkbox, Input, InputNumber, Modal, Radio, Select, Spin } from "antd"
import type { TFunction } from "i18next"
import { useTranslation } from "react-i18next"
import { fetchScrapedItems, getReadingSync } from "@/services/watchlists"
import { folderOperation, previewFolder, saveFolder, setFolderException } from "@/services/smart-folders"
import { useWatchlistsStore } from "@/store/watchlists"
import type {
  FolderCapabilities, FolderDraft, FolderHistory, FolderOperation, FolderScope, FolderSelectors,
  FolderSummary, Preview, Rule, RuleField, RuleOperator, RuleReason, Selector
} from "@/types/smart-folders"
import { canUseReader } from "../shared/ReaderActions"
import { FolderProviderConsent, needsModel, savedDefinition, useFolderConsent } from "./FolderProviderConsent"
import { PreviewCleanupErrors, useFolderPreview, usePreviewCleanup } from "./FolderPreview"
import { stoppedReason } from "./FolderHealth"

const ReadingSettings = React.lazy(() =>
  import("../SettingsTab/SettingsTab").then(({ ReadingSettings }) => ({ default: ReadingSettings }))
)

export const folderError = (t: TFunction, error: unknown) => {
  switch ((error as { status?: number })?.status) {
    case 404: return t("watchlists:folders.notFound", "The folder, source or update is unavailable. Check your selection.")
    case 409: return t("watchlists:folders.changed", "Folder changed. Refresh to see the latest version.")
    case 422: return t("watchlists:folders.invalid", "Check the rule, dates and selected sources. Regular expressions must be valid and bounded.")
    default: return t("watchlists:folders.error", "Could not load or save Smart Folders. Please try again.")
  }
}

const fieldNames = (t: TFunction): Record<RuleField, string> => ({
  title: t("watchlists:folders.fieldTitle", "Title"),
  summary: t("watchlists:folders.fieldSummary", "Summary"),
  content: t("watchlists:folders.fieldBody", "Body"),
  url: t("watchlists:folders.fieldUrl", "URL"),
  tags: t("watchlists:folders.fieldTags", "Tags"),
  source_uid: t("watchlists:folders.fieldSource", "Source"),
  published_at: t("watchlists:folders.fieldPublished", "Published"),
  author: t("watchlists:folders.fieldAuthor", "Author"),
  language: t("watchlists:folders.fieldLanguage", "Language"),
  categories: t("watchlists:folders.fieldCategories", "Categories")
})

const operatorNames = (t: TFunction): Record<RuleOperator, string> => ({
  contains: t("watchlists:folders.contains", "contains"),
  equals: t("watchlists:folders.equals", "equals"),
  phrase: t("watchlists:folders.phrase", "exact phrase"),
  prefix: t("watchlists:folders.prefix", "starts with"),
  suffix: t("watchlists:folders.suffix", "ends with"),
  regex: t("watchlists:folders.regex", "matches regex"),
  before: t("watchlists:folders.before", "before"),
  after: t("watchlists:folders.after", "after"),
  on_or_before: t("watchlists:folders.through", "on or before"),
  on_or_after: t("watchlists:folders.from", "on or after")
})

const operators = (field: RuleField): RuleOperator[] => {
  if (field === "source_uid") return ["equals"]
  if (field === "tags" || field === "categories") return ["contains"]
  if (field === "published_at") return ["before", "after", "on_or_before", "on_or_after"]
  return ["contains", "equals", "phrase", "prefix", "suffix", "regex"]
}

export const RuleReasons = ({ reasons, rule }: { reasons: RuleReason[]; rule?: Rule }) => {
  const { t } = useTranslation("watchlists")
  const fields = fieldNames(t)
  const names = operatorNames(t)
  return (
    <ul className="space-y-1 py-1 text-sm">
      {reasons.map(({ truth, issue, field, operator, path, score, threshold }, index) => {
        if (field === "exception") return <li key={index}>
          {operator === "include_entry" ? t("watchlists:exceptions.included", "Manually included")
            : operator === "exclude_entry" ? t("watchlists:exceptions.excluded", "Article excluded")
              : t("watchlists:exceptions.excludedSource", "Source excluded")}
        </li>
        const node = path.reduce<Rule | undefined>((current, child) =>
          current?.type === "group" ? current.children[child] : undefined, rule)
        const value = node?.type === "predicate" && node.field === field && node.operator === operator
          ? node.value : ""
        const result = truth === true ? t("watchlists:folders.passed", "Passed")
          : truth === false ? t("watchlists:folders.failed", "Failed")
            : t("watchlists:folders.unknown", "Unknown")
        if (field === "semantic") return (
          <li key={index} className="break-words">
            <strong>{result}</strong> · {node?.type === "semantic" ? node.topic : t("watchlists:semantic.match", "Match by meaning")}
            {" · "}<span className="tabular-nums">{score != null
              ? t("watchlists:semantic.score", "Score {{score}} · threshold {{threshold}}", { score, threshold })
              : t("watchlists:semantic.unknown", "Score unavailable · threshold {{threshold}}", { threshold })}</span>
          </li>
        )
        return (
          <li key={index} className="break-words">
            <strong>{result}</strong> · {fields[field]} {names[operator]} {field === "published_at" && value
              ? new Date(value).toLocaleString() : value}{issue && " (" + issue + ")"}
          </li>
        )
      })}
    </ul>
  )
}

const freshRule = (): Rule => ({ type: "predicate", field: "title", operator: "contains", value: "" })
const countRules = (rule: Rule): number => rule.type !== "group" ? 1
  : rule.children.reduce((total, child) => total + countRules(child), 0)
const validThreshold = (value?: number | null) => value != null && value >= -1 && value <= 1
const validRule = (rule: Rule): boolean => rule.type === "predicate" ? !!rule.value.trim()
  : rule.type === "semantic" ? !!rule.topic.trim() && validThreshold(rule.threshold) : rule.children.every(validRule)
const textRule = (rule: Rule): Rule => rule.type === "semantic"
  ? { type: "predicate", field: "title", operator: "contains", value: rule.topic }
  : rule.type === "group" ? { ...rule, children: rule.children.map(textRule) } : rule

const Threshold = ({ label, value, change }: {
  label: string; value?: number | null; change: (value: number) => void
}) => (
  <label className="grid gap-1 text-sm">{label}
    <InputNumber aria-label={label} min={-1} max={1} step={0.01} value={Number.isFinite(value) ? value : null}
      onChange={(next) => change(next ?? Number.NaN)} />
  </label>
)

const localValue = (iso: string) => {
  if (!iso) return ""
  const date = new Date(iso)
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 19)
}

const Instant = ({ label, value, change }: { label: string; value: string; change: (value: string) => void }) => (
  <Input type="datetime-local" step={1} aria-label={label} value={localValue(value)}
    onChange={(event) => change(event.target.value ? new Date(event.target.value).toISOString() : "")} />
)

interface RuleProps {
  rule: Rule
  change: (rule: Rule) => void
  sources: Selector[]
  unavailable: RuleField[]
  semantic: boolean
  canAdd: boolean
  depth?: number
  remove?: () => void
}

const RuleInput = ({ rule, change, sources, unavailable, semantic, canAdd, depth = 1, remove }: RuleProps) => {
  const { t } = useTranslation("watchlists")
  const fields = fieldNames(t)
  const names = operatorNames(t)
  const topic = depth === 1 ? t("watchlists:folders.topic", "Topic") : t("watchlists:folders.value", "Condition value")
  const removeButton = remove && <Button type="link" size="small" danger onClick={remove}>
    {t("watchlists:folders.remove", "Remove")}
  </Button>
  if (rule.type === "group") {
    const { children, operator } = rule
    return (
      <div className="space-y-2 border-l-2 border-primary/30 pl-2">
        <div className="flex flex-wrap items-center gap-2">
          <Select aria-label={t("watchlists:folders.logic", "Group logic")} value={operator}
            onChange={(next) => change({ ...rule, operator: next })} options={[
              { value: "and", label: t("watchlists:folders.and", "AND · All conditions") },
              { value: "or", label: t("watchlists:folders.or", "OR · Any condition") },
              { value: "not", label: t("watchlists:folders.not", "NOT · Exclude"), disabled: children.length !== 1 }
            ]} />
          {children.length === 1 && <Button size="small" onClick={() => change(children[0])}>
            {t("watchlists:folders.unwrap", "Ungroup")}
          </Button>}
          {removeButton}
        </div>
        {children.map((child, index) => (
          <RuleInput key={index} rule={child} depth={depth + 1} sources={sources}
            unavailable={unavailable} semantic={semantic} canAdd={canAdd}
            change={(next) => change({ ...rule, children: children.map((item, i) => i === index ? next : item) })}
            remove={children.length > 1 ? () => change({
              ...rule, children: children.filter((_, i) => i !== index)
            }) : undefined} />
        ))}
        {operator !== "not" && (
          <div className="flex flex-wrap gap-2">
            <Button size="small" disabled={!canAdd}
              onClick={() => change({ ...rule, children: [...children, freshRule()] })}>
              {t("watchlists:folders.add", "Add condition")}
            </Button>
            <Button size="small" disabled={!canAdd || depth >= 7} onClick={() => change({
              ...rule, children: [...children, { type: "group", operator: "and", children: [freshRule()] }]
            })}>{t("watchlists:folders.addGroup", "Add group")}</Button>
          </div>
        )}
      </div>
    )
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      {rule.type === "semantic" ? <>
        <label className="grid min-w-0 flex-auto basis-48 gap-1 text-sm">
          {t("watchlists:semantic.topic", "Topic description")}
          <Input.TextArea maxLength={1000} autoSize={{ minRows: 1, maxRows: 4 }} value={rule.topic}
            onChange={(event) => change({ ...rule, topic: event.target.value })} />
        </label>
        <Threshold label={t("watchlists:semantic.relevance", "Relevance threshold")} value={rule.threshold}
          change={(threshold) => change({ ...rule, threshold })} />
        <Button size="small" type="link" onClick={() => change(textRule(rule))}>
          {t("watchlists:semantic.titleRule", "Match title text")}
        </Button>
      </> : <>
        <Select<RuleField> aria-label={t("watchlists:folders.field", "Field")} value={rule.field}
          className="min-w-28" onChange={(field) => change({
            ...rule, field, operator: operators(field)[0], value: ""
          })} options={(Object.keys(fields) as RuleField[]).map((field) => ({
            value: field, disabled: unavailable.includes(field),
            label: unavailable.includes(field)
              ? t("watchlists:folders.unsupported", "{{field}} (unavailable)", { field: fields[field] }) : fields[field]
          }))} />
        <Select<RuleOperator> aria-label={t("watchlists:folders.operator", "Comparison")} value={rule.operator}
          onChange={(operator) => change({ ...rule, operator })}
          options={operators(rule.field).map((value) => ({ value, label: names[value] }))} />
        <div className="min-w-0 flex-auto basis-44">
          {rule.field === "published_at" ? (
            <Instant label={topic} value={rule.value} change={(value) => change({ ...rule, value })} />
          ) : rule.field === "source_uid" ? (
            <Select className="w-full" aria-label={topic} value={rule.value || undefined}
              showSearch={{ optionFilterProp: "label" }}
              onChange={(value) => change({ ...rule, value })}
              options={sources.map(({ uid, name }) => ({ value: uid, label: name }))} />
          ) : (
            <Input aria-label={topic} maxLength={1000} placeholder={topic} value={rule.value}
              onChange={(event) => change({ ...rule, value: event.target.value })} />
          )}
        </div>
        {semantic && <Button type="link" size="small" onClick={() => change({
          type: "semantic", topic: rule.field === "source_uid" || rule.field === "published_at" ? "" : rule.value,
          threshold: 0.8
        })}>{t("watchlists:semantic.match", "Match by meaning")}</Button>}
      </>}
      {depth < 8 && (
        <div className="flex flex-wrap items-center gap-1">
          <Button type="link" size="small" disabled={!canAdd}
            onClick={() => change({ type: "group", operator: "and", children: [rule, freshRule()] })}>
            {depth === 1 ? t("watchlists:folders.add", "Add condition") : t("watchlists:folders.nest", "Nest")}
          </Button>
          <Button type="link" size="small" onClick={() => change({ type: "group", operator: "not", children: [rule] })}>
            {t("watchlists:folders.exclude", "Exclude")}
          </Button>
        </div>
      )}
      {removeButton}
    </div>
  )
}

const ScopeInput = ({ scope, change, selectors }: {
  scope: FolderScope; change: (value: FolderScope) => void; selectors: FolderSelectors
}) => {
  const { t } = useTranslation("watchlists")
  const categories = [
    ["watchlist_uids", selectors.watchlists, t("watchlists:folders.watchlists", "Watchlists")],
    ["group_uids", selectors.groups, t("watchlists:folders.groups", "Source groups")],
    ["source_uids", selectors.sources, t("watchlists:folders.feeds", "Individual feeds")]
  ] as const
  return (
    <fieldset className="space-y-2">
      <legend className="font-medium">{t("watchlists:folders.scope", "Sources")}</legend>
      <Radio.Group value={scope.mode} onChange={(event) => change({ mode: event.target.value })}>
        <Radio value="selected">{t("watchlists:folders.selected", "Selected sources")}</Radio>
        <Radio value="all">{t("watchlists:folders.all", "All sources")}</Radio>
      </Radio.Group>
      {scope.mode === "selected" && (
        <>
          <div className="grid gap-2 sm:grid-cols-3">
            {categories.map(([key, list, label]) => (
              <Select key={key} mode="multiple" className="min-w-0" aria-label={label} placeholder={label}
                showSearch={{ optionFilterProp: "label" }} value={scope[key] ?? []}
                options={list.map(({ uid, name }) => ({ value: uid, label: name }))}
                onChange={(ids) => change({ ...scope, [key]: ids })} />
            ))}
          </div>
          {categories.every(([key]) => !scope[key]?.length) && (
            <div role="status">{t("watchlists:folders.emptyScope", "No sources selected")}</div>
          )}
        </>
      )}
    </fieldset>
  )
}

const ArticleSearch = ({ selectors, pick }: { selectors: FolderSelectors; pick: (uid?: string) => void }) => {
  const { t } = useTranslation("watchlists")
  const [term, setTerm] = useState("")
  const [options, setOptions] = useState<{ value: string; label: string }[]>([])
  const [error, setError] = useState("")
  useEffect(() => {
    if (!term.trim()) return
    const controller = new AbortController()
    const timer = setTimeout(() => {
      void fetchScrapedItems({ q: term.trim(), size: 20, page: 1 }, controller.signal).then(({ items }) => {
        if (!controller.signal.aborted) setOptions(items.filter(canUseReader).map((item) => ({
          value: item.uid, label: [item.title, selectors.sources.find((s) => s.id === item.source_id)?.name]
            .filter(Boolean).join(" · ") || item.uid
        })))
      }).catch((cause) => { if (!controller.signal.aborted) setError(folderError(t, cause)) })
    }, 250)
    return () => { controller.abort(); clearTimeout(timer) }
  }, [term, selectors, t])
  return (
    <>
      <Select allowClear className="w-full" aria-label={t("watchlists:folders.search", "Find an article")}
        placeholder={t("watchlists:folders.searchHint", "Search for a specific article or leave blank to sample")}
        showSearch={{ filterOption: false, onSearch: (text) => {
          setTerm(text)
          setOptions([])
          setError("")
        } }} options={options} onChange={pick} />
      {error && <p role="alert">{error}</p>}
    </>
  )
}

export const PreviewResults = ({ preview, initial, rule, similar, remote, job, children, include }: {
  job: ReturnType<typeof useFolderPreview>
  preview?: Preview
  initial?: FolderOperation
  rule: Rule
  similar?: boolean
  remote?: boolean
  children?: (operation: FolderOperation) => React.ReactNode
  include?: (uid: string) => void
}) => {
  const { t } = useTranslation("watchlists")
  const [operation, setOperation] = useState(initial)
  const [error, setError] = useState("")
  const [pending, setPending] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const uid = operation?.operation_uid ?? preview?.operation_uid
  const actionRequest = useRef<AbortController>()
  useEffect(() => () => actionRequest.current?.abort(), [])
  const retryable = operation?.state === "failed" || operation?.state === "cancelled"
  const running = !!uid && !retryable && operation?.state !== "completed"
  const { observed } = job
  useEffect(() => {
    if (!uid || !running || pending) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    const poll = async () => {
      try {
        const result = await folderOperation(uid, undefined, controller.signal)
        if (controller.signal.aborted) return
        observed(result)
        setOperation(result)
        if (!["completed", "failed", "cancelled"].includes(result.state)) timer = setTimeout(poll, 2000)
      } catch (cause) {
        if (!controller.signal.aborted) {
          setError(folderError(t, cause))
          if (initial && (cause as { status?: number })?.status === 409) {
            window.dispatchEvent(new Event("tldw:reader-changed"))
          }
        }
      }
    }
    void poll()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [uid, running, pending, attempt, initial, t, observed])

  const control = async (action: "cancel" | "retry") => {
    if (!uid) return
    const controller = new AbortController()
    actionRequest.current = controller
    setPending(true)
    setError("")
    try {
      const next = action === "retry"
        ? await job.start(undefined, (signal) => folderOperation(uid, "retry", signal))
        : await folderOperation(uid, action, controller.signal)
      if (!controller.signal.aborted && next) {
        observed(next)
        setOperation(next)
      }
    } catch (cause) {
      if (!controller.signal.aborted) setError(folderError(t, cause))
    } finally {
      if (!controller.signal.aborted) setPending(false)
    }
  }
  const counts = operation?.preview ?? preview?.sample
  const full = operation?.state === "completed" && operation.preview?.complete && !operation.preview.grouping_incomplete &&
    !operation.preview.estimated && operation.preview.pending === 0
  return (
    <section className="space-y-2 rounded-lg bg-surface-hover p-3 text-sm">
      <div aria-live="polite" role="status" className="space-y-1 tabular-nums">
        {counts && <>
        <strong>{full ? t("watchlists:folders.full", "Complete preview")
          : preview ? t("watchlists:folders.sample", "Partial sample")
            : t("watchlists:folders.incomplete", "Results are incomplete.")}</strong>
        <div>{t("watchlists:folders.matches", "{{matched}} matches · {{done}} of {{total}} checked · {{pending}} pending", {
          matched: counts.matched, done: counts.processed, total: counts.total, pending: counts.pending
        })}</div>
        {(full || counts.unread_groups > 0) && <div>{t("watchlists:folders.groupTotals", "{{groups}} groups · {{unread}} unread", {
          groups: counts.group_count, unread: counts.unread_groups
        })}</div>}
        {similar && (full || counts.unread_clusters > 0) && <div>{t("watchlists:semantic.clusterTotals", "{{clusters}} similarity groups · {{unread}} unread", {
          clusters: counts.cluster_count, unread: counts.unread_clusters
        })}</div>}
        {counts.manual_exact_groups > 0 && <p>{t("watchlists:semantic.manual", "Manually included articles keep exact grouping.")}</p>}
        {counts.grouping_incomplete && <p>{t("watchlists:semantic.incomplete", "Similarity grouping is incomplete. Exact groups remain available.")}</p>}
        <div>{t("watchlists:folders.diff", "{{added}} added · {{removed}} removed · {{unchanged}} unchanged", {
          added: counts.added, removed: counts.removed, unchanged: counts.unchanged
        })}</div>
        <div>{t("watchlists:folders.unreadPreview", "Unread matches · {{sources}} feed entries · {{articles}} Collections articles · {{unresolved}} unverified links", {
          sources: counts.unread_sources, articles: counts.unread_articles, unresolved: counts.unresolved_articles
        })}</div>
        <div>{t("watchlists:folders.protected", "Protected · {{sources}} feed entries · {{articles}} Collections articles", {
          sources: counts.protected_sources, articles: counts.protected_articles
        })}</div>
        {counts.warning && <p>{t("watchlists:folders.broad", "This rule matches most of the selected sources’ updates.")}</p>}
        </>}
        {running && <div>{t("watchlists:folders.scanning", "Full preview in progress · {{done}} of {{total}} checked", {
          done: operation?.processed ?? 0, total: operation?.total ?? counts?.total ?? 0
        })}</div>}
        {retryable && <p>{stoppedReason(t, operation.reason_code)}</p>}
        {!uid && counts?.reason_code && <p>{stoppedReason(t, counts.reason_code)}</p>}
        {remote && !running && <p>{t("watchlists:semantic.again", "This permission has ended. Allow a new preview to try again.")}</p>}
      </div>
      {error && <div role="alert">{error}<Button size="small" onClick={() => {
        setError("")
        setAttempt(attempt + 1)
      }}>{t("watchlists:folders.check", "Check progress")}</Button></div>}
      {running && <Button disabled={pending} size="small" onClick={() => void control("cancel")}>
        {t("watchlists:folders.cancelPreview", "Cancel preview")}
      </Button>}
      {retryable && !remote && <Button disabled={pending} size="small" onClick={() => void control("retry")}>
        {t("watchlists:folders.retryPreview", "Retry preview")}
      </Button>}
      {full && !pending && !error && children?.(operation)}
      {preview && <div className="max-h-48 space-y-1 overflow-y-auto">
        {!preview.sample.results.length && <p>{t("watchlists:folders.none", "No eligible articles in this sample.")}</p>}
        {preview.sample.results.map((result) => {
          const article = preview.articles.find((item) => item.uid === result.entry_uid)
          return (
            <details key={result.entry_uid}>
              <summary className="cursor-pointer break-words">
                {result.truth === true ? t("watchlists:folders.match", "Match")
                  : result.truth === false ? t("watchlists:folders.miss", "No match")
                    : t("watchlists:folders.unknown", "Unknown")}
                {" · "}{article?.title || t("watchlists:items.untitled", "Untitled item")} · {article?.source_name}
              </summary>
              <RuleReasons reasons={result.reasons} rule={rule} />
              {include && article && result.truth === false && !result.reasons.some((reason) => reason.operator === "exclude_source") &&
                <Button size="small" onClick={() => include(article.uid)}>
                  {t("watchlists:exceptions.include", "Always include this article")}
                </Button>}
            </details>
          )
        })}
      </div>}
    </section>
  )
}

interface EditorProps {
  folder?: FolderSummary
  stale?: boolean
  defaultScope: FolderScope
  selectors: FolderSelectors
  capabilities: FolderCapabilities
  close: () => void
  onSaved: (saved: FolderSummary) => void
}

export const SmartFolderEditor = ({ folder, stale, defaultScope, selectors, capabilities, close, onSaved }: EditorProps) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [draft, setDraft] = useState<FolderDraft>(() => folder ? savedDefinition(folder) : ({
    name: "", rule: freshRule(), scope: defaultScope, history: { mode: "all" }, grouping: "exact",
    ...(capabilities.filing && { file_on_match: false }),
    ...(capabilities.independent && { independent: false })
  }))
  const preference = useWatchlistsStore((state) => state.readingPreference)
  const setPreference = useWatchlistsStore((state) => state.setReadingPreference)
  // After first opening, keep the settings mounted so collapsing cannot drop an in-flight save.
  const [settings, setSettings] = useState<"initial" | "open" | "closed">("initial")
  const [entry, setEntry] = useState<string>()
  const [preview, setPreview] = useState<Preview>()
  const job = useFolderPreview()
  const { discard } = job
  const stop = usePreviewCleanup()
  const [error, setError] = useState("")
  const [testing, setTesting] = useState(false)
  const [saving, setSaving] = useState(false)
  const semantic = needsModel(draft)
  const consent = useFolderConsent(semantic && capabilities.semantic && !stale, draft, selectors)
  const token = useRef(0)
  React.useLayoutEffect(() => () => { token.current++ }, [])
  React.useLayoutEffect(() => {
    if (stale) {
      discard()
      token.current++
      setSaving(false)
      setTesting(false)
      setPreview(undefined)
    }
  }, [discard, stale])
  useEffect(() => {
    if (settings !== "initial") return
    const controller = new AbortController()
    void getReadingSync(controller.signal).then((value) => { if (!controller.signal.aborted) setPreference(value) })
      .catch(() => { if (!controller.signal.aborted) setPreference(null) })
    return () => controller.abort()
  }, [settings, setPreference])

  // The first load supplies context for a preview already in flight. Only a change
  // to a known preference invalidates that preview and its Collections counts.
  const observedPreference = useRef(preference?.version)
  React.useLayoutEffect(() => {
    const prior = observedPreference.current
    observedPreference.current = preference?.version
    if (saving || prior === undefined || prior === preference?.version) return
    discard()
    token.current++
    setTesting(false)
    setPreview(undefined)
    setDraft((current) => ({ ...current }))
  }, [preference?.version, saving, discard])

  const change = (patch: Partial<FolderDraft>) => {
    discard()
    token.current++
    setDraft((prev) => ({ ...prev, ...patch }))
    setTesting(false)
    setPreview(undefined)
    setError("")
  }
  const history = draft.history!
  const invalidRange = history.mode === "range" && !(Date.parse(history.start) < Date.parse(history.end))
  const invalid = !draft.name.trim() || !validRule(draft.rule) || invalidRange || !!stale ||
    (semantic && !capabilities.semantic) || (draft.grouping === "similar" && !validThreshold(draft.similarity_threshold))
  const previewDisabled = invalid || testing || !consent.canUse("preview") || folder?.pause === "processing"
  const saveDisabled = invalid || testing || !consent.canUse("ongoing")
  const submit = async (mode: "sample" | "full" | "save") => {
    if (saving || (mode === "save" ? saveDisabled : previewDisabled)) return
    const request = ++token.current
    discard()
    setError("")
    setPreview(undefined)
    setTesting(mode !== "save")
    setSaving(mode === "save")
    try {
      const grantUid = semantic && consent.remote
        ? await consent.issue(mode === "save" ? "ongoing" : "preview", draft, folder) : undefined
      if (request !== token.current) {
        if (grantUid && mode !== "save") stop({ action: "revoke", uid: grantUid })
        return
      }
      if (mode === "save") {
        const saved = await saveFolder(draft, folder?.revision, grantUid)
        if (request === token.current) onSaved(saved)
      } else {
        const response = await job.start(grantUid, (signal) => previewFolder(draft, mode === "full" ? { full: true }
          : entry ? { entry_uid: entry } : undefined, grantUid, signal))
        if (request === token.current) setPreview(response)
      }
    } catch (cause) {
      if (request === token.current) setError(consent.remote
        ? t("watchlists:semantic.recheck", "Remote processing could not start. Check the destination and folder, then allow access again.")
        : folderError(t, cause))
    } finally {
      if (request === token.current) {
        setTesting(false)
        setSaving(false)
      }
    }
  }

  // A correction is a separate write. Never save or discard unsaved rule edits along with it.
  const include = folder && !stale && JSON.stringify(draft) === JSON.stringify(savedDefinition(folder))
    ? async (target_uid: string) => {
      if (saving) return
      const request = ++token.current
      discard()
      setPreview(undefined)
      setSaving(true)
      setError("")
      try {
        const saved = await setFolderException(folder.uid, {
          expected_revision: folder.revision, target_uid, kind: "include_entry"
        })
        if (token.current === request) onSaved(saved)
      } catch (cause) {
        if (token.current === request) setError(folderError(t, cause))
      } finally {
        if (token.current === request) setSaving(false)
      }
    } : undefined

  return (
    <Modal rootClassName="watchlists-portal" open width={770} title={folder ? t("watchlists:folders.edit", "Edit folder")
      : t("watchlists:folders.new", "New Smart Folder")}
      onCancel={() => { if (!saving) close() }} onOk={() => void submit("save")}
      okText={t("watchlists:folders.save", "Save folder")} okButtonProps={{ disabled: saveDisabled }}
      confirmLoading={saving} cancelButtonProps={{ disabled: saving }}
      styles={{ body: { maxHeight: "65vh", overflowY: "auto", padding: 4 } }}>
      <PreviewCleanupErrors />
      <fieldset disabled={saving} className="min-w-0 space-y-4">
        {stale && <p role="alert">{t("watchlists:folders.changed", "Folder changed. Refresh to see the latest version.")}</p>}
        <label className="block space-y-1 font-medium">
          <span>{t("watchlists:folders.name", "Folder name")}</span>
          <Input autoFocus maxLength={200} value={draft.name}
            onChange={(event) => change({ name: event.target.value })} />
        </label>
        <ScopeInput scope={draft.scope} selectors={selectors} change={(scope) => change({ scope })} />
        <div className="space-y-2">
          <div className="font-medium">{t("watchlists:folders.rule", "Match articles")}</div>
          <RuleInput rule={draft.rule} change={(rule) => change({ rule })} sources={selectors.sources}
            semantic={capabilities.semantic} canAdd={countRules(draft.rule) < 64} unavailable={capabilities.unavailable_fields} />
        </div>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="grid gap-1">
            {t("watchlists:folders.history", "History")}
            <Select<FolderHistory["mode"]> aria-label={t("watchlists:folders.history", "History")}
              value={history.mode} onChange={(mode) => change({
              history: mode === "range" ? { mode, start: "", end: "" } : { mode }
            })} options={[
              { value: "all", label: t("watchlists:folders.retained", "All retained history") },
              { value: "range", label: t("watchlists:folders.range", "Date range") },
              { value: "future", label: t("watchlists:folders.future", "Future arrivals only") }
            ]} />
          </label>
          <label className="grid gap-1">
            {t("watchlists:folders.duplicates", "Duplicate coverage")}
            <Select aria-label={t("watchlists:folders.duplicates", "Duplicate coverage")}
              value={draft.grouping} onChange={(grouping) => change({
                grouping, similarity_threshold: grouping === "similar" ? 0.9 : undefined
              })} options={[
              { value: "exact", label: t("watchlists:folders.exact", "Group exact URLs") },
              { value: "separate", label: t("watchlists:folders.separate", "Show every entry") },
              ...(capabilities.semantic ? [{ value: "similar", label: t("watchlists:semantic.similar", "Group similar articles") }] : [])
            ]} />
          </label>
        </div>
        {history.mode === "range" && (
          <div className="space-y-1">
            <div className="grid gap-2 sm:grid-cols-2">
              {(["start", "end"] as const).map((key) => {
                const label = key === "start" ? t("watchlists:folders.start", "Start (inclusive)")
                  : t("watchlists:folders.end", "End (exclusive)")
                return (
                  <label key={key}>{label}
                    <Instant label={label} value={history[key]}
                      change={(value) => change({ history: { ...history, [key]: value } })} />
                  </label>
                )
              })}
            </div>
            <p className="text-xs text-text-muted">
              {t("watchlists:folders.local", "Use local arrival times. Future arrivals are included after the original save.")}
            </p>
            {invalidRange && <p role="status">{t("watchlists:folders.rangeError", "Choose a start before the end.")}</p>}
          </div>
        )}
        {semantic && capabilities.semantic && !stale && <div className="space-y-2">
          {draft.grouping === "similar" && <Threshold label={t("watchlists:semantic.grouping", "Grouping threshold")}
            value={draft.similarity_threshold} change={(similarity_threshold) => change({ similarity_threshold })} />}
          <p className="text-xs text-text-muted">{t("watchlists:semantic.thresholds", "Scores run from −1 to 1. Higher thresholds require a closer match. Similarity never shares a read decision.")}</p>
          <FolderProviderConsent consent={consent} draft={draft} selectors={selectors} disabled={saving || testing}
            changed={() => change({})} />
          {folder?.grant && <p className="break-words text-sm">
            {t("watchlists:semantic.existing", "A local preview keeps ongoing access for {{provider}} at {{endpoint}}. Renaming this folder also keeps that permission. To stop it, choose Revoke remote access in the reader.", {
              provider: folder.grant.provider.provider + " · " + folder.grant.provider.model, endpoint: folder.grant.provider.endpoint
            })}
          </p>}
          <Button size="small" onClick={() => change({
            rule: textRule(draft.rule), grouping: draft.grouping === "similar" ? "exact" : draft.grouping,
            similarity_threshold: undefined
          })}>{t("watchlists:semantic.deterministic", "Use text rules")}</Button>
        </div>}
        <div className="space-y-1 rounded-lg border border-border px-3 py-2 text-sm">
          {capabilities.filing && <div>
            <Checkbox checked={draft.file_on_match} onChange={(event) => change({ file_on_match: event.target.checked })}>
              {t("watchlists:filing.automatic", "Mark the source read on filing")}
            </Checkbox>
            <p className="text-text-muted">{t("watchlists:filing.automaticHelp", "New matches leave the source unread queue. They stay unread in this folder until you read them. Save first to preview existing matches.")}</p>
          </div>}
          {capabilities.independent && <div>
            <Checkbox checked={draft.independent} onChange={(event) => change({ independent: event.target.checked })}>
              {t("watchlists:filing.independent", "Track reads independently in this folder")}
            </Checkbox>
            <p className="text-text-muted">{t("watchlists:filing.independentHelp", "Independent tracking starts with shared reads. Reading here also clears the source. Marking unread affects only this folder. Switching back adopts shared reads.")}</p>
          </div>}
          <span>{preference?.reader_ready
            ? preference.mode === "unified" ? t("watchlists:reader.unified", "Unified reading")
              : t("watchlists:reader.isolated", "Watchlists only")
            : t("watchlists:reader.unavailableState", "Reading unavailable")}</span>
          <Button type="link" size="small" aria-expanded={settings === "open"}
            onClick={() => setSettings(settings === "open" ? "closed" : "open")}>
            {t("watchlists:reader.settings", "Reading settings")}
          </Button>
          {!draft.independent && <p className="text-text-muted">{t("watchlists:folders.readHelp", "Saving keeps all read flags. Marking a match read updates its feed and shared folders.")}</p>}
          {preference?.mode === "unified" && <p className="text-text-muted">
            {t("watchlists:folders.syncHelp", "Read decisions also sync with verified Collections articles.")}
          </p>}
          {settings !== "initial" && <div hidden={settings !== "open"}>
            <React.Suspense fallback={<Spin />}><ReadingSettings /></React.Suspense>
          </div>}
        </div>
        <div className="space-y-2">
          <ArticleSearch selectors={selectors} pick={(uid) => { setEntry(uid); change({}) }} />
          <div className="flex flex-wrap items-center gap-2">
            <Button disabled={previewDisabled} onClick={() => void submit("sample")}>
              {t("watchlists:folders.test", "Test rule")}
            </Button>
            <Button disabled={previewDisabled} onClick={() => void submit("full")}>
              {t("watchlists:folders.preview", "Preview changes")}
            </Button>
            {testing && <Spin size="small" />}
          </div>
          {preview && !stale && <PreviewResults job={job} preview={preview} rule={draft.rule} include={include}
            similar={draft.grouping === "similar"} remote={!!consent.remote} />}
          {error && <p role="alert">{error}</p>}
        </div>
      </fieldset>
    </Modal>
  )
}
