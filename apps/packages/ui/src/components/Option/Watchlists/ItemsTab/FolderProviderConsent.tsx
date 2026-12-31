import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { Button, Checkbox } from "antd"
import type { TFunction } from "i18next"
import { useTranslation } from "react-i18next"
import { folderProviders, grantFolderProcessing, revokeFolderProcessing } from "@/services/smart-folders"
import { usePreviewCleanup } from "./FolderPreview"
import type {
  EmbeddingField, FolderDraft, FolderProvider, FolderScope, FolderSelectors, FolderSummary, Grant,
  GrantPurpose, Rule, Selector
} from "@/types/smart-folders"

const topics = (rule: Rule): string[] => rule.type === "semantic" ? [rule.topic.trim()]
  : rule.type === "group" ? rule.children.flatMap(topics) : []

export const needsModel = (draft: Pick<FolderDraft, "rule" | "grouping">) =>
  draft.grouping === "similar" || topics(draft.rule).length > 0

// Grant requests accept only the authored definition, never owner, counters or saved permissions.
export const savedDefinition = ({
  uid, name, scope, rule, history, grouping, similarity_threshold, file_on_match, independent
}: FolderSummary): FolderDraft => ({
  uid, name, scope, rule, history, grouping, file_on_match, independent,
  ...(grouping === "similar" && { similarity_threshold })
})

const fieldLabels = (t: TFunction): Record<EmbeddingField, string> => ({
  title: t("watchlists:folders.fieldTitle", "Title"),
  summary: t("watchlists:folders.fieldSummary", "Summary"),
  content: t("watchlists:folders.fieldBody", "Body")
})

const fields: EmbeddingField[] = ["title", "summary", "content"]

/** Only an explicit submit issues a single-use grant. Discard late responses after any disclosure change. */
export const useFolderConsent = (enabled: boolean, context: FolderDraft | string | null, selectors: FolderSelectors) => {
  const stop = usePreviewCleanup()
  const [lookup, setLookup] = useState({ enabled })
  const [result, setResult] = useState<{ lookup: typeof lookup; choices?: FolderProvider[] }>()
  const choices = result?.lookup === lookup ? result.choices : undefined
  const failed = result?.lookup === lookup && !result.choices
  const [destination, setDestination] = useState("")
  const [selected, setSelected] = useState<EmbeddingField[]>([])
  const reload = () => {
    setLookup({ enabled })
    setDestination("")
    setSelected([])
  }
  if (lookup.enabled !== enabled) reload()

  // A disclosure change must hide old approvals in the same render, before effects run.
  const disclosure = useMemo(() => ({ context, selectors, lookup, destination, selected }),
    [context, selectors, lookup, destination, selected])
  const [approval, setApproval] = useState<{
    disclosure: typeof disclosure
    purposes: Partial<Record<GrantPurpose, AbortSignal>>
  }>()
  const approved = approval?.disclosure === disclosure ? approval.purposes : {}
  const signal = useRef<AbortSignal>()
  useLayoutEffect(() => {
    const controller = new AbortController()
    signal.current = controller.signal
    return () => controller.abort()
  }, [disclosure])
  useEffect(() => {
    if (!lookup.enabled) return
    const controller = new AbortController()
    void folderProviders(controller.signal).then((items) => {
      if (!controller.signal.aborted) setResult({ lookup, choices: items })
    }).catch(() => {
      if (!controller.signal.aborted) setResult({ lookup })
    })
    return () => controller.abort()
  }, [lookup])

  const providers = choices?.filter((item) => !item.local && item.endpoint && item.id) ?? []
  const remote = providers.find((item) => item.id === destination)
  // Bind the checkbox to the disclosure at the click, before any asynchronous settings lookup.
  const approve = (purpose: GrantPurpose, checked: boolean) =>
    setApproval({ disclosure, purposes: { ...approved, [purpose]: checked ? signal.current : undefined } })
  const canUse = (purpose: GrantPurpose) => !enabled || !destination ||
    (!!remote && selected.length > 0 && approved[purpose]?.aborted === false)
  const issue = async (purpose: GrantPurpose, draft: FolderDraft, folder?: FolderSummary) => {
    const current = approved[purpose]
    if (!enabled || !remote || !current || !canUse(purpose)) throw new Error("folder_permission_required")
    setApproval(undefined)
    const allowFuture = purpose === "ongoing"
    const result = await grantFolderProcessing({
      purpose, provider_id: remote.id, draft, ...(draft.uid && { expected_revision: folder?.revision }),
      fields: selected, approved: true, allow_future: allowFuture
    })
    if (!result.uid || result.uid === folder?.grant_uid || result.uid === folder?.grant?.uid || result.purpose !== purpose ||
      result.folder_uid !== (draft.uid ?? null) || result.allow_future !== allowFuture ||
      result.provider.id !== remote.id || result.provider.provider !== remote.provider ||
      result.provider.local || result.provider.endpoint !== remote.endpoint || result.provider.model !== remote.model ||
      result.provider.max_characters !== remote.max_characters || result.fields.join() !== selected.join() ||
      !result.expires_at || !(Date.parse(result.expires_at) > Date.now())) {
      throw new Error("folder_permission_required")
    }
    if (current.aborted) {
      if (purpose === "preview") stop({ action: "revoke", uid: result.uid })
      throw new Error("folder_permission_required")
    }
    return result.uid
  }
  return {
    providers, local: choices?.find((item) => item.local), loading: !failed && !choices, failed,
    reload, remote, setDestination, selected, setSelected,
    approved, approve, canUse, issue
  }
}

/** Label once for the picker, article search, disclosure and reader. Never submit these display names. */
export const labelSelectors = (selectors: FolderSelectors): FolderSelectors => {
  const label = (items: Selector[]) => {
    const names = new Map<string, number>()
    const suffixes = new Map<string, number>()
    for (const { name, uid } of items) {
      const suffix = uid.slice(-8)
      names.set(name, (names.get(name) ?? 0) + 1)
      suffixes.set(suffix, (suffixes.get(suffix) ?? 0) + 1)
    }
    return items.map((item) => {
      if (names.get(item.name) === 1) return item
      const suffix = item.uid.slice(-8)
      return { ...item, name: `${item.name} (${suffixes.get(suffix) === 1 ? suffix : item.uid})` }
    })
  }
  return { watchlists: label(selectors.watchlists), groups: label(selectors.groups), sources: label(selectors.sources) }
}

export const scopeLabel = (t: TFunction, scope: FolderScope, selectors: FolderSelectors) => {
  if (scope.mode === "all") return t("watchlists:folders.all", "All sources")
  const names = (category: string, ids: string[] = [], list: FolderSelectors["sources"]) =>
    ids.length ? category + " · " + ids.map((uid) => list.find((item) => item.uid === uid)?.name ??
      t("watchlists:folders.missing", "Unavailable source")).join(", ") : ""
  return [
    names(t("watchlists:folders.watchlists", "Watchlists"), scope.watchlist_uids, selectors.watchlists),
    names(t("watchlists:folders.groups", "Source groups"), scope.group_uids, selectors.groups),
    names(t("watchlists:folders.feeds", "Individual feeds"), scope.source_uids, selectors.sources)
  ].filter(Boolean).join(" · ") || t("watchlists:folders.emptyScope", "No sources selected")
}

const dataScope = (t: TFunction, { scope, history }: FolderDraft, selectors: FolderSelectors) => {
  const range = history?.mode === "range"
    ? t("watchlists:semantic.range", "{{start}} (inclusive) to {{end}} (exclusive)", { start: history.start, end: history.end })
    : history?.mode === "future" ? t("watchlists:folders.future", "Future arrivals only")
      : t("watchlists:folders.retained", "All retained history")
  return <p className="break-words">{scopeLabel(t, scope, selectors)} · {range}</p>
}

const Destination = ({ provider }: { provider: FolderProvider }) => (
  <p className="break-words"><strong>{provider.provider} · {provider.model}</strong>
    {" · "}<bdi className="break-all font-mono text-xs">{provider.endpoint}</bdi>
  </p>
)

export const FolderProviderConsent = ({ consent, draft, selectors, previewOnly = false, disabled, changed }: {
  consent: ReturnType<typeof useFolderConsent>
  draft: FolderDraft
  selectors: FolderSelectors
  previewOnly?: boolean
  disabled: boolean
  changed: () => void
}) => {
  const { t } = useTranslation("watchlists")
  const { providers, local, remote, selected, approved } = consent
  const labels = fieldLabels(t)
  const descriptions = topics(draft.rule)
  return <fieldset disabled={disabled} className="min-w-0 space-y-2 rounded-lg border border-border p-3 text-sm">
    <legend className="px-1 font-medium">{t("watchlists:semantic.model", "Model and privacy")}</legend>
    <div className="flex flex-wrap items-center gap-2">
      <select aria-label={t("watchlists:semantic.provider", "Embedding provider")}
        className="min-w-0 max-w-full flex-1 rounded-md border border-border bg-surface px-2 py-1.5 text-text"
        value={remote?.id ?? ""} onChange={(event) => { consent.setDestination(event.target.value); changed() }}>
        <option value="">{t("watchlists:semantic.local", "Local only")}{local && " · " + local.model}</option>
        {providers.map((item) => <option key={item.id} value={item.id}>
          {t("watchlists:semantic.remote", "Remote")} · {item.provider} · {item.model} · {item.endpoint}
        </option>)}
      </select>
      <Button size="small" disabled={disabled} loading={consent.loading} onClick={() => { consent.reload(); changed() }}>
        {t("watchlists:semantic.refresh", "Check providers")}
      </Button>
    </div>
    {consent.failed && <p role="alert">{t("watchlists:semantic.failed", "Could not load providers. Remote access is disabled.")}</p>}
    {!remote && !local && !consent.loading && <p role="status">
      {t("watchlists:semantic.offline", "No local model available. Semantic results may stay pending. You can use text rules instead.")}
    </p>}
    {remote && <>
      <Destination provider={remote} />
      {dataScope(t, draft, selectors)}
      {descriptions.length > 0 && <p className="whitespace-pre-wrap break-words">
        {t("watchlists:semantic.topics", "Topic text sent")} · {descriptions.join(" · ")}
      </p>}
      <p>{t("watchlists:semantic.fields", "Choose article fields to send, up to {{limit}} characters per article.", {
        limit: remote.max_characters
      })}</p>
      <div className="flex flex-wrap gap-2">
        {fields.map((field) => <Checkbox key={field} checked={selected.includes(field)}
          onChange={({ target }) => {
            consent.setSelected(fields.filter((item) => item === field ? target.checked : selected.includes(item)))
            changed()
          }}>{labels[field]}</Checkbox>)}
      </div>
      <p>{t("watchlists:semantic.privacy", "Folder names and source settings stay on this server. Ingestion uses its own settings.")}</p>
      <div className="grid gap-1">
        <Checkbox disabled={!selected.length} checked={!!approved.preview}
          onChange={({ target }) => consent.approve("preview", target.checked)}>
          {t("watchlists:semantic.once", "Allow one remote preview")}
        </Checkbox>
        <p className="text-xs text-text-muted">{t("watchlists:semantic.expires", "Only current sources and the selected history are included. Permission ends with this preview or after 15 minutes, whichever comes first.")}</p>
        {!previewOnly && <>
          <Checkbox disabled={!selected.length} checked={!!approved.ongoing}
            onChange={({ target }) => consent.approve("ongoing", target.checked)}>
            {t("watchlists:semantic.ongoing", "Allow ongoing remote processing on save")}
          </Checkbox>
          <p className="text-xs text-text-muted">{t("watchlists:semantic.future", "Covers the history above and future arrivals until revoked, including feeds added to selected Watchlists, groups or All sources.")}</p>
        </>}
      </div>
    </>}
  </fieldset>
}

export const SavedFolderGrant = ({ grant, renew, refresh }: {
  grant: Grant
  renew: (trigger: HTMLElement) => void
  refresh: () => void
}) => {
  const { t } = useTranslation("watchlists")
  const [status, setStatus] = useState<"revoking" | "revoked" | "failed">()
  const revoke = async () => {
    setStatus("revoking")
    try {
      await revokeFolderProcessing(grant.uid)
      setStatus("revoked")
      refresh()
    } catch {
      setStatus("failed")
    }
  }
  const labels = fieldLabels(t)
  if (status === "revoked") return <p role="status">{t("watchlists:semantic.revoked", "Remote access revoked. Previous results remain available.")}</p>
  return <div className="min-w-0 space-y-1 rounded-lg border border-border p-3 text-sm">
    <p>{t("watchlists:semantic.active", "Ongoing remote access")} · {grant.fields.map((field) => labels[field]).join(", ")}
      {" · "}{grant.allow_future ? t("watchlists:semantic.arrivals", "Includes future arrivals")
        : t("watchlists:semantic.historyOnly", "History only")}</p>
    <Destination provider={grant.provider} />
    <div className="flex flex-wrap gap-2">
      <Button size="small" disabled={status === "revoking"} onClick={(event) => renew(event.currentTarget)}>
        {t("watchlists:semantic.renew", "Renew permission")}
      </Button>
      <Button size="small" danger loading={status === "revoking"} onClick={() => void revoke()}>
        {t("watchlists:semantic.revoke", "Revoke remote access")}
      </Button>
    </div>
    {status === "failed" && <p role="alert">{t("watchlists:semantic.revokeFailed", "Could not revoke access. Please try again.")}</p>}
  </div>
}
