import { useAntdModal } from "@/hooks/useAntdModal"
import React, { useEffect, useState } from "react"
import { Button, message } from "antd"
import type { TFunction } from "i18next"
import { useTranslation } from "react-i18next"
import { applyReaderAction, freezeReaderSelection } from "@/services/watchlists"
import type { ReaderAction, ReadResult, ReadSelectionRequest, ScrapedItem } from "@/types/watchlists"
import type { ArticleReadState } from "@/types/collections"

import { useWatchlistsOwnerSignal, watchReaderOwner } from "./WatchlistsOwnerBoundary"

const READER_CHANGED = "tldw:reader-changed"

// Self-hosted HTTP pages expose getRandomValues but may lack randomUUID.
const readerOperationId = () => {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID()
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6] & 0x0f) | 0x40
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("")
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-")
}

export const useReaderRefresh = (refresh: () => void) => {
  useEffect(() => {
    window.addEventListener(READER_CHANGED, refresh)
    return () => window.removeEventListener(READER_CHANGED, refresh)
  }, [refresh])
}

export const readerLabels = (t: TFunction): Record<ReaderAction, string> => ({
  read: t("watchlists:reader.read", "Mark read"),
  unread: t("watchlists:reader.unread", "Mark unread"),
  review: t("watchlists:reader.review", "Mark reviewed"),
  unreview: t("watchlists:reader.unreview", "Remove review"),
  read_and_review: t("watchlists:reader.readAndReview", "Mark read and reviewed")
})

export const readerUnavailable = (t: TFunction) =>
  t("watchlists:reader.unavailable", "Some updates are unavailable. Refresh or narrow the filters and try again.")

export const readerError = (error: unknown, t: TFunction) =>
  (error as { status?: number })?.status === 409
    ? t("watchlists:reader.stale", "Reading data changed. Check the refreshed values and try again.")
    : t("watchlists:reader.error", "Could not save your reading decision. Refresh and try again.")

/** Confirm only the server's verified snapshot. The action never sends client-expanded IDs. */
export const runReaderAction = async (
  t: TFunction,
  request: ReadSelectionRequest,
  options: { modal: ReturnType<typeof useAntdModal>; owner?: AbortSignal; scope?: string; onStart?: () => void; isCurrent?: () => boolean }
): Promise<ReadResult | undefined> => {
  const { action, origin } = request
  const ids = "ids" in request ? request.ids : undefined
  if (options.owner?.aborted) return
  // An open confirmation can outlive its reader.
  const controller = new AbortController()
  const owner = controller.signal
  const abort = () => controller.abort()
  const unwatch = watchReaderOwner(abort)
  options.owner?.addEventListener("abort", abort, { once: true })
  const current = () => !owner.aborted && (options.isCurrent?.() ?? true)
  let refresh = true
  try {
    if (!current()) return
    if (ids && (!ids.length || ids.some((id) => !id) || ids.length > 5000)) {
      message.warning(readerUnavailable(t))
      return
    }
    const preview = await freezeReaderSelection(request, owner)
    if (!current()) {
      refresh = false
      return
    }
    const collections = origin === "collections"
    if (ids && (collections ? preview.article_count : preview.entry_count) !== ids.length) {
      message.warning(readerUnavailable(t))
      return
    }
    if (origin === "folder" || options.scope || (ids && ids.length > 1) || (collections && preview.entry_count > 1)) {
      const confirmed = await new Promise<boolean>((resolve) => {
        const finish = (accepted: boolean) => {
          owner.removeEventListener("abort", dismiss)
          resolve(accepted)
        }
        const dismiss = () => {
          finish(false)
          dialog.destroy()
        }
        const { modal } = options
        const dialog = modal.confirm({
          rootClassName: "watchlists-portal",
          title: readerLabels(t)[action],
          content: [
            options.scope,
            origin === "folder" && preview.group_count != null &&
              t("watchlists:reader.folderArticles", "Folder articles ({{groups}})", { groups: preview.group_count }),
            t("watchlists:reader.targets", "Feed entries ({{entries}}) · Collections articles ({{articles}}) · Skipped links ({{skipped}})", {
              entries: preview.entry_count,
              articles: preview.article_count,
              skipped: preview.skipped_count
            }),
            preview.feeds.map((feed) => feed.name).join(", ")
          ].filter(Boolean).join(" · "),
          okText: readerLabels(t)[action],
          cancelText: t("common:cancel", "Cancel"),
          onOk: () => { finish(true) },
          onCancel: () => { finish(false) }
        })
        owner.addEventListener("abort", dismiss, { once: true })
      })
      if (!confirmed || !current()) {
        refresh = false
        return
      }
    }
    options.onStart?.()
    const result = await applyReaderAction({
      ...(origin === "folder" && { folder_uid: request.folder_uid }),
      selection_id: preview.selection_id,
      action,
      operation_id: readerOperationId()
    }, owner)
    if (!current()) return
    const skipped = Math.max(preview.skipped_count, result.skipped.length)
    if (skipped || result.failed.length || result.pending.length) {
      message.warning(t("watchlists:reader.issues", "{{skipped}} skipped, {{pending}} pending, {{failed}} failed.", {
        skipped, pending: result.pending.length, failed: result.failed.length
      }))
    }
    return result
  } catch (error) {
    if (current()) message.error(readerError(error, t))
  } finally {
    options.owner?.removeEventListener("abort", abort)
    unwatch()
    if (refresh && current()) window.dispatchEvent(new Event(READER_CHANGED))
  }
}

export const canUseReader = (item: ScrapedItem): item is ScrapedItem & { uid: string } =>
  Boolean(item.uid && item.reader_eligible && item.reader_ready)

/** Source and topic rows use the same summary, status and source hierarchy. */
export const ReaderRowContent = ({
  title, source, preview, state, timestamp, needsReview, testId, children
}: {
  title: string
  source: string
  preview: string
  state: string
  timestamp: string
  needsReview: boolean
  testId?: string
  children?: React.ReactNode
}) => (
  <div className="min-w-0 flex-1 space-y-1">
    <div className="flex flex-wrap items-start justify-between gap-2">
      <h4 className="line-clamp-2 min-w-0 flex-1 basis-48 break-words text-base font-semibold text-text">{title}</h4>
      <div className="flex flex-col items-end gap-1">
        <span
          className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide ${
            needsReview ? "border-primary/40 text-primary" : "border-border text-text-subtle"
          }`}
          data-testid={testId}
        >
          {state}
        </span>
        {timestamp && <span className="text-xs font-medium text-text-subtle">{timestamp}</span>}
      </div>
    </div>
    <p className="line-clamp-2 break-words text-sm text-text-muted">{preview}</p>
    {children}
    <p className="truncate text-xs font-medium text-text-subtle">{source}</p>
  </div>
)

export const ReaderActions = ({ item, busy, onAction }: {
  item: ScrapedItem | { uid: string; reviewed: boolean; shared_read: boolean }
  busy: boolean
  onAction: (action: ReaderAction) => void
}) => {
  const { t } = useTranslation("watchlists")
  if (!("shared_read" in item) && !canUseReader(item)) return null
  const labels = readerLabels(t)
  const actions: ReaderAction[] = ["read", "unread", item.reviewed ? "unreview" : "review"]
  if (!item.reviewed) actions.push("read_and_review")
  return (
    <span className="inline-flex flex-wrap items-center gap-2">
      {actions.map((action) => (
        <Button
          key={action}
          size="small"
          disabled={busy}
          onClick={() => onAction(action)}
        >
          {labels[action]}
        </Button>
      ))}
    </span>
  )
}

/** Only the content ID is a legacy mutation key, even if a media ID collides. */
export const articleIdentifiers = (
  items: Array<ArticleReadState & { id: string; content_item_id?: string; media_id?: string }>,
  ids: string[]
) => {
  const byId = new Map(items.map((item) => [item.id, item]))
  const item_uids: Record<string, string> = {}
  const item_ids = ids.map((id) => {
    const item = byId.get(id)
    if (!item || (!item.content_item_id && item.media_id === id)) {
      throw new Error("Missing content item ID. Refresh and try again.")
    }
    const contentId = item.content_item_id ?? id
    if (item.uid) item_uids[contentId] = item.uid
    return contentId
  })
  return Object.keys(item_uids).length ? { item_ids, item_uids } : { item_ids }
}

export const ArticleReadActions = ({ articles, disabled, onComplete }: {
  articles: ArticleReadState[]
  disabled?: boolean
  onComplete?: () => void
}) => {
  const { t } = useTranslation(["watchlists", "collections"])
  const modal = useAntdModal()
  const owner = useWatchlistsOwnerSignal()
  const [busy, setBusy] = useState(false)
  const labels = readerLabels(t)
  const apply = async (action: "read" | "unread") => {
    setBusy(true)
    try {
      const ids = articles.map((article) => article.uid ?? "")
      const result = await runReaderAction(t, { action, origin: "collections", ids }, { owner, modal })
      if (result && !result.failed.length) onComplete?.()
    } finally {
      setBusy(false)
    }
  }
  return (
    <span className="inline-flex flex-wrap items-center gap-2">
      {articles.length === 1 && articles[0].is_read != null && (
        <span className="text-xs text-text-muted">
          {articles[0].is_read
            ? t("collections:status.read", "Read")
            : t("collections:status.unread", "Unread")}
        </span>
      )}
      {(["read", "unread"] as const).map((action) => (
        <Button
          key={action}
          size="small"
          disabled={disabled || busy || !articles.length || articles.some((article) => !article.uid)}
          onClick={(event) => {
            event.stopPropagation()
            void apply(action)
          }}
        >
          {labels[action]}
        </Button>
      ))}
    </span>
  )
}
