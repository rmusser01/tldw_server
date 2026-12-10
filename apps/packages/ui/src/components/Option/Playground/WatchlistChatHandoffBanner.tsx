import React from "react"
import { useTranslation } from "react-i18next"
import { clearSetting } from "@/services/settings/registry"
import { DISCUSS_WATCHLIST_PROMPT_SETTING } from "@/services/settings/ui-settings"
import {
  buildWatchlistChatHint,
  getWatchlistChatMediaIds,
  normalizeWatchlistChatHandoffPayload,
  sanitizeWatchlistReturnPath,
  type WatchlistChatHandoffPayload
} from "@/services/tldw/watchlist-chat-handoff"
import { usePlaygroundSessionStore } from "@/store/playground-session"

export interface WatchlistHandoffContextState {
  title: string
  returnPath: string
}

const getWatchlistHandoffDedupeKey = (
  payload: WatchlistChatHandoffPayload
): { key: string; transient: boolean } => {
  if (payload.handoffId) {
    return { key: `id:${payload.handoffId}`, transient: false }
  }
  if (typeof payload.createdAt === "number") {
    return { key: `ts:${payload.createdAt}`, transient: false }
  }
  if (payload.kind === "discovery") {
    const urlsSig = (payload.verifiedUrls ?? []).join(",")
    const sig = `discovery:${payload.watchlistName || ""}:${payload.sessionTitle || ""}:${payload.customPrompt.slice(0, 120)}:${urlsSig}`
    return { key: `sig:${sig}`, transient: true }
  }
  const sig = payload.articles
    .map(
      (article) =>
        `${article.sourceType || "item"}:${article.mediaId || ""}:${article.title || ""}:${article.url || ""}:${(article.content || "").slice(0, 80)}`
    )
    .join("|")
  return { key: `sig:${sig}`, transient: true }
}

interface UseWatchlistChatHandoffOptions {
  currentMessage: string
  setChatMode: (mode: "normal" | "rag") => void
  setRagMediaIds: (ids: number[] | null) => void
  setFileRetrievalEnabled: (enabled: boolean) => void
  setMessageValue: (
    value: string,
    options?: { collapseLarge?: boolean; forceCollapse?: boolean }
  ) => void
  textAreaFocus: () => void
}

export const useWatchlistChatHandoff = ({
  currentMessage,
  setChatMode,
  setRagMediaIds,
  setFileRetrievalEnabled,
  setMessageValue,
  textAreaFocus
}: UseWatchlistChatHandoffOptions) => {
  const { t } = useTranslation(["playground"])
  const currentDraftMessageRef = React.useRef<string>("")
  currentDraftMessageRef.current = currentMessage
  const handledWatchlistHandoffsRef = React.useRef<Map<string, number>>(
    new Map()
  )
  const [watchlistHandoffContext, setWatchlistHandoffContext] =
    React.useState<WatchlistHandoffContextState | null>(null)

  const applyDiscussWatchlistPayload = React.useCallback(
    (rawPayload: unknown) => {
      void clearSetting(DISCUSS_WATCHLIST_PROMPT_SETTING)
      const payload = normalizeWatchlistChatHandoffPayload(rawPayload)
      if (!payload) {
        return
      }

      const now = Date.now()
      const { key, transient } = getWatchlistHandoffDedupeKey(payload)
      const previousSeenAt = handledWatchlistHandoffsRef.current.get(key)
      if (
        previousSeenAt !== undefined &&
        (!transient || now - previousSeenAt < 3000)
      ) {
        return
      }
      handledWatchlistHandoffsRef.current.set(key, now)

      const mediaIds = getWatchlistChatMediaIds(payload)
      if (mediaIds.length > 0) {
        usePlaygroundSessionStore.getState().markSourceSelectionIntent()
        setChatMode("rag")
        setRagMediaIds(mediaIds)
        setFileRetrievalEnabled(true)
      }

      let contextTitle: string
      if (payload.kind === "discovery") {
        contextTitle =
          payload.sessionTitle ||
          payload.watchlistName ||
          t("playground:watchlistHandoff.discoveryTitle", "Watchlists discovery")
      } else {
        const firstArticle = payload.articles[0]
        const fallbackTitle =
          firstArticle?.sourceType === "output"
            ? t("playground:watchlistHandoff.untitledReport", "Untitled report")
            : t("playground:watchlistHandoff.untitledArticle", "Untitled article")
        const baseTitle = firstArticle?.title || fallbackTitle
        contextTitle =
          payload.articles.length > 1
            ? t(
                "playground:watchlistHandoff.multipleItems",
                "{{title}} (+{{count}} more)",
                {
                  title: baseTitle,
                  count: payload.articles.length - 1
                }
              )
            : baseTitle
      }
      setWatchlistHandoffContext({
        title: contextTitle,
        returnPath:
          sanitizeWatchlistReturnPath(payload.returnPath) || "/watchlists"
      })

      const hint = buildWatchlistChatHint(payload)
      if (!hint) return
      const existingDraft = currentDraftMessageRef.current
      const mergedDraft =
        existingDraft.trim().length > 0
          ? `${existingDraft.replace(/\s+$/, "")}\n\n${hint}`
          : hint
      currentDraftMessageRef.current = mergedDraft
      setMessageValue(mergedDraft, { collapseLarge: true, forceCollapse: true })
      textAreaFocus()
    },
    [
      setChatMode,
      setFileRetrievalEnabled,
      setMessageValue,
      setRagMediaIds,
      t,
      textAreaFocus
    ]
  )

  return {
    watchlistHandoffContext,
    dismissWatchlistHandoff: () => setWatchlistHandoffContext(null),
    applyDiscussWatchlistPayload
  }
}

interface WatchlistChatHandoffBannerProps {
  context: WatchlistHandoffContextState | null
  onReturn: (returnPath: string) => void
  onDismiss: () => void
}

export const WatchlistChatHandoffBanner: React.FC<
  WatchlistChatHandoffBannerProps
> = ({ context, onReturn, onDismiss }) => {
  const { t } = useTranslation(["playground"])
  if (!context) return null
  return (
    <div
      role="status"
      data-testid="playground-watchlist-handoff-banner"
      className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-surface2 px-3 py-1.5 text-xs text-text"
    >
      <div className="min-w-0 flex-1 truncate">
        <span className="font-medium">
          {t("playground:watchlistHandoff.fromWatchlists", "From Watchlists:")}
        </span>{" "}
        <span className="text-text-muted" title={context.title}>
          {context.title}
        </span>
      </div>
      <div className="flex shrink-0 items-center gap-2">
        <button
          type="button"
          data-testid="playground-watchlist-handoff-return"
          className="text-xs font-medium text-primary hover:underline"
          onClick={() => onReturn(context.returnPath || "/watchlists")}
        >
          {t(
            "playground:watchlistHandoff.returnToWatchlists",
            "Return to Watchlists"
          )}
        </button>
        <button
          type="button"
          data-testid="playground-watchlist-handoff-dismiss"
          aria-label={t(
            "playground:watchlistHandoff.dismiss",
            "Dismiss Watchlists context"
          )}
          className="rounded px-1.5 py-0.5 text-text-muted hover:bg-surface hover:text-text"
          onClick={onDismiss}
        >
          ×
        </button>
      </div>
    </div>
  )
}
