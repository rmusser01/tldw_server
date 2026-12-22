import React from "react"
import { useTranslation } from "react-i18next"
import { X } from "lucide-react"
import { clearSetting, getSetting } from "@/services/settings/registry"
import { DISCUSS_WATCHLIST_PROMPT_SETTING } from "@/services/settings/ui-settings"
import {
  buildWatchlistChatHint,
  getWatchlistChatMediaIds,
  normalizeWatchlistChatHandoffPayload,
  sanitizeWatchlistReturnPath,
  type WatchlistChatHandoffPayload
} from "@/services/tldw/watchlist-chat-handoff"
import { usePlaygroundSessionStore } from "@/store/playground-session"

export interface WatchlistHandoffRagSnapshot {
  chatMode: "normal" | "rag"
  ragMediaIds: number[] | null
  fileRetrievalEnabled: boolean
}

export interface WatchlistHandoffContextState {
  title: string
  returnPath: string
  attachedMediaIds?: number[]
  previousRagState?: WatchlistHandoffRagSnapshot
  activeCharacterName?: string | null
  clearedCharacterName?: string | null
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
  currentChatMode?: "normal" | "rag" | "vision"
  currentRagMediaIds?: number[] | null
  currentFileRetrievalEnabled?: boolean
  activeCharacterName?: string | null
  hasChatHistory?: boolean
  draftReady?: boolean
  homeScope?: string | null
  handoffBoundaryRevisionRef?: React.RefObject<number>
  onClearCharacter?: () => void
  onStartCleanChat?: () => void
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
  currentChatMode = "normal",
  currentRagMediaIds = null,
  currentFileRetrievalEnabled = false,
  activeCharacterName = null,
  hasChatHistory = false,
  draftReady,
  homeScope,
  handoffBoundaryRevisionRef,
  onClearCharacter,
  onStartCleanChat,
  setChatMode,
  setRagMediaIds,
  setFileRetrievalEnabled,
  setMessageValue,
  textAreaFocus
}: UseWatchlistChatHandoffOptions) => {
  const { t } = useTranslation(["playground"])
  const normalizedChatMode: "normal" | "rag" =
    currentChatMode === "rag" ? "rag" : "normal"
  const currentDraftMessageRef = React.useRef<string>(currentMessage)
  const currentRagStateRef = React.useRef<WatchlistHandoffRagSnapshot>({
    chatMode: normalizedChatMode,
    ragMediaIds: currentRagMediaIds ? [...currentRagMediaIds] : null,
    fileRetrievalEnabled: Boolean(currentFileRetrievalEnabled)
  })
  const characterStateRef = React.useRef({
    activeCharacterName,
    hasChatHistory
  })
  React.useEffect(() => {
    currentDraftMessageRef.current = currentMessage
    currentRagStateRef.current = {
      chatMode: normalizedChatMode,
      ragMediaIds: currentRagMediaIds ? [...currentRagMediaIds] : null,
      fileRetrievalEnabled: Boolean(currentFileRetrievalEnabled)
    }
    characterStateRef.current = {
      activeCharacterName,
      hasChatHistory
    }
  }, [
    activeCharacterName,
    currentFileRetrievalEnabled,
    currentMessage,
    currentRagMediaIds,
    hasChatHistory,
    normalizedChatMode
  ])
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
      let previousRagState: WatchlistHandoffRagSnapshot | undefined
      if (mediaIds.length > 0) {
        const snapshot = currentRagStateRef.current
        previousRagState = {
          chatMode: snapshot.chatMode,
          ragMediaIds: snapshot.ragMediaIds ? [...snapshot.ragMediaIds] : null,
          fileRetrievalEnabled: snapshot.fileRetrievalEnabled
        }
        const mergedMediaIds = Array.from(
          new Set([...(snapshot.ragMediaIds ?? []), ...mediaIds])
        )
        usePlaygroundSessionStore.getState().markSourceSelectionIntent()
        setChatMode("rag")
        setRagMediaIds(mergedMediaIds)
        setFileRetrievalEnabled(true)
      }

      const { activeCharacterName: currentCharacter, hasChatHistory: existingHistory } =
        characterStateRef.current
      let clearedCharacterName: string | null = null
      let remainingCharacterName: string | null = currentCharacter
      if (currentCharacter && !existingHistory && typeof onClearCharacter === "function") {
        onClearCharacter()
        clearedCharacterName = currentCharacter
        remainingCharacterName = null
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
          sanitizeWatchlistReturnPath(payload.returnPath) || "/watchlists",
        attachedMediaIds: mediaIds.length > 0 ? mediaIds : undefined,
        previousRagState,
        activeCharacterName: remainingCharacterName,
        clearedCharacterName
      })

      const hint = buildWatchlistChatHint(
        payload,
        mediaIds.length > 0 ? { ragAttachedMediaIds: mediaIds } : undefined
      )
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
      onClearCharacter,
      setChatMode,
      setFileRetrievalEnabled,
      setMessageValue,
      setRagMediaIds,
      t,
      textAreaFocus
    ]
  )

  const undoWatchlistRagSources = React.useCallback(() => {
    setWatchlistHandoffContext((prev) => {
      if (!prev?.previousRagState) return prev
      const { chatMode, ragMediaIds, fileRetrievalEnabled } = prev.previousRagState
      usePlaygroundSessionStore.getState().markSourceSelectionIntent()
      setChatMode(chatMode)
      setRagMediaIds(ragMediaIds)
      setFileRetrievalEnabled(fileRetrievalEnabled)
      return {
        ...prev,
        attachedMediaIds: undefined,
        previousRagState: undefined
      }
    })
  }, [setChatMode, setFileRetrievalEnabled, setRagMediaIds])

  const startCleanChatForHandoff = React.useCallback(() => {
    onStartCleanChat?.()
    setWatchlistHandoffContext((prev) =>
      prev ? { ...prev, activeCharacterName: null } : prev
    )
  }, [onStartCleanChat])

  const dismissWatchlistHandoff = React.useCallback(
    () => setWatchlistHandoffContext(null),
    []
  )

  const pendingWatchlistHandoffRef = React.useRef<{
    detail: unknown
    scope: string
  } | null>(null)
  const previousWatchlistScopeRef = React.useRef<string | null | undefined>(
    homeScope
  )

  React.useLayoutEffect(() => {
    if (typeof draftReady !== "boolean") return
    const previous = previousWatchlistScopeRef.current
    previousWatchlistScopeRef.current = homeScope
    if (previous && previous !== homeScope) {
      pendingWatchlistHandoffRef.current = null
      dismissWatchlistHandoff()
    }
  }, [dismissWatchlistHandoff, draftReady, homeScope])

  React.useEffect(() => {
    if (typeof draftReady !== "boolean" || !draftReady || !homeScope) return
    if (pendingWatchlistHandoffRef.current) {
      const pending = pendingWatchlistHandoffRef.current
      pendingWatchlistHandoffRef.current = null
      if (pending.scope === homeScope) {
        applyDiscussWatchlistPayload(pending.detail)
        return
      }
    }
    const boundaryRevision = handoffBoundaryRevisionRef?.current
    let cancelled = false
    void (async () => {
      const payload = await getSetting(DISCUSS_WATCHLIST_PROMPT_SETTING)
      if (
        cancelled ||
        !payload ||
        (handoffBoundaryRevisionRef &&
          boundaryRevision !== handoffBoundaryRevisionRef.current)
      ) {
        return
      }
      applyDiscussWatchlistPayload(payload)
    })()
    return () => {
      cancelled = true
    }
  }, [
    applyDiscussWatchlistPayload,
    draftReady,
    handoffBoundaryRevisionRef,
    homeScope
  ])

  React.useEffect(() => {
    if (typeof draftReady !== "boolean" || typeof window === "undefined") return
    const handler = (event: Event) => {
      const detail = (event as CustomEvent).detail
      if (!draftReady || !homeScope) {
        if (homeScope) {
          pendingWatchlistHandoffRef.current = { detail, scope: homeScope }
        }
        return
      }
      applyDiscussWatchlistPayload(detail)
    }
    window.addEventListener("tldw:discuss-watchlist", handler)
    return () => {
      window.removeEventListener("tldw:discuss-watchlist", handler)
    }
  }, [applyDiscussWatchlistPayload, draftReady, homeScope])

  return {
    watchlistHandoffContext,
    dismissWatchlistHandoff,
    undoWatchlistRagSources,
    startCleanChatForHandoff,
    applyDiscussWatchlistPayload
  }
}

interface WatchlistChatHandoffBannerProps {
  context: WatchlistHandoffContextState | null
  onReturn: (returnPath: string) => void
  onDismiss: () => void
  onUndoRagSources?: () => void
  onStartCleanChat?: () => void
}

export const WatchlistChatHandoffBanner: React.FC<
  WatchlistChatHandoffBannerProps
> = ({ context, onReturn, onDismiss, onUndoRagSources, onStartCleanChat }) => {
  const { t } = useTranslation(["playground"])
  if (!context) return null
  return (
    <div
      role="status"
      data-testid="playground-watchlist-handoff-banner"
      className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-surface2 px-3 py-1.5 text-caption text-text"
    >
      <div className="line-clamp-2 min-w-0 grow basis-48 break-words">
        <span className="font-medium">
          {t("playground:watchlistHandoff.fromWatchlists", "From Watchlists:")}
        </span>{" "}
        <span className="text-text-muted" title={context.title}>
          {context.title}
        </span>
        {context.attachedMediaIds && context.attachedMediaIds.length > 0 && (
          <span className="ms-1.5 text-text-subtle">
            {t(
              "playground:watchlistHandoff.ragSourcesAppended",
              "(+{{count}} RAG source added)",
              { count: context.attachedMediaIds.length }
            )}
          </span>
        )}
        {context.clearedCharacterName && (
          <span className="ms-1.5 text-text-subtle">
            {t(
              "playground:watchlistHandoff.clearedPersona",
              "(switched from {{name}} to standard chat)",
              { name: context.clearedCharacterName }
            )}
          </span>
        )}
      </div>
      <div className="ms-auto flex min-w-0 max-w-full flex-wrap items-center justify-end gap-2">
        {context.activeCharacterName && onStartCleanChat && (
          <button
            type="button"
            data-testid="playground-watchlist-handoff-clean-chat"
            className="min-h-8 min-w-0 max-w-full break-words rounded-md border border-border bg-surface px-2 text-start font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            onClick={onStartCleanChat}
          >
            {t(
              "playground:watchlistHandoff.startCleanChat",
              "Switch to clean chat (exit {{name}})",
              { name: context.activeCharacterName }
            )}
          </button>
        )}
        {context.previousRagState && onUndoRagSources && (
          <button
            type="button"
            data-testid="playground-watchlist-handoff-undo-rag"
            className="min-h-8 min-w-0 max-w-full break-words rounded-md border border-border bg-surface px-2 text-start font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            onClick={onUndoRagSources}
          >
            {t(
              "playground:watchlistHandoff.undoRagSources",
              "Undo RAG sources"
            )}
          </button>
        )}
        <button
          type="button"
          data-testid="playground-watchlist-handoff-return"
          className="min-h-8 min-w-0 max-w-full break-words rounded-lg px-2 text-start font-medium text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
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
          className="inline-flex size-8 shrink-0 items-center justify-center rounded-lg text-text-muted hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          onClick={onDismiss}
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  )
}
