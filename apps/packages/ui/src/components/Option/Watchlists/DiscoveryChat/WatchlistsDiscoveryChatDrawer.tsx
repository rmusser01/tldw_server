import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState
} from "react"
import { Button, Drawer, Input, Select, Tooltip } from "antd"
import type { TextAreaRef } from "antd/es/input/TextArea"
import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  Link2,
  LoaderCircle,
  Send,
  Compass,
  Square,
  Trash2,
  X
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import Markdown from "@/components/Common/Markdown"
import { ModelSelect } from "@/components/Common/ModelSelect"
import { Alert } from "@/components/ui/primitives/Alert"
import { Badge } from "@/components/ui/primitives/Badge"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useConnectionState } from "@/hooks/useConnectionState"
import {
  useIsCurrentWatchlistsAccount,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import { setSetting } from "@/services/settings"
import { DISCUSS_WATCHLIST_PROMPT_SETTING } from "@/services/settings/ui-settings"
import {
  fetchWatchlistJobs,
  fetchWatchlistSources
} from "@/services/watchlists"
import {
  deriveConnectionUxState,
  type ConnectionState,
  type ConnectionUxState
} from "@/types/connection"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import { VerifiedFeedCardList } from "./VerifiedFeedCard"
import type {
  DiscoveryChatMessage,
  DiscoveryTargetWatchlist,
  DiscoveryToolActivity
} from "./types"
import { useWatchlistsDiscoveryChat } from "./useWatchlistsDiscoveryChat"
import {
  extractUntestedProseUrls,
  normalizeFeedUrlForComparison
} from "./verified-feed-extractor"

export type Watchlist = DiscoveryTargetWatchlist & {
  is_default?: boolean
}

export interface WatchlistsDiscoveryChatDrawerProps {
  open: boolean
  onClose: () => void
  selectedWatchlistId: number | null
  watchlists: Watchlist[]
  existingSources?: Array<{ url: string }>
  onNavigate?: (path: string) => void
}

const SETTINGS_MODEL_PATH = "/settings/model"
const EMPTY_SOURCES: Array<{ url: string }> = []

const useSafeNavigate = () => {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

const toTargetWatchlist = (
  watchlist: Watchlist | null | undefined
): DiscoveryTargetWatchlist | null => {
  if (!watchlist) return null
  return {
    id: watchlist.id,
    name: watchlist.name,
    domain: watchlist.domain ?? null,
    objective: watchlist.objective ?? null,
    tags: Array.isArray(watchlist.tags) ? watchlist.tags : []
  }
}

export const WatchlistsDiscoveryChatDrawer: React.FC<
  WatchlistsDiscoveryChatDrawerProps
> = ({
  open,
  onClose,
  selectedWatchlistId,
  watchlists,
  existingSources,
  onNavigate
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const isCurrentAccount = useIsCurrentWatchlistsAccount()
  const navigate = useSafeNavigate()
  const { isConstrained } = useWatchlistsViewport()
  const connectionSelection = useConnectionState((state) => ({
    uxState: deriveConnectionUxState(state)
  }))
  const connectionUxState: ConnectionUxState =
    typeof (connectionSelection as { uxState?: unknown }).uxState === "string"
      ? connectionSelection.uxState
      : deriveConnectionUxState(connectionSelection as unknown as ConnectionState)

  const [pickerWatchlistId, setPickerWatchlistId] = useState<number | null>(null)
  const [draft, setDraft] = useState("")
  const [dismissedError, setDismissedError] = useState<string | null>(null)
  const [testingProseUrls, setTestingProseUrls] = useState<Record<string, boolean>>({})

  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const closeButtonRef = useRef<HTMLButtonElement | null>(null)
  const composerRef = useRef<TextAreaRef | null>(null)
  const transcriptRef = useRef<HTMLDivElement | null>(null)
  const wasOpenRef = useRef(false)

  const defaultAllModeWatchlist = useMemo(
    () => watchlists.find((w) => w.is_default) ?? watchlists[0] ?? null,
    [watchlists]
  )

  const effectiveAllModeWatchlistId = useMemo(() => {
    if (
      pickerWatchlistId != null &&
      watchlists.some((w) => w.id === pickerWatchlistId)
    ) {
      return pickerWatchlistId
    }
    return defaultAllModeWatchlist?.id ?? null
  }, [defaultAllModeWatchlist?.id, pickerWatchlistId, watchlists])

  const targetWatchlist = useMemo<DiscoveryTargetWatchlist | null>(() => {
    if (selectedWatchlistId != null) {
      const matched = watchlists.find((w) => w.id === selectedWatchlistId)
      if (matched) return toTargetWatchlist(matched)
      return {
        id: selectedWatchlistId,
        name: t(
          "watchlists:discoveryChat.watchlistFallbackName",
          "Watchlist #{{id}}",
          { id: selectedWatchlistId }
        )
      }
    }
    if (effectiveAllModeWatchlistId != null) {
      const matched = watchlists.find(
        (w) => w.id === effectiveAllModeWatchlistId
      )
      return toTargetWatchlist(matched)
    }
    return null
  }, [effectiveAllModeWatchlistId, selectedWatchlistId, t, watchlists])

  const fetchedSourcesQuery = useWatchlistsQuery(
    "sources",
    { page: 1, size: 200, watchlist_id: targetWatchlist?.id },
    ({ signal }) =>
      fetchWatchlistSources(
        {
          page: 1,
          size: 200,
          ...(targetWatchlist ? { watchlist_id: targetWatchlist.id } : {})
        },
        signal
      ),
    { enabled: open && existingSources === undefined }
  )

  const resolvedExistingSources =
    existingSources ?? fetchedSourcesQuery.data?.items ?? EMPTY_SOURCES

  const targetWatchlistJobsQuery = useWatchlistsQuery(
    "jobs",
    { page: 1, size: 200, watchlist_id: targetWatchlist?.id },
    ({ signal }) =>
      fetchWatchlistJobs(
        {
          page: 1,
          size: 200,
          watchlist_id: targetWatchlist!.id
        },
        signal
      ),
    { enabled: open && targetWatchlist?.id != null }
  )

  const targetWatchlistHasAllFeedsSchedule = useMemo(
    () =>
      Array.isArray(targetWatchlistJobsQuery.data?.items) &&
      targetWatchlistJobsQuery.data.items.some(
        (job) =>
          job.active &&
          Boolean(job.schedule_expr?.trim()) &&
          Boolean(job.scope?.all_watchlist_sources)
      ),
    [targetWatchlistJobsQuery.data]
  )

  const {
    messages,
    isStreaming,
    error,
    toolsLoaded,
    capabilities,
    modelReadiness,
    activeModel,
    modelSupportsTools,
    sendMessage,
    stopStreaming,
    clearChat,
    addVerifiedFeed,
    addAllVerifiedFeeds,
    testUrlInline,
    buildOpenInChatPayload
  } = useWatchlistsDiscoveryChat({
    open,
    targetWatchlist,
    existingSources: resolvedExistingSources
  })

  const notifyUnscheduledIfNeeded = useCallback(() => {
    if (
      !isCurrentAccount() ||
      !targetWatchlistJobsQuery.isSuccess ||
      targetWatchlistHasAllFeedsSchedule
    ) {
      return
    }
    message.info(
      t("watchlists:sources.createdNotScheduled", "Added · Not on a schedule yet")
    )
  }, [
    isCurrentAccount,
    message,
    t,
    targetWatchlistHasAllFeedsSchedule,
    targetWatchlistJobsQuery.isSuccess
  ])

  const handleAddVerifiedFeed = useCallback<typeof addVerifiedFeed>(
    async (candidate, customName) => {
      const added = await addVerifiedFeed(candidate, customName)
      if (added) {
        notifyUnscheduledIfNeeded()
      }
      return added
    },
    [addVerifiedFeed, notifyUnscheduledIfNeeded]
  )

  const handleAddAllVerifiedFeeds = useCallback<typeof addAllVerifiedFeeds>(
    async (candidates, nameOverrides) => {
      const result = await addAllVerifiedFeeds(candidates, nameOverrides)
      if (result.created > 0) {
        notifyUnscheduledIfNeeded()
      }
      return result
    },
    [addAllVerifiedFeeds, notifyUnscheduledIfNeeded]
  )

  useLayoutEffect(() => {
    if (open) {
      if (!wasOpenRef.current) {
        restoreFocusTargetRef.current = getFocusableActiveElement()
      }
      wasOpenRef.current = true
      return
    }

    if (wasOpenRef.current) {
      wasOpenRef.current = false
      restoreFocusToElement(restoreFocusTargetRef.current)
    }
  }, [open])

  useEffect(() => {
    setDismissedError(null)
  }, [error])

  useEffect(() => {
    if (!open) return
    const container = transcriptRef.current
    if (!container) return
    container.scrollTop = container.scrollHeight
  }, [open, messages, isStreaming])

  const navigateToPath = useCallback(
    (path: string) => {
      if (onNavigate) {
        onNavigate(path)
        return
      }
      if (navigate) {
        navigate(path)
        return
      }
      if (typeof window !== "undefined") {
        window.location.hash = path.startsWith("#") ? path : `#${path}`
      }
    },
    [navigate, onNavigate]
  )

  const isServerOffline =
    connectionUxState === "error_unreachable" ||
    connectionUxState === "error_auth" ||
    connectionUxState === "unconfigured" ||
    connectionUxState === "configuring_url" ||
    connectionUxState === "configuring_auth" ||
    connectionUxState === "demo_mode"

  const isModelMissing = !activeModel || modelReadiness === null
  const isModelUnreachable = modelReadiness === "unreachable"
  const isReady = !isServerOffline && !isModelMissing && !isModelUnreachable

  const unavailableBanner = useMemo(() => {
    if (isServerOffline) {
      return {
        title: t("watchlists:discoveryChat.offlineTitle", "Server is offline"),
        description: t(
          "watchlists:discoveryChat.offlineDescription",
          "Connect to your tldw server in Settings before discovering feeds."
        )
      }
    }
    if (isModelMissing) {
      return {
        title: t(
          "watchlists:discoveryChat.noModelTitle",
          "No AI model configured"
        ),
        description: t(
          "watchlists:discoveryChat.noModelDescription",
          "Configure or select an AI model in Settings -> Providers to start discovering feeds."
        )
      }
    }
    if (isModelUnreachable) {
      return {
        title: t(
          "watchlists:discoveryChat.unreachableModelTitle",
          "Selected model is unreachable"
        ),
        description: t(
          "watchlists:discoveryChat.unreachableModelDescription",
          "Check your model provider connection in Settings -> Providers or pick another model."
        )
      }
    }
    return null
  }, [isModelMissing, isModelUnreachable, isServerOffline, t])

  const starterPrompts = useMemo(
    () => [
      t(
        "watchlists:discoveryChat.starterAiTech",
        "Find top RSS feeds for AI & tech news"
      ),
      t(
        "watchlists:discoveryChat.starterReliableNews",
        "Suggest reliable news feeds for this watchlist"
      ),
      t(
        "watchlists:discoveryChat.starterCybersecurity",
        "Discover blogs and newsletters on cybersecurity"
      ),
      t(
        "watchlists:discoveryChat.starterReleaseNotes",
        "Find official release notes and engineering blogs"
      )
    ],
    [t]
  )

  const trackedAndVerifiedUrls = useMemo(() => {
    const urls: string[] = []
    for (const source of resolvedExistingSources) {
      if (typeof source?.url === "string" && source.url.trim()) {
        urls.push(source.url)
      }
    }
    for (const msg of messages) {
      for (const candidate of msg.verifiedFeeds ?? []) {
        urls.push(candidate.resolvedUrl)
      }
    }
    return urls
  }, [messages, resolvedExistingSources])

  const handleOpenInChat = useCallback(async () => {
    const payload = buildOpenInChatPayload()
    if (!payload) return
    try {
      await setSetting(DISCUSS_WATCHLIST_PROMPT_SETTING, payload)
    } catch {
      // Best-effort persistence; still dispatch live event and navigate to Chat.
    }
    if (typeof window !== "undefined") {
      window.dispatchEvent(
        new CustomEvent("tldw:discuss-watchlist", { detail: payload })
      )
    }
    onClose()
    navigateToPath("/chat")
  }, [buildOpenInChatPayload, navigateToPath, onClose])

  const handleOpenSettingsModel = useCallback(
    (event: React.MouseEvent<HTMLElement>) => {
      event.preventDefault()
      onClose()
      navigateToPath(SETTINGS_MODEL_PATH)
    },
    [navigateToPath, onClose]
  )

  const handleSend = useCallback(() => {
    const trimmed = draft.trim()
    if (!trimmed || !isReady || isStreaming) return
    setDraft("")
    void sendMessage(trimmed)
  }, [draft, isReady, isStreaming, sendMessage])

  const handleComposerKeyDown = (
    event: React.KeyboardEvent<HTMLTextAreaElement>
  ) => {
    if (event.key !== "Enter" || event.shiftKey) return
    if (event.nativeEvent?.isComposing) return
    event.preventDefault()
    handleSend()
  }

  const handleTestProseUrl = async (url: string, messageId: string) => {
    const normKey = normalizeFeedUrlForComparison(url)
    if (testingProseUrls[normKey]) return
    setTestingProseUrls((prev) => ({ ...prev, [normKey]: true }))
    try {
      await testUrlInline(url, messageId)
    } finally {
      setTestingProseUrls((prev) => {
        const next = { ...prev }
        delete next[normKey]
        return next
      })
    }
  }

  const getToolActivityLabel = (activity: DiscoveryToolActivity): string => {
    const raw = activity.rawName.trim()
    if (
      raw === "web.search" ||
      raw.startsWith("web.search.") ||
      raw.startsWith("web_search")
    ) {
      return t("watchlists:discoveryChat.toolActivity.webSearch", "Web search")
    }
    if (raw === "watchlists.sources.test") {
      return t("watchlists:discoveryChat.toolActivity.verifyFeed", "Verify feed")
    }
    if (
      raw === "watchlists.sources.create" ||
      raw === "watchlists.sources.create_bulk"
    ) {
      return t("watchlists:discoveryChat.toolActivity.addFeed", "Add feed")
    }
    if (raw.startsWith("watchlists.") && (raw.endsWith(".list") || raw.endsWith(".get"))) {
      return t(
        "watchlists:discoveryChat.toolActivity.readWatchlists",
        "Check watchlists"
      )
    }
    return activity.label
  }

  const renderTargetWatchlistControl = () => {
    if (selectedWatchlistId != null && targetWatchlist) {
      return (
        <Badge
          variant="info"
          size="sm"
          className="max-w-[180px] truncate"
          data-testid="discovery-target-watchlist-badge"
        >
          {targetWatchlist.name}
        </Badge>
      )
    }

    if (watchlists.length > 0) {
      return (
        <Select
          size="small"
          value={effectiveAllModeWatchlistId ?? undefined}
          onChange={(nextId) => setPickerWatchlistId(Number(nextId))}
          aria-label={t(
            "watchlists:discoveryChat.targetWatchlistLabel",
            "Target watchlist"
          )}
          data-testid="discovery-target-watchlist-select"
          className="min-w-[140px] max-w-[190px]"
          options={watchlists.map((w) => ({
            value: w.id,
            label: w.name
          }))}
        />
      )
    }

    return (
      <Badge
        variant="secondary"
        size="sm"
        data-testid="discovery-target-watchlist-badge"
      >
        {t("watchlists:discoveryChat.defaultWatchlistBadge", "Default Watchlist")}
      </Badge>
    )
  }

  const renderMessage = (msg: DiscoveryChatMessage, isLast: boolean) => {
    if (msg.role === "user") {
      return (
        <div key={msg.id} className="flex justify-end">
          <div className="max-w-[85%] rounded-lg bg-primary px-3 py-2 text-sm text-primary-foreground whitespace-pre-wrap break-words">
            {msg.content}
          </div>
        </div>
      )
    }

    const excludeUrls = [
      ...trackedAndVerifiedUrls,
      ...(msg.discoveredFeeds ?? [])
    ]
    const untestedProseUrls = extractUntestedProseUrls(msg.content, excludeUrls)
    const showThinking = isStreaming && isLast && msg.content.trim().length === 0

    return (
      <div
        key={msg.id}
        className="space-y-2 rounded-lg border border-border bg-surface2/50 p-3"
      >
        {Array.isArray(msg.toolActivities) && msg.toolActivities.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {msg.toolActivities.map((activity) => (
              <Tooltip
                key={activity.id}
                title={activity.error || activity.summary || activity.rawName}
              >
                <span className="inline-flex">
                  <Badge
                    variant={
                      activity.status === "error"
                        ? "danger"
                        : activity.status === "success"
                          ? "success"
                          : "info"
                    }
                    size="sm"
                    data-testid="discovery-tool-activity"
                    data-status={activity.status}
                  >
                    {activity.status === "running" ? (
                      <LoaderCircle className="h-3 w-3 animate-spin" aria-hidden />
                    ) : activity.status === "success" ? (
                      <CheckCircle2 className="h-3 w-3" aria-hidden />
                    ) : (
                      <AlertCircle className="h-3 w-3" aria-hidden />
                    )}
                    <span>{getToolActivityLabel(activity)}</span>
                    {activity.summary ? (
                      <span className="opacity-75">· {activity.summary}</span>
                    ) : null}
                  </Badge>
                </span>
              </Tooltip>
            ))}
          </div>
        )}

        {showThinking ? (
          <div className="flex items-center gap-2 text-xs text-text-muted">
            <LoaderCircle className="h-3.5 w-3.5 animate-spin" aria-hidden />
            <span>
              {t(
                "watchlists:discoveryChat.thinking",
                "Searching and verifying feeds..."
              )}
            </span>
          </div>
        ) : msg.content.trim().length > 0 ? (
          <Markdown
            message={msg.content}
            className="prose prose-sm max-w-none break-words dark:prose-invert prose-p:leading-relaxed prose-pre:p-0"
            codeBlockVariant="compact"
            enableCodeArtifactActions={false}
          />
        ) : null}

        {msg.error && (
          <div className="text-xs text-danger" role="status">
            {msg.error}
          </div>
        )}

        <VerifiedFeedCardList
          verifiedFeeds={msg.verifiedFeeds}
          discoveredFeeds={msg.discoveredFeeds}
          onAdd={handleAddVerifiedFeed}
          onAddAll={handleAddAllVerifiedFeeds}
          onTestDiscoveredFeed={(url) => testUrlInline(url, msg.id)}
        />

        {untestedProseUrls.length > 0 && (
          <div className="space-y-1 border-t border-border/60 pt-2">
            <div className="text-xs font-medium text-text-muted">
              {t(
                "watchlists:discoveryChat.untestedUrlsLabel",
                "Untested URLs mentioned"
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {untestedProseUrls.map((url) => {
                const normKey = normalizeFeedUrlForComparison(url)
                const isTesting = Boolean(testingProseUrls[normKey])
                return (
                  <Button
                    key={normKey}
                    size="small"
                    icon={<Link2 className="h-3 w-3" aria-hidden />}
                    loading={isTesting}
                    disabled={isTesting}
                    title={url}
                    onClick={() => void handleTestProseUrl(url, msg.id)}
                    data-testid="discovery-test-prose-url"
                    className="inline-flex max-w-full items-center gap-1"
                  >
                    <span className="font-medium">
                      {t("watchlists:discoveryChat.testUrl", "Test URL")}
                    </span>
                    <span className="max-w-[200px] truncate text-xs text-text-muted">
                      {url}
                    </span>
                  </Button>
                )
              })}
            </div>
          </div>
        )}
      </div>
    )
  }

  const visibleError = error && error !== dismissedError ? error : null

  return (
    <Drawer
      rootClassName="watchlists-portal"
      open={open}
      onClose={onClose}
      placement="right"
      closable={false}
      destroyOnHidden
      size={isConstrained ? "100%" : "min(520px, 100vw)"}
      data-testid="watchlists-discovery-chat-drawer"
      afterOpenChange={(isOpen) => {
        if (!isOpen) return
        if (isReady && composerRef.current) {
          composerRef.current.focus()
        } else {
          closeButtonRef.current?.focus()
        }
      }}
      styles={{
        body: {
          padding: 0,
          display: "flex",
          flexDirection: "column",
          height: "100%"
        }
      }}
      title={
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <span className="inline-flex items-center gap-1.5 font-semibold text-text">
            <Compass className="h-4 w-4 text-accent" aria-hidden />
            <span>{t("watchlists:discoveryChat.title", "Discover Feeds")}</span>
          </span>
          {renderTargetWatchlistControl()}
        </div>
      }
      extra={
        <div className="flex items-center gap-1">
          <Tooltip title={t("watchlists:discoveryChat.clearChat", "Clear chat")}>
            <Button
              type="text"
              size="small"
              icon={<Trash2 className="h-4 w-4" aria-hidden />}
              disabled={messages.length === 0}
              onClick={clearChat}
              aria-label={t("watchlists:discoveryChat.clearChat", "Clear chat")}
              data-testid="discovery-clear-chat"
            />
          </Tooltip>
          <Button
            size="small"
            icon={<ArrowUpRight className="h-3.5 w-3.5" aria-hidden />}
            disabled={messages.length === 0}
            onClick={handleOpenInChat}
            data-testid="discovery-open-in-chat"
          >
            {t("watchlists:discoveryChat.openInChat", "Open in Chat")}
          </Button>
          <Tooltip title={t("common:close", "Close")}>
            <Button
              ref={closeButtonRef}
              type="text"
              size="small"
              icon={<X className="h-4 w-4" aria-hidden />}
              onClick={onClose}
              aria-label={t("common:close", "Close")}
              data-testid="discovery-close-drawer"
            />
          </Tooltip>
        </div>
      }
    >
      <div className="flex h-full min-h-0 flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-surface px-4 py-2">
          <div className="min-w-0 max-w-full">
            <ModelSelect showSelectedName />
          </div>

          {isReady && toolsLoaded && (
            <div className="flex flex-wrap items-center gap-1">
              {/* Tooltip attaches its trigger handlers to the span, not the Badge. */}
              {!capabilities.canWebSearch && (
                <Tooltip
                  title={t(
                    "watchlists:discoveryChat.capabilityWebSearchOffHint",
                    "Web search is off. Paste URLs or ask for recommendations to verify live."
                  )}
                >
                  <span className="inline-flex">
                    <Badge variant="secondary" data-testid="discovery-capability-no-web-search">
                      {t(
                        "watchlists:discoveryChat.capabilityWebSearchOff",
                        "Web search off"
                      )}
                    </Badge>
                  </span>
                </Tooltip>
              )}
              {!capabilities.canVerifyFeeds && (
                <Tooltip
                  title={t(
                    "watchlists:discoveryChat.capabilityPreviewOffHint",
                    "Live feed preview is disabled by server policy."
                  )}
                >
                  <span className="inline-flex">
                    <Badge variant="warning" data-testid="discovery-capability-preview-off">
                      {t(
                        "watchlists:discoveryChat.capabilityPreviewOff",
                        "Live feed preview disabled"
                      )}
                    </Badge>
                  </span>
                </Tooltip>
              )}
            </div>
          )}
        </div>

        {(unavailableBanner || (isReady && !modelSupportsTools) || visibleError) && (
          <div className="space-y-2 border-b border-border px-4 py-2.5">
            {unavailableBanner && (
              <Alert
                variant="warning"
                data-testid="discovery-unavailable-alert"
                title={unavailableBanner.title}
              >
                <p className="m-0">{unavailableBanner.description}</p>
                <a
                  href="#/settings/model"
                  className="mt-2 inline-flex min-h-8 items-center font-medium text-primary underline underline-offset-2"
                  onClick={handleOpenSettingsModel}
                  data-testid="discovery-settings-model-link"
                >
                  {t(
                    "watchlists:discoveryChat.openProviderSettings",
                    "Settings -> Providers"
                  )}
                </a>
              </Alert>
            )}

            {isReady && !modelSupportsTools && (
              <Alert
                variant="info"
                data-testid="discovery-no-tools-banner"
                title={t(
                  "watchlists:discoveryChat.noToolsTitle",
                  "Selected model does not support live tool calling"
                )}
              >
                {t(
                  "watchlists:discoveryChat.noToolsDescription",
                  "You can still ask for feed suggestions and use the inline Test URL chips to verify feeds live."
                )}
              </Alert>
            )}

            {visibleError && (
              <Alert
                key={visibleError}
                variant="error"
                dismissible
                dismissLabel={t("common:dismiss", "Dismiss")}
                onDismiss={() => setDismissedError(visibleError)}
                data-testid="discovery-error-banner"
                title={visibleError}
              />
            )}
          </div>
        )}

        <div
          ref={transcriptRef}
          className="flex-1 overflow-y-auto px-4 py-3 space-y-3"
          data-testid="discovery-chat-transcript"
        >
          {messages.length === 0 ? (
            <div className="space-y-3 py-4">
              <div className="space-y-1">
                <div className="text-sm font-medium text-text">
                  {t(
                    "watchlists:discoveryChat.emptyTitle",
                    "Find reliable feeds for your Watchlist"
                  )}
                </div>
                <p className="m-0 text-xs text-text-muted">
                  {t(
                    "watchlists:discoveryChat.emptyDescription",
                    "Ask for RSS feeds, blogs, newsletters, or monitored sites. Discovered feeds are verified live before you add them."
                  )}
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                {starterPrompts.map((prompt) => (
                  <Button
                    key={prompt}
                    size="small"
                    disabled={!isReady || isStreaming}
                    onClick={() => void sendMessage(prompt)}
                    data-testid="discovery-starter-chip"
                    className="h-auto whitespace-normal text-left py-1.5"
                  >
                    {prompt}
                  </Button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg, index) =>
              renderMessage(msg, index === messages.length - 1)
            )
          )}
        </div>

        <div className="border-t border-border bg-surface p-3">
          <div className="flex items-end gap-2">
            <Input.TextArea
              ref={composerRef}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              autoSize={{ minRows: 1, maxRows: 4 }}
              disabled={!isReady}
              aria-label={t(
                "watchlists:discoveryChat.inputLabel",
                "Discovery prompt"
              )}
              placeholder={t(
                "watchlists:discoveryChat.inputPlaceholder",
                "Ask to find RSS feeds, blogs, or paste a site URL..."
              )}
              data-testid="discovery-composer-input"
              className="flex-1"
            />
            {isStreaming ? (
              <Button
                danger
                icon={<Square className="h-3.5 w-3.5" aria-hidden />}
                onClick={stopStreaming}
                aria-label={t("watchlists:discoveryChat.stop", "Stop")}
                data-testid="discovery-stop-button"
              >
                {t("watchlists:discoveryChat.stop", "Stop")}
              </Button>
            ) : (
              <Button
                type="primary"
                icon={<Send className="h-3.5 w-3.5" aria-hidden />}
                disabled={!isReady || draft.trim().length === 0}
                onClick={handleSend}
                aria-label={t("watchlists:discoveryChat.send", "Send")}
                data-testid="discovery-send-button"
              >
                {t("watchlists:discoveryChat.send", "Send")}
              </Button>
            )}
          </div>
        </div>
      </div>
    </Drawer>
  )
}
