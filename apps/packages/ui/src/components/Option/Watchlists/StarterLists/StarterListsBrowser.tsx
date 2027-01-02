import React, { useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Checkbox,
  Empty,
  Input,
  Radio,
  Select,
  Spin,
  Switch
} from "antd"
import {
  ArrowLeft,
  BookOpen,
  Briefcase,
  Code2,
  Cpu,
  ExternalLink,
  FlaskConical,
  Globe,
  Landmark,
  Newspaper,
  Radio as RadioIcon,
  Rss,
  Search,
  Shield,
  Compass,
  type LucideIcon
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives/Alert"
import { Badge } from "@/components/ui/primitives/Badge"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import {
  useAssertCurrentWatchlistsAccount,
  useInvalidateWatchlists,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import {
  applyWatchlistStarterList,
  fetchWatchlistJobs,
  fetchWatchlistStarterLists
} from "@/services/watchlists"
import type {
  StarterListApplyRequest,
  StarterListApplyResponse,
  StarterListPack,
  StarterListSchedulePreset
} from "@/types/watchlists"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { trackWatchlistsOnboardingTelemetry } from "@/utils/watchlists-onboarding-telemetry"
import { mapWatchlistsError } from "../shared/watchlists-error"

export interface StarterListsBrowserProps {
  activeWatchlist?: { id: number; name: string } | null
  defaultTargetMode?: "create" | "current"
  allowCurrentWatchlistTarget?: boolean
  onApplied?: (response: StarterListApplyResponse) => void
  onOpenDiscoveryChat?: () => void
  onCancel?: () => void
}

const STANDARD_DOMAINS = ["news", "general", "cti_osint"] as const

const PACK_ICON_MAP: Record<string, LucideIcon> = {
  globe: Globe,
  cpu: Cpu,
  "flask-conical": FlaskConical,
  shield: Shield,
  briefcase: Briefcase,
  landmark: Landmark,
  "code-2": Code2,
  newspaper: Newspaper,
  rss: Rss,
  "book-open": BookOpen,
  sparkles: Compass,
  radio: RadioIcon
}

const renderPackIcon = (iconKey: string): React.ReactNode => {
  const IconComponent = Object.prototype.hasOwnProperty.call(
    PACK_ICON_MAP,
    iconKey
  )
    ? PACK_ICON_MAP[iconKey]
    : Rss
  return <IconComponent className="h-4 w-4 shrink-0 text-primary" aria-hidden />
}

const resolveBrowserTimezone = (): string => {
  try {
    const resolved = Intl.DateTimeFormat().resolvedOptions().timeZone
    return typeof resolved === "string" && resolved.trim().length > 0 ? resolved : "UTC"
  } catch {
    return "UTC"
  }
}

const toSafeHttpUrl = (rawUrl: string): string | null => {
  const safe = safeExternalUrl(rawUrl)
  if (!safe) return null
  try {
    const parsed = new URL(safe)
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? safe : null
  } catch {
    return null
  }
}

const isAbortError = (error: unknown): boolean =>
  Boolean(
    error &&
      typeof error === "object" &&
      "name" in error &&
      (error as { name?: unknown }).name === "AbortError"
  )

const getDefaultSelectedUrls = (
  pack: StarterListPack,
  mode: "create" | "current"
): string[] => {
  if (mode === "create") {
    return pack.feeds.map((feed) => feed.url)
  }
  return pack.feeds
    .filter((feed) => !feed.already_in_watchlist)
    .map((feed) => feed.url)
}

const matchesPackQuery = (pack: StarterListPack, needle: string): boolean => {
  if (!needle) return true
  const check = (value: string | null | undefined): boolean =>
    typeof value === "string" && value.toLowerCase().includes(needle)

  if (check(pack.name) || check(pack.description)) return true
  if (Array.isArray(pack.tags) && pack.tags.some(check)) return true

  return pack.feeds.some(
    (feed) =>
      check(feed.name) ||
      check(feed.description) ||
      check(feed.region) ||
      (Array.isArray(feed.tags) && feed.tags.some(check))
  )
}

export const StarterListsBrowser: React.FC<StarterListsBrowserProps> = ({
  activeWatchlist = null,
  defaultTargetMode,
  allowCurrentWatchlistTarget = true,
  onApplied,
  onOpenDiscoveryChat,
  onCancel
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const notification = useAntdNotification()
  const invalidateWatchlists = useInvalidateWatchlists()
  const assertCurrentAccount = useAssertCurrentWatchlistsAccount()

  const canTargetCurrent =
    activeWatchlist != null && allowCurrentWatchlistTarget !== false
  const resolvedDefaultMode: "create" | "current" = canTargetCurrent
    ? (defaultTargetMode ?? "current")
    : "create"

  const [domainFilter, setDomainFilter] = useState<string>("all")
  const [searchQuery, setSearchQuery] = useState<string>("")
  const [selectedPackId, setSelectedPackId] = useState<string | null>(null)
  const [targetMode, setTargetMode] = useState<"create" | "current">(resolvedDefaultMode)
  const [watchlistName, setWatchlistName] = useState<string>("")
  const [createMonitor, setCreateMonitor] = useState<boolean>(true)
  const [schedulePreset, setSchedulePreset] =
    useState<StarterListSchedulePreset>("daily")
  const [timezone, setTimezone] = useState<string>(() => resolveBrowserTimezone())
  const [selectedUrls, setSelectedUrls] = useState<string[]>([])
  const [applying, setApplying] = useState<boolean>(false)
  const [applyError, setApplyError] = useState<string | null>(null)
  const watchlistNameId = React.useId()
  const schedulePresetId = React.useId()
  const timezoneId = React.useId()

  const initializedContextRef = useRef<{
    packId: string
    watchlistId: number | null
    canTargetCurrent: boolean
    defaultMode: "create" | "current"
  } | null>(null)

  const starterListsQuery = useWatchlistsQuery(
    "starter-lists",
    { watchlist_id: activeWatchlist?.id ?? null },
    ({ signal }) =>
      fetchWatchlistStarterLists(
        activeWatchlist ? { watchlist_id: activeWatchlist.id } : undefined,
        signal
      )
  )

  const activeWatchlistJobsParams = {
    watchlist_id: activeWatchlist?.id ?? undefined,
    page: 1,
    size: 200
  }
  const activeWatchlistJobsQuery = useWatchlistsQuery(
    "jobs",
    activeWatchlistJobsParams,
    ({ signal }) => fetchWatchlistJobs(activeWatchlistJobsParams, signal),
    { enabled: canTargetCurrent && activeWatchlist != null }
  )
  const activeWatchlistJobs = Array.isArray(activeWatchlistJobsQuery.data?.items)
    ? activeWatchlistJobsQuery.data.items
    : []
  const hasActiveScheduledMonitor = activeWatchlistJobs.some(
    (job) => job.active && Boolean(job.schedule_expr?.trim())
  )
  const hasActiveScheduledAllFeedsMonitor = activeWatchlistJobs.some(
    (job) =>
      job.active &&
      Boolean(job.schedule_expr?.trim()) &&
      Boolean(job.scope?.all_watchlist_sources)
  )

  const packs = useMemo(
    () => (Array.isArray(starterListsQuery.data?.packs) ? starterListsQuery.data.packs : []),
    [starterListsQuery.data?.packs]
  )

  const selectedPack = useMemo(
    () => (selectedPackId ? packs.find((pack) => pack.id === selectedPackId) ?? null : null),
    [packs, selectedPackId]
  )

  useEffect(() => {
    if (!selectedPack) {
      initializedContextRef.current = null
      return
    }
    const activeId = activeWatchlist?.id ?? null
    const prev = initializedContextRef.current
    if (
      prev &&
      prev.packId === selectedPack.id &&
      prev.watchlistId === activeId &&
      prev.canTargetCurrent === canTargetCurrent &&
      prev.defaultMode === resolvedDefaultMode
    ) {
      return
    }
    initializedContextRef.current = {
      packId: selectedPack.id,
      watchlistId: activeId,
      canTargetCurrent,
      defaultMode: resolvedDefaultMode
    }
    setTargetMode(resolvedDefaultMode)
    setSelectedUrls(getDefaultSelectedUrls(selectedPack, resolvedDefaultMode))
    setWatchlistName(selectedPack.name)
    setCreateMonitor(selectedPack.recommended_schedule !== "none")
    setSchedulePreset(selectedPack.recommended_schedule)
    setTimezone(resolveBrowserTimezone())
    setApplyError(null)
  }, [
    activeWatchlist?.id,
    canTargetCurrent,
    resolvedDefaultMode,
    selectedPack
  ])

  const domainOptions = useMemo(() => {
    const extras = new Set<string>()
    for (const pack of packs) {
      if (
        pack.domain &&
        !(STANDARD_DOMAINS as readonly string[]).includes(pack.domain)
      ) {
        extras.add(pack.domain)
      }
    }
    return ["all", ...STANDARD_DOMAINS, ...Array.from(extras)]
  }, [packs])

  const getDomainLabel = (domain: string): string => {
    switch (domain) {
      case "all":
        return t("watchlists:starterLists.domains.all", "All")
      case "news":
        return t("watchlists:starterLists.domains.news", "News")
      case "general":
        return t("watchlists:starterLists.domains.general", "General")
      case "cti_osint":
        return t("watchlists:starterLists.domains.ctiOsint", "CTI / OSINT")
      default:
        return domain
    }
  }

  const filteredPacks = useMemo(() => {
    const needle = searchQuery.trim().toLowerCase()
    return packs.filter((pack) => {
      if (domainFilter !== "all" && pack.domain !== domainFilter) return false
      return matchesPackQuery(pack, needle)
    })
  }, [domainFilter, packs, searchQuery])

  const openPack = (pack: StarterListPack) => {
    initializedContextRef.current = {
      packId: pack.id,
      watchlistId: activeWatchlist?.id ?? null,
      canTargetCurrent,
      defaultMode: resolvedDefaultMode
    }
    setSelectedPackId(pack.id)
    setTargetMode(resolvedDefaultMode)
    setSelectedUrls(getDefaultSelectedUrls(pack, resolvedDefaultMode))
    setWatchlistName(pack.name)
    setCreateMonitor(pack.recommended_schedule !== "none")
    setSchedulePreset(pack.recommended_schedule)
    setTimezone(resolveBrowserTimezone())
    setApplyError(null)
  }

  const closePackDetail = () => {
    initializedContextRef.current = null
    setSelectedPackId(null)
    setApplyError(null)
  }

  const effectiveTargetMode: "create" | "current" = canTargetCurrent ? targetMode : "create"

  const handleTargetModeChange = (nextMode: "create" | "current") => {
    setTargetMode(nextMode)
    setApplyError(null)
    if (selectedPack) {
      setSelectedUrls(getDefaultSelectedUrls(selectedPack, nextMode))
    }
  }

  const selectedUrlSet = useMemo(() => new Set(selectedUrls), [selectedUrls])

  const toggleFeedUrl = (url: string, checked: boolean) => {
    setApplyError(null)
    setSelectedUrls((prev) => {
      const next = new Set(prev)
      if (checked) {
        next.add(url)
      } else {
        next.delete(url)
      }
      return selectedPack
        ? selectedPack.feeds.map((f) => f.url).filter((u) => next.has(u))
        : Array.from(next)
    })
  }

  const handleSelectAll = () => {
    if (!selectedPack) return
    setApplyError(null)
    setSelectedUrls(selectedPack.feeds.map((feed) => feed.url))
  }

  const handleDeselectAll = () => {
    setApplyError(null)
    setSelectedUrls([])
  }

  if (starterListsQuery.isLoading) {
    return (
      <div
        className="flex min-h-[220px] flex-col items-center justify-center gap-2 py-8"
        data-testid="starter-lists-loading"
      >
        <Spin />
        <span className="text-xs text-text-muted">
          {t("watchlists:starterLists.loading", "Loading starter packs...")}
        </span>
      </div>
    )
  }

  if (starterListsQuery.isError) {
    const mapped = mapWatchlistsError(starterListsQuery.error, {
      context: t("watchlists:starterLists.errorContext", "starter packs"),
      t
    })
    return (
      <div className="space-y-3">
        <Alert
          variant="error"
          title={mapped.title}
          data-testid="starter-lists-error"
          action={{
            label: t("common:retry", "Retry"),
            onClick: () => void starterListsQuery.refetch(),
            "data-testid": "starter-lists-retry"
          }}
        >
          {mapped.description}
        </Alert>
        {onCancel && (
          <div className="flex justify-end">
            <Button onClick={onCancel}>{t("common:cancel", "Cancel")}</Button>
          </div>
        )}
      </div>
    )
  }

  if (packs.length === 0) {
    return (
      <div className="space-y-3 py-6" data-testid="starter-lists-empty">
        <Empty
          description={t(
            "watchlists:starterLists.emptyCatalog",
            "No starter packs are available."
          )}
        />
        {onCancel && (
          <div className="flex justify-end">
            <Button onClick={onCancel}>{t("common:cancel", "Cancel")}</Button>
          </div>
        )}
      </div>
    )
  }

  if (selectedPack) {
    const allAlreadyInWatchlist =
      effectiveTargetMode === "current" &&
      selectedPack.feeds.length > 0 &&
      selectedPack.feeds.every((feed) => feed.already_in_watchlist)
    const showAllAlreadyAddedNote =
      allAlreadyInWatchlist && selectedUrls.length === 0
    const applyDisabled =
      selectedUrls.length === 0 ||
      (effectiveTargetMode === "create" && watchlistName.trim().length === 0)

    const showCurrentMonitorToggle =
      effectiveTargetMode === "current" &&
      activeWatchlist != null &&
      activeWatchlistJobsQuery.isSuccess &&
      !hasActiveScheduledMonitor
    const showCurrentAutoUpdateNote =
      effectiveTargetMode === "current" &&
      activeWatchlist != null &&
      activeWatchlistJobsQuery.isSuccess &&
      hasActiveScheduledAllFeedsMonitor

    const handleApply = async () => {
      if (applying || applyDisabled) return
      setApplying(true)
      setApplyError(null)
      try {
        assertCurrentAccount()
        const payload: StarterListApplyRequest =
          effectiveTargetMode === "current" && activeWatchlist
            ? {
                target_watchlist_id: activeWatchlist.id,
                selected_urls: selectedUrls,
                create_monitor: showCurrentMonitorToggle ? createMonitor : false,
                ...(showCurrentMonitorToggle && createMonitor
                  ? {
                      schedule_preset: schedulePreset,
                      timezone: timezone.trim() || resolveBrowserTimezone()
                    }
                  : {})
              }
            : {
                watchlist_name: watchlistName.trim(),
                selected_urls: selectedUrls,
                create_monitor: createMonitor,
                ...(createMonitor
                  ? {
                      schedule_preset: schedulePreset,
                      timezone: timezone.trim() || resolveBrowserTimezone()
                    }
                  : {})
              }

        const response = await applyWatchlistStarterList(selectedPack.id, payload)
        assertCurrentAccount()

        await invalidateWatchlists()
        assertCurrentAccount()

        void trackWatchlistsOnboardingTelemetry({
          type: "starter_pack_applied",
          packId: selectedPack.id,
          createdWatchlist: response.created_watchlist,
          sourcesCreated: response.sources_created,
          createMonitor: Boolean(response.monitor_job)
        })

        const noticeKey = `starter-pack-applied-${selectedPack.id}`
        const summaryTitle = response.created_watchlist
          ? t("watchlists:starterLists.appliedCreatedTitle", "Created {{name}}", {
              name: response.watchlist.name
            })
          : t("watchlists:starterLists.appliedUpdatedTitle", "Updated {{name}}", {
              name: response.watchlist.name
            })
        const summaryDescription =
          response.sources_existing > 0
            ? t(
                "watchlists:starterLists.appliedSummaryWithExisting",
                response.sources_created === 1
                  ? "Added {{count}} new feed ({{existing}} already tracked) to {{name}}."
                  : "Added {{count}} new feeds ({{existing}} already tracked) to {{name}}.",
                {
                  count: response.sources_created,
                  existing: response.sources_existing,
                  name: response.watchlist.name
                }
              )
            : t(
                "watchlists:starterLists.appliedSummary",
                response.sources_created === 1
                  ? "Added {{count}} feed to {{name}}."
                  : "Added {{count}} feeds to {{name}}.",
                {
                  count: response.sources_created,
                  name: response.watchlist.name
                }
              )

        notification.success({
          key: noticeKey,
          title: summaryTitle,
          description: summaryDescription,
          placement: "bottomRight",
          duration: 6,
          ...(onOpenDiscoveryChat
            ? {
                actions: (
                  <Button
                    size="small"
                    type="link"
                    data-testid="starter-lists-discover-more-ai"
                    onClick={() => {
                      notification.destroy(noticeKey)
                      onOpenDiscoveryChat()
                    }}
                  >
                    {t(
                      "watchlists:starterLists.discoverMoreWithAi",
                      "Discover more with AI"
                    )}
                  </Button>
                )
              }
            : {})
        })

        onApplied?.(response)
      } catch (err) {
        if (isAbortError(err)) {
          return
        }
        const mapped = mapWatchlistsError(err, {
          context: selectedPack.name,
          operationLabel: t(
            "watchlists:starterLists.applyOperation",
            "apply starter list"
          ),
          t
        })
        setApplyError(mapped.description || mapped.title)
      } finally {
        setApplying(false)
      }
    }

    return (
      <div className="space-y-4" data-testid="starter-pack-detail">
        <div className="flex items-start justify-between gap-2">
          <div className="space-y-1 min-w-0">
            <Button
              type="link"
              size="small"
              icon={<ArrowLeft className="h-3.5 w-3.5" aria-hidden />}
              disabled={applying}
              onClick={closePackDetail}
              className="px-0 h-auto"
              data-testid="starter-pack-back"
            >
              {t("watchlists:starterLists.backToLists", "Back to starter packs")}
            </Button>
            <div className="flex items-center gap-2">
              {renderPackIcon(selectedPack.icon)}
              <h3 className="m-0 text-base font-semibold text-text">
                {selectedPack.name}
              </h3>
            </div>
            <p className="m-0 text-xs text-text-muted">
              {selectedPack.description}
            </p>
          </div>
        </div>

        {canTargetCurrent && activeWatchlist && (
          <div className="space-y-1.5">
            <Radio.Group
              optionType="button"
              buttonStyle="solid"
              disabled={applying}
              value={effectiveTargetMode}
              onChange={(event) =>
                handleTargetModeChange(event.target.value as "create" | "current")
              }
              aria-label={t(
                "watchlists:starterLists.targetMode.label",
                "Target destination"
              )}
              data-testid="starter-pack-target-mode"
            >
              <Radio.Button value="create" data-testid="starter-pack-target-create">
                {t(
                  "watchlists:starterLists.targetMode.createNew",
                  "Create new Watchlist"
                )}
              </Radio.Button>
              <Radio.Button value="current" data-testid="starter-pack-target-current">
                {t(
                  "watchlists:starterLists.targetMode.addToCurrent",
                  "Add to current Watchlist ({{name}})",
                  { name: activeWatchlist.name }
                )}
              </Radio.Button>
            </Radio.Group>
          </div>
        )}

        {(effectiveTargetMode === "create" || showCurrentMonitorToggle) && (
          <div className="space-y-3 rounded-lg border border-border bg-surface2/40 p-3">
            {effectiveTargetMode === "create" && (
              <div className="space-y-1">
                <label
                  htmlFor={watchlistNameId}
                  className="block text-xs font-medium text-text"
                >
                  {t(
                    "watchlists:starterLists.watchlistNameLabel",
                    "Watchlist name"
                  )}
                </label>
                <Input
                  id={watchlistNameId}
                  disabled={applying}
                  value={watchlistName}
                  onChange={(event) => {
                    setWatchlistName(event.target.value)
                    setApplyError(null)
                  }}
                  placeholder={t(
                    "watchlists:starterLists.watchlistNamePlaceholder",
                    "Enter a Watchlist name"
                  )}
                  data-testid="starter-pack-watchlist-name"
                />
              </div>
            )}

            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-text">
                {effectiveTargetMode === "current"
                  ? t(
                      "watchlists:starterLists.createDailyMonitor",
                      "Create daily monitor"
                    )
                  : t(
                      "watchlists:starterLists.scheduleStarterMonitor",
                      "Schedule starter monitor"
                    )}
              </span>
              <Switch
                checked={createMonitor}
                disabled={applying}
                onChange={(checked) => setCreateMonitor(checked)}
                aria-label={
                  effectiveTargetMode === "current"
                    ? t(
                        "watchlists:starterLists.createDailyMonitor",
                        "Create daily monitor"
                      )
                    : t(
                        "watchlists:starterLists.scheduleStarterMonitor",
                        "Schedule starter monitor"
                      )
                }
                data-testid="starter-pack-create-monitor"
              />
            </div>

            {createMonitor && (
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div className="space-y-1">
                  <label
                    htmlFor={schedulePresetId}
                    className="block text-xs text-text-muted"
                  >
                    {t(
                      "watchlists:starterLists.schedulePresetLabel",
                      "Monitor schedule"
                    )}
                  </label>
                  <Select
                    id={schedulePresetId}
                    disabled={applying}
                    className="w-full"
                    value={schedulePreset}
                    onChange={(nextValue) =>
                      setSchedulePreset(nextValue as StarterListSchedulePreset)
                    }
                    aria-label={t(
                      "watchlists:starterLists.schedulePresetLabel",
                      "Monitor schedule"
                    )}
                    data-testid="starter-pack-schedule-preset"
                    options={[
                      {
                        value: "daily",
                        label: t(
                          "watchlists:starterLists.schedule.daily",
                          "Daily (08:00)"
                        )
                      },
                      {
                        value: "weekdays",
                        label: t(
                          "watchlists:starterLists.schedule.weekdays",
                          "Weekdays (Mon-Fri 08:00)"
                        )
                      },
                      {
                        value: "hourly",
                        label: t(
                          "watchlists:starterLists.schedule.hourly",
                          "Hourly"
                        )
                      },
                      {
                        value: "none",
                        label: t(
                          "watchlists:starterLists.schedule.none",
                          "Manual only (no schedule)"
                        )
                      }
                    ]}
                  />
                </div>
                <div className="space-y-1">
                  <label
                    htmlFor={timezoneId}
                    className="block text-xs text-text-muted"
                  >
                    {t("watchlists:starterLists.timezoneLabel", "Timezone")}
                  </label>
                  <select
                    id={timezoneId}
                    disabled={applying}
                    value={timezone}
                    onChange={(event) => setTimezone(event.target.value)}
                    aria-label={t(
                      "watchlists:starterLists.timezoneLabel",
                      "Timezone"
                    )}
                    data-testid="starter-pack-timezone"
                    className="h-8 w-full rounded-md border border-border bg-surface px-2.5 text-sm text-text focus-visible:border-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    {Array.from(
                      new Set([
                        timezone || "UTC",
                        "UTC",
                        ...((typeof Intl !== "undefined" &&
                        typeof (Intl as { supportedValuesOf?: (key: string) => string[] }).supportedValuesOf === "function")
                          ? (Intl as { supportedValuesOf: (key: string) => string[] }).supportedValuesOf("timeZone")
                          : [
                              "America/New_York",
                              "America/Chicago",
                              "America/Denver",
                              "America/Los_Angeles",
                              "Europe/London",
                              "Europe/Berlin",
                              "Europe/Paris",
                              "Asia/Tokyo",
                              "Asia/Singapore",
                              "Australia/Sydney"
                            ])
                      ])
                    ).map((tz) => (
                      <option key={tz} value={tz}>
                        {tz}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}
          </div>
        )}

        {showCurrentAutoUpdateNote && (
          <Alert
            variant="info"
            data-testid="starter-pack-auto-update-note"
          >
            {t(
              "watchlists:starterLists.autoUpdateNote",
              "Newly added feeds will auto-update on your existing scheduled monitor."
            )}
          </Alert>
        )}

        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-xs font-medium text-text">
                {t(
                  "watchlists:starterLists.feedsHeading",
                  "Feeds in this pack"
                )}
              </span>
              <span
                className="text-xs text-text-muted"
                data-testid="starter-pack-selected-count"
              >
                {t(
                  "watchlists:starterLists.selectedCount",
                  "{{selected}} of {{total}} selected",
                  {
                    selected: selectedUrls.length,
                    total: selectedPack.feeds.length
                  }
                )}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              <Button
                size="small"
                disabled={
                  applying || selectedUrls.length === selectedPack.feeds.length
                }
                onClick={handleSelectAll}
                data-testid="starter-pack-select-all"
              >
                {t("watchlists:starterLists.selectAll", "Select all")}
              </Button>
              <Button
                size="small"
                disabled={applying || selectedUrls.length === 0}
                onClick={handleDeselectAll}
                data-testid="starter-pack-deselect-all"
              >
                {t("watchlists:starterLists.deselectAll", "Deselect all")}
              </Button>
            </div>
          </div>

          <div className="max-h-[300px] space-y-2 overflow-y-auto pr-1">
            {selectedPack.feeds.map((feed, index) => {
              const safeHref = toSafeHttpUrl(feed.url)
              const isChecked = selectedUrlSet.has(feed.url)
              return (
                <div
                  key={feed.url}
                  className="rounded-lg border border-border bg-surface p-2.5 space-y-1"
                  data-testid={`starter-feed-row-${index}`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Checkbox
                      checked={isChecked}
                      disabled={applying}
                      onChange={(event) =>
                        toggleFeedUrl(feed.url, event.target.checked)
                      }
                      data-testid={`starter-feed-checkbox-${index}`}
                    >
                      <span className="font-medium text-text">{feed.name}</span>
                    </Checkbox>
                    <div className="flex flex-wrap items-center gap-1">
                      {feed.already_in_watchlist ? (
                        <Badge variant="secondary">
                          {t(
                            "watchlists:starterLists.inThisWatchlist",
                            "In this watchlist"
                          )}
                        </Badge>
                      ) : feed.already_subscribed ? (
                        <Badge variant="info">
                          {t(
                            "watchlists:starterLists.inAnotherWatchlist",
                            "In another watchlist"
                          )}
                        </Badge>
                      ) : null}
                      {feed.paywall_free && (
                        <Badge variant="success">
                          {t(
                            "watchlists:starterLists.paywallFree",
                            "Paywall-free"
                          )}
                        </Badge>
                      )}
                      {feed.region && (
                        <Badge variant="secondary" size="sm">{feed.region}</Badge>
                      )}
                    </div>
                  </div>
                  <p className="m-0 pl-6 text-xs text-text-muted">
                    {feed.description}
                  </p>
                  <div className="pl-6 text-xs">
                    {safeHref ? (
                      <a
                        href={safeHref}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-primary hover:underline break-all"
                        data-testid={`starter-feed-link-${index}`}
                      >
                        <span>{safeHref}</span>
                        <ExternalLink className="h-3 w-3 shrink-0" aria-hidden />
                      </a>
                    ) : (
                      <span className="text-text-muted break-all">{feed.url}</span>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {showAllAlreadyAddedNote && (
          <Alert
            variant="info"
            title={t(
              "watchlists:starterLists.allFeedsAlreadyAdded",
              "All feeds in this pack are already in this watchlist"
            )}
            data-testid="starter-pack-all-added-note"
          />
        )}

        {applyError && (
          <Alert
            variant="error"
            title={applyError}
            data-testid="starter-pack-apply-error"
          />
        )}

        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
          {onCancel && (
            <Button onClick={onCancel} disabled={applying}>
              {t("common:cancel", "Cancel")}
            </Button>
          )}
          <Button
            type="primary"
            loading={applying}
            disabled={applyDisabled}
            onClick={() => void handleApply()}
            data-testid="starter-pack-apply-button"
          >
            {effectiveTargetMode === "create"
              ? t(
                  "watchlists:starterLists.applyCreate",
                  "Create Watchlist & add feeds"
                )
              : t(
                  "watchlists:starterLists.applyAddToCurrent",
                  "Add to current Watchlist"
                )}
          </Button>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-4" data-testid="starter-lists-browser">
      <div className="space-y-2.5">
        <Input
          allowClear
          value={searchQuery}
          onChange={(event) => setSearchQuery(event.target.value)}
          prefix={<Search className="h-4 w-4 text-text-muted" aria-hidden />}
          placeholder={t(
            "watchlists:starterLists.searchPlaceholder",
            "Search starter packs or feeds..."
          )}
          aria-label={t(
            "watchlists:starterLists.searchLabel",
            "Search starter packs"
          )}
          data-testid="starter-lists-search"
        />

        <div
          className="flex flex-wrap items-center gap-1.5"
          role="group"
          aria-label={t(
            "watchlists:starterLists.domains.filterLabel",
            "Filter by domain"
          )}
        >
          {domainOptions.map((domain) => {
            const active = domainFilter === domain
            return (
              <Button
                key={domain}
                size="small"
                type={active ? "primary" : "default"}
                aria-pressed={active}
                onClick={() => setDomainFilter(domain)}
                data-testid={`starter-domain-pill-${domain}`}
              >
                {getDomainLabel(domain)}
              </Button>
            )
          })}
        </div>
      </div>

      {filteredPacks.length === 0 ? (
        <div className="py-4 text-center" data-testid="starter-lists-no-matches">
          <Empty
            description={t(
              "watchlists:starterLists.noMatchingPacks",
              "No starter packs match your filter."
            )}
          >
            <div className="flex flex-wrap items-center justify-center gap-2">
              <Button
                size="small"
                onClick={() => {
                  setDomainFilter("all")
                  setSearchQuery("")
                }}
              >
                {t("watchlists:starterLists.resetFilters", "Reset filters")}
              </Button>
              {onOpenDiscoveryChat && (
                <Button
                  type="primary"
                  size="small"
                  icon={<Compass className="h-3.5 w-3.5" aria-hidden />}
                  onClick={onOpenDiscoveryChat}
                  data-testid="starter-lists-empty-discover-ai"
                >
                  {t(
                    "watchlists:starterLists.discoverMoreWithAi",
                    "Discover more with AI"
                  )}
                </Button>
              )}
            </div>
          </Empty>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {filteredPacks.map((pack) => {
            const addedCount = activeWatchlist
              ? pack.in_watchlist_count
              : pack.subscribed_count
            return (
              <button
                key={pack.id}
                type="button"
                onClick={() => openPack(pack)}
                data-testid={`starter-pack-card-${pack.id}`}
                className="flex flex-col justify-between gap-2 rounded-lg border border-border bg-surface p-3 text-left transition-colors hover:border-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
              >
                <div className="space-y-1.5 w-full">
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      {renderPackIcon(pack.icon)}
                      <span className="font-semibold text-sm text-text truncate">
                        {pack.name}
                      </span>
                    </div>
                    <Badge variant="secondary" size="sm" className="shrink-0">
                      {t(
                        "watchlists:starterLists.feedCount",
                        pack.feed_count === 1
                          ? "{{count}} feed"
                          : "{{count}} feeds",
                        { count: pack.feed_count }
                      )}
                    </Badge>
                  </div>
                  <p className="m-0 text-xs text-text-muted line-clamp-2">
                    {pack.description}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-1 pt-1">
                  {addedCount > 0 && (
                    <Badge
                      variant="info"
                      data-testid={`starter-pack-added-badge-${pack.id}`}
                    >
                      {t(
                        "watchlists:starterLists.alreadyAddedCount",
                        "{{count}} already added",
                        { count: addedCount }
                      )}
                    </Badge>
                  )}
                  {pack.tags.map((tag) => (
                    <Badge key={tag} variant="secondary" size="sm">
                      {tag}
                    </Badge>
                  ))}
                </div>
              </button>
            )
          })}
        </div>
      )}

      {(onOpenDiscoveryChat || onCancel) && (
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <div>
            {onOpenDiscoveryChat && (
              <Button
                type="link"
                size="small"
                icon={<Compass className="h-3.5 w-3.5" aria-hidden />}
                onClick={onOpenDiscoveryChat}
                data-testid="starter-lists-footer-discover-ai"
              >
                {t(
                  "watchlists:starterLists.discoverMoreWithAi",
                  "Discover more with AI"
                )}
              </Button>
            )}
          </div>
          {onCancel && (
            <Button onClick={onCancel}>{t("common:cancel", "Cancel")}</Button>
          )}
        </div>
      )}
    </div>
  )
}
