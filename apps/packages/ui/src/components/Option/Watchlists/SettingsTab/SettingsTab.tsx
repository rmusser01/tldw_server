import React, { useCallback, useEffect, useState } from "react"
import { Button, Card, Descriptions, Skeleton, Switch } from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { Bell, Clock, ExternalLink, RefreshCw } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { Alert } from "@/components/ui/primitives/Alert"
import { useInvalidateWatchlists, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { readerError } from "../shared/ReaderActions"
import { getReadingSync, setReadingSync, getWatchlistSettings } from "@/services/watchlists"
import { useWatchlistsStore } from "@/store/watchlists"
import { formatRetention } from "./retention-label"
import { WatchlistsHelpTooltip } from "../shared"
import { WATCHLISTS_HELP_DOCS } from "../shared/help-docs"

const useSafeNavigate = () => {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

export const ReadingSettings = () => {
  const message = useAntdMessage()
  const { t } = useTranslation(["watchlists", "common"])
  const preference = useWatchlistsStore((state) => state.readingPreference)
  const setPreference = useWatchlistsStore((state) => state.setReadingPreference)
  const request = React.useRef<AbortController>()
  const [busy, setBusy] = useState(false)
  const load = useCallback(async () => {
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    setBusy(true)
    try {
      const result = await getReadingSync(controller.signal)
      if (!controller.signal.aborted) setPreference(result)
    } catch {
      if (!controller.signal.aborted) setPreference(null)
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }, [setPreference])

  useEffect(() => {
    void load()
    return () => request.current?.abort()
  }, [load])

  const changeMode = async (unified: boolean) => {
    if (!preference?.reader_ready || busy) return
    const signal = request.current?.signal
    setBusy(true)
    try {
      const result = await setReadingSync(unified ? "unified" : "watchlists_only", preference.version)
      if (!signal?.aborted) setPreference(result)
    } catch (error) {
      if (signal?.aborted) return
      message.error(readerError(error, t))
      await load()
    } finally {
      setBusy(false)
    }
  }

  const unified = preference?.mode === "unified"
  const label = t("watchlists:reader.unified", "Unified reading")
  return (
    <Card title={t("watchlists:reader.settings", "Reading settings")}>
      <div className="flex items-center gap-3">
        <Switch
          aria-label={label}
          checked={unified}
          loading={busy}
          disabled={!preference?.reader_ready || busy}
          onChange={changeMode}
        />
        {preference && !preference.reader_ready && (
          <span>{t("watchlists:reader.setupPending", "Reading synchronization is unavailable until setup finishes.")}</span>
        )}
        {preference?.reader_ready ? (unified ? label : t("watchlists:reader.isolated", "Watchlists only")) : (
          <Button size="small" disabled={busy} onClick={load}>
            {t("watchlists:reader.reload", "Reload reading preference")}
          </Button>
        )}
      </div>
      <p className="mt-2 text-sm text-text-muted">
        {t("watchlists:reader.help", "Unified reading syncs read and unread actions with verified Collections articles in both directions. Watchlists only keeps them separate. Changes apply to future actions across your account. Existing decisions stay unchanged.")}
      </p>
    </Card>
  )
}

export const SettingsTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const navigate = useSafeNavigate()
  const showInternalDiagnostics = process.env.NEXT_PUBLIC_WATCHLISTS_SHOW_INTERNAL_DIAGNOSTICS === "true"
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)

  const settingsQuery = useWatchlistsQuery("settings", {}, ({ signal }) => getWatchlistSettings(signal))
  const settings = settingsQuery.data
  const settingsLoading = settingsQuery.isFetching
  const invalidate = useInvalidateWatchlists()

  useEffect(() => {
    if (settingsQuery.errorUpdatedAt) {
      message.error(t("watchlists:settings.fetchError", "Failed to load settings"))
    }
  }, [message, settingsQuery.errorUpdatedAt, t])

  const handleOpenNotifications = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (navigate) {
      event.preventDefault()
      navigate("/notifications")
    }
  }

  const handleOpenTrackedTopics = () => {
    if (typeof window !== "undefined") {
      ;(window as { __tldwWatchlistsOpenAlertsTopics?: boolean }).__tldwWatchlistsOpenAlertsTopics = true
      window.dispatchEvent(new Event("tldw-watchlists-open-alerts-topics"))
    }
    setActiveTab?.("alerts")
  }

  return (
    <div className="space-y-6">
      {/* Toolbar */}
      <ReadingSettings />
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="text-sm text-text-muted">
          {t("watchlists:settings.description", "How long reports are kept, notification preferences, and workspace defaults.")}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <a
            href="#/notifications"
            onClick={handleOpenNotifications}
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-sm font-medium text-primary hover:bg-surface2"
            data-testid="settings-notifications-link"
          >
            <Bell className="h-4 w-4" aria-hidden="true" />
            {t("watchlists:settings.notificationsLink", "Global notification inbox & run alerts")}
          </a>
          <Button
            icon={<RefreshCw className="h-4 w-4" />}
            onClick={() => {
              void invalidate("settings")
            }}
            loading={settingsLoading}
          >
            {t("common:refresh", "Refresh")}
          </Button>
        </div>
      </div>

      <div className="grid gap-6">
        {/* Server Retention & Diagnostics */}
        {settingsLoading && !settings ? (
          <Card>
            <Skeleton active />
          </Card>
        ) : settings ? (
          <>
            <Card
              title={
                <span className="flex items-center gap-2">
                  <Clock className="h-4 w-4" />
                  {t("watchlists:settings.ttl.title", "How long reports are kept")}
                </span>
              }
            >
              <Descriptions column={1} size="small">
                <Descriptions.Item label={t("watchlists:settings.ttl.defaultOutput", "Reports")}>
                  {formatRetention(settings.default_output_ttl_seconds, t)}
                </Descriptions.Item>
                <Descriptions.Item label={t("watchlists:settings.ttl.temporaryOutput", "Temporary reports and previews")}>
                  {formatRetention(settings.temporary_output_ttl_seconds, t)}
                </Descriptions.Item>
              </Descriptions>
              <Alert
                className="mt-4"
                variant="info"
                title={t("watchlists:settings.ttl.note", "Set on the server by an administrator.")}
              />
            </Card>

            {showInternalDiagnostics && (
              <Card
                title={t("watchlists:settings.diagnostics.title", "Internal diagnostics")}
              >
                <Descriptions column={1} size="small">
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.forumsEnabled", "Forums enabled")}>
                    {settings.forums_enabled ? t("common:yes", "Yes") : t("common:no", "No")}
                  </Descriptions.Item>
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.forumsDefaultTopN", "Forum default top N")}>
                    {typeof settings.forum_default_top_n === "number" ? settings.forum_default_top_n : 20}
                  </Descriptions.Item>
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.sharingMode", "Sharing mode")}>
                    {settings.sharing_mode || t("watchlists:settings.diagnostics.adminCrossUser", "admin_cross_user")}
                  </Descriptions.Item>
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.backend", "Watchlists backend")}>
                    {settings.watchlists_backend || "sqlite"}
                  </Descriptions.Item>
                </Descriptions>
                <Alert
                  className="mt-4"
                  variant="info"
                  title={t(
                    "watchlists:settings.diagnostics.note",
                    "Internal diagnostics are enabled for this environment."
                  )}
                />
              </Card>
            )}
          </>
        ) : (
          <Alert
            variant="warning"
            title={t("watchlists:settings.unavailable", "Settings unavailable")}
            action={{
              label: t("watchlists:errors.retry", "Retry"),
              onClick: () => void settingsQuery.refetch(),
              loading: settingsLoading
            }}
          >
            {t("watchlists:settings.unavailableDesc", "Could not load server settings. Make sure the server is running.")}
          </Alert>
        )}

        {/* Canonical Tracked Topics redirect card (ADR-141 / A-01: single home in Alerts → Tracked topics) */}
        <Card
          title={t("watchlists:settings.clusters.trackedTopicsTitle", "Tracked topics")}
          data-testid="settings-tracked-topics-link-card"
        >
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-sm text-text-muted">
              <span>
                {t(
                  "watchlists:settings.clusters.movedHint",
                  "Manage tracked topic subscriptions per monitor under Alerts → Tracked topics."
                )}
              </span>
              <a
                href={WATCHLISTS_HELP_DOCS.claimClusters}
                target="_blank"
                rel="noreferrer"
                className="text-primary hover:underline"
              >
                {t("watchlists:help.learnMore", "Learn more")}
              </a>
              <WatchlistsHelpTooltip topic="claimClusters" />
            </div>
            <div>
              <Button
                icon={<ExternalLink className="h-4 w-4" aria-hidden />}
                onClick={handleOpenTrackedTopics}
                data-testid="settings-open-tracked-topics"
              >
                {t("watchlists:settings.clusters.openInAlerts", "Open Tracked topics in Alerts")}
              </Button>
            </div>
          </div>
        </Card>
      </div>
    </div>
  )
}
