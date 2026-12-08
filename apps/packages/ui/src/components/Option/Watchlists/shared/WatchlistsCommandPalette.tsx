import React, { useCallback, useEffect, useMemo, useState } from "react"
import { Input, Modal } from "antd"
import {
  BellRing,
  BookOpen,
  CalendarClock,
  Download,
  FileOutput,
  FileText,
  LayoutDashboard,
  Newspaper,
  Play,
  Plus,
  RefreshCw,
  Rss,
  Search,
  Settings,
  Sparkles
} from "lucide-react"
import { useTranslation } from "react-i18next"

export interface CommandPaletteCommand {
  id: string
  label: string
  icon: React.ReactNode
  category: "navigate" | "create" | "action"
  keywords?: string[]
  onExecute: () => void
}

interface WatchlistsCommandPaletteProps {
  open: boolean
  onClose: () => void
  commands: CommandPaletteCommand[]
}

const CATEGORIES = ["navigate", "create", "action"] as const
const CATEGORY_LABELS: Record<(typeof CATEGORIES)[number], string> = {
  navigate: "Navigate",
  create: "Create",
  action: "Actions"
}
const LISTBOX_ID = "watchlists-command-list"
const optionId = (command: CommandPaletteCommand): string => `watchlists-command-${command.id}`

export const WatchlistsCommandPalette: React.FC<WatchlistsCommandPaletteProps> = ({
  open,
  onClose,
  commands
}) => {
  const { t } = useTranslation(["watchlists"])
  const [query, setQuery] = useState("")
  const [activeIndex, setActiveIndex] = useState(0)

  // Grouped order is also keyboard order.
  const results = useMemo(() => {
    const q = query.trim().toLowerCase()
    const matches = q
      ? commands.filter((command) =>
          [command.label, command.id, ...(command.keywords ?? [])].some((text) => text.toLowerCase().includes(q))
        )
      : commands
    return CATEGORIES.flatMap((category) => matches.filter((command) => command.category === category))
  }, [commands, query])

  useEffect(() => setActiveIndex(0), [query, open])

  const active = results[Math.min(activeIndex, results.length - 1)]

  useEffect(() => {
    if (!open || !active) return
    document.getElementById(optionId(active))?.scrollIntoView?.({ block: "nearest" })
  }, [active, open])

  const execute = useCallback(
    (command: CommandPaletteCommand | undefined) => {
      if (!command) return
      onClose()
      setQuery("")
      command.onExecute()
    },
    [onClose]
  )

  const handleKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === "Enter") {
      event.preventDefault()
      execute(active)
      return
    }
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0
    if (step === 0 || results.length === 0) return
    event.preventDefault()
    setActiveIndex((index) => (Math.min(index, results.length - 1) + step + results.length) % results.length)
  }

  return (
    <Modal
      open={open}
      onCancel={onClose}
      afterClose={() => setQuery("")}
      footer={null}
      closable={false}
      width={480}
      styles={{ body: { padding: 0 } }}
      data-testid="watchlists-command-palette"
    >
      <div className="p-3 pb-0">
        <Input
          prefix={<Search className="h-4 w-4 text-text-muted" />}
          placeholder={t("watchlists:commandPalette.placeholder", "Type a command or search...")}
          aria-label={t("watchlists:commandPalette.placeholder", "Type a command or search...")}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={handleKeyDown}
          role="combobox"
          aria-expanded
          aria-controls={LISTBOX_ID}
          aria-activedescendant={active ? optionId(active) : undefined}
          autoFocus
          allowClear
          data-testid="watchlists-command-palette-input"
        />
      </div>
      <div className="max-h-[300px] overflow-y-auto p-3">
        {results.length === 0 ? (
          <div className="py-4 text-center text-sm text-text-muted" role="status">
            {t("watchlists:commandPalette.noResults", "No matching commands")}
          </div>
        ) : (
          <div
            id={LISTBOX_ID}
            role="listbox"
            aria-label={t("watchlists:commandPalette.open", "Command palette")}
          >
            {results.map((command, index) => (
              <React.Fragment key={command.id}>
                {command.category !== results[index - 1]?.category && (
                  <div className="mb-1 mt-2 text-xs font-medium uppercase text-text-muted" role="presentation">
                    {t(`watchlists:commandPalette.categories.${command.category}`, CATEGORY_LABELS[command.category])}
                  </div>
                )}
                <div
                  id={optionId(command)}
                  role="option"
                  aria-selected={command === active}
                  className={`flex cursor-pointer items-center gap-2 rounded px-2 py-1.5 text-sm ${
                    command === active ? "bg-primary/15" : "hover:bg-surface-hover"
                  }`}
                  onClick={() => execute(command)}
                  onMouseMove={() => setActiveIndex(index)}
                  data-testid={optionId(command)}
                >
                  <span className="text-text-muted">{command.icon}</span>
                  <span className="flex-1">{command.label}</span>
                </div>
              </React.Fragment>
            ))}
          </div>
        )}
      </div>
      <div className="border-t border-border px-3 py-2 text-xs text-text-muted">
        {t("watchlists:commandPalette.keyHint", "Press . on this page to open commands.")}
      </div>
    </Modal>
  )
}

/** Commands that work from anywhere in the module; row actions stay in their tables. */
export const useWatchlistsCommands = (actions: {
  setActiveTab: (tab: string) => void
  openSourceForm: () => void
  openJobForm: () => void
  openSettings: () => void
  refreshCurrentView: () => void
  startTour: () => void
  createWatchlist: () => void
  exportSources: () => void
  exportRuns: () => void
  openDiscoveryChat?: () => void
  openStarterLists?: () => void
}): CommandPaletteCommand[] => {
  const { t } = useTranslation(["watchlists"])

  return useMemo(() => {
    const navigate = (
      id: string,
      tab: string,
      label: string,
      icon: React.ReactNode,
      keywords: string[]
    ): CommandPaletteCommand => ({
      id,
      label,
      icon,
      category: "navigate",
      keywords,
      onExecute: () => actions.setActiveTab(tab)
    })

    return [
      navigate("nav-overview", "overview", t("watchlists:commandPalette.commands.openOverview", "Open Overview"), <LayoutDashboard className="h-4 w-4" />, ["home", "health", "briefing"]),
      navigate("nav-feeds", "sources", t("watchlists:commandPalette.commands.openFeeds", "Open Feeds"), <Rss className="h-4 w-4" />, ["sources", "rss"]),
      navigate("nav-monitors", "jobs", t("watchlists:commandPalette.commands.openMonitors", "Open Monitors"), <CalendarClock className="h-4 w-4" />, ["jobs", "schedule"]),
      navigate("nav-articles", "items", t("watchlists:commandPalette.commands.openArticles", "Open Updates"), <Newspaper className="h-4 w-4" />, ["items", "articles", "content"]),
      navigate("nav-activity", "runs", t("watchlists:commandPalette.commands.openActivity", "Open Activity"), <Play className="h-4 w-4" />, ["runs", "history"]),
      navigate("nav-alerts", "alerts", t("watchlists:commandPalette.commands.openAlerts", "Open Alerts"), <BellRing className="h-4 w-4" />, ["rules", "matches"]),
      navigate("nav-reports", "outputs", t("watchlists:commandPalette.commands.openReports", "Open Reports"), <FileOutput className="h-4 w-4" />, ["outputs", "briefings"]),
      navigate("nav-templates", "templates", t("watchlists:commandPalette.commands.openTemplates", "Open Templates"), <FileText className="h-4 w-4" />, ["format"]),
      {
        id: "create-watchlist",
        label: t("watchlists:containers.create", "Create Watchlist"),
        icon: <Plus className="h-4 w-4" />,
        category: "create",
        keywords: ["new", "wizard", "setup", "briefing", "digest", "audio"],
        onExecute: actions.createWatchlist
      },
      {
        id: "create-feed",
        label: t("watchlists:commandPalette.commands.createFeed", "Add feed"),
        icon: <Plus className="h-4 w-4" />,
        category: "create",
        keywords: ["new", "create", "source"],
        onExecute: () => {
          actions.setActiveTab("sources")
          actions.openSourceForm()
        }
      },
      {
        id: "create-monitor",
        label: t("watchlists:commandPalette.commands.createMonitor", "Add monitor"),
        icon: <Plus className="h-4 w-4" />,
        category: "create",
        keywords: ["new", "create", "job"],
        onExecute: () => {
          actions.setActiveTab("jobs")
          actions.openJobForm()
        }
      },
      ...(actions.openDiscoveryChat
        ? [
            {
              id: "action-discover-feeds",
              label: t("watchlists:commandPalette.commands.discoverFeeds", "Discover feeds with AI"),
              icon: <Sparkles className="h-4 w-4" />,
              category: "action" as const,
              keywords: ["ai", "discover", "find", "rss", "feeds", "chat", "assistant"],
              onExecute: actions.openDiscoveryChat
            }
          ]
        : []),
      ...(actions.openStarterLists
        ? [
            {
              id: "action-browse-starter-lists",
              label: t("watchlists:commandPalette.commands.browseStarterLists", "Browse starter feed lists"),
              icon: <BookOpen className="h-4 w-4" />,
              category: "action" as const,
              keywords: ["starter", "curated", "packs", "news", "rss", "feeds", "onboarding"],
              onExecute: actions.openStarterLists
            }
          ]
        : []),
      {
        id: "action-refresh",
        label: t("watchlists:commandPalette.commands.refresh", "Refresh current view"),
        icon: <RefreshCw className="h-4 w-4" />,
        category: "action",
        keywords: ["reload", "update"],
        onExecute: actions.refreshCurrentView
      },
      {
        id: "action-export-sources",
        label: t("watchlists:commandPalette.commands.exportSources", "Export feeds OPML"),
        icon: <Download className="h-4 w-4" />,
        category: "action",
        keywords: ["opml", "sources"],
        onExecute: actions.exportSources
      },
      {
        id: "action-export-runs",
        label: t("watchlists:commandPalette.commands.exportRuns", "Export activity CSV"),
        icon: <Download className="h-4 w-4" />,
        category: "action",
        keywords: ["csv", "runs"],
        onExecute: actions.exportRuns
      },
      {
        id: "action-settings",
        label: t("watchlists:commandPalette.commands.openSettings", "Open settings"),
        icon: <Settings className="h-4 w-4" />,
        category: "action",
        keywords: ["preferences", "config"],
        onExecute: actions.openSettings
      },
      {
        id: "action-tour",
        label: t("watchlists:commandPalette.commands.startTour", "Start guided tour"),
        icon: <Play className="h-4 w-4" />,
        category: "action",
        keywords: ["guide", "help", "onboarding"],
        onExecute: actions.startTour
      }
    ]
  }, [actions, t])
}
