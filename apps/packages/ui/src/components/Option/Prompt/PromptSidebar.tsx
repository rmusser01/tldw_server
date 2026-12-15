import React from "react"
import { useTranslation } from "react-i18next"
import { Link } from "react-router-dom"
import {
  PanelLeftClose,
  PanelLeftOpen,
  NotebookPen,
  Library,
  Bot,
  FlaskConical,
  Trash2,
  SlidersHorizontal,
  ExternalLink
} from "lucide-react"
import { SmartCollections } from "./SmartCollections"
import { FacetedFilters } from "./FacetedFilters"
import { FilterPresets } from "./FilterPresets"
import type { PromptSavedView, PromptSegment } from "./prompt-workspace-types"
import type { TagMatchMode } from "./custom-prompts-utils"
import type { FilterPreset } from "./useFilterPresets"

type WorkspaceItem = {
  id: PromptSegment
  label: string
  icon: React.ReactNode
  badge?: number | null
  badgeTone?: "danger" | "warn" | "neutral"
  disabled?: boolean
  disabledTitle?: string
}

type PromptSidebarProps = {
  collapsed: boolean
  onToggleCollapsed: () => void
  // Workspace segment
  selectedSegment: PromptSegment
  onSegmentChange: (s: PromptSegment) => void
  trashCount?: number
  pendingSyncCount?: number
  isOnline?: boolean
  hasStudio?: boolean | null
  // Smart views (only for custom segment)
  savedView: PromptSavedView
  onSavedViewChange: (v: PromptSavedView) => void
  smartCounts: Partial<Record<PromptSavedView, number>>
  // Faceted filters
  typeFilter: string
  onTypeFilterChange: (v: string) => void
  typeCounts: Record<string, number>
  syncFilter: string
  onSyncFilterChange: (v: string) => void
  syncCounts: Record<string, number>
  usageFilter?: "all" | "used" | "unused"
  onUsageFilterChange?: (v: "all" | "used" | "unused") => void
  tagFilter: string[]
  onTagFilterChange: (v: string[]) => void
  tagMatchMode: TagMatchMode
  onTagMatchModeChange: (v: TagMatchMode) => void
  tagCounts: Record<string, number>
  // Filter presets
  presets: FilterPreset[]
  onLoadPreset: (preset: FilterPreset) => void
  onSavePreset: (name: string) => void
  onDeletePreset: (id: string) => void
}

export const PromptSidebar: React.FC<PromptSidebarProps> = ({
  collapsed,
  onToggleCollapsed,
  selectedSegment,
  onSegmentChange,
  trashCount,
  pendingSyncCount = 0,
  isOnline = true,
  hasStudio = true,
  savedView,
  onSavedViewChange,
  smartCounts,
  typeFilter,
  onTypeFilterChange,
  typeCounts,
  syncFilter,
  onSyncFilterChange,
  syncCounts,
  usageFilter,
  onUsageFilterChange,
  tagFilter,
  onTagFilterChange,
  tagMatchMode,
  onTagMatchModeChange,
  tagCounts,
  presets,
  onLoadPreset,
  onSavePreset,
  onDeletePreset,
}) => {
  const { t } = useTranslation("settings")
  const studioDisabled = !isOnline || hasStudio === false
  const workspaces: WorkspaceItem[] = [
    {
      id: "custom",
      label: "Custom",
      icon: <NotebookPen className="size-4" />,
      badge: pendingSyncCount > 0 ? pendingSyncCount : null,
      badgeTone: "warn"
    },
    { id: "home", label: t("managePrompts.segmented.home", { defaultValue: "Home library" }), icon: <Library className="size-4" /> },
    { id: "copilot", label: "Copilot", icon: <Bot className="size-4" /> },
    {
      id: "studio",
      label: "Studio",
      icon: <FlaskConical className="size-4" />,
      disabled: studioDisabled,
      disabledTitle: !isOnline
        ? "Connect to your server to open Prompt Studio"
        : "Prompt Studio is unavailable on this server"
    },
    {
      id: "trash",
      label: "Trash",
      icon: <Trash2 className="size-4" />,
      badge: trashCount,
      badgeTone: "danger"
    },
  ]

  if (collapsed) {
    return (
      <div
        className="flex w-12 shrink-0 flex-col items-center gap-2 border-r border-border bg-surface py-3"
        data-testid="prompt-sidebar-collapsed"
      >
        <button
          type="button"
          onClick={onToggleCollapsed}
          className="inline-flex min-h-8 min-w-8 items-center justify-center rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text"
          aria-label="Expand sidebar"
          aria-expanded={false}
          data-testid="prompt-sidebar-expand"
        >
          <PanelLeftOpen className="size-4" />
        </button>
        <div className="my-1 h-px w-6 bg-border" />
        {workspaces.map((ws) => (
          <button
            key={ws.id}
            type="button"
            disabled={ws.disabled}
            onClick={() => !ws.disabled && onSegmentChange(ws.id)}
            aria-label={ws.label}
            aria-current={selectedSegment === ws.id ? "page" : undefined}
            className={`relative inline-flex min-h-8 min-w-8 items-center justify-center rounded p-1.5 transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
              selectedSegment === ws.id
                ? "bg-primary/10 text-primary-text"
                : "text-text-muted hover:bg-surface2 hover:text-text"
            }`}
            title={ws.disabled ? ws.disabledTitle : ws.label}
            data-testid={`sidebar-ws-icon-${ws.id}`}
          >
            {ws.icon}
            {ws.badge != null && ws.badge > 0 && (
              <span
                className={`absolute -right-0.5 -top-0.5 flex size-3.5 items-center justify-center rounded-full text-[9px] text-white ${
                  ws.badgeTone === "warn" ? "bg-warn" : "bg-danger"
                }`}
              >
                {ws.badge > 9 ? "9+" : ws.badge}
              </span>
            )}
          </button>
        ))}
      </div>
    )
  }

  return (
    <div
      className="flex w-60 shrink-0 flex-col border-r border-border bg-surface"
      data-testid="prompt-sidebar"
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-border px-3 py-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-text-muted">
          Prompts
        </span>
        <button
          type="button"
          onClick={onToggleCollapsed}
          className="inline-flex min-h-7 min-w-7 items-center justify-center rounded p-1 text-text-muted hover:bg-surface2 hover:text-text"
          aria-label="Collapse sidebar"
          aria-expanded={true}
          data-testid="prompt-sidebar-collapse"
        >
          <PanelLeftClose className="size-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-3 space-y-5">
        {/* Workspaces */}
        <div>
          <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-text-muted">
            Workspaces
          </h4>
          <div className="space-y-0.5">
            {workspaces.map((ws) => (
              <button
                key={ws.id}
                type="button"
                disabled={ws.disabled}
                title={ws.disabled ? ws.disabledTitle : undefined}
                aria-current={selectedSegment === ws.id ? "page" : undefined}
                data-testid={`sidebar-ws-${ws.id}`}
                onClick={() => !ws.disabled && onSegmentChange(ws.id)}
                className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
                  selectedSegment === ws.id
                    ? "bg-primary/10 text-primary-text font-medium"
                    : "text-text-muted hover:bg-surface2 hover:text-text"
                }`}
              >
                {ws.icon}
                <span className="flex-1 text-left">{ws.label}</span>
                {ws.badge != null && ws.badge > 0 && (
                  <span
                    data-testid={
                      ws.id === "custom" ? "prompts-pending-sync-count" : undefined
                    }
                    className={`rounded-full px-1.5 py-0.5 text-[11px] tabular-nums ${
                      ws.badgeTone === "warn"
                        ? "bg-warn/15 text-warn-text"
                        : "text-text-muted"
                    }`}
                  >
                    {ws.badge}
                  </span>
                )}
              </button>
            ))}
          </div>
        </div>

        {/* Smart views and filters only for custom segment */}
        {selectedSegment === "custom" && (
          <>
            <div>
              <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-text-muted">
                Quick Views
              </h4>
              <SmartCollections
                activeView={savedView}
                onViewChange={onSavedViewChange}
                counts={smartCounts}
              />
            </div>

            <FacetedFilters
              typeFilter={typeFilter}
              onTypeFilterChange={onTypeFilterChange}
              typeCounts={typeCounts}
              syncFilter={syncFilter}
              onSyncFilterChange={onSyncFilterChange}
              syncCounts={syncCounts}
              usageFilter={usageFilter}
              onUsageFilterChange={onUsageFilterChange}
              tagFilter={tagFilter}
              onTagFilterChange={onTagFilterChange}
              tagMatchMode={tagMatchMode}
              onTagMatchModeChange={onTagMatchModeChange}
              tagCounts={tagCounts}
            />

            <FilterPresets
              presets={presets}
              onLoad={onLoadPreset}
              onSave={onSavePreset}
              onDelete={onDeletePreset}
            />
          </>
        )}

        {/* Cross-App Prompt Ecosystem Signposts (ADR-147) */}
        <div className="border-t border-border pt-3 space-y-1.5" data-testid="prompt-sidebar-ecosystem-links">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-text-muted">
            Prompt Ecosystem
          </h4>
          <Link
            to="/settings/prompt"
            className="flex items-center justify-between rounded-md px-2 py-1.5 text-xs text-text-muted hover:bg-surface2 hover:text-text"
            data-testid="sidebar-link-workflow-prompts"
          >
            <span className="inline-flex items-center gap-1.5">
              <SlidersHorizontal className="size-3.5" />
              Workflow Prompts (26)
            </span>
            <ExternalLink className="size-3 opacity-70" />
          </Link>
          <div className="flex flex-wrap gap-x-2.5 gap-y-1 px-2 text-[11px] text-text-muted">
            <Link to="/characters" className="hover:text-text hover:underline">
              Characters
            </Link>
            <Link to="/skills" className="hover:text-text hover:underline">
              Skills
            </Link>
            <Link to="/evaluations" className="hover:text-text hover:underline">
              Evaluations
            </Link>
          </div>
        </div>
      </div>
    </div>
  )
}
