import React from "react"
import { Link } from "react-router-dom"
import type { LucideIcon } from "lucide-react"
import {
  BookOpen,
  BookText,
  CogIcon,
  Columns2,
  FolderOpen,
  GitCompare,
  Library,
  ListTodo,
  MessageSquare,
  Search,
  StickyNote,
  Upload,
  UserCog
} from "lucide-react"

import { isHostedVisibleOptionPath } from "@/routes/option-route-visibility"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { requestQuickIngestOpen } from "@/utils/quick-ingest-open"

type WorkspaceHubItem = {
  id: string
  to: string
  label: string
  icon: LucideIcon
}

const WORKSPACE_HUB_ITEMS: WorkspaceHubItem[] = [
  { id: "chat", to: "/chat", label: "Chat", icon: MessageSquare },
  { id: "knowledge", to: "/knowledge", label: "Knowledge", icon: Library },
  { id: "media", to: "/media", label: "Media", icon: BookText },
  { id: "media-multi", to: "/media-multi", label: "Media Analysis", icon: Columns2 },
  { id: "research", to: "/research-workspace", label: "Research", icon: GitCompare },
  { id: "notes", to: "/notes", label: "Notes", icon: StickyNote },
  { id: "reading", to: "/collections", label: "Reading", icon: BookOpen },
  { id: "personal-collections", to: "/personal-collections", label: "Personal collections", icon: FolderOpen },
  { id: "scheduled-tasks", to: "/scheduled-tasks", label: "Automations", icon: ListTodo },
  { id: "persona-garden", to: "/persona", label: "Persona Garden", icon: UserCog },
  { id: "settings", to: "/settings", label: "Settings", icon: CogIcon }
]

type WorkspaceHubPanelProps = {
  ownerScope?: string | null
}

export function WorkspaceHubPanel({ ownerScope }: WorkspaceHubPanelProps) {
  const items = isHostedTldwDeployment()
    ? WORKSPACE_HUB_ITEMS.filter((item) => isHostedVisibleOptionPath(item.to))
    : WORKSPACE_HUB_ITEMS

  const openCommandPalette = () => {
    if (typeof window === "undefined") return
    window.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "k",
        metaKey: true,
        ctrlKey: true,
        bubbles: true
      })
    )
  }

  return (
    <section
      className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-surface p-4"
      data-testid="home-workspace-hub"
      aria-labelledby="home-workspace-hub-heading"
    >
      <div className="flex items-center justify-between gap-2">
        <h2
          id="home-workspace-hub-heading"
          className="m-0 text-base font-semibold text-text"
        >
          Workspace Hub
        </h2>
        <button
          type="button"
          onClick={() =>
            requestQuickIngestOpen(
              ownerScope ? { source: "home_hub", ownerScope } : { source: "home_hub" },
              { focusTrigger: true }
            )
          }
          data-testid="workspace-hub-quick-ingest"
          className="inline-flex items-center gap-1 rounded-md border border-border bg-bg px-2 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          <Upload className="size-3.5" aria-hidden="true" />
          <span>Quick Ingest</span>
        </button>
      </div>

      <div className="grid grid-cols-2 gap-2" data-testid="workspace-hub-grid">
        {items.map((item) => {
          const Icon = item.icon
          return (
            <Link
              key={item.id}
              to={item.to}
              data-testid={`workspace-hub-link-${item.id}`}
              className="flex min-w-0 items-center gap-2 rounded-lg border border-border bg-bg px-3 py-2 text-xs font-medium text-text no-underline transition-colors hover:border-primary/40 hover:bg-surface2/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <Icon className="size-4 shrink-0 text-text-muted" aria-hidden="true" />
              <span className="truncate">{item.label}</span>
            </Link>
          )
        })}
      </div>

      <div className="flex items-center justify-between border-t border-border pt-2.5 text-xs">
        <button
          type="button"
          onClick={openCommandPalette}
          data-testid="workspace-hub-all-pages"
          className="inline-flex items-center gap-1.5 font-medium text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          <Search className="size-3.5" aria-hidden="true" />
          <span>All pages &amp; commands (⌘K)</span>
        </button>
        <Link
          to="/companion"
          className="font-medium text-text-muted no-underline hover:text-text hover:underline"
        >
          Memory &amp; Goals →
        </Link>
      </div>
    </section>
  )
}
