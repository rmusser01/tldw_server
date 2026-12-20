import React from "react"
import { useTranslation } from "react-i18next"
import {
  AlertCircle,
  Check,
  ChevronDown,
  HelpCircle,
  Loader2,
  Mail,
  ShieldAlert,
  Sparkles
} from "lucide-react"
import type {
  ChatAttentionItem,
  ChatAttentionKind
} from "@/store/chat-attention"
import { cn } from "@/libs/utils"

export interface NeedsAttentionSectionProps {
  items: ChatAttentionItem[]
  onSelectItem: (item: ChatAttentionItem) => void
  onDismissItem?: (item: ChatAttentionItem) => void
}

const getAttentionIcon = (kind: ChatAttentionKind) => {
  switch (kind) {
    case "needs_approval":
      return <ShieldAlert className="size-3.5 shrink-0 text-warn" aria-hidden="true" />
    case "ask_user":
      return <HelpCircle className="size-3.5 shrink-0 text-warn" aria-hidden="true" />
    case "blocked_failed":
      return <AlertCircle className="size-3.5 shrink-0 text-danger" aria-hidden="true" />
    case "running":
      return (
        <Loader2
          className="size-3.5 shrink-0 animate-spin text-primary"
          aria-hidden="true"
        />
      )
    case "unseen_result":
      return <Sparkles className="size-3.5 shrink-0 text-primaryStrong" aria-hidden="true" />
    case "manual_unread":
    default:
      return <Mail className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
  }
}

export const NeedsAttentionSection: React.FC<NeedsAttentionSectionProps> = ({
  items,
  onSelectItem,
  onDismissItem
}) => {
  const { t } = useTranslation(["common"])
  const [expanded, setExpanded] = React.useState(true)

  // Calm default: completely hidden when there is nothing needing attention.
  if (items.length === 0) {
    return null
  }

  return (
    <section
      data-testid="chat-sidebar-needs-attention"
      aria-label={t(
        "common:chatSidebar.needsAttention",
        "Needs attention"
      )}
      className="border-b border-border bg-surface/50"
    >
      <button
        type="button"
        aria-expanded={expanded}
        aria-controls="chat-sidebar-needs-attention-list"
        onClick={() => setExpanded((prev) => !prev)}
        className="group flex w-full items-center justify-between px-3 py-2 text-left hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-text">
          <span>
            {t("common:chatSidebar.needsAttention", "Needs attention")}
          </span>
          <span
            data-testid="chat-sidebar-needs-attention-count"
            className="rounded-full border border-border bg-surface2 px-1.5 py-0.5 text-caption font-medium text-text tabular-nums"
          >
            {items.length}
          </span>
        </span>
        <ChevronDown
          className={cn(
            "size-4 text-text-muted transition-transform group-hover:text-text",
            expanded ? "rotate-0" : "-rotate-90"
          )}
          aria-hidden="true"
        />
      </button>

      {expanded && (
        <ul
          id="chat-sidebar-needs-attention-list"
          className="space-y-1 px-2 pb-2"
        >
          {items.map((item) => {
            const canDismiss =
              Boolean(onDismissItem) &&
              (item.kind === "manual_unread" || item.kind === "unseen_result")
            return (
              <li
                key={`${item.targetKind}:${item.id}`}
                data-testid="chat-sidebar-attention-item"
                data-attention-kind={item.kind}
                className="group/item flex items-center gap-1 rounded-md border border-border/70 bg-surface px-2 py-1.5 hover:bg-surface2"
              >
                <button
                  type="button"
                  onClick={() => onSelectItem(item)}
                  className="flex min-w-0 flex-1 items-start gap-2 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-focus rounded-lg"
                >
                  <span className="mt-0.5">{getAttentionIcon(item.kind)}</span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-xs font-medium text-text">
                      {item.title}
                    </span>
                    <span className="block text-caption text-text-muted">
                      {item.label}
                    </span>
                  </span>
                </button>
                {canDismiss && onDismissItem && (
                  <button
                    type="button"
                    aria-label={t(
                      "common:chatSidebar.markRead",
                      "Mark as read"
                    )}
                    title={t("common:chatSidebar.markRead", "Mark as read")}
                    onClick={() => onDismissItem(item)}
                    className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-text-muted hover:bg-surface hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <Check className="size-3.5" aria-hidden="true" />
                  </button>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
