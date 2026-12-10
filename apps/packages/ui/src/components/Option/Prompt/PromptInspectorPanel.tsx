import React, { useEffect, useRef } from "react"
import { Button, Drawer, Grid, Tag, Tooltip, Typography } from "antd"
import {
  Copy,
  FlaskConical,
  History,
  Link,
  MessageCircle,
  Pen,
  Play,
  Star,
  StarOff,
  Trash2
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { SyncStatusBadge } from "./SyncStatusBadge"
import type { PromptRowVM } from "./prompt-workspace-types"

const { Paragraph, Text, Title } = Typography
const { useBreakpoint } = Grid

type PromptInspectorPanelProps = {
  open: boolean
  prompt: PromptRowVM | null
  onClose: () => void
  onEdit?: (id: string) => void
  onUseInChat?: (id: string) => void
  onDuplicate?: (id: string) => void
  onDelete?: (id: string) => void
  onToggleFavorite?: (id: string, nextFavorite: boolean) => void
  onQuickTest?: (id: string) => void
  onShareLink?: (id: string) => void
  onViewHistory?: (id: string) => void
  onPromoteToStudio?: (id: string) => void
  onOpenConflictResolution?: (id: string) => void
  onRetrySync?: (id: string) => void
}

export const PromptInspectorPanel: React.FC<PromptInspectorPanelProps> = ({
  open,
  prompt,
  onClose,
  onEdit,
  onUseInChat,
  onDuplicate,
  onDelete,
  onToggleFavorite,
  onQuickTest,
  onShareLink,
  onViewHistory,
  onPromoteToStudio,
  onOpenConflictResolution,
  onRetrySync
}) => {
  const { t } = useTranslation(["settings", "common"])
  const screens = useBreakpoint()
  const previousFocusRef = useRef<HTMLElement | null>(null)

  useEffect(() => {
    if (open) {
      previousFocusRef.current =
        document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null
    } else if (previousFocusRef.current) {
      previousFocusRef.current.focus?.()
      previousFocusRef.current = null
    }
  }, [open])

  return (
    <Drawer
      title={t("managePrompts.inspector.title", {
        defaultValue: "Prompt details"
      })}
      placement="right"
      size={screens.sm ? 420 : "100%"}
      open={open}
      onClose={onClose}
      data-testid="prompts-inspector-panel-scaffold"
    >
      {prompt ? (
        <div className="space-y-4">
          <div className="flex items-start justify-between gap-2">
            <div className="space-y-1 min-w-0">
              <Title level={5} className="!mb-0 break-words">
                {prompt.title}
              </Title>
              {prompt.author ? (
                <Text type="secondary" className="text-xs">
                  {t("managePrompts.inspector.byAuthor", {
                    defaultValue: "by {{author}}",
                    author: prompt.author
                  })}
                </Text>
              ) : null}
            </div>
            {onToggleFavorite && (
              <Tooltip
                title={
                  prompt.favorite
                    ? t("managePrompts.favorite.remove", { defaultValue: "Remove favorite" })
                    : t("managePrompts.favorite.add", { defaultValue: "Add favorite" })
                }
              >
                <button
                  type="button"
                  onClick={() => onToggleFavorite(prompt.id, !prompt.favorite)}
                  aria-label={prompt.favorite ? "Remove favorite" : "Add favorite"}
                  className="inline-flex min-h-9 min-w-9 shrink-0 items-center justify-center rounded-md border border-border bg-surface text-text-muted hover:text-primary-text"
                >
                  {prompt.favorite ? (
                    <Star className="size-4 fill-current text-primary-text" />
                  ) : (
                    <StarOff className="size-4" />
                  )}
                </button>
              </Tooltip>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <SyncStatusBadge
              syncStatus={prompt.syncStatus}
              sourceSystem={prompt.sourceSystem}
              serverId={prompt.serverId}
              compact={false}
              onClick={
                prompt.syncStatus === "conflict" && onOpenConflictResolution
                  ? () => onOpenConflictResolution(prompt.id)
                  : undefined
              }
              onRetry={
                (prompt.syncStatus === "pending" || prompt.syncStatus === "error") &&
                onRetrySync
                  ? () => onRetrySync(prompt.id)
                  : undefined
              }
            />
            <Tag>
              {t("managePrompts.inspector.uses", {
                defaultValue: "{{count}} uses",
                count: prompt.usageCount
              })}
            </Tag>
            {prompt.keywords.slice(0, 3).map((keyword) => (
              <Tag key={`${prompt.id}-${keyword}`}>{keyword}</Tag>
            ))}
            {prompt.keywords.length > 3 ? (
              <Tooltip title={prompt.keywords.slice(3).join(", ")}>
                <Tag>+{prompt.keywords.length - 3}</Tag>
              </Tooltip>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              type="primary"
              icon={<MessageCircle className="size-4" />}
              onClick={() => onUseInChat?.(prompt.id)}
            >
              {t("managePrompts.inspector.use", { defaultValue: "Use" })}
            </Button>
            <Button
              icon={<Pen className="size-4" />}
              onClick={() => onEdit?.(prompt.id)}
            >
              {t("common:edit", { defaultValue: "Edit" })}
            </Button>
            {onQuickTest && (
              <Button
                icon={<Play className="size-4" />}
                onClick={() => onQuickTest(prompt.id)}
              >
                {t("managePrompts.quickTest.action", { defaultValue: "Quick test" })}
              </Button>
            )}
            {onViewHistory && (
              <Button
                icon={<History className="size-4" />}
                onClick={() => onViewHistory(prompt.id)}
              >
                {t("managePrompts.versionHistory", { defaultValue: "History" })}
              </Button>
            )}
            {onPromoteToStudio && (
              <Button
                icon={<FlaskConical className="size-4" />}
                onClick={() => onPromoteToStudio(prompt.id)}
              >
                {t("managePrompts.studio.promoteShort", { defaultValue: "Studio" })}
              </Button>
            )}
            {onShareLink && (
              <Button
                icon={<Link className="size-4" />}
                onClick={() => onShareLink(prompt.id)}
              >
                {t("managePrompts.share.copyLinkShort", { defaultValue: "Share" })}
              </Button>
            )}
            <Button
              icon={<Copy className="size-4" />}
              onClick={() => onDuplicate?.(prompt.id)}
            >
              {t("managePrompts.tooltip.duplicate", { defaultValue: "Duplicate" })}
            </Button>
            <Button
              danger
              icon={<Trash2 className="size-4" />}
              onClick={() => onDelete?.(prompt.id)}
            >
              {t("common:delete", { defaultValue: "Delete" })}
            </Button>
          </div>

          {prompt.previewSystem ? (
            <div className="space-y-1">
              <Text strong className="text-xs uppercase tracking-wide text-text-muted">
                {t("managePrompts.inspector.systemPrompt", {
                  defaultValue: "System prompt"
                })}
              </Text>
              <Paragraph className="!mb-0 whitespace-pre-wrap rounded border border-border bg-surface2 p-3 text-sm">
                {prompt.previewSystem}
              </Paragraph>
            </div>
          ) : null}

          {prompt.previewUser ? (
            <div className="space-y-1">
              <Text strong className="text-xs uppercase tracking-wide text-text-muted">
                {t("managePrompts.inspector.userPrompt", {
                  defaultValue: "User prompt"
                })}
              </Text>
              <Paragraph className="!mb-0 whitespace-pre-wrap rounded border border-border bg-surface2 p-3 text-sm">
                {prompt.previewUser}
              </Paragraph>
            </div>
          ) : null}

          {prompt.details ? (
            <div className="space-y-1">
              <Text strong className="text-xs uppercase tracking-wide text-text-muted">
                {t("managePrompts.inspector.notes", { defaultValue: "Notes" })}
              </Text>
              <Paragraph className="!mb-0 whitespace-pre-wrap text-sm text-text-muted">
                {prompt.details}
              </Paragraph>
            </div>
          ) : null}
        </div>
      ) : (
        <Text type="secondary">
          {t("managePrompts.inspector.empty", {
            defaultValue: "Select a prompt to inspect details."
          })}
        </Text>
      )}
    </Drawer>
  )
}
