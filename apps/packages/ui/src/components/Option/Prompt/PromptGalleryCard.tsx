import { MessageCircle, Pen, Star, StarOff } from "lucide-react"
import React, { useMemo } from "react"
import { Checkbox, Tooltip } from "antd"
import { useTranslation } from "react-i18next"
import { SyncStatusBadge } from "./SyncStatusBadge"
import type { PromptRowVM } from "./prompt-workspace-types"

export type PromptGalleryDensity = "rich" | "compact"

const DEFAULT_FALLBACK_NAME = "prompt"

const getInitialCharacter = (value: string): string => {
  const match = value.match(/[A-Za-z0-9]/)
  return match ? match[0].toUpperCase() : "?"
}

export const hashNameToHue = (name: string): number => {
  let hash = 0
  for (let i = 0; i < name.length; i += 1) {
    hash = (hash * 31 + name.charCodeAt(i)) | 0
  }
  return Math.abs(hash) % 360
}

export const getAvatarFallbackTokens = (name?: string) => {
  const normalized = (name || DEFAULT_FALLBACK_NAME).trim().toLowerCase()
  const hue = hashNameToHue(normalized || DEFAULT_FALLBACK_NAME)
  return {
    hue,
    initial: getInitialCharacter(name || ""),
    backgroundColor: `hsl(${hue} 68% 82%)`,
    color: `hsl(${hue} 45% 20%)`
  }
}

interface PromptGalleryCardProps {
  prompt: PromptRowVM
  onClick: () => void
  density?: PromptGalleryDensity
  selected?: boolean
  selectionDisabled?: boolean
  onToggleSelect?: (selected: boolean) => void
  onToggleFavorite?: (nextFavorite: boolean) => void
  onUseInChat?: () => void
  onEdit?: () => void
  renderActions?: () => React.ReactNode
  isOnline?: boolean
  onOpenConflictResolution?: () => void
  onRetrySync?: () => void
}

export function PromptGalleryCard({
  prompt,
  onClick,
  density = "rich",
  selected = false,
  selectionDisabled = false,
  onToggleSelect,
  onToggleFavorite,
  onUseInChat,
  onEdit,
  renderActions,
  isOnline = true,
  onOpenConflictResolution,
  onRetrySync
}: PromptGalleryCardProps) {
  const { t } = useTranslation(["settings"])
  const displayName = prompt.title || "Untitled prompt"
  const previewText = (prompt.previewSystem || prompt.previewUser || "").trim()
  const displayKeywords = (prompt.keywords || [])
    .filter((kw) => kw.trim().length > 0)
    .slice(0, 3)
  const isCompact = density === "compact"
  const fallbackTokens = useMemo(
    () => getAvatarFallbackTokens(displayName),
    [displayName]
  )

  return (
    <article
      data-testid={`prompt-gallery-card-${prompt.id}`}
      className={`group relative flex w-full flex-col gap-2.5 rounded-lg border bg-surface p-3 transition-all motion-reduce:transition-none hover:border-primary/40 hover:bg-surface2/60 hover:shadow-sm ${
        selected ? "border-primary ring-2 ring-primary/20" : "border-border"
      } ${isCompact ? "min-h-[176px]" : "min-h-[232px]"}`}
    >
      {/* Top bar: selection checkbox + sync badge + favorite */}
      <div className="flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1.5">
          {onToggleSelect && (
            <Checkbox
              checked={selected}
              disabled={selectionDisabled}
              onChange={(e) => onToggleSelect(e.target.checked)}
              aria-label={`Select ${displayName}`}
              data-testid={`prompt-gallery-select-${prompt.id}`}
            />
          )}
          <div className={isOnline ? "" : "opacity-60"}>
            <SyncStatusBadge
              syncStatus={prompt.syncStatus}
              sourceSystem={prompt.sourceSystem}
              serverId={prompt.serverId}
              compact
              onClick={
                isOnline && prompt.syncStatus === "conflict"
                  ? onOpenConflictResolution
                  : undefined
              }
              onRetry={
                isOnline &&
                (prompt.syncStatus === "pending" || prompt.syncStatus === "error")
                  ? onRetrySync
                  : undefined
              }
            />
          </div>
        </div>
        {onToggleFavorite && (
          <Tooltip title={prompt.favorite ? "Remove favorite" : "Add favorite"}>
            <button
              type="button"
              data-testid={`prompt-gallery-favorite-${prompt.id}`}
              className={`inline-flex min-h-8 min-w-8 items-center justify-center rounded-full border bg-surface p-1.5 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                prompt.favorite
                  ? "border-primary/40 text-primary-text"
                  : "border-border text-text-muted hover:text-primary-text"
              }`}
              aria-label={
                prompt.favorite
                  ? `Remove ${displayName} from favorites`
                  : `Add ${displayName} to favorites`
              }
              onClick={() => onToggleFavorite(!prompt.favorite)}
            >
              {prompt.favorite ? (
                <Star className="h-3.5 w-3.5 fill-current" />
              ) : (
                <StarOff className="h-3.5 w-3.5" />
              )}
            </button>
          </Tooltip>
        )}
      </div>

      {/* Clickable card body — sibling of interactive buttons (zero nested buttons) */}
      <button
        type="button"
        onClick={onClick}
        className="flex flex-1 flex-col items-center gap-2 text-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus rounded-md"
        aria-label={
          prompt.kind === "recipe"
            ? t("managePrompts.recipe.cardOpenLabel", {
                defaultValue: "Open recipe editor for {{name}}",
                name: displayName
              })
            : `Click to preview ${displayName}`
        }
      >
        <div
          className={`relative aspect-square w-full ${isCompact ? "max-w-[76px]" : "max-w-[92px]"}`}
        >
          <div
            data-testid="prompt-gallery-fallback-avatar"
            className="flex h-full w-full items-center justify-center rounded-lg ring-2 ring-border/70 group-hover:ring-primary/30"
            style={{
              backgroundColor: fallbackTokens.backgroundColor,
              color: fallbackTokens.color
            }}
          >
            <span className="text-2xl font-semibold leading-none">
              {fallbackTokens.initial}
            </span>
          </div>
          {prompt.usageCount > 0 && (
            <Tooltip title={`${prompt.usageCount} usage(s)`}>
              <div
                data-testid={`prompt-gallery-usage-${prompt.id}`}
                className="absolute -bottom-1 -right-1 flex items-center gap-0.5 rounded-full bg-primary px-1.5 py-0.5 text-[10px] font-medium text-primary-foreground shadow-sm"
              >
                <MessageCircle className="h-3 w-3" />
                <span>{prompt.usageCount > 99 ? "99+" : prompt.usageCount}</span>
              </div>
            </Tooltip>
          )}
        </div>

        <Tooltip title={displayName} placement="bottom">
          <span className="w-full truncate text-sm font-medium text-text group-hover:text-primary-text">
            {displayName}
          </span>
        </Tooltip>

        {prompt.kind === "recipe" && (
          <div className="flex items-center justify-center gap-1">
            <span className="rounded-full border border-primary/30 bg-primary/10 px-2 py-0.5 text-[10px] font-semibold text-primary-text">
              {t("managePrompts.recipe.badge", { defaultValue: "Recipe" })}
            </span>
            <span className="text-[10px] font-medium text-text-muted">
              {prompt.recipeTarget === "system"
                ? t("managePrompts.recipe.targetSystem", {
                    defaultValue: "System"
                  })
                : t("managePrompts.recipe.targetUser", {
                    defaultValue: "User"
                  })}
            </span>
          </div>
        )}

        {!isCompact && previewText && (
          <p className="w-full line-clamp-2 text-xs leading-5 text-text-muted">
            {previewText}
          </p>
        )}

        {!isCompact && displayKeywords.length > 0 && (
          <div className="mt-0.5 flex w-full flex-wrap justify-center gap-1">
            {displayKeywords.map((kw) => (
              <span
                key={kw}
                className="rounded-full border border-border/80 bg-surface2 px-2 py-0.5 text-[10px] font-medium text-text-muted"
              >
                {kw}
              </span>
            ))}
          </div>
        )}
      </button>

      {/* Footer actions: parity with Table row */}
      <div className="mt-auto flex items-center justify-between gap-1 border-t border-border/60 pt-2">
        {renderActions ? (
          <div className="flex w-full items-center justify-end">
            {renderActions()}
          </div>
        ) : (
          <div className="flex w-full items-center justify-end gap-1">
            {onEdit && (
              <button
                type="button"
                onClick={onEdit}
                className="inline-flex min-h-8 items-center gap-1 rounded px-2 py-1 text-xs text-text-muted hover:bg-surface2 hover:text-text"
                aria-label={`Edit ${displayName}`}
              >
                <Pen className="size-3.5" />
                Edit
              </button>
            )}
            {onUseInChat && (
              <button
                type="button"
                onClick={onUseInChat}
                className="inline-flex min-h-8 items-center gap-1 rounded bg-primary/10 px-2 py-1 text-xs font-medium text-primary-text hover:bg-primary/20"
                aria-label={`Use ${displayName} in chat`}
              >
                <MessageCircle className="size-3.5" />
                Use
              </button>
            )}
          </div>
        )}
      </div>
    </article>
  )
}
