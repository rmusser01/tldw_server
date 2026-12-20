import React from "react"
import { X } from "lucide-react"
import { useTranslation } from "react-i18next"
import { FEATURE_FLAGS, useFeatureFlag } from "@/hooks/useFeatureFlags"

type Props = {
  labels: readonly string[]
  description?: string
  onRemove: (label: string) => void
  focusFilter: () => void
}

export function WorkspaceFilterChips({ labels, description, onRemove, focusFilter }: Props) {
  const [enabled] = useFeatureFlag(FEATURE_FLAGS.WORKSPACE_FILTER_CHIPS)
  const { t } = useTranslation("common")
  const descriptionId = React.useId()
  if (!enabled || !labels.length) return null

  return (
    <div
      role="group"
      aria-describedby={description ? descriptionId : undefined}
      aria-label={t("common:activeWorkspaceFilters", "Active filters")}
      className="mt-1 flex max-h-32 min-w-0 flex-wrap gap-1 overflow-y-auto p-1">
      {description && (
        <span id={descriptionId} className="w-full text-caption text-text-muted [overflow-wrap:anywhere]">
          {description}
        </span>
      )}
      {labels.map(label => (
        <button
          key={label}
          type="button"
          aria-label={t("common:removeWorkspaceFilter", {
            defaultValue: "Remove filter {{title}}", title: label
          })}
          className="inline-flex min-h-7 min-w-0 max-w-full items-center gap-1 rounded-lg border border-border bg-surface2 px-2 text-left text-caption text-text hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus [@media(pointer:coarse)]:min-h-11"
          onClick={({ currentTarget }) => {
            const neighbor = currentTarget.nextElementSibling ?? currentTarget.previousElementSibling
            if (neighbor instanceof HTMLButtonElement) neighbor.focus()
            else focusFilter()
            onRemove(label)
          }}>
          <span className="min-w-0 [overflow-wrap:anywhere]">{label}</span>
          <X aria-hidden="true" className="size-3.5 shrink-0" />
        </button>
      ))}
    </div>
  )
}
