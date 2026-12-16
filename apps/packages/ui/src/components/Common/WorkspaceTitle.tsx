import React from "react"
import { Pencil } from "lucide-react"
import { FEATURE_FLAGS, useFeatureFlag } from "@/hooks/useFeatureFlags"

type WorkspaceTitleProps = {
  children: React.ReactNode
  editLabel: string
  onEdit?: () => void
  editableByDefault?: boolean
}

export const WorkspaceTitle = React.forwardRef<HTMLButtonElement, WorkspaceTitleProps>(
  function WorkspaceTitle({ children, editLabel, onEdit, editableByDefault = false }, ref) {
    const [trial] = useFeatureFlag(FEATURE_FLAGS.WORKSPACE_TITLE)
    if (!onEdit || (!trial && !editableByDefault)) return <>{children}</>

    return (
      <button
        ref={ref}
        type="button"
        title={editLabel}
        onClick={onEdit}
        className={`w-full rounded-lg text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
          trial
            ? "flex min-h-7 min-w-0 items-center gap-1 px-1 hover:bg-surface2 focus-visible:ring-inset [@media(pointer:coarse)]:min-h-11"
            : "block truncate focus-visible:ring-offset-2 focus-visible:ring-offset-bg"
        }`}
      >
        {trial ? (
          <>
            <span className="truncate">{children}</span>
            <Pencil className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          </>
        ) : children}
      </button>
    )
  }
)
