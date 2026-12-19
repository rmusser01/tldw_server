import React from "react"
import { Check } from "lucide-react"
import { useTranslation } from "react-i18next"
import { FEATURE_FLAGS, useFeatureFlag } from "@/hooks/useFeatureFlags"

// Keep the trial local to each mounted list. Changing spacing must not replace
// the current rows, their selection, or the active search.
export function useWorkspaceListDensity() {
  const [enabled] = useFeatureFlag(FEATURE_FLAGS.WORKSPACE_LIST_DENSITY)
  const [compact, setCompact] = React.useState(false)
  const { t } = useTranslation("common")
  return {
    compact: enabled && compact,
    toggle: enabled ? (
      <button
        type="button"
        aria-pressed={compact}
        onClick={() => setCompact(value => !value)}
        className="mt-1 inline-flex min-h-7 max-w-full items-center gap-1 rounded-lg border border-border px-2 text-caption text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus aria-pressed:bg-surface2 [@media(pointer:coarse)]:min-h-11">
        <Check aria-hidden="true" className={compact ? "size-3.5" : "invisible size-3.5"} />
        {t("compactRows", "Compact rows")}
      </button>
    ) : null
  }
}
