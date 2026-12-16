import React from "react"
import { Popover } from "antd"
import { Info } from "lucide-react"
import { FEATURE_FLAGS, useFeatureFlag } from "@/hooks/useFeatureFlags"

type WorkspaceSaveDetailsProps = {
  detail: string
  children: React.ReactNode
  fallback: React.ReactNode
}

// The header supplies its acknowledged state. Opening details never starts a
// save or creates a second live announcement.
export function WorkspaceSaveDetails({ detail, children, fallback }: WorkspaceSaveDetailsProps) {
  const [enabled] = useFeatureFlag(FEATURE_FLAGS.WORKSPACE_SAVE_DETAILS)
  const [open, setOpen] = React.useState(false)
  React.useEffect(() => setOpen(false), [detail, enabled])
  if (!enabled || !detail) return <>{fallback}</>

  return (
    <Popover
      placement="bottom"
      trigger="click"
      open={open}
      onOpenChange={setOpen}
      destroyOnHidden
      content={<span className="block max-w-[min(18rem,70vw)] text-control [overflow-wrap:anywhere]">{detail}</span>}
    >
      <button
        type="button"
        aria-expanded={open}
        onBlur={() => setOpen(false)}
        onKeyDown={event => {
          if (event.key !== "Escape" || !open) return
          event.stopPropagation()
          event.preventDefault()
          setOpen(false)
        }}
        className="inline-flex min-h-7 min-w-0 max-w-full whitespace-normal items-center gap-1 rounded-lg text-left text-caption hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus [@media(pointer:coarse)]:min-h-11"
      >
        {children}
        <Info className="size-3.5 shrink-0" aria-hidden="true" />
      </button>
    </Popover>
  )
}
