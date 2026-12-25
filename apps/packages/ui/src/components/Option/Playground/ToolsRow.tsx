import type { LucideIcon } from "lucide-react"
import React from "react"
import type { ToolsRowId } from "./tools-rows"

type Props = {
  id: ToolsRowId
  icon: LucideIcon
  name: string
  value: string
  /** Why an option can't be used here; shown under the value line. */
  reason?: string | null
  control: React.ReactNode
  /** Full-width content under the row, such as an open menu. */
  children?: React.ReactNode
}

/** One Tools row: icon, name, value line and one control, which the value line describes. */
export const ToolsRow: React.FC<Props> = ({ id, icon: Icon, name, value, reason, control, children }) => {
  const nameId = `tools-row-${id}-name`
  const valueId = `tools-row-${id}-value`
  const reasonId = `tools-row-${id}-reason`
  const describedBy = reason ? `${valueId} ${reasonId}` : valueId
  return (
    // A named group, so focusing the row itself (no enabled control) still says which row it is.
    <div data-tools-row={id} role="group" aria-labelledby={nameId} aria-describedby={describedBy} tabIndex={-1} className="min-w-0 rounded-md p-2 outline-none focus-visible:ring-2 focus-visible:ring-focus">
      <div className="flex min-w-0 items-start gap-2">
      <Icon className="mt-0.5 h-4 w-4 shrink-0 text-text-subtle" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <div id={nameId} className="text-sm font-medium text-text">
          {name}
        </div>
        <div id={valueId} className="truncate text-xs text-text-muted">
          {value}
        </div>
        {reason ? (
          <div id={reasonId} className="text-xs text-warn">
            {reason}
          </div>
        ) : null}
      </div>
      <div className="shrink-0">
        {React.isValidElement<{ "aria-describedby"?: string }>(control)
          ? React.cloneElement(control, { "aria-describedby": describedBy })
          : control}
      </div>
      </div>
      {children}
    </div>
  )
}
