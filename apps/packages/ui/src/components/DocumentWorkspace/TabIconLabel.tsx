import React from "react"
import { Tooltip } from "antd"

interface TabIconLabelProps {
  label: string
  icon: React.ReactNode
}

export const TabIconLabel: React.FC<TabIconLabelProps> = ({ label, icon }) => (
  <Tooltip title={label}>
    <span
      className="flex min-w-[38px] flex-col items-center gap-0.5 px-0.5"
      aria-label={label}
    >
      <span aria-hidden="true">{icon}</span>
      <span className="text-[11px] font-medium leading-none">
        {label}
      </span>
    </span>
  </Tooltip>
)

export default TabIconLabel
