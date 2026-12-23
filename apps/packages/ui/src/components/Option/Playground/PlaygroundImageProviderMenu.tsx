import type { MenuProps } from "antd"
import { ChevronRight, ImageIcon } from "lucide-react"
import { useTranslation } from "react-i18next"
import { MenuButton } from "@/components/a11y/MenuButton"

type PlaygroundImageProviderMenuProps = {
  items: MenuProps["items"]
  currentKey: string
  providerLabel: string
  triggerLabel: string
}

export function PlaygroundImageProviderMenu({
  items,
  currentKey,
  providerLabel,
  triggerLabel
}: PlaygroundImageProviderMenuProps) {
  const { t } = useTranslation(["playground"])
  const menuLabel = t("playground:imageBackend.menuLabel", "Default image provider")

  return (
    <MenuButton
      menu={{ items, "aria-label": menuLabel, selectedKeys: [currentKey] }}
      placement="topRight"
    >
      {(triggerProps) => (
        <button
          {...triggerProps}
          type="button"
          title={t("playground:imageBackend.tooltip", "Default image provider for /generate-image.")}
          aria-label={triggerLabel}
          className="flex w-full items-center justify-between rounded-md px-2 py-1 text-sm text-text transition hover:bg-surface2"
        >
          <span className="flex min-w-0 items-center gap-2">
            <ImageIcon className="h-4 w-4 text-text-subtle" aria-hidden="true" />
            <span className="truncate">{menuLabel}</span>
          </span>
          <span className="flex min-w-0 items-center gap-1 text-xs text-text-muted">
            <span className="max-w-[140px] truncate">{providerLabel}</span>
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          </span>
        </button>
      )}
    </MenuButton>
  )
}
