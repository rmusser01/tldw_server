import React from "react"
import type { TabNotice } from "@/hooks/useTabMentions"
import { useTranslation } from "react-i18next"
import { cn } from "@/libs/utils"
import { comboboxOptionId } from "@/hooks/useComposerCombobox"
import { SuggestionCountStatus } from "@/components/Common/SuggestionCountStatus"

export type MentionMenuItem = {
  id: string
  label: string
  description?: string
  icon?: React.ReactNode
  kind?: "tab" | "knowledge" | "file" | "page"
  payload?: unknown
}

type MentionsMenuProps = {
  open: boolean
  items: MentionMenuItem[]
  activeIndex: number
  onActiveIndexChange: (index: number) => void
  onSelect: (item: MentionMenuItem) => void
  className?: string
  tabNotice?: TabNotice
  emptyLabel?: string
  /** The listbox id the composer textarea points into (`useComposerCombobox`). */
  listboxId?: string
}

export const MentionsMenu: React.FC<MentionsMenuProps> = ({
  open,
  items,
  activeIndex,
  onActiveIndexChange,
  onSelect,
  className,
  tabNotice,
  emptyLabel,
  listboxId = "mentions"
}) => {
  const { t } = useTranslation("sidepanel")
  const resolvedEmptyLabel = React.useMemo(
    () => emptyLabel ?? t("composer.noMentions", "No matches"),
    [emptyLabel, t]
  )
  const listboxLabel = React.useMemo(
    () => t("composer.mentionsLabel", "Mentions"),
    [t]
  )
  const activeOptionRef = React.useRef<HTMLDivElement>(null)
  React.useEffect(() => {
    if (open)
      activeOptionRef.current?.scrollIntoView?.({
        block: "nearest",
        inline: "nearest"
      })
  }, [open, activeIndex, items])
  const countText =
    items.length === 0
      ? resolvedEmptyLabel
      : String(
          t("composer.mentionCount", {
            count: items.length,
            defaultValue: "{{count}} matches",
            defaultValue_one: "{{count}} match"
          })
        )

  return (
    <>
      <SuggestionCountStatus open={open} text={tabNotice?.text ?? countText} />
      {open && (
        <div className={cn("z-20", className)}>
          <div className="max-h-48 overflow-auto rounded-md border border-border bg-elevated shadow-lg">
            {tabNotice && <div className="px-3 py-2 text-control text-text-muted">{tabNotice.text}</div>}
            {items.length === 0 ? !tabNotice && (
              <div className="px-3 py-2 text-xs text-text-muted">
                {resolvedEmptyLabel}
              </div>
            ) : (
              // The textarea holds aria-activedescendant (AX-12); the listbox only lists.
              <div role="listbox" id={listboxId} aria-label={listboxLabel}>
                {items.map((item, index) => (
                  <div
                    key={item.id}
                    ref={index === activeIndex ? activeOptionRef : undefined}
                    id={comboboxOptionId(listboxId, index)}
                    role="option"
                    aria-selected={index === activeIndex}
                    // Focus stays in the composer; the option is chosen by click.
                    onMouseDown={(event) => event.preventDefault()}
                    onMouseEnter={() => onActiveIndexChange(index)}
                    onClick={() => onSelect(item)}
                    className={cn(
                      "flex w-full cursor-pointer items-start gap-2 px-3 py-2 text-left text-sm transition-colors",
                      index === activeIndex ? "bg-surface2 text-text" : "text-text"
                    )}
                    title={
                      item.description
                        ? `${item.label} - ${item.description}`
                        : item.label
                    }
                  >
                    {item.icon && (
                      <span className="mt-0.5 text-text-subtle">{item.icon}</span>
                    )}
                    <span className="flex flex-col">
                      <span className="text-text">{item.label}</span>
                      {item.description && (
                        <span className="text-xs text-text-subtle">
                          {item.description}
                        </span>
                      )}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </>
  )
}

export default MentionsMenu
