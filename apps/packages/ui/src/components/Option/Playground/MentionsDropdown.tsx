import React from "react"
import type { TabInfo, MentionPosition, TabNotice } from "~/hooks/useTabMentions"
import { Globe, X, RefreshCw } from "lucide-react"
import { useTranslation } from "react-i18next"
import { SuggestionCountStatus } from "@/components/Common/SuggestionCountStatus"
import { comboboxOptionId } from "@/hooks/useComposerCombobox"

const mentionActionClass =
  "inline-flex min-h-7 min-w-7 items-center justify-center rounded-lg text-text-subtle hover:text-text aria-disabled:opacity-50 [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11"

export type TabMentionGroup = {
  category: string
  items: TabInfo[]
}

interface MentionsDropdownProps {
  show: boolean
  groupedTabs: TabMentionGroup[]
  activeIndex: number
  listboxId: string
  mentionPosition: MentionPosition | null
  onSelectTab: (tab: TabInfo) => void
  onActiveIndexChange: (index: number) => void
  onClose: () => void
  refetchTabs: () => Promise<void>
  tabNotice?: TabNotice
}

export const MentionsDropdown: React.FC<MentionsDropdownProps> = ({
  show,
  groupedTabs,
  activeIndex,
  listboxId,
  mentionPosition,
  onSelectTab,
  onActiveIndexChange,
  onClose,
  refetchTabs,
  tabNotice
}) => {
  const { t } = useTranslation(["common", "sidepanel"])
  const activeOptionRef = React.useRef<HTMLDivElement>(null)
  const isRefreshing = tabNotice?.loading === true

  React.useEffect(() => {
    if (show)
      activeOptionRef.current?.scrollIntoView?.({
        block: "nearest",
        inline: "nearest"
      })
  }, [show, activeIndex, groupedTabs])

  if (!show) return null

  const groupOffsets: number[] = []
  let count = 0
  for (const group of groupedTabs) {
    groupOffsets.push(count)
    count += group.items.length
  }
  const emptyText = mentionPosition?.query
    ? t(
        "playground:mentions.noTabsMatching",
        'No tabs found matching "{{query}}"',
        { query: mentionPosition.query }
      )
    : t(
        "playground:mentions.noTabsHint",
        "Type to search open tabs, or refresh to load recent tabs."
      )
  const countText = count === 0
    ? emptyText
    : t("sidepanel:composer.mentionCount", {
        count,
        defaultValue: "{{count}} matches",
        defaultValue_one: "{{count}} match"
      })
  const refreshLabel = t("playground:mentions.refreshTabs", "Refresh tabs")
  const closeLabel = t("common:close", "Close")

  return (
    <div
      className="relative z-50 my-2 min-w-0 w-full max-w-full bg-surface border border-border rounded-lg shadow-lg max-h-80 overflow-y-auto"
      onKeyDown={(event) => {
        if (event.key !== "Escape") return
        event.preventDefault()
        onClose()
      }}
    >
      <SuggestionCountStatus open={show} text={tabNotice?.text ?? countText} />
      <div className="p-2 border-b border-border flex items-center justify-between">
        <span className="text-sm font-medium text-text">
          {t("playground:mentions.selectTab", "Select tab")}
        </span>
        <div className="flex items-center gap-2">
          <button
            onClick={() => { if (!isRefreshing) void refetchTabs() }}
            aria-disabled={isRefreshing}
            aria-busy={isRefreshing}
            type="button"
            className={mentionActionClass}
            title={refreshLabel}
            aria-label={refreshLabel}>
            <RefreshCw aria-hidden="true" className={`h-4 w-4 ${isRefreshing ? "motion-safe:animate-spin" : ""}`} />
          </button>
          <button
            type="button"
            onClick={onClose}
            className={mentionActionClass}
            aria-label={closeLabel}
            title={closeLabel}>
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      {count > 0 ? (
        <div
          id={listboxId}
          role="listbox"
          aria-label={t("playground:mentions.dropdownLabel", "Tab mention suggestions")}
          className="max-h-56 overflow-y-auto"
        >
          {groupedTabs.map(({ category, items }, groupIndex) => (
            <div key={category} role="group" aria-label={category}>
              <div
                aria-hidden="true"
                className="px-3 py-1 [overflow-wrap:anywhere] text-label font-semibold uppercase tracking-wide text-text-subtle"
                data-testid={`mentions-category-${category}`}
              >
                {category}
              </div>
              {items.map((tab, itemIndex) => {
                const index = groupOffsets[groupIndex] + itemIndex
                return (
                  <div
                    key={tab.id}
                    ref={index === activeIndex ? activeOptionRef : undefined}
                    id={comboboxOptionId(listboxId, index)}
                    role="option"
                    aria-selected={index === activeIndex}
                    onMouseDown={(event) => event.preventDefault()}
                    onMouseEnter={() => onActiveIndexChange(index)}
                    onClick={() => onSelectTab(tab)}
                    title={tab.title}
                    className={`w-full cursor-pointer text-left p-3 hover:bg-surface2 flex items-center gap-3 transition-colors ${
                      index === activeIndex
                        ? "bg-surface2 border-r-2 border-primary"
                        : ""
                    }`}>
                    <div className="flex-shrink-0">
                      {tab.favIconUrl ? (
                        <img
                          src={tab.favIconUrl}
                          alt=""
                          className="w-4 h-4 rounded"
                          onError={(e) => {
                            const target = e.target as HTMLImageElement
                            target.style.display = "none"
                            target.nextElementSibling?.classList.remove("hidden")
                          }}
                        />
                      ) : null}
                      <Globe
                        aria-hidden="true"
                        className={`w-4 h-4 text-text-subtle ${tab.favIconUrl ? "hidden" : ""}`}
                      />
                    </div>

                    <div className="flex-1 min-w-0">
                      <div className="text-sm font-medium text-text truncate">
                        {tab.title}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          ))}
        </div>
      ) : (
        <div className="p-4 text-center text-text-muted text-control [overflow-wrap:anywhere]">
          <p>{tabNotice?.text ?? emptyText}</p>
        </div>
      )}
    </div>
  )
}
