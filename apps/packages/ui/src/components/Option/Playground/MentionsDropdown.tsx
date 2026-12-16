import React from "react"
import type { TabInfo, MentionPosition } from "~/hooks/useTabMentions"
import { Globe, X, RefreshCw } from "lucide-react"
import { useTranslation } from "react-i18next"
import { SuggestionCountStatus } from "@/components/Common/SuggestionCountStatus"
import { comboboxOptionId } from "@/hooks/useComposerCombobox"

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
  onMentionsOpen: () => Promise<void>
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
  onMentionsOpen
}) => {
  const { t } = useTranslation(["common", "sidepanel"])
  const activeOptionRef = React.useRef<HTMLDivElement>(null)
  const [isRefreshing, setIsRefreshing] = React.useState(false)

  React.useEffect(() => {
    if (show) {
      onMentionsOpen()
    }
  }, [show, onMentionsOpen])

  React.useEffect(() => {
    if (show)
      activeOptionRef.current?.scrollIntoView?.({
        block: "nearest",
        inline: "nearest"
      })
  }, [show, activeIndex, groupedTabs])

  const handleRefreshTabs = async () => {
    if (isRefreshing) return

    setIsRefreshing(true)
    try {
      await refetchTabs()
    } catch (error) {
      console.error("Failed to refresh tabs:", error)
    } finally {
      setIsRefreshing(false)
    }
  }

  if (!show) return null

  const count = groupedTabs.reduce((total, group) => total + group.items.length, 0)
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
  let globalIndex = 0

  return (
    <div
      className="relative z-50 my-2 min-w-0 w-full max-w-full bg-surface border border-border rounded-lg shadow-lg max-h-80 overflow-y-auto"
      onKeyDown={(event) => {
        if (event.key !== "Escape") return
        event.preventDefault()
        onClose()
      }}
    >
      <SuggestionCountStatus open={show} text={countText} />
      <div className="p-2 border-b border-border flex items-center justify-between">
        <span className="text-sm font-medium text-text">
          {t("playground:mentions.selectTab", "Select tab")}
        </span>
        <div className="flex items-center gap-2">
          <button
            onClick={handleRefreshTabs}
            disabled={isRefreshing}
            type="button"
            className="text-text-subtle hover:text-text disabled:opacity-50 disabled:cursor-not-allowed"
            title={refreshLabel}
            aria-label={refreshLabel}>
            <RefreshCw aria-hidden="true" className={`h-4 w-4 ${isRefreshing ? "animate-spin" : ""}`} />
          </button>
          <button
            type="button"
            onClick={onClose}
            className="text-text-subtle hover:text-text"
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
          {groupedTabs.map(({ category, items }) => (
            <div key={category} role="group" aria-label={category}>
              <div
                aria-hidden="true"
                className="px-3 py-1 [overflow-wrap:anywhere] text-label font-semibold uppercase tracking-wide text-text-subtle"
                data-testid={`mentions-category-${category}`}
              >
                {category}
              </div>
              {items.map((tab) => {
                const index = globalIndex
                globalIndex += 1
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
        <div className="p-4 text-center text-text-subtle text-sm">
          <p>{emptyText}</p>
          <button
            type="button"
            onClick={handleRefreshTabs}
            disabled={isRefreshing}
            title={isRefreshing ? t("playground:mentions.refreshing", "Refreshing...") : refreshLabel}
            className="mt-2 text-primary hover:text-primaryStrong disabled:opacity-50">
            {isRefreshing
              ? t("playground:mentions.refreshing", "Refreshing...")
              : refreshLabel}
          </button>
        </div>
      )}
    </div>
  )
}
