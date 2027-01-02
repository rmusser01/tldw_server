import React from "react"
import type { SlashCommandItem } from "@/types/slash-command"
import { handleSuggestionKey, isComposerComposing, useSuggestionSelection } from "./useComposerCombobox"

const SLASH_MENU_REGEX = /^\s*\/([\w-]*)$/

export const useSlashCommandInput = (
  inputValue: string,
  slashCommands: SlashCommandItem[]
) => {
  const slashMatch = React.useMemo(
    () => inputValue.match(SLASH_MENU_REGEX),
    [inputValue]
  )

  const slashQuery = slashMatch?.[1] ?? ""
  // A manual open or dismissal belongs only to the current draft.
  const [override, setOverride] = React.useState<{ draft: string; open: boolean } | null>(null)
  if (override && override.draft !== inputValue) setOverride(null)
  const showSlashMenu = override?.open ?? Boolean(slashMatch)
  const prefixDraft = showSlashMenu && !slashMatch ? inputValue : null

  const filteredSlashCommands = React.useMemo(() => {
    // Both composers handle insertText before actions. Stage the choice for review.
    if (prefixDraft !== null) {
      return slashCommands.map(item => ({ ...item, insertText: `/${item.command} ${prefixDraft}` }))
    }
    if (!slashQuery) return slashCommands
    const q = slashQuery.toLowerCase()
    return slashCommands.filter((command) => {
      if (command.command.startsWith(q)) return true
      if (command.label.toLowerCase().includes(q)) return true
      return (command.keywords || []).some((keyword) =>
        keyword.toLowerCase().includes(q)
      )
    })
  }, [slashCommands, slashQuery, prefixDraft])

  const [slashActiveIndex, setSlashActiveIndex] = useSuggestionSelection(
    filteredSlashCommands, showSlashMenu ? inputValue : null
  )

  const openSlashMenu = (setInputValue: (value: string) => void) => {
    if (!inputValue) setInputValue("/")
    else setOverride({ draft: inputValue, open: true })
  }
  const dismissSlashMenu = () => setOverride({ draft: inputValue, open: false })
  const handleSlashKeyDown = (event: React.KeyboardEvent, select: (command: SlashCommandItem) => void) =>
    event.defaultPrevented || isComposerComposing(event) || handleSuggestionKey(event, {
      items: filteredSlashCommands,
      activeIndex: slashActiveIndex,
      setActiveIndex: setSlashActiveIndex,
      select,
      dismiss: dismissSlashMenu
    })

  return {
    openSlashMenu,
    dismissSlashMenu,
    handleSlashKeyDown,
    slashActiveIndex,
    setSlashActiveIndex,
    slashMatch,
    slashQuery,
    showSlashMenu,
    filteredSlashCommands
  }
}
