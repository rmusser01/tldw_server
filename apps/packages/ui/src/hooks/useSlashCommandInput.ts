import React from "react"
import type { SlashCommandItem } from "@/types/slash-command"
import { handleSuggestionKey, useSuggestionSelection } from "./useComposerCombobox"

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
  // Escape dismisses only this draft. Editing and then returning to it reopens the menu.
  const [dismissed, setDismissed] = React.useState<string | null>(null)
  if (dismissed !== null && dismissed !== inputValue) setDismissed(null)
  const showSlashMenu = Boolean(slashMatch) && dismissed !== inputValue

  const filteredSlashCommands = React.useMemo(() => {
    if (!slashQuery) return slashCommands
    const q = slashQuery.toLowerCase()
    return slashCommands.filter((command) => {
      if (command.command.startsWith(q)) return true
      if (command.label.toLowerCase().includes(q)) return true
      return (command.keywords || []).some((keyword) =>
        keyword.toLowerCase().includes(q)
      )
    })
  }, [slashCommands, slashQuery])

  const [slashActiveIndex, setSlashActiveIndex] = useSuggestionSelection(
    filteredSlashCommands, showSlashMenu ? inputValue : null
  )

  const openSlashMenu = (setInputValue: (value: string) => void) => {
    setDismissed(null)
    if (!slashMatch && !inputValue.endsWith("/")) setInputValue(inputValue + "/")
  }
  const dismissSlashMenu = () => setDismissed(inputValue)
  const handleSlashKeyDown = (event: React.KeyboardEvent, select: (command: SlashCommandItem) => void) =>
    handleSuggestionKey(event, {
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
