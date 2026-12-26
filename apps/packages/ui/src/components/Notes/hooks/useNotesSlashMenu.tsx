import React from 'react'
import { useTranslation } from 'react-i18next'
import { useComposerCombobox } from '@/hooks/useComposerCombobox'
import {
  applySlashCommand,
  filterSlashCommands,
  getActiveSlashQuery,
  type SlashCommand
} from '../slash-commands'

type SlashMenuArgs = {
  content: string
  cursorIndex: number | null
  enabled: boolean
  applyEdit: (next: { content: string; cursor: number }) => void
}

/**
 * The "/" block menu of the Markdown editor. Keys follow useNotesWikilinks:
 * ignored while composing, and anything it does not handle returns false so
 * wikilinks and list continuation still run.
 */
export const useNotesSlashMenu = ({ content, cursorIndex, enabled, applyEdit }: SlashMenuArgs) => {
  const { t } = useTranslation(['option'])
  const [selectionIndex, setSelectionIndex] = React.useState(0)
  const [dismissedKey, setDismissedKey] = React.useState<string | null>(null)

  const active = React.useMemo(
    () => (enabled && cursorIndex != null ? getActiveSlashQuery(content, cursorIndex) : null),
    [content, cursorIndex, enabled]
  )
  const key = active ? `${active.start}:${active.query}` : null
  const items = React.useMemo<SlashCommand[]>(
    () =>
      active
        ? filterSlashCommands(active.query).map((command) => ({
            ...command,
            label: t(`option:notesSearch.slashCommand.${command.id}`, { defaultValue: command.label })
          }))
        : [],
    [active, t]
  )
  const open = Boolean(active) && items.length > 0 && dismissedKey !== key
  const { listboxId, inputProps } = useComposerCombobox({ open, count: items.length, activeIndex: selectionIndex })

  React.useEffect(() => {
    setSelectionIndex(0)
    setDismissedKey((current) => (current && current === key ? current : null))
  }, [key])

  const apply = React.useCallback(
    (command: SlashCommand) => {
      if (!active) return
      setSelectionIndex(0)
      applyEdit(applySlashCommand(content, active, command))
    },
    [active, applyEdit, content]
  )

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>): boolean => {
    if (!open || event.nativeEvent.isComposing || event.currentTarget.readOnly) return false
    if (event.ctrlKey || event.altKey || event.metaKey) return false
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      const step = event.key === 'ArrowDown' ? 1 : items.length - 1
      setSelectionIndex((current) => (current + step) % items.length)
      return true
    }
    if (event.key === 'Enter' || event.key === 'Tab') {
      event.preventDefault()
      apply(items[Math.min(selectionIndex, items.length - 1)])
      return true
    }
    if (event.key === 'Escape') {
      event.preventDefault()
      setDismissedKey(key)
      return true
    }
    return false
  }

  return { open, items, selectionIndex, listboxId, inputProps, handleKeyDown, apply }
}

export type NotesSlashMenu = ReturnType<typeof useNotesSlashMenu>
