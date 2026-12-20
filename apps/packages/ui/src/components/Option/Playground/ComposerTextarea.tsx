import React from "react"
import { useTranslation } from "react-i18next"
import {
  SlashCommandMenu,
  type SlashCommandItem
} from "@/components/Sidepanel/Chat/SlashCommandMenu"
import { MentionsDropdown, type TabMentionGroup } from "./MentionsDropdown"
import { handleSuggestionKey, isComposerComposing, leftSuggestionArea, useComposerCombobox, useSuggestionSelection } from "@/hooks/useComposerCombobox"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import type { MentionPosition, TabInfo, TabNotice } from "@/hooks/useTabMentions"
import { useNoteMentions } from "./hooks/useNoteMentions"
import { AttachedNoteChips, NoteMentionMenu } from "./NoteMentionMenu"

export type ComposerTextareaProps = {
  textareaRef: React.RefObject<HTMLTextAreaElement | null>
  attachTextarea?: React.RefCallback<HTMLTextAreaElement>
  value: string
  displayValue: string
  onChange: (e: React.ChangeEvent<HTMLTextAreaElement>) => void
  onKeyDown: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void
  onPaste: (e: React.ClipboardEvent<HTMLTextAreaElement>) => void
  onFocus: () => void
  onSelect: () => void
  onCompositionStart: () => void
  onCompositionEnd: () => void
  onMouseDown: () => void
  onMouseUp: () => void
  placeholder: string
  disabled?: boolean
  isProMode: boolean
  isMobile: boolean
  isConnectionReady: boolean
  isCollapsed: boolean
  compactWhenInactive?: boolean
  rows?: number
  // Form bindings
  formInputProps: Record<string, any>
  // Slash commands
  showSlashMenu: boolean
  slashCommands: SlashCommandItem[]
  slashActiveIndex: number
  onSlashDismiss: () => void
  onSlashSelect: (cmd: SlashCommandItem) => void
  onSlashActiveIndexChange: (idx: number) => void
  slashEmptyLabel: string
  // Mentions
  showMentions: boolean
  filteredTabs: TabInfo[]
  mentionPosition: MentionPosition | null
  onMentionSelect: (tab: TabInfo) => void
  onMentionsClose: () => void
  onMentionRefetch: () => Promise<void>
  tabNotice?: TabNotice
  // Draft
  draftSaved: boolean
  /** Replaces the draft. Turns on the note picker: "@" on the web, /note everywhere (decision [4]). */
  onSetMessage?: (value: string) => void
}

function groupTabsByHost(tabs: TabInfo[]): TabMentionGroup[] {
  const groups = new Map<string, TabInfo[]>()
  for (const tab of tabs) {
    let category = "Other"
    try {
      category = new URL(tab.url).hostname.replace(/^www\./i, "").trim() || category
    } catch {
      // Tabs without a hostname still belong in the picker.
    }
    const items = groups.get(category)
    if (items) items.push(tab)
    else groups.set(category, [tab])
  }
  return Array.from(groups, ([category, items]) => ({ category, items }))
}

export const ComposerTextarea = React.memo(function ComposerTextarea({
  textareaRef,
  attachTextarea,
  value,
  displayValue,
  onChange,
  onKeyDown,
  onPaste,
  onFocus,
  onSelect,
  onCompositionStart,
  onCompositionEnd,
  onMouseDown,
  onMouseUp,
  placeholder,
  isProMode,
  isMobile,
  isCollapsed,
  compactWhenInactive = false,
  rows = 1,
  formInputProps,
  showSlashMenu,
  slashCommands,
  slashActiveIndex,
  onSlashDismiss,
  onSlashSelect,
  onSlashActiveIndexChange,
  slashEmptyLabel,
  showMentions,
  filteredTabs,
  mentionPosition,
  onMentionSelect,
  onMentionsClose,
  onMentionRefetch,
  tabNotice,
  draftSaved,
  onSetMessage
}: ComposerTextareaProps) {
  const { t } = useTranslation(["sidepanel"])
  const composing = React.useRef(false)
  // The slash menu is the textarea's listbox (AX-12).
  const slashCombobox = useComposerCombobox({
    open: showSlashMenu,
    count: slashCommands.length,
    activeIndex: slashActiveIndex
  })
  const { capabilities } = useServerCapabilities()
  const noteMentions = useNoteMentions({
    value,
    textareaRef,
    onSetMessage,
    // A collapsed paste shows other text than the draft, so the caret can't be mapped.
    enabled: Boolean(capabilities?.hasNotes) && !showSlashMenu && !isCollapsed && displayValue === value
  })
  const noteCombobox = useComposerCombobox({
    open: noteMentions.open,
    count: noteMentions.results.length,
    activeIndex: noteMentions.activeIndex
  })
  const tabMentionsOpen = showMentions && !showSlashMenu && !noteMentions.open
  const groupedTabs = React.useMemo(() => groupTabsByHost(filteredTabs), [filteredTabs])
  const orderedTabs = React.useMemo(
    () => groupedTabs.flatMap((group) => group.items),
    [groupedTabs]
  )
  const [tabActiveIndex, setSelectedTabIndex] = useSuggestionSelection(
    orderedTabs, tabMentionsOpen ? `${mentionPosition?.start}:${mentionPosition?.query}` : null,
    { loading: tabNotice?.loading }
  )
  const tabCombobox = useComposerCombobox({
    open: tabMentionsOpen,
    count: orderedTabs.length,
    activeIndex: tabActiveIndex
  })

  const closeTabMentions = () => {
    onMentionsClose()
    textareaRef.current?.focus()
  }

  const handleTabMentionKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (
      !tabMentionsOpen ||
      event.shiftKey ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey
    ) return false

    // Tab reaches Refresh and Close. A pending mention must not submit the draft.
    if (event.key === "Tab") return false
    if (event.key === "Enter" && !orderedTabs.length) {
      event.preventDefault()
      return true
    }
    return handleSuggestionKey(event, {
      items: orderedTabs, activeIndex: tabActiveIndex, setActiveIndex: setSelectedTabIndex,
      select: onMentionSelect, dismiss: closeTabMentions
    })
  }

  const suggestionInputProps = noteMentions.open
    ? noteCombobox.inputProps
    : tabMentionsOpen
      ? tabCombobox.inputProps
      : slashCombobox.inputProps
  const minHeight = isMobile
    ? "40px"
    : compactWhenInactive
      ? "40px"
      : "44px"

  // A little tighter in short viewports (AX-04): the row must fit the dock.
  return (
    <div
      className="relative min-w-0 px-1 pb-2 pt-1 [@media(max-height:500px)]:pb-1"
      onBlur={event => {
        // Tab can move through Refresh and Close before leaving the picker.
        if (tabMentionsOpen && leftSuggestionArea(event)) onMentionsClose()
      }}>
      <SlashCommandMenu
        open={showSlashMenu}
        commands={slashCommands}
        activeIndex={slashActiveIndex}
        onActiveIndexChange={onSlashActiveIndexChange}
        onSelect={onSlashSelect}
        emptyLabel={slashEmptyLabel}
        className="relative mx-3 mb-2"
        listboxId={slashCombobox.listboxId}
      />
      <AttachedNoteChips onRemoved={() => textareaRef.current?.focus()} />
      {onSetMessage && <NoteMentionMenu
        open={noteMentions.open}
        notes={noteMentions.results}
        status={noteMentions.status}
        activeIndex={noteMentions.activeIndex}
        onActiveIndexChange={noteMentions.setActiveIndex}
        onSelect={noteMentions.select}
        listboxId={noteCombobox.listboxId}
      />}
      <textarea
        id="textarea-message"
        data-testid="chat-input"
        onCompositionStart={() => {
          composing.current = true
          noteMentions.cancelPick()
          onCompositionStart()
        }}
        onCompositionEnd={() => {
          composing.current = false
          onCompositionEnd()
        }}
        onMouseDown={onMouseDown}
        onMouseUp={onMouseUp}
        onKeyDown={(e) => {
          try {
            // The picker runs before the form, and some IME keys lack a native flag.
            if (composing.current || e.defaultPrevented) return
            if (isComposerComposing(e)) return onKeyDown(e)
            if (noteMentions.handleKeyDown(e)) return
            if (handleTabMentionKeyDown(e)) return
            onKeyDown(e)
          } catch (err) {
            console.error("[ComposerTextarea] onKeyDown error:", err)
          }
        }}
        onFocus={onFocus}
        ref={attachTextarea ?? textareaRef}
        className="w-full resize-none bg-transparent px-3 py-2 text-base leading-6 text-text placeholder:text-text-muted/80 focus-within:outline-none focus:ring-0 focus-visible:ring-0 ring-0 border-0"
        onPaste={(e) => {
          try {
            onPaste(e)
          } catch (err) {
            console.error("[ComposerTextarea] onPaste error:", err)
          }
        }}
        rows={rows}
        style={{
          minHeight
        }}
        tabIndex={0}
        placeholder={placeholder}
        aria-label={t("sidepanel:composer.messageAriaLabel", "Message input")}
        {...suggestionInputProps}
        {...formInputProps}
        value={displayValue}
        onChange={(event) => {
          onChange(event)
          noteMentions.syncCaret()
        }}
        onSelect={() => {
          onSelect()
          noteMentions.syncCaret()
        }}
        onBlur={(event) => {
          composing.current = false
          formInputProps.onBlur?.(event)
          if (showSlashMenu && leftSuggestionArea(event)) onSlashDismiss()
          noteMentions.clearCaret()
        }}
      />

      <MentionsDropdown
        show={tabMentionsOpen}
        groupedTabs={groupedTabs}
        activeIndex={tabActiveIndex}
        listboxId={tabCombobox.listboxId}
        mentionPosition={mentionPosition}
        onSelectTab={onMentionSelect}
        onActiveIndexChange={setSelectedTabIndex}
        onClose={closeTabMentions}
        refetchTabs={onMentionRefetch}
        tabNotice={tabNotice}
      />
      {/* Draft saved indicator */}
      {draftSaved && (
        <span
          className="absolute bottom-1 right-2 text-caption text-text-muted transition-opacity pointer-events-none"
          role="status"
          aria-live="polite"
        >
          {t("sidepanel:composer.draftSaved", "Draft saved")}
        </span>
      )}
    </div>
  )
})
