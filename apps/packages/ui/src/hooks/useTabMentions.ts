import React from "react"
import { useTranslation } from "react-i18next"
import { useStorage } from "@plasmohq/storage/hook"
import { isExtensionRuntime } from "@/utils/browser-runtime"

export interface TabInfo {
  id: number
  title: string
  url: string
  favIconUrl?: string
}

export type TabNotice = { loading: boolean; text: string }

export interface MentionPosition {
  start: number
  end: number
  query: string
}

export const useTabMentions = (
  textareaRef: React.RefObject<HTMLTextAreaElement>,
  options?: { includeActive?: boolean }
) => {
  const includeActive = options?.includeActive ?? false
  const [storedTabMentionsEnabled] = useStorage("tabMentionsEnabled", false)
  // '@' lists browser tabs, which only the extension can read; the web app
  // ignores a setting turned on before it was hidden there (CC-11).
  const tabMentionsEnabled =
    storedTabMentionsEnabled === true && isExtensionRuntime()
  const { t } = useTranslation("sidepanel")
  const request = React.useRef(0)
  const [status, setStatus] = React.useState<"ready" | "loading" | "error">("ready")
  const [mentionPosition, setMentionPosition] = React.useState<MentionPosition | null>(null)
  const [availableTabs, setAvailableTabs] = React.useState<TabInfo[]>([])
  const showMentions = tabMentionsEnabled && mentionPosition !== null
  const filteredTabs = React.useMemo(() => {
    if (!tabMentionsEnabled || !mentionPosition || status !== "ready") return []
    const { query } = mentionPosition
    return availableTabs.filter(tab =>
      tab.title.toLowerCase().includes(query) || tab.url.toLowerCase().includes(query)
    )
  }, [availableTabs, mentionPosition, status, tabMentionsEnabled])
  const tabNotice: TabNotice | undefined = status === "ready" ? undefined : {
    loading: status === "loading",
    text: status === "loading"
      ? t("composer.loadingTabs", "Loading browser tabs…")
      : t("composer.tabsFailed", "Could not load browser tabs. Try again.")
  }
  const [selectedDocuments, setSelectedDocuments] = React.useState<TabInfo[]>([])

  const fetchTabs = React.useCallback(async () => {
    const revision = ++request.current
    setStatus("loading")
    try {
      const tabs = await browser.tabs.query({})
      const tabInfos: TabInfo[] = tabs
        .filter(tab => tab.id && tab.title && tab.url)
        .filter(tab => includeActive || !tab.active)
        .filter(tab => tab?.status === 'complete')
        .filter(tab => {
          const url = tab.url!.toLowerCase()
          return !url.startsWith('chrome://') &&
            !url.startsWith('edge://') &&
            !url.startsWith('brave://') &&
            !url.startsWith('firefox://') &&
            !url.startsWith('chrome-extension://') &&
            !url.startsWith('moz-extension://')
        })
        .map(tab => ({
          id: tab.id!,
          title: tab.title!,
          url: tab.url!,
          favIconUrl: tab.favIconUrl
        }))
      if (revision !== request.current) return []
      setAvailableTabs(tabInfos)
      setStatus("ready")
      return tabInfos
    } catch {
      if (revision !== request.current) return []
      setAvailableTabs([])
      setStatus("error")
      return []
    }
  }, [includeActive])

  const detectMention = React.useCallback((text: string, cursorPosition: number) => {
    if (!tabMentionsEnabled) return null

    // Find the last @ before cursor position
    const beforeCursor = text.substring(0, cursorPosition)
    const lastAtIndex = beforeCursor.lastIndexOf("@")

    if (lastAtIndex === -1) return null

    const charBeforeAt = lastAtIndex > 0 ? beforeCursor[lastAtIndex - 1] : " "
    if (charBeforeAt !== " " && lastAtIndex !== 0) return null

    const afterAt = text.substring(lastAtIndex + 1, cursorPosition)

    if (afterAt.includes(" ")) return null

    return {
      start: lastAtIndex,
      end: cursorPosition,
      query: afterAt.toLowerCase()
    }
  }, [tabMentionsEnabled])

  const dismissed = React.useRef<MentionPosition | null>(null)
  const handleTextChange = React.useCallback((text: string, cursorPosition: number) => {
    const next = detectMention(text, cursorPosition)
    // Returning focus from Refresh can replay the same textarea selection.
    const previous = dismissed.current
    if (previous && next && previous.start === next.start &&
        previous.end === next.end && previous.query === next.query) return
    dismissed.current = null
    setMentionPosition(next)
  }, [detectMention])

  // The editor alone opens the picker. A delayed read only updates its data.
  React.useEffect(() => {
    if (showMentions) void fetchTabs()
  }, [showMentions, fetchTabs])

  const insertMention = React.useCallback((tab: TabInfo, currentText: string, setValue: (value: string) => void) => {
    if (!mentionPosition || !textareaRef.current) return

    if (selectedDocuments.find(doc => doc.id === tab.id)) {
      setMentionPosition(null)
      return
    }

    setSelectedDocuments(prev => [...prev, tab])

    const before = currentText.substring(0, mentionPosition.start)
    const after = currentText.substring(mentionPosition.end)
    const newText = before + after
    setValue(newText)

    setTimeout(() => {
      if (textareaRef.current) {
        textareaRef.current.focus()
        textareaRef.current.setSelectionRange(mentionPosition.start, mentionPosition.start)
      }
    }, 0)

    setMentionPosition(null)
  }, [mentionPosition, textareaRef, selectedDocuments])

  const closeMentions = React.useCallback(() => {
    dismissed.current = mentionPosition
    setMentionPosition(null)
  }, [mentionPosition])

  const addDocument = React.useCallback((doc: TabInfo) => {
    setSelectedDocuments(prev => {
      if (prev.find(d => d.id === doc.id)) {
        return prev
      }
      return [...prev, doc]
    })
  }, [])

  const removeDocument = React.useCallback((id: number) => {
    setSelectedDocuments(prev => prev.filter(doc => doc.id !== id))
  }, [])

  const clearSubmittedDocuments = React.useCallback((expected: TabInfo[]) => {
    setSelectedDocuments(current => current === expected ? [] : current)
  }, [])

  const clearSelectedDocuments = React.useCallback(() => {
    setSelectedDocuments([])
  }, [])

  return {
    tabMentionsEnabled,
    showMentions,
    mentionPosition,
    filteredTabs,
    availableTabs,
    selectedDocuments,
    handleTextChange,
    insertMention,
    closeMentions,
    addDocument,
    removeDocument,
    clearSelectedDocuments,
    clearSubmittedDocuments,
    reloadTabs: fetchTabs,
    tabNotice
  }
}
