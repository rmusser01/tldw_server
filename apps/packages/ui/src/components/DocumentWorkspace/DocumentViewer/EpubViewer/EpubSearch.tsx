import React, { useRef, useEffect, useCallback, useState } from "react"
import { useTranslation } from "react-i18next"
import { Input, Button, Spin, type InputRef } from "antd"
import { X, ChevronUp, ChevronDown } from "lucide-react"
import { useEpubSearch } from "@/hooks/document-workspace/useEpubSearch"
import type { Book, Rendition } from "epubjs"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"

interface EpubSearchProps {
  bookRef: React.RefObject<Book | null>
  renditionRef: React.RefObject<Rendition | null>
}

export const EpubSearch: React.FC<EpubSearchProps> = (props) => {
  const open = useDocumentWorkspaceStore((s) => s.searchOpen)
  return open ? <EpubSearchControls {...props} /> : null
}

function EpubSearchControls({ bookRef, renditionRef }: EpubSearchProps) {
  const { t } = useTranslation(["option", "common"])
  const inputRef = useRef<InputRef>(null)
  const setSearchOpen = useDocumentWorkspaceStore((s) => s.setSearchOpen)
  const { results, isSearching, search, clearResults, navigateToResult } = useEpubSearch(
    bookRef,
    renditionRef
  )
  const [searchQuery, setSearchQuery] = useState("")
  const [activeIndex, setActiveIndex] = useState(0)

  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  useEffect(() => {
    if (searchQuery.trim().length < 2) return
    const timer = setTimeout(() => {
      void search(searchQuery)
    }, 300)
    return () => clearTimeout(timer)
  }, [searchQuery, search])

  const closeSearch = () => {
    clearResults()
    setSearchOpen(false)
  }

  const goToResult = useCallback(
    (index: number) => {
      const match = results[index]
      if (!match || !useDocumentWorkspaceStore.getState().searchOpen) return
      setActiveIndex(index)
      navigateToResult(match.cfi)
    },
    [navigateToResult, results]
  )

  useEffect(() => {
    goToResult(0)
  }, [goToResult])

  const matchCount = results.length
  const currentMatch = matchCount > 0 ? activeIndex + 1 : 0
  const goToNextResult = () => {
    if (matchCount) goToResult((activeIndex + 1) % matchCount)
  }
  const goToPreviousResult = () => {
    if (matchCount) goToResult((activeIndex + matchCount - 1) % matchCount)
  }

  const handleKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === "Escape") {
      event.preventDefault()
      closeSearch()
    } else if (event.key === "Enter") {
      event.preventDefault()
      if (event.shiftKey) goToPreviousResult()
      else goToNextResult()
    }
  }

  return (
    <div className="absolute right-4 top-4 z-50 flex items-center gap-2 rounded-lg border border-border bg-surface p-2 shadow-lg">
      <div className="relative">
        <Input
          ref={inputRef}
          value={searchQuery}
          onChange={(event) => {
            clearResults()
            setActiveIndex(0)
            setSearchQuery(event.target.value)
          }}
          onKeyDown={handleKeyDown}
          placeholder={t("option:documentWorkspace.searchPlaceholder", "Search in document...")}
          size="small"
          className="w-48 pr-16"
          suffix={
            <span className="text-xs text-muted">
              {isSearching ? (
                <Spin size="small" />
              ) : searchQuery.trim().length >= 2 ? (
                `${currentMatch} / ${matchCount}`
              ) : null}
            </span>
          }
        />
      </div>

      <div className="flex items-center gap-1">
        <Button
          type="text"
          size="small"
          icon={<ChevronUp className="h-4 w-4" />}
          onClick={goToPreviousResult}
          disabled={matchCount === 0}
          title={t("option:documentWorkspace.previousMatch", "Previous (Shift+Enter)")}
          aria-label={t("option:documentWorkspace.previousMatch", "Previous (Shift+Enter)")}
        />
        <Button
          type="text"
          size="small"
          icon={<ChevronDown className="h-4 w-4" />}
          onClick={goToNextResult}
          disabled={matchCount === 0}
          title={t("option:documentWorkspace.nextMatch", "Next (Enter)")}
          aria-label={t("option:documentWorkspace.nextMatch", "Next (Enter)")}
        />
        <Button
          type="text"
          size="small"
          icon={<X className="h-4 w-4" />}
          onClick={closeSearch}
          title={t("common:close", "Close (Escape)")}
          aria-label={t("common:close", "Close (Escape)")}
        />
      </div>
    </div>
  )
}

export default EpubSearch
