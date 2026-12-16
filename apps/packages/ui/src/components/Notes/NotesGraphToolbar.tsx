import { comboboxOptionId, useComposerCombobox } from "@/hooks/useComposerCombobox"
import IconButton from "@/components/Common/IconButton"
import type { NotesGraphEdgeType } from "@/services/note-graph-suggestions"
import {
  ArrowLeft,
  Focus,
  ListTree,
  Maximize2,
  MoreHorizontal,
  Network,
  Plus,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Filter,
  ZoomIn,
  ZoomOut
} from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"

import NotesGraphToolbarPopover from "./NotesGraphToolbarPopover"
import NotesGraphSettingsPopover from "./NotesGraphSettingsPopover"
import type {
  NotesGraphLayout,
  NotesGraphRecency
} from "./hooks/useNotesGraphWorkspace"

type GraphSearchResult = { id: string; label: string }

type NotesGraphToolbarProps = {
  viewMode: "canvas" | "relationships"
  suggestionsAuthorized: boolean
  search: string
  searchResults: GraphSearchResult[]
  radius: 1 | 2
  maxNodes: number
  maxNodeCap: number
  layout: NotesGraphLayout
  /** "filtered": a library graph narrowed by tag or date, which is neither Focused nor All notes. */
  scope: "focused" | "all" | "filtered"
  allNotes: {
    activeNoteCount: number
    effectiveNoteCap: number
    eligible: boolean
  }
  visibleEdgeTypes: ReadonlySet<NotesGraphEdgeType>
  showProvisional: boolean
  semanticAvailable: boolean
  semanticEnabled: boolean
  semanticFocusRequired: boolean
  semanticTopK: number
  semanticMaxTopK: number
  semanticThreshold: number
  canExpand: boolean
  isRefreshing: boolean
  /** Graph filters (NL-11), behind a Filters button after the scope buttons (R2-LNK-04). */
  filterControls?: React.ReactNode
  /** How many filters are on, shown on the Filters button. */
  activeFilterCount?: number
  /** The Updated filter (#3558); without onRecencyChange the toolbar shows none. */
  recency?: NotesGraphRecency | null
  /** The server ignores the Updated filter: it is off, not shown as applied. */
  recencyUnsupported?: boolean
  onRecencyChange?: (recency: NotesGraphRecency | null) => void
  onSearchChange: (value: string) => void
  onViewModeChange: (mode: "canvas" | "relationships") => void
  onSelectSearchResult: (nodeId: string) => void
  onRadiusChange: (radius: 1 | 2) => void
  onMaxNodesChange: (maxNodes: number) => void
  onLayoutChange: (layout: NotesGraphLayout) => void
  onShowFocused: () => void
  onShowAllNotes: () => void
  onToggleEdgeType: (edgeType: NotesGraphEdgeType) => void
  onToggleProvisional: () => void
  onSemanticEnabledChange: (enabled: boolean) => void
  onSemanticTopKChange: (value: number) => void
  onSemanticThresholdChange: (value: number) => void
  onSemanticReset: () => void
  onFocusCurrent: () => void
  onExpand: () => void
  onRefresh: () => void
  onZoomIn: () => void
  onZoomOut: () => void
  onFit: () => void
  onBackToEditor?: () => void
}

const EDGE_OPTIONS: Array<{
  type: NotesGraphEdgeType
  labelKey: string
  defaultLabel: string
}> = [
  {
    type: "manual",
    labelKey: "option:notesSearch.graphEdgeType.manual",
    defaultLabel: "Manual links"
  },
  {
    type: "wikilink",
    labelKey: "option:notesSearch.graphEdgeType.wikilink",
    defaultLabel: "Note links"
  },
  {
    type: "backlink",
    labelKey: "option:notesSearch.graphEdgeType.backlink",
    defaultLabel: "Backlinks"
  },
  {
    type: "tag_membership",
    labelKey: "option:notesSearch.graphEdgeType.tag_membership",
    defaultLabel: "Tag membership"
  },
  {
    type: "source_membership",
    labelKey: "option:notesSearch.graphEdgeType.source_membership",
    defaultLabel: "Source membership"
  }
]

const RECENCY_OPTIONS: Array<{
  value: NotesGraphRecency
  defaultLabel: string
}> = [
  { value: "week", defaultLabel: "Past week" },
  { value: "month", defaultLabel: "Past month" },
  { value: "quarter", defaultLabel: "Past 3 months" },
  { value: "year", defaultLabel: "Past year" }
]
// A native select fires change on every arrow key; wait for the reader to
// settle before refetching the graph, as the tag filter does (NL-11 review).
const RECENCY_SETTLE_MS = 300

const EDGE_MENU_ID = "notes-graph-edge-menu"
const RECENCY_UNSUPPORTED_ID = "notes-graph-recency-unsupported-reason"
const iconButtonClassName =
  "flex-none border border-border bg-surface text-text hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50"

const NotesGraphToolbar: React.FC<NotesGraphToolbarProps> = ({
  viewMode,
  suggestionsAuthorized,
  search,
  searchResults,
  radius,
  maxNodes,
  maxNodeCap,
  layout,
  scope,
  allNotes,
  visibleEdgeTypes,
  showProvisional,
  semanticAvailable,
  semanticEnabled,
  semanticFocusRequired,
  semanticTopK,
  semanticMaxTopK,
  semanticThreshold,
  canExpand,
  isRefreshing,
  filterControls,
  activeFilterCount = 0,
  recency = null,
  recencyUnsupported = false,
  onRecencyChange,
  onSearchChange,
  onViewModeChange,
  onSelectSearchResult,
  onRadiusChange,
  onMaxNodesChange,
  onLayoutChange,
  onShowFocused,
  onShowAllNotes,
  onToggleEdgeType,
  onToggleProvisional,
  onSemanticEnabledChange,
  onSemanticTopKChange,
  onSemanticThresholdChange,
  onSemanticReset,
  onFocusCurrent,
  onExpand,
  onRefresh,
  onZoomIn,
  onZoomOut,
  onFit,
  onBackToEditor
}) => {
  const { t } = useTranslation(["option", "common"])
  const [controlsOpen, setControlsOpen] = React.useState(false)
  const controlsId = React.useId()
  const controlsButton = React.useRef<HTMLButtonElement>(null)
  const controlsLabel = t("option:notesSearch.graphControls", {
    defaultValue: "Graph controls"
  })
  const [edgeMenuOpen, setEdgeMenuOpen] = React.useState(false)
  const [searchMenuDismissed, setSearchMenuDismissed] = React.useState(false)
  const [activeNodeId, setActiveNodeId] = React.useState<string | null>(null)
  const edgeMenuRef = React.useRef<HTMLDivElement | null>(null)
  const searchContainerRef = React.useRef<HTMLDivElement | null>(null)
  const iconSize = 16
  const recencyLabel = t("option:notesSearch.graphFilterRecency", {
    defaultValue: "Updated"
  })
  const [pendingRecency, setPendingRecency] = React.useState<
    NotesGraphRecency | null | undefined
  >(undefined)
  const onRecencyChangeRef = React.useRef(onRecencyChange)
  React.useEffect(() => {
    onRecencyChangeRef.current = onRecencyChange
  }, [onRecencyChange])
  React.useEffect(() => {
    if (pendingRecency === undefined) return
    const timer = window.setTimeout(() => {
      setPendingRecency(undefined)
      onRecencyChangeRef.current?.(pendingRecency)
    }, RECENCY_SETTLE_MS)
    return () => window.clearTimeout(timer)
  }, [pendingRecency])

  React.useEffect(() => {
    setSearchMenuDismissed(false)
    setActiveNodeId(null)
  }, [search])

  React.useEffect(() => {
    if (!edgeMenuOpen) return
    const handlePointerDown = (event: PointerEvent) => {
      if (
        edgeMenuRef.current &&
        event.target instanceof Node &&
        !edgeMenuRef.current.contains(event.target)
      ) {
        setEdgeMenuOpen(false)
      }
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setEdgeMenuOpen(false)
    }
    document.addEventListener("pointerdown", handlePointerDown)
    document.addEventListener("keydown", handleKeyDown)
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown)
      document.removeEventListener("keydown", handleKeyDown)
    }
  }, [edgeMenuOpen])

  const searchMenuVisible = Boolean(search.trim()) && !searchMenuDismissed
  const expanded = searchMenuVisible && searchResults.length > 0
  const activeIndex = searchResults.findIndex(node => node.id === activeNodeId)
  const { listboxId, inputProps } = useComposerCombobox({
    open: expanded, count: searchResults.length, activeIndex
  })
  const activeOption = inputProps["aria-activedescendant"]
  React.useEffect(() => {
    if (activeOption) document.getElementById(activeOption)?.scrollIntoView?.({ block: "nearest" })
  }, [activeOption])

  const dismissSearch = () => {
    setSearchMenuDismissed(true)
    setActiveNodeId(null)
  }
  const selectResult = (id: string) => {
    dismissSearch()
    onSelectSearchResult(id)
  }
  const handleSearchKey = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return
    const count = searchResults.length
    if (event.key === "Escape" && searchMenuVisible) {
      event.preventDefault()
      event.stopPropagation()
      dismissSearch()
    } else if ((event.key === "ArrowDown" || event.key === "ArrowUp") && search.trim() && count) {
      event.preventDefault()
      const step = event.key === "ArrowDown" ? 1 : -1
      const start = activeIndex < 0 && step < 0 ? 0 : activeIndex
      setSearchMenuDismissed(false)
      setActiveNodeId(searchResults[(start + step + count) % count].id)
    } else if (event.key === "Enter" && expanded && activeIndex >= 0) {
      event.preventDefault()
      selectResult(searchResults[activeIndex].id)
    }
  }

  React.useEffect(() => {
    if (!searchMenuVisible) return
    const handlePointerDown = (event: PointerEvent) => {
      if (
        searchContainerRef.current &&
        event.target instanceof Node &&
        !searchContainerRef.current.contains(event.target)
      ) {
        dismissSearch()
      }
    }
    document.addEventListener("pointerdown", handlePointerDown)
    return () => document.removeEventListener("pointerdown", handlePointerDown)
  }, [searchMenuVisible])

  return (
    <div
      className="border-b border-border bg-surface px-3 py-2"
      data-testid="notes-graph-toolbar"
      onKeyDown={(event) => {
        if (
          event.key === "Escape" &&
          controlsOpen &&
          !edgeMenuOpen &&
          !searchMenuVisible &&
          controlsButton.current?.offsetWidth
        ) {
          event.stopPropagation()
          setControlsOpen(false)
          controlsButton.current.focus()
        }
      }}>
      <div className="flex flex-wrap items-end gap-2">
        {onBackToEditor ? (
          <button
            type="button"
            className="inline-flex h-11 flex-none items-center gap-1.5 rounded-md border border-border bg-surface px-3 text-sm text-text hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
            onClick={onBackToEditor}
            data-testid="notes-graph-back-to-editor">
            <ArrowLeft size={16} aria-hidden="true" />
            <span className="sr-only xl:not-sr-only">
              {t("option:notesSearch.graphBackToEditor", {
                defaultValue: "Back to notes"
              })}
            </span>
          </button>
        ) : null}
        <div
          className="inline-flex h-11 flex-none border border-border"
          role="group"
          aria-label={t("option:notesSearch.graphViewMode", {
            defaultValue: "Graph view"
          })}>
          <button
            type="button"
            className={`inline-flex xl:min-w-[112px] items-center justify-center gap-2 px-2 xl:px-3 text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus ${viewMode === "canvas" ? "bg-primary text-primary-foreground" : "bg-surface text-text"}`}
            aria-pressed={viewMode === "canvas"}
            onClick={() => onViewModeChange("canvas")}>
            <Network size={16} aria-hidden="true" />
            <span className="sr-only sm:not-sr-only">
              {t("option:notesSearch.graphCanvas", { defaultValue: "Canvas" })}
            </span>
          </button>
          <button
            type="button"
            className={`inline-flex xl:min-w-[132px] items-center justify-center gap-2 border-l border-border px-2 xl:px-3 text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus ${viewMode === "relationships" ? "bg-primary text-primary-foreground" : "bg-surface text-text"}`}
            aria-pressed={viewMode === "relationships"}
            onClick={() => onViewModeChange("relationships")}>
            <ListTree size={16} aria-hidden="true" />
            <span className="sr-only sm:not-sr-only">
              {t("option:notesSearch.graphRelationships", {
                defaultValue: "Relationships"
              })}
            </span>
          </button>
        </div>
        <div
          ref={searchContainerRef}
          className="relative min-w-[96px] flex-1 xl:w-60 xl:flex-none 2xl:w-[280px]">
          <label id="notes-graph-search-label" className="sr-only" htmlFor="notes-graph-search">
            {t("option:notesSearch.graphSearchLoaded", {
              defaultValue: "Search loaded nodes"
            })}
          </label>
          <input
            id="notes-graph-search"
            type="search"
            role="combobox"
            aria-expanded={expanded}
            {...inputProps}
            className="min-h-11 w-full rounded-lg border border-border bg-bg px-3 py-1 text-control leading-5 sm:min-h-8 [@media(pointer:coarse)]:min-h-11 text-text outline-none placeholder:text-text-muted focus:ring-2 focus:ring-focus"
            aria-label={t("option:notesSearch.graphSearchLoaded", {
              defaultValue: "Search loaded nodes"
            })}
            placeholder={t("option:notesSearch.graphSearchLoaded", {
              defaultValue: "Search loaded nodes"
            })}
            value={search}
            onFocus={() => setSearchMenuDismissed(false)}
            onClick={() => setSearchMenuDismissed(false)}
            onBlur={dismissSearch}
            onKeyDown={handleSearchKey}
            onChange={(event) => {
              setSearchMenuDismissed(false)
              onSearchChange(event.target.value)
            }}
          />
          {searchMenuVisible ? (
            <div className="absolute left-0 top-full z-20 mt-1 max-h-48 w-full overflow-auto rounded-lg border border-border bg-elevated shadow-lg">
              {expanded ? (
                <ul
                  id={listboxId}
                  role="listbox"
                  aria-labelledby="notes-graph-search-label"
                  onMouseDown={event => event.preventDefault()}>
                  {searchResults.map((node, index) => (
                    <li
                      key={node.id}
                      id={comboboxOptionId(listboxId, index)}
                      role="option"
                      aria-selected={index === activeIndex}
                      className="flex min-h-11 cursor-pointer items-center px-3 py-1 text-control text-text [overflow-wrap:anywhere] hover:bg-surface2 aria-selected:bg-surface2 aria-selected:ring-2 aria-selected:ring-inset aria-selected:ring-focus sm:min-h-8 [@media(pointer:coarse)]:min-h-11"
                      onClick={() => selectResult(node.id)}>
                      {node.label}
                    </li>
                  ))}
                </ul>
              ) : (
                <p
                  role="status"
                  className="px-3 py-2 text-xs text-text-muted"
                  data-testid="notes-graph-search-empty">
                  {t("option:notesSearch.graphSearchNoMatches", {
                    defaultValue: "No matching nodes in this graph."
                  })}
                </p>
              )}
            </div>
          ) : null}
        </div>

        <button
          ref={controlsButton}
          type="button"
          aria-controls={controlsId}
          aria-expanded={controlsOpen}
          aria-label={controlsLabel}
          title={controlsLabel}
          className="inline-flex h-11 min-w-11 items-center justify-center gap-1 rounded-md border border-border bg-surface px-2 text-text hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus xl:hidden"
          onClick={() => setControlsOpen((open) => !open)}>
          <MoreHorizontal size={20} aria-hidden="true" />
          {activeFilterCount > 0 && (
            <span aria-hidden="true" className="rounded-full bg-primary px-1.5 text-xs text-primary-foreground">
              {activeFilterCount}
            </span>
          )}
        </button>
        <div id={controlsId} className={controlsOpen ? "contents" : "hidden xl:contents"}>
          <NotesGraphSettingsPopover
            radius={radius}
            maxNodes={maxNodes}
            maxNodeCap={maxNodeCap}
            layout={layout}
            libraryScope={scope !== "focused"}
            onRadiusChange={onRadiusChange}
            onMaxNodesChange={onMaxNodesChange}
            onLayoutChange={onLayoutChange}
          />

          <div
            className="inline-flex h-9 rounded-md border border-border"
            role="group"
            aria-label={t("option:notesSearch.graphScope", {
              defaultValue: "Graph scope"
            })}>
            <button
              type="button"
              className={`px-3 text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus ${scope === "focused" ? "bg-primary text-primary-foreground" : "bg-surface text-text"}`}
              aria-pressed={scope === "focused"}
              onClick={onShowFocused}>
              {t("option:notesSearch.graphScopeFocused", {
                defaultValue: "Focused"
              })}
            </button>
            <button
              type="button"
              className={`border-l border-border px-3 text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus disabled:opacity-50 ${scope === "all" ? "bg-primary text-primary-foreground" : "bg-surface text-text"}`}
              aria-pressed={scope === "all"}
              disabled={!allNotes.eligible}
              onClick={onShowAllNotes}>
              {t("option:notesSearch.graphScopeAll", {
                defaultValue: "All notes"
              })}
            </button>
          </div>

          {filterControls ? (
            <NotesGraphToolbarPopover
              title={t("option:notesSearch.graphFiltersButton", { defaultValue: "Filters" })}
              ariaLabel={
                activeFilterCount > 0
                  ? t("option:notesSearch.graphFiltersButtonOn", {
                      defaultValue: "Filters, {{count}} on",
                      count: activeFilterCount
                    })
                  : undefined
              }
              icon={<Filter size={16} aria-hidden="true" />}
              badge={
                activeFilterCount > 0 ? (
                  <span aria-hidden="true" className="rounded-full bg-primary px-1.5 text-xs text-primary-foreground">
                    {activeFilterCount}
                  </span>
                ) : null
              }
              panelId="notes-graph-filters-panel"
              panelClassName="absolute left-0 top-12 z-20 w-max max-w-[min(360px,80vw)] border border-border bg-elevated p-2 shadow-lg">
              {filterControls}
            </NotesGraphToolbarPopover>
          ) : null}

          {onRecencyChange ? (
            <div className="flex min-h-11 flex-none items-end border border-border bg-surface px-2 py-1">
              <label className="flex flex-col gap-0.5 text-xs text-text-muted">
                {recencyLabel}
                <select
                  aria-label={recencyLabel}
                  aria-describedby={
                    recencyUnsupported ? RECENCY_UNSUPPORTED_ID : undefined
                  }
                  className="h-8 max-w-[160px] border border-border bg-bg px-2 text-sm text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus disabled:cursor-not-allowed disabled:opacity-50"
                  disabled={recencyUnsupported}
                  value={
                    recencyUnsupported
                      ? ""
                      : (pendingRecency === undefined ? recency : pendingRecency) ??
                        ""
                  }
                  onChange={(event) =>
                    setPendingRecency(
                      (event.target.value as NotesGraphRecency) || null
                    )
                  }>
                  <option value="">
                    {t("option:notesSearch.graphFilterRecencyAny", {
                      defaultValue: "Any time"
                    })}
                  </option>
                  {RECENCY_OPTIONS.map(({ value, defaultLabel }) => (
                    <option key={value} value={value}>
                      {t(`option:notesSearch.graphFilterRecencyOption.${value}`, {
                        defaultValue: defaultLabel
                      })}
                    </option>
                  ))}
                </select>
                {recencyUnsupported ? (
                  <span id={RECENCY_UNSUPPORTED_ID} className="sr-only">
                    {t("option:notesSearch.graphFilterRecencyUnsupported", {
                      defaultValue:
                        "This server can't filter the graph by date, so the Updated filter is off."
                    })}
                  </span>
                ) : null}
              </label>
            </div>
          ) : null}

          {semanticAvailable || semanticEnabled ? (
            <fieldset className="flex min-h-11 min-w-0 flex-wrap items-end gap-2 border border-border bg-surface px-2 py-1">
              <legend className="sr-only">
                {t("option:notesSearch.graphSimilarContent", {
                  defaultValue: "Similar content"
                })}
              </legend>
              <label className="flex h-9 items-center gap-2 whitespace-nowrap text-sm text-text">
                <input
                  type="checkbox"
                  checked={semanticEnabled}
                  onChange={() => onSemanticEnabledChange(!semanticEnabled)}
                />
                {t("option:notesSearch.graphSimilarContent", {
                  defaultValue: "Similar content"
                })}
              </label>
              {semanticEnabled ? (
                <>
                  <label className="flex flex-col gap-0.5 text-xs text-text-muted">
                    {t("option:notesSearch.graphSemanticNeighbors", {
                      defaultValue: "Neighbors"
                    })}
                    <input
                      type="number"
                      className="h-8 w-[72px] border border-border bg-bg px-2 text-sm text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
                      aria-label={t("option:notesSearch.graphSemanticNeighbors", {
                        defaultValue: "Neighbors"
                      })}
                      min={1}
                      max={semanticMaxTopK}
                      value={semanticTopK}
                      onChange={(event) =>
                        onSemanticTopKChange(Number(event.target.value))
                      }
                    />
                  </label>
                  <label className="flex min-w-[168px] flex-1 flex-col gap-0.5 text-xs text-text-muted">
                    <span className="flex items-center justify-between gap-2">
                      {t("option:notesSearch.graphSemanticThreshold", {
                        defaultValue: "Minimum passage similarity"
                      })}
                      <output className="font-mono text-text">
                        {semanticThreshold.toFixed(2)}
                      </output>
                    </span>
                    <input
                      type="range"
                      className="h-8 w-full min-w-[144px] accent-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
                      aria-label={t("option:notesSearch.graphSemanticThreshold", {
                        defaultValue: "Minimum passage similarity"
                      })}
                      min={0}
                      max={1}
                      step={0.01}
                      value={semanticThreshold}
                      onChange={(event) =>
                        onSemanticThresholdChange(Number(event.target.value))
                      }
                    />
                  </label>
                  <IconButton
                    ariaLabel={t("option:notesSearch.graphSemanticReset", {
                      defaultValue: "Reset Similar content controls"
                    })}
                    className={iconButtonClassName}
                    onClick={onSemanticReset}>
                    <RotateCcw size={iconSize} aria-hidden="true" />
                  </IconButton>
                </>
              ) : null}
            </fieldset>
          ) : null}

          {semanticFocusRequired ? (
            <p
              className="min-h-9 min-w-0 flex-1 break-words px-2 py-2 text-xs text-warn"
              role="status">
              {t("option:notesSearch.graphSemanticFocusRequired", {
                defaultValue: "Focus a Note to load similar content."
              })}
            </p>
          ) : null}

          <IconButton
            ariaLabel={t("option:notesSearch.graphFocusCurrent", {
              defaultValue: "Focus current note"
            })}
            className={iconButtonClassName}
            onClick={onFocusCurrent}>
            <Focus size={iconSize} aria-hidden="true" />
          </IconButton>
          <IconButton
            ariaLabel={t("option:notesSearch.graphExpand", {
              defaultValue: "Expand graph"
            })}
            className={iconButtonClassName}
            disabled={!canExpand}
            onClick={onExpand}>
            <Plus size={iconSize} aria-hidden="true" />
          </IconButton>
          <IconButton
            ariaLabel={t("option:notesSearch.graphRefresh", {
              defaultValue: "Refresh graph"
            })}
            className={iconButtonClassName}
            disabled={isRefreshing}
            onClick={onRefresh}>
            <RefreshCw size={iconSize} aria-hidden="true" />
          </IconButton>
          <IconButton
            ariaLabel={t("option:notesSearch.graphZoomIn", {
              defaultValue: "Zoom in"
            })}
            className={iconButtonClassName}
            disabled={viewMode !== "canvas"}
            onClick={onZoomIn}>
            <ZoomIn size={iconSize} aria-hidden="true" />
          </IconButton>
          <IconButton
            ariaLabel={t("option:notesSearch.graphZoomOut", {
              defaultValue: "Zoom out"
            })}
            className={iconButtonClassName}
            disabled={viewMode !== "canvas"}
            onClick={onZoomOut}>
            <ZoomOut size={iconSize} aria-hidden="true" />
          </IconButton>
          <IconButton
            ariaLabel={t("option:notesSearch.graphFit", {
              defaultValue: "Fit graph to view"
            })}
            className={iconButtonClassName}
            disabled={viewMode !== "canvas"}
            onClick={onFit}>
            <Maximize2 size={iconSize} aria-hidden="true" />
          </IconButton>

          <div ref={edgeMenuRef} className="relative">
            <IconButton
              ariaLabel={t("option:notesSearch.graphEdgeVisibility", {
                defaultValue: "Edge visibility"
              })}
              className={iconButtonClassName}
              ariaExpanded={edgeMenuOpen}
              ariaControls={EDGE_MENU_ID}
              onClick={() => setEdgeMenuOpen((open) => !open)}>
              <SlidersHorizontal size={iconSize} aria-hidden="true" />
            </IconButton>
            {edgeMenuOpen ? (
              <div
                id={EDGE_MENU_ID}
                role="group"
                aria-label={t("option:notesSearch.graphEdgeVisibilityFilters", {
                  defaultValue: "Edge visibility filters"
                })}
                className="absolute right-0 top-12 z-20 min-w-[190px] border border-border bg-elevated p-3 shadow-lg">
                {EDGE_OPTIONS.map(({ type, labelKey, defaultLabel }) => (
                  <label
                    key={type}
                    className="flex min-h-8 items-center gap-2 text-sm text-text">
                    <input
                      type="checkbox"
                      checked={visibleEdgeTypes.has(type)}
                      onChange={() => onToggleEdgeType(type)}
                    />
                    {t(labelKey, { defaultValue: defaultLabel })}
                  </label>
                ))}
                {suggestionsAuthorized ? (
                  <label className="flex min-h-8 items-center gap-2 border-t border-border pt-2 text-sm text-text">
                    <input
                      type="checkbox"
                      checked={showProvisional}
                      onChange={onToggleProvisional}
                    />
                    {t("option:notesSearch.graphSuggestions", {
                      defaultValue: "Suggestions"
                    })}
                  </label>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  )
}

export default NotesGraphToolbar
