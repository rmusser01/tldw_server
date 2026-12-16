import { useMemo, useState } from "react"
import { Link, useInRouterContext } from "react-router-dom"
import type { WorkspaceSource } from "@/types/workspace"

export type WorkspaceRailProps = {
  workspaceName: string
  sources: WorkspaceSource[]
  sourcesLoading?: boolean
  sourcesError?: string | null
  browsedSourceId: string | null
  stagedSourceIds: string[]
  onBrowseSource: (sourceId: string) => void
  onStageSources: (sourceIds: string[]) => void
  onUnstageSource?: (sourceId: string) => void
  addSourceHref?: string
  openLibraryHref?: string
}

const panelClass = "rounded-md border border-border bg-surface px-3 py-2"
const headingClass = "text-label uppercase font-semibold text-text-muted"
const buttonClass =
  "inline-flex min-h-11 min-w-11 items-center justify-center break-words rounded-lg border border-border px-2.5 py-1 text-xs font-medium !text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50 xl:min-h-8"

const DEFAULT_ADD_SOURCE_HREF = "/research-workspace?tab=sources"
const DEFAULT_OPEN_LIBRARY_HREF = "/media"

type SourceRailStatus = "ready" | "processing" | "error" | "unavailable"

const getSourceStatus = (source: WorkspaceSource): SourceRailStatus => {
  if (source.status === "processing" || source.status === "error") {
    return source.status
  }
  if (source.status === "ready" || !source.status) {
    return "ready"
  }
  return "unavailable"
}

export const WorkspaceRail = ({
  workspaceName,
  sources,
  sourcesLoading = false,
  sourcesError = null,
  browsedSourceId,
  stagedSourceIds,
  onBrowseSource,
  onStageSources,
  onUnstageSource,
  addSourceHref = DEFAULT_ADD_SOURCE_HREF,
  openLibraryHref = DEFAULT_OPEN_LIBRARY_HREF
}: WorkspaceRailProps) => {
  const [filter, setFilter] = useState("")
  const inRouterContext = useInRouterContext()
  const stagedSourceIdSet = useMemo(
    () => new Set(stagedSourceIds),
    [stagedSourceIds]
  )
  const normalizedFilter = filter.trim().toLowerCase()
  const visibleSources = useMemo(
    () =>
      normalizedFilter
        ? sources.filter((source) =>
            source.title.toLowerCase().includes(normalizedFilter)
          )
        : sources,
    [normalizedFilter, sources]
  )
  const titleCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const source of visibleSources) {
      counts.set(source.title, (counts.get(source.title) ?? 0) + 1)
    }
    return counts
  }, [visibleSources])

  return (
    <aside
      aria-label="Chat workspace sources"
      className="flex min-w-0 flex-col gap-2 text-sm"
    >
      <section className={panelClass}>
        <p className={headingClass}>Workspace</p>
        <h2 className="mt-1 min-w-0 break-words text-sm font-semibold text-text">
          {workspaceName}
        </h2>
      </section>

      <section className={panelClass}>
        <label
          htmlFor="chat-workspace-source-filter"
          className="text-caption font-semibold text-text-muted"
        >
          Filter sources
        </label>
        <input
          id="chat-workspace-source-filter"
          type="search"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
          className="mt-2 min-h-[32px] w-full rounded-lg border border-border bg-surface2 px-2 py-1 text-sm text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        />
      </section>

      <section className={panelClass}>
        <h3 className={headingClass}>Library</h3>
        <div className="mt-2 flex flex-wrap gap-2">
          {inRouterContext ? (
            <>
              <Link to={addSourceHref} className={buttonClass}>
                Add source
              </Link>
              <Link to={openLibraryHref} className={buttonClass}>
                Open library
              </Link>
            </>
          ) : (
            <>
              <a href={addSourceHref} className={buttonClass}>
                Add source
              </a>
              <a href={openLibraryHref} className={buttonClass}>
                Open library
              </a>
            </>
          )}
        </div>
      </section>

      <section className={panelClass}>
        <h3 className={headingClass}>Sources</h3>
        {sourcesError && sources.length > 0 ? (
          <p className="mt-2 text-xs text-text" role="alert">
            {sourcesError}
          </p>
        ) : null}
        {sourcesLoading && sources.length > 0 ? (
          <p className="mt-2 text-xs text-text-muted" role="status">
            Refreshing workspace sources
          </p>
        ) : null}
        {visibleSources.length > 0 ? (
          <ul className="mt-2 space-y-2">
            {visibleSources.map((source) => {
              const status = getSourceStatus(source)
              const isReady = status === "ready"
              const isStaged = stagedSourceIdSet.has(source.id)
              const isBrowsed = browsedSourceId === source.id
              const hasDuplicateTitle = (titleCounts.get(source.title) ?? 0) > 1
              const actionNameSuffix = hasDuplicateTitle ? ` ${source.id}` : ""

              return (
                <li
                  key={source.id}
                  className="min-w-0 rounded-md border border-border bg-surface2/50 px-2 py-1.5"
                >
                  <div className="flex min-w-0 flex-col gap-1">
                    <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
                      <span className="min-w-0 break-words text-sm font-medium text-text">
                        {source.title}
                      </span>
                      <span className="text-xs text-text-muted">{source.type}</span>
                      {!isReady ? (
                        <span className="text-xs text-text-muted">{status}</span>
                      ) : null}
                      {isStaged ? (
                        <span className="text-xs font-medium text-text">
                          Context staged
                        </span>
                      ) : null}
                      {isBrowsed ? (
                        <span className="text-xs text-text-muted">Browsing</span>
                      ) : null}
                    </div>
                    {source.statusMessage ? (
                      <p className="min-w-0 break-words text-xs text-text-muted">
                        {source.statusMessage}
                      </p>
                    ) : null}
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        className={buttonClass}
                        aria-label={`Browse ${source.title}${actionNameSuffix}`}
                        onClick={() => onBrowseSource(source.id)}
                      >
                        Browse
                      </button>
                      {isStaged ? (
                        <button
                          type="button"
                          className={buttonClass}
                          aria-label={`Unstage ${source.title}${actionNameSuffix} from chat`}
                          onClick={() => onUnstageSource?.(source.id)}
                        >
                          Unstage
                        </button>
                      ) : (
                        <button
                          type="button"
                          className={buttonClass}
                          aria-label={`Stage ${source.title}${actionNameSuffix} for chat`}
                          disabled={!isReady}
                          onClick={() => {
                            if (isReady) {
                              onStageSources([source.id])
                            }
                          }}
                        >
                          Stage
                        </button>
                      )}
                    </div>
                  </div>
                </li>
              )
            })}
          </ul>
        ) : (
          <p
            role={sourcesError ? "alert" : "status"}
            className="mt-2 rounded-md border border-dashed border-border bg-surface2/40 px-2 py-1.5 text-xs text-text-muted"
          >
            {sourcesError
              ? sourcesError
              : sourcesLoading
                ? "Loading workspace sources"
                : sources.length === 0
                  ? "No workspace sources yet"
                  : "No sources match the filter"}
          </p>
        )}
      </section>

      <section className={panelClass}>
        <h3 className={headingClass}>Study</h3>
        <p className="mt-1 text-xs text-text-muted">No generated study set</p>
      </section>
    </aside>
  )
}
