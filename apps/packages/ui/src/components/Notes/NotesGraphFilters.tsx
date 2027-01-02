import React from "react"
import { useTranslation } from "react-i18next"

const TAG_SETTLE_MS = 300

type NotesGraphFiltersProps = {
  tagOptions: string[]
  tag: string | null
  minimumConnections: number
  onMinimumConnectionsChange: (minimum: number) => void
  orphansOnly?: boolean
  onTagChange: (tag: string | null) => void
  onOrphansOnlyChange?: (orphansOnly: boolean) => void
}

/**
 * Graph filters (NL-11): a tag, which the server applies and which works for
 * a library of any size, and "Linked notes only", which hides the notes that
 * no shown link joins to another note.
 */
const NotesGraphFilters: React.FC<NotesGraphFiltersProps> = ({
  tagOptions,
  tag,
  minimumConnections,
  onMinimumConnectionsChange,
  orphansOnly = false,
  onTagChange,
  onOrphansOnlyChange
}) => {
  const { t } = useTranslation(["option"])
  const tagLabel = t("option:notesSearch.graphFilterTag", { defaultValue: "Tag" })
  const connectionsHintId = React.useId()
  const linkedOnly = minimumConnections > 0
  // A native select fires change on every arrow key; wait for the reader to
  // settle before refetching the graph (NL-11 review).
  const [pendingTag, setPendingTag] = React.useState<string | null | undefined>(
    undefined
  )
  const onTagChangeRef = React.useRef(onTagChange)
  React.useEffect(() => {
    onTagChangeRef.current = onTagChange
  }, [onTagChange])
  React.useEffect(() => {
    if (pendingTag === undefined) return
    const timer = window.setTimeout(() => {
      setPendingTag(undefined)
      onTagChangeRef.current(pendingTag)
    }, TAG_SETTLE_MS)
    return () => window.clearTimeout(timer)
  }, [pendingTag])
  const options = React.useMemo(
    () => (tag && !tagOptions.includes(tag) ? [tag, ...tagOptions] : tagOptions),
    [tag, tagOptions]
  )

  return (
    <fieldset
      className="flex min-h-11 min-w-0 flex-wrap items-end gap-2 border border-border bg-surface px-2 py-1"
      data-testid="notes-graph-filters">
      <legend className="sr-only">
        {t("option:notesSearch.graphFilters", { defaultValue: "Graph filters" })}
      </legend>
      <label className="flex flex-col gap-0.5 text-xs text-text-muted">
        {tagLabel}
        <select
          aria-label={tagLabel}
          className="h-8 max-w-[180px] border border-border bg-bg px-2 py-0 text-sm text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
          value={(pendingTag === undefined ? tag : pendingTag) ?? ""}
          onChange={(event) => setPendingTag(event.target.value || null)}>
          <option value="">
            {t("option:notesSearch.graphFilterAnyTag", {
              defaultValue: "All tags"
            })}
          </option>
          {options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      </label>
      <label className="flex h-9 items-center gap-2 whitespace-nowrap text-sm text-text">
        <input
          type="checkbox"
          checked={linkedOnly}
          onChange={() => {
            const next = !linkedOnly
            onMinimumConnectionsChange(next ? 1 : 0)
            if (next && orphansOnly) onOrphansOnlyChange?.(false)
          }}
        />
        {t("option:notesSearch.graphFilterLinkedOnly", {
          defaultValue: "Linked notes only"
        })}
      </label>
      {linkedOnly && (
        <label className="flex min-w-0 flex-col gap-1 text-label text-text">
          {t("option:notesSearch.graphMinimumConnections", { defaultValue: "Minimum connections" })}
          <select
            aria-describedby={minimumConnections > 1 ? connectionsHintId : undefined}
            className="h-8 border border-border bg-bg px-2 text-sm text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
            value={minimumConnections}
            onChange={(event) => onMinimumConnectionsChange(Number(event.target.value))}>
            {[1, 2, 3, 5, 10].map((minimum) => (
              <option key={minimum} value={minimum}>{minimum}</option>
            ))}
          </select>
        </label>
      )}
      {onOrphansOnlyChange && (
        <label className="flex h-9 items-center gap-2 whitespace-nowrap text-sm text-text">
          <input
            type="checkbox"
            checked={orphansOnly}
            onChange={() => {
              const next = !orphansOnly
              onOrphansOnlyChange(next)
              if (next && linkedOnly) onMinimumConnectionsChange(0)
            }}
            data-testid="notes-graph-filter-orphans"
          />
          {t("option:notesSearch.graphFilterOrphansOnly", {
            defaultValue: "Unlinked notes only"
          })}
        </label>
      )}
      {minimumConnections > 1 && (
        <p className="basis-full text-caption text-text-muted" id={connectionsHintId}>
          {t("option:notesSearch.graphMinimumConnectionsHint", {
            defaultValue: "Counts distinct notes connected by visible link types in the loaded graph. Focused and selected notes stay visible."
          })}
        </p>
      )}
    </fieldset>
  )
}

export default NotesGraphFilters
