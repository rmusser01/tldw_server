/**
 * RunOutput: shows one step's output, or the run's result, as text.
 * Long output is cut to a preview until the reader asks for all of it.
 */

import { useState } from "react"

export const RUN_OUTPUT_PREVIEW_CHARS = 2000

/** A string is shown as it is; anything else as indented JSON; nothing as "". */
export const formatRunOutput = (value: unknown): string => {
  if (value === undefined || value === null) return ""
  if (typeof value === "string") return value
  return JSON.stringify(value, null, 2) ?? ""
}

interface RunOutputProps {
  value: unknown
  truncated?: boolean
  emptyText?: string
}

export const RunOutput = ({
  value,
  truncated = false,
  emptyText = "No output was returned for this step."
}: RunOutputProps) => {
  const [expanded, setExpanded] = useState(false)
  const text = formatRunOutput(value)

  if (truncated && !text) {
    return <p className="text-xs text-text-subtle">This output is over 64 KB, so the server did not send it.</p>
  }
  if (!text) return <p className="text-xs text-text-subtle">{emptyText}</p>

  const long = text.length > RUN_OUTPUT_PREVIEW_CHARS
  const shown = long && !expanded ? text.slice(0, RUN_OUTPUT_PREVIEW_CHARS) + "…" : text
  return (
    <div>
      <pre className="mt-2 whitespace-pre-wrap break-words rounded border border-border p-2 text-xs">{shown}</pre>
      {long && (
        <ToggleButton expanded={expanded} count={text.length} onToggle={() => setExpanded((open) => !open)} />
      )}
    </div>
  )
}

const ToggleButton = ({ expanded, count, onToggle }: { expanded: boolean; count: number; onToggle: () => void }) => (
  <button type="button" aria-expanded={expanded} onClick={onToggle} className="mt-1 text-xs text-primary underline">
    {expanded ? "Show less" : `Show all (${count} characters)`}
  </button>
)

export default RunOutput
