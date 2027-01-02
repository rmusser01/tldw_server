import React from "react"

type ChatErrorDetailsProps = {
  detail: string
  labels: { show: string; hide: string }
}

export function ChatErrorDetails({ detail, labels }: ChatErrorDetailsProps) {
  const [expanded, setExpanded] = React.useState(false)
  const id = React.useId()
  return (
    <>
      <button
        type="button"
        aria-expanded={expanded}
        aria-controls={expanded ? id : undefined}
        onClick={() => setExpanded(previous => !previous)}
        className="mt-2 min-h-11 rounded-lg text-control font-medium text-text underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus xl:min-h-8"
      >
        {expanded ? labels.hide : labels.show}
      </button>
      {expanded && (
        <pre
          id={id}
          tabIndex={0}
          className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded bg-danger/10 p-2 font-mono text-xs text-text [overflow-wrap:anywhere] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          {detail}
        </pre>
      )}
    </>
  )
}
