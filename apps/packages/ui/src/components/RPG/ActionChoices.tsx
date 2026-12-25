import React from "react"

export function ActionChoices({
  choices,
  pick
}: {
  choices?: string[]
  pick: (action: string) => void
}) {
  if (!choices?.length) return null
  return (
    <div
      role="group"
      aria-label="Suggested actions"
      className="grid gap-2 sm:grid-cols-2"
    >
      {choices.map((choice, i) => (
        <button
          type="button"
          key={i}
          className="min-h-11 break-words rounded-lg border border-border bg-surface2 px-3 py-2 text-left text-sm hover:border-primary focus-visible:outline-2 focus-visible:outline-focus"
          onClick={() => pick(choice)}
        >
          {choice}
        </button>
      ))}
    </div>
  )
}
