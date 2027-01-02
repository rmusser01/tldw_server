import { Tooltip } from "antd"
import { CopyCheckIcon, CopyIcon } from "lucide-react"
import type { FC } from "react"
import { CopyStatus, useCopyFailedHint } from "./CopyStatus"
import { COPY_FEEDBACK_MS, useCopyFeedback } from "./useCopyFeedback"

type Props = {
  /** The exact source to put on the clipboard. */
  value: string
  /** Accessible name and tooltip, e.g. "Copy code". */
  label: string
  /** Short confirmation shown next to the icon after a copy, e.g. "Copied". */
  copiedLabel?: string
  className?: string
}

/**
 * Copy button shared by every code block surface (the full CodeBlock and the
 * slim chat toolbar), so copy behaviour and feedback stay identical. The
 * result is announced next to the button, and a failed copy says so.
 */
export const CodeCopyButton: FC<Props> = ({
  value,
  label,
  copiedLabel,
  className = ""
}) => {
  const { status, attempt, copied, failed, copy } = useCopyFeedback(COPY_FEEDBACK_MS, value)
  const failedHint = useCopyFailedHint()

  return (
    <span className="inline-flex max-w-full flex-wrap items-center gap-1.5">
      <Tooltip title={failed ? failedHint : label}>
        <button
          type="button"
          onClick={() => {
            void copy(value)
          }}
          aria-label={label}
          className={`flex min-h-7 min-w-7 items-center justify-center rounded-lg bg-none p-1 [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 ${className}`}>
          {!copied ? (
            <CopyIcon className="size-4" aria-hidden="true" />
          ) : (
            <CopyCheckIcon className="size-4 text-success" aria-hidden="true" />
          )}
        </button>
      </Tooltip>
      <CopyStatus status={status} attempt={attempt} copiedLabel={copiedLabel} />
    </span>
  )
}
