import { Tooltip } from "antd"
import { CopyCheckIcon, CopyIcon } from "lucide-react"
import { useTranslation } from "react-i18next"
import { CopyStatus, useCopyFailedHint } from "./CopyStatus"
import { useCopyFeedback } from "./useCopyFeedback"

/** Keep the selectable fallback outside the compact diagram toolbar. */
export function useMermaidSourceCopy(source: string, open = true) {
  const { t } = useTranslation("common")
  const label = t("copyMermaidSource", "Copy Mermaid source")
  const hint = useCopyFailedHint()
  const { status, attempt, copy, copied, failed } = useCopyFeedback(
    2000, open ? source : null, { persistFailure: true }
  )

  return {
    copyButton: (
      <Tooltip title={failed ? hint : label}>
        <button
          type="button"
          aria-label={label}
          onClick={() => void copy(source)}
          className="inline-flex size-8 items-center justify-center rounded-lg text-text-muted hover:bg-primary/10 hover:text-text"
        >
          {copied ? (
            <CopyCheckIcon aria-hidden="true" className="size-4 text-success" />
          ) : (
            <CopyIcon aria-hidden="true" className="size-4" />
          )}
        </button>
      </Tooltip>
    ),
    copyFeedback: (
      <>
        <CopyStatus
          status={status}
          attempt={attempt}
          failureHint={hint}
          className={failed ? "block text-text" : "sr-only"}
        />
        {failed && (
          <textarea
            readOnly
            aria-label={t("mermaidSource", "Mermaid source")}
            className="my-2 block w-full min-w-0 rounded-lg border border-border bg-bg p-2 font-mono text-control text-text"
            rows={4}
            value={source}
            onFocus={event => event.currentTarget.select()}
          />
        )}
      </>
    )
  }
}
