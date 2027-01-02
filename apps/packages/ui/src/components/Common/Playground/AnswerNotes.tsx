import React from "react"
import { useTranslation } from "react-i18next"

type Props = {
  sources?: Array<{ mode?: string }>
  metadataExtra?: Record<string, unknown>
  onShowSources?: () => void
  onRetryWithWebSearch?: () => void
}

const linkButton =
  "font-medium text-primary underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus rounded-lg"

/** What happened to an answer's web search and interactive request, under the answer. */
export const AnswerNotes: React.FC<Props> = ({ sources, metadataExtra, onShowSources, onRetryWithWebSearch }) => {
  const { t } = useTranslation(["playground"])
  const webResults = (sources ?? []).filter((source) => source?.mode === "web_search").length
  const ran = metadataExtra?.webSearchRan === true
  const failed = metadataExtra?.webSearchFailed === true
  const textFallback = metadataExtra?.interactiveRequested === true && !metadataExtra?.dynamic_ui
  if (webResults === 0 && !ran && !failed && !textFallback) return null

  return (
    <div data-testid="answer-notes" className="mt-2 flex flex-col gap-1 text-xs text-text-muted">
      {webResults > 0 ? (
        <p>
          <span>{t("playground:answerNotes.searched", "Searched the web · {{count}} results", { count: webResults })}</span>
          {onShowSources && (
            <>
              {" · "}
              <button type="button" className={linkButton} onClick={onShowSources}>
                {t("playground:answerNotes.showSources", "Show sources")}
              </button>
            </>
          )}
        </p>
      ) : ran ? (
        <p>{t("playground:answerNotes.searchedNone", "Searched the web · no results")}</p>
      ) : null}
      {failed && (
        <p>
          <span>{t("playground:answerNotes.searchFailed", "Web search failed, answered without it")}</span>
          {onRetryWithWebSearch && (
            <>
              {" · "}
              <button type="button" className={linkButton} onClick={onRetryWithWebSearch}>
                {t("playground:answerNotes.retry", "Retry with search")}
              </button>
            </>
          )}
        </p>
      )}
      {textFallback && (
        <p>{t("playground:answerNotes.interactiveFallback", "Asked for an interactive view; this answer is plain text.")}</p>
      )}
    </div>
  )
}
