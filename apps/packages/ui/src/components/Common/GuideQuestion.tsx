import React from "react"
import { useLocation } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { useSelectedModel } from "@/hooks/chat/useSelectedModel"
import { useTutorialStore, type GuidePoint } from "@/store/tutorials"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"

type Props = { onStart: (tutorialId: string, point: GuidePoint) => boolean }

export function GuideQuestion({ onStart }: Props) {
  const { t } = useTranslation("tutorials")
  const [expanded, setExpanded] = React.useState(false)
  const location = useLocation()
  return (
    <div className="rounded-lg border border-border p-3">
      <button
        type="button"
        aria-expanded={expanded}
        className="min-h-10 text-sm font-medium text-primary"
        onClick={() => setExpanded(!expanded)}
      >
        {t("guide.ask", "Ask about this page")}
      </button>
      {expanded && (
        <QuestionForm
          key={JSON.stringify([
            location.key,
            location.pathname,
            location.search,
            location.hash
          ])}
          onStart={onStart}
        />
      )}
    </div>
  )
}

function QuestionForm({ onStart }: Props) {
  const { t } = useTranslation("tutorials")
  const { selectedModel } = useSelectedModel()
  const { pathname } = useLocation()
  const [question, setQuestion] = React.useState("")
  const [answer, setAnswer] = React.useState("")
  const [error, setError] = React.useState(false)
  const [pending, setPending] = React.useState(false)
  const controller = React.useRef<AbortController | null>(null)
  const cancel = React.useCallback(() => {
    controller.current?.abort()
    controller.current = null
    setPending(false)
  }, [])
  React.useLayoutEffect(() => {
    const stop = watchChatAccountChanges((changed) => {
      if (!changed) return
      cancel()
      setQuestion("")
      setAnswer("")
      setError(false)
    })
    setAnswer("")
    setPending(false)
    return () => {
      stop()
      controller.current?.abort()
      controller.current = null
    }
  }, [selectedModel, cancel])

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!selectedModel || !question.trim() || controller.current) return
    const request = new AbortController()
    controller.current = request
    setPending(true)
    setAnswer("")
    setError(false)
    try {
      const { askGuide } = await import("./guide-answer")
      request.signal.throwIfAborted()
      const result = await askGuide({
        model: selectedModel,
        pathname,
        question: question.trim(),
        completedTutorialIds: useTutorialStore.getState().completedTutorials,
        translate: (key, fallback) => t(key, fallback),
        signal: request.signal
      })
      if (request.signal.aborted) return
      if (!result.point) setAnswer(result.message)
      else if (!onStart(result.tutorialId, result.point)) setError(true)
    } catch {
      if (!request.signal.aborted) setError(true)
    } finally {
      if (controller.current === request) {
        controller.current = null
        setPending(false)
      }
    }
  }
  if (!selectedModel)
    return (
      <p className="text-sm text-text-muted">
        {t("guide.noModel", "Choose a model in Chat to ask the guide.")}
      </p>
    )
  return (
    <form className="mt-2 space-y-2 text-sm" onSubmit={submit}>
      <label className="block">
        {t("guide.question", "Question for the guide")}
        <input
          type="text"
          maxLength={600}
          required
          readOnly={pending}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          className="mt-1 block min-h-11 w-full rounded-lg border border-border bg-bg px-3 text-text"
        />
      </label>
      <p className="break-words text-xs text-text-muted">
        {t(
          "guide.disclosure",
          "Your question and the help text for visible controls go to this Chat model."
        )}{" "}
        {selectedModel}
      </p>
      {error && (
        <p role="alert" className="text-danger">
          {t(
            "guide.failed",
            "The guide couldn't show a step. Try again or choose a tour below."
          )}
        </p>
      )}
      {answer && (
        <p role="status" className="break-words">
          {answer}
        </p>
      )}
      {pending ? (
        <button
          type="button"
          onClick={(event) => {
            // React can reuse this node as Submit before click activation ends.
            event.preventDefault()
            cancel()
          }}
          className="min-h-10 text-primary"
        >
          {t("guide.cancel", "Cancel question")}
        </button>
      ) : (
        <button
          type="submit"
          disabled={!question.trim()}
          className="min-h-10 rounded-lg bg-primary px-3 text-primary-foreground disabled:opacity-50"
        >
          {t("guide.submit", "Ask guide")}
        </button>
      )}
    </form>
  )
}
