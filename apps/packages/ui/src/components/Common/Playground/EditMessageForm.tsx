import React from "react"
import { useTranslation } from "react-i18next"
import useDynamicTextareaSize from "~/hooks/useDynamicTextareaSize"
import { isFirefoxTarget } from "@/config/platform"
import { useSimpleForm } from "@/hooks/useSimpleForm"
import { Button } from "@/components/Common/Button"
import { getMessageEditFeedback } from "@/utils/message-edit-feedback"
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { decodeReasoningText, encodeReasoningText, isEditableReasoningContent } from "@/libs/reasoning"

type Props = {
  value: string
  onSumbit: (
    value: string,
    isSend: boolean,
    isCurrent?: () => boolean,
    isOriginCurrent?: () => boolean
  ) => unknown
  onClose: () => void
  isBot: boolean
  reasoningRange?: { start: number; end: number }
  saveDisabledReason?: string | null
  saveAndSubmitDisabledReason?: string | null
}

export const EditMessageForm = (props: Props) => {
  const selection = useHistorySelectionContext()
  const composing = React.useRef(false)
  const mounted = React.useRef(true)
  const attempt = React.useRef<object | null>(null)
  const source = React.useRef({ value: props.value, revision: 0 })
  const baseline = React.useRef(0)
  const expectedAcknowledgement = React.useRef<string | null>(null)
  const [pending, setPending] = React.useState(false)
  const [feedback, setFeedback] = React.useState<string | null>(null)
  const copyAttempt = React.useRef<{ isCurrent: () => boolean } | null>(null)
  const [copying, setCopying] = React.useState(false)
  const [copyFeedback, setCopyFeedback] = React.useState<{
    text: string
    inputRevision: number
    sourceRevision: number
    isSourceCurrent: () => boolean
  } | null>(null)
  const textareaRef = React.useRef<HTMLTextAreaElement>(null)
  const feedbackId = React.useId()
  const { t } = useTranslation("common")
  const { reasoningRange } = props
  const storedReasoning = reasoningRange
    ? props.value.slice(reasoningRange.start, reasoningRange.end)
    : ""
  const reasoningText = decodeReasoningText(storedReasoning)
  const form = useSimpleForm({
    initialValues: {
      message: reasoningRange ? reasoningText : props.value
    }
  })
  const attachTextarea = useDynamicTextareaSize(
    textareaRef,
    form.values.message,
    300
  )

  if (source.current.value !== props.value) {
    source.current = {
      value: props.value,
      revision: source.current.revision + 1
    }
    // A confirmed write can reach the parent after the user has continued typing.
    if (expectedAcknowledgement.current === props.value) {
      baseline.current = source.current.revision
    }
    expectedAcknowledgement.current = null
  }

  React.useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      attempt.current = null
      copyAttempt.current = null
    }
  }, [])

  React.useEffect(() => {
    if (copyAttempt.current && !copyAttempt.current.isCurrent()) {
      copyAttempt.current = null
      setCopying(false)
    }
    if (
      copyFeedback &&
      (copyFeedback.inputRevision !== form.getRevision() ||
        copyFeedback.sourceRevision !== source.current.revision ||
        !copyFeedback.isSourceCurrent())
    )
      setCopyFeedback(null)
  })

  const issueMessage = (issue: unknown) => {
    const copy = getMessageEditFeedback(issue)
    return t(copy.key, copy.fallback)
  }
  const changedMessage = issueMessage({ reason: "message_changed" })
  const close = () => {
    attempt.current = null
    copyAttempt.current = null
    setPending(false)
    setCopying(false)
    setCopyFeedback(null)
    props.onClose()
  }

  const copySource = captureChatDraftSource(selection?.fence())
  const copyEdit = async () => {
    if (copyAttempt.current || !copySource.isCurrent()) return
    const inputRevision = form.getRevision(),
      sourceRevision = source.current.revision
    const currentCopy: { isCurrent: () => boolean } = {
      isCurrent: () =>
        mounted.current &&
        copyAttempt.current === currentCopy &&
        form.getRevision() === inputRevision &&
        source.current.revision === sourceRevision &&
        copySource.isCurrent()
    }
    const isCurrent = currentCopy.isCurrent
    copyAttempt.current = currentCopy
    setCopying(true)
    setCopyFeedback(null)
    try {
      // Authored edits copy verbatim; saved-reply preferences may strip markup.
      await navigator.clipboard.writeText(form.getValues().message)
      if (isCurrent())
        setCopyFeedback({
          inputRevision,
          sourceRevision,
          isSourceCurrent: copySource.isCurrent,
          text: t("editMessage.copied", "Edit copied")
        })
    } catch {
      if (isCurrent())
        setCopyFeedback({
          inputRevision,
          sourceRevision,
          isSourceCurrent: copySource.isCurrent,
          text: t(
            "editMessage.copyFailed",
            "Copy failed. Select your edited text and use your browser's Copy command."
          )
        })
    } finally {
      if (mounted.current && copyAttempt.current === currentCopy) {
        copyAttempt.current = null
        setCopying(false)
      }
    }
  }

  const save = async (isSend: boolean) => {
    if (composing.current || attempt.current) return
    if (source.current.revision !== baseline.current) {
      setFeedback(changedMessage)
      return
    }
    const currentAttempt = {}
    const originalSource = source.current
    const revision = form.getRevision()
    const draft = form.getValues().message
    const editedText = reasoningText === storedReasoning ? draft : encodeReasoningText(draft)
    if (reasoningRange && !isEditableReasoningContent(editedText)) {
      setFeedback(t(
        "reasoning.invalidEdit",
        "Enter thinking text and keep any thinking tags balanced."
      ))
      return
    }
    const value = reasoningRange
      ? originalSource.value.slice(0, reasoningRange.start) +
        editedText +
        originalSource.value.slice(reasoningRange.end)
      : draft
    attempt.current = currentAttempt
    setPending(true)
    setFeedback(null)
    try {
      const isOriginCurrent = () =>
        mounted.current &&
        attempt.current === currentAttempt &&
        (source.current.revision === originalSource.revision ||
          (source.current.revision === originalSource.revision + 1 &&
            source.current.value === value))
      const isCurrent = () =>
        isOriginCurrent() && form.getRevision() === revision
      const outcome = props.onSumbit(value, isSend, isCurrent, isOriginCurrent)
      const asynchronous =
        outcome !== null &&
        (typeof outcome === "object" || typeof outcome === "function") &&
        "then" in outcome &&
        typeof outcome.then === "function"
      const result = await outcome
      if (!mounted.current || attempt.current !== currentAttempt) return
      const unchangedSource =
        source.current.revision === originalSource.revision
      const acknowledgedSource =
        source.current.revision === originalSource.revision + 1 &&
        source.current.value === value
      if (!unchangedSource && !acknowledgedSource) {
        setFeedback(changedMessage)
        return
      }
      if (
        (result === undefined && asynchronous) ||
        (result !== undefined &&
          result !== true &&
          !(
            result &&
            typeof result === "object" &&
            "status" in result &&
            result.status === "submitted"
          ))
      ) {
        setFeedback(issueMessage(result))
        return
      }
      baseline.current = source.current.revision
      expectedAcknowledgement.current =
        unchangedSource && originalSource.value !== value ? value : null
      if (form.getRevision() === revision) close()
    } catch (error) {
      if (mounted.current && attempt.current === currentAttempt)
        setFeedback(issueMessage(error))
    } finally {
      if (mounted.current && attempt.current === currentAttempt) {
        attempt.current = null
        setPending(false)
      }
    }
  }

  const saveOnlyDisabledReason = props.saveDisabledReason ?? null
  const submitDisabledReason = props.isBot
    ? saveOnlyDisabledReason
    : (props.saveAndSubmitDisabledReason ?? saveOnlyDisabledReason)
  const upfrontNotice =
    saveOnlyDisabledReason ?? props.saveAndSubmitDisabledReason ?? null
  const alert =
    !pending && source.current.revision !== baseline.current
      ? changedMessage
      : feedback
  const describedByIds = [
    upfrontNotice ? `${feedbackId}-limitation` : null,
    alert ? feedbackId : null
  ]
    .filter(Boolean)
    .join(" ") || undefined

  return (
    <form
      data-chat-message-editor
      aria-busy={pending}
      onSubmit={form.onSubmit(() => {
        if (submitDisabledReason) return
        void save(!props.isBot)
      })}
      className="flex flex-col gap-2">
      {upfrontNotice && (
        <p
          id={`${feedbackId}-limitation`}
          role="note"
          className="rounded-md border border-warn/35 bg-warn/10 px-2.5 py-1.5 text-xs text-text">
          {upfrontNotice}
        </p>
      )}
      <textarea
        {...form.getInputProps("message")}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            event.preventDefault()
            close()
          }
        }}
        onCompositionStart={() => {
          if (!isFirefoxTarget) composing.current = true
        }}
        onCompositionEnd={() => {
          if (!isFirefoxTarget) composing.current = false
        }}
        aria-label={reasoningRange
          ? t("reasoning.edit", "Edit thinking")
          : t("editMessage.label", "Edit message")}
        aria-describedby={describedByIds}
        required
        autoFocus
        rows={1}
        style={{ minHeight: "60px" }}
        tabIndex={0}
        placeholder={reasoningRange ? undefined : t("editMessage.placeholder")}
        ref={attachTextarea}
        className="w-full bg-transparent text-body text-text placeholder:text-text-muted focus-within:outline-none focus:ring-0 focus-visible:ring-0 ring-0 border-0"
      />
      {pending && (
        <p role="status" className="text-sm text-text-muted">
          {t("saving")}
        </p>
      )}
      {alert && (
        <p id={feedbackId} role="alert" className="text-sm text-text">
          {alert}
        </p>
      )}
      {!pending && copying && (
        <p role="status" className="text-sm text-text-muted">
          {t("editMessage.copying", "Copying edit...")}
        </p>
      )}
      {!pending &&
        copyFeedback?.inputRevision === form.getRevision() &&
        copyFeedback?.sourceRevision === source.current.revision &&
        copyFeedback.isSourceCurrent() && (
          <p role="status" className="text-sm text-text-muted">
            {copyFeedback.text}
          </p>
        )}
      <div
        className={`mt-2 flex w-full flex-wrap gap-2 ${props.isBot ? "justify-end" : "justify-between"}`}>
        {!props.isBot && (
          <Button
            variant="outline"
            disabled={pending || Boolean(saveOnlyDisabledReason)}
            title={saveOnlyDisabledReason || undefined}
            onClick={() => {
              if (saveOnlyDisabledReason) return
              void save(false)
            }}
            ariaLabel={t("save")}>
            {t("save")}
          </Button>
        )}
        {(alert || upfrontNotice) && !pending && (
          <Button
            variant="outline"
            disabled={copying}
            onClick={() => {
              void copyEdit()
            }}
            ariaLabel={t("editMessage.copy", "Copy edit")}>
            {t("editMessage.copy", "Copy edit")}
          </Button>
        )}
        {alert === changedMessage &&
          !pending &&
          selection?.status === "ready" &&
          selection.view && (
            <Button
              variant="outline"
              data-testid="edit-message-load-latest"
              onClick={() => {
                if (selection.sendConflict && selection.view) {
                  void selection.loadLatest(selection.view, copySource.isCurrent)
                  return
                }
                void selection.refresh?.()
              }}
              ariaLabel={t("editMessage.loadLatest", "Load latest messages")}>
              {t("editMessage.loadLatest", "Load latest messages")}
            </Button>
          )}
        <div className="flex gap-2">
          <Button
            variant="primary"
            htmlType="submit"
            disabled={pending || Boolean(submitDisabledReason)}
            title={submitDisabledReason || undefined}
            ariaLabel={props.isBot ? t("save") : t("saveAndSubmit")}>
            {props.isBot ? t("save") : t("saveAndSubmit")}
          </Button>
          <Button variant="outline" onClick={close} ariaLabel={t("cancel")}>
            {t("cancel")}
          </Button>
        </div>
      </div>
    </form>
  )
}
