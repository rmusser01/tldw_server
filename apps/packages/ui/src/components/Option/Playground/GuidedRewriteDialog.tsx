import React from "react"
import { Button, Input, Modal } from "antd"
import type { TextAreaRef } from "antd/es/input/TextArea"
import { useTranslation } from "react-i18next"
import { saveRefusal, type RewriteTarget } from "@/services/guided-rewrite"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"

type Props = { target: RewriteTarget; onClose: () => void }
type Draft = Awaited<ReturnType<RewriteTarget["preview"]>>

type Failure =
  | "preview"
  | "request"
  | "save"
  | "unsure"
  | "follow"
  | "changed"
  | "sync"
  | "limit"
  | "stale"

export function GuidedRewriteDialog({ target, onClose }: Props) {
  const { t } = useTranslation(["playground", "common"])
  const directionInput = React.useRef<TextAreaRef>(null)
  // Do not wait for the opening animation: until focus moves, Escape goes to the menu behind.
  React.useEffect(() => directionInput.current?.focus(), [])
  // The parent unmounts this dialog, so the modal cannot return focus itself.
  const [opener] = React.useState(() => document.activeElement)
  React.useEffect(
    () => () => {
      if (document.activeElement && document.activeElement !== document.body) return
      const trigger =
        opener instanceof HTMLElement && opener !== document.body && opener.isConnected
          ? opener
          : Array.from(document.querySelectorAll<HTMLElement>('[data-testid="chat-message"]')).at(-1)
      trigger?.focus({ preventScroll: true })
    },
    [opener]
  )
  const [direction, setDirection] = React.useState("")
  const [draft, setDraft] = React.useState<Draft>()
  const [busy, setBusy] = React.useState<"preview" | "save">()
  const [failure, setFailure] = React.useState<Failure>()
  const [requestError, setRequestError] = React.useState<unknown>()
  const alternative = React.useRef<HTMLParagraphElement>(null)
  const feedback = React.useRef<HTMLParagraphElement>(null)
  // Disabling the action button releases keyboard focus. Keep Escape in the dialog.
  React.useLayoutEffect(() => {
    if (busy || failure) feedback.current?.focus()
    else if (draft) alternative.current?.focus()
  }, [busy, draft, failure])
  const operation = React.useRef<AbortController | null>(null)
  React.useEffect(
    () => () => {
      operation.current?.abort()
    },
    []
  )
  const cancel = () => {
    if (busy === "save") return
    operation.current?.abort()
    onClose()
  }
  const run = async (kind: "preview" | "save") => {
    if (operation.current) return
    // After an unanswered save the text may already be stored, whatever happens next.
    const retrying = kind === "save" && failure === "save"
    if (retrying ? !target.stillHere() : !target.active()) {
      setFailure(retrying ? "unsure" : "changed")
      return
    }
    const request = new AbortController()
    operation.current = request
    setBusy(kind)
    setFailure(undefined)
    try {
      if (kind === "preview") {
        const result = await target.preview(direction, request.signal)
        if (!request.signal.aborted) setDraft(result)
      } else if (draft) {
        const opened = await target.accept(draft, request.signal)
        if (!request.signal.aborted) {
          if (opened) onClose()
          else setFailure("follow")
        }
      }
    } catch (error) {
      if (request.signal.aborted) return
      setRequestError(error)
      if (kind === "save") {
        const refusal = saveRefusal(error)
        if (retrying && refusal) setFailure("unsure")
        else if (
          !retrying &&
          error instanceof Error &&
          error.message === "rewrite_target_changed"
        )
          setFailure("changed")
        else setFailure(refusal ?? (target.stillHere() ? "save" : "unsure"))
      } else if (!target.active()) setFailure("changed")
      else
        setFailure(
          error instanceof Error && error.message === "rewrite_incomplete" ? "preview" : "request"
        )
    } finally {
      operation.current = null
      if (!request.signal.aborted) setBusy(undefined)
    }
  }
  const locked = Boolean(failure) && !["preview", "request", "save"].includes(failure!)
  const retry = failure === "save"
  const saving = busy === "save"
  const inputId = React.useId()
  const failureText = (kind: Failure): string => {
    switch (kind) {
      case "preview":
        return t(
          "guidedRewrite.incomplete",
          "Could not get a complete, different version. Your original is unchanged. Try another direction."
        )
      case "request":
        return formatServerRequestErrorToast(
          requestError,
          t(
            "guidedRewrite.requestFailed",
            "The model request failed. Your original is unchanged."
          ),
          t
        )
      case "save": {
        const status = (requestError as { status?: unknown } | null)?.status
        return status === 401 || status === 429
          ? formatServerRequestErrorToast(
              requestError,
              t("guidedRewrite.saveNotAccepted", "Could not confirm the save."),
              t
            )
          : t(
              "guidedRewrite.saveUnconfirmed",
              "Could not confirm the save. Retry to check the same alternative, or reopen the chat before starting another rewrite."
            )
      }
      case "unsure":
        return t(
          "guidedRewrite.saveUnknown",
          "Could not confirm whether the alternative was saved. Copy the text if you want to keep it, then reopen the chat and check the response arrows before trying again."
        )
      case "follow":
        return t(
          "guidedRewrite.savedNotOpened",
          "The alternative was saved. Reopen the chat to select it from the response arrows."
        )
      case "changed":
        return t(
          "guidedRewrite.chatChanged",
          "The active chat changed. Reopen the message to start a new review."
        )
      case "sync":
        return t(
          "guidedRewrite.syncUnsupported",
          "The alternative was not saved. Rewrites are unavailable while Sync is active for your account or its state cannot be checked. Copy the text if you want to keep it."
        )
      case "limit":
        return t(
          "guidedRewrite.saveNotAllowed",
          "The alternative was not saved. This chat has reached its message limit, or your account cannot change it. Copy the text if you want to keep it."
        )
      case "stale":
        return t(
          "guidedRewrite.saveStale",
          "The alternative was not saved. This chat or message has changed. Copy the text if you want to keep it, then reopen the chat."
        )
    }
  }
  return (
    <Modal
      open
      centered
      width={draft ? 820 : 520}
      title={t("actions.guidedRewrite", "Guided rewrite")}
      onCancel={cancel}
      closable={!saving}
      keyboard={!saving}
      maskClosable={false}
      footer={null}
    >
      <div
        className="space-y-4"
        onKeyDown={(event) => {
          // The menu that opened this dialog counts as topmost until it has faded, and would take the Escape.
          if (event.key !== "Escape" || event.nativeEvent.isComposing || event.keyCode === 229) return
          event.stopPropagation()
          cancel()
        }}
      >
        <p className="text-sm text-text-muted">
          {target.model.model ? (
            <>
              {t("guidedRewrite.model", "Model:")}{" "}
              <strong>
                {target.model.model} ({target.model.provider})
              </strong>
              .{" "}
              {target.parent === null
                ? t(
                    "guidedRewrite.greetingScope",
                    "It receives only this greeting and your direction. Later turns stay with the original."
                  )
                : t(
                    "guidedRewrite.replyScope",
                    "It receives only this reply and your direction. Later turns stay with the original."
                  )}
            </>
          ) : (
            t("guidedRewrite.chooseModel", "Choose a chat model before requesting a rewrite.")
          )}
        </p>
        <div className={draft ? "grid gap-3 sm:grid-cols-2" : "grid"}>
          {[
            { key: "original", title: t("guidedRewrite.original", "Original"), text: target.original },
            ...(draft
              ? [
                  {
                    key: "alternative",
                    title: t("guidedRewrite.alternative", "Alternative"),
                    text: draft.content
                  }
                ]
              : [])
          ].map(({ key, title, text }) => (
            <section
              key={key}
              className="min-w-0 rounded-lg border border-border bg-surface2 p-3"
            >
              <h3 className="mb-2 text-xs font-semibold text-text-muted">{title}</h3>
              <p
                ref={key === "alternative" ? alternative : undefined}
                tabIndex={0}
                className="max-h-[32vh] overflow-y-auto whitespace-pre-wrap break-words text-sm"
              >
                {text}
              </p>
            </section>
          ))}
        </div>
        <div className="space-y-1">
          <label htmlFor={inputId} className="font-medium">
            {t("guidedRewrite.direction", "Direction")}
          </label>
          <Input.TextArea
            id={inputId}
            ref={directionInput}
            rows={3}
            maxLength={1000}
            disabled={Boolean(busy) || locked || retry}
            value={direction}
            placeholder={t(
              "guidedRewrite.directionExample",
              "Keep the warning, but make the captain sound reluctant."
            )}
            onChange={(event) => {
              setDirection(event.target.value)
              setDraft(undefined)
              setFailure(undefined)
            }}
          />
        </div>
        {busy && (
          <p role="status" ref={feedback} tabIndex={-1}>
            {saving
              ? t("guidedRewrite.saving", "Saving alternative…")
              : t("guidedRewrite.previewing", "Preparing preview…")}
          </p>
        )}
        {failure && (
          <p role="alert" ref={feedback} tabIndex={-1}>
            {failureText(failure)}
          </p>
        )}
        {draft && !locked && (
          <p className="text-sm text-text-muted">
            {t(
              "guidedRewrite.continueNotice",
              "After you save, this chat continues from the alternative. The original stays available from the response arrows. To continue the original instead, open its latest character reply and choose New Branch."
            )}
          </p>
        )}
        <div className="flex flex-wrap justify-end gap-2">
          <Button disabled={saving} onClick={cancel}>
            {locked ? t("common:close", "Close") : t("common:cancel", "Cancel")}
          </Button>
          {!locked && !retry && (
            <Button
              type={draft ? "default" : "primary"}
              disabled={Boolean(busy) || !direction.trim() || !target.model.model}
              onClick={() => void run("preview")}
            >
              {draft
                ? t("guidedRewrite.tryAgain", "Try again")
                : t("guidedRewrite.preview", "Preview rewrite")}
            </Button>
          )}
          {draft && !locked && (
            <Button type="primary" disabled={Boolean(busy)} onClick={() => void run("save")}>
              {retry
                ? t("guidedRewrite.retrySave", "Retry save")
                : t("guidedRewrite.save", "Save and use alternative")}
            </Button>
          )}
        </div>
      </div>
    </Modal>
  )
}
