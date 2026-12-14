import React from "react"
import { Button, Input, Modal } from "antd"
import type { RewriteTarget } from "@/services/guided-rewrite"

type Props = { target: RewriteTarget; onClose: () => void }
type Draft = Awaited<ReturnType<RewriteTarget["preview"]>>

export function GuidedRewriteDialog({ target, onClose }: Props) {
  const [direction, setDirection] = React.useState("")
  const [draft, setDraft] = React.useState<Draft>()
  const [busy, setBusy] = React.useState<"preview" | "save">()
  const [failure, setFailure] = React.useState<"preview" | "save" | "follow" | "changed">()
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
    if (!target.active()) {
      setFailure("changed")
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
    } catch {
      if (!request.signal.aborted) setFailure(target.active() ? kind : "changed")
    } finally {
      operation.current = null
      if (!request.signal.aborted) setBusy(undefined)
    }
  }
  const locked = failure === "follow" || failure === "changed"
  const retry = failure === "save"
  const saving = busy === "save"
  const inputId = React.useId()
  return (
    <Modal
      open
      centered
      width={draft ? 820 : 520}
      title="Guided rewrite"
      onCancel={cancel}
      closable={!saving}
      keyboard={!saving}
      maskClosable={!saving}
      footer={null}
    >
      <div className="space-y-4">
        <p className="text-sm text-text-muted">
          {target.model.model ? (
            <>
              Only this {target.parent === null ? "greeting" : "reply"} and your direction go to{" "}
              <strong>
                {target.model.model} ({target.model.provider})
              </strong>
              . Later turns stay with the original.
            </>
          ) : (
            "Choose a chat model before requesting a rewrite."
          )}
        </p>
        <div className={draft ? "grid gap-3 sm:grid-cols-2" : "grid"}>
          {[
            { title: "Original", text: target.original },
            ...(draft ? [{ title: "Alternative", text: draft.content }] : [])
          ].map(({ title, text }) => (
            <section
              key={title}
              className="min-w-0 rounded-lg border border-border bg-surface2 p-3"
            >
              <h3 className="mb-2 text-xs font-semibold text-text-muted">{title}</h3>
              <p
                ref={title === "Alternative" ? alternative : undefined}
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
            Direction
          </label>
          <Input.TextArea
            id={inputId}
            rows={3}
            maxLength={1000}
            disabled={Boolean(busy) || locked || retry}
            value={direction}
            placeholder="Keep the warning, but make the captain sound reluctant."
            onChange={(event) => {
              setDirection(event.target.value)
              setDraft(undefined)
              setFailure(undefined)
            }}
          />
        </div>
        {busy && (
          <p role="status" ref={feedback} tabIndex={-1}>
            {saving ? "Saving alternative…" : "Preparing preview…"}
          </p>
        )}
        {failure && (
          <p role="alert" ref={feedback} tabIndex={-1}>
            {
              {
                preview:
                  "Could not get a complete, different version. Your original is unchanged. Try another direction.",
                save: "Could not confirm the save. Retry to check the same alternative, or reopen the chat before starting another rewrite.",
                follow:
                  "The alternative was saved. Reopen the chat to select it from the response arrows.",
                changed: "The active chat changed. Reopen the message to start a new review."
              }[failure]
            }
          </p>
        )}
        <div className="flex flex-wrap justify-end gap-2">
          <Button disabled={saving} onClick={cancel}>
            {locked ? "Close" : "Cancel"}
          </Button>
          {!locked && !retry && (
            <Button
              type={draft ? "default" : "primary"}
              disabled={Boolean(busy) || !direction.trim() || !target.model.model}
              onClick={() => void run("preview")}
            >
              {draft ? "Try again" : "Preview rewrite"}
            </Button>
          )}
          {draft && !locked && (
            <Button type="primary" disabled={Boolean(busy)} onClick={() => void run("save")}>
              {retry ? "Retry save" : "Save and use alternative"}
            </Button>
          )}
        </div>
      </div>
    </Modal>
  )
}
