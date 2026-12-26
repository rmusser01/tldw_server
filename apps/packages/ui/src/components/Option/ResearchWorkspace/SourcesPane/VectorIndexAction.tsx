import React from "react"
import { Button, Modal } from "antd"
import { useTranslation } from "react-i18next"
import {
  vectorIndexCommandSchema,
  type VectorIndexCommand,
  type WorkspaceSource,
  type WorkspaceVectorIndex
} from "@/types/workspace"

interface Props {
  source: WorkspaceSource
  scopeKey?: string
  /** Absent when no verified owner may act; only the read-only line is shown then. */
  onSubmit?: (command: VectorIndexCommand) => Promise<void>
  onCancel?: () => Promise<void>
}

const reasons: Record<string, string> = {
  vector_permission_denied: "You don't have permission to index this source.",
  vector_worker_unavailable: "No indexing worker is available. Try again later.",
  vector_queue_paused: "The indexing queue is paused. Try again when it resumes.",
  vector_route_unavailable:
    "The embedding provider or destination is unavailable. Check the server configuration.",
  vector_storage_unavailable:
    "Vector storage is unavailable. Check the index again when storage is restored.",
  vector_limit: "This source exceeds the indexing limit.",
  vector_chunk_too_long:
    "Part of this source is too long for the embedding model. Ask your server administrator about a model that accepts longer text, or add the source again with smaller chunks.",
  vector_source_unavailable:
    "Check that this source is available and its text has been extracted and split into chunks.",
  vector_refresh_required:
    "The source or indexing settings changed. Review the latest details before submitting.",
  vector_status_unavailable:
    "Index status could not be read. Refresh the workspace to check again.",
  vector_repair_required:
    "The saved index is missing or damaged. Rebuild it to use vector search again.",
  vector_busy: "Another indexing request is active. Wait for it to finish.",
  vector_proof_uncertain: "The index could not be verified. Check it again before rebuilding.",
  jobs_unavailable: "Job status is unavailable. Check again later.",
  workspace_indexing_disabled: "Workspace vector indexing is disabled on this server.",
  vector_index_failed: "Indexing failed. The index may be incomplete.",
  vector_index_cancelled: "Indexing was cancelled.",
  vector_dispatch_uncertain:
    "The provider may already have charged for this request. Retrying may incur another charge."
}

const knownReason = (code: unknown): code is string =>
  typeof code === "string" && Object.prototype.hasOwnProperty.call(reasons, code)

// Tags such as model:latest are fine; this only keeps endpoints and credentials off the page.
const routeLabel = (value: string | null | undefined) =>
  typeof value === "string" &&
  /^[a-zA-Z0-9][a-zA-Z0-9._ /:@-]{0,127}$/.test(value) &&
  !/\/\/|(^|[^a-z0-9])(sk-|bearer )|:[^@]*@/i.test(value)

function commandFor(index: WorkspaceVectorIndex): VectorIndexCommand | null {
  const { action, offer_revision, predecessor_uuid, generation } = index
  if (
    !action ||
    index.reason === "vector_permission_denied" ||
    ["queued", "processing", "verifying"].includes(index.activity)
  )
    return null
  if (
    action !== "recheck" &&
    (!routeLabel(index.provider) ||
      !routeLabel(index.model) ||
      (index.destination !== "local" && index.destination !== "remote"))
  )
    return null
  const result = vectorIndexCommandSchema.safeParse({
    action,
    offer_revision,
    ...((action === "retry" || action === "rebuild") && { predecessor_uuid }),
    ...((action === "recheck" || action === "rebuild") && { generation })
  })
  return result.success ? result.data : null
}

// Ant Design passes aria attributes to the portal wrapper, not the dialog panel.
function describeDialog(node: HTMLDivElement | null) {
  node?.closest('[role="dialog"]')?.setAttribute("aria-describedby", node.id)
}

function LastVerified({ at }: { at: string | null | undefined }) {
  const { t } = useTranslation("playground")
  if (!at || !Number.isFinite(Date.parse(at))) return null
  return (
    <div>
      {t("sources.verifiedAt", "Last verified")}:{" "}
      <time dateTime={at}>{new Date(at).toLocaleString()}</time>
    </div>
  )
}

export default function VectorIndexAction({ source, scopeKey, onSubmit, onCancel }: Props) {
  const index = source.statusDetails?.vectorIndex
  if (!index) return null
  if (!scopeKey || !onSubmit) return <LastVerified at={index.verified_at} />
  return (
    <SourceAction
      key={JSON.stringify([scopeKey, source.id, source.mediaId])}
      index={index}
      source={source}
      onSubmit={onSubmit}
      onCancel={onCancel}
    />
  )
}

function SourceAction({
  source,
  index,
  onSubmit,
  onCancel
}: Omit<Props, "scopeKey" | "onSubmit"> & {
  index: WorkspaceVectorIndex
  onSubmit: NonNullable<Props["onSubmit"]>
}) {
  const { t } = useTranslation("playground")
  const command = commandFor(index)
  const { provider, model, destination, activity, reason, verified_at } = index
  // Bind consent to the exact wire body and the disclosure, not a polled object reference.
  const offer = JSON.stringify([command, source.title, provider, model, destination, reason])
  const [review, setReview] = React.useState<string | null>(null)
  const [pending, setPending] = React.useState(false)
  const [notice, setNotice] = React.useState<{ offer: string; text: string; blocked?: boolean }>()
  const latestOffer = React.useRef(offer)
  const submitting = React.useRef(false)
  const trigger = React.useRef<HTMLButtonElement>(null)
  const cancel = React.useRef<HTMLButtonElement>(null)
  const status = React.useRef<HTMLDivElement>(null)
  const descriptionId = React.useId()
  const freeId = React.useId()
  const reviewing = review === offer
  const wasReviewing = React.useRef(false)
  const feedback = notice?.offer === offer ? notice : undefined
  const checking = command?.action === "recheck"
  const reasonText = (code: string) => t(`sources.vectorAction.reasons.${code}`, reasons[code])
  const changedText = t(
    "sources.vectorAction.changed",
    "Indexing details changed. Review the current status before continuing."
  )
  const reloadText = t(
    "sources.vectorAction.reload",
    "Could not refresh the index status. Reload the workspace before trying again."
  )

  React.useLayoutEffect(() => {
    latestOffer.current = offer
    if (wasReviewing.current && !reviewing) {
      const button = trigger.current
      if (button && !button.disabled) button.focus()
      else status.current?.focus()
    }
    wasReviewing.current = reviewing
    if (review !== null && review !== offer) {
      setReview(null)
      setNotice({ offer, text: changedText })
    }
  }, [offer, review, reviewing, changedText])

  // The status usually moves while a request is open, so a result belongs to the offer shown when
  // it settles. Advice about the submitted offer must neither invite nor block a different one.
  const settle = (text: string, about: "result" | "offer" = "result", blocked = false) => {
    const changed = latestOffer.current !== offer
    setNotice({
      offer: latestOffer.current,
      text: changed && about === "offer" ? changedText : text,
      blocked: blocked && !changed
    })
  }

  const submit = async () => {
    if (!command || submitting.current || feedback?.blocked || (!checking && !reviewing)) return
    submitting.current = true
    setPending(true)
    setReview(null)
    try {
      await onSubmit(command)
      settle(
        checking
          ? t("sources.vectorAction.checked", "Index check complete.")
          : t("sources.vectorAction.confirmed", "Indexing request confirmed.")
      )
    } catch (error) {
      // The caller refreshes before rejecting. Never replay if that read failed.
      const failure = error as {
        status?: number
        details?: { detail?: { code?: string } }
        detail?: { code?: string }
      } | null
      const code = failure?.details?.detail?.code ?? failure?.detail?.code
      const httpStatus = failure?.status ?? 0
      if (error instanceof Error && error.message === "refresh_failed") {
        settle(reloadText, "offer", true)
      } else if (knownReason(code)) {
        settle(reasonText(code), code === "vector_refresh_required" ? "offer" : "result")
      } else if (httpStatus === 429) {
        settle(t("sources.vectorAction.limited", "Too many requests. Wait before trying again."))
      } else if (httpStatus === 401) {
        settle(
          t(
            "sources.vectorAction.signIn",
            "Sign in again to continue. This request was not sent for indexing."
          )
        )
      } else if (httpStatus >= 400 && httpStatus < 500 && ![408, 409].includes(httpStatus)) {
        settle(
          t(
            "sources.vectorAction.refused",
            "The server refused this request, so it was not sent for indexing. Reload the workspace and review the status."
          ),
          "offer"
        )
      } else {
        // The server replays an identical command, so a repeat recovers the first run's status.
        settle(
          t(
            "sources.vectorAction.uncertain",
            "The result is uncertain. You can send the same request again to recover its status. If the server already accepted it, sending it again does not start a second paid run."
          ),
          "offer"
        )
      }
    } finally {
      submitting.current = false
      setPending(false)
    }
  }

  const job = source.statusDetails?.job
  const cancellable =
    onCancel &&
    (activity === "queued" || activity === "processing") &&
    job?.jobType === "workspace_source_reindex" &&
    job.id != null

  const stop = async () => {
    if (!onCancel || submitting.current) return
    submitting.current = true
    setPending(true)
    setNotice(undefined)
    status.current?.focus()
    try {
      await onCancel()
    } catch (error) {
      const blocked = error instanceof Error && error.message === "refresh_failed"
      if (blocked) settle(reloadText, "offer", true)
      else
        settle(
          t(
            "sources.vectorAction.stopFailed",
            "Could not cancel indexing. Check its current status before trying again."
          )
        )
    } finally {
      submitting.current = false
      setPending(false)
    }
  }

  const label =
    command &&
    t(
      `sources.vectorAction.${command.action}`,
      {
        initial: "Index for vector search",
        retry: "Retry",
        rebuild: "Rebuild",
        recheck: "Check index"
      }[command.action]
    )
  const delayed =
    reason === "vector_worker_unavailable" && (activity === "queued" || activity === "processing")
  const explanation = delayed
    ? t("sources.vectorAction.delayed", "Indexing is delayed until a worker is available.")
    : knownReason(reason)
      ? reasonText(reason)
      : index.action && !command
        ? t(
            "sources.vectorAction.unavailable",
            "Indexing details are incomplete. Refresh the workspace before trying again."
          )
        : index.availability === "not_configured"
          ? t("sources.vectorAction.setup", "Vector search needs to be configured on this server.")
          : index.availability === "unsupported"
            ? t(
                "sources.vectorAction.unsupported",
                "This source is not supported for vector indexing."
              )
            : null

  return (
    <div className="min-w-0 space-y-1 text-xs [overflow-wrap:anywhere]">
      <LastVerified at={verified_at} />
      <div role="status" aria-live="polite" aria-atomic="true" tabIndex={-1} ref={status}>
        <span className="sr-only">
          {t("sources.vectorSearch", "Vector search")}: {t(`sources.vector.${index.availability}`)}
          {activity !== "idle" && <> · {t(`sources.activity.${activity}`)}</>}
        </span>
        {explanation && <div>{explanation}</div>}
        {!index.action &&
          reason === "vector_dispatch_uncertain" &&
          index.blocked_reason !== reason &&
          knownReason(index.blocked_reason) && <div>{reasonText(index.blocked_reason)}</div>}
        {source.readiness?.fts_ready && activity !== "idle" && (
          <div>{t("sources.vectorAction.available", "Text search is still available.")}</div>
        )}
        {pending
          ? t("sources.vectorAction.pending", "Waiting for the server to confirm the request…")
          : feedback?.text !== explanation && feedback?.text}
      </div>
      {cancellable && !feedback?.blocked && (
        <Button size="small" disabled={pending} aria-busy={pending} onClick={() => void stop()}>
          {t("sources.vectorAction.stop", "Cancel indexing")}
        </Button>
      )}
      {command && !feedback?.blocked && (
        <>
          {checking && (
            <div id={freeId}>
              {t(
                "sources.vectorAction.free",
                "No provider call. Checking the existing index is free."
              )}
            </div>
          )}
          <Button
            ref={trigger}
            size="small"
            disabled={pending}
            aria-busy={pending}
            aria-describedby={checking ? freeId : undefined}
            onClick={() => (checking ? void submit() : setReview(offer))}
          >
            {label}
          </Button>
        </>
      )}
      {reviewing && command && !checking && (
        <Modal
          open
          title={t("sources.vectorAction.title", {
            defaultValue: "{{action}}: {{title}}",
            action: label,
            title: source.title
          })}
          focusable={{ focusTriggerAfterClose: false }}
          afterOpenChange={(open) => {
            if (open) cancel.current?.focus()
          }}
          closable={false}
          onCancel={() => setReview(null)}
          footer={[
            <Button key="cancel" ref={cancel} onClick={() => setReview(null)}>
              {t("sources.vectorAction.cancel", "Cancel")}
            </Button>,
            <Button key="submit" type="primary" onClick={() => void submit()} disabled={pending}>
              {label}
            </Button>
          ]}
        >
          <div
            id={descriptionId}
            ref={describeDialog}
            className="space-y-2 [overflow-wrap:anywhere]"
          >
            <div>
              <div>
                {t("sources.vectorAction.provider", "Provider")}: {provider}
              </div>
              <div>
                {t("sources.vectorAction.model", "Model")}: {model}
              </div>
              <div>
                {t("sources.vectorAction.destination", "Destination")}:{" "}
                {destination === "local"
                  ? t("sources.vectorAction.local", "Local")
                  : t("sources.vectorAction.remote", "Remote")}
              </div>
            </div>
            <p>
              {t("sources.vectorAction.consent", {
                defaultValue: "This sends this source's text to {{provider}}. Charges may apply.",
                provider
              })}
            </p>
            <p>
              {t(
                "sources.vectorAction.references",
                "This index is shared: it also affects your other workspaces that use the same content."
              )}
            </p>
            {reason === "vector_dispatch_uncertain" && <p>{reasonText(reason)}</p>}
          </div>
        </Modal>
      )}
    </div>
  )
}
