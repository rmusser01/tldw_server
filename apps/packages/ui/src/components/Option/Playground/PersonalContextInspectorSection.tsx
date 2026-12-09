import React from "react"
import { useTranslation } from "react-i18next"
import { Check, Edit3, FileText, ShieldCheck, X } from "lucide-react"
import type {
  PersonalContextProposalItem,
  PersonalContextSnapshotResponse,
  WorkspaceInstructionsResponse
} from "@/services/tldw/domains/personal-context"

export interface PersonalContextInspectorSectionProps {
  snapshot: PersonalContextSnapshotResponse | null
  proposals: PersonalContextProposalItem[]
  workspaceInstructions?: WorkspaceInstructionsResponse | null
  loading?: boolean
  error?: string | null
  onToggleRuntime?: (enabled: boolean) => Promise<void> | void
  onReviewProposal?: (
    proposalId: string,
    action: "accept" | "reject",
    editedPayload?: Record<string, unknown>
  ) => Promise<void> | void
}

const extractPrimaryEditableField = (
  payload: Record<string, unknown> | undefined
): { key: string; value: string } | null => {
  if (!payload || typeof payload !== "object") return null
  for (const candidateKey of ["value", "summary", "text", "description", "title"]) {
    const val = payload[candidateKey]
    if (typeof val === "string") {
      return { key: candidateKey, value: val }
    }
  }
  return null
}

const summarizePayload = (payload: Record<string, unknown> | undefined): string => {
  if (!payload || typeof payload !== "object") return ""
  const editable = extractPrimaryEditableField(payload)
  const subject =
    typeof payload.subject === "string" && payload.subject.trim().length > 0
      ? payload.subject.trim()
      : null
  if (subject && editable) {
    return `${subject}: ${editable.value}`
  }
  if (editable) return editable.value
  try {
    return JSON.stringify(payload)
  } catch {
    return ""
  }
}

export const PersonalContextInspectorSection: React.FC<
  PersonalContextInspectorSectionProps
> = ({
  snapshot,
  proposals,
  workspaceInstructions = null,
  loading = false,
  error = null,
  onToggleRuntime,
  onReviewProposal
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [editingProposalId, setEditingProposalId] = React.useState<string | null>(
    null
  )
  const [draftValues, setDraftValues] = React.useState<Record<string, string>>({})
  const [busyProposalId, setBusyProposalId] = React.useState<string | null>(null)
  const [togglingRuntime, setTogglingRuntime] = React.useState(false)

  const handleToggleRuntime = async () => {
    if (!onToggleRuntime || !snapshot || togglingRuntime) return
    setTogglingRuntime(true)
    try {
      await onToggleRuntime(!snapshot.runtime_enabled)
    } finally {
      setTogglingRuntime(false)
    }
  }

  const startEditing = (proposal: PersonalContextProposalItem) => {
    const field = extractPrimaryEditableField(proposal.proposed_record?.payload)
    setEditingProposalId(proposal.proposal_id)
    setDraftValues((prev) => ({
      ...prev,
      [proposal.proposal_id]: field?.value ?? ""
    }))
  }

  const handleReview = async (
    proposal: PersonalContextProposalItem,
    action: "accept" | "reject"
  ) => {
    if (!onReviewProposal || busyProposalId) return
    setBusyProposalId(proposal.proposal_id)
    try {
      let editedPayload: Record<string, unknown> | undefined
      if (action === "accept" && editingProposalId === proposal.proposal_id) {
        const basePayload = proposal.proposed_record?.payload
        const field = extractPrimaryEditableField(basePayload)
        if (basePayload && field) {
          editedPayload = {
            ...basePayload,
            [field.key]: draftValues[proposal.proposal_id] ?? field.value
          }
        }
      }
      await onReviewProposal(proposal.proposal_id, action, editedPayload)
      if (editingProposalId === proposal.proposal_id) {
        setEditingProposalId(null)
      }
    } finally {
      setBusyProposalId(null)
    }
  }

  const excluded = snapshot?.excluded_counts
  const excludedParts: string[] = []
  if (excluded) {
    if (excluded.user_only > 0) {
      excludedParts.push(`${excluded.user_only} user-only`)
    }
    if (excluded.expired > 0) {
      excludedParts.push(`${excluded.expired} expired`)
    }
    if (excluded.other_scope > 0) {
      excludedParts.push(`${excluded.other_scope} other scope`)
    }
    if (excluded.inactive_or_deleted > 0) {
      excludedParts.push(`${excluded.inactive_or_deleted} inactive`)
    }
  }

  const instructionsItems = workspaceInstructions?.items ?? []

  return (
    <div className="space-y-3">
      <section
        data-testid="inspector-personal-context"
        aria-label={t(
          "playground:inspector.personalContextTitle",
          "Personal Context"
        )}
        className="rounded-lg border border-border bg-surface2/40 p-3"
      >
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-text">
            <ShieldCheck className="h-3.5 w-3.5 text-text-muted" aria-hidden="true" />
            {t("playground:inspector.personalContextTitle", "Personal Context")}
          </span>
          {snapshot && onToggleRuntime ? (
            <button
              type="button"
              data-testid="personal-context-runtime-toggle"
              aria-pressed={snapshot.runtime_enabled}
              disabled={togglingRuntime}
              onClick={() => void handleToggleRuntime()}
              className={`inline-flex min-h-7 items-center rounded-full border px-2 py-0.5 text-[10px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50 ${
                snapshot.runtime_enabled
                  ? "border-primary/40 bg-primary/10 text-primaryStrong"
                  : "border-border bg-surface text-text-muted"
              }`}
            >
              {snapshot.runtime_enabled
                ? t("playground:inspector.runtimeOn", "Runtime on")
                : t("playground:inspector.runtimeOff", "Runtime off")}
            </button>
          ) : null}
        </div>

        {loading && !snapshot ? (
          <p className="mt-2 text-xs text-text-muted">
            {t("common:loading.title", "Loading…")}
          </p>
        ) : null}

        {error ? (
          <p className="mt-2 text-xs text-danger" role="alert">
            {error}
          </p>
        ) : null}

        {snapshot ? (
          <div className="mt-2 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] text-text-muted">
              <span>
                {snapshot.items.length}{" "}
                {t("playground:inspector.agentVisibleRecords", "agent-visible")}
              </span>
              {snapshot.snapshot_version ? (
                <span className="font-mono text-[10px]">
                  {snapshot.snapshot_version.slice(0, 14)}
                </span>
              ) : null}
            </div>

            {excludedParts.length > 0 ? (
              <p
                data-testid="personal-context-excluded-summary"
                className="text-[11px] text-text-muted"
              >
                {t("playground:inspector.excludedPrefix", "Excluded:")}{" "}
                {excludedParts.join(" · ")}
              </p>
            ) : null}

            {snapshot.items.length > 0 ? (
              <ul className="space-y-1.5">
                {snapshot.items.map((item) => (
                  <li
                    key={item.record_id}
                    className="rounded-md border border-border/70 bg-surface px-2.5 py-1.5 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-text capitalize">
                        {item.kind}
                      </span>
                      <span className="font-mono text-[10px] text-text-muted">
                        {item.scope_id}
                      </span>
                    </div>
                    <p className="mt-0.5 break-words text-[11px] text-text-muted">
                      {summarizePayload(item.payload)}
                    </p>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-[11px] text-text-muted">
                {snapshot.runtime_enabled
                  ? t(
                      "playground:inspector.noPersonalContextRecords",
                      "No agent-visible records for this scope."
                    )
                  : t(
                      "playground:inspector.personalContextDisabled",
                      "Runtime personal context is paused for chats."
                    )}
              </p>
            )}
          </div>
        ) : !loading && !error ? (
          <p className="mt-2 text-[11px] text-text-muted">
            {t(
              "playground:inspector.personalContextUnavailable",
              "Personal Context is not initialized on this server."
            )}
          </p>
        ) : null}

        {proposals.length > 0 ? (
          <div className="mt-3 space-y-2 border-t border-border/70 pt-2.5">
            <div className="flex items-center justify-between text-[11px] font-medium text-text">
              <span>
                {t(
                  "playground:inspector.pendingProposals",
                  "Pending proposals"
                )}
              </span>
              <span className="rounded-full border border-border bg-surface px-1.5 py-0.5 text-[10px] text-text-muted tabular-nums">
                {proposals.length}
              </span>
            </div>
            <ul className="space-y-2">
              {proposals.map((proposal) => {
                const isEditing = editingProposalId === proposal.proposal_id
                const isBusy = busyProposalId === proposal.proposal_id
                const editable = extractPrimaryEditableField(
                  proposal.proposed_record?.payload
                )
                return (
                  <li
                    key={proposal.proposal_id}
                    data-testid={`personal-context-proposal-${proposal.proposal_id}`}
                    className="rounded-md border border-border bg-surface p-2 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-text capitalize">
                        {proposal.operation} ·{" "}
                        {proposal.proposed_record?.kind ?? "record"}
                      </span>
                    </div>
                    {proposal.rationale ? (
                      <p className="mt-1 text-[11px] text-text-muted">
                        {proposal.rationale}
                      </p>
                    ) : null}
                    {isEditing && editable ? (
                      <div className="mt-1.5">
                        <input
                          type="text"
                          data-testid={`proposal-edit-input-${proposal.proposal_id}`}
                          value={draftValues[proposal.proposal_id] ?? editable.value}
                          onChange={(event) =>
                            setDraftValues((prev) => ({
                              ...prev,
                              [proposal.proposal_id]: event.target.value
                            }))
                          }
                          aria-label={t(
                            "playground:inspector.editProposalValue",
                            "Edit proposed value"
                          )}
                          className="w-full rounded border border-border bg-surface2 px-2 py-1 text-xs text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                        />
                      </div>
                    ) : (
                      <p className="mt-1 break-words text-[11px] text-text">
                        {summarizePayload(proposal.proposed_record?.payload)}
                      </p>
                    )}
                    <div className="mt-2 flex flex-wrap items-center justify-end gap-1.5">
                      {editable && !isEditing ? (
                        <button
                          type="button"
                          data-testid={`proposal-edit-${proposal.proposal_id}`}
                          disabled={isBusy}
                          onClick={() => startEditing(proposal)}
                          className="inline-flex min-h-7 items-center gap-1 rounded border border-border bg-surface2 px-2 py-0.5 text-[11px] font-medium text-text hover:bg-surface disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                        >
                          <Edit3 className="h-3 w-3" aria-hidden="true" />
                          {t("common:edit", "Edit")}
                        </button>
                      ) : null}
                      <button
                        type="button"
                        data-testid={`proposal-reject-${proposal.proposal_id}`}
                        disabled={isBusy}
                        onClick={() => void handleReview(proposal, "reject")}
                        className="inline-flex min-h-7 items-center gap-1 rounded border border-border bg-surface px-2 py-0.5 text-[11px] font-medium text-text-muted hover:bg-surface2 hover:text-text disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      >
                        <X className="h-3 w-3" aria-hidden="true" />
                        {t("common:reject", "Reject")}
                      </button>
                      <button
                        type="button"
                        data-testid={`proposal-accept-${proposal.proposal_id}`}
                        disabled={isBusy}
                        onClick={() => void handleReview(proposal, "accept")}
                        className="inline-flex min-h-7 items-center gap-1 rounded bg-primary px-2 py-0.5 text-[11px] font-medium text-primary-foreground hover:bg-primaryStrong disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      >
                        <Check className="h-3 w-3" aria-hidden="true" />
                        {isEditing
                          ? t("playground:inspector.saveAndAccept", "Save & accept")
                          : t("common:accept", "Accept")}
                      </button>
                    </div>
                  </li>
                )
              })}
            </ul>
          </div>
        ) : null}
      </section>

      {workspaceInstructions && instructionsItems.length > 0 ? (
        <section
          data-testid="inspector-project-instructions"
          aria-label={t(
            "playground:inspector.projectInstructionsTitle",
            "Project instructions"
          )}
          className="rounded-lg border border-border bg-surface2/40 p-3"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-text">
              <FileText className="h-3.5 w-3.5 text-text-muted" aria-hidden="true" />
              {t(
                "playground:inspector.projectInstructionsTitle",
                "Project instructions"
              )}
            </span>
            <span className="rounded-full border border-border bg-surface px-2 py-0.5 text-[10px] font-medium text-text-muted">
              {t("playground:inspector.readOnlyBadge", "Read-only")}
            </span>
          </div>
          <ul className="mt-2 space-y-1.5">
            {instructionsItems.map((doc) => (
              <li
                key={doc.relative_path}
                className="rounded-md border border-border/70 bg-surface px-2.5 py-2 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-text">{doc.filename}</span>
                  <span className="font-mono text-[10px] text-text-muted">
                    {doc.sha256.slice(0, 8)}
                  </span>
                </div>
                <p className="mt-1 line-clamp-3 whitespace-pre-wrap break-words text-[11px] text-text-muted">
                  {doc.excerpt}
                </p>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  )
}
