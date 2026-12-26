import React from "react"
import { useTranslation } from "react-i18next"
import type { GeneratedArtifact } from "@/types/workspace"
import { downloadBlob } from "@/utils/download-blob"
import { buildSectionReviewPatch, getSectionReviewEntry, renderSectionReviewExport, sectionCorrectionSuggestions, type SectionReviewDraft, type SectionReviewTarget } from "@/utils/section-artifact-review"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { getArtifactRunIdentity } from "./output-identity"

export type SaveSectionArtifactReview = (artifact: GeneratedArtifact, patch: Pick<GeneratedArtifact, "reviewStatus" | "reviewMetadata">) => Promise<GeneratedArtifact>

/** The fingerprint is that of the text the correction was typed for. */
type SectionReviewDrafts = Record<string, SectionReviewDraft & { fingerprint: string }>
// Closing the viewer must not lose typed corrections. They stay in memory for this account until they are saved or discarded.
const keptDrafts = new Map<string, SectionReviewDrafts>()
let stopWatchingAccount: (() => void) | undefined
const warnBeforeLeaving = (event: BeforeUnloadEvent) => { event.preventDefault(); event.returnValue = true }
const keepDrafts = (artifactId: string, drafts: SectionReviewDrafts) => {
  if (Object.keys(drafts).length) keptDrafts.set(artifactId, drafts)
  else keptDrafts.delete(artifactId)
  if (keptDrafts.size) {
    window.addEventListener("beforeunload", warnBeforeLeaving)
    stopWatchingAccount ??= watchChatAccountChanges(invalidated => {
      if (!invalidated) return
      keptDrafts.clear()
      window.removeEventListener("beforeunload", warnBeforeLeaving)
    })
  } else window.removeEventListener("beforeunload", warnBeforeLeaving)
}
export const discardSectionReviewDrafts = (artifactId: string) => keepDrafts(artifactId, {})

/** Editorial corrections remain separate from the original generated artifact. */
export const SectionArtifactReviewPanel: React.FC<{
  artifact: GeneratedArtifact
  target: SectionReviewTarget
  onSave?: SaveSectionArtifactReview
  onSaved: (artifact: GeneratedArtifact) => void
}> = ({ artifact, target, onSave, onSaved }) => {
  const { t } = useTranslation("playground")
  const fieldId = React.useId()
  const correctionField = React.useRef<HTMLTextAreaElement>(null)
  const suggestions = React.useMemo(() => onSave && !getArtifactRunIdentity(artifact).imported
    ? sectionCorrectionSuggestions(artifact, target) : [], [artifact, target, onSave])
  const [drafts, setDrafts] = React.useState<SectionReviewDrafts>(() => keptDrafts.get(artifact.id) ?? {})
  const [saving, setSaving] = React.useState(false)
  const [error, setError] = React.useState<{ targetId: string; message: string } | null>(null)
  const [savedTarget, setSavedTarget] = React.useState<string | null>(null)
  const entry = getSectionReviewEntry(artifact, target)
  const savedDraft: SectionReviewDraft = { status: artifact.reviewStatus ?? "draft", correction: entry?.correction ?? "", reason: entry?.reason ?? "" }
  const kept = drafts[target.id]
  const draft: SectionReviewDraft = kept ?? savedDraft
  const stale = entry?.stale || Boolean(kept && kept.fingerprint !== target.fingerprint)
  const updateDraft = (next: SectionReviewDraft | null) => {
    const { [target.id]: _previous, ...others } = keptDrafts.get(artifact.id) ?? {}
    const updated = next ? { ...others, [target.id]: { ...next, fingerprint: kept?.fingerprint ?? target.fingerprint } } : others
    keepDrafts(artifact.id, updated)
    setDrafts(updated)
  }
  const change = (patch: Partial<SectionReviewDraft>) => {
    const next = { ...draft, ...patch }
    const same = next.status === savedDraft.status && next.correction === savedDraft.correction && next.reason === savedDraft.reason
    updateDraft(same ? null : next)
    setSavedTarget(null)
  }
  const save = async () => {
    if (!onSave || saving) return
    setSaving(true); setError(null); setSavedTarget(null)
    try {
      const patch = buildSectionReviewPatch(artifact, target, draft)
      const saved = await onSave(artifact, patch)
      onSaved(saved)
      updateDraft(null)
      setSavedTarget(target.id)
    } catch (failure) {
      setError({ targetId: target.id, message: failure instanceof Error ? failure.message : "The review could not be saved. Your draft is retained." })
    } finally { setSaving(false) }
  }
  const fieldClass = "min-h-10 w-full rounded border border-border bg-surface px-3 py-2 text-sm text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary"

  return <section className="space-y-3 rounded border border-border p-3" aria-label={t("studio.sectionReview.heading", "Review and corrections")}>
    <h3 className="font-semibold">{t("studio.sectionReview.heading", "Review and corrections")}</h3>
    <p className="text-xs text-text-muted">{t("studio.sectionReview.scope", "The model draft and exact source evidence stay unchanged. Corrections below are separate reviewer notes for the selected overview or section.")}</p>
    {stale && <p role="status" className="text-warning">{t("studio.sectionReview.stale", "The original target changed. Check this retained correction against the latest draft before saving.")}</p>}
    {entry?.correction && <div className="rounded bg-surface2 p-3 whitespace-pre-wrap text-sm"><strong>{t("studio.sectionReview.savedCorrection", "Saved reviewer correction")}</strong><p>{entry.correction}</p></div>}
    <label htmlFor={`${fieldId}-status`} className="block text-sm font-medium">{t("studio.sectionReview.status", "Review status for this output")}</label>
    <select id={`${fieldId}-status`} value={draft.status} disabled={saving || !onSave} onChange={event => change({ status: event.target.value as SectionReviewDraft["status"] })} className={fieldClass}>
      <option value="draft">{t("studio.sectionReview.draft", "Draft")}</option>
      <option value="reviewing">{t("studio.sectionReview.reviewing", "Reviewing")}</option>
      <option value="needs_revision">{t("studio.sectionReview.needsRevision", "Needs revision")}</option>
      <option value="accepted">{t("studio.sectionReview.accepted", "Accepted by reviewer")}</option>
      <option value="rejected">{t("studio.sectionReview.rejected", "Rejected")}</option>
    </select>
    {suggestions.length > 0 && <details key={target.id} className="text-sm">
      <summary className="min-h-10 cursor-pointer py-2 font-medium text-primary">{t("studio.sectionReview.suggestions", "Suggested quotes for flagged claims")} ({suggestions.length})</summary>
      <p className="text-text-muted">{t("studio.sectionReview.preview", "Check the wording and context first. Inserting a quote adds it to your draft for editing. You decide what to save.")}</p>
      {suggestions.map(({ id, claim, quote }) => {
        const excerpt = `“${quote}” [${id}]`
        const next = draft.correction ? `${draft.correction}\n\n${excerpt}` : excerpt
        const tooLong = next.length > 20000
        return <div key={id} className="space-y-2 border-b border-border py-3">
          <p className="font-medium">{claim}</p>
          <blockquote className="max-h-52 overflow-auto whitespace-pre-wrap break-words rounded bg-surface2 p-3" tabIndex={0}>{quote}</blockquote>
          <button type="button" className="min-h-10 text-primary underline disabled:text-text-muted"
            disabled={saving || tooLong || draft.correction.includes(excerpt)}
            onClick={() => { change({ correction: next }); correctionField.current?.focus() }}>
            {t("studio.sectionReview.insert", "Insert quote")} [{id}]
          </button>
          {tooLong && <p>{t("studio.sectionReview.tooLong", "This quote would exceed the correction limit. Copy the relevant lines instead.")}</p>}
        </div>
      })}
    </details>}
    <label htmlFor={`${fieldId}-correction`} className="block text-sm font-medium">{t("studio.sectionReview.correction", "Correction for this section")}</label>
    <textarea ref={correctionField} id={`${fieldId}-correction`} value={draft.correction} rows={5} maxLength={20000} disabled={saving || !onSave} onChange={event => change({ correction: event.target.value })} className={fieldClass} />
    <p className="text-xs text-text-muted">{t("studio.sectionReview.citations", "Keep supporting evidence IDs, such as [E1.1.1], when correcting a claim. This form checks IDs, not whether the claim is supported.")}</p>
    <label htmlFor={`${fieldId}-reason`} className="block text-sm font-medium">{t("studio.sectionReview.reason", "Reason or review note")}</label>
    <textarea id={`${fieldId}-reason`} value={draft.reason} rows={2} maxLength={4000} disabled={saving || !onSave} onChange={event => change({ reason: event.target.value })} className={fieldClass} />
    {error?.targetId === target.id && <p role="alert" className="text-sm text-error">{error.message}</p>}
    {savedTarget === target.id && <p role="status" className="text-sm">{t("studio.sectionReview.saved", "Review saved. The original draft is retained.")}</p>}
    <div className="flex flex-wrap items-center gap-3">
      <button type="button" disabled={saving || !onSave} onClick={() => void save()} className="min-h-10 rounded border border-primary px-3 py-2 text-sm text-primary disabled:opacity-50">{saving ? t("studio.sectionReview.saving", "Saving review…") : t("studio.sectionReview.save", "Save review")}</button>
      {kept && <>
        <span className="text-sm text-text-muted">{t("studio.sectionReview.unsaved", "Unsaved changes")}</span>
        <button type="button" disabled={saving} onClick={() => { updateDraft(null); correctionField.current?.focus() }} className="min-h-10 text-sm text-primary underline disabled:text-text-muted">{t("studio.sectionReview.discard", "Discard changes")}</button>
      </>}
      <button type="button" onClick={() => downloadBlob(new Blob([renderSectionReviewExport(artifact)], { type: "text/markdown;charset=utf-8" }), `${artifact.title}-review.md`)} className="min-h-10 text-sm text-primary underline">{t("studio.sectionReview.download", "Download draft with saved review")}</button>
    </div>
  </section>
}
