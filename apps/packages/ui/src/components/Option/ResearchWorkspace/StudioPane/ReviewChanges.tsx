import React, { useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import {
  checkChange, revisedDraft, sameChange,
  type CheckedChange, type ReviewScope, type ReviewSnapshot
} from "./review-change"

type Props = ReviewScope & ReviewSnapshot & {
  /** Fresh, owner-authorized read of this comparison and its native report. Never a save. */
  recheck: (signal: AbortSignal) => Promise<ReviewSnapshot | null>
}

const secondary = "min-h-11 rounded-md border border-border-strong px-4 text-sm font-medium hover:bg-surface2 focus-visible:outline-focus disabled:opacity-60"

function Withdrawn() {
  const { t } = useTranslation("playground")
  return (
    <p role="alert" className="border-l-2 border-warn pl-3 text-sm text-text">
      {t("playground:studio.reviewChanges.stale", "This suggestion is no longer current. Reopen the review and check both sources.")}
    </p>
  )
}

function Sources({ comparison }: { comparison: CheckedChange }) {
  const { t } = useTranslation("playground")
  return (
    <section className="space-y-2 border-t border-border pt-4">
      <h4 className="font-semibold">{t("playground:studio.reviewChanges.evidence", "Supporting passages")}</h4>
      <ol className="divide-y divide-border">
        {comparison.proposal.passages.map((source, index) => (
          <li key={source.sourceId} className="py-3">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <span className="font-mono text-xs text-text-muted">[R{index + 1}]</span>
              <strong className="font-medium">{source.title}</strong>
              <span className="text-xs text-text-muted">{source.locator}</span>
            </div>
            <blockquote className="mt-2 whitespace-pre-wrap border-l-2 border-border-strong pl-3 leading-relaxed">
              {source.snippet}
            </blockquote>
          </li>
        ))}
      </ol>
    </section>
  )
}

/** Studio prototype. No live route, persisted state, Markdown renderer or write callback. */
export function ReviewChanges(props: Props) {
  const checked = checkChange(props, props)
  if (!checked) return <Withdrawn />
  const { scopeKey, workspaceId } = props
  const key = JSON.stringify([scopeKey, workspaceId, checked.proposal.artifactId, checked.proposal.id])
  return <Comparison key={key} scope={{ scopeKey, workspaceId }} current={checked} recheck={props.recheck} />
}

function Comparison({ scope, current, recheck }: {
  scope: ReviewScope
  current: CheckedChange
  recheck: Props["recheck"]
}) {
  const { t } = useTranslation("playground")
  const [initial] = useState(current)
  const [state, setState] = useState<"ready" | "checking" | "stale" | "dismissed">("ready")
  const [draft, setDraft] = useState<string | null>(null)
  const draftHeading = useRef<HTMLHeadingElement>(null)
  const active = useRef<AbortController | null>(null)
  const changed = !sameChange(initial, current)

  useEffect(() => {
    if (draft !== null) draftHeading.current?.focus()
  }, [draft])

  useEffect(() => {
    if (changed) {
      setState("stale")
      setDraft(null)
    }
    return () => active.current?.abort()
  }, [changed])

  if (changed || state === "stale") return <Withdrawn />
  if (state === "dismissed") {
    return <p role="status">{t("playground:studio.reviewChanges.unchanged", "Saved review unchanged.")}</p>
  }

  async function accept() {
    if (active.current || state !== "ready" || draft !== null) return
    const controller = new AbortController()
    active.current = controller
    setState("checking")
    try {
      const latest = await recheck(controller.signal)
      if (controller.signal.aborted) return
      if (!sameChange(initial, checkChange(scope, latest))) {
        setState("stale")
        return
      }
      setDraft(revisedDraft(initial))
      setState("ready")
    } catch {
      if (!controller.signal.aborted) setState("stale")
    } finally {
      active.current = null
    }
  }

  const checking = state === "checking"
  return (
    <section className="max-w-prose space-y-5 break-words text-sm text-text" aria-busy={checking}>
      <h3 className="text-xl font-semibold leading-tight">{initial.title}</h3>
      {draft === null ? (
        <>
          <section>
            <h4 className="mb-1 font-medium text-text-muted">{t("playground:studio.reviewChanges.saved", "Saved passage")}</h4>
            <p className="whitespace-pre-wrap leading-relaxed">{initial.proposal.target.text}</p>
          </section>
          <section className="border-l-2 border-primary bg-primary/5 px-4 py-3">
            <h4 className="mb-1 font-semibold">{t("playground:studio.reviewChanges.proposed", "Proposed revision")}</h4>
            <p className="whitespace-pre-wrap leading-relaxed">{initial.proposal.replacement}</p>
          </section>
        </>
      ) : (
        <section>
          <h4 ref={draftHeading} tabIndex={-1} className="mb-3 font-semibold">
            {t("playground:studio.reviewChanges.draft", "Unsaved draft")}
          </h4>
          <p className="whitespace-pre-wrap leading-relaxed" data-testid="review-draft">{draft}</p>
        </section>
      )}
      <Sources comparison={initial} />
      <div className="space-y-3 border-t border-border pt-4">
        <p role="status" className="text-text-muted">
          {checking ? t("playground:studio.reviewChanges.checking", "Checking the saved version and both sources…")
            : t("playground:studio.reviewChanges.notice", "The draft lasts only while this view is open. Your saved review stays unchanged.")}
        </p>
        <div className="flex flex-wrap gap-2">
          {draft === null && (
            <button type="button" className="min-h-11 rounded-md bg-primaryStrong px-4 font-medium text-primary-foreground hover:underline focus-visible:outline-focus disabled:opacity-60"
              disabled={checking} onClick={() => void accept()}>
              {t("playground:studio.reviewChanges.accept", "Accept into draft")}
            </button>
          )}
          <button type="button" className={secondary} onClick={() => {
            active.current?.abort()
            setDraft(null)
            setState("dismissed")
          }}>
            {draft === null ? t("playground:studio.reviewChanges.dismiss", "Dismiss")
              : t("playground:studio.reviewChanges.discard", "Discard draft")}
          </button>
        </div>
      </div>
    </section>
  )
}
