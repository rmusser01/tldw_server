/** Private RR-10 projection for the prototype. Only the future owner reader can supply it. */
import { z } from "zod"
import { canViewStudioHistory, hasWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact } from "@/types/workspace"

const label = z.string().min(1).max(512).refine(value => value === value.trim())
const offset = z.int().nonnegative()
const text = z.string().max(8192).refine(value => !!value.trim())
const passage = z.object({
  sourceId: label,
  sourceVersion: label,
  title: label,
  locator: label,
  start: offset,
  end: offset,
  snippet: text,
  ledgerId: label,
  revision: offset,
  runId: label,
  occurrenceId: label,
  reviewVersion: z.int().positive(),
  machineStatus: z.literal("verified"),
  action: z.literal("approve")
}).refine(row => row.end - row.start === Array.from(row.snippet).length)

const change = z.object({
  // Capture at the start of the host read. Never relabel a cached proposal on account switch.
  scopeKey: label,
  id: label,
  workspaceId: label,
  artifactId: label,
  artifactVersionId: label,
  artifactRevision: z.int().positive(),
  state: z.literal("current"),
  target: z.object({ start: offset, end: offset, text }),
  replacement: text,
  passages: z.tuple([passage, passage])
})

export type ReviewChange = z.infer<typeof change>
export type ReviewScope = { scopeKey: string; workspaceId: string }
export type ReviewSnapshot = { review: GeneratedArtifact; proposal: unknown }
export type CheckedChange = { title: string; content: string; proposal: ReviewChange }

/** Bind a detached copy to the selected native draft. Artifact metadata cannot supply approval. */
export function checkChange(scope: ReviewScope, snapshot: ReviewSnapshot | null): CheckedChange | null {
  if (!snapshot || !scope.scopeKey || !scope.workspaceId) return null
  const { review } = snapshot
  if (review.type !== "report" || !review.content || review.templateId || review.versionMetadata?.studioFile ||
      review.redaction?.supportSafe === false || !canViewStudioHistory(review) ||
      !hasWorkspaceArtifactOrigin(review, scope.scopeKey, scope.workspaceId)) return null

  const parsed = change.safeParse(snapshot.proposal)
  if (!parsed.success) return null
  const proposal = parsed.data
  const { target, replacement, passages: [first, second] } = proposal
  if (proposal.scopeKey !== scope.scopeKey || proposal.workspaceId !== scope.workspaceId ||
      proposal.artifactId !== review.workspaceArtifactId ||
      proposal.artifactVersionId !== review.artifactVersionId ||
      proposal.artifactRevision !== review.workspaceArtifactVersion ||
      first.sourceId === second.sourceId || first.occurrenceId === second.occurrenceId ||
      (first.ledgerId === second.ledgerId && (first.revision !== second.revision || first.runId !== second.runId))) {
    return null
  }

  // Offsets in the evidence contract count Unicode code points. Never search
  // for the first matching sentence or interpret replacement metacharacters.
  const points = Array.from(review.content)
  if (target.end > points.length || points.slice(target.start, target.end).join("") !== target.text ||
      replacement === target.text || /\[R[12]\]/.test(review.content)) return null
  const citations = new Set(replacement.match(/\[R\d+\]/g))
  if (citations.size !== 2 || !citations.has("[R1]") || !citations.has("[R2]")) return null
  return { title: review.title, content: review.content, proposal }
}

/** Both values were normalized by the same fixed projection, including the entire draft. */
export function sameChange(before: CheckedChange, after: CheckedChange | null): boolean {
  return !!after && before.content === after.content && before.title === after.title &&
    JSON.stringify(before.proposal) === JSON.stringify(after.proposal)
}

/** Construct a new string only. This module has no Studio writer. */
export function revisedDraft({ content, proposal }: CheckedChange): string {
  const { start, end } = proposal.target
  const points = Array.from(content)
  return points.slice(0, start).join("") + proposal.replacement + points.slice(end).join("")
}
