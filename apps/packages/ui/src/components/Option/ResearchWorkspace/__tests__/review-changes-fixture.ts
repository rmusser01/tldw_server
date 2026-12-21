/** Fictional, in-memory study extracts shared by the RR-10 demo and tests. */
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact } from "@/types/workspace"
import type { ReviewChange } from "../StudioPane/review-change"

export function exampleReview() {
  const scopeKey = "demo-owner"
  const workspaceId = "water-study"
  const original = "Drip irrigation reduced water use across all soils."
  const intro = "The trials followed 40 field plots.\n\n"
  const review = bindWorkspaceArtifactOrigin<GeneratedArtifact>({
    id: "studio-report",
    workspaceArtifactId: "literature-review",
    workspaceArtifactVersion: 3,
    artifactVersionId: "draft-3",
    title: "Water use in field trials",
    type: "report",
    status: "completed",
    createdAt: new Date("2026-11-20"),
    content: intro + original + "\n\nLonger growing seasons remain understudied."
  }, scopeKey, workspaceId)

  function passage(sourceId: string, title: string, locator: string, snippet: string) {
    return {
      sourceId, title, locator, snippet, sourceVersion: "1", start: 10, end: 10 + Array.from(snippet).length,
      ledgerId: "trial-records", revision: 5, runId: "check-2", occurrenceId: sourceId + "-finding",
      machineStatus: "verified" as const, action: "approve" as const, reviewVersion: 1
    }
  }
  const proposal: ReviewChange = {
    scopeKey,
    id: "soil-comparison", workspaceId, artifactId: "literature-review", artifactVersionId: "draft-3",
    artifactRevision: 3, state: "current",
    target: { start: intro.length, end: intro.length + original.length, text: original },
    replacement: "Drip irrigation reduced water use on sandy soil [R1]. The clay plots showed no measurable change [R2].",
    passages: [
      passage("trial-sand", "Irrigation on sandy soil", "Results, page 6",
        "The 20 sandy plots used 16% less water with drip irrigation."),
      passage("trial-clay", "Clay soil follow-up", "Table 2, page 4",
        "Across the 20 clay plots, water use did not differ between irrigation methods.")
    ]
  }
  return { scopeKey, workspaceId, review, proposal }
}
