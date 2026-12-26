import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { GeneratedArtifact } from "@/types/workspace"
import { getSectionReviewTarget, renderSectionReviewExport } from "@/utils/section-artifact-review"
import { claimTextHash } from "@/utils/claim-verification"
import { discardSectionReviewDrafts, SectionArtifactReviewPanel } from "../SectionArtifactReviewPanel"

vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string) => fallback }) }))
vi.mock("@/utils/download-blob", () => ({ downloadBlob: vi.fn() }))
const artifact: GeneratedArtifact = { id: "a", workspaceArtifactId: "saved", type: "summary", title: "Draft", status: "completed", createdAt: new Date(), content: "Raw",
  data: { sectionAnalysis: { fingerprint: "source", synthesis: "Original overview [E1.1.1]", sections: [{ title: "Chapter", content: "Chapter text", batches: [{ evidence: [{ id: "E1.1.1" }] }] }] } } }

describe("section review controls", () => {
  // Typed corrections outlive the viewer, so each test starts as a new account.
  beforeEach(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
  const correction = () => screen.getByLabelText("Correction for this section")
  const leavePage = () => { const event = new Event("beforeunload", { cancelable: true }); window.dispatchEvent(event); return event.defaultPrevented }
  const panel = () => <SectionArtifactReviewPanel artifact={artifact} target={getSectionReviewTarget(artifact, "overview")!}
    onSave={vi.fn(async (original, patch) => ({ ...original, ...patch }))} onSaved={vi.fn()} />

  it("keeps typed corrections when the viewer closes, and warns before the page is left", async () => {
    const view = render(panel())
    expect(leavePage()).toBe(false)
    fireEvent.change(correction(), { target: { value: "Long typed correction" } })
    view.unmount()
    expect(leavePage()).toBe(true)
    render(panel())
    expect(correction()).toHaveValue("Long typed correction")
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Save review" }))
    await screen.findByText("Review saved. The original draft is retained.")
    expect(leavePage()).toBe(false)
  })

  it("discards typed corrections only when asked, and returns focus to the field", () => {
    render(panel())
    fireEvent.change(correction(), { target: { value: "Mistake" } })
    fireEvent.click(screen.getByRole("button", { name: "Discard changes" }))
    expect(correction()).toHaveValue("")
    expect(correction()).toHaveFocus()
    expect(leavePage()).toBe(false)
  })

  it("warns when kept corrections were typed for text that has since been regenerated", () => {
    const stale = "The original target changed. Check this retained correction against the latest draft before saving."
    const view = render(panel())
    fireEvent.change(correction(), { target: { value: "Typed for the old text" } })
    expect(screen.queryByText(stale)).toBeNull()
    view.unmount()
    const regenerated: GeneratedArtifact = { ...artifact, data: { sectionAnalysis: {
      ...artifact.data!.sectionAnalysis as object, synthesis: "Regenerated overview" } } }
    render(<SectionArtifactReviewPanel artifact={regenerated} target={getSectionReviewTarget(regenerated, "overview")!} onSave={vi.fn()} onSaved={vi.fn()} />)
    expect(correction()).toHaveValue("Typed for the old text")
    expect(screen.getByText(stale)).toBeInTheDocument()
    fireEvent.change(correction(), { target: { value: "Still editing" } })
    expect(screen.getByText(stale)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Discard changes" }))
    expect(screen.queryByText(stale)).toBeNull()
  })

  it("stops warning about corrections to a deleted output", () => {
    const view = render(panel())
    fireEvent.change(correction(), { target: { value: "For a deleted output" } })
    view.unmount()
    discardSectionReviewDrafts(artifact.id)
    expect(leavePage()).toBe(false)
  })

  it("does not show one account's typed corrections to the next account", () => {
    const view = render(panel())
    fireEvent.change(correction(), { target: { value: "Private note" } })
    view.unmount()
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    render(panel())
    expect(correction()).toHaveValue("")
    expect(leavePage()).toBe(false)
  })

  const source = "The agency should act only after review."
  const original = "The agency must act [E1.1.1]."
  const flagged = (quote = source, content = original): GeneratedArtifact => {
    const report = {
      version: 1, text_sha256: claimTextHash(original), provider: "openai", model: "test",
      verdict: "needs_revision", limits: {}, context: {},
      coverage: { total: 1, evaluated: 1, supported: 0, uncovered: 0, complete: true },
      evidence: { "E1.1.1": { text_sha256: claimTextHash(source) } },
      findings: [{ id: "1", text: original, start: 0, end: original.length, status: "unsupported",
        evidence_ids: ["E1.1.1"], reason: "Missing condition" }]
    }
    return { ...artifact, data: { sectionAnalysis: { fingerprint: "source", synthesis: content, synthesis_verification: report,
      sections: [{ title: "Fees", content, claim_verification: report, batches: [{ evidence: [{ id: "E1.1.1", quote }] }] }] } } }
  }
  it.each(["overview", "0"])("offers a receipt-matched draft in %s and exports only saved edits", async selection => {
    const item = flagged()
    const persist = vi.fn(async (original, patch) => ({ ...original, ...patch }))
    const saved = vi.fn()
    render(<SectionArtifactReviewPanel artifact={item} target={getSectionReviewTarget(item, selection)!} onSave={persist} onSaved={saved} />)
    fireEvent.change(screen.getByLabelText("Correction for this section"), { target: { value: "My notes" } })
    fireEvent.click(screen.getByText(/Suggested quotes for flagged claims/))
    const insert = screen.getByRole("button", { name: "Insert quote [E1.1.1]" })
    fireEvent.click(insert)
    expect(insert).toBeDisabled()
    expect(screen.getByLabelText("Correction for this section")).toHaveFocus()
    expect(screen.getByLabelText("Correction for this section")).toHaveValue(`My notes\n\n“${source}” [E1.1.1]`)
    expect(persist).not.toHaveBeenCalled()
    expect(renderSectionReviewExport(item)).not.toContain(source)
    fireEvent.click(screen.getByRole("button", { name: "Save review" }))
    await waitFor(() => expect(saved).toHaveBeenCalledOnce())
    expect(saved.mock.calls[0][0].reviewStatus).toBe("draft")
    expect(renderSectionReviewExport(saved.mock.calls[0][0])).toContain(`“${source}” [E1.1.1]`)
  })
  it.each([["Changed quote", original], [source, "Changed summary"]])("withholds stale suggestions for %s", (quote, content) => {
    const item = flagged(quote, content)
    render(<SectionArtifactReviewPanel artifact={item} target={getSectionReviewTarget(item, "overview")!} onSave={vi.fn()} onSaved={vi.fn()} />)
    expect(screen.queryByText("Insert quote [E1.1.1]")).toBeNull()
  })
  it("does not turn imported historical checks into fresh suggestions", () => {
    const item = { ...flagged(), producerMetadata: { origin: "research_pack_import" } }
    render(<SectionArtifactReviewPanel artifact={item} target={getSectionReviewTarget(item, "overview")!} onSave={vi.fn()} onSaved={vi.fn()} />)
    expect(screen.queryByText(/Suggested quotes for flagged claims/)).toBeNull()
  })
  it("keeps the correction draft and surfaces a failed save without changing the original", async () => {
    const save = vi.fn().mockRejectedValue(new Error("The saved version changed"))
    render(<SectionArtifactReviewPanel artifact={artifact} target={getSectionReviewTarget(artifact, "overview")!} onSave={save} onSaved={vi.fn()} />)
    fireEvent.change(screen.getByLabelText("Correction for this section"), { target: { value: "Corrected attribution [E1.1.1]" } })
    fireEvent.change(screen.getByLabelText("Reason or review note"), { target: { value: "Compared with the source" } })
    fireEvent.change(screen.getByLabelText("Review status for this output"), { target: { value: "needs_revision" } })
    fireEvent.click(screen.getByRole("button", { name: "Save review" }))
    await screen.findByRole("alert")
    expect(screen.getByLabelText("Correction for this section")).toHaveValue("Corrected attribution [E1.1.1]")
    expect(screen.getByRole("alert")).toHaveTextContent("The saved version changed")
    expect(artifact.content).toBe("Raw")
    expect(save.mock.calls[0][1]).toMatchObject({ reviewStatus: "needs_revision" })
  })
  it("retains an unsaved target draft while switching sections", () => {
    const props = { artifact, onSave: vi.fn(), onSaved: vi.fn() }
    const view = render(<SectionArtifactReviewPanel {...props} target={getSectionReviewTarget(artifact, "overview")!} />)
    fireEvent.change(screen.getByLabelText("Correction for this section"), { target: { value: "Unsaved correction" } })
    view.rerender(<SectionArtifactReviewPanel {...props} target={getSectionReviewTarget(artifact, "0")!} />)
    expect(screen.getByLabelText("Correction for this section")).toHaveValue("")
    view.rerender(<SectionArtifactReviewPanel {...props} target={getSectionReviewTarget(artifact, "overview")!} />)
    expect(screen.getByLabelText("Correction for this section")).toHaveValue("Unsaved correction")
  })
  it("publishes saved metadata only after persistence succeeds", async () => {
    const saved = vi.fn(); const persist = vi.fn(async (original, patch) => ({ ...original, ...patch }))
    render(<SectionArtifactReviewPanel artifact={artifact} target={getSectionReviewTarget(artifact, "overview")!} onSave={persist} onSaved={saved} />)
    fireEvent.change(screen.getByLabelText("Correction for this section"), { target: { value: "Correction" } })
    fireEvent.click(screen.getByRole("button", { name: "Save review" }))
    await waitFor(() => expect(saved).toHaveBeenCalledOnce())
    expect(saved.mock.calls[0][0].content).toBe("Raw")
    expect(saved.mock.calls[0][0].reviewMetadata.sectionReview.entries[0].correction).toBe("Correction")
  })
})
