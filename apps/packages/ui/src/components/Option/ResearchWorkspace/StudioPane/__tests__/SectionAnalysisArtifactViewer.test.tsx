import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { describe, expect, it, vi } from "vitest"
import type { GeneratedArtifact } from "@/types/workspace"
import { getSectionAnalysis, SectionAnalysisArtifactViewer } from "../SectionAnalysisArtifactViewer"
import { claimTextHash } from "@/utils/claim-verification"
import { portableFixture } from "@/utils/__tests__/fixtures/portable-workspace"
import { remapPortableWorkspace } from "@/utils/workspace-reference-remap"

vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string | { count?: number; defaultValue?: string; defaultValue_one?: string; defaultValue_other?: string; [key: string]: unknown }) =>
  typeof fallback === "string" ? fallback : (fallback.defaultValue ?? (fallback.count === 1 ? fallback.defaultValue_one : fallback.defaultValue_other) ?? "").replace(/\{\{(\w+)\}\}/g, (_match, key: string) => String(fallback[key])) }) }))

const checkpoint = (status: GeneratedArtifact["status"], version: number): GeneratedArtifact => ({
  id: "reading", workspaceArtifactId: "canonical-reading", workspaceArtifactVersion: version,
  title: "Saved chapters", type: "summary", status, createdAt: new Date("2026-11-16T00:00:00Z"),
  content: `Immutable draft ${version}`,
  data: { sectionAnalysis: { schemaVersion: 1, fingerprint: "fixed-source", synthesis: `Overview ${version}`,
    sections: [{ title: "Chapter", status: "completed", content: `Chapter checkpoint ${version}`,
      batches: [{ status: "completed", evidence: [{ id: `E${version}.1.1`, claim: "Source claim", quote: "Exact source." }] }] }] } }
})

describe("section reader checkpoint updates", () => {
  it("exposes an omitted chapter separately from completed processing and retains the failed overview", () => {
    const artifact = checkpoint("failed", 1)
    const analysis = getSectionAnalysis(artifact)!
    analysis.synthesis = "Agency reform is proposed [E1.1.1]."
    analysis.synthesis_error = "The overview omits a cited point from Financial. Retry the overview from saved chapters."
    analysis.synthesis_error_code = "overview_sections_missing"
    analysis.synthesis_coverage = { complete: true, cited_sections: 2 }
    analysis.sections.push({ title: "Financial", status: "completed", content: "Financial reform is proposed [E2.1.1].",
      batches: [{ status: "completed", evidence: [{ id: "E2.1.1", quote: "Exact financial source." }] }] })
    const original = JSON.stringify(artifact)
    render(<MemoryRouter><SectionAnalysisArtifactViewer artifact={artifact} analysis={analysis} sources={[]} /></MemoryRouter>)
    expect(screen.getByText("2 of 2 sections completed")).toBeInTheDocument()
    expect(screen.getByText("Chapters cited in overview: 1 of 2 completed chapters.")).toBeInTheDocument()
    expect(screen.getByText("Missing overview citations: Financial.")).toBeInTheDocument()
    expect(screen.getByText(String(analysis.synthesis_error))).toBeInTheDocument()
    expect(screen.getByText("This overview is retained for review. Completed chapters and evidence remain available.")).toBeInTheDocument()
    expect(screen.queryByText(/from an earlier attempt/)).not.toBeInTheDocument()
    fireEvent.change(screen.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "1" } })
    expect(screen.queryByText(/Missing overview citations/)).not.toBeInTheDocument()
    expect(screen.getByText(/Financial reform is proposed/)).toBeInTheDocument()
    expect(JSON.stringify(artifact)).toBe(original)
  })

  it("recomputes cited chapter coverage for legacy artifacts when the overview changes", () => {
    const artifact = checkpoint("completed", 1)
    const analysis = getSectionAnalysis(artifact)!
    analysis.synthesis = "Agency reform is proposed [E1.1.1]."
    analysis.sections.push({ title: "Financial", status: "completed", batches: [{ evidence: [{ id: "E2.1.1" }] }] })
    const view = render(<MemoryRouter><SectionAnalysisArtifactViewer artifact={artifact} analysis={analysis} sources={[]} /></MemoryRouter>)
    expect(screen.getByText("Missing overview citations: Financial.")).toBeInTheDocument()
    const updated = { ...analysis, synthesis: "Agency reform is proposed [E1.1.1].\n\nFinancial reform is proposed [E2.1.1]." }
    view.rerender(<MemoryRouter><SectionAnalysisArtifactViewer artifact={artifact} analysis={updated} sources={[]} /></MemoryRouter>)
    expect(screen.getByText("Chapters cited in overview: 2 of 2 completed chapters.")).toBeInTheDocument()
    expect(screen.queryByText(/Missing overview citations/)).not.toBeInTheDocument()
  })

  it.each(["research_pack_import", "workspace_snapshot_import"])("shows original identity and remapped evidence with noninteractive historical IDs after %s", origin => {
    const bundle = portableFixture()
    const original = bundle.workspace.snapshot.generatedArtifacts[0]
    original.producerMetadata = { ...original.producerMetadata, settings: {
      ...original.producerMetadata?.settings as Record<string, unknown>, model: "saved-model", provider: "openai"
    } }
    const section = (original.data!.sectionAnalysis as { sections: Array<Record<string, unknown>> }).sections[0]
    section.status = "completed"
    section.content = "Historical chapter [E1]"
    section.claim_verification = { version: 1, text_sha256: claimTextHash(String(section.content)), verdict: "supported", provider: "openai", model: "saved-model",
      coverage: { total: 1, evaluated: 1, supported: 1, uncovered: 0, complete: true },
      findings: [{ id: "C1", text: section.content, start: 0, end: String(section.content).length, evidence_ids: ["E1"], status: "supported", reason: "Historical support." }],
      evidence: { E1: { text_sha256: "a".repeat(64), source_id: "source-old", media_id: 1, page_spans: [{ page_number: 352 }] } }, context: {}, limits: {} }
    const imported = remapPortableWorkspace(bundle, { media: { "1": 2 }, notes: { "note-old": "note-new" } }, { id: "destination", name: "Imported", tag: "workspace:destination" })
    const artifact = imported.workspace.snapshot.generatedArtifacts[0]
    if (origin === "workspace_snapshot_import") artifact.producerMetadata = { origin, importedProducer: artifact.producerMetadata }
    const before = JSON.stringify(artifact)
    render(<MemoryRouter><SectionAnalysisArtifactViewer artifact={artifact} analysis={getSectionAnalysis(artifact)!} sources={imported.workspace.snapshot.sources} /></MemoryRouter>)
    expect(screen.getByText("Imported output")).toBeInTheDocument()
    expect(screen.getByText(/Recorded model: saved-model/)).toHaveTextContent("Provider: openai")
    fireEvent.change(screen.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "0" } })
    fireEvent.click(screen.getByText(/Findings and cited evidence/))
    expect(screen.getByRole("link", { name: "Printed 319 · PDF 352" })).toHaveAttribute("href", "/document-workspace?open=2&page=352")
    // The viewer stays open behind the page, so typed corrections and the reading position are kept.
    expect(screen.getByRole("link", { name: "Printed 319 · PDF 352" })).toHaveAttribute("target", "_blank")
    expect(screen.getByRole("link", { name: "Printed 319 · PDF 352" })).toHaveAccessibleDescription("Opens in a new tab")
    expect(screen.queryByRole("link", { name: "[E1]" })).not.toBeInTheDocument()
    expect(screen.getByText(/Imported historical check; sources have not been checked again/)).toBeInTheDocument()
    expect(screen.getAllByRole("link").some(link => link.getAttribute("href")?.includes("open=1&"))).toBe(false)
    expect(JSON.stringify(artifact)).toBe(before)
  })
  it("separates overview, chapter and extracted-evidence findings from the saved human review", () => {
    const artifact = checkpoint("completed", 1)
    artifact.reviewStatus = "accepted"
    const analysis = getSectionAnalysis(artifact)!
    const report = (text: string, reason: string, status: string) => ({ version: 1, text_sha256: claimTextHash(text), verdict: status === "supported" ? "supported" : "needs_revision",
      provider: "openai", model: "saved-model", coverage: { total: 1, evaluated: 1, supported: status === "supported" ? 1 : 0, uncovered: 0, complete: true },
      findings: [{ id: "C1", text, start: 0, end: text.length, evidence_ids: ["E1.1.1"], status, reason }], evidence: { "E1.1.1": { text_sha256: "a".repeat(64) } }, context: {}, limits: {} })
    analysis.synthesis = "Overview 1 [E1.1.1]"
    analysis.sections[0].content = "Chapter checkpoint 1 [E1.1.1]"
    analysis.synthesis_verification = report("Overview 1 [E1.1.1]", "Overview attribution is unsupported.", "unsupported")
    analysis.sections[0].claim_verification = report("Chapter checkpoint 1 [E1.1.1]", "Chapter evidence supports the text.", "supported")
    analysis.sections[0].batches = [{ verification_text: "Extracted evidence claim [E1.1.1]", claim_verification: report("Extracted evidence claim [E1.1.1]", "Earlier extraction needs correction.", "unsupported"), evidence: [] }]
    const original = JSON.stringify(artifact)
    render(<MemoryRouter><SectionAnalysisArtifactViewer artifact={artifact} analysis={analysis} sources={[]} /></MemoryRouter>)
    expect(screen.getByText("Needs review")).toBeInTheDocument()
    fireEvent.change(screen.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "0" } })
    expect(screen.getByText("Supported by cited evidence")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: /Show evidence/ }))
    expect(screen.getByText("Needs review")).toBeInTheDocument()
    expect(screen.getByText(/Earlier extraction needs correction/)).toBeInTheDocument()
    expect(JSON.stringify(artifact)).toBe(original)
  })
  it("keeps generation read-only even if its caller supplies a save callback", () => {
    const artifact = checkpoint("generating", 1)
    const save = vi.fn()
    render(<MemoryRouter><SectionAnalysisArtifactViewer artifact={artifact} analysis={getSectionAnalysis(artifact)!} sources={[]} onSaveReview={save} /></MemoryRouter>)
    expect(screen.getByRole("button", { name: "Save review" })).toBeDisabled()
    expect(screen.getByLabelText("Correction for this section")).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Save review" }))
    expect(save).not.toHaveBeenCalled()
    expect(screen.getByText(/saved overview may change while generation continues/i)).toBeInTheDocument()
  })

  it.each(["completed", "failed"] as const)("reviews the latest %s checkpoint without resetting the selected chapter", async status => {
    const initial = checkpoint("generating", 1)
    const latest = checkpoint(status, 9)
    const before = JSON.stringify(latest)
    const save = vi.fn(async (original, patch) => ({ ...original, ...patch, workspaceArtifactVersion: 10 }))
    const view = render(<MemoryRouter><SectionAnalysisArtifactViewer artifact={initial} analysis={getSectionAnalysis(initial)!} sources={[]} onSaveReview={save} /></MemoryRouter>)
    fireEvent.change(screen.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "0" } })
    fireEvent.click(screen.getByRole("button", { name: /Show evidence/ }))
    view.rerender(<MemoryRouter><SectionAnalysisArtifactViewer artifact={latest} analysis={getSectionAnalysis(latest)!} sources={[]} onSaveReview={save} /></MemoryRouter>)
    expect(screen.getByRole("combobox", { name: "Chapter or section" })).toHaveValue("0")
    expect(screen.getByText("Exact source.")).toBeInTheDocument()
    expect(screen.getByText("Chapter checkpoint 9")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save review" })).toBeEnabled()
    fireEvent.change(screen.getByLabelText("Correction for this section"), { target: { value: "Reviewed latest evidence [E9.1.1]." } })
    fireEvent.click(screen.getByRole("button", { name: "Save review" }))
    await waitFor(() => expect(save).toHaveBeenCalledOnce())
    expect(save.mock.calls[0][0]).toMatchObject({ workspaceArtifactVersion: 9, content: "Immutable draft 9" })
    expect(screen.getByText("Review saved. The original draft is retained.")).toBeInTheDocument()
    expect(JSON.stringify(latest)).toBe(before)
  })
})
