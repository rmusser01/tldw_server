import { Buffer } from "node:buffer"
import { webcrypto } from "node:crypto"
import JSZip from "jszip"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { portableFixture } from "./fixtures/portable-workspace"
import { buildCompleteResearchPack, parseCompleteResearchPack, readBlobBytes, readBoundedZipEntry, sha256Bytes } from "../workspace-research-pack"
import { parseWorkspaceImportFile } from "@/store/workspace-bundle"
import { projectWorkspaceRagSources, restoreWorkspaceRagSources } from "../workspace-rag-sources"
import { claimTextHash } from "../claim-verification"
import { remapPortableWorkspace } from "../workspace-reference-remap"
import { buildSectionReviewPatch, getSectionReviewTarget } from "../section-artifact-review"

const pdf = Uint8Array.from(new TextEncoder().encode("%PDF-1.7 exact original bytes"))
const digest = webcrypto.subtle.digest.bind(webcrypto.subtle)
const chatbook = async (missing = false) => {
  const zip = new JSZip()
  zip.file("manifest.json", JSON.stringify({ content_items: [{ type: "media", id: "1", file_path: "content/media/media_1.json" }, { type: "note", id: "note-old", file_path: "content/notes/note_note-old.md" }] }))
  zip.file("content/media/media_1.json", JSON.stringify({ id: 1, uuid: "media-uuid", content: "Canonical text", stored_artifacts: [{ file_type: "original", archive_path: "content/media/files/original.pdf", mime_type: "application/pdf", file_size: pdf.length, checksum: await sha256Bytes(pdf), bundled: !missing, pointer_only: missing }] }))
  if (!missing) zip.file("content/media/files/original.pdf", pdf)
  zip.file("content/notes/note_note-old.md", "Reviewed text")
  return zip.generateAsync({ type: "uint8array" })
}

describe("complete research pack archive", () => {
  it("reopens a workspace without chat or populated Markdown views", async () => {
    const bundle = portableFixture()
    delete bundle.workspace.chatSession
    const { currentNote, generatedArtifacts } = bundle.workspace.snapshot
    currentNote.content = ""
    generatedArtifacts[0].content = ""
    const blob = await buildCompleteResearchPack({
      bundle, chatbook: await chatbook(), notes: [currentNote], sourceWorkspaceId: "old"
    })
    const restored = await parseCompleteResearchPack(new File([blob], "empty-views.zip"))
    expect(restored?.bundle.workspace.chatSession).toBeUndefined()
    expect(restored?.bundle.workspace.snapshot.generatedArtifacts[0].content).toBe("")
    expect(restored?.notes[0].content).toBe("")
  })

  it("does not interpret bracketed years and URL escapes inside exact source quotes", async () => {
    const bundle = portableFixture()
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    const quote = "URL%20%E2%80\n[2015] Policy [55] /pdf/E9-31418.pdf"
    artifact.content = "Fact [E1.1.1]\n  > " + quote + "\n"
    artifact.data = { sectionAnalysis: { schemaVersion: 1, sections: [
      { title: "Agency", status: "completed", content: "Fact [E1.1.1]", batches: [{ evidence: [{ id: "E1.1.1", quote }] }] }
    ] } }
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    expect(await zip.file("offline/reports/artifact-1.md")!.async("string")).toContain(quote)
  })

  it.each([
    ["a year", "Fact [E1.1.1] from the plan [2015].", false],
    ["a small number", "Fact [E1.1.1] from the plan [15].", true],
    ["a year beside an ID", "Fact [E1.1.1, 2015].", true],
    ["many open brackets", "Fact [E1.1.1].\n" + "[".repeat(50_000), false]
  ])("withholds a report only for a bracket that can be a citation: %s", async (_name, text, withheld) => {
    const bundle = portableFixture()
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    artifact.content = text
    artifact.data = { sectionAnalysis: { schemaVersion: 1, sections: [
      { title: "Agency", status: "completed", content: text, batches: [{ evidence: [{ id: "E1.1.1", quote: "A fact." }] }] }
    ] } }
    const started = performance.now()
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    expect(performance.now() - started).toBeLessThan(5_000)
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    expect((await zip.file("offline/reports/artifact-1.md")!.async("string")).includes("Report withheld")).toBe(withheld)
  })

  it.each(["exact", "stale", "extra citation", "different reason"])(
    "distinguishes a truncated citation in a saved verification explanation from authored prose (%s)",
    async mode => {
      const bundle = portableFixture()
      const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
      const text = "The agency recommends review [E1.1.1]."
      const reason = "Review “the proposal [E1”. A prerequisite is missing."
      const report = {
        version: 1, text_sha256: claimTextHash(mode === "stale" ? "older" : text),
        verdict: "needs_revision", provider: "test", model: "unit", limits: {}, context: {},
        coverage: { total: 1, evaluated: 1, supported: 0, uncovered: 0, complete: true },
        findings: [{ id: "C1", text, start: 0, end: text.length, evidence_ids: ["E1.1.1"],
          status: "unsupported", reason }],
        evidence: { "E1.1.1": { text_sha256: "a".repeat(64) } }
      }
      artifact.content = `${text}\n- unsupported: ${text} [E1.1.1]\n  Reason: ${reason}` +
        (mode === "different reason" ? " edited" : "") + (mode === "extra citation" ? "\nAnother [E1.9.8]." : "")
      artifact.data = { sectionAnalysis: { schemaVersion: 1, sections: [
        { title: "Agency", status: "completed", content: text, claim_verification: report,
          batches: [{ evidence: [{ id: "E1.1.1", quote: "Agency proposes review if approved." }] }] }
      ] } }
      const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(),
        notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
      const zip = await JSZip.loadAsync(await readBlobBytes(blob))
      const markdown = await zip.file("offline/reports/artifact-1.md")!.async("string")
      if (mode === "exact") {
        expect(markdown).toContain(reason)
        expect(await zip.file("offline/reports/artifact-1-section-1.html")!.async("string")).toContain("A prerequisite is missing.")
      } else {
        expect(markdown).toContain("Report withheld")
        expect(zip.file("offline/reports/artifact-1-section-1.html")).toBeNull()
      }
    }
  )

  it.each([
    ["every line quoted", "  > Review first [E9.9.9].\n  > Then report.\n"],
    ["every line quoted at the end of the text", "  > Review first [E9.9.9].\n  > Then report."],
    ["an earlier output that quoted only the first line", "  > Review first [E9.9.9].\nThen report.\n"]
  ])("keeps a source's own reference marks in a quotation: %s", async (_format, quotation) => {
    const bundle = portableFixture()
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    const text = "Agency reform is proposed [E1.1.1]."
    artifact.content = `${text}\n- [E1.1.1] Reform\n${quotation}`
    artifact.data = { sectionAnalysis: { schemaVersion: 1, sections: [{ title: "Agency", status: "completed", content: text,
      batches: [{ evidence: [{ id: "E1.1.1", quote: "Review first [E9.9.9].\nThen report." }] }] }] } }
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const report = await zip.file("offline/reports/artifact-1.md")!.async("string")
    expect(report).toContain(text)
    expect(report).not.toContain("Report withheld")
  })

  it("keeps unresolved citations in the backup only and explains how to recover", async () => {
    const bundle = portableFixture()
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    artifact.content = "Unresolved prose [E2.5]"
    artifact.data = { sectionAnalysis: { schemaVersion: 1, sections: [
      { title: "Agency", status: "completed", content: artifact.content, batches: [{ evidence: [{ id: "E24.1.1" }] }] }
    ] } }
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    for (const ext of ["html", "md"]) {
      const report = await zip.file("offline/reports/artifact-1." + ext)!.async("string")
      expect(report).not.toContain("Unresolved prose")
      expect(report).toContain("Retry")
    }
    const restored = await parseCompleteResearchPack(new File([blob], "review.zip"))
    expect(restored?.bundle.workspace.snapshot.generatedArtifacts[0].content).toBe(artifact.content)
  })

  it("shows processing and overview coverage separately for a partial canonical-only artifact", async () => {
    const bundle = portableFixture()
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    artifact.status = "failed"
    const draft = "Agency reform is proposed [E1.1.1]."
    const message = "A retained overview needs review; Financial is not processed."
    const analysis = { schemaVersion: 1, synthesis: draft, synthesis_error: message, sections: [
      { title: "Agency", status: "completed", content: draft, batches: [{ evidence: [{ id: "E1.1.1" }] }] },
      { title: "Financial", status: "failed", error: "Generation failed.", batches: [] }
    ] }
    artifact.versionMetadata = { workspaceClient: { schemaVersion: 1, data: { sectionAnalysis: analysis } } }
    delete artifact.data
    const original = JSON.stringify(bundle)
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const doc = new DOMParser().parseFromString(await zip.file("offline/reports/artifact-1.html")!.async("string"), "text/html")
    expect(doc.body.textContent).toContain(draft)
    expect(doc.body.textContent).toContain(message)
    expect(doc.body.textContent).toContain("1 of 2 sections completed.")
    expect(doc.body.textContent).toContain("Chapters cited in overview: 1 of 1 completed chapter.")
    expect(doc.body.textContent).toContain("Financial — failed")
    expect(doc.body.textContent).not.toContain("separately below")
    expect(JSON.stringify(bundle)).toBe(original)
  })

  it("exports missing overview coverage and its error beside a retained draft without changing the saved artifact", async () => {
    const bundle = portableFixture()
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    artifact.status = "failed"
    const analysis = artifact.data!.sectionAnalysis as Record<string, unknown>
    const draft = "Agency reform is proposed [E1.1.1]."
    const message = "The overview omits a cited point from Financial <review>. Retry the overview from saved chapters."
    analysis.synthesis = draft
    analysis.synthesis_error = message
    analysis.synthesis_error_code = "overview_sections_missing"
    analysis.synthesis_coverage = { complete: true, cited_sections: 2 }
    analysis.sections = [
      { title: "Agency", status: "completed", content: draft, batches: [{ evidence: [{ id: "E1.1.1", quote: "Agency source." }] }] },
      { title: "Financial <review>", status: "completed", content: "Financial reform [E2.1.1].", batches: [{ evidence: [{ id: "E2.1.1", quote: "Financial source." }] }] }
    ]
    const original = JSON.stringify(bundle)
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const doc = new DOMParser().parseFromString(await zip.file("offline/reports/artifact-1.html")!.async("string"), "text/html")
    expect(doc.body.textContent).toContain(draft)
    expect(doc.body.textContent).toContain(message)
    expect(doc.body.textContent).toContain("Chapters cited in overview: 1 of 2 completed chapters.")
    expect(doc.body.textContent).toContain("Missing overview citations: Financial <review>.")
    expect(doc.querySelector("review")).toBeNull()
    const restored = await parseCompleteResearchPack(new File([blob], "overview.zip"))
    expect(restored!.bundle.workspace.snapshot.generatedArtifacts[0].data!.sectionAnalysis).toEqual(analysis)
    expect(JSON.stringify(bundle)).toBe(original)
  })

  it("withholds historical report links after Media 1 becomes 2, retaining restored source navigation", async () => {
    const original = portableFixture()
    const draft = "Historical answer [1]"
    const report = { version: 1, text_sha256: claimTextHash(draft), verdict: "supported", provider: "openai", model: "saved-model",
      coverage: { total: 1, evaluated: 1, supported: 1, uncovered: 0, complete: true },
      findings: [{ id: "C1", text: draft, start: 0, end: draft.length, evidence_ids: ["1"], status: "supported", reason: "Saved evidence supports this." }],
      evidence: { "1": { text_sha256: "a".repeat(64), source_id: "source-old", media_id: 1, page_spans: [{ page_number: 999 }] } }, limits: {}, context: {} }
    original.workspace.chatSession!.messages[0].message = draft
    original.workspace.chatSession!.history = [{ role: "assistant", content: draft }]
    original.workspace.chatSession!.messages[0].metadataExtra = { claim_verification: report }
    const analysis = original.workspace.snapshot.generatedArtifacts[0].data!.sectionAnalysis as { synthesis?: string; synthesis_verification?: unknown; sections: Array<{ content: string; claim_verification?: unknown; batches: Array<{ verification_text?: string; claim_verification?: unknown }> }> }
    analysis.synthesis = analysis.sections[0].content = analysis.sections[0].batches[0].verification_text = draft
    analysis.synthesis_verification = analysis.sections[0].claim_verification = analysis.sections[0].batches[0].claim_verification = report
    const bundle = remapPortableWorkspace(original, { media: { "1": 2 }, notes: { "note-old": "note-old" } }, { id: "destination", name: "Imported", tag: "workspace:destination" })
    bundle.workspace.snapshot.sources.push({ id: "unrelated", mediaId: 1, title: "Unrelated destination source", type: "pdf", addedAt: new Date(0) })
    const archive = await JSZip.loadAsync(await chatbook())
    const manifest = JSON.parse(await archive.file("manifest.json")!.async("string"))
    manifest.content_items.push({ type: "media", id: "2", file_path: "content/media/media_2.json" })
    archive.file("manifest.json", JSON.stringify(manifest))
    archive.file("content/media/media_2.json", JSON.stringify({ ...JSON.parse(await archive.file("content/media/media_1.json")!.async("string")), id: 2 }))
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await archive.generateAsync({ type: "uint8array" }), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "destination" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    for (const path of ["offline/chat.html", "offline/reports/artifact-1.html", "offline/reports/artifact-1-section-1.html"]) {
      const doc = new DOMParser().parseFromString(await zip.file(path)!.async("string"), "text/html")
      expect(Array.from(doc.querySelectorAll("a")).some(link => link.href.includes("#page=999"))).toBe(false)
      expect(doc.body.textContent).toContain("Use the restored source citations to open evidence.")
      if (!path.endsWith("artifact-1.html")) expect(Array.from(doc.querySelectorAll("a")).some(link => link.getAttribute("href")?.endsWith("sources/media-2.pdf#page=352"))).toBe(true)
    }
    const parsed = await parseCompleteResearchPack(new File([blob], "reexport.zip"))
    expect(JSON.stringify(parsed!.bundle.workspace.chatSession!.messages[0].metadataExtra?.claim_verification)).toBe(JSON.stringify(report))
  })
  it.each(["text_or_unit_limit", "report_size_limit"])("retains full unchecked text and its %s notice in complete and readable exports", async reason => {
    const bundle = portableFixture()
    const draft = "Unchecked text [1]. 🌍\n".repeat(120)
    const report = { version: 1, text_sha256: claimTextHash(draft), verdict: "unverified", provider: "openai", model: "saved-model",
      coverage: { total: 1, evaluated: 0, supported: 0, uncovered: 1, complete: false },
      findings: [{ id: "tail", text: draft, start: 0, end: Array.from(draft).length, evidence_ids: [], status: "not_checked", reason }],
      evidence: {}, limits: {}, context: {} }
    bundle.workspace.chatSession!.messages[0].message = draft
    bundle.workspace.chatSession!.messages[0].metadataExtra = { claim_verification: report }
    bundle.workspace.chatSession!.history = [{ role: "assistant", content: draft }]
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const restored = await parseCompleteResearchPack(new File([blob], "checked.zip"))
    expect(restored!.bundle.workspace.chatSession!.messages[0].metadataExtra?.claim_verification).toEqual(report)
    expect(await zip.file("offline/chat.md")!.async("string")).toContain(draft)
    const html = new DOMParser().parseFromString(await zip.file("offline/chat.html")!.async("string"), "text/html")
    expect(html.body.textContent).toContain(draft)
    expect(html.body.textContent).toContain(reason === "report_size_limit" ? "The citation report exceeded its size limit." : "This claim exceeded the check's text or claim limit")
    expect(html.body.textContent).toContain("Citation support: Not fully checked")
  })
  it("preserves citation findings and links in offline chapters, overview and conversation", async () => {
    const bundle = portableFixture()
    const report = (text: string) => ({ version: 1, text_sha256: claimTextHash(text), verdict: "needs_revision", provider: "openai", model: "saved-model",
      coverage: { total: 1, evaluated: 1, supported: 0, uncovered: 0, complete: true },
      findings: [{ id: "C1", text, start: 0, end: text.length, evidence_ids: ["1"], status: "unsupported", reason: "The cited source does not name this author <script>." }],
      evidence: { "1": { text_sha256: "a".repeat(64), source_id: "source-old", media_id: 1, page_spans: [{ page_number: 352 }] } }, limits: {}, context: {} })
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    const analysis = artifact.data!.sectionAnalysis as { synthesis: string; synthesis_verification?: unknown; sections: Array<{ content: string; claim_verification?: unknown; batches: Array<{ verification_text?: string; claim_verification?: unknown }> }> }
    analysis.sections[0].content += " [1]"
    analysis.synthesis = "Overview [1]"
    analysis.synthesis_verification = report(analysis.synthesis)
    analysis.sections[0].claim_verification = report(analysis.sections[0].content)
    analysis.sections[0].batches[0].verification_text = "Extracted claim [1]"
    analysis.sections[0].batches[0].claim_verification = report("Extracted claim [1]")
    const message = bundle.workspace.chatSession!.messages[0]
    message.metadataExtra = { claim_verification: report(message.message) }
    const original = JSON.stringify(bundle)
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    for (const path of ["offline/reports/artifact-1-section-1.html", "offline/reports/artifact-1.html", "offline/chat.html"]) {
      const document = new DOMParser().parseFromString(await zip.file(path)!.async("string"), "text/html")
      expect(document.body.textContent).toContain("Citation support: Needs review")
      expect(document.body.textContent).toContain("The cited source does not name this author <script>.")
      expect(document.querySelector("script")).toBeNull()
      expect(Array.from(document.querySelectorAll("a")).some(link => link.getAttribute("href")?.endsWith("sources/media-1.pdf#page=352"))).toBe(true)
    }
    expect(await zip.file("offline/reports/artifact-1-section-1.html")!.async("string")).toContain("Extracted claim [1]")
    expect(await zip.file("offline/chat.md")!.async("string")).toContain("Citation support: Needs review")
    expect(await zip.file("offline/reports/artifact-1.md")!.async("string")).toContain(artifact.content)
    expect(JSON.parse(await zip.file("workspace.json")!.async("string"))).toEqual(JSON.parse(original))
    expect(JSON.stringify(bundle)).toBe(original)
  })
  beforeEach(() => {
    Object.defineProperty(globalThis, "crypto", { value: webcrypto, configurable: true })
    // Node 20 rejects jsdom ArrayBuffers; bridge realms while retaining real hashing.
    vi.spyOn(webcrypto.subtle, "digest").mockImplementation((algorithm, bytes) =>
      digest(algorithm, Buffer.from(bytes as ArrayBuffer)))
  })

  it("hashes only the selected bytes with real SHA-256", async () => {
    const bytes = Uint8Array.from([0, 97, 98, 99, 255])
    expect(await sha256Bytes(bytes.subarray(1, 4))).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
  })

  it("retains originals, full >5MB artifact, Notes and metadata with usable offline page links", async () => {
    const bundle = portableFixture()
    bundle.workspace.snapshot.generatedArtifacts[0].content = "Complete text\n".repeat(400_000)
    const notes = [bundle.workspace.snapshot.currentNote]
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes, sourceWorkspaceId: "old-workspace" })
    const parsed = await parseCompleteResearchPack(new File([blob], "complete.workspace.zip"))
    expect(parsed?.bundle).toEqual(JSON.parse(JSON.stringify(bundle)))
    expect(parsed?.notes).toEqual(JSON.parse(JSON.stringify(notes)))
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    expect(await zip.file("offline/sources/media-1.pdf")!.async("uint8array")).toEqual(pdf)
    expect(await zip.file("offline/reports/artifact-1-section-1.html")!.async("string")).toContain('../sources/media-1.pdf#page=352')
    expect(await zip.file("offline/index.html")!.async("string")).toContain("Original PDF")
    expect(await zip.file("offline/notes/note-1.md")!.async("string")).toContain("Reviewed text")
  })

  it("distinguishes same-titled reports by readable output type and saved review status", async () => {
    const bundle = portableFixture()
    const summary = bundle.workspace.snapshot.generatedArtifacts[0]
    summary.title = "Project acceptance"
    summary.reviewStatus = "needs_revision"
    bundle.workspace.snapshot.generatedArtifacts.push({ ...summary, id: "comparison", type: "compare_sources", reviewStatus: "accepted" })
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const index = new DOMParser().parseFromString(await zip.file("offline/index.html")!.async("string"), "text/html")
    const links = Array.from(index.querySelectorAll('a[href^="reports/"]'))
    expect(links.map(link => link.textContent)).toEqual(["Summary — Project acceptance", "Compare Sources — Project acceptance"])
    expect(links[0].parentElement?.textContent).toContain("Review: Needs revision")
    expect(links[1].parentElement?.textContent).toContain("Review: Accepted")
  })

  it("restores a pack with an empty attachment and a table column named constructor", async () => {
    const bundle = portableFixture()
    bundle.workspace.snapshot.generatedArtifacts[0].data = { table: [{ constructor: "Gehry", prototype: "A1" }] }
    const archive = await JSZip.loadAsync(await chatbook())
    const media = JSON.parse(await archive.file("content/media/media_1.json")!.async("string"))
    media.stored_artifacts.push({ file_type: "derived", archive_path: "content/media/files/empty.txt", mime_type: "text/plain", file_size: 0, bundled: true })
    archive.file("content/media/files/empty.txt", "")
    archive.file("content/media/media_1.json", JSON.stringify(media))
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await archive.generateAsync({ type: "uint8array" }), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const parsed = await parseCompleteResearchPack(new File([blob], "complete.workspace.zip"))
    expect(parsed?.bundle.workspace.snapshot.generatedArtifacts[0].data).toEqual({ table: [{ constructor: "Gehry", prototype: "A1" }] })
  })

  it("refuses to export more original files than a server can import", async () => {
    const bundle = portableFixture()
    await expect(buildCompleteResearchPack({ bundle, chatbook: new Uint8Array(100 * 1024 * 1024 + 1), notes: [], sourceWorkspaceId: "old" }))
      .rejects.toThrow("larger than the 100 MiB that a server can import")
  })

  it("does not let the legacy snapshot importer bypass complete-pack identity restoration", async () => {
    const bundle = portableFixture()
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old-workspace" })
    await expect(parseWorkspaceImportFile(new File([blob], "complete.workspace.zip"))).rejects.toThrow(/verified restore/i)
  })

  it("fails complete export if the original PDF is only a server pointer", async () => {
    const bundle = portableFixture()
    await expect(buildCompleteResearchPack({ bundle, chatbook: await chatbook(true), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })).rejects.toThrow(/original.*PDF/i)
  })

  it("refuses a derived PDF when the original is unavailable", async () => {
    const bundle = portableFixture()
    const archive = await JSZip.loadAsync(await chatbook(true))
    const media = JSON.parse(await archive.file("content/media/media_1.json")!.async("string"))
    media.stored_artifacts.push({ file_type: "derived", archive_path: "content/media/files/derived.pdf", mime_type: "application/pdf", bundled: true })
    archive.file("content/media/files/derived.pdf", "%PDF-derived")
    archive.file("content/media/media_1.json", JSON.stringify(media))
    await expect(buildCompleteResearchPack({ bundle, chatbook: await archive.generateAsync({ type: "uint8array" }), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })).rejects.toThrow(/original.*PDF/i)
  })

  it.each([false, true])("links only the original PDF and retains derived attachments (derived first: %s)", async derivedFirst => {
    const bundle = portableFixture()
    const archive = await JSZip.loadAsync(await chatbook())
    const media = JSON.parse(await archive.file("content/media/media_1.json")!.async("string"))
    const derived = { file_type: "derived", archive_path: "content/media/files/derived.pdf", mime_type: "application/pdf", bundled: true }
    media.stored_artifacts = derivedFirst ? [derived, ...media.stored_artifacts] : [...media.stored_artifacts, derived]
    archive.file("content/media/files/derived.pdf", "%PDF-derived")
    archive.file("content/media/media_1.json", JSON.stringify(media))
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await archive.generateAsync({ type: "uint8array" }), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const output = await JSZip.loadAsync(await readBlobBytes(blob))
    const originalPath = `offline/sources/media-1${derivedFirst ? "-2" : ""}.pdf`
    const attachmentPath = `offline/sources/media-1${derivedFirst ? "" : "-2"}.pdf`
    expect(await output.file(originalPath)!.async("uint8array")).toEqual(pdf)
    expect(await output.file(attachmentPath)!.async("string")).toBe("%PDF-derived")
    expect(await output.file("offline/reports/artifact-1-section-1.html")!.async("string")).toContain(`../${originalPath.replace("offline/", "")}#page=352`)
  })

  it("rejects tampered payload hashes before exposing a pack for network import", async () => {
    const bundle = portableFixture()
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    zip.file("workspace.json", "{}")
    await expect(parseCompleteResearchPack(new File([await zip.generateAsync({ type: "arraybuffer" })], "bad.zip"))).rejects.toThrow(/integrity/i)
  })

  it("rejects unsafe archive paths, and bounds actual expanded entry bytes", async () => {
    const zip = new JSZip().file("../escape.txt", "escape").file("research-pack.json", "{}")
    await expect(parseCompleteResearchPack(new File([await zip.generateAsync({ type: "arraybuffer" })], "bad.zip"))).rejects.toThrow(/path/i)
    const normal = await JSZip.loadAsync(await new JSZip().file("large", "x".repeat(200)).generateAsync({ type: "uint8array" }))
    await expect(readBoundedZipEntry(normal.file("large")!, 100)).rejects.toThrow(/size/i)
  })
  it("exports readable reviewer corrections alongside the unchanged draft", async () => {
    const bundle = portableFixture()
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const html = await zip.file("offline/reports/artifact-1.html")!.async("string")
    expect(html).toContain("Reviewer corrections")
    expect(html).toContain("Review note: Source check")
    expect(await zip.file("offline/reports/artifact-1.md")!.async("string")).toContain("Reviewed correction")
  })

  it.each(["current", "stale", "unreviewed"])("shows only the matching saved overlay in a %s standalone chapter", async state => {
    const bundle = portableFixture()
    const artifact = bundle.workspace.snapshot.generatedArtifacts[0]
    const analysis = artifact.data!.sectionAnalysis as { synthesis?: string; sections: Array<{ content: string; title: string; node_id: string; claim_verification?: unknown }> }
    analysis.synthesis = "Original overview"
    analysis.sections.push({ ...structuredClone(analysis.sections[0]), title: "Sibling chapter", node_id: "sibling-node" })
    const checkedText = analysis.sections[0].content
    analysis.sections[0].claim_verification = { version: 1, text_sha256: claimTextHash(checkedText), verdict: "unverified", provider: "openai", model: "saved-model",
      coverage: { total: 1, evaluated: 0, supported: 0, uncovered: 1, complete: false },
      findings: [{ id: "C1", text: checkedText, start: 0, end: checkedText.length, evidence_ids: [], status: "not_checked", reason: "provider_unavailable" }],
      evidence: {}, limits: {}, context: {} }
    artifact.reviewMetadata = {}
    if (state !== "unreviewed") Object.assign(artifact, buildSectionReviewPatch(artifact, getSectionReviewTarget(artifact, "0")!, {
      status: "needs_revision", correction: 'Partial agent-proposed <script>alert("review")</script> correction', reason: "Source reviewed; human acceptance remains unset."
    }))
    Object.assign(artifact, buildSectionReviewPatch(artifact, getSectionReviewTarget(artifact, "1")!, { status: "needs_revision", correction: "Sibling correction only", reason: "Sibling review" }))
    Object.assign(artifact, buildSectionReviewPatch(artifact, getSectionReviewTarget(artifact, "overview")!, { status: "needs_revision", correction: "Overview correction only", reason: "Overview review" }))
    if (state === "stale") analysis.sections[0].content = "New generated text after the saved correction"
    const original = JSON.stringify(bundle)
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const doc = new DOMParser().parseFromString(await zip.file("offline/reports/artifact-1-section-1.html")!.async("string"), "text/html")
    expect(doc.body.textContent).toContain(analysis.sections[0].content)
    expect(doc.body.textContent).toContain("Exact quote")
    expect(doc.body.textContent).not.toContain("Sibling correction only")
    expect(doc.body.textContent).not.toContain("Overview correction only")
    expect(doc.querySelector("script")).toBeNull()
    if (state === "unreviewed") expect(doc.body.textContent).not.toContain("Reviewer corrections")
    else {
      expect(doc.body.textContent).toContain("Reviewer corrections")
      expect(doc.body.textContent).toContain('Partial agent-proposed <script>alert("review")</script> correction')
      expect(doc.body.textContent).toContain("human acceptance remains unset")
      expect(doc.body.textContent).toContain("Review status: needs_revision")
      expect(doc.body.textContent?.includes("Original target changed")).toBe(state === "stale")
    }
    const overview = await zip.file("offline/reports/artifact-1.html")!.async("string")
    expect(overview).toContain("Sibling correction only")
    expect(overview).toContain("Overview correction only")
    const retained = JSON.parse(await zip.file("workspace.json")!.async("string")).workspace.snapshot.generatedArtifacts[0]
    expect(JSON.stringify(retained.data)).toBe(JSON.stringify(artifact.data))
    expect(JSON.stringify(retained.reviewMetadata)).toBe(JSON.stringify(artifact.reviewMetadata))
    expect(retained.content).toBe(artifact.content)
    expect(JSON.stringify(bundle)).toBe(original)
  })

  it("rejects an embedded Chatbook with unselected content even when outer hashes match", async () => {
    const bundle = portableFixture()
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const outer = await JSZip.loadAsync(await readBlobBytes(blob))
    const inner = await JSZip.loadAsync(await outer.file("chatbook.zip")!.async("uint8array"))
    const inventory = JSON.parse(await inner.file("manifest.json")!.async("string"))
    inventory.content_items.push({ type: "chat", id: "private-chat" })
    inner.file("manifest.json", JSON.stringify(inventory))
    const changed = await inner.generateAsync({ type: "uint8array" })
    outer.file("chatbook.zip", changed)
    const manifest = JSON.parse(await outer.file("research-pack.json")!.async("string"))
    Object.assign(manifest.files.find((file: { path: string }) => file.path === "chatbook.zip"), { bytes: changed.length, sha256: await sha256Bytes(changed) })
    outer.file("research-pack.json", JSON.stringify(manifest))
    await expect(parseCompleteResearchPack(new File([await outer.generateAsync({ type: "arraybuffer" })], "bad.zip"))).rejects.toThrow(/inventory|selection/i)
  })

  it("resolves offline chat citations to bundled originals", async () => {
    const bundle = portableFixture()
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const html = await zip.file("offline/chat.html")!.async("string")
    const href = /href="([^"]+#page=352)"/.exec(html)![1]
    const target = new URL(href, "https://offline.test/offline/chat.html")
    expect(zip.file(target.pathname.slice(1))).not.toBeNull()
  })

  it.each(["live", "restored"])("links every PDF page in %s chat citations to the exact bundled original", async mode => {
    const bundle = portableFixture()
    const source = { name: "PDF", type: "pdf", pageContent: "Exact quote across pages", metadata: {
      media_id: 1, page_number: 871, citation_index: 6, chunk_id: "chunk-2843",
      page_spans: [
        { page_number: 871, start_char: 100, end_char: 120, printed_page_label: "838" },
        { page_number: 872, start_char: 122, end_char: 140, printed_page_label: "839" }
      ]
    } }
    bundle.workspace.chatSession!.messages[0].sources = mode === "live" ? [source]
      : restoreWorkspaceRagSources(JSON.parse(JSON.stringify(projectWorkspaceRagSources([source]))))
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const document = new DOMParser().parseFromString(await zip.file("offline/chat.html")!.async("string"), "text/html")
    const links = Array.from(document.querySelectorAll("a"))
    expect(links.map(link => link.textContent)).toEqual(["PDF page 871 (printed 838)", "PDF page 872 (printed 839)"])
    expect(document.querySelector("blockquote")?.textContent).toBe(source.pageContent)
    for (const [index, link] of links.entries()) {
      const target = new URL(link.getAttribute("href")!, "https://offline.test/offline/chat.html")
      expect(target.hash).toBe(`#page=${871 + index}`)
      expect(await zip.file(target.pathname.slice(1))!.async("uint8array")).toEqual(pdf)
    }
    expect((await parseCompleteResearchPack(new File([blob], "complete.zip")))?.bundle).toEqual(JSON.parse(JSON.stringify(bundle)))
  })

  it("keeps legacy fallback for malformed chat spans without linking unbundled media or interpreting HTML", async () => {
    const bundle = portableFixture()
    const source = { name: "PDF", pageContent: "<script>untrusted excerpt</script>", metadata: {
      media_id: 1, page_number: 871, printed_page_label: '<img src=x onerror="alert(1)">',
      page_spans: [{ page_number: 872, start_char: 140, end_char: 100 }]
    } }
    bundle.workspace.chatSession!.messages[0].sources = [source, { ...source, metadata: {
      media_id: 999, page_number: 872,
      page_spans: [{ page_number: 872, start_char: 100, end_char: 140 }]
    } }]
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const zip = await JSZip.loadAsync(await readBlobBytes(blob))
    const document = new DOMParser().parseFromString(await zip.file("offline/chat.html")!.async("string"), "text/html")
    expect(Array.from(document.querySelectorAll("a")).map(link => link.getAttribute("href"))).toEqual(["sources/media-1.pdf#page=871"])
    expect(document.querySelector("a")?.textContent).toBe(`PDF page 871 (printed ${source.metadata.printed_page_label})`)
    expect(document.querySelector("blockquote")?.textContent).toBe(source.pageContent)
    expect(document.querySelector("script, img")).toBeNull()
  })

  it.each(["file", "inventory"])("rejects nested account restoration via %s", async mode => {
    const bundle = portableFixture()
    const blob = await buildCompleteResearchPack({ bundle, chatbook: await chatbook(), notes: [bundle.workspace.snapshot.currentNote], sourceWorkspaceId: "old" })
    const outer = await JSZip.loadAsync(await readBlobBytes(blob))
    const inner = await JSZip.loadAsync(await outer.file("chatbook.zip")!.async("uint8array"))
    if (mode === "file") inner.file("json/account_settings.json", JSON.stringify({ overrides: { custom: "untrusted" } }))
    else {
      const inventory = JSON.parse(await inner.file("manifest.json")!.async("string"))
      inventory.account_inventory_summary = { counts: { account_profiles: 1, account_settings: 1 } }
      inner.file("manifest.json", JSON.stringify(inventory))
    }
    const changed = await inner.generateAsync({ type: "uint8array" })
    outer.file("chatbook.zip", changed)
    const manifest = JSON.parse(await outer.file("research-pack.json")!.async("string"))
    Object.assign(manifest.files.find((file: { path: string }) => file.path === "chatbook.zip"), { bytes: changed.length, sha256: await sha256Bytes(changed) })
    outer.file("research-pack.json", JSON.stringify(manifest))
    await expect(parseCompleteResearchPack(new File([await outer.generateAsync({ type: "arraybuffer" })], "bad.zip"))).rejects.toThrow(/account/i)
  })

})
