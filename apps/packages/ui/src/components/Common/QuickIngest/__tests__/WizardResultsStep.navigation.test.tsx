// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest"
import { render, screen, fireEvent, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import React from "react"
import type { WizardResultItem } from "../types"
import { extractCompletedIngestJobWarning } from "@/services/tldw/ingest-job-results"

const wizardHarness = vi.hoisted(() => ({
  results: [] as WizardResultItem[],
  queueItems: [] as any[],
  reset: vi.fn(),
}))

const sessionHarness = vi.hoisted(() => ({
  tracking: undefined as any,
}))

const capabilitiesHarness = vi.hoisted(() => ({
  capabilities: { hasKnowledgeQaMediaScope: false } as any,
  loading: false,
  refresh: vi.fn(),
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, opts?: any) => {
      if (typeof opts === "string") return opts
      const value = opts?.defaultValue ?? key
      return value.replace(/\{\{(\w+)\}\}/g, (_match: string, token: string) =>
        opts?.[token] == null ? `{{${token}}}` : String(opts[token])
      )
    },
  }),
}))

vi.mock("../IngestWizardContext", () => ({
  useIngestWizard: () => ({
    state: {
      results: wizardHarness.results,
      queueItems: wizardHarness.queueItems,
      presetConfig: { common: { perform_chunking: true } },
      processingState: { elapsed: 10 },
    },
    reset: wizardHarness.reset,
  }),
}))

vi.mock("@/store/quick-ingest-session", () => ({
  useQuickIngestSessionStore: (selector: any) =>
    selector({
      session: sessionHarness.tracking
        ? { tracking: sessionHarness.tracking }
        : null,
    }),
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: capabilitiesHarness.capabilities,
    loading: capabilitiesHarness.loading,
    refresh: capabilitiesHarness.refresh,
  }),
}))

import { WizardResultsStep } from "../WizardResultsStep"

describe("WizardResultsStep navigation buttons", () => {
  it("offers a new attempt only for its confirmed cancelled source, separately from failed-source retries", () => {
    const start = vi.fn()
    const retry = vi.fn()
    wizardHarness.results = [
      { id: "confirmed", type: "pdf", status: "error", outcome: "cancelled", cancellationConfirmed: true },
      { id: "unconfirmed", type: "pdf", status: "error", outcome: "cancelled" },
      { id: "failed", type: "pdf", status: "error", outcome: "failed", error: "Network error" },
    ]
    wizardHarness.queueItems = wizardHarness.results.map(({ id }) => ({
      id, url: `https://example.org/${id}.pdf`, validation: { valid: true },
    }))
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onStartNewAttempt={start} onRetryItems={retry} />)
    const cancelled = within(screen.getByRole("region", { name: "Cancelled items" }))
    fireEvent.click(cancelled.getByRole("button", { name: /Start a new attempt/ }))
    expect(start).toHaveBeenCalledWith("confirmed")
    fireEvent.click(screen.getByRole("button", { name: "Retry failed source" }))
    expect(retry).toHaveBeenCalledWith(["failed"], undefined)
  })

  it("opens the one newly saved source from the WebUI footer and keeps secondary actions collapsed", () => {
    const openMedia = vi.fn()
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onOpenMedia={openMedia} onSearchKnowledge={vi.fn()} />)
    expect(screen.getByRole("heading", { name: "1 saved to Media" })).toBeVisible()
    const footer = within(screen.getByRole("group", { name: "Result actions" }))
    fireEvent.click(footer.getByRole("button", { name: "Open in Media" }))
    expect(openMedia).toHaveBeenCalledWith(wizardHarness.results[0])
    expect(screen.getByText("Ask added items").closest("details")).not.toHaveAttribute("open")
    expect(screen.queryByText("Knowledge readiness unconfirmed")).toBeNull()
  })

  it("retries only recoverable failed sources and counts all outcomes in a mixed WebUI import", () => {
    const retry = vi.fn()
    wizardHarness.results.push(
      { id: "failed", type: "web", url: "https://example.com", status: "error", error: "Timed out", outcome: "failed" },
      { id: "skip", type: "pdf", status: "ok", outcome: "skipped", mediaId: 55, message: "Already in library" },
      { id: "extract", type: "pdf", status: "ok", persisted: false },
    )
    wizardHarness.queueItems = [
      { id: "failed", url: "https://example.com", validation: { valid: true } },
      { id: "duplicate", url: "https://example.com", validation: { valid: true } },
    ]
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onRetryItems={retry} />)
    expect(screen.getByRole("heading", { name: "1 saved to Media" })).toBeVisible()
    expect(screen.getByText("1 extracted · 1 failed · 2 skipped")).toBeVisible()
    const repeat = screen.getByText("Repeated in this import")
    expect(repeat).toBeVisible()
    expect(screen.getByText("Already in Media")).toBeVisible()
    const failureRegion = screen.getByRole("region", { name: "Error items" })
    expect(failureRegion.compareDocumentPosition(repeat) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Retry failed source" }))
    expect(retry).toHaveBeenCalledWith(["failed"], undefined)
  })

  it("opens the WebUI batch review with newly saved identities", () => {
    const review = vi.fn()
    wizardHarness.results.push({ id: "second", type: "pdf", status: "ok", mediaId: 8 })
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onReviewSavedItems={review} />)
    fireEvent.click(screen.getByRole("button", { name: "Review 2 saved sources" }))
    expect(review).toHaveBeenCalledWith([42, 8])
  })

  it("shows account unlock instructions outside the details and keeps resubmission unavailable", () => {
    const url = "https://example.org/article"
    wizardHarness.results = [{
      id: "locked", type: "html", url, status: "error", outcome: "submit_failed", error: "Locked",
      data: { code: "account_locked", plan_setup_http_status: 423 },
    }]
    wizardHarness.queueItems = [{ id: "locked", url, validation: { valid: true } }]
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onRetryItems={vi.fn()} onCorrectItems={vi.fn()} />)

    const instructions = screen.getByText(/use the unlock link in your email, then sign in again/i)
    expect(instructions.closest("details")).toBeNull()
    expect(screen.queryByRole("button", { name: /retry failed source|start a new attempt|edit link/i })).toBeNull()
  })

  it("offers the source repair action for a structured HTTP rejection with arbitrary detail", () => {
    const correct = vi.fn()
    const url = "https://example.org/archive"
    wizardHarness.results = [{ id: "rejected", type: "html", url, status: "error", error: "The archive rejected this link.", httpStatus: 422 }]
    wizardHarness.queueItems = [{ id: "rejected", url, validation: { valid: true } }]
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onRetryItems={vi.fn()} onCorrectItems={correct} />)
    expect(screen.queryByRole("button", { name: "Retry failed source" })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Edit link" }))
    expect(correct).toHaveBeenCalledWith(["rejected"], true)
  })

  it("reports each local write outcome and keeps the extraction available after a failed write", () => {
    setSinglePdfResult({ title: "Field notes", mediaId: null, persisted: false, data: { content: "Along the coast" } })
    const retry = vi.fn()
    const props = { oneScreen: true, onClose: vi.fn() }
    const { rerender } = render(<WizardResultsStep {...props} reviewDrafts={{ status: "pending" }} />)
    expect(screen.getByRole("heading", { name: "Creating review drafts…" })).toBeVisible()
    expect(screen.queryByRole("button", { name: "Open drafts" })).toBeNull()
    rerender(<WizardResultsStep {...props} reviewDrafts={{ status: "empty" }} />)
    expect(screen.getByRole("heading", { name: "No review drafts created" })).toBeVisible()
    rerender(<WizardResultsStep {...props} reviewDrafts={{ status: "failed", onRetry: retry }} />)
    expect(screen.getByRole("heading", { name: "Review drafts couldn’t be saved" })).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "View text for Field notes" }))
    expect(screen.getByText("Along the coast")).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Back to results" }))
    fireEvent.click(screen.getByRole("button", { name: "Retry saving drafts" }))
    expect(retry).toHaveBeenCalledTimes(1)
    rerender(<WizardResultsStep {...props} reviewDrafts={{ status: "pending" }} />)
    expect(screen.getByRole("heading", { name: "Creating review drafts…" })).toHaveFocus()
  })

  it("reads and copies the exact extracted transcript and returns focus to the receipt action", async () => {
    const transcript = "  Opening line\r\n\n<think>quoted markup</think>\nClosing line  "
    userEvent.setup()
    setSinglePdfResult({ mediaId: null, persisted: false, data: { results: [{ content: [], transcript, summary: "A summary" }] } })
    render(<WizardResultsStep oneScreen onClose={vi.fn()} />)

    const open = within(screen.getByRole("group", { name: "Result actions" })).getByRole("button", { name: "View extracted text" })
    fireEvent.click(open)
    expect(screen.getByRole("heading", { name: "Extracted text" })).toHaveFocus()
    expect(screen.getByRole("region", { name: "Extracted text" }).querySelector("pre")?.textContent).toBe(transcript)
    fireEvent.click(screen.getByRole("button", { name: "Copy text" }))
    expect(await screen.findByText("Text copied.")).toBeVisible()
    expect(await navigator.clipboard.readText()).toBe(transcript)
    fireEvent.click(screen.getByRole("button", { name: "Back to results" }))
    expect(open).toHaveFocus()
  })

  it("keeps batch previews with their source, including warnings, and explains empty and unavailable output", () => {
    wizardHarness.results = [
      { id: "one", type: "html", title: "First link", status: "ok", data: { articles: [
        { url: "https://example.com/a", title: "A", content: "First article" },
        { url: "https://example.com/b", title: "B", content: "" },
        { url: "https://example.com/c", title: "C", content: " Third article " },
      ] } },
      { id: "two", type: "audio", title: "Recording", status: "ok", warning: "Partial result", data: { result: { transcription: "Second transcript" } } },
      { id: "three", type: "pdf", title: "Empty PDF", status: "ok", data: { results: [{ content: "  ", analysis_content: "Model analysis" }] } },
      { id: "four", type: "pdf", title: "Unavailable PDF", status: "ok" },
      { id: "saved", type: "pdf", title: "Saved PDF", status: "ok", mediaId: 7, data: { content: "In Media" } },
    ]
    render(<WizardResultsStep oneScreen onClose={vi.fn()} />)
    expect(screen.getAllByRole("button", { name: /View text/ })).toHaveLength(2)
    expect(screen.getByText("No readable text was returned for this source.")).toBeVisible()
    expect(screen.getByText("Extracted text is unavailable in this receipt.")).toBeVisible()
    for (const [name, content] of [["First link", "First article\n\n Third article "], ["Recording", "Second transcript"]]) {
      const open = screen.getByRole("button", { name: `View text for ${name}` })
      fireEvent.click(open)
      expect(screen.getByRole("region", { name: "Extracted text" }).querySelector("pre")?.textContent).toBe(content)
      fireEvent.keyDown(screen.getByRole("heading", { name: "Extracted text" }), { key: "Escape" })
      expect(open).toHaveFocus()
    }
  })

  it("keeps extracted text available for manual copy when the clipboard rejects a write", async () => {
    userEvent.setup()
    vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(new Error("Denied"))
    setSinglePdfResult({ mediaId: null, persisted: false, data: { content: "Readable text" } })
    render(<WizardResultsStep oneScreen onClose={vi.fn()} />)
    fireEvent.click(screen.getByRole("button", { name: "View extracted text" }))
    fireEvent.click(screen.getByRole("button", { name: "Copy text" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Select the text and copy it manually.")
    expect(screen.getByText("Readable text")).toBeVisible()
    expect(screen.queryByText("Text copied.")).toBeNull()
  })

  it("reads the returned segment text when an audio result only contains timed segments", () => {
    setSinglePdfResult({ type: "audio", mediaId: null, data: { segments: [
      { start: 0, text: " First speaker" }, { start: 2, text: "Second speaker " },
    ] } })
    render(<WizardResultsStep oneScreen onClose={vi.fn()} />)
    fireEvent.click(screen.getByRole("button", { name: "View extracted text" }))
    expect(screen.getByRole("region", { name: "Extracted text" }).querySelector("pre")?.textContent).toBe(" First speaker\nSecond speaker ")
  })

  it("identifies a web extraction by its returned article title and submitted URL", () => {
    const url = "https://source.test/survey"
    wizardHarness.results = [{ id: "survey", type: "html", url, status: "ok", data: { articles: [
      { url: url + "/appendix", title: "Appendix", content: "Appendix text" },
      { url, title: "River survey field notes", content: "Observations" },
    ] } }]
    render(<WizardResultsStep oneScreen onClose={vi.fn()} />)
    fireEvent.click(screen.getByRole("button", { name: "View extracted text" }))
    const viewer = within(screen.getByRole("region", { name: "Extracted text" }))
    expect(viewer.getByText("River survey field notes")).toBeVisible()
    expect(viewer.getByText(url)).toBeVisible()
  })

  it("offers Open drafts only with a confirmed draft handoff", () => {
    const open = vi.fn()
    setSinglePdfResult({ mediaId: undefined, persisted: false })
    const { rerender } = render(<WizardResultsStep oneScreen onClose={vi.fn()} />)
    expect(screen.getByRole("heading", { name: "1 extracted" })).toBeVisible()
    expect(screen.queryByRole("button", { name: "Open drafts" })).toBeNull()
    rerender(<WizardResultsStep oneScreen onClose={vi.fn()} reviewDrafts={{ status: "saved", count: 1, onOpen: open }} />)
    expect(screen.getByRole("heading", { name: "1 draft ready for review" })).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Open drafts" }))
    expect(open).toHaveBeenCalledOnce()
  })

  it("keeps confirmed drafts reachable when another source can be retried", () => {
    const open = vi.fn()
    setSinglePdfResult({ mediaId: undefined })
    wizardHarness.results.push({ id: "failed", type: "web", status: "error", error: "Timed out" })
    wizardHarness.queueItems = [{ id: "failed", url: "https://example.com", validation: { valid: true } }]
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onRetryItems={vi.fn()}
      reviewDrafts={{ status: "saved", count: 1, onOpen: open }} />)
    expect(screen.getByRole("button", { name: "Retry failed source" })).toBeVisible()
    fireEvent.click(screen.getByText("More actions"))
    fireEvent.click(screen.getByText("Open drafts"))
    expect(open).toHaveBeenCalledOnce()
  })

  it.each([1, 2])("labels and opens exactly %s saved items", count => {
    setSinglePdfResult({ mediaId: 42, persisted: true })
    wizardHarness.results = Array.from({ length: count }, (_, index) => ({ ...wizardHarness.results[0], id: `saved-${index}`, mediaId: 42 + index }))
    const onReviewSavedItems = vi.fn()
    render(<WizardResultsStep onClose={vi.fn()} onReviewSavedItems={onReviewSavedItems} />)
    const label = count === 1 ? "Review this 1 saved item" : "Review these 2 saved items"
    fireEvent.click(screen.getByRole("button", { name: label }))
    expect(onReviewSavedItems).toHaveBeenCalledWith(count === 1 ? [42] : [42, 43])
  })

  it("labels and opens exactly 3 saved items", () => {
    setSinglePdfResult({ mediaId: 42, persisted: true })
    wizardHarness.results = Array.from({ length: 3 }, (_, index) => ({ ...wizardHarness.results[0], id: `saved-${index}`, mediaId: 42 + index }))
    const onReviewSavedItems = vi.fn()
    render(<WizardResultsStep onClose={vi.fn()} onReviewSavedItems={onReviewSavedItems} />)
    fireEvent.click(screen.getByRole("button", { name: "Review these 3 saved items" }))
    expect(onReviewSavedItems).toHaveBeenCalledWith([42, 43, 44])
  })

  it("shows saved warnings separately from clean success while keeping source navigation", () => {
    setSinglePdfResult({ warning: "Analysis failed for chunk 1" })
    const onOpenMedia = vi.fn()
    const onOpenWorkspace = vi.fn()
    render(<WizardResultsStep onClose={vi.fn()} onOpenMedia={onOpenMedia} onOpenWorkspace={onOpenWorkspace} onSearchKnowledge={vi.fn()} />)
    const warnings = screen.getByRole("region", { name: "Items saved with warnings" })
    expect(within(warnings).getByText("Analysis failed for chunk 1")).toBeVisible()
    expect(screen.queryByRole("region", { name: "Completed items" })).toBeNull()
    expect(screen.getByText(/1 succeeded \(1 saved\).*0 failed/)).toBeVisible()
    expect(screen.queryByRole("button", { name: /retry/i })).toBeNull()
    fireEvent.click(
      within(warnings).getByRole("button", { name: /open .* media/i })
    )
    expect(onOpenMedia).toHaveBeenCalledWith(
      expect.objectContaining({ mediaId: 42 })
    )
    fireEvent.click(
      screen.getByRole("button", { name: "Open in Document Workspace" })
    )
    expect(onOpenWorkspace).toHaveBeenCalledWith(
      expect.objectContaining({ mediaId: 42 })
    )
    expect(
      screen.getByRole("button", { name: "Ask added items" }),
    ).toBeVisible()
  })

  it("keeps saved warnings, unknown failures, and cancelled items separate in a mixed batch", () => {
    setSinglePdfResult({ warning: "Analysis failed" })
    wizardHarness.results.push(
      { id: "failed", status: "error", outcome: "failed", error: "Unrecognized failure", type: "pdf" },
      { id: "cancelled", status: "error", outcome: "cancelled", error: "Cancelled by user", type: "pdf" },
    )
    render(<WizardResultsStep onClose={vi.fn()} onRetryItems={vi.fn()} />)
    expect(screen.getByText(/1 succeeded \(1 saved\).*1 failed.*1 cancelled/)).toBeVisible()
    expect(screen.queryByRole("button", { name: /retry/i })).toBeNull()
  })

  it("keeps unsaved analysis separate from saved continuation and Knowledge search", () => {
    setSinglePdfResult({ mediaId: undefined, persisted: false, warning: "Analysis warning" })
    render(<WizardResultsStep onClose={vi.fn()} onSearchKnowledge={vi.fn()} onReviewSavedItems={vi.fn()} />)
    expect(screen.getByText("Extracted content; not saved")).toBeVisible()
    expect(screen.queryByRole("button", { name: /Search.*Knowledge|Review.*saved items?/ })).toBeNull()
    expect(screen.queryByRole("region", { name: "Items saved with warnings" })).toBeNull()
  })

  it("accounts for every excluded input and shows readiness only with affirmative evidence", () => {
    wizardHarness.queueItems = [
      { id: "test-1", url: "https://source.test/a", validation: { valid: true } },
      { id: "duplicate", url: "https://source.test/a", validation: { valid: true } },
      { id: "invalid", url: "bad", validation: { valid: false, errors: ["Invalid URL format"] } },
      { id: "unselected", url: "https://source.test/b", validation: { valid: true }, conferenceOverride: { selected: false } },
    ]
    render(<WizardResultsStep onClose={vi.fn()} />)
    expect(screen.getByText(/4 added.*3 excluded.*1 succeeded.*1 saved.*0 failed.*0 cancelled/)).toBeVisible()
    expect(screen.getByText("Invalid URL format")).toBeVisible()
    expect(screen.getByText("Knowledge readiness unconfirmed")).toBeVisible()
    expect(screen.queryByText("Ready for Knowledge")).toBeNull()
  })

  it("shows explicit configuration recovery for nonretryable failures", () => {
    wizardHarness.results = [{ id: "auth", status: "error", type: "pdf", error: "Unauthorized 401" }]
    const onCorrectItems = vi.fn()
    render(<WizardResultsStep onClose={vi.fn()} onCorrectItems={onCorrectItems} />)
    fireEvent.click(screen.getByRole("button", { name: /Correct.*auth/ }))
    expect(onCorrectItems).toHaveBeenCalledWith(["auth"])
  })

  it("offers settings for configuration failures and preserves wait guidance for a full job queue", () => {
    wizardHarness.results = [
      { id: "settings", status: "error", type: "web", error: "Unauthorized 401" },
      { id: "language", status: "error", type: "audio", error: "HTTP 422: invalid transcription model" },
      { id: "queue", status: "error", type: "web", error: "Maximum concurrent jobs reached" },
    ]
    wizardHarness.queueItems = wizardHarness.results.map(item => ({
      id: item.id, kind: "url", url: "https://source.test/" + item.id, validation: { valid: true },
    }))
    const onCorrectItems = vi.fn()
    render(<WizardResultsStep oneScreen onClose={vi.fn()} onCorrectItems={onCorrectItems} />)
    expect(screen.queryByRole("button", { name: "Edit settings for settings" })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Edit settings for language" }))
    expect(onCorrectItems).toHaveBeenCalledWith(["language"])
    expect(screen.queryByRole("button", { name: /settings for queue/i })).toBeNull()
  })

  it.each([
    "Daily ingestion size budget exceeded.",
    "HTTP 429: Daily ingestion size budget exceeded.",
  ])("offers a manual daily upload recovery for %s", error => {
    wizardHarness.results = [{ id: "quota", title: "quota.txt", type: "document", status: "error", outcome: "failed", error }]
    wizardHarness.queueItems = [{ id: "quota", kind: "file", file: new File(["content"], "quota.txt", { type: "text/plain" }), detectedType: "document", icon: "FileText", fileSize: 7, validation: { valid: true } }]
    const onRetryItems = vi.fn()
    render(<WizardResultsStep onClose={vi.fn()} onRetryItems={onRetryItems} />)
    expect(screen.getByText("Daily upload limit")).toBeVisible()
    expect(screen.getByText(/administrator/)).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Retry quota.txt" }))
    expect(onRetryItems).toHaveBeenCalledWith(["quota"])
  })

  it.each(["missing file", "invalid input", "cancelled"])("does not bypass %s when offering daily upload recovery", boundary => {
    wizardHarness.results = [{ id: "quota", title: "quota.txt", type: "document", status: "error", outcome: boundary === "cancelled" ? "cancelled" : "failed", error: "Daily ingestion size budget exceeded." }]
    wizardHarness.queueItems = [{ id: "quota", kind: "file", file: boundary === "missing file" ? undefined : new File(["content"], "quota.txt"), detectedType: "document", icon: "FileText", fileSize: 7, validation: { valid: boundary !== "invalid input" } }]
    render(<WizardResultsStep onClose={vi.fn()} onRetryItems={vi.fn()} />)
    expect(screen.queryByRole("button", { name: /retry/i })).toBeNull()
  })

  const setSinglePdfResult = (overrides: Partial<WizardResultItem> = {}) => {
    wizardHarness.results = [
      {
        id: "test-1",
        status: "ok" as const,
        type: "pdf",
        title: "My Test PDF",
        mediaId: 42,
        persisted: true,
        ...overrides,
      },
    ]
  }

  beforeEach(() => {
    wizardHarness.queueItems = []
    wizardHarness.reset.mockReset()
    sessionHarness.tracking = undefined
    capabilitiesHarness.capabilities = { hasKnowledgeQaMediaScope: false }
    capabilitiesHarness.loading = false
    capabilitiesHarness.refresh.mockReset()
    setSinglePdfResult()
  })

  it("renders Ask added items button when onSearchKnowledge is provided", () => {
    const onSearchKnowledge = vi.fn()
    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onSearchKnowledge={onSearchKnowledge}
      />
    )
    const btn = screen.getByText("Ask added items")
    expect(btn).toBeTruthy()
    fireEvent.click(btn)
    expect(onSearchKnowledge).toHaveBeenCalledWith([42])
  })

  it("renders Open in Document Workspace button when onOpenWorkspace provided and PDF ingested", () => {
    const onOpenWorkspace = vi.fn()
    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onOpenWorkspace={onOpenWorkspace}
      />
    )
    const btn = screen.getByText("Open in Document Workspace")
    expect(btn).toBeTruthy()
    fireEvent.click(btn)
    expect(onOpenWorkspace).toHaveBeenCalledTimes(1)
    expect(onOpenWorkspace).toHaveBeenCalledWith(
      expect.objectContaining({ type: "pdf", mediaId: 42 })
    )
  })

  it("renders Open in Media for persisted results when onOpenMedia is provided", () => {
    const onOpenMedia = vi.fn()
    setSinglePdfResult({ mediaId: 42, persisted: true })
    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onOpenMedia={onOpenMedia}
      />
    )

    const completedSection = screen.getByRole("region", { name: "Completed items" })
    const btn = within(completedSection).getByRole("button", {
      name: /open/i,
    })
    fireEvent.click(btn)

    expect(onOpenMedia).toHaveBeenCalledTimes(1)
    expect(onOpenMedia).toHaveBeenCalledWith(
      expect.objectContaining({ mediaId: 42, persisted: true })
    )
  })

  it("does not render Open in Media for unpersisted results without mediaId", () => {
    setSinglePdfResult({ mediaId: null, persisted: false })
    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onOpenMedia={vi.fn()}
      />
    )

    const completedSection = screen.getByRole("region", { name: "Completed items" })
    expect(
      within(completedSection).queryByRole("button", { name: /open/i })
    ).toBeNull()
  })

  it("renders Open in Media for completed URL results with a mediaId", () => {
    const onOpenMedia = vi.fn()
    setSinglePdfResult({
      type: "html",
      title: "Captured article",
      mediaId: "url-media-42",
      persisted: false,
    })

    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onOpenMedia={onOpenMedia}
      />
    )

    const completedSection = screen.getByRole("region", { name: "Completed items" })
    fireEvent.click(
      within(completedSection).getByRole("button", { name: /open .* media/i })
    )

    expect(onOpenMedia).toHaveBeenCalledWith(
      expect.objectContaining({ mediaId: "url-media-42" })
    )
  })

  it("does not render Remove for errors when no real remove callback exists", () => {
    wizardHarness.results = [
      {
        id: "err-1",
        status: "error",
        outcome: "failed",
        error: "Network failed",
        url: "https://example.com",
        type: "web",
      },
    ]

    render(<WizardResultsStep onClose={vi.fn()} />)

    expect(screen.queryByRole("button", { name: /remove/i })).toBeNull()
  })

  it.each([
    ["source_access_denied", "Access blocked", false],
    ["empty_extraction", "No content", false],
    ["extraction_timeout", "Timeout", true],
    ["extraction_failed", "Error", false]
  ] as const)(
    "uses confirmed %s extraction status for guidance and Retry",
    (code, label, retryable) => {
      const onRetryItems = vi.fn()
      wizardHarness.results = [
        {
          id: "article",
          type: "web",
          status: "error",
          outcome: "failed",
          url: "https://example.com/article",
          error: "Failed to extract article",
          data: { extraction_failures: [{ code }] }
        }
      ]
      wizardHarness.queueItems = [{ id: "article", kind: "url", url: "https://example.com/article", detectedType: "web", icon: "Globe", fileSize: 0, validation: { valid: true } }]
      render(
        <WizardResultsStep onClose={vi.fn()} onRetryItems={onRetryItems} />
      )
      expect(screen.getAllByText(new RegExp(label)).length).toBeGreaterThan(0)
      const retryButtons = screen.queryAllByRole("button", { name: /retry/i })
      expect(retryButtons.length > 0).toBe(retryable)
      if (retryable) {
        fireEvent.click(retryButtons[0])
        expect(onRetryItems).toHaveBeenCalledWith(["article"], undefined)
      }
    }
  )

  it("names the sources whose extraction failed", () => {
    wizardHarness.results = [{
      id: "crawl", type: "web", status: "error", outcome: "failed",
      url: "https://example.com/docs", error: "Failed to extract article",
      data: { extraction_failures: [
        { code: "empty_extraction", source: "example.com/docs/a" },
        { code: "empty_extraction", source: "example.com/…ong-path-tail" },
      ] },
    }]
    render(<WizardResultsStep onClose={vi.fn()} />)
    expect(screen.getByText(/example\.com\/docs\/a, example\.com\/…ong-path-tail/)).toBeTruthy()
  })

  it("caps the listed failed sources and counts the rest", () => {
    wizardHarness.results = [{
      id: "crawl", type: "web", status: "error", outcome: "failed",
      url: "https://example.com/docs", error: "Failed to extract article",
      data: { extraction_failures: Array.from({ length: 7 }, (_, index) => (
        { code: "empty_extraction", source: `example.com/p${index}` }
      )) },
    }]
    render(<WizardResultsStep onClose={vi.fn()} />)
    expect(screen.getByText(/example\.com\/p4 \(\+2 more\)/)).toBeTruthy()
    expect(screen.queryByText(/example\.com\/p5/)).toBeNull()
  })

  it("describes local skipped duplicates as already queued", () => {
    wizardHarness.results = [
      {
        id: "skipped-local-1",
        status: "ok",
        outcome: "skipped",
        message: "Duplicate URL",
        url: "https://example.com",
        type: "web",
      },
    ]

    render(<WizardResultsStep onClose={vi.fn()} />)

    expect(screen.getByText(/already queued/i)).toBeTruthy()
  })

  it("describes backend skipped duplicates as already in library with overwrite recovery", () => {
    wizardHarness.results = [
      {
        id: "skipped-library-1",
        status: "ok",
        outcome: "skipped",
        message: "This item already exists in your library. Use the \u2018Deep\u2019 preset to overwrite.",
        url: "https://example.com",
        type: "web",
      },
    ]

    render(<WizardResultsStep onClose={vi.fn()} />)

    expect(screen.getByText(/already in library/i)).toBeTruthy()
    expect(screen.getByText(/overwrite existing/i)).toBeTruthy()
  })

  it("explains skipped analysis and opens the existing Media item", () => {
    const warning = "Analysis skipped because this item is already in your library."
    const data = {
      status: "Skipped",
      media_id: 42,
      db_message: "Media already exists. Overwrite not enabled.",
      warnings: [warning],
    }
    setSinglePdfResult({
      outcome: "skipped",
      mediaId: 42,
      data,
      warning: extractCompletedIngestJobWarning(data),
    })
    const onOpenMedia = vi.fn()
    render(<WizardResultsStep onClose={vi.fn()} onOpenMedia={onOpenMedia} />)

    expect(screen.getByText(warning)).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: /open .* in media/i }))
    expect(onOpenMedia).toHaveBeenCalledWith(expect.objectContaining({ mediaId: 42 }))
  })

  it("does not render Open in Document Workspace when the original file was not persisted", () => {
    setSinglePdfResult({ persisted: false })
    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onOpenWorkspace={vi.fn()}
      />
    )

    expect(screen.queryByText("Open in Document Workspace")).toBeNull()
  })

  it("does not render navigation buttons when callbacks are not provided", () => {
    render(<WizardResultsStep onClose={vi.fn()} />)
    expect(screen.queryByText("Ask added items")).toBeNull()
    expect(screen.queryByText("Open in Document Workspace")).toBeNull()
  })

  it("groups conference outcomes and opens the durable collection", () => {
    const onOpenCollection = vi.fn()
    wizardHarness.results = [
      {
        id: "ok-1",
        status: "ok" as const,
        type: "video",
        title: "Opening Keynote",
        mediaId: 101,
        collectionItemId: "11",
      } as any,
      {
        id: "skip-1",
        status: "ok" as const,
        outcome: "skipped",
        type: "video",
        title: "Existing Talk",
        mediaId: 102,
        collectionItemId: "12",
      } as any,
      {
        id: "submit-1",
        status: "error" as const,
        outcome: "submit_failed",
        type: "video",
        url: "https://example.com/submit",
        title: "Submit Blocked",
        error: "Queue unavailable",
        collectionItemId: "13",
      } as any,
      {
        id: "failed-1",
        status: "error" as const,
        outcome: "failed",
        type: "video",
        url: "https://example.com/fail",
        title: "Bad Video",
        error: "Download failed",
        collectionItemId: "14",
        retryAttempt: 2,
      } as any,
      {
        id: "cancel-1",
        status: "error" as const,
        outcome: "cancelled",
        type: "video",
        url: "https://example.com/cancel",
        title: "Cancelled Talk",
        error: "Cancelled by user",
        collectionItemId: "15",
      } as any,
    ]
    sessionHarness.tracking = {
      mode: "webui-direct",
      collectionId: "7",
      plannedItemIds: ["11", "12", "13", "14", "15"],
      durableMode: "durable_collection",
      startedAt: "2026-05-16T12:00:00Z",
    }

    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onOpenCollection={onOpenCollection}
      />
    )

    expect(screen.getByText("Succeeded (1)")).toBeTruthy()
    expect(screen.getByText("Skipped existing (1)")).toBeTruthy()
    expect(screen.getByText("Not submitted (1)")).toBeTruthy()
    expect(screen.getByText("Failed during processing (1)")).toBeTruthy()
    expect(screen.getByText("Cancelled (1)")).toBeTruthy()

    fireEvent.click(
      screen.getByRole("button", { name: "Open collection 7" })
    )
    expect(onOpenCollection).toHaveBeenCalledWith("7")
  })

  it("only exposes Ask this collection when media-scope QA is supported and collection content is ready", () => {
    const onSearchKnowledge = vi.fn()
    capabilitiesHarness.capabilities = { hasKnowledgeQaMediaScope: true }
    sessionHarness.tracking = {
      mode: "webui-direct",
      collectionId: "7",
      plannedItemIds: ["11"],
      durableMode: "durable_collection",
      startedAt: "2026-05-16T12:00:00Z",
    }
    setSinglePdfResult({
      type: "video",
      mediaId: 101,
      persisted: true,
      collectionItemId: "11",
    } as any)

    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onSearchKnowledge={onSearchKnowledge}
      />
    )

    const askButton = screen.getByRole("button", {
      name: "Ask this collection",
    })
    fireEvent.click(askButton)
    expect(onSearchKnowledge).toHaveBeenCalledTimes(1)
    expect(screen.getByText("Ask added items")).toBeVisible()
  })

  it("keeps the collection handoff available when every item failed", () => {
    const onOpenCollection = vi.fn()
    wizardHarness.results = [
      {
        id: "failed-1",
        status: "error" as const,
        outcome: "failed",
        type: "video",
        title: "Bad Video",
        error: "Download failed",
        collectionItemId: "14",
      } as any,
    ]
    sessionHarness.tracking = {
      mode: "webui-direct",
      collectionId: "7",
      plannedItemIds: ["14"],
      durableMode: "durable_collection",
      startedAt: "2026-05-16T12:00:00Z",
    }

    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onOpenCollection={onOpenCollection}
      />
    )

    fireEvent.click(
      screen.getByRole("button", { name: "Open collection 7" })
    )
    expect(onOpenCollection).toHaveBeenCalledWith("7")
  })

  it("allows collection-scoped QA when only skipped existing content is ready", () => {
    const onSearchKnowledge = vi.fn()
    capabilitiesHarness.capabilities = { hasKnowledgeQaMediaScope: true }
    wizardHarness.results = [
      {
        id: "skip-1",
        status: "ok" as const,
        outcome: "skipped",
        type: "video",
        title: "Existing Talk",
        mediaId: 102,
        collectionItemId: "12",
      } as any,
    ]
    sessionHarness.tracking = {
      mode: "webui-direct",
      collectionId: "7",
      plannedItemIds: ["12"],
      durableMode: "durable_collection",
      startedAt: "2026-05-16T12:00:00Z",
    }

    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onSearchKnowledge={onSearchKnowledge}
      />
    )

    fireEvent.click(
      screen.getByRole("button", { name: "Ask this collection" })
    )
    expect(onSearchKnowledge).toHaveBeenCalledTimes(1)
  })

  it("does not expose collection-scoped QA when the server lacks media-scope support", () => {
    const onSearchKnowledge = vi.fn()
    capabilitiesHarness.capabilities = { hasKnowledgeQaMediaScope: false }
    sessionHarness.tracking = {
      mode: "webui-direct",
      collectionId: "7",
      plannedItemIds: ["11"],
      durableMode: "durable_collection",
      startedAt: "2026-05-16T12:00:00Z",
    }
    setSinglePdfResult({
      type: "video",
      mediaId: 101,
      persisted: true,
      collectionItemId: "11",
    } as any)

    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onSearchKnowledge={onSearchKnowledge}
      />
    )

    expect(screen.queryByText("Ask this collection")).toBeNull()
  })

  it("retries durable failed collection items with retry request metadata", () => {
    const onRetryItems = vi.fn()
    wizardHarness.results = [
      {
        id: "ok-1",
        status: "ok" as const,
        type: "video",
        title: "Opening Keynote",
        mediaId: 101,
        collectionItemId: "11",
      } as any,
      {
        id: "submit-1",
        status: "error" as const,
        outcome: "submit_failed",
        type: "video",
        title: "Submit Blocked",
        error: "timed out",
        collectionItemId: "13",
      } as any,
      {
        id: "failed-1",
        status: "error" as const,
        outcome: "failed",
        type: "video",
        title: "Bad Video",
        error: "timed out",
        collectionItemId: "14",
        retryAttempt: 2,
      } as any,
      {
        id: "cancel-1",
        status: "error" as const,
        outcome: "cancelled",
        type: "video",
        title: "Cancelled Talk",
        error: "cancelled",
        collectionItemId: "15",
      } as any,
      {
        id: "legacy-failed",
        status: "error" as const,
        outcome: "failed",
        type: "video",
        title: "Legacy Failed",
        error: "timed out",
      } as any,
    ]
    wizardHarness.queueItems = ["submit-1", "failed-1", "cancel-1", "legacy-failed"].map(id => ({
      id, kind: "url", url: `https://example.com/${id}`, detectedType: "video", icon: "Film", fileSize: 0, validation: { valid: true }
    }))
    sessionHarness.tracking = {
      mode: "webui-direct",
      collectionId: "7",
      plannedItemIds: ["11", "13", "14", "15"],
      durableMode: "durable_collection",
      startedAt: "2026-05-16T12:00:00Z",
    }

    render(
      <WizardResultsStep
        onClose={vi.fn()}
        onRetryItems={onRetryItems}
      />
    )

    fireEvent.click(
      screen.getByRole("button", {
        name: "Retry all 2 retryable errors",
      })
    )

    expect(onRetryItems).toHaveBeenCalledWith(
      ["13", "14"],
      [
        {
          resultId: "submit-1",
          collectionItemId: "13",
          retryAttempt: 1,
          idempotencyKey: "conference-retry-13-1",
        },
        {
          resultId: "failed-1",
          collectionItemId: "14",
          retryAttempt: 3,
          idempotencyKey: "conference-retry-14-3",
        },
      ]
    )
  })

  it("discloses safe failure details without claiming a corrupt file was saved", () => {
    wizardHarness.results = [{
      id: "corrupt", status: "error", outcome: "failed", type: "document", fileName: "corrupt.docx",
      error: "DOCX extraction failed: /Users/private/corrupt.docx api_key=private-value\nTraceback: private internals",
    }]
    render(<WizardResultsStep onClose={vi.fn()} onCorrectItems={vi.fn()} onOpenMedia={vi.fn()} />)
    fireEvent.click(screen.getByText("Error details"))
    expect(screen.getByText("DOCX extraction failed: [redacted-path] api_key=[redacted-secret]")).toBeVisible()
    expect(screen.queryByText(/private-value|private internals|\/Users\/private/)).toBeNull()
    expect(screen.getByText(/0 succeeded \(0 saved\).*1 failed/)).toBeVisible()
    expect(screen.queryByRole("button", { name: /Open .* in Media/ })).toBeNull()
  })
})
