import React from "react"
import { ConfigProvider } from "antd"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { WorkspaceSource } from "@/types/workspace"
import type { WorkspaceSourcePreviewResponse } from "@/services/tldw/domains/workspace-api"
import { useWorkspaceStore } from "@/store/workspace"
import { WorkspaceSourcePreview } from "../SourcesPane/WorkspaceSourcePreview"

const request = vi.hoisted(() => vi.fn())
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { getWorkspaceSourcePreview: request } }))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: vi.fn(async () => ({ scopeKey: "owner-7", userId: 7, clientPrincipalVerified: true }))
}))
vi.mock("wxt/browser", () => ({ browser: {} }))
vi.mock("@/store/workspace", async () => {
  const { create } = await import("zustand")
  return { useWorkspaceStore: create<{ workspaceId: string; sources: WorkspaceSource[] }>(() => ({ workspaceId: "", sources: [] })) }
})
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (key: string, fallback?: string) => fallback || key }) }))

const source: WorkspaceSource = { id: "s1", mediaId: 1, title: "Report", type: "pdf", status: "ready", addedAt: new Date("2026-09-29") }
const capturedSource: WorkspaceSource = {
  ...source,
  webCapture: {
    clipId: "clip-7", requestedUrl: "https://source.test/report", capturedAt: "2026-09-29T00:00:00Z",
    contentSha256: "a".repeat(64), refreshOf: null, mediaId: 1, versionNumber: 7, versionUuid: "version-7"
  }
}
const preview: WorkspaceSourcePreviewResponse = {
  workspace_id: "ws-a", source_id: "s1", media_id: 1, title: "Report", source_type: "pdf", url: null,
  state: "queryable", status_reason: "source_queryable",
  readiness: { metadata_ready: true, text_extracted: true, fts_ready: true, vector_ready: true, citation_ready: true, summary_ready: false, tool_accessible: true },
  content_available: true, preview_mode: "available", unavailable_reason: null,
  text_preview: "Captured report text", text_total_chars: 20, text_truncated: false, snippets: [], generated_at: "2026-09-29T00:00:00Z"
}
const renderPreview = (currentSource: WorkspaceSource = source) => render(
  <ConfigProvider theme={{ token: { motion: false } }}>
    <WorkspaceSourcePreview workspaceId="ws-a" source={currentSource} onClose={vi.fn()} />
  </ConfigProvider>
)

describe("Canonical source preview announcements", () => {
  beforeEach(() => {
    request.mockReset()
    useWorkspaceStore.setState({ workspaceId: "ws-a", sources: [source] })
  })

  it("requests and renders the exact pinned capture version with its account scope and abort signal", async () => {
    useWorkspaceStore.setState({ sources: [capturedSource] })
    request.mockResolvedValue({ ...preview, document_version_number: 7 })
    renderPreview(capturedSource)
    await screen.findByText("Captured report text")
    expect(request).toHaveBeenCalledWith("ws-a", "s1",
      { max_chars: 3000, chunk_limit: 3, version_number: 7 },
      { requestScope: expect.objectContaining({ scopeKey: "owner-7", userId: 7 }), signal: expect.any(AbortSignal) })
  })

  it.each([undefined, null, 8])("does not render a capture response with version %s", async version => {
    useWorkspaceStore.setState({ sources: [capturedSource] })
    request.mockResolvedValue({ ...preview, document_version_number: version, text_preview: "Wrong revision text" })
    await act(async () => { renderPreview(capturedSource) })
    expect(request).toHaveBeenCalledTimes(1)
    expect(screen.queryByText("Wrong revision text")).not.toBeInTheDocument()
    expect(screen.getByRole("alert")).toHaveTextContent("Exact capture version unavailable")
  })

  it.each(["reference", "identity", "version", "in-place identity", "in-place version", "in-place UUID"] as const)(
    "retires a pending capture preview across a %s pin ABA transition", async change => {
      const currentSource = { ...capturedSource, webCapture: { ...capturedSource.webCapture! } }
      useWorkspaceStore.setState({ sources: [currentSource] })
      let resolve!: (value: WorkspaceSourcePreviewResponse) => void
      request.mockReturnValue(new Promise<WorkspaceSourcePreviewResponse>(yes => { resolve = yes }))
      renderPreview(currentSource)
      await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
      const signal = request.mock.calls[0][3].signal as AbortSignal
      act(() => {
        if (change === "in-place identity" || change === "in-place version" || change === "in-place UUID") {
          if (change === "in-place version") currentSource.webCapture.versionNumber = 8
          else if (change === "in-place UUID") currentSource.webCapture.versionUuid = "version-8"
          else currentSource.webCapture.clipId = "clip-8"
          useWorkspaceStore.setState({ sources: [currentSource] })
          currentSource.webCapture.clipId = "clip-7"
          currentSource.webCapture.versionNumber = 7
          currentSource.webCapture.versionUuid = "version-7"
        } else {
          const nextPin = {
            ...currentSource.webCapture,
            ...(change === "identity" ? { clipId: "clip-8" } : {}),
            ...(change === "version" ? { versionNumber: 8, versionUuid: "version-8" } : {})
          }
          useWorkspaceStore.setState({ sources: [{ ...currentSource, webCapture: nextPin }] })
        }
        useWorkspaceStore.setState({ sources: [currentSource] })
      })
      await act(async () => resolve({ ...preview, document_version_number: 7, text_preview: "Retired revision text" }))
      expect(screen.queryByText("Retired revision text")).not.toBeInTheDocument()
      expect(signal.aborted).toBe(true)
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    }
  )

  it.each([
    ["title", "Canonical report", "Report"],
    ["source type", "html / Ready", "pdf / Ready"]
  ])("renders the canonical %s instead of staged metadata", async (_, canonical, staged) => {
    request.mockResolvedValue({ ...preview, title: "Canonical report", source_type: "html" })
    renderPreview()
    await screen.findByText("Captured report text")
    expect(screen.queryByText(canonical)).toBeInTheDocument()
    expect(screen.queryByText(staged)).not.toBeInTheDocument()
  })

  it("links the canonical URL instead of the staged URL", async () => {
    request.mockResolvedValue({ ...preview, url: "https://canonical.test/report" })
    renderPreview({ ...source, url: "https://staged.test/report" })
    await screen.findByText("Captured report text")
    expect(screen.queryByRole("link", { name: "https://canonical.test/report" })).toHaveAttribute(
      "href", "https://canonical.test/report"
    )
    expect(screen.queryByRole("link", { name: "https://staged.test/report" })).not.toBeInTheDocument()
  })

  it.each([
    null,
    "javascript:alert(1)",
    "java\tscript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "/tmp/report.pdf",
    "report.pdf",
    "//source.test/report",
    "mailto:source@test.example",
    "https://[invalid"
  ])("suppresses the staged link when the canonical URL is %s", async (url) => {
    request.mockResolvedValue({ ...preview, url })
    renderPreview({ ...source, url: "https://staged.test/report" })
    expect(screen.getByRole("link")).toHaveAttribute("href", "https://staged.test/report")
    await screen.findByText("Captured report text")
    expect(screen.queryByRole("link")).not.toBeInTheDocument()
  })

  it("announces pending content without making captured text a live region", async () => {
    let resolve!: (value: WorkspaceSourcePreviewResponse) => void
    request.mockReturnValue(new Promise<WorkspaceSourcePreviewResponse>(yes => { resolve = yes }))
    renderPreview()
    expect(screen.getByRole("status")).toHaveTextContent("Loading captured content...")
    expect(screen.getByRole("status")).toHaveAttribute("aria-live", "polite")
    await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
    await act(async () => resolve(preview))
    expect(screen.getByText("Captured report text").closest("[aria-live]")).toBeNull()
    expect(screen.queryByText("Loading captured content...")).not.toBeInTheDocument()
  })

  it("announces failure and then a pending retry without announcing its button", async () => {
    request.mockRejectedValueOnce(new Error("503 unavailable"))
    renderPreview()
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Source preview could not load.")
    expect(alert).toHaveTextContent("Try again.")
    expect(alert).not.toHaveTextContent("503 unavailable")
    const details = screen.getByText("503 unavailable").closest("details")
    expect(details).not.toBeNull()
    expect(details).not.toHaveAttribute("open")
    expect(alert).not.toContainElement(details)
    expect(alert).toHaveAttribute("aria-atomic", "true")
    const retry = screen.getByRole("button", { name: "Retry preview" })
    expect(alert).not.toContainElement(retry)
    request.mockReturnValue(new Promise(() => {}))
    retry.focus()
    fireEvent.click(retry)
    expect(screen.getByRole("heading", { name: "Captured content" })).toHaveFocus()
    expect(screen.getByRole("status")).toHaveTextContent("Loading captured content...")
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("explains permission failures without reading the request path aloud", async () => {
    request.mockRejectedValueOnce(Object.assign(new Error("GET /api/v1/workspaces/private"), { status: 403 }))
    renderPreview()
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Your account does not have permission for this action.")
    expect(alert).not.toHaveTextContent("/api/")
  })

  it.each([
    ["pending", "extraction_pending", "Text extraction has not completed yet."],
    ["missing_media", "media_not_found", "Media item is missing or unavailable."],
    ["failed", "extraction_failed", "Source extraction or indexing failed. Preview content is unavailable."],
    ["empty", "no_text", "No captured text is available for this source."]
  ] as const)("announces unavailable %s content", async (mode, reason, message) => {
    request.mockResolvedValue({ ...preview, content_available: false, text_preview: null, preview_mode: mode, unavailable_reason: reason })
    renderPreview()
    const loadingStatus = screen.getByRole("status")
    const status = await screen.findByText(message)
    expect(status).toBe(loadingStatus)
    expect(status).toHaveAttribute("role", "status")
    expect(status).toHaveAttribute("aria-live", "polite")
    expect(status).toHaveAttribute("aria-atomic", "true")
  })

  it("does not announce a late failure after the account boundary closes the preview", async () => {
    let reject!: (error: Error) => void
    request.mockReturnValue(new Promise((_, no) => { reject = no }))
    renderPreview()
    await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
    act(() => window.dispatchEvent(new Event("tldw:auth-principal-changed")))
    await act(async () => reject(new Error("Private stale error")))
    expect(screen.queryByRole("status")).not.toBeInTheDocument()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(screen.queryByText("Private stale error")).not.toBeInTheDocument()
  })
})
