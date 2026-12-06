import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { getRouteMetadata } from "@/routes/route-metadata"
import { buildWorkspaceBibtex } from "../workspace-header.utils"
import {
  IMPORTED_REPORT_LIMIT,
  extractDeepResearchDiscoveredSources
} from "../deep-research-bundle-import"
import { DiscoverPapersTab } from "../SourcesPane/DiscoverPapersTab"
import { EvidenceDrawer } from "../EvidenceDrawer"

const { fetchWithAuthMock, createNoteMock, getWorkspaceSourcePreviewMock } =
  vi.hoisted(() => ({
    fetchWithAuthMock: vi.fn(),
    createNoteMock: vi.fn(),
    getWorkspaceSourcePreviewMock: vi.fn()
  }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, defaultValue?: string | { defaultValue?: string }) =>
      typeof defaultValue === "string"
        ? defaultValue
        : defaultValue?.defaultValue ?? _key
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    fetchWithAuth: (...args: unknown[]) => fetchWithAuthMock(...args),
    createNote: (...args: unknown[]) => createNoteMock(...args),
    getWorkspaceSourcePreview: (...args: unknown[]) =>
      getWorkspaceSourcePreviewMock(...args)
  }
}))

describe("ADR-145 Research Workspace remediation regressions", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("promotes /research-workspace to default_self_hosted primary shell and retires /prototype-workspaces", () => {
    const rw = getRouteMetadata("/research-workspace")
    expect(rw).toBeDefined()
    expect(rw?.surface).toBe("default_self_hosted")
    expect(rw?.nav).toBe("primary")
    expect(rw?.commandPalette).toBe("show")

    expect(getRouteMetadata("/prototype-workspaces")).toBeUndefined()
  })

  it("escapes LaTeX special characters and emits @article / @online with sourceCreatedAt in BibTeX", () => {
    const bibtex = buildWorkspaceBibtex(
      [
        {
          id: "s1",
          mediaId: 501,
          title: "100% RAG & Claims_v2 #1 $Cost",
          type: "pdf",
          addedAt: new Date("2026-12-05T00:00:00Z"),
          sourceCreatedAt: new Date("2024-05-01T00:00:00Z"),
          url: "https://arxiv.org/abs/2405.00001"
        },
        {
          id: "s2",
          mediaId: 502,
          title: "Web Spec",
          type: "website",
          addedAt: new Date("2026-12-05T00:00:00Z"),
          url: "https://example.org/spec"
        }
      ],
      { now: new Date("2026-12-05T00:00:00Z") }
    )

    expect(bibtex).toContain("@article{")
    expect(bibtex).toContain("year = {2024}")
    expect(bibtex).toContain("100\\% RAG \\& Claims\\_v2 \\#1 \\$Cost")
    expect(bibtex).toContain("@online{")
    expect(bibtex).toContain("m501,")
    expect(bibtex).toContain("m502,")
  })

  it("raises Deep Research import budget to 80,000 chars and extracts only safe discovered sources", () => {
    expect(IMPORTED_REPORT_LIMIT).toBe(80_000)

    const discovered = extractDeepResearchDiscoveredSources({
      source_inventory: [
        { source_id: "a", title: "Paper A", media_id: 12, url: "https://arxiv.org/abs/2401.00001" },
        { source_id: "a-dup", title: "Paper A Dup", media_id: 12 },
        { source_id: "b", title: "Unsafe JS", url: "javascript:alert(1)" },
        { source_id: "c", title: "Web B", url: "https://example.org/report" }
      ]
    })

    expect(discovered).toHaveLength(2)
    expect(discovered[0]).toMatchObject({ mediaId: 12, title: "Paper A" })
    expect(discovered[1]).toMatchObject({ url: "https://example.org/report", title: "Web B" })
  })

  it("discovers academic papers via /api/v1/research/discovery/search and ingests selected arXiv paper", async () => {
    fetchWithAuthMock.mockImplementation(async (path: string) => {
      if (path.includes("/api/v1/research/sources")) {
        return {
          ok: true,
          json: async () => ({
            sources: [
              { id: "openalex", name: "OpenAlex", default_enabled: true },
              { id: "arxiv", name: "arXiv", default_enabled: true }
            ]
          })
        }
      }
      if (path.includes("/api/v1/research/discovery/search")) {
        return {
          ok: true,
          json: async () => ({
            results: [
              {
                id: "p1",
                title: "Grounded Retrieval Verification",
                authors: ["Jane Doe"],
                year: 2025,
                arxiv_id: "2501.12345",
                url: "https://arxiv.org/abs/2501.12345",
                source: "arxiv"
              }
            ]
          })
        }
      }
      if (path.includes("/api/v1/paper-search/arxiv/ingest")) {
        return {
          ok: true,
          json: async () => ({ media_id: 777, title: "Grounded Retrieval Verification" })
        }
      }
      return { ok: false, json: async () => ({}) }
    })

    const onAddSources = vi.fn().mockResolvedValue(undefined)
    render(
      <DiscoverPapersTab
        onAddSources={onAddSources}
        setProcessing={vi.fn()}
        setError={vi.fn()}
      />
    )

    const input = await screen.findByLabelText(/Search academic papers/i)
    fireEvent.change(input, { target: { value: "retrieval verification" } })
    fireEvent.click(screen.getByRole("button", { name: /^Search$/i }))

    expect(await screen.findByText("Grounded Retrieval Verification")).toBeInTheDocument()
    fireEvent.click(screen.getByText("Grounded Retrieval Verification"))
    fireEvent.click(screen.getByRole("button", { name: /Ingest .*paper/i }))

    await waitFor(() => {
      expect(onAddSources).toHaveBeenCalledWith(
        [
          expect.objectContaining({
            mediaId: 777,
            title: "Grounded Retrieval Verification",
            type: "pdf"
          })
        ],
        { closeModal: false }
      )
    })
  })

  it("opens EvidenceDrawer at a cited passage and persists an anchored highlight via Notes API", async () => {
    getWorkspaceSourcePreviewMock.mockResolvedValue({
      snippets: [
        { chunk_index: 4, text: "Revenue rose 14.2% year over year." }
      ]
    })
    createNoteMock.mockResolvedValue({ id: 99 })

    render(
      <MemoryRouter>
        <EvidenceDrawer
          open={true}
          onClose={vi.fn()}
          workspaceId="ws-1"
          workspaceTag="workspace:test"
          sources={[
            {
              id: "src-1",
              mediaId: 42,
              title: "Annual Report 2025",
              type: "pdf",
              status: "ready",
              addedAt: new Date("2026-01-01T00:00:00Z")
            }
          ]}
          target={{
            mediaId: 42,
            sourceId: "src-1",
            title: "Annual Report 2025",
            excerpt: "Revenue rose 14.2% year over year.",
            chunkIndex: 4,
            pageNumber: 7
          }}
        />
      </MemoryRouter>
    )

    expect((await screen.findAllByText(/Revenue rose 14\.2%/)).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByRole("link", { name: /Open full reader/i })).toHaveAttribute(
      "href",
      "/document-workspace?media_id=42&workspace_id=ws-1"
    )

    const noteInput = screen.getByLabelText(/Save anchored highlight/i)
    fireEvent.change(noteInput, { target: { value: "Verify against Q4 table" } })
    fireEvent.click(screen.getByRole("button", { name: /Save highlight/i }))

    await waitFor(() => {
      expect(createNoteMock).toHaveBeenCalledWith(
        expect.stringContaining("Verify against Q4 table"),
        expect.objectContaining({
          title: "Highlight: Annual Report 2025",
          keywords: expect.arrayContaining(["workspace:test", "evidence-highlight", "media:42"])
        })
      )
    })
  })
})
