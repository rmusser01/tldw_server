import React from "react"
import { render } from "../../Watchlists/shared/__tests__/render-with-watchlists-query"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { getRouteMetadata } from "@/routes/route-metadata"
import { buildWorkspaceBibtex } from "../workspace-header.utils"
import {
  IMPORTED_REPORT_LIMIT,
  extractDeepResearchDiscoveredSources
} from "../deep-research-bundle-import"
import { DiscoverPapersTab } from "../SourcesPane/DiscoverPapersTab"
import { ZoteroLibrarySection } from "../SourcesPane/ZoteroLibrarySection"
import { EvidenceDrawer } from "../EvidenceDrawer"
import { TraceableArtifactDetail } from "../StudioPane/TraceableArtifactDetail"
import { buildRetrievalDiagnostics } from "../ChatPane/retrieval-diagnostics"

const { fetchWithAuthMock, createNoteMock, getWorkspaceSourcePreviewMock, addMediaMock } =
  vi.hoisted(() => ({
    fetchWithAuthMock: vi.fn(),
    createNoteMock: vi.fn(),
    getWorkspaceSourcePreviewMock: vi.fn(),
    addMediaMock: vi.fn()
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
      getWorkspaceSourcePreviewMock(...args),
    addMedia: (...args: unknown[]) => addMediaMock(...args)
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

  it("discovers academic papers via /api/v1/research/discovery/search and ingests selected arXiv paper via query params", async () => {
    fetchWithAuthMock.mockImplementation(async (path: string, init?: RequestInit) => {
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
                result_id: "p1",
                title: "Grounded Retrieval Verification",
                authors: ["Jane Doe"],
                published_at: "2025-02-14",
                arxiv_id: "2501.12345",
                canonical_url: "https://arxiv.org/abs/2501.12345",
                primary_source_id: "arxiv",
                oa_candidates: []
              }
            ]
          })
        }
      }
      if (path.startsWith("/api/v1/paper-search/arxiv/ingest?")) {
        expect(path).toContain("arxiv_id=2501.12345")
        expect(path).toContain("perform_chunking=true")
        expect(init?.body).toBeUndefined()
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

  it("ingests discovery results without DOI or arXiv ID using recommended oa_candidates safe_url", async () => {
    fetchWithAuthMock.mockImplementation(async (path: string) => {
      if (path.includes("/api/v1/research/sources")) {
        return {
          ok: true,
          json: async () => ({
            sources: [{ source_id: "openalex", display_name: "OpenAlex", enabled: true }]
          })
        }
      }
      if (path.includes("/api/v1/research/discovery/search")) {
        return {
          ok: true,
          json: async () => ({
            results: [
              {
                result_id: "oa-1",
                title: "Open Access Clinical Synthesis",
                authors: ["Dr. Smith"],
                published_at: "2024-09-01",
                canonical_url: "https://example.org/landing/oa-1",
                primary_source_id: "openalex",
                recommended_candidate_id: "cand-2",
                oa_candidates: [
                  { candidate_id: "cand-1", safe_url: "https://example.org/low.pdf", rank: 2 },
                  { candidate_id: "cand-2", safe_url: "https://example.org/recommended.pdf", rank: 1 }
                ]
              }
            ]
          })
        }
      }
      return { ok: false, json: async () => ({}) }
    })
    addMediaMock.mockResolvedValue({ media_id: 888 })

    const onAddSources = vi.fn().mockResolvedValue(undefined)
    render(
      <DiscoverPapersTab
        onAddSources={onAddSources}
        setProcessing={vi.fn()}
        setError={vi.fn()}
      />
    )

    expect(await screen.findByRole("button", { name: "OpenAlex" })).toBeInTheDocument()
    const input = await screen.findByLabelText(/Search academic papers/i)
    fireEvent.change(input, { target: { value: "clinical synthesis" } })
    fireEvent.click(screen.getByRole("button", { name: /^Search$/i }))

    await waitFor(() => {
      const searchCall = fetchWithAuthMock.mock.calls.find(
        (call: unknown[]) => typeof call[0] === "string" && call[0].includes("/api/v1/research/discovery/search")
      )
      expect(searchCall).toBeDefined()
      const parsedBody = JSON.parse(String((searchCall?.[1] as RequestInit)?.body || "{}"))
      expect(parsedBody).toEqual(
        expect.objectContaining({
          query: "clinical synthesis",
          total_limit: 15
        })
      )
      expect(parsedBody).not.toHaveProperty("limit")
    })

    expect(await screen.findByText("Open Access Clinical Synthesis")).toBeInTheDocument()
    fireEvent.click(screen.getByText("Open Access Clinical Synthesis"))
    fireEvent.click(screen.getByRole("button", { name: /Ingest .*paper/i }))

    await waitFor(() => {
      expect(addMediaMock).toHaveBeenCalledWith(
        "https://example.org/recommended.pdf",
        expect.objectContaining({ perform_chunking: "true" })
      )
      expect(onAddSources).toHaveBeenCalledWith(
        [
          expect.objectContaining({
            mediaId: 888,
            url: "https://example.org/recommended.pdf",
            type: "pdf"
          })
        ],
        { closeModal: false }
      )
    })
  })

  it("opens Zotero OAuth window from backend auth_url field", async () => {
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null)
    fetchWithAuthMock.mockImplementation(async (path: string) => {
      if (path === "/api/v1/connectors/accounts") {
        return { ok: true, json: async () => ({ accounts: [] }) }
      }
      if (path === "/api/v1/connectors/providers/zotero/authorize") {
        return {
          ok: true,
          json: async () => ({
            auth_url: "https://www.zotero.org/oauth/authorize?oauth_token=abc",
            state: "st-1"
          })
        }
      }
      return { ok: false, json: async () => ({}) }
    })

    render(<ZoteroLibrarySection setError={vi.fn()} />)

    const connectBtn = await screen.findByRole("button", { name: /Connect Zotero/i })
    fireEvent.click(connectBtn)

    await waitFor(() => {
      expect(openSpy).toHaveBeenCalledWith(
        "https://www.zotero.org/oauth/authorize?oauth_token=abc",
        "_blank",
        "noopener,noreferrer"
      )
    })
    openSpy.mockRestore()
  })

  it("surfaces an error and skips onImported when Zotero collection import fails", async () => {
    fetchWithAuthMock.mockImplementation(async (path: string) => {
      if (path === "/api/v1/connectors/accounts") {
        return {
          ok: true,
          json: async () => ({ accounts: [{ id: 7, provider: "zotero", display_name: "Lab" }] })
        }
      }
      if (path.startsWith("/api/v1/connectors/providers/zotero/sources/browse")) {
        return {
          ok: true,
          json: async () => ({ items: [{ id: "col-1", name: "Clinical Trials" }] })
        }
      }
      if (path === "/api/v1/connectors/sources") {
        return { ok: true, json: async () => ({ id: 55 }) }
      }
      if (path === "/api/v1/connectors/sources/55/import") {
        return { ok: false, status: 503, json: async () => ({ detail: "Service unavailable" }) }
      }
      return { ok: false, status: 404, json: async () => ({}) }
    })

    const onImported = vi.fn()
    const setError = vi.fn()
    render(<ZoteroLibrarySection onImported={onImported} setError={setError} />)

    const importBtn = await screen.findByRole("button", { name: /^Import$/i })
    fireEvent.click(importBtn)

    await waitFor(() => {
      expect(setError).toHaveBeenCalledWith("Failed to import Zotero collection (503)")
    })
    expect(onImported).not.toHaveBeenCalled()
  })

  it("renders backend VerificationReport claim_text and aggregate counts in TraceableArtifactDetail", () => {
    render(
      <TraceableArtifactDetail
        artifact={{
          id: "art-1",
          type: "report",
          title: "Verified Brief",
          status: "completed",
          createdAt: new Date("2026-12-05T00:00:00Z"),
          data: {
            verification_report: {
              verified_count: 2,
              refuted_count: 1,
              unverified_count: 1,
              claims: [
                {
                  claim_id: "c1",
                  claim_text: "Trial enrolled 42 patients.",
                  status: "verified",
                  rationale: "Matches Methods section"
                },
                {
                  claim_id: "c2",
                  claim_text: "Mortality dropped 99%.",
                  status: "refuted",
                  rationale: "Contradicts Table 2"
                }
              ]
            }
          }
        }}
      />
    )

    expect(screen.getByText("Trial enrolled 42 patients.")).toBeInTheDocument()
    expect(screen.getByText("Mortality dropped 99%.")).toBeInTheDocument()
    expect(screen.getByText(/2\s+supported/i)).toBeInTheDocument()
    expect(screen.getByText(/1\s+refuted/i)).toBeInTheDocument()
    expect(screen.getByText(/1\s+unverified/i)).toBeInTheDocument()
  })

  it("separates generic RAG confidence from explicit claim verification in retrieval diagnostics", () => {
    const genericOnly = buildRetrievalDiagnostics([], { confidence: 0.92 })
    expect(genericOnly?.claimsVerified).toBe(false)

    const withFaithfulness = buildRetrievalDiagnostics([], { faithfulness_score: 0.88 })
    expect(withFaithfulness?.claimsVerified).toBe(true)

    const withClaims = buildRetrievalDiagnostics([], {
      metadata: { claims: [{ claim_text: "Fact", status: "verified" }] }
    })
    expect(withClaims?.claimsVerified).toBe(true)
  })

  it("opens EvidenceDrawer at a cited passage without deprecated AntD width warnings and persists an anchored highlight via Notes API", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined)
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined)
    getWorkspaceSourcePreviewMock.mockResolvedValue({
      snippets: [
        { chunk_index: 4, text: "Revenue rose 14.2% year over year." }
      ]
    })
    createNoteMock.mockResolvedValue({ id: 99 })

    try {
      render(
        <MemoryRouter>
          <EvidenceDrawer
            open={true}
            onClose={vi.fn()}
            workspaceId="ws-1"
            workspaceTag="workspace:test"
            matchedSource={{
              id: "src-1",
              mediaId: 42,
              title: "Annual Report 2025",
              type: "pdf",
              status: "ready",
              addedAt: new Date("2026-01-01T00:00:00Z")
            }}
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

      const deprecationCalls = [...errorSpy.mock.calls, ...warnSpy.mock.calls]
        .map((args) => args.map(String).join(" "))
        .filter((msg) => /\[antd:\s*Drawer\].*width.*deprecated/i.test(msg))
      expect(deprecationCalls).toEqual([])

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
    } finally {
      errorSpy.mockRestore()
      warnSpy.mockRestore()
    }
  })
})
