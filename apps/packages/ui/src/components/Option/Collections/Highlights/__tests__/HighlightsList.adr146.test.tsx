import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useCollectionsStore } from "@/store/collections"
import { HighlightsList } from "../HighlightsList"

const api = vi.hoisted(() => ({
  listHighlightsPage: vi.fn(),
  listAllAnnotations: vi.fn(),
  getReadingList: vi.fn(),
  getHighlights: vi.fn(),
  deleteHighlight: vi.fn()
}))

vi.mock("@/hooks/useChatDraftOwner", () => ({
  useChatDraftOwner: () => ({
    serverScopeKey: "fixture-owner",
    requestScope: {
      config: { serverUrl: "http://fixture", authMode: "single-user" },
      userId: null
    },
    verificationState: "ready",
    isCurrent: () => true
  })
}))

vi.mock("@/hooks/useTldwApiClient", () => ({
  useTldwApiClient: () => api
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))

describe("HighlightsList unified All Highlights bridge (ADR-146 Decision 5B)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    useCollectionsStore.getState().resetStore()
    api.listHighlightsPage.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 20
    })
    api.listAllAnnotations.mockResolvedValue({
      annotations: [
        {
          id: "doc-ann-1",
          media_id: 77,
          media_title: "Attention Is All You Need",
          location: "4",
          text: "Multi-head attention allows the model to jointly attend to information.",
          color: "yellow",
          note: "Key architectural insight",
          annotation_type: "highlight",
          created_at: "2026-12-05T00:00:00Z",
          updated_at: "2026-12-05T00:00:00Z"
        }
      ],
      total_count: 1,
      limit: 20,
      offset: 0
    })
  })

  it("queries GET /api/v1/media/annotations when switching to PDF & EPUB and links back to Document Reader", async () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } }
    })

    render(
      <QueryClientProvider client={client}>
        <HighlightsList />
      </QueryClientProvider>
    )

    fireEvent.click(screen.getByText("PDF & EPUB"))

    expect(
      await screen.findByText("Attention Is All You Need")
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        '"Multi-head attention allows the model to jointly attend to information."'
      )
    ).toBeInTheDocument()
    const readerLink = screen.getByRole("link", { name: /Open in Reader/i })
    expect(readerLink).toHaveAttribute("href", "/document-workspace?open=77")
  })
})
