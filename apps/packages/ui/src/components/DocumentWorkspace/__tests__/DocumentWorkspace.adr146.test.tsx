import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { DocumentTabBar } from "../DocumentTabBar"
import { FiguresTab } from "../LeftSidebar/FiguresTab"
import { PdfPage } from "../DocumentViewer/PdfViewer/PdfPage"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      defaultValue?: string,
      values?: Record<string, string | number>
    ) => {
      let text = defaultValue ?? _key
      if (values) {
        for (const [k, v] of Object.entries(values)) {
          text = text.replace(new RegExp(`\\{\\{${k}\\}\\}`, "g"), String(v))
        }
      }
      return text
    }
  })
}))

vi.mock("react-pdf", () => ({
  Page: ({
    pageNumber,
    onRenderSuccess
  }: {
    pageNumber: number
    onRenderSuccess?: (page: { cleanup: () => void }) => void
  }) => {
    React.useEffect(() => {
      onRenderSuccess?.({ cleanup: vi.fn() })
    }, [pageNumber, onRenderSuccess])
    return <canvas aria-label={`Page ${pageNumber}`} />
  }
}))

const mockFiguresState = vi.hoisted(() => ({
  data: {
    media_id: 42,
    figures: [
      {
        id: "fig-1",
        page: 7,
        caption: "Figure 1: System Architecture",
        data_url: "data:image/png;base64,iVBORw0KGgo=",
        width: 400,
        height: 220,
        bbox: [0.1, 0.2, 0.8, 0.5]
      }
    ],
    total: 1
  },
  isLoading: false,
  error: null as Error | null,
  refetch: vi.fn()
}))

vi.mock("@/hooks/document-workspace", () => ({
  useDocumentFigures: () => mockFiguresState
}))

vi.mock("@/hooks/document-workspace/useDocumentFigures", () => ({
  useDocumentFigures: () => mockFiguresState
}))

vi.mock("@/store/connection", () => ({
  useConnectionStore: (selector: (s: any) => any) =>
    selector({ state: { isConnected: true, mode: "normal" } })
}))

describe("ADR-146 Document Workspace UX Remediation", () => {
  beforeEach(() => {
    useDocumentWorkspaceStore.getState().reset()
  })

  it("hides DocumentTabBar when hideSingle is true and <= 1 document is open, shows on 2+", () => {
    useDocumentWorkspaceStore.setState({
      activeDocumentId: 1,
      openDocuments: [{ id: 1, title: "Paper A", type: "pdf", url: "blob:a" }]
    })
    const { container, rerender } = render(<DocumentTabBar hideSingle />)
    expect(container.firstChild).toBeNull()

    useDocumentWorkspaceStore.setState({
      activeDocumentId: 1,
      openDocuments: [
        { id: 1, title: "Paper A", type: "pdf", url: "blob:a" },
        { id: 2, title: "Paper B", type: "epub", url: "blob:b" }
      ]
    })
    rerender(<DocumentTabBar hideSingle />)
    expect(screen.getByText("Paper A")).toBeInTheDocument()
    expect(screen.getByText("Paper B")).toBeInTheDocument()
  })

  it("renders interactive PDF highlight geometry overlays and focuses annotation on click", () => {
    useDocumentWorkspaceStore.setState({
      activeDocumentId: 42,
      activeRightTab: "chat",
      annotations: [
        {
          id: "ann-geo-1",
          documentId: 42,
          location: 3,
          text: "Normalized highlight geometry",
          color: "yellow",
          annotationType: "highlight",
          rects: [{ x: 0.1, y: 0.25, width: 0.4, height: 0.04 }],
          createdAt: new Date(),
          updatedAt: new Date()
        }
      ]
    })

    render(<PdfPage pageNumber={3} scale={1} documentId={42} />)
    const overlay = screen.getByTestId("pdf-highlight-rect")
    expect(overlay).toBeInTheDocument()
    expect(overlay.style.left).toBe("10%")
    expect(overlay.style.top).toBe("25%")
    expect(overlay.style.width).toBe("40%")

    fireEvent.click(overlay)
    expect(useDocumentWorkspaceStore.getState().focusedAnnotationId).toBe("ann-geo-1")
    expect(useDocumentWorkspaceStore.getState().activeRightTab).toBe("annotations")
  })

  it("renders FiguresTab thumbnails and navigates to the figure's page on click", () => {
    useDocumentWorkspaceStore.setState({
      activeDocumentId: 42,
      activeDocumentType: "pdf",
      currentPage: 1,
      totalPages: 20
    })

    render(<FiguresTab />)
    const img = screen.getByRole("img", { name: "Figure 1: System Architecture" })
    expect(img).toHaveAttribute("src", "data:image/png;base64,iVBORw0KGgo=")

    fireEvent.click(screen.getByRole("button", { name: "p.7" }))
    expect(useDocumentWorkspaceStore.getState().currentPage).toBe(7)
  })
})
