import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { DocumentTabBar } from "../DocumentTabBar"
import { FiguresTab } from "../LeftSidebar/FiguresTab"
import { PdfPage } from "../DocumentViewer/PdfViewer/PdfPage"
import { EpubViewer } from "../DocumentViewer/EpubViewer"
import { escapeBibTeX, referenceToBibTeX } from "../utils/bibtexExport"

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

type MockRendition = {
  listeners: Map<string, Set<(...args: any[]) => void>>
  on: ReturnType<typeof vi.fn>
  off: ReturnType<typeof vi.fn>
  display: ReturnType<typeof vi.fn>
  destroy: ReturnType<typeof vi.fn>
  next: ReturnType<typeof vi.fn>
  prev: ReturnType<typeof vi.fn>
  currentLocation: ReturnType<typeof vi.fn>
  getRange: ReturnType<typeof vi.fn>
  themes: {
    register: ReturnType<typeof vi.fn>
    select: ReturnType<typeof vi.fn>
  }
  annotations: {
    highlight: ReturnType<typeof vi.fn>
    remove: ReturnType<typeof vi.fn>
  }
  emit: (event: string, ...args: any[]) => void
}

const epubMockState = vi.hoisted(() => ({
  renditions: [] as MockRendition[]
}))

vi.mock("epubjs", () => ({
  default: () => {
    const makeRendition = (): MockRendition => {
      const listeners = new Map<string, Set<(...args: any[]) => void>>()
      const rendition: MockRendition = {
        listeners,
        on: vi.fn((event: string, cb: (...args: any[]) => void) => {
          if (!listeners.has(event)) listeners.set(event, new Set())
          listeners.get(event)!.add(cb)
        }),
        off: vi.fn((event: string, cb: (...args: any[]) => void) => {
          listeners.get(event)?.delete(cb)
        }),
        display: vi.fn().mockResolvedValue(undefined),
        destroy: vi.fn(),
        next: vi.fn(),
        prev: vi.fn(),
        currentLocation: vi.fn(() => ({ start: { cfi: "epubcfi(/6/2!/4/2/1:0)" } })),
        getRange: vi.fn(),
        themes: {
          register: vi.fn(),
          select: vi.fn()
        },
        annotations: {
          highlight: vi.fn(),
          remove: vi.fn()
        },
        emit: (event: string, ...args: any[]) => {
          for (const cb of Array.from(listeners.get(event) ?? [])) {
            cb(...args)
          }
        }
      }
      epubMockState.renditions.push(rendition)
      return rendition
    }

    return {
      open: vi.fn().mockResolvedValue(undefined),
      ready: Promise.resolve(),
      loaded: { navigation: Promise.resolve() },
      navigation: { toc: [{ label: "Chapter 1", href: "ch1.xhtml" }] },
      spine: { length: 1, get: vi.fn(() => ({ index: 0 })) },
      locations: {
        generate: vi.fn().mockResolvedValue([]),
        length: vi.fn(() => 10),
        percentageFromCfi: vi.fn(() => 0.25),
        locationFromCfi: vi.fn(() => 2),
        cfiFromLocation: vi.fn(() => "epubcfi(/6/2!/4/2/1:0)")
      },
      renderTo: vi.fn(() => makeRendition()),
      destroy: vi.fn()
    }
  }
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

  it("escapes BibTeX special characters in a single pass without double-escaping braces", () => {
    expect(escapeBibTeX("A \\ B & C % $ # _ {x} ~ ^")).toBe(
      "A \\textbackslash{} B \\& C \\% \\$ \\# \\_ \\{x\\} \\textasciitilde{} \\textasciicircum{}"
    )
    const entry = referenceToBibTeX(
      {
        title: "Path\\to\\{file} ~ 100% & ^2",
        authors: ["Ada_Lovelace"],
        year: 2026
      },
      0
    )
    expect(entry).toContain(
      "title = {Path\\textbackslash{}to\\textbackslash{}\\{file\\} \\textasciitilde{} 100\\% \\& \\textasciicircum{}2}"
    )
    expect(entry).not.toContain("\\textbackslash\\{\\}")
  })

  it("preserves EpubViewer listeners across layout recreation and subsequent theme switches and cleans up on unmount", async () => {
    epubMockState.renditions.length = 0
    const { unmount } = render(<EpubViewer url="blob:book-1" documentId={99} />)

    await waitFor(() => {
      expect(epubMockState.renditions.length).toBe(1)
    })

    const initialRendition = epubMockState.renditions[0]
    expect(initialRendition.themes.select).toHaveBeenCalledWith("light")

    // Trigger layout recreation via font size change
    await act(async () => {
      useDocumentWorkspaceStore.getState().setEpubFontSize(120)
    })

    await waitFor(() => {
      expect(epubMockState.renditions.length).toBe(2)
    })

    const recreatedRendition = epubMockState.renditions[1]
    // Old rendition listeners were cleaned up before destruction
    expect(initialRendition.off).toHaveBeenCalledWith("relocated", expect.any(Function))
    expect(initialRendition.destroy).toHaveBeenCalledTimes(1)

    // Subsequent theme change must select theme without recreating rendition or disabling listeners
    await act(async () => {
      useDocumentWorkspaceStore.getState().setEpubTheme("dark")
    })

    expect(epubMockState.renditions.length).toBe(2)
    expect(recreatedRendition.themes.select).toHaveBeenCalledWith("dark")

    // Listeners on recreatedRendition must still be alive after theme switch
    act(() => {
      recreatedRendition.emit("relocated", {
        start: { cfi: "epubcfi(/6/4!/4/2/1:0)", href: "ch1.xhtml" }
      })
    })
    expect(useDocumentWorkspaceStore.getState().currentCfi).toBe("epubcfi(/6/4!/4/2/1:0)")
    expect(useDocumentWorkspaceStore.getState().currentChapterTitle).toBe("Chapter 1")

    const keyEvent = { key: "ArrowRight", preventDefault: vi.fn() }
    act(() => {
      recreatedRendition.emit("keydown", keyEvent)
    })
    expect(recreatedRendition.next).toHaveBeenCalledTimes(1)

    unmount()
    expect(recreatedRendition.off).toHaveBeenCalledWith("relocated", expect.any(Function))
    expect(recreatedRendition.off).toHaveBeenCalledWith("keydown", expect.any(Function))
  })
})
