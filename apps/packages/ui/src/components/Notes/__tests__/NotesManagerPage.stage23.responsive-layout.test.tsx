import React from "react"
import userEvent from "@testing-library/user-event"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"

vi.mock("@/components/Notes/hooks/useNotesGraphAuthorityScope", () => ({
  useNotesGraphAuthorityScope: () => "test-notes-authority"
}))

const {
  mockBgRequest,
  mockMessageSuccess,
  mockMessageError,
  mockMessageWarning,
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting,
  responsiveState
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockMessageSuccess: vi.fn(),
  mockMessageError: vi.fn(),
  mockMessageWarning: vi.fn(),
  mockNavigate: vi.fn(),
  mockConfirmDanger: vi.fn(),
  mockGetSetting: vi.fn(),
  mockClearSetting: vi.fn(),
  responsiveState: {
    width: 1024,
    isMobile: false
  }
}))

const setViewportWidth = (width: number) => {
  responsiveState.width = width
  responsiveState.isMobile = width < 768
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/context/demo-mode", () => ({
  useDemoMode: () => ({ demoEnabled: false })
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: true },
    loading: false
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => responsiveState.isMobile
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => mockConfirmDanger
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    success: mockMessageSuccess,
    error: mockMessageError,
    warning: mockMessageWarning,
    info: vi.fn()
  })
}))

vi.mock("@/services/note-keywords", () => ({
  getAllNoteKeywordStats: vi.fn(async () => []),
  searchNoteKeywords: vi.fn(async () => [])
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setHistory: vi.fn(),
      setMessages: vi.fn(),
      setHistoryId: vi.fn(),
      setServerChatId: vi.fn(),
      setServerChatState: vi.fn(),
      setServerChatTopic: vi.fn(),
      setServerChatClusterId: vi.fn(),
      setServerChatSource: vi.fn(),
      setServerChatExternalRef: vi.fn()
    })
}))

vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return {
    ...actual,
    getSetting: mockGetSetting,
    clearSetting: mockClearSetting
  }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getChat: vi.fn(async () => null),
    listChatMessages: vi.fn(async () => []),
    getCharacter: vi.fn(async () => null)
  }
}))

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: ({ onSelectNote }: { onSelectNote: (id: string) => void }) => (
    <div data-testid="notes-list-panel">
      <button
        type="button"
        data-testid="notes-list-select-note-1"
        onClick={() => onSelectNote("note-1")}
      >
        Select note 1
      </button>
    </div>
  )
}))

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage />
    </QueryClientProvider>
  )
}

describe("NotesManagerPage stage 23 responsive mobile layout", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setViewportWidth(1024)
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)

    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/?")) {
        return { items: [], pagination: { total_items: 1, total_pages: 1 } }
      }
      if (path === "/api/v1/admin/notes/title-settings" && method === "GET") {
        return {
          llm_enabled: false,
          default_strategy: "heuristic",
          effective_strategy: "heuristic",
          strategies: ["heuristic"]
        }
      }
      if (path === "/api/v1/notes/note-1" && method === "GET") {
        return {
          id: "note-1",
          title: "Selected note title",
          content: "Selected note content",
          metadata: { keywords: [] },
          version: 1,
          last_modified: "2026-02-18T10:00:00.000Z"
        }
      }
      return {}
    })
  })

  it("moves focus through the actual offcanvas sidebar ref and returns it on Escape", async () => {
    setViewportWidth(375)
    renderPage()
    const opener = screen.getByTestId("notes-mobile-open-list-button")
    opener.focus()
    fireEvent.click(opener)
    const sidebar = screen.getByTestId("notes-list-region")
    await waitFor(() => expect(sidebar.querySelector("[data-notes-search-input]")).toHaveFocus())
    fireEvent.keyDown(sidebar.querySelector("[data-notes-search-input]")!, { key: "Escape" })
    await waitFor(() => expect(opener).toHaveFocus())
    expect(sidebar).toHaveAttribute("inert")
  })

  it.each([375, 1024])("removes the hidden sidebar from keyboard and screen-reader navigation at %ipx and restores it when opened", async (width) => {
    setViewportWidth(width)
    renderPage()
    const sidebar = screen.getByTestId("notes-list-region")
    if (width >= 768) {
      fireEvent.click(screen.getByTestId("notes-desktop-sidebar-toggle"))
    }
    await waitFor(() => {
      expect(sidebar).toHaveAttribute("inert")
      expect(sidebar).toHaveAttribute("aria-hidden", "true")
    })

    fireEvent.click(screen.getByRole("link", { name: "Skip to notes list" }))
    await waitFor(() => {
      expect(sidebar).not.toHaveAttribute("inert")
      expect(sidebar).not.toHaveAttribute("aria-hidden")
      expect(sidebar).toHaveFocus()
    })

    fireEvent.click(screen.getByTestId(
      width < 768 ? "notes-mobile-sidebar-backdrop" : "notes-desktop-sidebar-toggle"
    ))
    await waitFor(() => {
      expect(sidebar).toHaveAttribute("inert")
      expect(sidebar).toHaveAttribute("aria-hidden", "true")
    })
  })

  it("uses mobile single-panel mode below 768 and desktop split mode at 768+", async () => {
    const { rerender } = renderPage()

    expect(screen.getByTestId("notes-desktop-sidebar-toggle")).toBeInTheDocument()
    expect(screen.queryByTestId("notes-mobile-open-list-button")).not.toBeInTheDocument()

    for (const width of [320, 375]) {
      setViewportWidth(width)
      rerender(
        <QueryClientProvider
          client={
            new QueryClient({
              defaultOptions: {
                queries: { retry: false },
                mutations: { retry: false }
              }
            })
          }
        >
          <NotesManagerPage />
        </QueryClientProvider>
      )

      await waitFor(() => {
        expect(screen.getByTestId("notes-mobile-open-list-button")).toBeInTheDocument()
      })
      expect(screen.queryByTestId("notes-desktop-sidebar-toggle")).not.toBeInTheDocument()
    }

    for (const width of [768, 1024]) {
      setViewportWidth(width)
      rerender(
        <QueryClientProvider
          client={
            new QueryClient({
              defaultOptions: {
                queries: { retry: false },
                mutations: { retry: false }
              }
            })
          }
        >
          <NotesManagerPage />
        </QueryClientProvider>
      )

      await waitFor(() => {
        expect(screen.getByTestId("notes-desktop-sidebar-toggle")).toBeInTheDocument()
      })
      expect(screen.queryByTestId("notes-mobile-open-list-button")).not.toBeInTheDocument()
    }
  })

  it("fills the viewport frame with no top band or window-sized panels (NO-01)", async () => {
    renderPage()
    const frame = screen.getByTestId("notes-page-frame")
    // mt-16 left an ~80px empty band under the app header.
    expect(frame.className).not.toContain("mt-16")
    expect(frame.className).toContain("h-full")
    expect(frame.className).toContain("min-h-0")
    // Panels stretch to the frame instead of innerHeight-120px.
    const toggle = screen.getByTestId("notes-desktop-sidebar-toggle")
    expect(toggle.style.height).toBe("")
    expect(toggle.style.minHeight).toBe("")
    expect(screen.getByTestId("notes-list-region").style.height).toBe("")
  })

  // NO-01 frames /notes to the viewport, so the editor body has a definite
  // height. A full-height split grid would clamp to it on narrow screens and
  // its stacked editor and preview would spill under the word-count footer.
  it("lets the stacked split view grow below lg and fills the height only side by side", async () => {
    renderPage()
    fireEvent.click(await screen.findByRole("button", { name: "Split" }))

    const grid = await screen.findByTestId("notes-split-grid")
    expect(grid.className.split(/\s+/)).not.toContain("h-full")
    expect(grid.className).toContain("lg:h-full")
  })

  it.each([760, 1440])("skips to the inspector and resumes writing at %ipx without changing the note address", async (width) => {
    setViewportWidth(width)
    localStorage.setItem("notes-inspector-open", "false")
    const user = userEvent.setup()
    renderPage()
    const editor = await screen.findByRole("textbox", { name: "Note content" })
    expect(screen.queryByRole("link", { name: "Skip to note inspector" })).toBeNull()
    fireEvent.change(editor, {
      target: { value: Array.from({ length: 24 }, (_, index) => "## Section " + index).join("\n\n") }
    })
    const toggle = await screen.findByTestId("notes-inspector-toggle")
    const address = location.href
    expect(toggle).toHaveAttribute("aria-expanded", "false")
    expect(toggle).not.toHaveAttribute("aria-controls")
    toggle.focus()
    await user.keyboard("{Enter}")
    const rail = await screen.findByTestId("notes-inspector-rail")
    expect(toggle).toHaveAttribute("aria-expanded", "true")
    expect(toggle).toHaveAttribute("aria-controls", rail.id)
    await user.tab()
    const skip = screen.getByRole("link", { name: "Skip to note inspector" })
    expect(skip).toHaveFocus()
    expect(skip).toHaveAttribute("href", "#" + rail.id)
    await user.keyboard("{Enter}")
    expect(rail).toHaveFocus()
    await user.tab()
    expect(screen.getByRole("link", { name: "Back to editor" })).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(editor).toHaveFocus()
    expect(location.href).toBe(address)
    expect(rail).toBeInTheDocument()
    if (width === 760) {
      await user.click(screen.getByRole("button", { name: "More actions" }))
      await user.click(await screen.findByRole("menuitem", { name: "Preview" }))
    } else {
      await user.click(screen.getByRole("button", { name: "Preview" }))
    }
    await user.click(screen.getByRole("link", { name: "Back to editor" }))
    expect(screen.getByTestId("notes-editor-region")).toHaveFocus()
    expect(location.href).toBe(address)
    await user.click(screen.getByTestId("notes-inspector-close"))
    expect(toggle).toHaveFocus()
    expect(toggle).not.toHaveAttribute("aria-controls")
    expect(skip).not.toBeInTheDocument()
    expect(rail).not.toBeInTheDocument()
  })

  it("keeps a long narrow note and its outline in separate scroll areas", async () => {
    setViewportWidth(760)
    renderPage()
    const editor = await screen.findByRole("textbox", { name: "Note content" })
    fireEvent.change(editor, {
      target: { value: Array.from({ length: 24 }, (_, index) => "## Section " + index).join("\n\n") },
    })
    const body = screen.getByTestId("notes-editor-body")
    fireEvent.click(await screen.findByTestId("notes-inspector-toggle"))
    const rail = await screen.findByTestId("notes-inspector-rail")
    expect(body).toContainElement(editor)
    expect(body).not.toContainElement(rail)
    expect(rail.parentElement).toBe(body.parentElement)
    expect(body).toHaveClass("min-h-0", "overflow-auto")
    expect(rail).toHaveClass("overflow-auto", "max-h-[min(14rem,35%)]")
    expect(body.parentElement).toHaveClass("gap-[min(1rem,5%)]")
  })

  // AX-15 (#3124): the list toggles must say whether the list is shown and
  // which region they control, not only flip a chevron.
  it("tells assistive technology whether the notes list is shown", async () => {
    const { rerender } = renderPage()

    const desktopToggle = screen.getByTestId("notes-desktop-sidebar-toggle")
    expect(desktopToggle).toHaveAttribute("aria-controls", "notes-list-region")
    expect(desktopToggle).toHaveAttribute("aria-expanded", "true")

    fireEvent.click(desktopToggle)
    await waitFor(() => {
      expect(screen.getByTestId("notes-desktop-sidebar-toggle")).toHaveAttribute(
        "aria-expanded",
        "false"
      )
    })

    setViewportWidth(375)
    rerender(
      <QueryClientProvider
        client={
          new QueryClient({
            defaultOptions: {
              queries: { retry: false },
              mutations: { retry: false }
            }
          })
        }
      >
        <NotesManagerPage />
      </QueryClientProvider>
    )

    const browse = await screen.findByTestId("notes-mobile-open-list-button")
    expect(browse).toHaveAttribute("aria-controls", "notes-list-region")
    expect(browse).toHaveAttribute("aria-expanded", "false")

    fireEvent.click(browse)
    await waitFor(() => {
      expect(screen.getByTestId("notes-mobile-open-list-button")).toHaveAttribute(
        "aria-expanded",
        "true"
      )
    })
  })

  // AX-15 (#3124): the app sidebar's toggle is also called "Expand sidebar",
  // so the notes toggle names the notes sidebar to stay distinct.
  it("names the notes sidebar toggle apart from the app sidebar toggle", async () => {
    renderPage()

    const desktopToggle = screen.getByTestId("notes-desktop-sidebar-toggle")
    expect(desktopToggle).toHaveAccessibleName("Collapse notes sidebar")

    fireEvent.click(desktopToggle)
    await waitFor(() => {
      expect(screen.getByTestId("notes-desktop-sidebar-toggle")).toHaveAccessibleName(
        "Expand notes sidebar"
      )
    })
  })

  it("preserves the expanded desktop sidebar after a mobile round trip", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const page = () => <QueryClientProvider client={client}><NotesManagerPage /></QueryClientProvider>
    const { rerender } = render(page())
    expect(screen.getByTestId("notes-list-region")).not.toHaveAttribute("inert")

    setViewportWidth(375)
    rerender(page())
    await waitFor(() => {
      expect(screen.getByTestId("notes-mobile-open-list-button")).toBeInTheDocument()
      expect(screen.getByTestId("notes-list-region")).toHaveAttribute("inert")
    })

    setViewportWidth(1024)
    rerender(page())
    await waitFor(() => {
      expect(screen.getByTestId("notes-desktop-sidebar-toggle")).toHaveAttribute("aria-label", "Collapse notes sidebar")
      expect(screen.getByTestId("notes-list-region")).not.toHaveAttribute("inert")
      expect(screen.getByTestId("notes-list-region")).not.toHaveAttribute("aria-hidden")
    })
  })

  it("restores desktop sidebar collapse state after returning from mobile", async () => {
    const { rerender } = renderPage()
    const listRegion = screen.getByTestId("notes-list-region")
    expect(listRegion.className).toContain("w-[300px]")

    fireEvent.click(screen.getByTestId("notes-desktop-sidebar-toggle"))
    await waitFor(() => {
      expect(screen.getByTestId("notes-list-region").className).toContain("w-0 overflow-hidden")
    })

    setViewportWidth(375)
    rerender(
      <QueryClientProvider
        client={
          new QueryClient({
            defaultOptions: {
              queries: { retry: false },
              mutations: { retry: false }
            }
          })
        }
      >
        <NotesManagerPage />
      </QueryClientProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("notes-list-region").className).toContain("-translate-x-full")
    })

    setViewportWidth(1024)
    rerender(
      <QueryClientProvider
        client={
          new QueryClient({
            defaultOptions: {
              queries: { retry: false },
              mutations: { retry: false }
            }
          })
        }
      >
        <NotesManagerPage />
      </QueryClientProvider>
    )

    await waitFor(() => {
      expect(screen.getByTestId("notes-list-region").className).toContain("w-0 overflow-hidden")
    })
  })

  it("keeps selected note loaded across mobile/desktop mode switches and closes mobile list on select", async () => {
    setViewportWidth(375)
    const { rerender } = renderPage()

    fireEvent.click(screen.getByTestId("notes-mobile-open-list-button"))
    await waitFor(() => {
      expect(screen.getByTestId("notes-list-region").className).toContain("translate-x-0")
    })

    fireEvent.click(screen.getByTestId("notes-list-select-note-1"))
    await waitFor(() => {
      expect(screen.getByPlaceholderText("Title")).toHaveValue("Selected note title")
    })
    expect(screen.getByTestId("notes-list-region").className).toContain("-translate-x-full")

    setViewportWidth(1024)
    rerender(
      <QueryClientProvider
        client={
          new QueryClient({
            defaultOptions: {
              queries: { retry: false },
              mutations: { retry: false }
            }
          })
        }
      >
        <NotesManagerPage />
      </QueryClientProvider>
    )

    await waitFor(() => {
      expect(screen.getByPlaceholderText("Title")).toHaveValue("Selected note title")
    })
  })

  it("keeps mobile controls non-overlapping and honors reduced-motion users", async () => {
    setViewportWidth(375)
    renderPage()

    await waitFor(() => {
      expect(screen.getByTestId("notes-mobile-open-list-button")).toBeInTheDocument()
    })

    expect(screen.queryByTestId("notes-study-menu-button")).not.toBeInTheDocument()
    expect(screen.getByTestId("notes-list-region").className).toContain(
      "motion-reduce:transition-none"
    )
  })

  it("keeps the first-draft title field usable on mobile", async () => {
    setViewportWidth(375)
    renderPage()

    // The blank editor is already a draft (NO-04): no create click needed.
    expect(screen.queryByTestId("notes-editor-empty-create")).not.toBeInTheDocument()
    const titleInput = await screen.findByRole("textbox", { name: "Note title" })
    expect(screen.getByTestId("notes-title-row")).toHaveClass("flex-wrap")
    expect(titleInput).toHaveClass("!min-w-full")
    expect(titleInput).toHaveClass("sm:!min-w-[18rem]")
    expect(titleInput).toHaveClass("flex-1")
  })
})
