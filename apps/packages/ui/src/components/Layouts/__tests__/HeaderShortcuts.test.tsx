import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"
import { HeaderShortcuts } from "../HeaderShortcuts"
import { PageHelpModalHost } from "@/components/Common/PageHelpModalHost"
import { useTutorialStore } from "@/store/tutorials"
import { getHeaderShortcutItems } from "../header-shortcut-items"
import { HEADER_SHORTCUT_IDS } from "@/services/settings/ui-settings"

const mockState = vi.hoisted(() => ({
  expanded: false,
  launcherView: "current" as "current" | "legacy",
  setExpanded: vi.fn().mockResolvedValue(undefined),
  setLauncherView: vi.fn().mockResolvedValue(undefined),
  setSelection: vi.fn().mockResolvedValue(undefined)
}))

const mockUseSetting = vi.hoisted(() => vi.fn())
const mockT = vi.hoisted(() => (key: string, fallback?: string) => fallback ?? key)

const ALL_SHORTCUT_IDS = [...HEADER_SHORTCUT_IDS]

/* ------------------------------------------------------------------ */
/*  Mocks                                                              */
/* ------------------------------------------------------------------ */

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: mockT,
    i18n: { language: "en" }
  })
}))

vi.mock("@/hooks/useKeyboardShortcuts", async importOriginal => ({
  ...await importOriginal<typeof import("@/hooks/useKeyboardShortcuts")>(),
  isMac: false
}))

vi.mock("@/hooks/useSetting", () => ({
  useSetting: mockUseSetting
}))

vi.mock("@/services/settings/ui-settings", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/ui-settings")>()
  return {
    ...actual,
    HEADER_SHORTCUTS_EXPANDED_SETTING: { key: "header_shortcuts_expanded", defaultValue: false },
    HEADER_SHORTCUTS_LAUNCHER_VIEW_SETTING: {
      key: "header_shortcuts_launcher_view",
      defaultValue: "current"
    },
    HEADER_SHORTCUT_SELECTION_SETTING: { key: "header_shortcut_selection", defaultValue: [] }
  }
})

const renderWithRouter = (ui: React.ReactElement, initialRoute = "/") =>
  render(<MemoryRouter initialEntries={[initialRoute]}>{ui}</MemoryRouter>)

const getShortcutLink = (
  container: HTMLElement,
  label: string
): HTMLAnchorElement => {
  const link = within(container).getByText(label).closest("a")
  expect(link).toBeTruthy()
  return link as HTMLAnchorElement
}

/* ------------------------------------------------------------------ */
/*  Tests                                                              */
/* ------------------------------------------------------------------ */

describe("HeaderShortcuts launcher modal", () => {
  it("names the page navigator by its purpose and leaves ? to the one help surface", async () => {
    useTutorialStore.getState().closeHelpModal()
    function Shell() {
      const [expanded, setExpanded] = React.useState(false)
      return <><button onClick={() => setExpanded(true)}>Show pages</button><HeaderShortcuts expanded={expanded} onExpandedChange={setExpanded} /><PageHelpModalHost /></>
    }
    renderWithRouter(<Shell />, "/chat")
    const trigger = screen.getByRole("button", { name: "Show pages" })
    trigger.focus()
    fireEvent.keyDown(trigger, { key: "?", shiftKey: true })
    expect(await screen.findByRole("dialog", { name: "Page Help" })).toBeVisible()
    expect(screen.getAllByRole("dialog")).toHaveLength(1)
    expect(screen.queryByRole("dialog", { name: "Pages" })).not.toBeInTheDocument()
    fireEvent.keyDown(document, { key: "Escape" })
    expect(trigger).toHaveFocus()
    fireEvent.click(trigger)
    expect(screen.getByRole("dialog", { name: "Pages" })).toBeVisible()
    expect(screen.getByPlaceholderText("Search pages...")).toBeVisible()
  })

  beforeEach(() => {
    vi.clearAllMocks()
    mockState.expanded = false
    mockState.launcherView = "current"
    mockState.setExpanded = vi.fn().mockResolvedValue(undefined)
    mockState.setLauncherView = vi.fn().mockResolvedValue(undefined)
    mockState.setSelection = vi.fn().mockResolvedValue(undefined)

    mockUseSetting.mockImplementation((setting: { key: string }) => {
      if (setting.key === "header_shortcuts_expanded") {
        return [mockState.expanded, mockState.setExpanded]
      }
      if (setting.key === "header_shortcuts_launcher_view") {
        return [mockState.launcherView, mockState.setLauncherView]
      }
      return [ALL_SHORTCUT_IDS, mockState.setSelection]
    })
  })

  it.each(["current", "legacy"] as const)(
    "tracks the active page from search in the %s view",
    (view) => {
      mockState.launcherView = view
      const close = vi.fn()
      renderWithRouter(<HeaderShortcuts expanded onExpandedChange={close} />)
      const search = screen.getByRole("combobox", { name: /Search pages/ })
      search.focus()
      const list = screen.getByRole("listbox")
      const options = within(list).getAllByRole("option")
      expect(search).toHaveAttribute("aria-controls", list.id)
      expect(search).toHaveAttribute("aria-expanded", "true")
      expect(options[0].id).toBeTruthy()
      expect(search).toHaveAttribute("aria-activedescendant", options[0].id)
      fireEvent.keyDown(search, { key: "ArrowDown" })
      expect(search).toHaveFocus()
      expect(search).toHaveAttribute("aria-activedescendant", options[1].id)
      expect(options[1]).toHaveAttribute("aria-selected", "true")
      expect(options[1]).toHaveAttribute("tabindex", "-1")
      // Scrolling an option under a stationary pointer must not redirect Enter.
      fireEvent.mouseEnter(options[0])
      expect(search).toHaveAttribute("aria-activedescendant", options[1].id)
      fireEvent.mouseMove(options[0])
      expect(search).toHaveAttribute("aria-activedescendant", options[0].id)
      for (const flags of [{ isComposing: true }, { keyCode: 229 }]) {
        for (const key of ["ArrowDown", "Enter", "Escape", "Tab"]) {
          expect(fireEvent.keyDown(search, { key, ...flags })).toBe(true)
        }
        expect(fireEvent.keyDown(search, { key: "1", ctrlKey: true, ...flags })).toBe(true)
        expect(search).toHaveFocus()
        expect(search).toHaveAttribute("aria-activedescendant", options[0].id)
      }
      expect(close).not.toHaveBeenCalled()
      fireEvent.change(search, { target: { value: "xyznonexistent" } })
      expect(screen.getByRole("status")).toHaveTextContent("No pages match")
      expect(search).toHaveAttribute("aria-expanded", "false")
      expect(search).not.toHaveAttribute("aria-controls")
      expect(search).not.toHaveAttribute("aria-activedescendant")
      fireEvent.change(search, { target: { value: "explainer" } })
      expect(search).toHaveAttribute("aria-activedescendant", screen.getByRole("option").id)
      fireEvent.keyDown(search, { key: "Enter" })
      expect(close).toHaveBeenCalledWith(false)
    }
  )

  it("leaves Enter to the focused category and view controls and tabs past options", () => {
    const close = vi.fn()
    renderWithRouter(<HeaderShortcuts expanded onExpandedChange={close} />)
    const research = screen.getByRole("button", { name: "Research" })
    const toggle = screen.getByRole("button", { name: "Legacy sheet view" })
    for (const control of [research, toggle]) {
      control.focus()
      expect(fireEvent.keyDown(control, { key: "Enter" })).toBe(true)
    }
    expect(close).not.toHaveBeenCalled()
    fireEvent.keyDown(toggle, { key: "Tab", shiftKey: true })
    expect(screen.getByRole("navigation")).toContainElement(document.activeElement as HTMLElement)
    fireEvent.click(research)
    expect(research).toHaveAttribute("aria-pressed", "true")
    expect(screen.getByRole("combobox")).toHaveFocus()
  })

  it("renders nothing when closed (expanded=false)", () => {
    const { container } = renderWithRouter(
      <HeaderShortcuts expanded={false} onExpandedChange={vi.fn()} />
    )
    expect(container.innerHTML).toBe("")
  })

  it("routes the chat shortcut directly to /chat", () => {
    const chatShortcut = getHeaderShortcutItems().find((item) => item.id === "chat")

    expect(chatShortcut?.to).toBe("/chat")
  })

  it("includes launcher shortcuts for integrations and scheduled tasks", () => {
    expect(getHeaderShortcutItems()).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          to: "/integrations",
          labelDefault: "Integrations"
        }),
        expect.objectContaining({
          to: "/mcp-hub",
          labelDefault: "MCP Hub"
        }),
        expect.objectContaining({
          to: "/scheduled-tasks",
          labelDefault: "Scheduled Tasks"
        }),
        expect.objectContaining({
          to: "/admin/integrations",
          labelDefault: "Workspace Integrations"
        })
      ])
    )
  })

  it("shows MCP Hub in the automation launcher group and search results", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const nav = screen.getByLabelText("Categories")
    fireEvent.click(within(nav).getByText("Automation & Agents"))

    expect(screen.getByText("MCP Hub")).toBeInTheDocument()

    const input = screen.getByPlaceholderText("Search pages...")
    fireEvent.change(input, { target: { value: "mcp" } })

    const listbox = screen.getByRole("listbox")
    expect(within(listbox).getByText("MCP Hub")).toBeInTheDocument()
  })

  it("renders a dialog when open (expanded=true)", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )
    expect(screen.getByRole("dialog")).toBeInTheDocument()
  })

  it("shows search input placeholder", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )
    expect(screen.getByPlaceholderText("Search pages...")).toBeInTheDocument()
  })

  it("shows 'All' category in sidebar", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )
    expect(screen.getByText("All")).toBeInTheDocument()
  })

  it("shows category names in sidebar", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )
    const nav = screen.getByLabelText("Categories")
    expect(within(nav).getByText("Chat & Persona")).toBeInTheDocument()
    expect(within(nav).getByText("Research")).toBeInTheDocument()
    expect(within(nav).getByText("Library")).toBeInTheDocument()
    expect(within(nav).getByText("Creation")).toBeInTheDocument()
    expect(within(nav).getByText("Planning & Learning")).toBeInTheDocument()
    expect(within(nav).getByText("Automation & Agents")).toBeInTheDocument()
    expect(within(nav).getByText("Tools")).toBeInTheDocument()
    expect(within(nav).getByText("Admin & Help")).toBeInTheDocument()
  })

  it("shows items with group headers in All mode", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )
    // Items should be visible
    expect(screen.getByText("Companion Home")).toBeInTheDocument()
    expect(screen.getByText("Chat")).toBeInTheDocument()
    expect(screen.getByText("Prompts")).toBeInTheDocument()
    expect(screen.getByText("Deep Research")).toBeInTheDocument()
    expect(screen.getByText("Repo2Txt")).toBeInTheDocument()
    expect(screen.getByText("Settings")).toBeInTheDocument()
  })

  it("lists Companion Home in the current launcher view and targets home", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/chat"
    )

    const nav = screen.getByLabelText("Categories")
    expect(within(nav).getByText("Start")).toBeInTheDocument()

    const listbox = screen.getByRole("listbox", { name: "Pages" })
    const companionHome = getShortcutLink(listbox, "Companion Home")

    expect(companionHome).toHaveAttribute("href", "/")
  })

  it("does not mark Companion Home as current in the launcher while on the chat route", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/chat"
    )

    const listbox = screen.getByRole("listbox", { name: "Pages" })
    const companionHome = getShortcutLink(listbox, "Companion Home")
    const chat = getShortcutLink(listbox, "Chat")

    expect(companionHome.className).not.toContain("border-primary")
    expect(companionHome).not.toHaveAttribute("aria-current")
    expect(chat.className).toContain("border-primary")
    expect(chat).toHaveAttribute("aria-current", "page")
  })

  it("does not expose Chat as current in the launcher on nested chat routes", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/chat/thread/1"
    )

    const listbox = screen.getByRole("listbox", { name: "Pages" })
    const companionHome = getShortcutLink(listbox, "Companion Home")
    const chat = getShortcutLink(listbox, "Chat")

    expect(companionHome).not.toHaveAttribute("aria-current")
    expect(chat.className).not.toContain("border-primary")
    expect(chat).not.toHaveAttribute("aria-current")
  })

  it("marks Companion Home as current in the launcher on the home route", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/"
    )

    const listbox = screen.getByRole("listbox", { name: "Pages" })
    const companionHome = getShortcutLink(listbox, "Companion Home")

    expect(companionHome.className).toContain("border-primary")
    expect(companionHome).toHaveAttribute("aria-current", "page")
  })

  it("does not show Content Review in the launcher modal", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const listbox = screen.getByRole("listbox")
    expect(within(listbox).queryByText("Content Review")).not.toBeInTheDocument()
  })

  it("filters items when category is clicked", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    // Click "Creation" category in the sidebar
    const nav = screen.getByLabelText("Categories")
    fireEvent.click(within(nav).getByText("Creation"))

    // Audio items should be visible
    expect(screen.getByText("STT Playground")).toBeInTheDocument()
    expect(screen.getByText("TTS Playground")).toBeInTheDocument()

    // Non-audio items should NOT be visible (in the listbox)
    const listbox = screen.getByRole("listbox")
    expect(within(listbox).queryByText("Chat")).not.toBeInTheDocument()
  })

  it("filters items by search query", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const input = screen.getByPlaceholderText("Search pages...")
    fireEvent.change(input, { target: { value: "Media" } })

    const listbox = screen.getByRole("listbox")
    expect(within(listbox).getByText("Media")).toBeInTheDocument()
    // "Chat" shouldn't match "Media"
    expect(within(listbox).queryByText("Chat")).not.toBeInTheDocument()
  })

  it("shows empty state when search has no results", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const input = screen.getByPlaceholderText("Search pages...")
    fireEvent.change(input, { target: { value: "xyznonexistent" } })

    expect(screen.getByText("No pages match your search")).toBeInTheDocument()
  })

  it.each(["current", "legacy"] as const)(
    "finds Explainer by search in the %s launcher view",
    (view) => {
      mockState.launcherView = view
      renderWithRouter(
        <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
      )

      if (view === "current") {
        fireEvent.click(
          within(screen.getByLabelText("Categories")).getByText("Research")
        )
      }
      fireEvent.change(screen.getByPlaceholderText("Search pages..."), {
        target: { value: "explainer" }
      })

      expect(
        getShortcutLink(screen.getByRole("listbox"), "Explainer")
      ).toHaveAttribute("href", "/explainer")
    }
  )

  it("calls onExpandedChange(false) when Escape is pressed", () => {
    const onExpandedChange = vi.fn()
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={onExpandedChange} />
    )

    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" })
    expect(onExpandedChange).toHaveBeenCalledWith(false)
  })

  it("calls onExpandedChange(false) when backdrop is clicked", () => {
    const onExpandedChange = vi.fn()
    const { container } = renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={onExpandedChange} />
    )

    // The backdrop is the first fixed overlay element
    const backdrop = container.parentElement!.querySelector(".fixed.inset-0")
    expect(backdrop).toBeInTheDocument()
    fireEvent.click(backdrop!)
    expect(onExpandedChange).toHaveBeenCalledWith(false)
  })

  it("shows keyboard shortcut badges for items with shortcutIndex", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    // Chat has shortcutIndex: 1, so should display "Ctrl+1" (isMac is false in mock)
    expect(screen.getByText("Ctrl+1")).toBeInTheDocument()
    expect(screen.getByText("Ctrl+2")).toBeInTheDocument()
  })

  it("displays match count badges in sidebar when searching", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const input = screen.getByPlaceholderText("Search pages...")
    fireEvent.change(input, { target: { value: "Playground" } })

    // Multiple items have "Playground" in their name, sidebar should show counts
    const nav = screen.getByLabelText("Categories")
    // All category should show total count
    const allButton = within(nav).getByText("All")
    // The count is a sibling span within the same button
    expect(allButton.closest("button")!.querySelector(".text-xs")).toBeInTheDocument()
  })

  it("renders items as NavLink elements with role=option", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const options = screen.getAllByRole("option")
    expect(options.length).toBeGreaterThan(0)
  })

  it("has aria-modal and role=dialog on the modal container", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const dialog = screen.getByRole("dialog")
    expect(dialog).toHaveAttribute("aria-modal", "true")
  })

  it("uses enlarged default modal dimensions", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const dialog = screen.getByRole("dialog")
    expect(dialog).toHaveStyle({ maxWidth: "var(--content-max-width)", maxHeight: "80vh" })
  })

  it("uses a wider left category column", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    const nav = screen.getByLabelText("Categories")
    expect(nav.className).toContain("w-56")
  })

  it("toggles between current and legacy sheet views", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    expect(screen.getByLabelText("Categories")).toBeInTheDocument()
    expect(
      screen.queryByRole("listbox", { name: "Legacy sheet" })
    ).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Legacy sheet view" }))

    expect(
      screen.queryByLabelText("Categories")
    ).not.toBeInTheDocument()
    expect(screen.getByRole("listbox", { name: "Legacy sheet" })).toBeInTheDocument()
    expect(mockState.setLauncherView).toHaveBeenCalledWith("legacy")

    fireEvent.click(screen.getByRole("button", { name: "Current view" }))
    expect(screen.getByLabelText("Categories")).toBeInTheDocument()
    expect(mockState.setLauncherView).toHaveBeenCalledWith("current")
  })

  it("lists Companion Home in the legacy sheet view", () => {
    mockState.launcherView = "legacy"

    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/chat"
    )

    const legacySheet = screen.getByRole("listbox", { name: "Legacy sheet" })
    const companionHome = getShortcutLink(legacySheet, "Companion Home")

    expect(companionHome).toHaveAttribute("href", "/")
  })

  it("does not mark Companion Home as current in the legacy sheet while on the chat route", () => {
    mockState.launcherView = "legacy"

    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/chat"
    )

    const legacySheet = screen.getByRole("listbox", { name: "Legacy sheet" })
    const companionHome = getShortcutLink(legacySheet, "Companion Home")
    const chat = getShortcutLink(legacySheet, "Chat")

    expect(companionHome).not.toHaveClass("border-border")
    expect(companionHome).not.toHaveAttribute("aria-current")
    expect(chat).toHaveClass("border-border")
    expect(chat).toHaveAttribute("aria-current", "page")
  })

  it("does not expose Chat as current in the legacy sheet on nested chat routes", () => {
    mockState.launcherView = "legacy"

    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/chat/thread/1"
    )

    const legacySheet = screen.getByRole("listbox", { name: "Legacy sheet" })
    const companionHome = getShortcutLink(legacySheet, "Companion Home")
    const chat = getShortcutLink(legacySheet, "Chat")

    expect(companionHome).not.toHaveClass("border-border")
    expect(companionHome).not.toHaveAttribute("aria-current")
    expect(chat).not.toHaveClass("border-border")
    expect(chat).not.toHaveAttribute("aria-current")
  })

  it("marks Companion Home as current in the legacy sheet on the home route", () => {
    mockState.launcherView = "legacy"

    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />,
      "/"
    )

    const legacySheet = screen.getByRole("listbox", { name: "Legacy sheet" })
    const companionHome = getShortcutLink(legacySheet, "Companion Home")
    const chat = getShortcutLink(legacySheet, "Chat")

    fireEvent.mouseEnter(chat)

    expect(companionHome).toHaveClass("border-border")
    expect(companionHome).toHaveAttribute("aria-current", "page")
    expect(chat).not.toHaveAttribute("aria-current")
  })

  it("opens in persisted legacy view mode when preference is set", () => {
    mockState.launcherView = "legacy"

    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    expect(screen.queryByLabelText("Categories")).not.toBeInTheDocument()
    expect(screen.getByRole("listbox", { name: "Legacy sheet" })).toBeInTheDocument()
  })

  it("shows footer with keyboard navigation hints", () => {
    renderWithRouter(
      <HeaderShortcuts expanded={true} onExpandedChange={vi.fn()} />
    )

    expect(screen.getByText("navigate")).toBeInTheDocument()
    expect(screen.getByText("select")).toBeInTheDocument()
    expect(screen.queryByText("toggle")).not.toBeInTheDocument()
  })
})
