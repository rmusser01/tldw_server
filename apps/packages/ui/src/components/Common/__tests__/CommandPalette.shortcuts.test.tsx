import React from "react"
import { describe, it, expect, vi } from "vitest"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter, useLocation, useNavigate } from "react-router-dom"
import { CommandPalette } from "../CommandPalette"
import {
  formatShortcut,
  isMac,
  type ShortcutModifier
} from "@/hooks/useKeyboardShortcuts"
import type { ShortcutConfig } from "@/hooks/keyboard/useShortcutConfig"
import { CHAT_PATH } from "@/routes/route-paths"
import {
  SETTINGS_NAVIGATION_REQUEST_EVENT,
  type SettingsNavigationRequestDetail
} from "@/utils/settings-return"

const mockShortcutConfig: ShortcutConfig = {
  focusTextarea: { key: "Escape", shiftKey: true },
  newChat: { key: "u", ctrlKey: true, shiftKey: true },
  toggleSidebar: { key: "b", ctrlKey: true },
  toggleChatMode: { key: "e", ctrlKey: true },
  toggleWebSearch: { key: "w", altKey: true },
  toggleQuickChatHelper: { key: "h", ctrlKey: true, shiftKey: true },
  modePlayground: { key: "1", altKey: true },
  modeSources: { key: "2", altKey: true },
  modeMedia: { key: "3", altKey: true },
  modeKnowledge: { key: "4", altKey: true },
  modeNotes: { key: "5", altKey: true },
  modePrompts: { key: "6", altKey: true },
  modeFlashcards: { key: "7", altKey: true },
  modeWorldBooks: { key: "8", altKey: true },
  modeDictionaries: { key: "9", altKey: true },
  modeCharacters: { key: "0", altKey: true }
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValue?: string) => defaultValue ?? key
  })
}))

vi.mock("@/hooks/keyboard/useShortcutConfig", () => ({
  useShortcutConfig: () => ({
    shortcuts: mockShortcutConfig,
    updateShortcut: vi.fn(),
    resetShortcuts: vi.fn(),
    resetShortcut: vi.fn()
  })
}))

const toCommandModifiers = (shortcut: {
  ctrlKey?: boolean
  altKey?: boolean
  shiftKey?: boolean
  metaKey?: boolean
}): ShortcutModifier[] => {
  const modifiers: ShortcutModifier[] = []
  if (shortcut.metaKey) modifiers.push("meta")
  if (shortcut.ctrlKey) modifiers.push("ctrl")
  if (shortcut.altKey) modifiers.push("alt")
  if (shortcut.shiftKey) modifiers.push("shift")
  return modifiers
}

const expectedShortcutLabel = (shortcut: {
  key: string
  ctrlKey?: boolean
  altKey?: boolean
  shiftKey?: boolean
  metaKey?: boolean
}): string =>
  formatShortcut({
    key: shortcut.key,
    modifiers: toCommandModifiers(shortcut)
  })

describe("CommandPalette shortcut hints", () => {
  const LocationProbe = () => {
    const location = useLocation()

    return <div data-testid="current-route">{location.pathname}</div>
  }

  it("routes the Go to Chat command to the chat page", async () => {
    render(
      <MemoryRouter initialEntries={["/settings"]}>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
        <LocationProbe />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    const goToChat = await screen.findByRole("option", { name: /Go to Chat/i })

    expect(goToChat).toHaveAttribute("data-command-id", "nav-chat")
    expect(goToChat).toHaveAttribute("data-target-path", CHAT_PATH)

    fireEvent.click(goToChat)

    expect(screen.getByTestId("current-route")).toHaveTextContent(CHAT_PATH)
  })

  it("guards injected route commands and closes after declined or allowed navigation", async () => {
    const destination = "/prompts?edit=favorite"
    const commandAction = vi.fn()
    const transitions = vi.fn()
    const PromptPalette = () => {
      const navigate = useNavigate()

      return (
        <CommandPalette
          additionalCommands={[{
            id: "favorite-prompt",
            label: "Favorite prompt",
            icon: <span aria-hidden="true" />,
            targetPath: destination,
            action: () => {
              commandAction()
              navigate(destination)
            },
            category: "prompt"
          }]}
        />
      )
    }
    const RouteTransitionProbe = () => {
      const location = useLocation()
      const route = `${location.pathname}${location.search}`
      React.useEffect(() => {
        transitions(route)
      }, [route])

      return <div data-testid="guarded-route">{route}</div>
    }

    render(
      <MemoryRouter initialEntries={["/settings/prompt"]}>
        <PromptPalette />
        <RouteTransitionProbe />
      </MemoryRouter>
    )
    expect(transitions).toHaveBeenLastCalledWith("/settings/prompt")
    transitions.mockClear()

    const declineNavigation = vi.fn((event: Event) => {
      event.preventDefault()
    })
    window.addEventListener(
      SETTINGS_NAVIGATION_REQUEST_EVENT,
      declineNavigation,
      { once: true }
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    fireEvent.click(
      await screen.findByRole("option", { name: "Favorite prompt" })
    )

    expect(declineNavigation).toHaveBeenCalledOnce()
    expect((declineNavigation.mock.calls[0][0] as CustomEvent<
      SettingsNavigationRequestDetail
    >).detail).toEqual({ destination })
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    )
    expect(screen.getByTestId("guarded-route")).toHaveTextContent(
      "/settings/prompt"
    )
    expect(commandAction).not.toHaveBeenCalled()
    expect(transitions).not.toHaveBeenCalled()

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    const searchInput = await screen.findByRole("combobox", {
      name: "Search commands"
    })
    fireEvent.change(searchInput, { target: { value: "Favorite prompt" } })
    await screen.findByRole("option", { name: "Favorite prompt" })
    fireEvent.keyDown(searchInput, { key: "Enter" })

    await waitFor(() =>
      expect(screen.getByTestId("guarded-route")).toHaveTextContent(destination)
    )
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    expect(commandAction).toHaveBeenCalledOnce()
    expect(transitions).toHaveBeenCalledOnce()
    expect(transitions).toHaveBeenCalledWith(destination)
  })

  it.each([
    ["Find conversations", "Find chats", "Search chat history"],
    ["Ingest Current Page", "Add files or links", "Open Quick Ingest to choose what to add"]
  ])("finds the renamed %s action and activates it once", async (query, label, hint) => {
    const find = vi.fn()
    const add = vi.fn()
    render(
      <MemoryRouter>
        <CommandPalette scope="sidepanel" onSearchHistory={find} onIngestPage={add} />
      </MemoryRouter>
    )
    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    const search = await screen.findByRole("combobox", { name: "Search commands" })
    fireEvent.change(search, { target: { value: query } })
    const option = screen.getByRole("option", { selected: true })
    expect(option).toHaveAccessibleName(`${label} ${hint}`)
    fireEvent.keyDown(search, { key: "Enter" })
    expect(find).toHaveBeenCalledTimes(label === "Find chats" ? 1 : 0)
    expect(add).toHaveBeenCalledTimes(label === "Add files or links" ? 1 : 0)
  })

  it("shows configured shortcut hints only for actions with real keyboard bindings", async () => {
    render(
      <MemoryRouter>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    expect(await screen.findByRole("dialog")).toBeInTheDocument()

    const newChat = screen.getByRole("option", { name: /New Chat/i })
    expect(
      within(newChat).getByText(expectedShortcutLabel(mockShortcutConfig.newChat))
    ).toBeInTheDocument()

    // W5-9: Ctrl+E and Alt+W are bound only in the side panel. On the full
    // page Mod+E is Switch model, so these toggles advertise no key here.
    const toggleContext = screen.getByRole("option", {
      name: /Toggle Search & Context/i
    })
    expect(toggleContext.querySelector("kbd")).toBeNull()

    const toggleWeb = screen.getByRole("option", { name: /Toggle web search/i })
    expect(toggleWeb.querySelector("kbd")).toBeNull()

    const toggleSidebar = screen.getByRole("option", {
      name: /Toggle Sidebar/i
    })
    expect(
      within(toggleSidebar).getByText(
        expectedShortcutLabel(mockShortcutConfig.toggleSidebar)
      )
    ).toBeInTheDocument()
    // XP-11: off /chat the sidebar holds no chats, so it isn't "the chat sidebar".
    expect(toggleSidebar).toHaveTextContent("Show or hide the sidebar")
    expect(toggleSidebar).not.toHaveTextContent(/chat sidebar/i)

    const goToMedia = screen.getByRole("option", { name: /Go to Media/i })
    expect(goToMedia.querySelector("kbd")).toBeNull()

    const goToSettings = screen.getByRole("option", { name: /Go to Settings/i })
    expect(goToSettings.querySelector("kbd")).toBeNull()

    const addContent = screen.getByRole("option", {
      name: /Add files or links/i
    })
    expect(addContent.querySelector("kbd")).toBeNull()

    const switchModel = screen.getByRole("option", { name: /Switch Model/i })
    expect(switchModel.querySelector("kbd")).toBeNull()
  })

  it("applies focus-visible ring classes to modal input and command options", async () => {
    render(
      <MemoryRouter>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    expect(await screen.findByRole("dialog")).toBeInTheDocument()

    const searchInput = screen.getByPlaceholderText(/Search commands, settings, and prompts/i)
    expect(searchInput.className).toContain("focus-visible:ring-2")
    expect(searchInput.className).toContain("focus-visible:ring-focus")
    expect(searchInput.className).toContain("focus-visible:ring-offset-2")
    expect(searchInput.className).toContain("focus-visible:ring-offset-bg")

    const newChat = screen.getByRole("option", { name: /New Chat/i })
    expect(newChat.className).toContain("focus-visible:ring-2")
    expect(newChat.className).toContain("focus-visible:ring-focus")
    expect(newChat.className).toContain("focus-visible:ring-offset-2")
    expect(newChat.className).toContain("focus-visible:ring-offset-bg")
  })

  it("disables the global Cmd/Ctrl+K shortcut on the research workspace route", async () => {
    render(
      <MemoryRouter initialEntries={["/research-workspace"]}>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    fireEvent.keyDown(document, isMac
      ? { key: "k", metaKey: true }
      : { key: "k", ctrlKey: true })

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    expect(await screen.findByRole("dialog")).toBeInTheDocument()
  })

  it("opens from a window-level Ctrl+K event on standard routes", async () => {
    render(
      <MemoryRouter>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    fireEvent.keyDown(window, { key: "k", ctrlKey: true })

    expect(await screen.findByRole("dialog")).toBeInTheDocument()
  })

  it("focuses the palette search field and restores focus to the event opener on Escape", async () => {
    render(
      <MemoryRouter>
        <button type="button">Open palette from header</button>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    const opener = screen.getByRole("button", { name: "Open palette from header" })
    opener.focus()

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    const searchInput = await screen.findByRole("combobox", {
      name: "Search commands"
    })
    expect(searchInput).toHaveFocus()

    fireEvent.keyDown(searchInput, { key: "k", ctrlKey: true })
    expect(searchInput).toHaveFocus()

    fireEvent.keyDown(document, { key: "Escape" })

    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    )
    await waitFor(() => expect(opener).toHaveFocus())
  })

  it("restores focus to the keyboard shortcut opener after closing", async () => {
    render(
      <MemoryRouter>
        <input aria-label="composer" />
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    const composer = screen.getByRole("textbox", { name: "composer" })
    composer.focus()

    fireEvent.keyDown(composer, { key: "k", ctrlKey: true })

    expect(
      await screen.findByRole("combobox", { name: "Search commands" })
    ).toHaveFocus()

    fireEvent.keyDown(document, { key: "Escape" })

    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    )
    await waitFor(() => expect(composer).toHaveFocus())
  })

  it("routes the Go to Chat command to the chat page", async () => {
    render(
      <MemoryRouter initialEntries={["/settings"]}>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
        <LocationProbe />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    const goToChat = await screen.findByRole("option", { name: /Go to Chat/i })
    fireEvent.click(goToChat)

    expect(screen.getByTestId("current-route")).toHaveTextContent("/chat")
  })

  it("closes on Escape while the palette is open", async () => {
    render(
      <MemoryRouter>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    expect(await screen.findByRole("dialog")).toBeInTheDocument()

    // While open, Escape is handled (default prevented) and closes the palette.
    const defaultNotPrevented = fireEvent.keyDown(document, { key: "Escape" })
    expect(defaultNotPrevented).toBe(false)
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    )
  })

  it("does not swallow Escape while the palette is closed", () => {
    render(
      <MemoryRouter>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
      </MemoryRouter>
    )

    // Closed: the Escape shortcut must be inactive so Escape stays available for
    // other overlays (antd Drawer/Modal). fireEvent returns true when no handler
    // called preventDefault.
    const defaultNotPrevented = fireEvent.keyDown(document, { key: "Escape" })
    expect(defaultNotPrevented).toBe(true)
  })

  it("routes the Go to MCP Hub command to the product hub page", async () => {
    render(
      <MemoryRouter initialEntries={["/settings"]}>
        <CommandPalette
          onNewChat={vi.fn()}
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onIngestPage={vi.fn()}
          onSwitchModel={vi.fn()}
          onToggleSidebar={vi.fn()}
        />
        <LocationProbe />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    const goToMcpHub = await screen.findByRole("option", {
      name: /Go to MCP Hub/i
    })
    fireEvent.click(goToMcpHub)

    expect(screen.getByTestId("current-route")).toHaveTextContent("/mcp-hub")
  })
  it("names the side panel's Ctrl+E mode 'chat with current page', like its menu and help sheet (XS-08)", async () => {
    render(
      <MemoryRouter>
        <CommandPalette scope="sidepanel" onToggleRag={vi.fn()} />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    expect(
      screen.getByRole("option", { name: /Toggle chat with current page/i })
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("option", { name: /Toggle Search & Context/i })
    ).not.toBeInTheDocument()
  })

  it("shows the side panel's own Ctrl+E and Alt+W on its toggles (W5-9)", async () => {
    render(
      <MemoryRouter>
        <CommandPalette
          scope="sidepanel"
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onSwitchModel={vi.fn()}
        />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    const chatWithPage = screen.getByRole("option", {
      name: /Toggle chat with current page/i
    })
    expect(
      within(chatWithPage).getByText(
        expectedShortcutLabel(mockShortcutConfig.toggleChatMode)
      )
    ).toBeInTheDocument()
    const toggleWeb = screen.getByRole("option", { name: /Toggle web search/i })
    expect(
      within(toggleWeb).getByText(
        expectedShortcutLabel(mockShortcutConfig.toggleWebSearch)
      )
    ).toBeInTheDocument()
    // The side panel binds nothing to Switch Model.
    const switchModel = screen.getByRole("option", { name: /Switch Model/i })
    expect(switchModel.querySelector("kbd")).toBeNull()
  })

  it("shows the full page's Mod+E on Switch Model on /chat, where it is bound (W5-9)", async () => {
    render(
      <MemoryRouter initialEntries={[CHAT_PATH]}>
        <CommandPalette
          onToggleRag={vi.fn()}
          onToggleWebSearch={vi.fn()}
          onSwitchModel={vi.fn()}
        />
      </MemoryRouter>
    )

    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))

    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    const switchModel = screen.getByRole("option", { name: /Switch Model/i })
    expect(
      within(switchModel).getByText(
        formatShortcut({ key: "e", modifiers: ["meta"] })
      )
    ).toBeInTheDocument()
    const toggleContext = screen.getByRole("option", {
      name: /Toggle Search & Context/i
    })
    expect(toggleContext.querySelector("kbd")).toBeNull()
  })
})
