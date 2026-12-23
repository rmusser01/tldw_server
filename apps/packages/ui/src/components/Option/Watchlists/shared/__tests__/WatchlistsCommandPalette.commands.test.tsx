import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import {
  WatchlistsCommandPalette,
  useWatchlistsCommands,
  type CommandPaletteCommand
} from "../WatchlistsCommandPalette"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, defaultValue?: unknown, params?: Record<string, unknown>) => {
      const base = typeof defaultValue === "string" ? defaultValue : _key
      if (!params) return base
      return base.replace(/\{\{(\w+)\}\}/g, (_match, token) =>
        params[token] != null ? String(params[token]) : `{{${token}}}`
      )
    }
  })
}))

vi.mock("antd", () => {
  const Input = React.forwardRef<HTMLInputElement, any>(
    ({ value, onChange, placeholder, prefix: _prefix, allowClear: _allowClear, ...rest }, ref) => (
      <input
        ref={ref}
        {...rest}
        aria-label={placeholder}
        value={value || ""}
        onChange={(event) => onChange?.(event)}
      />
    )
  )
  const Modal = ({ open, children }: any) => (open ? <div>{children}</div> : null)
  return { Input, Modal }
})

const HookProbe = ({
  onCommands,
  openDiscoveryChat,
  openStarterLists
}: {
  onCommands: (commands: CommandPaletteCommand[]) => void
  openDiscoveryChat?: () => void
  openStarterLists?: () => void
}) => {
  const commands = useWatchlistsCommands({
    setActiveTab: vi.fn(),
    openSourceForm: vi.fn(),
    openJobForm: vi.fn(),
    openSettings: vi.fn(),
    refreshCurrentView: vi.fn(),
    startTour: vi.fn(),
    createWatchlist: vi.fn(),
    exportSources: vi.fn(),
    exportRuns: vi.fn(),
    ...(openDiscoveryChat ? { openDiscoveryChat } : {}),
    ...(openStarterLists ? { openStarterLists } : {})
  })
  React.useEffect(() => {
    onCommands(commands)
  }, [commands, onCommands])
  return null
}

describe("WatchlistsCommandPalette command coverage", () => {
  it("offers only commands that work from anywhere on the page", () => {
    let commands: CommandPaletteCommand[] = []
    render(<HookProbe onCommands={(value) => { commands = value }} />)

    expect(commands.map((command) => command.id)).toEqual([
      "nav-overview",
      "nav-feeds",
      "nav-monitors",
      "nav-articles",
      "nav-activity",
      "nav-alerts",
      "nav-reports",
      "nav-templates",
      "create-watchlist",
      "create-feed",
      "create-monitor",
      "action-refresh",
      "action-export-sources",
      "action-export-runs",
      "action-settings",
      "action-tour"
    ])
    expect(commands.find((command) => command.id === "create-watchlist")?.label).toBe("Create Watchlist")
  })

  it("registers action-discover-feeds when openDiscoveryChat is provided and invokes it on execution", () => {
    let commands: CommandPaletteCommand[] = []
    const openDiscoveryChat = vi.fn()
    render(
      <HookProbe
        openDiscoveryChat={openDiscoveryChat}
        onCommands={(value) => {
          commands = value
        }}
      />
    )

    const discoverCmd = commands.find((command) => command.id === "action-discover-feeds")
    expect(discoverCmd).toBeDefined()
    expect(discoverCmd?.label).toBe("Discover feeds with AI")
    expect(discoverCmd?.category).toBe("action")
    expect(discoverCmd?.keywords).toEqual(
      expect.arrayContaining(["ai", "discover", "find", "rss", "feeds"])
    )

    const onClose = vi.fn()
    render(<WatchlistsCommandPalette open onClose={onClose} commands={commands} />)
    const input = screen.getByRole("combobox")
    fireEvent.change(input, { target: { value: "discover" } })
    fireEvent.keyDown(input, { key: "Enter" })

    expect(openDiscoveryChat).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("registers action-browse-starter-lists when openStarterLists is provided and invokes it on execution", () => {
    let commands: CommandPaletteCommand[] = []
    const openStarterLists = vi.fn()
    render(
      <HookProbe
        openStarterLists={openStarterLists}
        onCommands={(value) => {
          commands = value
        }}
      />
    )

    const starterListsCmd = commands.find(
      (command) => command.id === "action-browse-starter-lists"
    )
    expect(starterListsCmd).toBeDefined()
    expect(starterListsCmd?.label).toBe("Browse starter packs")
    expect(starterListsCmd?.category).toBe("action")
    expect(starterListsCmd?.keywords).toEqual(
      expect.arrayContaining([
        "starter",
        "curated",
        "packs",
        "news",
        "rss",
        "feeds",
        "onboarding"
      ])
    )

    const onClose = vi.fn()
    render(
      <WatchlistsCommandPalette open onClose={onClose} commands={commands} />
    )
    const input = screen.getByRole("combobox")
    fireEvent.change(input, { target: { value: "starter" } })
    fireEvent.keyDown(input, { key: "Enter" })

    expect(openStarterLists).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  const command = (id: string, label: string): CommandPaletteCommand => ({
    id,
    label,
    icon: <span />,
    category: "navigate",
    onExecute: vi.fn()
  })

  it("moves through results with the arrow keys and runs the active one with Enter", () => {
    const commands = [command("a", "Open Feeds"), command("b", "Open Reports"), command("c", "Open Alerts")]
    const onClose = vi.fn()
    render(<WatchlistsCommandPalette open onClose={onClose} commands={commands} />)

    const input = screen.getByRole("combobox")
    expect(input).toHaveAttribute("aria-activedescendant", "watchlists-command-a")
    fireEvent.keyDown(input, { key: "ArrowDown" })
    expect(input).toHaveAttribute("aria-activedescendant", "watchlists-command-b")
    fireEvent.keyDown(input, { key: "ArrowUp" })
    fireEvent.keyDown(input, { key: "ArrowUp" })
    expect(input).toHaveAttribute("aria-activedescendant", "watchlists-command-c")

    fireEvent.keyDown(input, { key: "Enter" })
    expect(commands[2].onExecute).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("runs the first match after typing", () => {
    const commands = [command("a", "Open Feeds"), command("b", "Open Reports")]
    render(<WatchlistsCommandPalette open onClose={vi.fn()} commands={commands} />)

    const input = screen.getByRole("combobox")
    fireEvent.change(input, { target: { value: "rep" } })
    fireEvent.keyDown(input, { key: "Enter" })
    expect(commands[1].onExecute).toHaveBeenCalledTimes(1)
    expect(commands[0].onExecute).not.toHaveBeenCalled()
  })

  it("does nothing on Enter when nothing matches", () => {
    const onClose = vi.fn()
    render(<WatchlistsCommandPalette open onClose={onClose} commands={[command("a", "Open Feeds")]} />)

    const input = screen.getByRole("combobox")
    fireEvent.change(input, { target: { value: "zzz" } })
    fireEvent.keyDown(input, { key: "Enter" })
    expect(screen.getByText("No matching commands")).toBeInTheDocument()
    expect(onClose).not.toHaveBeenCalled()
  })

  it("closes the palette when pressing Escape inside the search input", () => {
    const onClose = vi.fn()
    render(<WatchlistsCommandPalette open onClose={onClose} commands={[command("a", "Open Feeds")]} />)

    const input = screen.getByRole("combobox")
    fireEvent.keyDown(input, { key: "Escape" })
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("exposes aria-autocomplete and dynamic watchlist switch, flat-tab, and setup commands", () => {
    const onSelectWatchlist = vi.fn()
    const toggleShowAllViews = vi.fn()
    const setupBriefing = vi.fn()
    let commands: CommandPaletteCommand[] = []
    const DynamicProbe = () => {
      const value = useWatchlistsCommands({
        setActiveTab: vi.fn(),
        openSourceForm: vi.fn(),
        openJobForm: vi.fn(),
        openSettings: vi.fn(),
        refreshCurrentView: vi.fn(),
        startTour: vi.fn(),
        createWatchlist: vi.fn(),
        exportSources: vi.fn(),
        exportRuns: vi.fn(),
        watchlists: [
          {
            id: 10,
            name: "AI Research",
            domain: "general",
            status: "active",
            priority: "medium",
            tags: [],
            created_at: "2026-01-01T00:00:00Z"
          }
        ],
        onSelectWatchlist,
        toggleShowAllViews,
        openBriefingSetup: setupBriefing
      })
      React.useEffect(() => {
        commands = value
      }, [value])
      return null
    }
    render(<DynamicProbe />)

    expect(commands.find((c) => c.id === "nav-all-watchlists")).toBeDefined()
    expect(commands.find((c) => c.id === "switch-watchlist-10")?.label).toBe("Switch Watchlist: AI Research")
    expect(commands.find((c) => c.id === "action-toggle-flat-tabs")).toBeDefined()
    expect(commands.find((c) => c.id === "create-briefing")).toBeDefined()

    commands.find((c) => c.id === "switch-watchlist-10")?.onExecute()
    expect(onSelectWatchlist).toHaveBeenCalledWith(10)

    render(<WatchlistsCommandPalette open onClose={vi.fn()} commands={commands} />)
    expect(screen.getByRole("combobox")).toHaveAttribute("aria-autocomplete", "list")
  })

  it("re-focuses the search combobox when reopened", () => {
    const { rerender } = render(
      <WatchlistsCommandPalette open onClose={vi.fn()} commands={[]} />
    )
    rerender(<WatchlistsCommandPalette open={false} onClose={vi.fn()} commands={[]} />)
    const otherButton = document.createElement("button")
    document.body.appendChild(otherButton)
    otherButton.focus()

    rerender(<WatchlistsCommandPalette open onClose={vi.fn()} commands={[]} />)
    expect(screen.getByRole("combobox")).toHaveFocus()
    otherButton.remove()
  })
})
