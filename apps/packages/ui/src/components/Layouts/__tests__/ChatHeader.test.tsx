import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import userEvent from "@testing-library/user-event"
import type { TFunction } from "i18next"
import { ChatHeader } from "../ChatHeader"

vi.mock("antd", async (importOriginal) => ({
  ...(await importOriginal<typeof import("antd")>()),
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Input: ({ value, onChange, onPressEnter, ...rest }: any) => (
    <input
      value={value}
      onChange={onChange}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          onPressEnter?.(event)
        }
      }}
      {...rest}
    />
  )
}))

vi.mock("~/assets/icon.png", () => ({
  default: "icon.png"
}))

vi.mock("../HeaderShortcuts", () => ({
  HeaderShortcuts: ({ expanded }: { expanded: boolean }) => (
    <div
      data-testid="header-shortcuts"
      data-expanded={expanded ? "true" : "false"}
    />
  )
}))

const t = ((
  key: string,
  fallback?: string,
  values?: Record<string, unknown>
) => {
  const base = fallback || key
  if (!values) return base
  return Object.entries(values).reduce((acc, [name, value]) => {
    return acc.replaceAll(`{{${name}}}`, String(value))
  }, base)
}) as unknown as TFunction

const createProps = (
  overrides: Partial<React.ComponentProps<typeof ChatHeader>> = {}
) => ({
  t,
  temporaryChat: false,
  historyId: "history-1",
  chatTitle: "Chat title",
  isEditingTitle: false,
  onTitleChange: vi.fn(),
  onTitleEditStart: vi.fn(),
  onTitleCancel: vi.fn(),
  onTitleCommit: vi.fn(),
  onToggleSidebar: vi.fn(),
  sidebarCollapsed: false,
  onOpenCompanionHome: vi.fn(),
  onOpenCommandPalette: vi.fn(),
  onOpenShortcutsModal: vi.fn(),
  onOpenSettings: vi.fn(),
  onToggleTheme: vi.fn(),
  themeMode: "dark" as const,
  onStartSavedChat: vi.fn(),
  onStartTemporaryChat: vi.fn(),
  onStartCharacterChat: vi.fn(),
  activeCharacterName: null,
  shortcutsExpanded: false,
  onToggleShortcuts: vi.fn(),
  commandKeyLabel: "Ctrl+",
  ...overrides
})

describe("ChatHeader shortcut toggle", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("shows signpost button with 'Show pages' when collapsed and requests expand", () => {
    const props = createProps({ shortcutsExpanded: false })
    render(<ChatHeader {...props} showChatTitle={false} />)

    const toggleButton = screen.getByRole("button", { name: "Show pages" })
    expect(toggleButton).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(toggleButton)

    expect(props.onToggleShortcuts).toHaveBeenCalledWith(true)
    expect(screen.getByTestId("header-shortcuts")).toHaveAttribute(
      "data-expanded",
      "false"
    )
  })

  it.each([true, false])("provides the launcher a focus return target when clicking without native focus (conversation header=%s)", (showChatTitle) => {
    const activeOnToggle = vi.fn(() => document.activeElement)
    render(<ChatHeader {...createProps({ onToggleShortcuts: activeOnToggle })} showChatTitle={showChatTitle} />)

    const trigger = screen.getByRole("button", { name: "Show pages" })
    fireEvent.click(trigger)

    expect(activeOnToggle).toHaveReturnedWith(trigger)
  })

  // AX-15 (#3124): the sidebar toggle only flipped its label.
  it.each([
    [false, "true", "Collapse sidebar"],
    [true, "false", "Expand sidebar"]
  ] as const)(
    "exposes the sidebar state with aria-expanded (collapsed=%s)",
    (sidebarCollapsed, expanded, name) => {
      render(<ChatHeader {...createProps({ sidebarCollapsed })} />)

      expect(screen.getByTestId("chat-header-sidebar-toggle")).toHaveAttribute(
        "aria-expanded",
        expanded
      )
      expect(screen.getByTestId("chat-header-sidebar-toggle")).toHaveAccessibleName(name)
    }
  )

  it("shows signpost button with 'Hide pages' when expanded and requests collapse", () => {
    const props = createProps({ shortcutsExpanded: true })
    render(<ChatHeader {...props} showChatTitle={false} />)

    const toggleButton = screen.getByRole("button", { name: "Hide pages" })
    expect(toggleButton).toHaveAttribute("aria-expanded", "true")
    fireEvent.click(toggleButton)

    expect(props.onToggleShortcuts).toHaveBeenCalledWith(false)
    expect(screen.getByTestId("header-shortcuts")).toHaveAttribute(
      "data-expanded",
      "true"
    )
  })

  it("shows a Companion Home button immediately before the signpost shortcut toggle", () => {
    const props = createProps()
    render(<ChatHeader {...props} showChatTitle={false} />)

    const homeButton = screen.getByRole("button", { name: "Companion Home" })
    const signpostButton = screen.getByRole("button", {
      name: "Show pages"
    })
    const headerBrand = homeButton.closest(".flex.items-center.gap-2.text-text")
    const headerButtons: HTMLElement[] = Array.from(
      headerBrand?.querySelectorAll("button") ?? []
    )

    expect(headerBrand).toBeTruthy()
    expect(headerBrand).toContainElement(homeButton)
    expect(headerBrand).toContainElement(signpostButton)
    expect(headerButtons.indexOf(signpostButton)).toBe(
      headerButtons.indexOf(homeButton) + 1
    )

    fireEvent.click(homeButton)
    expect(props.onOpenCompanionHome).toHaveBeenCalledTimes(1)
  })

  it("keeps the conversation title below the route heading", () => {
    render(<ChatHeader {...createProps()} />)
    expect(screen.getByRole("heading", { name: "Chat title", level: 2 })).toBeVisible()
  })

  it("keeps visible focus rings on primary conversation controls", () => {
    render(<ChatHeader {...createProps()} />)
    for (const name of [
      "Collapse sidebar",
      "Search commands - Open command palette",
      "New saved chat",
      "More actions"
    ]) {
      expect(screen.getByRole("button", { name }).className).toContain(
        "focus-visible:ring-2"
      )
    }
  })

  it("labels the search trigger as the command palette opener and keeps the shortcut hint visible", () => {
    const props = createProps()
    render(<ChatHeader {...props} />)

    const trigger = screen.getByRole("button", {
      name: "Search commands - Open command palette"
    })

    expect(trigger).toHaveAttribute("title", "Search commands")
    expect(trigger).toHaveTextContent("Search commands")
    expect(trigger).toHaveTextContent("Ctrl+K")

    fireEvent.click(trigger)
    expect(props.onOpenCommandPalette).toHaveBeenCalledTimes(1)
  })

  it("offers the theme toggle through More and preserves the existing action", async () => {
    const props = createProps({ themeMode: "light" })
    render(<ChatHeader {...props} />)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Switch to dark theme" })
    )
    expect(props.onToggleTheme).toHaveBeenCalledTimes(1)
  })

  it("hides chat session actions when callbacks are omitted", () => {
    render(
      <ChatHeader
        {...createProps({
          onStartSavedChat: undefined,
          onStartTemporaryChat: undefined,
          onStartCharacterChat: undefined
        })}
      />
    )

    expect(
      screen.queryByRole("button", { name: "New saved chat" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Temporary chat (on this device)" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Character chat" })
    ).not.toBeInTheDocument()
  })

  it("shows mode badges for temporary and active character", () => {
    const props = createProps({
      temporaryChat: true,
      activeCharacterName: "Rin"
    })
    render(<ChatHeader {...props} />)

    expect(screen.getByText("Temporary")).toBeInTheDocument()
    expect(screen.getByText("Character: Rin")).toBeInTheDocument()
  })

  it("hides session mode badge when not on chat route", () => {
    const props = createProps({
      showSessionModeBadge: false,
      temporaryChat: false,
      persistenceKind: "server",
      activeCharacterName: "Rin"
    })
    render(<ChatHeader {...props} />)

    expect(
      screen.queryByTestId("chat-header-persistence-badge")
    ).not.toBeInTheDocument()
    expect(screen.queryByText("Saved on server")).not.toBeInTheDocument()
    expect(screen.queryByText("Character: Rin")).not.toBeInTheDocument()
  })

  // CS-03 (#3104): the header badge reports where the chat is actually saved,
  // derived from acknowledged state rather than from server connectivity.
  it("labels a saved chat without an acknowledged server copy as saved on this device", () => {
    render(<ChatHeader {...createProps({ temporaryChat: false })} />)

    const badge = screen.getByTestId("chat-header-persistence-badge")
    expect(badge).toHaveClass("text-caption", "max-w-full")
    expect(badge).toHaveTextContent("Saved on this device")
    expect(badge).toHaveAttribute(
      "title",
      "Saved on this device only. This chat is not on your tldw server."
    )
    expect(screen.queryByText("Saved on server")).not.toBeInTheDocument()
  })

  it.each(["server", "temporary", "serverFailed"] as const)("keeps %s status labels readable with semantic backgrounds", persistenceKind => {
    render(<ChatHeader {...createProps({ temporaryChat: persistenceKind === "temporary", persistenceKind, themeMode: "light" })} />)
    const badge = screen.getByTestId("chat-header-persistence-badge")
    expect(badge.classList.contains("text-text")).toBe(true)
    expect(badge.className).toContain(persistenceKind === "server" ? "bg-success/10" : "bg-warn/10")
  })

  it("says a server chat that failed to load is not loaded, instead of saved (CS-06)", () => {
    render(
      <ChatHeader
        {...createProps({ temporaryChat: false, persistenceKind: "serverNotLoaded" })}
      />
    )

    const badge = screen.getByTestId("chat-header-persistence-badge")
    expect(badge).toHaveTextContent("Not loaded")
    expect(badge).not.toHaveTextContent("Saved")
    expect(badge.className).toContain("bg-warn/10")
  })

  it("labels a chat whose server write was acknowledged as saved on server", () => {
    render(
      <ChatHeader
        {...createProps({ temporaryChat: false, persistenceKind: "server" })}
      />
    )

    const badge = screen.getByTestId("chat-header-persistence-badge")
    expect(badge).toHaveTextContent("Saved on server")
    expect(badge).toHaveAttribute(
      "title",
      "Saved on your tldw server and on this device."
    )
  })

  it.each([
    ["serverSaving", "Saving to server…"],
    ["serverFailed", "Couldn't save to server"]
  ] as const)(
    "does not claim the server while the server write is %s",
    (persistenceKind, label) => {
      render(
        <ChatHeader
          {...createProps({ temporaryChat: false, persistenceKind })}
        />
      )

      expect(
        screen.getByTestId("chat-header-persistence-badge")
      ).toHaveTextContent(label)
      expect(screen.queryByText("Saved on server")).not.toBeInTheDocument()
    }
  )

  it("keeps the temporary badge for temporary chats", () => {
    render(
      <ChatHeader
        {...createProps({ temporaryChat: true, persistenceKind: "temporary" })}
      />
    )

    const badge = screen.getByTestId("chat-header-persistence-badge")
    expect(badge).toHaveTextContent("Temporary")
    expect(badge).toHaveAttribute(
      "title",
      "Temporary messages can remain on this device across reloads until you close or clear the chat. They are not added to server history. Draft text may remain on this device."
    )
  })

  it("hides chat title when chat title display is disabled", () => {
    const props = createProps({
      showChatTitle: false,
      chatTitle: "Chat title"
    })
    render(<ChatHeader {...props} />)

    expect(screen.queryByText("Chat title")).not.toBeInTheDocument()
  })

  it.each(["Escape", "Enter"])("returns focus after title %s and ignores composition", async key => {
    const props = createProps()
    function EditableHeader() {
      const [editing, setEditing] = React.useState(false)
      return (
        <ChatHeader
          {...props}
          isEditingTitle={editing}
          onTitleEditStart={() => setEditing(true)}
          onTitleCancel={() => {
            props.onTitleCancel()
            setEditing(false)
          }}
          onTitleCommit={value => {
            props.onTitleCommit(value)
            setEditing(false)
          }}
        />
      )
    }
    render(<EditableHeader />)
    const title = () => screen.getByRole("button", { name: "Chat title" })
    expect(title()).toHaveAccessibleDescription("Rename chat")
    await userEvent.click(title())
    const field = screen.getByRole("textbox", { name: "Rename chat" })
    fireEvent.keyDown(field, { key, isComposing: true })
    expect(props.onTitleCancel).not.toHaveBeenCalled()
    expect(props.onTitleCommit).not.toHaveBeenCalled()
    await userEvent.keyboard("{" + key + "}")
    expect(props.onTitleCancel).toHaveBeenCalledTimes(key === "Escape" ? 1 : 0)
    expect(props.onTitleCommit).toHaveBeenCalledTimes(key === "Enter" ? 1 : 0)
    expect(title()).toHaveFocus()
  })

  it("commits a title on Tab without moving focus back", async () => {
    const props = createProps()
    const { rerender } = render(<ChatHeader {...props} isEditingTitle />)
    await userEvent.tab()
    const destination = document.activeElement
    expect(props.onTitleCommit).toHaveBeenCalledExactlyOnceWith("Chat title")
    rerender(<ChatHeader {...props} />)
    expect(document.activeElement).toBe(destination)
  })

  it("labels the title editor and keeps an untitled placeholder visible", () => {
    const props = createProps({
      chatTitle: "",
      isEditingTitle: true
    })

    render(<ChatHeader {...props} />)

    const titleInput = screen.getByRole("textbox", {
      name: "Rename chat"
    })
    expect(titleInput).toHaveAttribute("placeholder", "Untitled")
  })

  it("shows share controls and status when provided", () => {
    const onOpenShareModal = vi.fn()
    const props = createProps({
      onOpenShareModal,
      shareStatusLabel: "2 active link(s)"
    })
    render(<ChatHeader {...props} />)

    fireEvent.click(
      screen.getByRole("button", {
        name: "Share conversation (2 active link(s))"
      })
    )

    expect(onOpenShareModal).toHaveBeenCalledTimes(1)
    expect(screen.getByTestId("chat-header-share-status")).toHaveTextContent(
      "2 active link(s)"
    )
  })
})

describe("calm conversation header", () => {
  it("makes Home and the page launcher directly available on Chat", async () => {
    const user = userEvent.setup()
    const props = createProps()
    const { rerender } = render(<ChatHeader {...props} />)

    await user.click(screen.getByRole("button", { name: "Companion Home" }))
    expect(props.onOpenCompanionHome).toHaveBeenCalledTimes(1)

    const showPages = screen.getByRole("button", { name: "Show pages" })
    expect(showPages).toHaveAttribute("aria-expanded", "false")
    await user.click(showPages)
    expect(props.onToggleShortcuts).toHaveBeenLastCalledWith(true)
    expect(showPages).toHaveFocus()

    rerender(<ChatHeader {...props} shortcutsExpanded />)
    const hidePages = screen.getByRole("button", { name: "Hide pages" })
    expect(hidePages).toHaveAttribute("aria-expanded", "true")
    await user.click(hidePages)
    expect(props.onToggleShortcuts).toHaveBeenLastCalledWith(false)
  })

  it("leads with the conversation title as a heading beside persistence state", () => {
    render(<ChatHeader {...createProps()} />)
    expect(screen.getByRole("heading", { name: "Chat title" })).toBeVisible()
    expect(
      screen.getByTestId("chat-header-persistence-badge")
    ).toHaveTextContent("Saved on this device")
  })

  it("reveals secondary utilities through More and runs the existing settings action", async () => {
    const props = createProps()
    render(<ChatHeader {...props} />)
    expect(screen.queryByRole("menuitem", { name: "Open settings" })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Open settings" })
    )
    expect(props.onOpenSettings).toHaveBeenCalledTimes(1)
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "More actions" })
      ).toHaveAttribute("aria-expanded", "false")
    )
  })

  it("keeps saved chat direct while temporary and character entry remain available in More", async () => {
    const props = createProps()
    render(<ChatHeader {...props} />)
    fireEvent.click(screen.getByRole("button", { name: "New saved chat" }))
    expect(props.onStartSavedChat).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.click(
      await screen.findByRole("menuitem", {
        name: "Temporary chat (on this device)"
      })
    )
    expect(props.onStartTemporaryChat).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.click(
      await screen.findByRole("menuitem", { name: "Character chat" })
    )
    expect(props.onStartCharacterChat).toHaveBeenCalledTimes(1)
  })

  it("returns keyboard focus to More when the menu is dismissed with Escape", async () => {
    const user = userEvent.setup()
    render(<ChatHeader {...createProps()} />)
    const more = screen.getByRole("button", { name: "More actions" })
    await user.click(more)
    await screen.findByRole("menu")
    await user.keyboard("{Escape}")
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "More actions" })
      ).toHaveAttribute("aria-expanded", "false")
    )
    await waitFor(() => expect(more).toHaveFocus())
  })

  it("retains the existing app navigation outside the chat route", () => {
    render(
      <ChatHeader
        {...createProps({ showChatTitle: false, showSessionModeBadge: false })}
      />
    )
    expect(screen.getByText("tldw")).toBeVisible()
    expect(screen.getByRole("button", { name: "Companion Home" })).toBeVisible()
    expect(screen.getByRole("button", { name: "Open settings" })).toBeVisible()
  })
})

it("labels history eligibility without claiming an acknowledged save", () => {
  render(
    <ChatHeader {...createProps({ historyId: null, temporaryChat: false })} />
  )
  expect(screen.getByText("History on")).toHaveAttribute(
    "title",
    "New messages can be stored in chat history."
  )
  expect(screen.queryByText("Saved")).not.toBeInTheDocument()
})

it("explains Temporary history without promising removal of retained local drafts", () => {
  render(<ChatHeader {...createProps({ temporaryChat: true })} />)
  expect(screen.getByText("Temporary")).toHaveAttribute(
    "title",
    "Temporary messages can remain on this device across reloads until you close or clear the chat. They are not added to server history. Draft text may remain on this device."
  )
})

describe("ChatHeader branch lineage (CM-12)", () => {
  it("shows the chat a branch came from and leads back to it", () => {
    const onOpenParentChat = vi.fn()
    render(<ChatHeader {...createProps({ parentChatTitle: "Trip plan", onOpenParentChat })} />)
    expect(screen.getByText("Branched from")).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Back to parent chat: Trip plan" }))
    expect(onOpenParentChat).toHaveBeenCalledOnce()
  })

  it("names an untitled parent chat instead of leaving the link empty", () => {
    render(<ChatHeader {...createProps({ parentChatTitle: "", onOpenParentChat: vi.fn() })} />)
    expect(screen.getByRole("button", { name: "Back to parent chat: Untitled" })).toBeVisible()
  })

  it("shows no lineage for a chat that isn't a branch", () => {
    render(<ChatHeader {...createProps()} />)
    expect(screen.queryByText("Branched from")).not.toBeInTheDocument()
  })
})

describe("ChatHeader per-chat actions (CS-09)", () => {
  it("exports the open chat as Markdown or JSON from More", async () => {
    const onExportChat = vi.fn()
    render(<ChatHeader {...createProps({ onExportChat, onEditFolders: vi.fn() })} />)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.mouseEnter(await screen.findByRole("menuitem", { name: /^Export/ }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Markdown" }))
    expect(onExportChat).toHaveBeenCalledWith("markdown")
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.mouseEnter(await screen.findByRole("menuitem", { name: /^Export/ }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "JSON" }))
    expect(onExportChat).toHaveBeenLastCalledWith("json")
  })

  it("edits the open chat's folders from More", async () => {
    const onEditFolders = vi.fn()
    render(<ChatHeader {...createProps({ onExportChat: vi.fn(), onEditFolders })} />)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Add to folder…" }))
    expect(onEditFolders).toHaveBeenCalledOnce()
  })

  it("offers neither for a chat that isn't saved on the server", async () => {
    render(<ChatHeader {...createProps()} />)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    await screen.findByRole("menuitem", { name: "Open settings" })
    expect(screen.queryByRole("menuitem", { name: /^Export/ })).toBeNull()
    expect(screen.queryByRole("menuitem", { name: "Add to folder…" })).toBeNull()
  })
})

const trial = vi.hoisted(() => ({ enabled: false, title: false }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [
    key === "ff_workspaceSaveDetails" ? trial.enabled : key === "ff_workspaceTitle" ? trial.title : fallback, vi.fn()
  ]
}))

it("lets keyboard users inspect the acknowledged save location in the workspace trial", async () => {
  trial.enabled = true
  try {
    const user = userEvent.setup()
    render(<ChatHeader {...createProps({ persistenceKind: "server" })} />)
    const status = screen.getByRole("button", { name: "Saved on server" })
    expect(status).toHaveAttribute("aria-expanded", "false")
    status.focus()
    await user.keyboard("{Enter}")
    expect(status).toHaveAttribute("aria-expanded", "true")
    expect(await screen.findByRole("tooltip")).toHaveTextContent("Saved on your tldw server and on this device.")
    expect(status).toHaveAccessibleDescription("Saved on your tldw server and on this device.")
    await user.keyboard("{Escape}")
    expect(status).toHaveFocus()
    expect(status).toHaveAttribute("aria-expanded", "false")
  } finally {
    trial.enabled = false
  }
})

it("shows a keyboard edit affordance on the saved Chat workspace heading", async () => {
  trial.title = true
  try {
    const props = createProps()
    render(<ChatHeader {...props} />)
    const button = screen.getByRole("button", { name: "Chat title" })
    expect(button.querySelector("svg")).toHaveAttribute("aria-hidden", "true")
    button.focus()
    await userEvent.keyboard("{Enter}")
    expect(props.onTitleEditStart).toHaveBeenCalledOnce()
  } finally {
    trial.title = false
  }
})
