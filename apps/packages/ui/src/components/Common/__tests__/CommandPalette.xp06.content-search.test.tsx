/**
 * XP-06 slice 1: ⌘K finds chats and notes.
 *
 * The palette searched only its own commands, so "asyncio" or "LoRA" found
 * nothing although matching chats and notes existed. Content providers now
 * add async "Chats" and "Notes" groups: debounced, cancelled when the query
 * changes, and at most five results each.
 */
import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter, useLocation } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"

import {
  CommandPalette,
  type CommandItem,
  type CommandPaletteContentProvider
} from "../CommandPalette"
import { COMMAND_PALETTE_CONTENT_DEBOUNCE_MS } from "../command-palette-content"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options?: string | { defaultValue: string }) =>
      (typeof options === "string" ? options : options?.defaultValue) ?? key
  })
}))

vi.mock("@/hooks/keyboard/useShortcutConfig", () => ({
  useShortcutConfig: () => ({
    shortcuts: {},
    updateShortcut: vi.fn(),
    resetShortcuts: vi.fn(),
    resetShortcut: vi.fn()
  })
}))

const item = (category: "chat" | "note", id: string, action = vi.fn()): CommandItem => ({
  id: `${category}-${id}`,
  label: `${category === "chat" ? "Chat" : "Note"} ${id}`,
  icon: <span />,
  category,
  action,
  targetPath: category === "chat" ? `/chat?chat=${id}` : `/notes?note=${id}`
})

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((res) => {
    resolve = res
  })
  return { promise, resolve }
}

const renderPalette = async (providers: CommandPaletteContentProvider[]) => {
  render(
    <MemoryRouter>
      <CommandPalette contentProviders={providers} />
    </MemoryRouter>
  )
  window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
  await screen.findByRole("dialog")
  return screen.getByRole("combobox", { name: "Search commands" })
}

const groupItems = (label: string) => {
  const heading = screen.getByText(label, { selector: "[data-command-group-label]" })
  const group = heading.parentElement as HTMLElement
  return within(group).getAllByRole("option")
}

describe("CommandPalette chats and notes (XP-06)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    // jsdom has no scrollIntoView; the palette scrolls the highlighted row into view.
    Element.prototype.scrollIntoView = vi.fn()
  })

  it("searches chats and notes after a pause, five results each", async () => {
    const chats = vi.fn(async () =>
      Array.from({ length: 7 }, (_, index) => item("chat", `c${index}`))
    )
    const notes = vi.fn(async () => [item("note", "n1"), item("note", "n2")])
    const input = await renderPalette([
      { id: "chats", search: chats },
      { id: "notes", search: notes }
    ])

    fireEvent.change(input, { target: { value: "l" } })
    fireEvent.change(input, { target: { value: "lo" } })
    fireEvent.change(input, { target: { value: "lora" } })
    expect(chats).not.toHaveBeenCalled()

    await waitFor(() => expect(groupItems("Chats")).toHaveLength(5), {
      timeout: COMMAND_PALETTE_CONTENT_DEBOUNCE_MS + 1000
    })
    expect(chats).toHaveBeenCalledTimes(1)
    expect(chats).toHaveBeenCalledWith("lora", expect.any(AbortSignal))
    expect(notes).toHaveBeenCalledWith("lora", expect.any(AbortSignal))
    expect(groupItems("Notes").map((option) => option.textContent)).toEqual([
      expect.stringContaining("Note n1"),
      expect.stringContaining("Note n2")
    ])
    expect(groupItems("Chats")[0]).toHaveAttribute("data-target-path", "/chat?chat=c0")
  })

  it("wraps chat and note excerpts so a match at the end remains visible", async () => {
    const excerpt = "https://example.org/" + "x".repeat(80) + "/manual"
    const input = await renderPalette([
      { id: "notes", search: async () => [{ ...item("note", "n1"), description: excerpt }] },
      { id: "chats", search: async () => [{ ...item("chat", "c1"), description: excerpt }] }
    ])
    fireEvent.change(input, { target: { value: "manual" } })
    const descriptions = await screen.findAllByText(excerpt)
    expect(descriptions).toHaveLength(2)
    for (const description of descriptions) {
      expect(description).toHaveClass("[overflow-wrap:anywhere]")
      expect(description).not.toHaveClass("truncate")
    }
  })

  it("cancels a search when the query changes", async () => {
    const first = deferred<CommandItem[]>()
    const signals: AbortSignal[] = []
    const chats = vi.fn((query: string, signal: AbortSignal) => {
      signals.push(signal)
      return query === "lora" ? first.promise : Promise.resolve([item("chat", "late")])
    })
    const input = await renderPalette([{ id: "chats", search: chats }])

    fireEvent.change(input, { target: { value: "lora" } })
    await waitFor(() => expect(chats).toHaveBeenCalledTimes(1), {
      timeout: COMMAND_PALETTE_CONTENT_DEBOUNCE_MS + 1000
    })
    fireEvent.change(input, { target: { value: "lorax" } })
    expect(signals[0].aborted).toBe(true)

    await act(async () => {
      first.resolve([item("chat", "stale")])
    })
    await waitFor(() => expect(groupItems("Chats")).toHaveLength(1), {
      timeout: COMMAND_PALETTE_CONTENT_DEBOUNCE_MS + 1000
    })
    expect(screen.queryByText("Chat stale")).not.toBeInTheDocument()
    expect(screen.getByText("Chat late")).toBeInTheDocument()
  })

  it("opens the highlighted result with Enter, in the order shown", async () => {
    const open = vi.fn()
    const notes = vi.fn(async () => [item("note", "n1", open)])
    const input = await renderPalette([{ id: "notes", search: notes }])

    fireEvent.change(input, { target: { value: "zzz-only-content" } })
    await waitFor(() => expect(groupItems("Notes")).toHaveLength(1), {
      timeout: COMMAND_PALETTE_CONTENT_DEBOUNCE_MS + 1000
    })
    const options = screen.getAllByRole("option")
    const selectedIndex = options.findIndex((option) => option.getAttribute("aria-selected") === "true")
    expect(options[selectedIndex]).toHaveAttribute("data-command-id", "note-n1")

    fireEvent.keyDown(input, { key: "Enter" })
    expect(open).toHaveBeenCalledTimes(1)
  })

  it("leaves modified arrows and Enter available for editing", async () => {
    const input = await renderPalette([])
    await waitFor(() => expect(input).toHaveFocus())
    const first = screen.getAllByRole("option")[0]
    for (const modifier of ["shiftKey", "altKey", "ctrlKey", "metaKey"]) {
      for (const key of ["ArrowDown", "ArrowUp", "Enter"]) {
        expect(fireEvent.keyDown(input, { key, [modifier]: true })).toBe(true)
        expect(input).toHaveAttribute("aria-activedescendant", first.id)
      }
    }
    expect(fireEvent.keyDown(input, { key: "Tab", shiftKey: true })).toBe(false)
    expect(input).toHaveFocus()
  })

  it("honors the composition session even when a key lacks IME flags", async () => {
    const input = await renderPalette([])
    await waitFor(() => expect(input).toHaveFocus())
    const options = screen.getAllByRole("option")
    fireEvent.compositionStart(input)
    for (const key of ["Escape", "ArrowDown", "Enter", "Tab"]) {
      expect(fireEvent.keyDown(input, { key })).toBe(true)
      expect(input).toHaveFocus()
      expect(input).toHaveAttribute("aria-activedescendant", options[0].id)
    }
    fireEvent.compositionEnd(input)
    fireEvent.keyDown(input, { key: "ArrowDown" })
    expect(input).toHaveAttribute("aria-activedescendant", options[1].id)
    fireEvent.keyDown(input, { key: "Escape" })
    expect(screen.queryByRole("dialog")).toBeNull()
  })

  it("retires unfinished composition when the backdrop closes the palette", async () => {
    const input = await renderPalette([])
    await waitFor(() => expect(input).toHaveFocus())
    fireEvent.compositionStart(input)
    fireEvent.click(screen.getByRole("dialog").previousElementSibling!)
    expect(screen.queryByRole("dialog")).toBeNull()
    act(() => { window.dispatchEvent(new CustomEvent("tldw:open-command-palette")) })
    const reopened = await screen.findByRole("combobox")
    await waitFor(() => expect(reopened).toHaveFocus())
    fireEvent.keyDown(reopened, { key: "Escape" })
    expect(screen.queryByRole("dialog")).toBeNull()
  })

  it("keeps focus on search through composition, Tab, scrolling and no matches", async () => {
    const input = await renderPalette([])
    await waitFor(() => expect(input).toHaveFocus())
    const list = screen.getByRole("listbox", { name: "Search commands" })
    const options = screen.getAllByRole("option")
    expect(list.id).toBeTruthy()
    expect(input).toHaveAttribute("aria-controls", list.id)
    expect(input).toHaveAttribute("aria-expanded", "true")
    expect(options.every(option => option.tabIndex === -1)).toBe(true)
    for (const flags of [{ isComposing: true }, { keyCode: 229 }]) {
      for (const key of ["ArrowDown", "Escape", "Enter", "Tab"]) {
        expect(fireEvent.keyDown(input, { key, ...flags })).toBe(true)
        expect(input).toHaveFocus()
        expect(input).toHaveAttribute("aria-activedescendant", options[0].id)
      }
    }
    fireEvent.keyDown(input, { key: "ArrowDown" })
    fireEvent.mouseEnter(options[0])
    expect(input).toHaveAttribute("aria-activedescendant", options[1].id)
    fireEvent.keyDown(input, { key: "Tab" })
    expect(input).toHaveFocus()
    fireEvent.change(input, { target: { value: "zzz-only-content" } })
    expect(input).toHaveAttribute("aria-expanded", "false")
    expect(input).not.toHaveAttribute("aria-controls")
    expect(input).not.toHaveAttribute("aria-activedescendant")
    expect(screen.queryByRole("listbox")).toBeNull()
    expect(screen.getByRole("status")).toHaveTextContent("No results found")
  })

  it("runs the command it highlights, in the order shown", async () => {
    const onNewChat = vi.fn()
    render(
      <MemoryRouter>
        <CommandPalette onNewChat={onNewChat} />
      </MemoryRouter>
    )
    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    await screen.findByRole("dialog")
    const input = screen.getByRole("combobox", { name: "Search commands" })

    const options = screen.getAllByRole("option")
    const newChatIndex = options.findIndex((option) => option.getAttribute("data-command-id") === "action-new-chat")
    expect(newChatIndex).toBeGreaterThan(0)
    for (let index = 0; index < newChatIndex; index += 1) {
      fireEvent.keyDown(input, { key: "ArrowDown" })
    }
    expect(options[newChatIndex]).toHaveAttribute("aria-selected", "true")

    fireEvent.keyDown(input, { key: "Enter" })
    expect(onNewChat).toHaveBeenCalledTimes(1)
  })

  it("offers New note, which opens a new note on the Notes page", async () => {
    const Address = () => {
      const location = useLocation()
      return <output data-testid="address">{`${location.pathname}${location.search}`}</output>
    }
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <Address />
        <CommandPalette />
      </MemoryRouter>
    )
    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    await screen.findByRole("dialog")
    const input = screen.getByRole("combobox", { name: "Search commands" })

    fireEvent.change(input, { target: { value: "new note" } })
    const option = screen.getByRole("option", { name: /New note/ })
    expect(option).toHaveAttribute("data-command-id", "action-new-note")
    expect(option).toHaveAttribute("data-target-path", "/notes?new=1")
    expect(option).toHaveAttribute("aria-selected", "true")

    fireEvent.keyDown(input, { key: "Enter" })
    // Each request gets its own address: the web router keys locations by address.
    await waitFor(() => expect(screen.getByTestId("address").textContent).toMatch(/^\/notes\?new=[0-9a-z]+$/))
    const first = screen.getByTestId("address").textContent
    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    await screen.findByRole("dialog")
    const again = screen.getByRole("combobox", { name: "Search commands" })
    fireEvent.change(again, { target: { value: "new note" } })
    fireEvent.keyDown(again, { key: "Enter" })
    await waitFor(() => expect(screen.getByTestId("address").textContent).not.toBe(first))
    expect(screen.getByTestId("address").textContent).toMatch(/^\/notes\?new=[0-9a-z]+$/)
  })

  it("keeps Enter on the command the user saw highlighted when results arrive", async () => {
    const Address = () => {
      const location = useLocation()
      return <output data-testid="address">{location.pathname}</output>
    }
    const openNote = vi.fn()
    render(
      <MemoryRouter initialEntries={["/chat"]}>
        <Address />
        <CommandPalette
          contentProviders={[{ id: "notes", search: async () => [item("note", "n1", openNote)] }]}
        />
      </MemoryRouter>
    )
    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    await screen.findByRole("dialog")
    const input = screen.getByRole("combobox", { name: "Search commands" })

    fireEvent.change(input, { target: { value: "notes" } })
    const highlighted = () =>
      screen.getAllByRole("option").find((option) => option.getAttribute("aria-selected") === "true")
    expect(highlighted()).toHaveAttribute("data-command-id", "nav-notes")
    expect(document.getElementById(input.getAttribute("aria-activedescendant")!)).toBe(highlighted())
    // The Notes group lands above Navigation while the user reaches for Enter.
    await waitFor(() => expect(groupItems("Notes")).toHaveLength(1), {
      timeout: COMMAND_PALETTE_CONTENT_DEBOUNCE_MS + 1000
    })
    expect(highlighted()).toHaveAttribute("data-command-id", "nav-notes")
    expect(document.getElementById(input.getAttribute("aria-activedescendant")!)).toBe(highlighted())

    fireEvent.keyDown(input, { key: "Enter" })
    expect(openNote).not.toHaveBeenCalled()
    await waitFor(() => expect(screen.getByTestId("address")).toHaveTextContent(/^\/notes$/))
  })

  it("says it is still searching while commands already match", async () => {
    const pending = deferred<CommandItem[]>()
    const input = await renderPalette([{ id: "notes", search: () => pending.promise }])

    fireEvent.change(input, { target: { value: "notes" } })
    expect(screen.getByRole("option", { name: /Go to Notes/ })).toBeInTheDocument()
    expect(await screen.findByText("Searching chats and notes…")).toBeInTheDocument()

    await act(async () => {
      pending.resolve([item("note", "n1")])
    })
    await waitFor(() => expect(screen.queryByText("Searching chats and notes…")).not.toBeInTheDocument())
    expect(groupItems("Notes")).toHaveLength(1)
  })

  it("says the search failed instead of finding nothing", async () => {
    const input = await renderPalette([
      { id: "notes", search: async () => Promise.reject(new TypeError("Failed to fetch")) }
    ])

    fireEvent.change(input, { target: { value: "zzz-only-content" } })

    expect(
      await screen.findByText("Could not search notes. Check the server connection and try again.", undefined, {
        timeout: COMMAND_PALETTE_CONTENT_DEBOUNCE_MS + 1000
      })
    ).toBeInTheDocument()
    expect(screen.queryByText("No results found")).not.toBeInTheDocument()
  })

  it("keeps a Notes result selectable when the Chat search is refused", async () => {
    const openNote = vi.fn()
    const input = await renderPalette([
      { id: "chats", search: vi.fn().mockRejectedValue(Object.assign(new Error("Private chat diagnostics"), { status: 403 })) },
      { id: "notes", search: async () => [item("note", "n1", openNote)] }
    ])
    fireEvent.change(input, { target: { value: "zzz-only-content" } })

    expect(await screen.findByText("Could not search chats. Your account does not have permission for this action.")).toBeInTheDocument()
    expect(screen.queryByText(/Private chat diagnostics/)).not.toBeInTheDocument()
    const [note] = groupItems("Notes")
    expect(note).toHaveAttribute("aria-selected", "true")
    fireEvent.keyDown(input, { key: "Enter" })
    expect(openNote).toHaveBeenCalledOnce()
  })

  it("shares one recovery message when both searches reach the same limit", async () => {
    const limitError = Object.assign(new Error("Private limit details"), { status: 429 })
    const input = await renderPalette([
      { id: "chats", search: vi.fn().mockRejectedValue(limitError) },
      { id: "notes", search: vi.fn().mockRejectedValue(limitError) }
    ])
    fireEvent.change(input, { target: { value: "zzz-only-content" } })

    expect(await screen.findByText("Chats and notes could not be searched. Wait a moment and try again.")).toBeInTheDocument()
    expect(screen.queryByText(/Private limit details/)).not.toBeInTheDocument()
  })

  it("reports distinct recovery when Chats and Notes fail for different reasons", async () => {
    const input = await renderPalette([
      { id: "chats", search: vi.fn().mockRejectedValue(createServicePromptScopeChangedError("Private chat scope")) },
      { id: "notes", search: vi.fn().mockRejectedValue(Object.assign(new Error("Private note diagnostics"), { status: 429 })) }
    ])
    fireEvent.change(input, { target: { value: "zzz-only-content" } })

    expect(await screen.findByText("Could not search chats. The active server or account changed. Reopen the page and try again. Could not search notes. Wait a moment and try again.")).toBeInTheDocument()
    expect(screen.queryByText(/Private chat scope|Private note diagnostics/)).not.toBeInTheDocument()
  })

  it("waits for a fresh response when returning to an earlier query", async () => {
    const latest = deferred<CommandItem[]>()
    const notes = vi.fn()
      .mockRejectedValueOnce(Object.assign(new Error("Prior failure"), { status: 429 }))
      .mockReturnValue(latest.promise)
    const input = await renderPalette([{ id: "notes", search: notes }])
    fireEvent.change(input, { target: { value: "zzz-original" } })
    expect(await screen.findByText("Could not search notes. Wait a moment and try again.")).toBeInTheDocument()

    fireEvent.change(input, { target: { value: "zzz-different" } })
    fireEvent.change(input, { target: { value: "zzz-original" } })
    expect(screen.queryByText(/Could not search notes/)).not.toBeInTheDocument()
    expect(screen.getByText("Searching chats and notes…")).toBeInTheDocument()
    await waitFor(() => expect(notes).toHaveBeenCalledTimes(2))
    await act(async () => latest.resolve([item("note", "fresh")]))
    expect(screen.getByText("Note fresh")).toBeInTheDocument()
  })

  it("hides earlier results for the same query when the provider changes", async () => {
    const oldNote = vi.fn()
    const latest = deferred<CommandItem[]>()
    const view = render(
      <MemoryRouter>
        <CommandPalette contentProviders={[{ id: "notes", search: async () => [item("note", "old", oldNote)] }]} />
      </MemoryRouter>
    )
    window.dispatchEvent(new CustomEvent("tldw:open-command-palette"))
    await screen.findByRole("dialog")
    const input = screen.getByRole("combobox", { name: "Search commands" })
    fireEvent.change(input, { target: { value: "zzz-only-content" } })
    expect(await screen.findByText("Note old")).toBeInTheDocument()

    view.rerender(
      <MemoryRouter>
        <CommandPalette contentProviders={[{ id: "notes", search: () => latest.promise }]} />
      </MemoryRouter>
    )
    expect(screen.queryByText("Note old")).not.toBeInTheDocument()
    fireEvent.keyDown(input, { key: "Enter" })
    expect(oldNote).not.toHaveBeenCalled()
    await act(async () => latest.resolve([item("note", "fresh")]))
    expect(await screen.findByText("Note fresh")).toBeInTheDocument()
  })
})
