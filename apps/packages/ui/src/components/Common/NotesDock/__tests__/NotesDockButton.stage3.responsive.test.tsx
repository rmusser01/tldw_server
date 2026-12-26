import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { NotesDockButton } from "../NotesDockButton"
import { useNotesDockStore } from "@/store/notes-dock"
import { getHeaderShortcutItems } from "@/components/Layouts/header-shortcut-items"

const responsiveState = vi.hoisted(() => ({
  isMobile: false
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => responsiveState.isMobile
}))

describe("NotesDockButton stage 3 responsive behavior", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    useNotesDockStore.setState({
      isOpen: false,
      notes: [],
      activeNoteId: null
    })
  })

  it("hides dock trigger on mobile viewports", () => {
    responsiveState.isMobile = true
    render(<NotesDockButton />)

    expect(screen.queryByRole("button", { name: "Quick note" })).not.toBeInTheDocument()
  })

  it("shows dock trigger on desktop and toggles open", () => {
    responsiveState.isMobile = false
    render(<NotesDockButton />)

    const button = screen.getByRole("button", { name: "Quick note" })
    expect(button).toHaveAttribute("aria-keyshortcuts", "Control+Shift+N Meta+Shift+N")
    fireEvent.click(button)

    expect(useNotesDockStore.getState().isOpen).toBe(true)
  })

  it("sizes the primary launcher for desktop and touch", () => {
    responsiveState.isMobile = false
    render(<NotesDockButton appearance="primary" />)
    expect(screen.getByRole("button", { name: "Quick note" })).toHaveClass(
      "size-10", "[@media(pointer:coarse)]:min-w-11", "[@media(pointer:coarse)]:min-h-11"
    )
  })

  it("draws its own icon, not the Notes page's (XP-11)", () => {
    responsiveState.isMobile = false
    const notesItem = getHeaderShortcutItems().find((item) => item.id === "notes")
    expect(notesItem).toBeDefined()
    const NotesIcon = notesItem!.icon
    const lucideName = (svg: Element | null) =>
      [...(svg?.classList ?? [])].filter((name) => name.startsWith("lucide-")).sort()

    const { container: notesNav } = render(<NotesIcon />)
    render(<NotesDockButton />)

    const dockIcon = lucideName(
      screen.getByRole("button", { name: "Quick note" }).querySelector("svg")
    )
    expect(dockIcon).not.toEqual([])
    expect(dockIcon).not.toEqual(lucideName(notesNav.querySelector("svg")))
  })
})
