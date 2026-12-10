// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter, useLocation } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { resolveOrderedCompanionRoster } from "@/store/companion-roster"
import { readMediaChatHandoff } from "@/services/tldw/media-chat-handoff"
import { CompanionsPanel } from "../CompanionsPanel"

function LocationProbe() {
  const location = useLocation()
  return (
    <div data-testid="location-probe">
      {location.pathname}
      {location.search}
    </div>
  )
}

describe("CompanionsPanel", () => {
  beforeEach(() => {
    sessionStorage.clear()
  })

  it("caps visible Personas at 4, exposes Set as default, Pin as floating Buddy, nudge filter, and View all N link", () => {
    const onSetGlobalDefault = vi.fn()
    const onTogglePinned = vi.fn()
    const onToggleFloatingBuddy = vi.fn()
    const onOpenBuddyManager = vi.fn()
    const onFilterByPersonaNudges = vi.fn()

    const roster = resolveOrderedCompanionRoster({
      catalog: [
        { id: "archivist", name: "Archivist", description: "Library research assistant" },
        { id: "tutor", name: "Study Tutor", description: "Flashcard & quiz guide" },
        { id: "ops", name: "Ops Monitor", description: "Automation triage" },
        { id: "editor", name: "Editor", description: "Writing feedback" },
        { id: "coach", name: "Coach", description: "Goal tracking" }
      ],
      workspaceBindings: [
        { workspaceId: "ws-res", workspaceName: "Research", personaId: "archivist" }
      ],
      config: {
        globalDefaultPersonaId: "archivist",
        pinnedPersonas: [{ personaId: "tutor", roleLabel: "Study" }]
      },
      activeFloatingBuddyPersonaId: "archivist",
      nudgeCountsByPersonaId: { tutor: 3 }
    })

    render(
      <MemoryRouter>
        <CompanionsPanel
          roster={roster}
          ownerScope="user:1"
          activeBuddyName="Archivist Buddy"
          onSetGlobalDefault={onSetGlobalDefault}
          onTogglePinned={onTogglePinned}
          onToggleFloatingBuddy={onToggleFloatingBuddy}
          onOpenBuddyManager={onOpenBuddyManager}
          onFilterByPersonaNudges={onFilterByPersonaNudges}
        />
      </MemoryRouter>
    )

    expect(screen.getAllByTestId(/^companion-row-/)).toHaveLength(4)
    expect(screen.getByTestId("companion-default-badge-archivist")).toHaveTextContent("Default")
    expect(screen.getByTestId("companion-buddy-badge-archivist")).toHaveTextContent("Floating Buddy")
    expect(screen.getByTestId("companion-workspace-badge-archivist-ws-res")).toHaveTextContent(
      "Workspace: Research"
    )
    expect(screen.getByTestId("companions-view-all-link")).toHaveTextContent(
      "View all 5 in Persona Garden"
    )

    // Single-click Set as default on non-default Persona
    fireEvent.click(screen.getByTestId("companion-set-default-tutor"))
    expect(onSetGlobalDefault).toHaveBeenCalledWith("tutor")

    // Single-slot Floating Buddy toggle
    fireEvent.click(screen.getByTestId("companion-pin-buddy-tutor"))
    expect(onToggleFloatingBuddy).toHaveBeenCalledWith(
      expect.objectContaining({ id: "tutor" })
    )

    // Nudge badge filters Action Center
    fireEvent.click(screen.getByTestId("companion-nudge-badge-tutor"))
    expect(onFilterByPersonaNudges).toHaveBeenCalledWith("tutor")

    // Buddy manager trigger
    fireEvent.click(screen.getByTestId("companions-manage-buddy"))
    expect(onOpenBuddyManager).toHaveBeenCalledTimes(1)
  })

  it("submits Quick-Ask via tab-owned handoff into /chat with chosen Persona pre-selected", async () => {
    const roster = resolveOrderedCompanionRoster({
      catalog: [
        { id: "archivist", name: "Archivist" },
        { id: "tutor", name: "Study Tutor" }
      ],
      workspaceBindings: [],
      config: { globalDefaultPersonaId: "archivist", pinnedPersonas: [] },
      activeFloatingBuddyPersonaId: null
    })

    render(
      <MemoryRouter initialEntries={["/"]}>
        <CompanionsPanel
          roster={roster}
          ownerScope="scope:alice"
          onSetGlobalDefault={vi.fn()}
          onTogglePinned={vi.fn()}
          onToggleFloatingBuddy={vi.fn()}
          onOpenBuddyManager={vi.fn()}
        />
        <LocationProbe />
      </MemoryRouter>
    )

    fireEvent.change(screen.getByTestId("companions-quick-ask-persona"), {
      target: { value: "tutor" }
    })
    fireEvent.change(screen.getByTestId("companions-quick-ask-input"), {
      target: { value: "Quiz me on my latest paper notes" }
    })
    fireEvent.submit(screen.getByTestId("companions-quick-ask-form"))

    await waitFor(() => {
      expect(screen.getByTestId("location-probe").textContent).toMatch(
        /^\/chat\?media_handoff=tab-/
      )
    })

    const search = screen.getByTestId("location-probe").textContent!.split("?")[1]
    const token = new URLSearchParams(search).get("media_handoff")!
    const payload = await readMediaChatHandoff(token, "scope:alice")
    expect(payload).toEqual(
      expect.objectContaining({
        ownerScope: "scope:alice",
        content: "Quiz me on my latest paper notes",
        personaId: "tutor",
        personaName: "Study Tutor",
        mode: "normal"
      })
    )
  })
})
