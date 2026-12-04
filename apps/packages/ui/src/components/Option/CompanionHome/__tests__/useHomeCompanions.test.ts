// @vitest-environment jsdom

import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  fetchWithAuth: vi.fn(),
  listWorkspaces: vi.fn(),
  listBuddies: vi.fn(),
  getBuddyAttachment: vi.fn(),
  putBuddyAttachment: vi.fn(),
  detachBuddy: vi.fn()
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    fetchWithAuth: (...args: unknown[]) => mocks.fetchWithAuth(...args),
    listWorkspaces: (...args: unknown[]) => mocks.listWorkspaces(...args)
  }
}))

vi.mock("@/services/buddies", () => ({
  listBuddies: (...args: unknown[]) => mocks.listBuddies(...args),
  getBuddyAttachment: (...args: unknown[]) => mocks.getBuddyAttachment(...args),
  putBuddyAttachment: (...args: unknown[]) => mocks.putBuddyAttachment(...args),
  detachBuddy: (...args: unknown[]) => mocks.detachBuddy(...args)
}))

import { useBuddyManagementStore } from "@/store/buddy-management"
import { useHomeCompanions } from "../hooks/useHomeCompanions"

describe("useHomeCompanions", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
    useBuddyManagementStore.setState({ open: false, target: null, attached: false })

    mocks.fetchWithAuth.mockResolvedValue({
      ok: true,
      json: async () => [
        { id: "archivist", name: "Archivist", description: "Research" },
        { id: "tutor", name: "Study Tutor", description: "Study" },
        { id: "ops", name: "Ops Monitor", description: "Ops" }
      ]
    })
    mocks.listWorkspaces.mockResolvedValue({
      items: [
        {
          id: "ws-research",
          name: "Research",
          assistant_defaults: { assistant_kind: "persona", assistant_id: "archivist" }
        }
      ]
    })
    mocks.listBuddies.mockResolvedValue({
      buddies: [
        { id: "buddy-1", name: "Archivist Sprite", optional_persona_id: "archivist" },
        { id: "buddy-2", name: "Tutor Sprite", optional_persona_id: "tutor" }
      ]
    })
    mocks.getBuddyAttachment.mockResolvedValue({
      client_slot: "default",
      version: 3,
      attachment: {
        buddy_id: "buddy-1",
        scope_type: "workspace",
        scope_id: "ws-research"
      }
    })
    mocks.putBuddyAttachment.mockResolvedValue({
      client_slot: "default",
      version: 4,
      attachment: {
        buddy_id: "buddy-2",
        scope_type: "workspace",
        scope_id: "ws-research"
      }
    })
    mocks.detachBuddy.mockResolvedValue({
      client_slot: "default",
      version: 5,
      attachment: null
    })
  })

  it("enforces max 1 active floating shell Buddy via putBuddyAttachment and detachBuddy, and falls back to Buddy Manager when a Persona has no Buddy profile", async () => {
    const { result } = renderHook(() =>
      useHomeCompanions({ enabled: true, scope: "acct:1" })
    )

    await waitFor(() => {
      expect(result.current.roster.totalCount).toBe(3)
    })

    // Initially Archivist is the single floating Buddy
    expect(result.current.roster.floatingBuddyEntry?.id).toBe("archivist")
    expect(result.current.activeBuddyName).toBe("Archivist Sprite")

    // Pinning Tutor replaces Archivist in the single default slot
    const tutor = result.current.roster.allEntries.find((e) => e.id === "tutor")!
    await act(async () => {
      await result.current.toggleFloatingBuddy(tutor)
    })
    expect(mocks.putBuddyAttachment).toHaveBeenCalledWith({
      buddy_id: "buddy-2",
      scope_type: "workspace",
      scope_id: "ws-research",
      expected_version: 3
    })
    expect(result.current.roster.floatingBuddyEntry?.id).toBe("tutor")
    expect(
      result.current.roster.allEntries.filter((e) => e.isFloatingBuddy)
    ).toHaveLength(1)

    // Unpinning Tutor detaches the single slot
    const pinnedTutor = result.current.roster.allEntries.find((e) => e.id === "tutor")!
    await act(async () => {
      await result.current.toggleFloatingBuddy(pinnedTutor)
    })
    expect(mocks.detachBuddy).toHaveBeenCalledWith(4)
    expect(result.current.roster.floatingBuddyEntry).toBeNull()

    // Persona without a Buddy profile opens BuddyManagementModal for artwork selection
    const ops = result.current.roster.allEntries.find((e) => e.id === "ops")!
    await act(async () => {
      await result.current.toggleFloatingBuddy(ops)
    })
    expect(useBuddyManagementStore.getState().open).toBe(true)
  })
})
