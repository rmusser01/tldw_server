// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  updateCompanionGoal: vi.fn(),
  setCompanionGoalStatus: vi.fn()
}))

vi.mock("@/services/companion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/companion")>()),
  updateCompanionGoal: (...args: unknown[]) => mocks.updateCompanionGoal(...args),
  setCompanionGoalStatus: (...args: unknown[]) => mocks.setCompanionGoalStatus(...args)
}))

import { ContinueWorkingPanel } from "../ContinueWorkingPanel"

describe("ContinueWorkingPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.updateCompanionGoal.mockResolvedValue({ id: "goal-1", progress_count: 2 })
    mocks.setCompanionGoalStatus.mockResolvedValue({ id: "goal-1", status: "completed" })
  })

  it("renders non-duplicative tabs, deep links, and inline goal check-in + completion", async () => {
    const onGoalMutated = vi.fn()
    render(
      <MemoryRouter>
        <ContinueWorkingPanel
          items={[
            {
              id: "note-1",
              entityId: "note-42",
              entityType: "note",
              source: "note",
              title: "Architecture sketch",
              summary: "Draft plan",
              updatedAt: "2030-01-02T10:00:00Z",
              href: "/notes?note=note-42"
            }
          ]}
          goals={[
            {
              id: "goal-1",
              entityId: "goal-1",
              entityType: "goal",
              source: "goal",
              title: "Finish literature review",
              summary: "1 / 3 complete",
              updatedAt: "2030-01-02T09:00:00Z",
              href: "/companion?section=goals&id=goal-1",
              meta: { completedCount: 1, targetCount: 3 }
            }
          ]}
          readingItems={[
            {
              id: "reading-1",
              entityId: "item-9",
              entityType: "reading_item",
              source: "reading",
              title: "Control center patterns",
              summary: "Saved article",
              updatedAt: "2030-01-02T11:00:00Z",
              href: "/collections?item=item-9"
            }
          ]}
          recentChats={[
            {
              id: "chat-7",
              title: "Drafting release notes",
              updatedAt: "2030-01-02T12:00:00Z"
            }
          ]}
          degradedSources={[]}
          personalizationEnabled={true}
          canEnablePersonalization={false}
          onGoalMutated={onGoalMutated}
        />
      </MemoryRouter>
    )

    expect(screen.getByRole("link", { name: "Drafting release notes" })).toHaveAttribute(
      "href",
      "/chat?serverChatId=chat-7"
    )
    expect(screen.getByRole("link", { name: "Control center patterns" })).toHaveAttribute(
      "href",
      "/collections?item=item-9"
    )
    expect(screen.getByRole("link", { name: "Architecture sketch" })).toHaveAttribute(
      "href",
      "/notes?note=note-42"
    )

    fireEvent.click(screen.getByRole("button", { name: "Check in on Finish literature review" }))
    await waitFor(() => {
      expect(mocks.updateCompanionGoal).toHaveBeenCalledWith("goal-1", {
        progress: { completed_count: 2 }
      })
    })
    expect(screen.getByText("2 / 3 complete")).toBeInTheDocument()
    expect(onGoalMutated).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole("button", { name: "Mark Finish literature review done" }))
    await waitFor(() => {
      expect(mocks.setCompanionGoalStatus).toHaveBeenCalledWith("goal-1", "completed")
    })
    expect(screen.queryByRole("link", { name: "Finish literature review" })).not.toBeInTheDocument()
  })

  it("scopes Personalization opt-in strictly to the Goals tab while keeping Reading and Notes usable", () => {
    const onEnable = vi.fn()
    render(
      <MemoryRouter>
        <ContinueWorkingPanel
          items={[
            {
              id: "note-1",
              entityId: "note-42",
              entityType: "note",
              source: "note",
              title: "Always available note",
              summary: "Works without personalization",
              updatedAt: "2030-01-02T10:00:00Z",
              href: "/notes?note=note-42"
            }
          ]}
          goals={[]}
          readingItems={[]}
          recentChats={[]}
          degradedSources={[]}
          personalizationEnabled={false}
          canEnablePersonalization={true}
          onEnablePersonalization={onEnable}
        />
      </MemoryRouter>
    )

    // All tab renders the note without any personalization gate
    expect(screen.getByRole("link", { name: "Always available note" })).toBeInTheDocument()
    expect(screen.queryByTestId("continue-working-goals-opt-in")).not.toBeInTheDocument()

    // Goals tab shows scoped opt-in CTA
    fireEvent.click(screen.getByTestId("continue-working-tab-goals"))
    expect(screen.getByTestId("continue-working-goals-opt-in")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Enable Personalization" }))
    expect(onEnable).toHaveBeenCalledTimes(1)
  })
})
