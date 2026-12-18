// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  fetchPersonalizationProfile: vi.fn(),
  fetchCompanionWorkspaceSnapshot: vi.fn(),
  fetchCompanionReflectionDetail: vi.fn(),
  fetchCompanionKnowledgeDetail: vi.fn(),
  updatePersonalizationOptIn: vi.fn(),
  createCompanionGoal: vi.fn(),
  setCompanionGoalStatus: vi.fn(),
  recordCompanionCheckIn: vi.fn(),
  updateCompanionPreferences: vi.fn(),
  purgeCompanionScope: vi.fn(),
  queueCompanionRebuild: vi.fn()
}))

vi.mock("@/hooks/useServerOnline", () => ({ useServerOnline: () => true }))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionUxState: () => ({ uxState: "connected_ok", hasCompletedFirstRun: true })
}))
vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasPersonalization: true, hasPersona: true, hasCompanion: true },
    loading: false
  })
}))
vi.mock("@/services/companion", () => ({
  fetchPersonalizationProfile: (...args: unknown[]) =>
    mocks.fetchPersonalizationProfile(...args),
  fetchCompanionWorkspaceSnapshot: (...args: unknown[]) =>
    mocks.fetchCompanionWorkspaceSnapshot(...args),
  fetchCompanionReflectionDetail: (...args: unknown[]) =>
    mocks.fetchCompanionReflectionDetail(...args),
  fetchCompanionKnowledgeDetail: (...args: unknown[]) =>
    mocks.fetchCompanionKnowledgeDetail(...args),
  updatePersonalizationOptIn: (...args: unknown[]) =>
    mocks.updatePersonalizationOptIn(...args),
  createCompanionGoal: (...args: unknown[]) => mocks.createCompanionGoal(...args),
  setCompanionGoalStatus: (...args: unknown[]) => mocks.setCompanionGoalStatus(...args),
  recordCompanionCheckIn: (...args: unknown[]) => mocks.recordCompanionCheckIn(...args),
  updateCompanionPreferences: (...args: unknown[]) =>
    mocks.updateCompanionPreferences(...args),
  purgeCompanionScope: (...args: unknown[]) => mocks.purgeCompanionScope(...args),
  queueCompanionRebuild: (...args: unknown[]) => mocks.queueCompanionRebuild(...args)
}))

import { CompanionPage } from "../CompanionPage"

describe("CompanionPage (Companion Memory & Goals spoke)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.fetchPersonalizationProfile.mockResolvedValue({
      enabled: true,
      proactive_enabled: true,
      companion_reflections_enabled: true,
      companion_daily_reflections_enabled: true,
      companion_weekly_reflections_enabled: true
    })
    mocks.fetchCompanionWorkspaceSnapshot.mockResolvedValue({
      activity: [],
      activityTotal: 0,
      knowledge: [],
      knowledgeTotal: 0,
      goals: [
        {
          id: "goal-1",
          title: "Finish lit review",
          description: "Read 5 core papers",
          goal_type: "manual",
          status: "active",
          progress: { completed_count: 2, target_count: 5 },
          config: {}
        }
      ],
      activeGoalCount: 1,
      reflections: [
        {
          id: "ref-1",
          title: "Weekly synthesis",
          summary: "Strong progress on reading list",
          cadence: "weekly",
          evidence: [],
          follow_up_prompts: [],
          provenance: {},
          created_at: "2030-01-02T10:00:00Z"
        }
      ],
      reflectionNotifications: []
    })
    mocks.fetchCompanionReflectionDetail.mockResolvedValue({
      id: "ref-1",
      title: "Weekly synthesis",
      summary: "Detailed provenance summary",
      follow_up_prompts: [],
      provenance: { source_event_ids: ["evt-1"] },
      knowledge_cards: [],
      goals: []
    })
    mocks.updatePersonalizationOptIn.mockResolvedValue({ enabled: true })
    mocks.createCompanionGoal.mockResolvedValue({ id: "goal-2", title: "New goal" })
  })

  it("renders scoped Personalization consent gate with Back to Home link when disabled", async () => {
    mocks.fetchPersonalizationProfile.mockResolvedValueOnce({ enabled: false })

    render(
      <MemoryRouter initialEntries={["/companion"]}>
        <CompanionPage surface="options" />
      </MemoryRouter>
    )

    expect(await screen.findByTestId("companion-consent-required")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /Back to Home/i })).toHaveAttribute("href", "/")

    fireEvent.click(screen.getByRole("button", { name: "Enable Personalization" }))
    await waitFor(() => {
      expect(mocks.updatePersonalizationOptIn).toHaveBeenCalledWith(true)
    })
  })

  it("supports ?section=goals&id=... deep-link selection and goal creation", async () => {
    render(
      <MemoryRouter initialEntries={["/companion?section=goals&id=goal-1"]}>
        <CompanionPage surface="options" />
      </MemoryRouter>
    )

    const goalTitle = await screen.findByText("Finish lit review")
    expect(screen.getByRole("heading", { level: 1, name: /Companion Memory & Goals/i })).toBeInTheDocument()
    const goalCard = goalTitle.closest("article")
    expect(goalCard).toHaveAttribute("data-selected", "true")

    fireEvent.change(screen.getByLabelText("Goal title"), {
      target: { value: "Weekly synthesis review" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Create goal" }))
    await waitFor(() => {
      expect(mocks.createCompanionGoal).toHaveBeenCalledWith({
        title: "Weekly synthesis review",
        description: undefined,
        goal_type: "manual"
      })
    })
  })

  it("auto-opens provenance when deep-linked to ?section=reflections&id=ref-1", async () => {
    render(
      <MemoryRouter initialEntries={["/companion?section=reflections&id=ref-1"]}>
        <CompanionPage surface="options" />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(mocks.fetchCompanionReflectionDetail).toHaveBeenCalledWith("ref-1")
    })
    expect(await screen.findByText("Detailed provenance summary")).toBeInTheDocument()
  })
})
