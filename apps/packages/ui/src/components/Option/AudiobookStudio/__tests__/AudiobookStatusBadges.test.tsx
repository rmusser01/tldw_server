import React from "react"
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { AudiobookProject } from "@/db/dexie/types"
import type { AudioChapter } from "@/store/audiobook-studio"
import { ChapterItem } from "../ChapterEditor/ChapterItem"
import { ProjectListView } from "../ProjectManagement/ProjectListView"

const projectStatuses = [
  ["draft", "Draft", "secondary"],
  ["in_progress", "In Progress", "info"],
  ["completed", "Completed", "success"]
] as const

const projects: AudiobookProject[] = projectStatuses.map(([status]) => ({
  id: status,
  title: `Project ${status}`,
  author: "",
  rawContent: "",
  chapters: [],
  chapterAudioAssetIds: {},
  defaultVoiceConfig: {},
  status,
  createdAt: 0,
  updatedAt: 0
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback?: string) => fallback ?? key })
}))
vi.mock("@/hooks/useAudiobookProjects", () => ({
  useAudiobookProjects: () => ({ projects, isLoading: false }),
  useCurrentProject: () => ({ loadProject: vi.fn(), createNewProject: vi.fn() })
}))
vi.mock("@/hooks/useAudiobookGeneration", () => ({
  useAudiobookGeneration: () => ({ downloadChapter: vi.fn(), generateSingleChapter: vi.fn() })
}))
vi.mock("../ChapterEditor/ChapterVoiceSelector", () => ({ ChapterVoiceSelector: () => null }))
vi.mock("../ChapterEditor/ChapterPreviewPlayer", () => ({ ChapterPreviewPlayer: () => null }))

describe("Audiobook Studio status badges", () => {
  it.each([
    ["pending", "Pending", "secondary"],
    ["generating", "Generating...", "info"],
    ["completed", "Completed (1:05)", "success"],
    ["error", "Error", "danger"]
  ] as const)("renders the shared %s chapter badge", (status, label, variant) => {
    const chapter: AudioChapter = {
      id: "chapter-1",
      title: "Opening chapter",
      content: "Opening narration",
      order: 0,
      voiceConfig: {},
      status,
      audioDuration: status === "completed" ? 65 : undefined
    }
    render(<ChapterItem chapter={chapter} index={0} />)

    const badge = screen.getByText(label).closest('[data-ds-component="Badge"]')
    expect(badge).toHaveAttribute("data-ds-variant", variant)
    if (status === "generating") {
      expect(badge?.querySelector(".animate-spin")).toHaveAttribute("aria-hidden", "true")
    }
  })

  it("renders draft, in-progress, and completed projects with shared badges", () => {
    render(<ProjectListView />)

    for (const [, label, variant] of projectStatuses) {
      const badge = screen.getByText(label)
      expect(badge).toHaveAttribute("data-ds-component", "Badge")
      expect(badge).toHaveAttribute("data-ds-variant", variant)
    }
  })
})
