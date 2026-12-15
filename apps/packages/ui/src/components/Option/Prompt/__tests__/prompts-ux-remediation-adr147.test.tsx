import React from "react"
import { fireEvent, render, renderHook, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { SyncStatusBadge } from "../SyncStatusBadge"
import { buildSyncBatchPlan } from "../sync-batch-utils"
import { PromptGalleryCard } from "../PromptGalleryCard"
import { PromptFewShotEditor } from "../PromptFewShotEditor"
import { ConflictResolutionModal } from "../ConflictResolutionModal"
import { getPromptCollectionMembershipId } from "../prompt-collections-utils"
import { filterTrashPromptsByName } from "../trash-prompts-utils"
import {
  defaultOptimizationStrategies,
  getOptimizationStrategyLabel,
  isAcceptedOptimizationStrategy
} from "../Studio/Optimizations/strategyMetadata"
import { useAntdModal } from "@/hooks/useAntdModal"
import { App, Modal } from "antd"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, opts?: string | { defaultValue?: string }) =>
      typeof opts === "string" ? opts : opts?.defaultValue ?? _key
  })
}))

describe("ADR-147 Prompts UX remediation contracts", () => {
  it("renders explicit SyncStatusBadge error state with retry trigger", () => {
    const onRetry = vi.fn()
    render(
      <SyncStatusBadge
        syncStatus="error"
        onRetry={onRetry}
      />
    )
    expect(screen.getByText("Sync error")).toBeInTheDocument()
    const retryBtn = screen.getByRole("button", { name: /retry sync/i })
    fireEvent.click(retryBtn)
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it("includes error syncStatus prompts in buildSyncBatchPlan retry tasks", () => {
    const plan = buildSyncBatchPlan([
      {
        prompt: {
          id: "err-1",
          name: "Errored Prompt",
          syncStatus: "error",
          serverId: 42,
          studioProjectId: 7
        },
        syncStatus: "error"
      }
    ])
    expect(plan.tasks).toHaveLength(1)
    expect(plan.tasks[0].promptId).toBe("err-1")
  })

  it("renders PromptGalleryCard with checkbox, SyncStatusBadge, and actions without nested buttons", () => {
    const onToggleSelect = vi.fn()
    const onClick = vi.fn()
    const { container } = render(
      <PromptGalleryCard
        prompt={{
          id: "gal-1",
          title: "Gallery Prompt",
          previewSystem: "Be concise.",
          keywords: ["writing", "concise"],
          favorite: false,
          syncStatus: "error",
          sourceSystem: "workspace",
          updatedAt: Date.now(),
          createdAt: Date.now(),
          usageCount: 0
        }}
        selected={false}
        onToggleSelect={onToggleSelect}
        onClick={onClick}
        isOnline={true}
        renderActions={() => <button type="button">Use in chat</button>}
      />
    )

    // No nested <button> inside <button>
    expect(container.querySelectorAll("button button")).toHaveLength(0)

    const checkbox = screen.getByRole("checkbox")
    fireEvent.click(checkbox)
    expect(onToggleSelect).toHaveBeenCalledWith(true)
    expect(onClick).not.toHaveBeenCalled()

    expect(container.querySelector(".lucide-circle-alert")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Use in chat" })).toBeInTheDocument()
  })

  it("supports visual few-shot card creation and JSON toggle in PromptFewShotEditor", () => {
    const onChange = vi.fn()
    render(<PromptFewShotEditor value={[]} allowJsonToggle onChange={onChange} />)

    fireEvent.click(screen.getByTestId("few-shot-add-btn"))
    expect(onChange).toHaveBeenCalledWith([{ input: "", output: "" }])

    fireEvent.click(screen.getByText("JSON"))
    expect(screen.getByTestId("prompt-few-shot-json")).toBeInTheDocument()
  })

  it("never passes Prompt Studio serverId to Prompts_DB collection membership", () => {
    expect(
      getPromptCollectionMembershipId({
        serverLibraryId: 99,
        serverId: 12,
        studioProjectId: 3,
        sourceSystem: "studio"
      })
    ).toBe(99)

    expect(
      getPromptCollectionMembershipId({
        serverId: 12,
        studioProjectId: 3,
        sourceSystem: "studio"
      })
    ).toBeNull()

    expect(
      getPromptCollectionMembershipId({
        serverId: 55
      })
    ).toBe(55)
  })

  it("constrains optimization strategies to the 4 backend-accepted strategies", () => {
    const names = defaultOptimizationStrategies.map((s) => s.name)
    expect(names).toEqual(["iterative", "mipro", "bootstrap", "mcts"])
    expect(isAcceptedOptimizationStrategy("mipro")).toBe(true)
    expect(isAcceptedOptimizationStrategy("beam_search")).toBe(false)
    expect(getOptimizationStrategyLabel("mipro")).toContain("MIPRO")
    expect(getOptimizationStrategyLabel("beam_search")).toBe("Beam Search (Legacy)")
  })

  it("searches trash prompts across name, content, author, and keywords", () => {
    const trash = [
      {
        id: "t1",
        name: "Alpha",
        system_prompt: "Translate to Spanish",
        author: "Elena",
        keywords: ["i18n", "spanish"]
      },
      {
        id: "t2",
        name: "Beta",
        user_prompt: "Summarize meeting notes",
        author: "Marcus",
        keywords: ["meetings"]
      }
    ]
    expect(filterTrashPromptsByName(trash, "Spanish")).toHaveLength(1)
    expect(filterTrashPromptsByName(trash, "Elena")).toHaveLength(1)
    expect(filterTrashPromptsByName(trash, "i18n")).toHaveLength(1)
    expect(filterTrashPromptsByName(trash, "meeting")).toHaveLength(1)
  })

  it("falls back to static Modal in useAntdModal when App.useApp().modal.confirm is missing", () => {
    const spy = vi.spyOn(App, "useApp").mockReturnValue({
      modal: {} as any,
      message: {} as any,
      notification: {} as any
    })
    const { result } = renderHook(() => useAntdModal())
    expect(typeof result.current?.confirm).toBe("function")
    expect(result.current).toBe(Modal)
    spy.mockRestore()
  })

  it("detects structuredPromptDefinition differences in ConflictResolutionModal", () => {
    render(
      <ConflictResolutionModal
        open={true}
        onClose={vi.fn()}
        onResolve={vi.fn()}
        conflictInfo={{
          localPrompt: {
            id: "local-struct-1",
            title: "Structured Prompt",
            name: "Structured Prompt",
            content: "Be concise.",
            is_system: true,
            system_prompt: "Be concise.",
            user_prompt: "",
            createdAt: 1,
            structuredPromptDefinition: {
              schema_version: 1,
              blocks: [{ id: "b1", role: "system", content: "Local structured block" }]
            } as any
          },
          serverPrompt: {
            id: 42,
            project_id: 7,
            name: "Structured Prompt",
            system_prompt: "Be concise.",
            user_prompt: "",
            version_number: 2,
            created_at: "2026-12-05T00:00:00Z",
            updated_at: "2026-12-05T00:00:00Z",
            prompt_definition: {
              schema_version: 1,
              blocks: [{ id: "b1", role: "system", content: "Server structured block" }]
            } as any
          },
          localUpdatedAt: Date.now(),
          serverUpdatedAt: "2026-12-05T00:00:00Z"
        }}
      />
    )
    expect(
      screen.getByText("Differences detected between local and server versions.")
    ).toBeInTheDocument()
    expect(screen.getByText("Structured definition")).toBeInTheDocument()
  })
})
