import { renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { usePlaygroundContextItems } from "../hooks/usePlaygroundContextItems"
import type { RolePlayState } from "../role-play-state"

const t = (key: string, defaultValueOrOptions?: any, options?: any) => {
  const defaultValue =
    typeof defaultValueOrOptions === "string" ? defaultValueOrOptions : defaultValueOrOptions?.defaultValue
  const interpolation = typeof defaultValueOrOptions === "object" ? defaultValueOrOptions : options
  return String(defaultValue || key).replace(/\{\{(\w+)\}\}/g, (_match, name) => String(interpolation?.[name] ?? ""))
}

type Deps = Parameters<typeof usePlaygroundContextItems>[0]

const createDeps = (overrides: Partial<Deps> = {}): Deps => ({
  selectedModel: "gpt-4.1",
  modelSummaryLabel: "GPT-4.1",
  isSessionDegraded: false,
  connectionStatusLabel: "Connected",
  isConnectionReady: true,
  compareModeActive: false,
  compareSelectedModels: [],
  selectedCharacterName: null,
  characterPendingApply: false,
  sources: { pinned: 0, tabs: 0, files: 0, sourcesOnly: false },
  webSearch: false,
  instructions: { summary: null, character: null },
  style: { isSet: false, valueLine: "Model default", reset: vi.fn() },
  toolChoice: "none",
  onToolChoiceChange: vi.fn(),
  interactive: { on: false, onToggle: vi.fn() },
  jsonMode: false,
  showTokenBudgetWarning: false,
  tokenBudgetRiskLevel: "unknown",
  tokenBudgetRiskLabel: "Unknown",
  projectedBudgetUtilizationPercent: null,
  nonMessageContextPercent: null,
  showNonMessageContextWarning: false,
  temporaryChat: false,
  openModelApiSelector: vi.fn(),
  focusConnectionCard: vi.fn(),
  setOpenModelSettings: vi.fn(),
  handleToggleWebSearch: vi.fn(),
  openKnowledgePanel: vi.fn(),
  openContextWindowModal: vi.fn(),
  updateChatModelSetting: vi.fn(),
  onFocusToolsRow: vi.fn(),
  t,
  ...overrides
})

const items = (deps: Deps) => renderHook(() => usePlaygroundContextItems(deps)).result.current
const chip = (deps: Deps, id: string) => {
  const found = items(deps).find((item) => item.id === id)
  if (!found) throw new Error(`no ${id} chip`)
  return found
}

const rolePlay: RolePlayState = {
  active: true,
  identity: { kind: "character", id: "7", name: "Mira" },
  behavior: { source: "custom", templateId: null, title: null, modified: false },
  scene: { active: true, summary: "A quiet library" },
  generationStyle: { key: "precise", label: "Precise" },
  context: { pinnedCount: 2, hasExternalContext: true }
} as RolePlayState

describe("usePlaygroundContextItems: each chip opens its Tools row", () => {
  it("opens the Style row from the Style chip, not Character & scene", () => {
    const deps = createDeps({
      style: { isSet: true, valueLine: "Precise", reset: vi.fn() },
      rolePlayState: rolePlay,
      onOpenRolePlaySetup: vi.fn()
    })
    const style = chip(deps, "style")
    expect(style).toMatchObject({ label: "Style", value: "Precise", tone: "active" })
    style.onClick?.()
    expect(deps.onFocusToolsRow).toHaveBeenCalledExactlyOnceWith("style")
    expect(deps.onOpenRolePlaySetup).not.toHaveBeenCalled()
  })

  it("returns Style to the model default from its ×", () => {
    const deps = createDeps({ style: { isSet: true, valueLine: "Precise", reset: vi.fn() } })
    const style = chip(deps, "style")
    expect(style.dismissLabel).toBe("Use the model default")
    style.onDismiss?.()
    expect(deps.style.reset).toHaveBeenCalledOnce()
    expect(items(createDeps()).find((item) => item.id === "style")).toBeUndefined()
  })

  it("gives content chips no ×", () => {
    const deps = createDeps({
      sources: { pinned: 2, tabs: 1, files: 0, sourcesOnly: false },
      instructions: {
        summary: { kind: "typed", title: null, edited: false, text: "Be brief.", revertText: null, defaultSentFirst: false },
        character: null
      }
    })
    const sources = chip(deps, "sources")
    const instructions = chip(deps, "instructions")
    expect(sources).toMatchObject({ label: "Sources", value: "2 pinned · 1 tabs", tone: "active" })
    expect(instructions).toMatchObject({ label: "Instructions", value: "Typed", tone: "active" })
    expect(sources.onDismiss).toBeUndefined()
    expect(instructions.onDismiss).toBeUndefined()
    sources.onClick?.()
    instructions.onClick?.()
    expect(deps.onFocusToolsRow).toHaveBeenNthCalledWith(1, "sources")
    expect(deps.onFocusToolsRow).toHaveBeenNthCalledWith(2, "instructions")
  })

  it("shows the Instructions chip only for a template, library prompt or typed text", () => {
    const summary = (kind: "default" | "none" | "template") => ({
      kind, title: kind === "template" ? "Concise" : null, edited: false, text: "", revertText: null, defaultSentFirst: false
    })
    expect(items(createDeps({ instructions: { summary: summary("default"), character: null } })).map((i) => i.id)).not.toContain("instructions")
    expect(items(createDeps({ instructions: { summary: summary("none"), character: { name: "Mira", saved: true } } })).map((i) => i.id)).not.toContain("instructions")
    expect(chip(createDeps({ instructions: { summary: summary("template"), character: null } }), "instructions").value).toBe("Template · Concise")
  })

  it("keeps the character chip's × to clear the selection only", () => {
    const deps = createDeps({ rolePlayState: rolePlay, onClearRolePlayIdentity: vi.fn(), onOpenRolePlaySetup: vi.fn() })
    const character = chip(deps, "character")
    expect(character).toMatchObject({ label: "Character", value: "Mira", tone: "active" })
    character.onClick?.()
    expect(deps.onFocusToolsRow).toHaveBeenCalledExactlyOnceWith("character")
    expect(deps.onClearRolePlayIdentity).not.toHaveBeenCalled()
    expect(deps.onOpenRolePlaySetup).not.toHaveBeenCalled()
    character.onDismiss?.()
    expect(deps.onClearRolePlayIdentity).toHaveBeenCalledOnce()
    // A character picked outside role-play shows the same chip.
    expect(chip(createDeps({ selectedCharacterName: "Ada" }), "character").value).toBe("Ada")
  })

  it("opens the model picker from the Compare chip and turns Compare off from its ×", () => {
    const deps = createDeps({ compareModeActive: true, compareSelectedModels: ["a", "b"], onDisableCompareMode: vi.fn() })
    const compare = chip(deps, "compare")
    compare.onClick?.()
    expect(deps.openModelApiSelector).toHaveBeenCalledOnce()
    expect(deps.setOpenModelSettings).not.toHaveBeenCalled()
    expect(compare.dismissLabel).toBe("Turn compare off")
    compare.onDismiss?.()
    expect(deps.onDisableCompareMode).toHaveBeenCalledOnce()
  })

  it("turns model tools and interactive answer off from their ×", () => {
    const deps = createDeps({ toolChoice: "auto", interactive: { on: true, onToggle: vi.fn() } })
    const modelTools = chip(deps, "modelTools")
    const interactive = chip(deps, "interactive")
    expect(modelTools).toMatchObject({ label: "Model tools", value: "Auto", dismissLabel: "Turn model tools off" })
    expect(interactive).toMatchObject({ label: "Interactive answer", dismissLabel: "Turn interactive answer off" })
    modelTools.onClick?.()
    interactive.onClick?.()
    expect(deps.onFocusToolsRow).toHaveBeenNthCalledWith(1, "modelTools")
    expect(deps.onFocusToolsRow).toHaveBeenNthCalledWith(2, "interactive")
    modelTools.onDismiss?.()
    interactive.onDismiss?.()
    expect(deps.onToolChoiceChange).toHaveBeenCalledExactlyOnceWith("none")
    expect(deps.interactive.onToggle).toHaveBeenCalledOnce()
  })

  it("hides the Web search chip while answers come only from sources", () => {
    const on = createDeps({ webSearch: true })
    const webSearch = chip(on, "webSearch")
    webSearch.onClick?.()
    expect(on.onFocusToolsRow).toHaveBeenCalledExactlyOnceWith("webSearch")
    expect(on.openKnowledgePanel).not.toHaveBeenCalled()
    webSearch.onDismiss?.()
    expect(on.handleToggleWebSearch).toHaveBeenCalledOnce()
    const ids = items(createDeps({ webSearch: true, sources: { pinned: 0, tabs: 0, files: 0, sourcesOnly: true } })).map((i) => i.id)
    expect(ids).not.toContain("webSearch")
    expect(ids).toContain("sources")
  })

  it("shows no Knowledge, Prompt, Preset or role-play layer chips", () => {
    const ids = items(
      createDeps({
        rolePlayState: rolePlay,
        selectedCharacterName: "Mira",
        sources: { pinned: 3, tabs: 0, files: 0, sourcesOnly: false }
      })
    ).map((item) => item.id)
    for (const gone of [
      "knowledge", "ragPinned", "rolePlayContext", "prompt", "preset", "rolePlayIdentity",
      "rolePlayBehavior", "rolePlayScene", "rolePlayGenerationStyle", "sessionUsage", "messageCount"
    ]) {
      expect(ids).not.toContain(gone)
    }
    expect(ids.filter((id) => id === "character")).toHaveLength(1)
  })
})
