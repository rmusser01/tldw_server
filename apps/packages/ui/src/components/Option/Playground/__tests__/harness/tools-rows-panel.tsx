import React from "react"
import { vi } from "vitest"
import { ComposerToolsPanel } from "../../ComposerToolsPanel"
import { useComposerToolsRows, type ComposerToolsRowsInput } from "../../hooks/useComposerToolsRows"

/** The real Tools rows, as PlaygroundForm builds them, for ComposerToolbar's panel slot in tests. */
export const RowsPanel = (overrides: Partial<ComposerToolsRowsInput>) => {
  const rows = useComposerToolsRows({
    hasWebSearch: true,
    webSearch: false,
    onToggleWebSearch: vi.fn(),
    sources: { pinned: 0, tabs: 0, files: 0, sourcesOnly: false },
    contextToolsOpen: false,
    onOpenSources: vi.fn(),
    savedRoleplay: false,
    instructions: { summary: null, character: null },
    onOpenInstructions: vi.fn(),
    character: { name: null, sceneOn: false },
    onOpenCharacter: vi.fn(),
    style: { preset: null, isSet: false, valueLine: "Model default", ready: true, choose: vi.fn(), reset: vi.fn() },
    modelTools: {
      choice: "none", onChoiceChange: vi.fn(), toolCount: 0, loading: false, checked: false,
      unavailableReason: null, characterChat: false, open: false, onOpenChange: vi.fn(), onConfigure: vi.fn()
    },
    interactive: { on: false, sending: false, onToggle: vi.fn() },
    ...overrides
  })
  return (
    <ComposerToolsPanel thisChat={rows.thisChat} nextMessage={rows.nextMessage} temporary={false}
      onOpenAdvancedSettings={vi.fn()} onOpenNewChatDefaults={vi.fn()} />
  )
}
