import { existsSync, readFileSync } from "node:fs"
import { describe, expect, it } from "vitest"

const chatFormPathCandidates = [
  "src/components/Sidepanel/Chat/form.tsx",
  "../packages/ui/src/components/Sidepanel/Chat/form.tsx",
  "apps/packages/ui/src/components/Sidepanel/Chat/form.tsx"
]

const chatFormPath = chatFormPathCandidates.find((candidate) =>
  existsSync(candidate)
)

if (!chatFormPath) {
  throw new Error("Unable to locate Sidepanel chat form source for compact toolbar contract test")
}

const chatFormSource = readFileSync(chatFormPath, "utf8")

const characterControlsSheetPathCandidates = [
  "src/components/Sidepanel/Chat/CharacterControlsSheet.tsx",
  "../packages/ui/src/components/Sidepanel/Chat/CharacterControlsSheet.tsx",
  "apps/packages/ui/src/components/Sidepanel/Chat/CharacterControlsSheet.tsx"
]

const characterControlsSheetPath = characterControlsSheetPathCandidates.find((candidate) =>
  existsSync(candidate)
)

if (!characterControlsSheetPath) {
  throw new Error("Unable to locate Sidepanel character controls sheet source for compact toolbar contract test")
}

const characterControlsSheetSource = readFileSync(characterControlsSheetPath, "utf8")

const controlRowPathCandidates = [
  "src/components/Sidepanel/Chat/ControlRow.tsx",
  "../packages/ui/src/components/Sidepanel/Chat/ControlRow.tsx",
  "apps/packages/ui/src/components/Sidepanel/Chat/ControlRow.tsx"
]

const controlRowPath = controlRowPathCandidates.find((candidate) =>
  existsSync(candidate)
)

if (!controlRowPath) {
  throw new Error("Unable to locate Sidepanel control row source for compact toolbar contract test")
}

const controlRowSource = readFileSync(controlRowPath, "utf8")

describe("sidepanel chat compact toolbar contract", () => {
  it("keeps compact icon controls at a minimum 44px touch target", () => {
    expect(chatFormSource).toMatch(/h-11 w-11 min-h-\[44px\] min-w-\[44px\]/)
  })

  it("reuses the effective assistant overlay contract for compact character controls", () => {
    expect(chatFormSource).toContain("resolveEffectiveAssistantState")
    expect(chatFormSource).toContain("chat-character-controls-trigger")
    expect(chatFormSource).toContain("CharacterControlsSheet")
    expect(characterControlsSheetSource).toContain("chat-character-controls-sheet")
    expect(characterControlsSheetSource).toContain("playground:characterRail.applyOverlay")
    expect(characterControlsSheetSource).toContain("playground:characterRail.clearOverlay")
    expect(characterControlsSheetSource).toContain("playground:characterRail.startTrackedCharacter")
    expect(characterControlsSheetSource).toContain("playground:characterRail.startTrackedPersona")
  })

  it("uses shared sizes for compact captions, settings and actions", () => {
    expect(chatFormSource).not.toMatch(/text-\[[\d.]+px\]/)
    expect(chatFormSource).toContain("text-caption font-medium leading-tight")
    expect(chatFormSource).toContain("text-control font-semibold")
  })

  it("includes visible compact labels for key icon actions", () => {
    expect(chatFormSource).toContain("playground:actions.uploadShort")
    expect(chatFormSource).toContain("playground:voiceChat.toggleShort")
    expect(chatFormSource).toContain("playground:actions.speechShort")
    expect(chatFormSource).toContain("playground:composer.stopShort")
  })

  it("keeps the split send-options trigger named separately from send", () => {
    expect(chatFormSource).toContain("Open message delivery options")
    expect(chatFormSource).not.toContain("Open send options")
  })

  it("keeps pro composer image attachment visible and accessible", () => {
    expect(controlRowSource).toContain('data-testid="chat-attach-image"')
    expect(controlRowSource).toContain('playground:actions.attachImage", "Attach image"')
    // 44px on touch (coarse pointers); the narrow side panel isn't touch by width (XS-15).
    expect(controlRowSource).toContain("[@media(pointer:coarse)]:min-h-11")
  })
})
