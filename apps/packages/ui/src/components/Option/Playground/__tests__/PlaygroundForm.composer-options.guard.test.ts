import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

describe("PlaygroundForm composer options guard", () => {
  it("coordinates composer popovers through a single close-except helper", () => {
    const sourcePath = path.resolve(__dirname, "../PlaygroundForm.tsx")
    const source = fs.readFileSync(sourcePath, "utf8")

    expect(source).toContain("closeComposerPopoversExcept")
    expect(source).toContain('closeComposerPopoversExcept("context")')
    expect(source).toContain('closeComposerPopoversExcept("model")')
    expect(source).toContain('closeComposerPopoversExcept("mcp")')
    expect(source).toContain('closeComposerPopoversExcept("tools")')
    expect(source).toContain('closeComposerPopoversExcept("attachment")')
    expect(source).toContain('closeComposerPopoversExcept("send")')
    expect(source).toContain("handleMcpPopoverChange")
    expect(source).toContain("handleToolsPopoverChange")
    expect(source).toContain("handleAttachmentMenuChange")
    expect(source).toContain("handleSendMenuChange")
  })

  it("keeps legacy composer controls before transient notices", () => {
    const sourcePath = path.resolve(__dirname, "../PlaygroundForm.tsx")
    const source = fs.readFileSync(sourcePath, "utf8")
    const legacyReturnStart = source.indexOf("return (", source.indexOf("if (nextgenComposerEnabled)"))
    const toolbarIndex = source.indexOf("{composerToolbarSlot}", legacyReturnStart)
    const noticesIndex = source.indexOf("{composerNoticesNode}", legacyReturnStart)

    expect(toolbarIndex).toBeGreaterThan(legacyReturnStart)
    expect(noticesIndex).toBeGreaterThan(toolbarIndex)
  })
})

describe("PlaygroundForm advanced model settings", () => {
  const source = fs.readFileSync(path.resolve(__dirname, "../PlaygroundForm.tsx"), "utf8")

  it("opens the model picker from Change model", () => {
    const field = source.slice(source.indexOf('id: "model",'), source.indexOf('id: "character",'))
    expect(field).toContain("onClick: openModelApiSelector")
  })

  it("names the advanced window Advanced model settings in /chat", () => {
    expect(source).toMatch(/<LazyCurrentChatModelSettings[\s\S]*?title=\{toText\(t\("playground:composer\.tools\.advancedSettings", "Advanced model settings"\)\)\}/)
  })
})
