// @vitest-environment jsdom
import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it, vi } from "vitest"
import { executeKeyboardShortcuts } from "@/hooks/keyboard/useKeyboardShortcuts"

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const uiSrcRoot = path.resolve(__dirname, "../../../..")

const readUiFile = (relPath: string) =>
  fs.readFileSync(path.join(uiSrcRoot, relPath), "utf8")

describe("Horizon 0C layout safety, touch targets, keyboard & ARIA contracts", () => {
  it("enforces 1024px rail mutual exclusion, removes artifacts edge tab & static Composer badge, and uses focus-trapped mobile Artifacts Drawer", () => {
    const playground = readUiFile("components/Option/Playground/Playground.tsx")
    const workbench = readUiFile("components/Option/Playground/PlaygroundWorkbenchSlot.tsx")

    expect(playground).not.toContain("playground-artifacts-edge-expand")
    expect(playground).not.toContain('t("playground:regions.composer", "Composer")')
    expect(playground).toContain('(min-width: 1024px) and (max-width: 1439px)')
    expect(playground).toContain('useLayoutUiStore.getState().setChatSidebarCollapsed(true)')
    expect(playground).toContain('const defaultChatLayoutMode: PlaygroundCockpitMode = "cockpit"')
    expect(playground).toContain('>("playgroundChatMobileCockpitPanel", null)')
    expect(playground).toContain('activeSurface={isDesktopViewport ? "desktop" : "mobile"}')
    expect(workbench).toContain('<Drawer')
    expect(playground).toContain('aria-label={t(\n                        "playground:search.placeholder"')
    expect(playground).toContain('closest(\'[role="dialog"], [aria-modal="true"]\')')
  })

  it("ensures 44px touch targets and non-wrapping chrome on toolbar, compare cluster, and help modal", () => {
    const playground = readUiFile("components/Option/Playground/Playground.tsx")
    const toolbar = readUiFile("components/Option/Playground/ComposerToolbar.tsx")
    const compare = readUiFile("components/Option/Playground/PlaygroundCompareCluster.tsx")
    const helpModal = readUiFile("components/Common/PageHelpModal.tsx")
    const sidebar = readUiFile("components/Common/ChatSidebar.tsx")

    expect(playground).toMatch(/data-testid="playground-thread-search-trigger"[\s\S]*?min-h-11 min-w-11/)
    expect(playground).not.toContain('min-h-[26px] min-w-[26px]')
    expect(toolbar).toMatch(/data-testid="composer-persistence"[\s\S]*?COMPOSER_TOOLBAR_TOKENS\.textControl[\s\S]*?whitespace-nowrap/)
    expect(compare).toContain("ml-0 space-y-2 border-l border-dashed border-border pl-2 sm:ml-10 sm:pl-4")
    expect(helpModal).toContain("shrink-0 whitespace-nowrap")
    expect(sidebar).toContain("<nav")
    expect(sidebar).toContain("aria-label={historyLandmarkLabel}")
    expect(sidebar).toContain("h-dvh")
    expect(sidebar).not.toContain("h-screen")
    expect(sidebar).toContain('hostedMode ? "/account" : "/settings"')
  })

  it("exposes aria-expanded on every composer/tool disclosure trigger", () => {
    const toolsPopover = readUiFile("components/Option/Playground/PlaygroundToolsPopover.tsx")
    const modelTools = readUiFile("components/Option/Playground/ToolsModelToolsRow.tsx")
    const toolsRows = readUiFile("components/Option/Playground/hooks/useComposerToolsRows.tsx")
    const sendControl = readUiFile("components/Option/Playground/PlaygroundSendControl.tsx")

    expect(toolsPopover).toContain("aria-expanded={advancedToolsExpanded}")
    expect(toolsPopover).toContain("aria-expanded={toolsPopoverOpen}")
    // Model tools replaced the MCP popover; Search & Context's row chevron says whether it is open. Modes is gone.
    expect(modelTools).toContain("aria-expanded={open}")
    expect(toolsRows).toContain("aria-expanded={input.contextToolsOpen}")
    expect(sendControl).toMatch(/<MenuButton\s+open={attachmentMenuOpen}/)
    expect(sendControl).toMatch(/<MenuButton\s+open={sendMenuOpen}/)
  })

  it("sets ignoreIfEditable on useChatShortcuts and useQuickChatShortcuts", () => {
    const shortcutsSrc = readUiFile("hooks/keyboard/useKeyboardShortcuts.ts")
    expect(shortcutsSrc).toMatch(/description:\s*'Start new chat'[\s\S]{0,120}ignoreIfEditable:\s*true/)
    expect(shortcutsSrc).toMatch(/description:\s*'Toggle Quick Chat Helper'[\s\S]{0,120}ignoreIfEditable:\s*true/)

    const input = document.createElement("textarea")
    document.body.appendChild(input)
    input.focus()
    const action = vi.fn()
    try {
      const event = new KeyboardEvent("keydown", {
        key: "u",
        ctrlKey: true,
        shiftKey: true,
        bubbles: true,
      })
      Object.defineProperty(event, "target", { value: input })
      executeKeyboardShortcuts(event, [
        {
          shortcut: { key: "u", ctrlKey: true, shiftKey: true },
          action,
          ignoreIfEditable: true,
        },
      ])
      expect(action).not.toHaveBeenCalled()
    } finally {
      input.remove()
    }
  })
})
