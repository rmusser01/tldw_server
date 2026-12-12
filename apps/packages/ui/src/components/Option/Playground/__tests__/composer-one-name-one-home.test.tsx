// @vitest-environment jsdom
// CC-08 (#3101), owner decision [1]: one name and one home per feature. The
// redesign's names stay ("Search & Context", "Runtime"); web search has one
// toggle (the Tools tray) and one spelling; Modes holds conversation modes.
import React from "react"
import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { PlaygroundAttachmentButton } from "../PlaygroundSendControl"
import { PlaygroundContextRail } from "../PlaygroundContextRail"
import { PlaygroundModeLauncher } from "../PlaygroundModeLauncher"
import { PlaygroundToolsPopover } from "../PlaygroundToolsPopover"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string) => fallback ?? key
  })
}))

vi.mock("antd", () => ({
  Popover: ({
    content,
    children
  }: {
    content: React.ReactNode
    children: React.ReactNode
  }) => (
    <div>
      {children}
      {content}
    </div>
  ),
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Switch: ({
    checked,
    onChange,
    "aria-label": ariaLabel
  }: {
    checked?: boolean
    onChange?: (value: boolean) => void
    "aria-label"?: string
  }) => (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel}
      onClick={() => onChange?.(!checked)}
    />
  ),
  Radio: () => null
}))

vi.mock("react-router-dom", () => ({
  Link: ({ children, to }: { children: React.ReactNode; to: string }) => (
    <a href={to}>{children}</a>
  )
}))

const t = (key: string, fallback?: string) => fallback ?? key

const testDir = path.dirname(fileURLToPath(import.meta.url))
const srcRoot = path.resolve(testDir, "../../../../")
const readLocale = (file: string) =>
  JSON.parse(
    readFileSync(path.resolve(srcRoot, "assets/locale/en", file), "utf8")
  )

const modeLauncherProps = (
  compareFeatureEnabled = false
): React.ComponentProps<typeof PlaygroundModeLauncher> => ({
  open: true,
  onOpenChange: vi.fn(),
  compareModeActive: false,
  compareFeatureEnabled,
  onToggleCompare: vi.fn(),
  selectedCharacterName: null,
  onOpenCharacterScene: vi.fn(),
  onModeAnnouncement: vi.fn(),
  t
})

const toolsPopoverProps = (): React.ComponentProps<
  typeof PlaygroundToolsPopover
> => ({
  toolsPopoverOpen: true,
  onToolsPopoverChange: vi.fn(),
  isProMode: false,
  onOpenImageGenerate: vi.fn(),
  useOCR: false,
  onUseOCRChange: vi.fn(),
  hasWebSearch: true,
  simpleInternetSearch: false,
  onSimpleInternetSearchChange: vi.fn(),
  defaultInternetSearchOn: false,
  onDefaultInternetSearchOnChange: vi.fn(),
  onNavigateWebSearchSettings: vi.fn(),
  advancedToolsExpanded: false,
  onAdvancedToolsExpandedChange: vi.fn(),
  allowExternalImages: false,
  onAllowExternalImagesChange: vi.fn(),
  showMoodBadge: false,
  onShowMoodBadgeChange: vi.fn(),
  showMoodConfidence: false,
  onShowMoodConfidenceChange: vi.fn(),
  onOpenRawRequest: vi.fn(),
  voiceChatAvailable: true,
  voiceChatEnabled: false,
  voiceChatState: "idle",
  voiceChatStatusLabel: "Voice chat",
  onVoiceChatToggle: vi.fn(),
  isSending: false,
  voiceChatSettingsFields: null,
  imageProviderControl: null,
  historyLength: 0,
  onClearContext: vi.fn(),
  t
})

const contextRailProps = (): React.ComponentProps<
  typeof PlaygroundContextRail
> => ({
  hasContext: false,
  contextSummary: [],
  sessionLabel: "Local chat",
  historyLinked: false,
  temporaryChat: false,
  onToggleTemporaryChat: vi.fn(),
  contextCounts: { files: 0, knowledge: 0, media: 0, research: 0 },
  onOpenSearchContext: vi.fn()
})

describe("CC-08: one name and one home per composer feature", () => {
  it("keeps Modes to conversation modes; panels and toggles live in their own homes", () => {
    render(<PlaygroundModeLauncher {...modeLauncherProps(true)} />)

    expect(
      screen.getByRole("button", { name: /Character & scene/ })
    ).toBeInTheDocument()
    // The glossary's name for Compare (CC-08 review).
    expect(
      screen.getByRole("button", { name: /Compare models/ })
    ).toBeInTheDocument()
    expect(screen.queryByText("Compare responses")).not.toBeInTheDocument()
    expect(screen.queryByText("Knowledge panel")).not.toBeInTheDocument()
    expect(screen.queryByText("Voice mode")).not.toBeInTheDocument()
    expect(screen.queryByText(/web search/i)).not.toBeInTheDocument()
  })

  it("leaves web search's on/off switch to the Tools tray and keeps its settings in More tools", () => {
    render(<PlaygroundToolsPopover {...toolsPopoverProps()} />)

    expect(screen.queryByText(/Enable web search/i)).not.toBeInTheDocument()
    expect(screen.getByText("Web search")).toBeInTheDocument()
    expect(screen.queryByText("Web Search")).not.toBeInTheDocument()
    expect(screen.getByText("Simple search mode")).toBeInTheDocument()
    expect(screen.getByText("Default on for new chats")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /Open web search settings/ })
    ).toBeInTheDocument()
    // Search & Context has its own homes (Tools tray, attach menu, rail).
    expect(screen.queryByText(/Knowledge Panel/i)).not.toBeInTheDocument()
    expect(screen.getByText("Images")).toBeInTheDocument()
    expect(screen.queryByText("Attachments")).not.toBeInTheDocument()
  })

  it("shows web search in the Context rail as a source, not as a second toggle", () => {
    const props = contextRailProps()
    render(<PlaygroundContextRail {...props} />)

    expect(
      screen.queryByRole("button", { name: /web search/i })
    ).not.toBeInTheDocument()
    const addSources = screen.getByRole("button", {
      name: "Add sources from Search & Context"
    })
    expect(addSources).toHaveTextContent("Add sources")
    fireEvent.click(addSources)
    expect(props.onOpenSearchContext).toHaveBeenCalledTimes(1)
  })

  it("names Search & Context in the attach menu", () => {
    render(
      <PlaygroundAttachmentButton
        isProMode={false}
        chatMode="rag"
        onImageUpload={vi.fn()}
        onDocumentUpload={vi.fn()}
        onOpenKnowledgePanel={vi.fn()}
        attachmentMenuOpen
        onAttachmentMenuChange={vi.fn()}
        t={t}
      />
    )

    expect(
      screen.getByRole("button", { name: "Manage in Search & Context" })
    ).toBeInTheDocument()
    expect(screen.queryByText(/Knowledge Panel/i)).not.toBeInTheDocument()
  })

  it("uses one name for the knowledge feature and one spelling for web search in the English copy", () => {
    const playground = readLocale("playground.json")
    const sidepanel = readLocale("sidepanel.json")
    const common = readLocale("common.json")

    const knowledgeCopy = [
      playground.attachments.manageContext,
      playground.attachments.imageDisabledBody,
      playground.composer.manageContextHint,
      sidepanel.knowledge.title,
      sidepanel.rag.show
    ]
    for (const copy of knowledgeCopy) {
      expect(copy).toContain("Search & Context")
      expect(copy).not.toMatch(/Knowledge (Panel|Search)/i)
    }
    expect(common.commandPalette.toggleWebSearch).toBe("Toggle web search")
    expect(common.commandPalette.toggleKnowledgeSearch).toContain(
      "Search & Context"
    )
  })

  it("keeps the composer's own fallbacks free of the old names", () => {
    const files = [
      "components/Option/Playground/PlaygroundModeLauncher.tsx",
      "components/Option/Playground/PlaygroundToolsPopover.tsx",
      "components/Option/Playground/PlaygroundSendControl.tsx",
      "components/Option/Playground/PlaygroundContextRail.tsx",
      "components/Option/Playground/AttachmentsSummary.tsx",
      "components/Knowledge/KnowledgePanel.tsx"
    ]
    for (const file of files) {
      const source = readFileSync(path.resolve(srcRoot, file), "utf8")
      expect(source, file).not.toMatch(/"Knowledge (Panel|panel|Search)"/)
      expect(source, file).not.toMatch(/Manage in Knowledge Panel/)
      expect(source, file).not.toMatch(/"Web Search"/)
    }
  })

  // CC-08 review: the guard covers every English string, not just a list,
  // so a leftover like the Context tab's "Enable Knowledge Search" fails it.
  it("uses no old name for Search & Context or web search in any English string", () => {
    const allowed = new Set([
      // The /knowledge workspace page, a different feature.
      "knowledge.json:search.title"
    ])
    const localeDir = path.resolve(srcRoot, "assets/locale/en")
    const offenders: string[] = []
    const walk = (file: string, value: unknown, key: string) => {
      if (typeof value === "string") {
        if (
          /Knowledge Search|Knowledge Panel|Knowledge panel|Web Search/.test(value) &&
          !allowed.has(`${file}:${key}`)
        )
          offenders.push(`${file}:${key} = ${value}`)
        return
      }
      if (value && typeof value === "object")
        for (const [child, nested] of Object.entries(value))
          walk(file, nested, key ? `${key}.${child}` : child)
    }
    for (const file of readdirSync(localeDir).filter((name) => name.endsWith(".json")))
      walk(file, JSON.parse(readFileSync(path.join(localeDir, file), "utf8")), "")
    expect(offenders).toEqual([])
  })

  it("keeps the old names out of the fallbacks of the renamed features", () => {
    for (const file of [
      "components/Knowledge/ContextTab/ContextTab.tsx",
      "components/Knowledge/KnowledgeTabs.tsx",
      "tutorials/definitions/playground.ts",
      "components/Common/CommandPalette.tsx",
      "hooks/playground/useSlashCommands.ts",
      "hooks/useSlashCommands.tsx"
    ]) {
      const source = readFileSync(path.resolve(srcRoot, file), "utf8")
      expect(source, file).not.toMatch(/"(Enable )?Knowledge Search"|Knowledge panel sections|"Web Search"|"Toggle Web Search"/)
    }
  })

  it("names the real way out when images are blocked by Search & Context answers", () => {
    const playground = readLocale("playground.json")
    expect(playground.attachments.imageDisabledBody).toContain("/search")
  })

  it("keeps the system prompt in one Instructions home", () => {
    const files = ["components/Option/Playground/ComposerToolbar.tsx"]
    for (const file of files) {
      const source = readFileSync(path.resolve(srcRoot, file), "utf8")
      expect(source, file).not.toMatch(/SystemPromptTemplatesModal/)
      expect(source, file).not.toMatch(/"System prompts"/)
    }
    const playground = readLocale("playground.json")
    expect(playground.composer.instructions).toBe("Instructions")
    expect(playground.cockpit.prompt).toBe("Instructions")
  })

  it("inserts saved prompts from the attach menu, not from Tools", () => {
    const onInsertSavedPrompt = vi.fn()
    render(
      <PlaygroundAttachmentButton
        isProMode={false}
        chatMode="normal"
        onImageUpload={vi.fn()}
        onDocumentUpload={vi.fn()}
        onOpenKnowledgePanel={vi.fn()}
        onInsertSavedPrompt={onInsertSavedPrompt}
        attachmentMenuOpen
        onAttachmentMenuChange={vi.fn()}
        t={t}
      />
    )

    const insert = screen.getByRole("button", { name: /Insert saved prompt…/ })
    expect(insert).toHaveTextContent("/prompt")
    fireEvent.click(insert)
    expect(onInsertSavedPrompt).toHaveBeenCalledOnce()
    const toolbar = readFileSync(
      path.resolve(srcRoot, "components/Option/Playground/ComposerToolbar.tsx"),
      "utf8"
    )
    expect(toolbar).not.toMatch(/<PromptSelect\b/)
  })

  it("opens Character & scene from Modes", () => {
    const props = modeLauncherProps(false)
    render(<PlaygroundModeLauncher {...props} />)

    const entries = screen
      .getAllByRole("button")
      .filter((button) => button.textContent !== "Modes")
    expect(entries).toHaveLength(1)
    fireEvent.click(screen.getByRole("button", { name: /Character & scene/ }))
    expect(props.onOpenCharacterScene).toHaveBeenCalledTimes(1)
  })

  it("moves focus to Modes before opening Character & scene, so the sheet can return it there", () => {
    let focusedOnOpen: Element | null = null
    const props = { ...modeLauncherProps(false), onOpenCharacterScene: vi.fn(() => { focusedOnOpen = document.activeElement }) }
    render(<PlaygroundModeLauncher {...props} />)

    const entry = screen.getByRole("button", { name: /Character & scene/ })
    entry.focus()
    fireEvent.click(entry)
    // The menu closes after the click, so its item can't take focus back from the sheet.
    expect(focusedOnOpen).toBe(screen.getByRole("button", { name: "Modes" }))
  })

  it("keeps role-play-era names out of the sheet's copy", () => {
    const composer = readLocale("playground.json").composer
    for (const gone of ["rolePlayLayers", "rolePlayRestoreError", "resetGeneration", "previewChanges", "sceneDetails"])
      expect(composer).not.toHaveProperty(gone)
    const offenders: string[] = []
    const walk = (value: unknown, key: string) => {
      if (typeof value === "string") {
        if (/drawer|Identity and behavior were applied/i.test(value)) offenders.push(`${key} = ${value}`)
      } else if (value && typeof value === "object") {
        for (const [child, nested] of Object.entries(value)) walk(nested, `${key}.${child}`)
      }
    }
    walk(composer, "composer")
    expect(offenders).toEqual([])
    for (const file of ["RolePlaySetupDrawer.tsx", "PlaygroundForm.tsx"]) {
      const source = readFileSync(path.resolve(srcRoot, "components/Option/Playground", file), "utf8")
      expect(source, file).not.toMatch(/Identity and behavior were applied|Role-play layers/)
    }
  })

  it("keeps character, scene and avatar in one Character & scene home", () => {
    const playgroundDir = path.resolve(srcRoot, "components/Option/Playground")
    const source = (file: string) =>
      readFileSync(path.resolve(playgroundDir, file), "utf8")
    expect(source("ComposerToolbar.tsx")).not.toMatch(/BuddyManagementButton/)

    const playground = readLocale("playground.json")
    expect(playground.composer.characterScene).toBe("Character & scene")
    const offenders: string[] = []
    const walk = (value: unknown, key: string) => {
      if (typeof value === "string") {
        if (/role-play setup/i.test(value)) offenders.push(`${key} = ${value}`)
      } else if (value && typeof value === "object") {
        for (const [child, nested] of Object.entries(value)) walk(nested, key ? `${key}.${child}` : child)
      }
    }
    walk(playground, "")
    expect(offenders).toEqual([])

    // Comments too: the old name should not survive anywhere in the feature's code.
    const named: string[] = []
    const scan = (dir: string) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name)
        if (entry.isDirectory()) {
          if (entry.name !== "__tests__") scan(full)
        } else if (/\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name)) {
          if (/role-play setup/i.test(readFileSync(full, "utf8")))
            named.push(path.relative(playgroundDir, full))
        }
      }
    }
    scan(playgroundDir)
    expect(named).toEqual([])
  })
})
