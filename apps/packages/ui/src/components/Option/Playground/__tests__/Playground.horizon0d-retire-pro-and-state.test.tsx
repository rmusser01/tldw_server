// @vitest-environment jsdom
import fs from "node:fs"
import path from "node:path"
import React from "react"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import * as uiSettings from "@/services/settings/ui-settings"
import { buildCockpitSessionSummary } from "../playground-cockpit-summaries"
import { PlaygroundContextRail } from "../PlaygroundContextRail"
import { PlaygroundRuntimeInspector } from "../PlaygroundRuntimeInspector"
import { PlaygroundToolsPopover } from "../PlaygroundToolsPopover"
import { EditMessageForm } from "@/components/Common/Playground/EditMessageForm"
import { getMessageEditFeedback } from "@/utils/message-edit-feedback"
import { ArtifactsPanel } from "@/components/Sidepanel/Chat/ArtifactsPanel"
import { useArtifactsStore, type ArtifactItem } from "@/store/artifacts"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown, options?: unknown) => {
      const fallback =
        typeof defaultValueOrOptions === "string"
          ? defaultValueOrOptions
          : typeof defaultValueOrOptions === "object" &&
              defaultValueOrOptions &&
              "defaultValue" in defaultValueOrOptions
            ? String((defaultValueOrOptions as { defaultValue: unknown }).defaultValue)
            : key
      const interpolation =
        typeof defaultValueOrOptions === "object" && defaultValueOrOptions
          ? (defaultValueOrOptions as Record<string, unknown>)
          : typeof options === "object" && options
            ? (options as Record<string, unknown>)
            : null
      if (!interpolation) return fallback
      return fallback.replace(/\{\{(\w+)\}\}/g, (_match, name) =>
        String(interpolation[name] ?? "")
      )
    }
  })
}))

vi.mock("react-router-dom", () => ({
  Link: ({
    children,
    to,
    ...props
  }: {
    children: React.ReactNode
    to?: string
    [key: string]: unknown
  }) => (
    <a href={typeof to === "string" ? to : "#"} {...props}>
      {children}
    </a>
  )
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue, vi.fn()]
}))

const antdMessageMock = vi.hoisted(() => ({
  error: vi.fn(),
  success: vi.fn()
}))

vi.mock("antd", () => ({
  Popover: ({
    content,
    children
  }: {
    content: React.ReactNode
    children: React.ReactNode
  }) => (
    <div data-testid="popover">
      {children}
      {content}
    </div>
  ),
  Tooltip: ({
    title,
    children
  }: {
    title?: React.ReactNode
    children: React.ReactNode
  }) => (
    <div data-testid="tooltip" data-title={title ? String(title) : ""}>
      {children}
    </div>
  ),
  Switch: ({
    checked,
    disabled,
    onChange
  }: {
    checked?: boolean
    disabled?: boolean
    onChange?: (checked: boolean) => void
  }) => (
    <button
      type="button"
      role="switch"
      aria-checked={Boolean(checked)}
      disabled={disabled}
      onClick={() => onChange?.(!checked)}
    >
      switch
    </button>
  ),
  message: antdMessageMock
}))

vi.mock("@/store/option", () => {
  const state = {
    serverChatId: "chat-1",
    serverChatTitle: "Audit chat",
    historyId: null,
    temporaryChat: false,
    chatDraftAddress: null,
    chatDraftRevision: 0
  }
  const useStoreMessageOption = Object.assign(
    (selector: (s: typeof state) => unknown) => selector(state),
    { getState: () => state }
  )
  return { useStoreMessageOption }
})

const readSource = (relativePath: string) =>
  fs.readFileSync(path.resolve(__dirname, relativePath), "utf8")

describe("Horizon 0D: Retire Casual/Pro on /chat (preserving Extension Sidepanel)", () => {
  it("exports CHAT_DEVELOPER_TOOLS_SETTING defaulting to false and exposes it in ChatSettings", () => {
    const setting = (uiSettings as Record<string, any>).CHAT_DEVELOPER_TOOLS_SETTING
    expect(setting).toBeDefined()
    expect(setting.key).toBe("chatDeveloperTools")
    expect(setting.defaultValue).toBe(false)

    const chatSettingsSource = readSource("../../Settings/ChatSettings.tsx")
    expect(chatSettingsSource).toContain("CHAT_DEVELOPER_TOOLS_SETTING")
  })

  it("removes ModeToggle from ChatSidebar and Option/Sidebar while keeping Sidepanel ModeToggle intact", () => {
    const chatSidebarSource = readSource("../../../Common/ChatSidebar.tsx")
    const optionSidebarSource = readSource("../../Sidebar.tsx")
    const sidepanelSidebarSource = readSource("../../../Sidepanel/Chat/Sidebar.tsx")

    expect(chatSidebarSource).not.toContain("<ModeToggle")
    expect(optionSidebarSource).not.toContain("<ModeToggle")
    expect(sidepanelSidebarSource).toContain("ModeToggle")
  })

  it("removes useUiModeStore from PlaygroundForm and prevents defaultInternetSearchOn from mutating active chat webSearch", () => {
    const formSource = readSource("../PlaygroundForm.tsx")

    expect(formSource).not.toContain('from "@/store/ui-mode"')
    expect(formSource).not.toContain("useUiModeStore(")
    expect(formSource).not.toMatch(
      /if\s*\(\s*defaultInternetSearchOn\s*\)\s*\{\s*setWebSearch\(true\)/
    )
    expect(formSource).not.toContain("isProMode && replyTarget")
  })

  it("replaces display:none hover actions in Message.tsx with keyboard/touch-safe opacity visibility", () => {
    const messageSource = readSource("../../../Common/Playground/Message.tsx")

    expect(messageSource).not.toContain("hidden group-hover:flex group-focus-within:flex")
    expect(messageSource).toContain("[@media(hover:none)]:opacity-100")
  })

  it("keeps Dictation 1-tap visible outside the hidden Tools audio wrapper in ComposerToolbar", () => {
    const toolbarSource = readSource("../ComposerToolbar.tsx")

    expect(toolbarSource).not.toContain("!isProMode &&")
    expect(toolbarSource).not.toMatch(
      /hidden=\{!optionsExpanded && !dictationActive && !voiceChatEnabled\}[\s\S]{0,200}\{dictationControl\}/
    )
    expect(toolbarSource).toContain("onDismiss?: () => void")
  })

  it("wires useConversationContextComposition and resolveChatPersistenceKind into Playground.tsx", () => {
    const playgroundSource = readSource("../Playground.tsx")

    expect(playgroundSource).toContain("useConversationContextComposition")
    expect(playgroundSource).not.toContain('const compositionStatus = "idle" as const;')
    expect(playgroundSource).toContain("resolveChatPersistenceKind")
    expect(playgroundSource).toContain("temporaryChatLocked")
  })

  it("gates Compare cluster onContinue through savedReplyActions.continue", () => {
    const chatSource = readSource("../PlaygroundChat.tsx")
    const compareSource = readSource("../PlaygroundCompareCluster.tsx")

    expect(chatSource).toContain("runContinue={savedReplyActions.continue ? undefined : runContinue}")
    expect(compareSource).toContain("runContinue?:")
  })

  it("shows explicit scope badges in CurrentChatModelSettings", () => {
    const settingsSource = readSource("../../../Common/Settings/CurrentChatModelSettings.tsx")

    expect(settingsSource).toContain("This conversation")
    expect(settingsSource).toContain("Provider:model default")
  })
})

describe("Horizon 0D: +Tools scope labels & Model Playground rename", () => {
  afterEach(() => {
    cleanup()
  })

  it("labels per-chat vs global scope and renames /model-playground link to Open Model Playground", () => {
    render(
      <PlaygroundToolsPopover
        toolsPopoverOpen
        onToolsPopoverChange={vi.fn()}
        isProMode={false}
        onOpenImageGenerate={vi.fn()}
        onOpenKnowledgePanel={vi.fn()}
        useOCR={false}
        onUseOCRChange={vi.fn()}
        hasWebSearch
        webSearch={false}
        onWebSearchChange={vi.fn()}
        simpleInternetSearch={false}
        onSimpleInternetSearchChange={vi.fn()}
        defaultInternetSearchOn={false}
        onDefaultInternetSearchOnChange={vi.fn()}
        onNavigateWebSearchSettings={vi.fn()}
        advancedToolsExpanded={false}
        onAdvancedToolsExpandedChange={vi.fn()}
        allowExternalImages={false}
        onAllowExternalImagesChange={vi.fn()}
        showMoodBadge={false}
        onShowMoodBadgeChange={vi.fn()}
        showMoodConfidence={false}
        onShowMoodConfidenceChange={vi.fn()}
        onOpenRawRequest={vi.fn()}
        voiceChatAvailable
        voiceChatEnabled={false}
        voiceChatState="idle"
        voiceChatStatusLabel="Voice chat"
        onVoiceChatToggle={vi.fn()}
        isSending={false}
        voiceChatSettingsFields={null}
        imageProviderControl={null}
        historyLength={1}
        onClearContext={vi.fn()}
        t={(key, fallback) => fallback || key}
      />
    )

    expect(screen.getAllByText("This chat").length).toBeGreaterThan(0)
    expect(screen.getByText("Global")).toBeInTheDocument()
    expect(screen.getByText("New chats")).toBeInTheDocument()
    expect(screen.getByText(/Open Model Playground/)).toBeInTheDocument()
    expect(screen.queryByText("Compare models")).not.toBeInTheDocument()
  })
})

describe("Horizon 0D: State honesty in Session Summary, Context Rail & Runtime Inspector", () => {
  afterEach(() => {
    cleanup()
  })

  it("synchronizes buildCockpitSessionSummary with resolveChatPersistenceKind states", () => {
    const failed = buildCockpitSessionSummary({
      temporaryChat: false,
      serverChatId: "chat-42",
      historyId: "hist-1",
      serverChatLoadState: "loaded",
      persistenceKind: "serverFailed"
    } as any)
    expect(failed.status).toBe("failed")
    expect(failed.statusLabel).toMatch(/Couldn't save|Save failed/i)

    const saving = buildCockpitSessionSummary({
      temporaryChat: false,
      serverChatId: "chat-42",
      historyId: "hist-1",
      serverChatLoadState: "loaded",
      persistenceKind: "serverSaving"
    } as any)
    expect(saving.status).toBe("loading")
    expect(saving.statusLabel).toMatch(/Saving/i)
  })

  it("deduplicates History linked and disables temporary chat toggle when locked in PlaygroundContextRail", () => {
    render(
      <PlaygroundContextRail
        hasContext={false}
        contextSummary={[]}
        sessionLabel="Local chat"
        sessionStatus="loaded"
        sessionStatusLabel="Local history"
        sessionDetail="History linked"
        historyLinked
        webSearch={false}
        onToggleWebSearch={vi.fn()}
        temporaryChat
        temporaryChatLocked
        temporaryChatLockedReason="Temporary chats with messages cannot be switched to saved history."
        onToggleTemporaryChat={vi.fn()}
      />
    )

    expect(screen.getAllByText("History linked")).toHaveLength(1)
    const toggle = screen.getByRole("button", { name: "Save conversation" })
    expect(toggle).toBeDisabled()
  })

  it("applies semantic status color, hides idle disabled reasons in sr-only, avoids false provider:model default when no model, and highlights active MCP choice", () => {
    const { container } = render(
      <PlaygroundRuntimeInspector
        streaming={false}
        selectedProvider={null}
        selectedModel={null}
        runtimeStatus="error"
        runtimeStatusDetail="Server offline"
        onOpenModelSettings={vi.fn()}
        messageCount={0}
        canStopStreaming={false}
        canRegenerate={false}
        toolSummary={{
          label: "MCP tools",
          detail: "2 chat tools available",
          state: "available"
        }}
        toolChoice="required"
        onToolChoiceChange={vi.fn()}
      />
    )

    const statusEl = screen.getByText("Error")
    expect(statusEl.className).toContain("text-danger")

    const noTurnEl = screen.getByText("No turn is running.")
    expect(noTurnEl).toHaveClass("sr-only")

    expect(
      screen.queryByText("Default settings for this provider:model.")
    ).not.toBeInTheDocument()
    expect(
      screen.getByText("Select a model to view or customize generation settings.")
    ).toBeInTheDocument()

    const requiredBtn = screen.getByRole("button", {
      name: /MCP tool choice Required/i
    })
    const autoBtn = screen.getByRole("button", {
      name: /MCP tool choice Auto/i
    })
    expect(requiredBtn).toHaveAttribute("aria-pressed", "true")
    expect(requiredBtn.className).toContain("border-primary")
    expect(autoBtn).toHaveAttribute("aria-pressed", "false")
    expect(autoBtn.className).not.toContain("border-primary")
    expect(container).toBeTruthy()
  })
})

describe("Horizon 0D: ArtifactsPanel WebUI routing, history switcher, copy feedback & touch ergonomics", () => {
  const firstArtifact: ArtifactItem = {
    id: "art-1",
    title: "Comparison Table",
    content: "A,B\n1,2",
    language: "csv",
    kind: "table",
    table: { headers: ["A", "B"], rows: [["1", "2"]] }
  }
  const secondArtifact: ArtifactItem = {
    id: "art-2",
    title: "Query Script",
    content: "SELECT 1;",
    language: "sql",
    kind: "code",
    lineCount: 1
  }

  beforeEach(() => {
    antdMessageMock.error.mockReset()
    antdMessageMock.success.mockReset()
    useArtifactsStore.setState({
      active: null,
      isOpen: false,
      isPinned: false,
      history: [],
      unreadCount: 0
    })
  })

  afterEach(() => {
    cleanup()
    delete (window as any).__NEXT_DATA__
    vi.restoreAllMocks()
  })

  it("renders a history switcher when multiple artifacts exist, adds aria-label/aria-pressed on Pin, and gives copy feedback", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText }
    })

    useArtifactsStore.getState().openArtifact(firstArtifact)
    useArtifactsStore.getState().openArtifact(secondArtifact)

    render(<ArtifactsPanel />)

    const switcher = screen.getByRole("combobox", { name: /Switch artifact/i })
    expect(switcher).toBeInTheDocument()
    fireEvent.change(switcher, { target: { value: "art-1" } })
    expect(useArtifactsStore.getState().active?.id).toBe("art-1")

    const pinBtn = screen.getByRole("button", { name: /^Pin$/i })
    expect(pinBtn).toHaveAttribute("aria-pressed", "false")
    expect(pinBtn.className).toContain("min-h-11")

    const actions = screen.getByRole("group", { name: "Artifact actions" })
    const copyBtn = within(actions).getByRole("button", { name: /Copy/i })
    expect(copyBtn.className).not.toContain("uppercase")
    expect(copyBtn.className).not.toContain("rounded-full")

    fireEvent.click(copyBtn)
    expect(writeText).toHaveBeenCalledWith("A,B\n1,2")
    await vi.waitFor(() => {
      expect(antdMessageMock.success).toHaveBeenCalled()
    })
  })

  it("routes Save to Data Tables to /data-tables on WebUI instead of /options.html#/data-tables", async () => {
    ;(window as any).__NEXT_DATA__ = {}
    const assignSpy = vi.fn()
    const originalLocation = window.location
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { ...originalLocation, assign: assignSpy }
    })

    useArtifactsStore.getState().openArtifact(firstArtifact)
    render(<ArtifactsPanel />)

    const saveBtn = screen.getByRole("button", { name: /Save to Data Tables/i })
    fireEvent.click(saveBtn)

    await vi.waitFor(() => {
      expect(assignSpy).toHaveBeenCalledWith("/data-tables")
    })

    Object.defineProperty(window, "location", {
      configurable: true,
      value: originalLocation
    })
  })
})

describe("Horizon 0D: Upfront edit limitation messaging for temporary chats", () => {
  afterEach(() => {
    cleanup()
  })

  it("maps temporary_history_unavailable to clear feedback and disables blocked Save actions upfront", () => {
    const feedback = getMessageEditFeedback(new Error("temporary_history_unavailable"))
    expect(feedback.fallback).toMatch(/Temporary chat/i)

    render(
      <EditMessageForm
        value="Draft message"
        onSumbit={vi.fn()}
        onClose={vi.fn()}
        isBot={false}
        saveDisabledReason="Temporary chats do not persist message edits."
        saveAndSubmitDisabledReason="Temporary chats do not support Save & Submit."
      />
    )

    expect(
      screen.getByText(/Temporary chats do not persist message edits/i)
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "save" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "saveAndSubmit" })).toBeDisabled()
  })
})
