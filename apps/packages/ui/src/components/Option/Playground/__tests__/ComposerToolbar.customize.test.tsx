import {
  spyOnStorageGet,
  spyOnStorageSet,
  storageOriginal
} from "@/hooks/chat/__tests__/native-plasmo-storage-fixture"
import React from "react"
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within
} from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, afterEach, describe, expect, it, vi } from "vitest"
import { Storage } from "@plasmohq/storage"
import i18next from "i18next"
import { I18nextProvider } from "react-i18next"
import playground from "@/assets/locale/en/playground.json"
import common from "@/assets/locale/en/common.json"
import { ComposerToolbar } from "../ComposerToolbar"
import { useCasualComposerDisclosure } from "../hooks/useCasualComposerDisclosure"
import { RowsPanel } from "./harness/tools-rows-panel"
import { PlaygroundToolsPopover } from "../PlaygroundToolsPopover"
import { MemoryRouter } from "react-router-dom"
import { ConfigProvider } from "antd"
import { PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY } from "@/utils/output-formatting-guide"

const io = vi.hoisted(() => ({
  assistant: vi.fn(),
  prompt: vi.fn(),
  realAssistant: false
}))
// Actual toolbar/AntD/English and captured storage; only existing domain editors are leaf doubles.
vi.mock("@/components/Common/AssistantSelect", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/components/Common/AssistantSelect")>()
  return {
    AssistantSelect: (
      props: React.ComponentProps<typeof actual.AssistantSelect>
    ) => {
      io.assistant(props)
      return io.realAssistant ? (
        <actual.AssistantSelect {...props} />
      ) : (
        <button type="button">Choose character or persona</button>
      )
    }
  }
})
vi.mock("@/hooks/useSelectedAssistant", () => ({
  useSelectedAssistant: () => [null, vi.fn(), { isLoading: false }]
}))
vi.mock("@/hooks/chat/useChatSettingsRecord", () => ({
  useChatSettingsRecord: () => ({ settings: null, updateSettings: vi.fn() })
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: async () => undefined,
    listAllCharacters: async () => [{ id: 7, name: "Mira" }],
    listPersonaProfiles: async () => []
  }
}))

vi.mock("@/components/Common/PromptSelect", () => ({
  PromptSelect: (props: unknown) => {
    io.prompt(props)
    return <button type="button">Choose system prompt</button>
  }
}))
vi.mock("@/components/Layouts/ConnectionStatus", () => ({
  ConnectionStatus: () => <span>Connection status</span>
}))
vi.mock("../playground-features", () => ({
  ParameterPresets: () => <button type="button">Parameter presets</button>,
  ParameterPresetsDropdown: ({
    onChange
  }: {
    onChange?: (id: string) => void
  }) => (
    <button onClick={() => onChange?.("balanced")}>Balanced generation</button>
  ),
  SessionCostEstimation: () => <button type="button">Session cost</button>
}))

const translations = i18next.createInstance()
await translations.init({
  lng: "en",
  fallbackLng: "en",
  resources: { en: { playground, common } },
  interpolation: { escapeValue: false }
})
type Props = React.ComponentProps<typeof ComposerToolbar>
const props = (overrides: Partial<Props> = {}): Props => ({
  onToggleOptions: vi.fn(),
  onOpenKnowledgePanel: vi.fn(),
  isProMode: false,
  isMobile: false,
  isConnectionReady: true,
  isSending: false,
  modelSelectButton: <button type="button">Choose model</button>,
  sendControl: <button type="button">Send</button>,
  attachmentButton: <button type="button">Attach</button>,
  toolsButton: <button type="button">More tools</button>,
  voiceChatButton: <button type="button">Voice chat</button>,
  temporaryChat: false,
  onToggleTemporaryChat: vi.fn(),
  privateChatLocked: false,
  isFireFoxPrivateMode: false,
  persistenceTooltip: "History on",
  hasDictation: true,
  speechAvailable: true,
  speechUsesServer: false,
  isListening: false,
  isServerDictating: false,
  voiceChatEnabled: false,
  speechTooltip: "Dictation",
  onDictationToggle: vi.fn(),
  selectedDocumentsCount: 0,
  uploadedFilesCount: 0,
  serverChatId: null,
  showServerPersistenceHint: false,
  onDismissServerPersistenceHint: vi.fn(),
  onFocusConnectionCard: vi.fn(),
  rolePlayActions: { onOpenRolePlaySetup: vi.fn() },
  contextItems: [],
  ...overrides
})
/** The Tools rows plus a Pro-only control, as the parent supplies the panel (the Pro presets used to be one). */
const TestPanel = ({ pro }: { pro: boolean }) => (
  <>
    <RowsPanel />
    {pro ? <button type="button">Pro-only control</button> : null}
  </>
)
const StoredToolbar = (value: Props) => {
  const { open, setExplicitOpen, loading, unavailable } =
    useCasualComposerDisclosure("playgroundComposerOptionsExpanded")
  return (
    <ComposerToolbar
      {...value}
      toolsPanel={value.toolsPanel ?? <TestPanel pro={value.isProMode} />}
      optionsExpanded={open}
      optionsLoading={loading}
      optionsUnavailable={unavailable}
      onToggleOptions={() => setExplicitOpen(!open)}
    />
  )
}
const mount = (value = props()) => {
  const node = (next: Props) => (
    <ConfigProvider theme={{ token: { motion: false } }}>
      <I18nextProvider i18n={translations}>
        <StoredToolbar {...next} />
      </I18nextProvider>
    </ConfigProvider>
  )
  const rendered = render(node(value))
  return {
    ...rendered,
    rerenderToolbar: (next: Props) => rendered.rerender(node(next))
  }
}
const customize = () => screen.getByTestId("composer-options-toggle")
const openCustomize = async () => {
  await waitFor(() => expect(customize()).toBeEnabled())
  fireEvent.click(customize())
  return screen.findByRole("region", { name: "Composer tools" })
}
beforeEach(() => {
  io.realAssistant = false
  localStorage.clear()
  io.assistant.mockClear()
  io.prompt.mockClear()
})
afterEach(() => vi.restoreAllMocks())

describe("Casual task-based customization", () => {
  it("returns focus to Tools if its focused controls become hidden", async () => {
    mount()
    const region = await openCustomize()
    const generationStyle = within(region).getByRole("button", {
      name: "Creative"
    })
    generationStyle.focus()
    fireEvent.click(customize())
    await waitFor(() => expect(customize()).toHaveFocus())
    expect(generationStyle).not.toBeVisible()
  })

  it("puts existing editors in the three task groups behind one disclosure", async () => {
    mount()
    const region = await openCustomize()
    expect(
      within(region).getByRole("button", { name: "Search & Context" })
    ).toBeVisible()
    expect(
      within(region).getByRole("button", { name: "Character & scene" })
    ).toBeVisible()
    expect(
      within(region).getByRole("button", { name: "Creative" })
    ).toBeVisible()
    expect(
      within(region).getByRole("button", { name: "Instructions" })
    ).toBeVisible()
  })

  it("keeps a focused common control mounted across mode changes", async () => {
    const value = props()
    const view = mount(value)
    const region = await openCustomize()
    const control = within(region).getByRole("button", { name: "Model tools: Off" })
    control.focus()
    view.rerenderToolbar({ ...value, isProMode: true })
    expect(control).toHaveFocus()
  })



  it("returns focus to visible Customize when another window hides its currently focused controls", async () => {
    mount()
    const region = await openCustomize()
    within(region).getByRole("button", { name: "Model tools: Off" }).focus()
    await act(async () => {
      await new Storage().set("playgroundComposerOptionsExpanded", false)
    })
    expect(customize()).toHaveAttribute("aria-expanded", "false")
    expect(customize()).toHaveFocus()
  })

  it("leaves another task focused when a watched preference closes Customize", async () => {
    render(
      <I18nextProvider i18n={translations}>
        <button>Other task</button>
        <StoredToolbar {...props()} />
      </I18nextProvider>
    )
    const region = await openCustomize()
    within(region).getByRole("button", { name: "Model tools: Off" }).focus()
    screen.getByRole("button", { name: "Other task" }).focus()
    await act(async () => {
      await new Storage().set("playgroundComposerOptionsExpanded", false)
    })
    expect(customize()).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByRole("button", { name: "Other task" })).toHaveFocus()
  })

  it("keeps customization usable for this visit after a failed preference read, without overwriting the unread preference", async () => {
    const original = storageOriginal.get
    spyOnStorageGet("sync").mockImplementation(function (key: string) {
      return key === "playgroundComposerOptionsExpanded"
        ? Promise.reject(new Error("read unavailable"))
        : original.call(this, key)
    })
    const writes = spyOnStorageSet("sync")
    mount()
    const region = await openCustomize()
    expect(region).toBeVisible()
    expect(
      screen.getByText(
        "Display preference unavailable. Tools still work for this visit."
      )
    ).toBeVisible()
    fireEvent.click(customize())
    expect(customize()).toHaveAttribute("aria-expanded", "false")
    expect(writes).not.toHaveBeenCalled()
  })

  it("preserves explicit session customization if saving the display preference fails", async () => {
    mount()
    await waitFor(() => expect(customize()).toBeEnabled())
    spyOnStorageSet("sync").mockRejectedValueOnce(
      new Error("write unavailable")
    )
    fireEvent.click(customize())
    expect(
      await screen.findByRole("region", { name: "Composer tools" })
    ).toBeVisible()
    expect(
      await screen.findByText(
        "Display preference unavailable. Tools still work for this visit."
      )
    ).toBeVisible()
    fireEvent.click(customize())
    expect(customize()).toHaveAttribute("aria-expanded", "false")
  })

  it("keeps a newer watched preference when the initial read resolves late", async () => {
    const original = storageOriginal.get
    let finish!: (value: boolean) => void
    let held = false
    spyOnStorageGet("sync").mockImplementation(function (key: string) {
      if (key === "playgroundComposerOptionsExpanded" && !held) {
        held = true
        return new Promise((resolve) => {
          finish = resolve
        })
      }
      return original.call(this, key)
    })
    mount()
    await act(async () => {
      await new Storage().set("playgroundComposerOptionsExpanded", false)
    })
    await waitFor(() => expect(customize()).toBeEnabled())
    await act(async () => {
      finish(true)
    })
    expect(customize()).toHaveAttribute("aria-expanded", "false")
  })

  it.each([
    { kind: "Tools", focus: "content" },
    { kind: "Tools", focus: "trigger" }
  ])(
    "closes the actual $kind popup from $focus before closing Customize",
    async ({ kind, focus }) => {
      const noop = () => undefined
      const t = (key: string, fallback?: string, options?: unknown) =>
        translations.t(key, { defaultValue: fallback, ...(options as object) })
      const Harness = () => {
        const [open, setOpen] = React.useState(false)
        const control = (
            <PlaygroundToolsPopover
              toolsPopoverOpen={open}
              onToolsPopoverChange={setOpen}
              isProMode={false}
              onOpenImageGenerate={noop}
              useOCR={false}
              onUseOCRChange={noop}
              hasWebSearch
              onNavigateWebSearchSettings={noop}
              advancedToolsExpanded={false}
              onAdvancedToolsExpandedChange={noop}
              allowExternalImages={false}
              onAllowExternalImagesChange={noop}
              showMoodBadge={false}
              onShowMoodBadgeChange={noop}
              showMoodConfidence={false}
              onShowMoodConfidenceChange={noop}
              onOpenRawRequest={noop}
              voiceChatAvailable={false}
              voiceChatEnabled={false}
              voiceChatState="idle"
              voiceChatStatusLabel="Idle"
              onVoiceChatToggle={noop}
              isSending={false}
              voiceChatSettingsFields={null}
              imageProviderControl={null}
              historyLength={0}
              onClearContext={noop}
              t={t}
            />
        )
        return (
          <MemoryRouter>
            <ConfigProvider theme={{ token: { motion: false } }}>
              <I18nextProvider i18n={translations}>
                <StoredToolbar
                  {...props({
                    nestedDisclosureOpen: open,
                    toolsButton: control
                  })}
                />
              </I18nextProvider>
            </ConfigProvider>
          </MemoryRouter>
        )
      }
      const user = userEvent.setup()
      render(<Harness />)
      await openCustomize()
      const trigger = screen.getByRole("button", { name: `More ${kind.toLowerCase()}` })
      trigger.focus()
      await user.keyboard("{Enter}")
      // The tray's own Compare control shares the glossary name, so look
      // inside the open popup.
      const child = (
        await screen.findAllByRole("button", { name: "Generate image" })
      ).find((element) => element.closest(".ant-popover"))!
      if (focus === "content") child.focus()
      else expect(trigger).toHaveFocus()
      await user.keyboard("{Escape}")
      await waitFor(() =>
        expect(child.closest(".ant-popover")).toHaveClass("ant-popover-hidden")
      )
      expect(customize()).toHaveAttribute("aria-expanded", "true")
      expect(trigger).toHaveFocus()
      await user.keyboard("{Escape}")
      expect(customize()).toHaveAttribute("aria-expanded", "false")
      expect(customize()).toHaveFocus()
    }
  )

  it("closes the Model tools menu with Escape before closing Customize", async () => {
    const Harness = () => {
      const [open, setOpen] = React.useState(false)
      return (
        <MemoryRouter>
          <ConfigProvider theme={{ token: { motion: false } }}>
            <I18nextProvider i18n={translations}>
              <StoredToolbar
                {...props({ toolsPanel: <RowsPanel modelTools={{
                  choice: "auto", onChoiceChange: () => undefined, toolCount: 2, loading: false, checked: true,
                  unavailableReason: null, characterChat: false, open, onOpenChange: setOpen, onConfigure: () => undefined
                }} /> })}
              />
            </I18nextProvider>
          </ConfigProvider>
        </MemoryRouter>
      )
    }
    const user = userEvent.setup()
    render(<Harness />)
    await openCustomize()
    await user.click(screen.getByTestId("mcp-tools-toggle"))
    const always = await screen.findByRole("button", { name: "Always" })
    always.focus()
    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("button", { name: "Always" })).toBeNull())
    expect(customize()).toHaveAttribute("aria-expanded", "true")
  })

  it.each([
    { label: "desktop", isMobile: false, optionsExpanded: true },
    { label: "collapsed desktop", isMobile: false, optionsExpanded: false },
    { label: "mobile", isMobile: true, optionsExpanded: true },
    { label: "collapsed mobile", isMobile: true, optionsExpanded: false }
  ])(
    "keeps primary controls and discloses secondary actions on $label",
    async (layout) => {
      mount(props(layout))
      await waitFor(() => expect(customize()).toBeEnabled())
      for (const name of ["Choose model", "Attach", "More tools", "Start dictation", "Send"])
        expect(screen.getByRole("button", { name })).toBeVisible()
      for (const name of [
        "MCP tools",
        "Choose character or persona",
        "Choose system prompt",
        "Research",
        "Chat modes",
        "Compare models",
        "Interactive response",
        "Voice chat"
      ])
        expect(
          screen.queryByRole("button", { name })
        ).not.toBeInTheDocument()
      const region = await openCustomize()
      const thisChat = within(region).getByRole("group", { name: "This chat" })
      expect(within(thisChat).getByRole("button", { name: "Model tools: Off" })).toBeVisible()
      expect(within(thisChat).getByRole("button", { name: "Character & scene" })).toBeVisible()
      expect(within(region).getByRole("group", { name: "Next message only" })).toBeVisible()
      expect(customize()).toHaveAttribute("aria-expanded", "true")
    }
  )

  it("uses the established explicit disclosure preference without mount or mode writes", async () => {
    const store = new Storage()
    await store.set("playgroundComposerOptionsExpanded", true)
    const writes = spyOnStorageSet("sync")
    const value = props()
    const rendered = mount(value)
    await screen.findByRole("region", { name: "Composer tools" })
    expect(writes).not.toHaveBeenCalled()
    rendered.rerenderToolbar({ ...value, isProMode: true })
    rendered.rerenderToolbar(value)
    expect(
      await screen.findByRole("region", { name: "Composer tools" })
    ).toBeVisible()
    expect(writes).not.toHaveBeenCalled()
    fireEvent.click(customize())
    await waitFor(() =>
      expect(customize()).toHaveAttribute("aria-expanded", "false")
    )
    rendered.unmount()
    mount(value)
    await waitFor(() => expect(customize()).toBeEnabled())
    expect(customize()).toHaveAttribute("aria-expanded", "false")
    expect(writes).toHaveBeenCalledExactlyOnceWith(
      "playgroundComposerOptionsExpanded",
      false
    )
  })

  it("waits for the saved disclosure read before accepting a conflicting toggle", async () => {
    const original = storageOriginal.get
    let finish!: (value: boolean) => void
    spyOnStorageGet("sync").mockImplementation(function (key: string) {
      if (key === "playgroundComposerOptionsExpanded")
        return new Promise((resolve) => {
          finish = resolve
        })
      return original.call(this, key)
    })
    const writes = spyOnStorageSet("sync")
    mount()
    expect(customize()).toBeDisabled()
    expect(customize()).toHaveAttribute("aria-busy", "true")
    fireEvent.click(customize())
    expect(writes).not.toHaveBeenCalled()
    await act(async () => {
      finish(true)
    })
    expect(
      await screen.findByRole("region", { name: "Composer tools" })
    ).toBeVisible()
    expect(customize()).toBeEnabled()
    expect(writes).not.toHaveBeenCalled()
  })

  it("active identity opens setup without clearing it while the customization controls stay closed", async () => {
    const clear = vi.fn(),
      setup = vi.fn()
    mount(
      props({
        rolePlayActions: { onOpenRolePlaySetup: setup },
        contextItems: [
          {
            id: "rolePlayIdentity",
            label: "Character",
            value: "Mira",
            tone: "neutral",
            onClick: clear
          },
          {
            id: "rolePlayCompatibility",
            label: "Character setup",
            value: "Excluded in this mode",
            tone: "warning"
          },
          {
            id: "rolePlayContext",
            label: "Context",
            value: "2 pinned",
            tone: "active"
          }
        ]
      })
    )
    const chip = screen.getByTitle("Character: Mira")
    fireEvent.click(chip)
    expect(setup).toHaveBeenCalledTimes(1)
    expect(clear).not.toHaveBeenCalled()
    expect(screen.getByText("Excluded in this mode")).toBeVisible()
    expect(screen.getByText("2 pinned")).toBeVisible()
    expect(
      screen.queryByRole("region", { name: "Composer tools" })
    ).not.toBeInTheDocument()
  })


  it.each([
    { isListening: true },
    { speechUsesServer: true, isServerDictating: true }
  ])("keeps active dictation stop outside customization: %j", async (state) => {
    const stop = vi.fn()
    mount(props({ ...state, onDictationToggle: stop }))
    const button = screen.getByRole("button", { name: "Stop dictation" })
    expect(button).toBeVisible()
    fireEvent.click(button)
    expect(stop).toHaveBeenCalledOnce()
    expect(
      screen.queryByRole("region", { name: "Composer tools" })
    ).not.toBeInTheDocument()
  })

  it("keeps active voice stop and send/queue controls outside customization", async () => {
    mount(
      props({
        voiceChatEnabled: true,
        isSending: true,
        voiceChatButton: <button>Stop voice chat</button>,
        sendControl: <button>Stop generation</button>
      })
    )
    expect(
      screen.getByRole("button", { name: "Stop voice chat" })
    ).toBeVisible()
    expect(
      screen.getByRole("button", { name: "Stop generation" })
    ).toBeVisible()
  })

  it("external send placement does not duplicate the send/stop action", async () => {
    mount(
      props({
        sendControlPlacement: "external",
        optionsExpanded: false,
        isMobile: true
      })
    )
    expect(screen.getByRole("button", { name: "Choose model" })).toBeVisible()
    expect(screen.getByRole("button", { name: "Attach" })).toBeVisible()
    expect(
      screen.queryByRole("button", { name: "Send" })
    ).not.toBeInTheDocument()
    expect(customize()).toBeVisible()
  })

  // The session cost moved to the token meter's tooltip beside the model picker.
  it("keeps Pro-only controls reachable through the shared disclosure", async () => {
    mount(props({ isProMode: true }))
    const region = await openCustomize()
    expect(
      within(region).getByRole("button", { name: "Pro-only control" })
    ).toBeVisible()
  })

  it("keyboard opens customization and Escape returns focus to its persistent visible trigger", async () => {
    const user = userEvent.setup()
    mount()
    await waitFor(() => expect(customize()).toBeEnabled())
    customize().focus()
    await user.keyboard("{Enter}")
    const region = await screen.findByRole("region", {
      name: "Composer tools"
    })
    within(region).getByRole("button", { name: "Model tools: Off" }).focus()
    await user.keyboard("{Escape}")
    await waitFor(() =>
      expect(customize()).toHaveAttribute("aria-expanded", "false")
    )
    expect(customize()).toHaveFocus()
  })

  it("does not dismiss the parent customization layer while an existing nested editor owns Escape", async () => {
    const value = props({ nestedDisclosureOpen: true })
    const rendered = mount(value)
    const region = await openCustomize()
    const input = within(region).getByRole("button", { name: "Model tools: Off" })
    input.focus()
    fireEvent.keyDown(input, { key: "Escape" })
    expect(customize()).toHaveAttribute("aria-expanded", "true")
    rendered.rerenderToolbar({ ...value, nestedDisclosureOpen: false })
    fireEvent.keyDown(input, { key: "Escape" })
    await waitFor(() =>
      expect(customize()).toHaveAttribute("aria-expanded", "false")
    )
    expect(customize()).toHaveFocus()
  })

  it("closing a disclosure restores focus before hiding the focused child", async () => {
    mount()
    const region = await openCustomize()
    within(region).getByRole("button", { name: "Model tools: Off" }).focus()
    fireEvent.click(customize())
    await waitFor(() =>
      expect(customize()).toHaveAttribute("aria-expanded", "false")
    )
    expect(customize()).toHaveFocus()
  })

  it("mode replacement cannot strand focus when a Pro-only control unmounts", async () => {
    const value = props({ isProMode: true })
    const rendered = mount(value)
    const region = await openCustomize()
    within(region).getByRole("button", { name: "Pro-only control" }).focus()
    rendered.rerenderToolbar({ ...value, isProMode: false })
    await waitFor(() => expect(customize()).toHaveFocus())
  })

  it("mode replacement leaves an unrelated focused control alone", async () => {
    const value = props({ isProMode: true })
    const node = (next: Props) => (
      <I18nextProvider i18n={translations}>
        <button>Other task</button>
        <StoredToolbar {...next} />
      </I18nextProvider>
    )
    const rendered = render(node(value))
    screen.getByRole("button", { name: "Other task" }).focus()
    rendered.rerender(node({ ...value, isProMode: false }))
    await waitFor(() => expect(customize()).toBeEnabled())
    expect(screen.getByRole("button", { name: "Other task" })).toHaveFocus()
  })

  it("presentation changes preserve the entered draft and selected settings", async () => {
    const value = props()
    const Harness = () => {
      const [message, setMessage] = React.useState("unsent character opening"),
        [pro, setPro] = React.useState(false)
      return (
        <I18nextProvider i18n={translations}>
          <input
            aria-label="Message"
            value={message}
            onChange={(event) => setMessage(event.target.value)}
          />
          <button onClick={() => setPro(!pro)}>Change UI mode</button>
          <StoredToolbar {...value} isProMode={pro} />
        </I18nextProvider>
      )
    }
    render(<Harness />)
    await openCustomize()
    fireEvent.click(customize())
    fireEvent.click(screen.getByRole("button", { name: "Change UI mode" }))
    fireEvent.click(screen.getByRole("button", { name: "Change UI mode" }))
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue(
      "unsent character opening"
    )
    expect(value.onToggleTemporaryChat).not.toHaveBeenCalled()
  })
})

it("waits for the shared Tools preference before accepting a Pro toggle", async () => {
  let release!: (value: boolean) => void
  const held = new Promise<boolean>((resolve) => {
    release = resolve
  })
  let initialRead = true
  const read = spyOnStorageGet("sync").mockImplementation(function (key) {
    if (key === "playgroundComposerOptionsExpanded" && initialRead) {
      initialRead = false
      return held
    }
    return storageOriginal.get.call(this, key)
  })
  const writes = spyOnStorageSet("sync")
  mount(
    props({ isProMode: true })
  )
  try {
    const toggle = customize()
    expect(toggle).toBeDisabled()
    expect(toggle).toHaveAttribute("aria-busy", "true")
    fireEvent.click(toggle)
    expect(writes).not.toHaveBeenCalled()
  } finally {
    release(false)
  }
  await waitFor(() => expect(customize()).toBeEnabled())
  expect(read).toHaveBeenCalledWith("playgroundComposerOptionsExpanded")
  fireEvent.click(customize())
  await waitFor(() =>
    expect(
      screen.getByRole("button", { name: "Pro-only control" })
    ).toBeVisible()
  )
  await waitFor(() =>
    expect(writes).toHaveBeenCalledWith(
      "playgroundComposerOptionsExpanded",
      true
    )
  )
})

it("keeps Pro Tools usable for this visit after an unread preference fails", async () => {
  spyOnStorageGet("sync").mockImplementation(function (key) {
    return key === "playgroundComposerOptionsExpanded"
      ? Promise.reject(new Error("Pro preference unavailable"))
      : storageOriginal.get.call(this, key)
  })
  const writes = spyOnStorageSet("sync")
  mount(
    props({ isProMode: true })
  )
  await screen.findByText(
    "Display preference unavailable. Tools still work for this visit."
  )
  expect(customize()).toBeEnabled()
  fireEvent.click(customize())
  await waitFor(() =>
    expect(
      screen.getByRole("button", { name: "Pro-only control" })
    ).toBeVisible()
  )
  expect(writes).not.toHaveBeenCalled()
})

it("keeps a newer watched Pro choice when the original preference read resolves late", async () => {
  let release!: (value: boolean) => void
  const held = new Promise<boolean>((resolve) => {
    release = resolve
  })
  let initialRead = true
  spyOnStorageGet("sync").mockImplementation(function (key) {
    if (key === "playgroundComposerOptionsExpanded" && initialRead) {
      initialRead = false
      return held
    }
    return storageOriginal.get.call(this, key)
  })
  mount(
    props({ isProMode: true })
  )
  try {
    await act(async () => {
      await new Storage().set("playgroundComposerOptionsExpanded", true)
    })
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Pro-only control" })
      ).toBeVisible()
    )
  } finally {
    release(false)
  }
  await act(async () => {
    await held
  })
  expect(customize()).toHaveAttribute("aria-expanded", "true")
  expect(
    screen.getByRole("button", { name: "Pro-only control" })
  ).toBeVisible()
})
it("retains Pro session controls when saving its display choice fails", async () => {
  mount(
    props({ isProMode: true })
  )
  await waitFor(() => expect(customize()).toBeEnabled())
  spyOnStorageSet("sync").mockRejectedValueOnce(
    new Error("Pro display write unavailable")
  )
  fireEvent.click(customize())
  await screen.findByText(
    "Display preference unavailable. Tools still work for this visit."
  )
  expect(
    screen.getByRole("button", { name: "Pro-only control" })
  ).toBeVisible()
  expect(customize()).toHaveAttribute("aria-expanded", "true")
})
