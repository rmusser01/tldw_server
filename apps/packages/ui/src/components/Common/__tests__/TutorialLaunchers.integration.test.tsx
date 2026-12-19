import React from "react"
import { ConfigProvider } from "antd"
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within
} from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { PageHelpModalHost } from "../PageHelpModalHost"
import { TutorialRunner } from "../TutorialRunner"
import { BuddyShellDock } from "../PersonaBuddy/BuddyShellDock"
import { resolveServicePromptScope } from "@/services/service-prompts"
import { QuickChatHelperButton } from "../QuickChatHelper/QuickChatHelperButton"
import NotesManagerOverlays from "@/components/Notes/NotesManagerOverlays"
import { useQuickChatStore } from "@/store/quick-chat"
import { useTutorialStore } from "@/store/tutorials"
import { useStoreMessageOption } from "@/store/option"
import { tldwClient } from "@/services/tldw/TldwApiClient"

// Real launchers, AntD Dialog lifecycle, source stores and Joyride. IO and jsdom
// geometry are declared doubles; H1/account boundary matrices live in focused tests.
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options?: string | { defaultValue?: string; count?: number }) => {
      if (typeof options === "string") return options
      if (key === "tutorials:steps") {
        return options?.count === 1 ? "1 step" : `${options?.count} steps`
      }
      return options?.defaultValue ?? key
    }
  })
}))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, initial: unknown) => [initial, vi.fn(), { isLoading: false }]
}))
vi.mock("@/hooks/useQuickChat", () => ({
  useQuickChat: () => ({
    messages: [],
    sendMessage: vi.fn(),
    cancelStream: vi.fn(),
    isStreaming: false,
    hasModel: false,
    activeModel: null,
    currentModel: null,
    modelOverride: null,
    setModelOverride: vi.fn()
  })
}))
vi.mock("@/hooks/useChatModelCatalog", () => ({
  EMPTY_CHAT_MODELS: [],
  useChatModelCatalog: () => ({
    data: [],
    isLoading: false,
    isError: false,
    refetch: vi.fn()
  })
}))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionPhase: () => "connected",
  useIsConnected: () => true
}))
vi.mock("@/components/Notes/KeywordPickerModal", () => ({
  default: () => null
}))
vi.mock("@/components/Notes/notes-manager-utils", () => ({
  toKeywordTestIdSegment: (value: string) => value
}))
const guideScope = {
  config: { serverUrl: "https://guide.example", authMode: "multi-user" as const },
  userId: "guide-user",
  scopeKey: "guide-test",
  clientPrincipalVerified: true
}

vi.mock("@/services/service-prompts", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/services/service-prompts")>(),
  resolveServicePromptScope: vi.fn(async () => guideScope)
}))

// Warm demand-loaded modules before the first interaction deadline.
beforeAll(async () => {
  await Promise.all([
    import("../PageHelpModal"),
    import("../guide-answer"),
    import("../QuickChatHelper/QuickChatHelperModal")
  ])
}, 60000)
beforeEach(() => {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible")
  useStoreMessageOption.getState().startNewChatDraft()
  useTutorialStore.getState().resetProgress()
  useQuickChatStore.getState().setIsOpen(false)
  useQuickChatStore.getState().setAssistantMode("browse_guides")
})
afterEach(() => {
  useTutorialStore.getState().resetProgress()
  useQuickChatStore.getState().setIsOpen(false)
  vi.restoreAllMocks()
})
// Capture the actual rendered React handler for delayed-event lifetime controls.
const retainedClick = (button: HTMLElement) => {
  const key = Object.keys(button).find((name) =>
    name.startsWith("__reactProps$")
  )
  if (!key) throw new Error("Rendered React button props are unavailable")
  return (button as unknown as Record<string, { onClick: () => void }>)[key]
    .onClick
}

// The lazy modal can mount before its content becomes visible.
const waitForLauncher = (text: string) =>
  waitFor(() => {
    const dialog = within(screen.getByRole("dialog"))
    expect(dialog.getByText(text, { exact: true })).toBeVisible()
    return dialog
  }, { timeout: 10000 })

describe.each(["Quick Chat", "Page Help"])("%s workspace tutorial lookup", (launcher) => {
  const workspaceSearch = "?mode=workspace&workspace=workspace-1"
  it.each([
    [workspaceSearch, "Chat Workspace Basics", "Chat Basics"],
    ["", "Chat Basics", "Chat Workspace Basics"],
    ["?mode=agent&workspace=workspace-1", "Chat Basics", "Chat Workspace Basics"]
  ])("offers the scoped chat tutorial on /chat%s", async (search, shown, hidden) => {
    const quickChat = launcher === "Quick Chat"
    render(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <MemoryRouter initialEntries={[`/chat${search}`]}>
          {quickChat ? <QuickChatHelperButton variant="inline" /> : (
            <>
              <button onClick={() => useTutorialStore.getState().openHelpModal()}>
                Help opener
              </button>
              <PageHelpModalHost />
            </>
          )}
        </MemoryRouter>
      </ConfigProvider>
    )
    const opener = quickChat
      ? screen.getByTestId("quick-chat-helper-open-button")
      : screen.getByRole("button", { name: "Help opener" })
    opener.focus()
    fireEvent.click(opener)
    const dialog = await waitForLauncher(shown)
    expect(dialog.queryByText(hidden, { exact: true })).not.toBeInTheDocument()

    if (search === workspaceSearch) {
      const start = dialog.getByRole("button", { name: "Start" })
      start.focus()
      fireEvent.click(start)
      const intent = useTutorialStore.getState().activeRun?.focusReturn
      expect(useTutorialStore.getState().activeTutorialId).toBe("chat-workspace-basics")
      expect(intent?.target).toBe(opener)
      expect(JSON.parse(intent!.route).slice(1)).toEqual(["/chat", workspaceSearch, ""])
    }
  })
})

async function askForKnowledge(
  model = "openai:gpt-4o",
  question = "Where do I check citations?"
) {
  useStoreMessageOption.setState({
    selectedModel: model,
    selectedModelStorageHandled: true
  })
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
    new DOMRect(12, 25, 130, 28)
  )
  render(
    <MemoryRouter initialEntries={["/?note=private-key"]}>
      <div>
        <button data-testid="workspace-hub-link-knowledge">
          Confidential document title
        </button>
      </div>
      <button hidden data-testid="home-primary-new-chat">
        hidden
      </button>
      <PageHelpModalHost />
      <TutorialRunner />
    </MemoryRouter>
  )
  act(() => useTutorialStore.getState().openHelpModal())
  fireEvent.click(await screen.findByRole("button", { name: "Ask about this page" }))
  const field = await screen.findByRole("textbox", { name: "Question for the guide" })
  fireEvent.change(field, { target: { value: question } })
  fireEvent.click(screen.getByRole("button", { name: "Ask guide" }))
}

const answer = (target: string | null, message = "Try Knowledge.") =>
  new Response(
    JSON.stringify({
      choices: [
        {
          message: {
            content: JSON.stringify({
              target,
              message,
              expression: "happy"
            })
          }
        }
      ]
    })
  )

it("lets the model point once using only visible authored context without consuming the tour", async () => {
  const request = vi
    .spyOn(tldwClient, "createChatCompletion")
    .mockResolvedValue(answer("t1"))
  await askForKnowledge()
  expect(await screen.findByText("Try Knowledge.")).toBeVisible()
  const body = request.mock.calls[0][0]
  expect(body).toMatchObject({ save_to_db: false, stream: false })
  expect(body).not.toHaveProperty("extra_body")
  expect(body).not.toHaveProperty("tools")
  expect(body).not.toHaveProperty("tool_choice")
  const prompt = JSON.stringify(body.messages)
  expect(prompt).toContain("Knowledge Base")
  expect(prompt).not.toMatch(/Confidential|private-key|data-testid|Chat with AI/)
  expect(await screen.findByTestId("tutorial-guide")).toBeInTheDocument()
  fireEvent.click(document.querySelector('[data-action="primary"]')!)
  await waitFor(() => expect(useTutorialStore.getState().activeRun).toBeNull())
  expect(useTutorialStore.getState().completedTutorials).toEqual([])
  expect(localStorage.getItem("tldw-tutorials")).not.toContain("Try Knowledge")
})

it.each(["google", "cohere"])(
  "sends a tool-free, request-scoped question through %s",
  async (provider) => {
    const request = vi.spyOn(tldwClient, "createChatCompletion").mockResolvedValue(answer(null))
    await askForKnowledge(provider + ":model")
    expect(await screen.findByText("Try Knowledge.")).toBeVisible()
    const [body, options] = request.mock.calls[0]
    expect(body.api_provider).toBe(provider)
    expect(body).not.toHaveProperty("tools")
    expect(body).not.toHaveProperty("tool_choice")
    expect(resolveServicePromptScope).toHaveBeenLastCalledWith({ signal: options?.signal })
    expect(options?.requestScope).toBe(guideScope)
  }
)

it("passes a slash-leading guide question as text", async () => {
  const request = vi.spyOn(tldwClient, "createChatCompletion").mockResolvedValue(answer(null))
  await askForKnowledge("openai:gpt-4o", "/example about citations")
  expect(await screen.findByText("Try Knowledge.")).toBeVisible()
  expect(request.mock.calls[0][0].messages.at(-1)?.content).toBe(
    "Question: /example about citations"
  )
})

it("returns focus to the avatar controls after dismissing Page Help", async () => {
  function Fixture() {
    const [open, setOpen] = React.useState(false)
    return (
      <>
        <BuddyShellDock
          buddySummary={{
            has_buddy: true,
            persona_name: "Research Buddy",
            role_summary: null,
            visual: null
          }}
          dockRef={React.useRef<HTMLDivElement>(null)}
          isOpen={open}
          position={{ x: 20, y: 100 }}
          onOpenControls={() => setOpen(true)}
          onCloseControls={() => setOpen(false)}
          onBuddyPointerDown={() => {}}
          onBuddyKeyDown={() => {}}
        />
        <PageHelpModalHost />
      </>
    )
  }

  render(<MemoryRouter initialEntries={["/chat"]}><Fixture /></MemoryRouter>)
  const controls = screen.getByRole("button", { name: "Open avatar controls" })
  controls.focus()
  fireEvent.click(controls)
  const launcher = screen.getByRole("button", { name: "Help with this page" })
  launcher.focus()
  fireEvent.click(launcher)
  const dialog = await screen.findByRole("dialog", { name: "Page Help" })
  expect(launcher).not.toBeInTheDocument()
  fireEvent.keyDown(dialog, { key: "Escape" })
  await waitFor(() => expect(controls).toHaveFocus())
})

it("constrains llama.cpp to offered labels without unsupported tool parameters", async () => {
  const request = vi
    .spyOn(tldwClient, "createChatCompletion")
    .mockResolvedValue(answer("Knowledge Base"))
  await askForKnowledge("llama.cpp:qwen2.5-0.5b-instruct")
  await waitFor(() => expect(request).toHaveBeenCalledOnce())
  const body = request.mock.calls[0][0]
  expect(body).toMatchObject({ api_provider: "llama.cpp", save_to_db: false })
  expect(body).not.toHaveProperty("tool_choice")
  expect(body).not.toHaveProperty("tools")
  expect(body.extra_body?.grammar).toContain("Knowledge Base")
  expect(body.extra_body?.chat_template_kwargs).toEqual({ enable_thinking: false })
  expect(JSON.stringify(body)).not.toMatch(
    /Confidential|private-key|data-testid|Chat with AI/
  )
  expect(await screen.findByText("Try Knowledge.")).toBeVisible()
  expect(useTutorialStore.getState().activeRun?.point?.element).toBe(
    screen.getByTestId("workspace-hub-link-knowledge")
  )
  fireEvent.click(document.querySelector('[data-action="primary"]')!)
  await waitFor(() => expect(useTutorialStore.getState().activeRun).toBeNull())
})

it("disambiguates duplicate translated titles and quotes them as grammar literals", async () => {
  const { askGuide } = await import("../guide-answer")
  const title = 'Open "My files"'
  const request = vi
    .spyOn(tldwClient, "createChatCompletion")
    .mockResolvedValue(answer("t2 " + title))
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
    new DOMRect(10, 20, 130, 28)
  )
  render(
    <>
      <button data-testid="home-primary-new-chat" />
      <button data-testid="workspace-hub-link-knowledge" />
    </>
  )
  const { point } = await askGuide({
    model: "llama.cpp:local",
    pathname: "/",
    completedTutorialIds: [],
    translate: () => title,
    question: "Find my documents",
    signal: new AbortController().signal
  })
  const grammar = request.mock.calls[0][0].extra_body?.grammar
  expect(grammar).toContain(JSON.stringify(JSON.stringify("t2 " + title)))
  expect(grammar).not.toContain("Find my documents")
  expect(point?.element).toBe(screen.getByTestId("workspace-hub-link-knowledge"))
})

it("rejects a selector returned in place of an offered ID", async () => {
  vi.spyOn(tldwClient, "createChatCompletion").mockResolvedValue(answer("body"))
  await askForKnowledge()
  expect(await screen.findByRole("alert")).toBeVisible()
  expect(useTutorialStore.getState().activeRun).toBeNull()
  expect(screen.getByRole("textbox")).toHaveValue("Where do I check citations?")
})

it("leaves a text-only answer in Help when no target is appropriate", async () => {
  vi.spyOn(tldwClient, "createChatCompletion").mockResolvedValue(answer(null))
  await askForKnowledge()
  expect(await screen.findByText("Try Knowledge.")).toBeVisible()
  expect(screen.getByRole("dialog")).toBeVisible()
  expect(useTutorialStore.getState().activeRun).toBeNull()
})

it("cancels once, keeps the draft editable and only retries on explicit submit", async () => {
  let resolve!: (value: Response) => void
  const request = vi
    .spyOn(tldwClient, "createChatCompletion")
    .mockImplementationOnce(
      () =>
        new Promise((done) => {
          resolve = done
        })
    )
    .mockResolvedValue(answer("t1"))
  await askForKnowledge()
  await waitFor(() => expect(request).toHaveBeenCalledOnce())
  // Chrome runs the default activation after React can switch the button
  // back to submit. jsdom alone does not reproduce that event timing.
  const cancel = screen.getByRole("button", { name: "Cancel question" })
  const click = new MouseEvent("click", { bubbles: true, cancelable: true })
  fireEvent(cancel, click)
  expect(click.defaultPrevented).toBe(true)
  expect(request.mock.calls[0][1]?.signal?.aborted).toBe(true)
  await act(async () => resolve(answer("t1")))
  expect(request).toHaveBeenCalledOnce()
  expect(screen.getByRole("textbox")).not.toHaveAttribute("readonly")
  expect(screen.getByRole("textbox")).toHaveValue("Where do I check citations?")
  expect(useTutorialStore.getState().activeRun).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Ask guide" }))
  expect(await screen.findByText("Try Knowledge.")).toBeVisible()
  expect(request).toHaveBeenCalledTimes(2)
})

it("identifies the Knowledge text field without disclosing its contents", async () => {
  const { askGuide } = await import("../guide-answer")
  const request = vi
    .spyOn(tldwClient, "createChatCompletion")
    .mockResolvedValue(answer("Ask a Question"))
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
    new DOMRect(10, 20, 130, 28)
  )
  render(<input id="knowledge-search-input" defaultValue="Private draft" />)
  const { point } = await askGuide({
    model: "llama.cpp:local",
    pathname: "/knowledge",
    completedTutorialIds: [],
    translate: (_key, fallback) => fallback,
    question: "How can I query my sources?",
    signal: new AbortController().signal
  })
  const prompt = JSON.stringify(request.mock.calls[0][0].messages)
  expect(prompt).toMatch(/text field/i)
  expect(prompt).not.toMatch(/Private draft|knowledge-search-input/)
  expect(point?.element).toBe(screen.getByRole("textbox"))
})

it("removes a pending guide question on an account change", async () => {
  let resolve!: (value: Response) => void
  const request = vi.spyOn(tldwClient, "createChatCompletion").mockImplementation(
    () =>
      new Promise((done) => {
        resolve = done
      })
  )
  await askForKnowledge()
  await waitFor(() => expect(request).toHaveBeenCalledOnce())
  act(() => {
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
  })
  await act(async () => resolve(answer("t1")))
  expect(request.mock.calls[0][1]?.signal?.aborted).toBe(true)
  expect(screen.getByRole("textbox")).toHaveValue("")
  expect(useTutorialStore.getState().activeRun).toBeNull()
})

it("retiring Help aborts the request and late replies cannot start a run", async () => {
  let resolve!: (value: Response) => void
  const request = vi.spyOn(tldwClient, "createChatCompletion").mockImplementation(
    () =>
      new Promise((done) => {
        resolve = done
      })
  )
  await askForKnowledge()
  await waitFor(() => expect(request).toHaveBeenCalledOnce())
  fireEvent.click(screen.getByRole("button", { name: "Close" }))
  expect(request.mock.calls[0][1]?.signal?.aborted).toBe(true)
  await act(async () => resolve(answer("t1")))
  expect(useTutorialStore.getState().activeRun).toBeNull()
})

it("refuses to point at a replacement element after the question was sent", async () => {
  let resolve!: (value: Response) => void
  const request = vi.spyOn(tldwClient, "createChatCompletion").mockImplementation(
    () =>
      new Promise((done) => {
        resolve = done
      })
  )
  await askForKnowledge()
  await waitFor(() => expect(request).toHaveBeenCalledOnce())
  const target = screen.getByTestId("workspace-hub-link-knowledge")
  target.replaceWith(target.cloneNode(true))
  await act(async () => resolve(answer("t1")))
  expect(await screen.findByRole("alert")).toBeVisible()
  expect(useTutorialStore.getState().activeRun).toBeNull()
})

it("remembers the avatar choice across Help sessions and progress resets", async () => {
  render(<MemoryRouter initialEntries={["/chat"]}><PageHelpModalHost /></MemoryRouter>)
  act(() => useTutorialStore.getState().openHelpModal())
  const toggle = await screen.findByRole("checkbox", { name: "Guide tours with an avatar" })
  expect(toggle).toBeChecked()
  fireEvent.click(toggle)
  expect(JSON.parse(localStorage.getItem("tldw-tutorials")!).state.guideEnabled).toBe(false)
  act(() => {
    useTutorialStore.getState().resetProgress()
    useTutorialStore.getState().openHelpModal()
  })
  expect(await screen.findByRole("checkbox", { name: "Guide tours with an avatar" })).not.toBeChecked()
  fireEvent.click(screen.getByRole("checkbox", { name: "Guide tours with an avatar" }))
})

it.each(["Close", "reopen", "unmount"])(
  "retained actual Help Start refuses %s",
  async (boundary) => {
    const mounted = render(
      <MemoryRouter initialEntries={["/chat"]}>
        <button onClick={() => useTutorialStore.getState().openHelpModal()}>
          Help opener
        </button>
        <PageHelpModalHost />
      </MemoryRouter>
    )
    const opener = screen.getByRole("button", { name: "Help opener" })
    opener.focus()
    fireEvent.click(opener)
    const help = await screen.findByRole("dialog", { name: "Page Help" })
    const originalStart = retainedClick(
      within(help).getByRole("button", { name: "Start" })
    )
    if (boundary === "unmount") mounted.unmount()
    else {
      fireEvent.click(
        within(help).getByRole("button", { name: "Close" })
      )
      if (boundary === "reopen") {
        opener.focus()
        fireEvent.click(opener)
        await screen.findByRole("dialog", { name: "Page Help" })
      }
    }
    const helpOpen = useTutorialStore.getState().isHelpModalOpen
    act(originalStart)
    expect(useTutorialStore.getState().activeRun).toBeNull()
    expect(useTutorialStore.getState().isHelpModalOpen).toBe(helpOpen)
  }
)

it.each([false, true])(
  "retained Notes Restart refuses a closed dialog (reopen=%s)",
  async (reopen) => {
    const kw = {
      keywordSuggestionOptions: [],
      keywordSuggestionSelection: [],
      availableKeywords: [],
      sortedKeywordPickerOptions: [],
      recentKeywordPickerOptions: [],
      keywordPickerSelection: [],
      keywordManagerVisibleItems: [],
      keywordMergeTargetOptions: [],
      keywordNoteCountByKey: {},
      keywordPickerQuery: "",
      keywordManagerQuery: "",
      keywordPickerSortMode: "alphabetical",
      keywordRenameDraft: null,
      keywordMergeDraft: null
    }
    const imp = {
      pendingImportFiles: [],
      importModalOpen: false,
      importSubmitting: false,
      importDuplicateStrategy: "skip"
    }
    function Fixture() {
      const [open, setOpen] = React.useState(false)
      const props = {
        kw,
        imp,
        isOnline: true,
        shortcutHelpOpen: open,
        setShortcutHelpOpen: setOpen,
        t: (_key: string, options: { defaultValue: string }) =>
          options.defaultValue
      } as unknown as React.ComponentProps<typeof NotesManagerOverlays>
      return (
        <>
          <button onClick={() => setOpen(true)}>Open Notes help</button>
          <NotesManagerOverlays {...props} />
        </>
      )
    }
    render(
      <MemoryRouter initialEntries={["/notes"]}>
        <Fixture />
      </MemoryRouter>
    )
    fireEvent.click(screen.getByRole("button", { name: "Open Notes help" }))
    const originalStart = retainedClick(
      await screen.findByTestId("notes-restart-tutorial")
    )
    const dialog = screen.getByRole("dialog", { name: "Keyboard shortcuts" })
    fireEvent.click(
      within(dialog).getByRole("button", { name: "Close" })
    )
    if (reopen)
      fireEvent.click(screen.getByRole("button", { name: "Open Notes help" }))
    act(originalStart)
    expect(useTutorialStore.getState().activeRun).toBeNull()
  }
)

const geometry = (target: HTMLElement) =>
  vi
    .spyOn(target, "getBoundingClientRect")
    .mockReturnValue(new DOMRect(10, 10, 120, 44))

describe.each(["Quick Chat", "Page Help"])("%s Home tour", (launcher) => {
  it.each([true, false])("matches the running tour count with Workspace Hub visible=%s", async (visible) => {
    render(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <MemoryRouter initialEntries={["/"]}>
          <button data-testid="home-primary-new-chat">New Chat</button>
          <div hidden={!visible}>
            <a href="/knowledge" data-testid="workspace-hub-link-knowledge">Knowledge</a>
            <a href="/media-multi" data-testid="workspace-hub-link-media-multi">Media Analysis</a>
          </div>
          {launcher === "Quick Chat" ? <QuickChatHelperButton variant="inline" /> : <PageHelpModalHost />}
          <TutorialRunner />
        </MemoryRouter>
      </ConfigProvider>
    )
    geometry(screen.getByTestId("home-primary-new-chat"))
    geometry(screen.getByTestId("workspace-hub-link-knowledge"))
    geometry(screen.getByTestId("workspace-hub-link-media-multi"))
    if (launcher === "Quick Chat") {
      fireEvent.click(screen.getByTestId("quick-chat-helper-open-button"))
    } else {
      act(() => useTutorialStore.getState().openHelpModal())
    }
    const dialog = await waitForLauncher(visible ? "3 steps" : "1 step")
    fireEvent.click(dialog.getByRole("button", { name: "Start" }))
    const tour = await screen.findByRole("alertdialog", { name: "Chat with AI" })
    expect(tour).toHaveTextContent(visible ? /1 of 3/ : /Finish/)
  })
})

const exitTour = async (opener: HTMLElement) => {
  const skip = screen.getByRole("button", { name: "Skip tour" })
  skip.focus()
  fireEvent.click(skip)
  await waitFor(() =>
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument()
  )
  await waitFor(() => expect(opener).toHaveFocus())
}

it("warm actual Quick Helper transfers its original opener through removal and real Joyride Skip", async () => {
  render(
    <MemoryRouter initialEntries={["/chat"]}>
      <QuickChatHelperButton variant="inline" />
      <button data-testid="model-selector">Model target</button>
      <textarea
        aria-label="Exact Quick launch draft"
        defaultValue={"Quick exact draft.  \nSecond line."}
      />
      <TutorialRunner />
    </MemoryRouter>
  )
  geometry(screen.getByRole("button", { name: "Model target" }))
  const opener = screen.getByTestId("quick-chat-helper-open-button")
  opener.focus()
  fireEvent.click(opener)
  const warm = await screen.findByRole("dialog", {}, { timeout: 10000 })
  fireEvent.click(
    within(warm).getByRole("button", { name: "Close" })
  )
  await waitFor(() =>
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
  )
  opener.focus()
  fireEvent.click(opener)
  const start = await screen.findByTestId(
    "quick-chat-guides-tutorial-action-playground-basics"
  )
  start.focus()
  fireEvent.click(start)
  expect(useTutorialStore.getState().activeRun?.focusReturn?.target).toBe(
    opener
  )
  const tour = await screen.findByRole("alertdialog", {
    name: "Choose a Model"
  })
  expect(
    screen.queryByTestId("quick-chat-guides-tutorials-section")
  ).not.toBeInTheDocument()
  await waitFor(() =>
    expect(tour).toContainElement(document.activeElement as HTMLElement)
  )
  await exitTour(opener)
  expect(
    screen.getByRole("textbox", { name: "Exact Quick launch draft" })
  ).toHaveValue("Quick exact draft.  \nSecond line.")
})

it("actual Notes dialog close completion preserves tour focus and returns to its original opener", async () => {
  const kw = {
    keywordSuggestionOptions: [],
    keywordSuggestionSelection: [],
    availableKeywords: [],
    sortedKeywordPickerOptions: [],
    recentKeywordPickerOptions: [],
    keywordPickerSelection: [],
    keywordManagerVisibleItems: [],
    keywordMergeTargetOptions: [],
    keywordNoteCountByKey: {},
    keywordPickerQuery: "",
    keywordManagerQuery: "",
    keywordPickerSortMode: "alphabetical",
    keywordRenameDraft: null,
    keywordMergeDraft: null
  }
  const imp = {
    pendingImportFiles: [],
    importModalOpen: false,
    importSubmitting: false,
    importDuplicateStrategy: "skip"
  }
  const t = (_key: string, options: { defaultValue: string }) =>
    options.defaultValue
  function Fixture() {
    const [open, setOpen] = React.useState(false)
    const props = {
      kw,
      imp,
      isOnline: true,
      shortcutHelpOpen: open,
      setShortcutHelpOpen: setOpen,
      t
    } as unknown as React.ComponentProps<typeof NotesManagerOverlays>
    return (
      <>
        <button onClick={() => setOpen(true)}>Notes help opener</button>
        <button data-testid="notes-new-note-button">New note</button>
        <div data-testid="notes-title-row">Title</div>
        <button data-testid="notes-save-button">Save</button>
        <textarea
          aria-label="Exact Notes launch draft"
          defaultValue="Exact Notes draft.  "
        />
        <NotesManagerOverlays {...props} />
        <TutorialRunner />
      </>
    )
  }
  // Motion disabled supplies actual Dialog close completion deterministically in jsdom.
  render(
    <ConfigProvider theme={{ token: { motion: false } }}>
      <MemoryRouter initialEntries={["/notes"]}>
        <Fixture />
      </MemoryRouter>
    </ConfigProvider>
  )
  for (const target of ["notes-new-note-button", "notes-title-row", "notes-save-button"]) {
    geometry(screen.getByTestId(target))
  }
  const opener = screen.getByRole("button", { name: "Notes help opener" })
  opener.focus()
  fireEvent.click(opener)
  const start = await screen.findByTestId("notes-restart-tutorial")
  start.focus()
  fireEvent.click(start)
  expect(useTutorialStore.getState().activeRun?.focusReturn?.target).toBe(
    opener
  )
  const tour = await screen.findByRole("alertdialog", { name: "Create a note" })
  await waitFor(() =>
    expect(
      screen.queryByTestId("notes-shortcuts-modal")
    ).not.toBeInTheDocument()
  )
  await waitFor(() =>
    expect(tour).toContainElement(document.activeElement as HTMLElement)
  )
  await exitTour(opener)
  expect(
    screen.getByRole("textbox", { name: "Exact Notes launch draft" })
  ).toHaveValue("Exact Notes draft.  ")
})

it.each(["new-chat-button", "chat-sidebar-new-chat"])(
  "points Start Fresh at the visible %s instead of the draft",
  async (testId) => {
    const { askGuide } = await import("../guide-answer")
    const request = vi.spyOn(tldwClient, "createChatCompletion").mockResolvedValue(
      answer("Start Fresh", "Choose New chat.")
    )
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
      new DOMRect(10, 10, 120, 40)
    )
    render(
      <>
        {testId === "chat-sidebar-new-chat" && (
          <button disabled data-testid="new-chat-button" />
        )}
        <button data-testid={testId}>New saved chat</button>
        <textarea data-testid="chat-input" />
        <MemoryRouter initialEntries={["/chat"]}>
          <TutorialRunner />
        </MemoryRouter>
      </>
    )
    const { point, tutorialId } = await askGuide({
      model: "llama.cpp:local",
      pathname: "/chat",
      completedTutorialIds: [],
      translate: (_key, fallback) => fallback,
      question: "Where can I start a new chat?",
      signal: new AbortController().signal
    })
    const instructions = request.mock.calls[0][0].messages[0].content
    expect(instructions).toMatch(/Start Fresh: .*new chat/i)
    expect(instructions).not.toMatch(/Start Fresh: .*?(sidebar|shortcut)/i)
    expect(point?.element).toBe(screen.getByTestId(testId))
    act(() => useTutorialStore.getState().startTutorial(tutorialId!, undefined, point))
    expect(await screen.findByText("Choose New chat.")).toBeVisible()
    fireEvent.click(document.querySelector('[data-action="primary"]')!)
    await waitFor(() => expect(useTutorialStore.getState().activeRun).toBeNull())
  }
)

it("omits absent, hidden and disabled Chat controls from guide choices", async () => {
  const { askGuide } = await import("../guide-answer")
  const request = vi.spyOn(tldwClient, "createChatCompletion").mockResolvedValue(answer(null))
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
    new DOMRect(10, 10, 120, 40)
  )
  render(
    <>
      <button hidden data-testid="new-chat-button" />
      <button disabled data-testid="composer-options-toggle" />
      <textarea data-testid="chat-input" />
    </>
  )
  await askGuide({
    model: "llama.cpp:local",
    pathname: "/chat",
    completedTutorialIds: [],
    translate: (_key, fallback) => fallback,
    question: "What can I do here?",
    signal: new AbortController().signal
  })
  const grammar = request.mock.calls[0][0].extra_body?.grammar
  expect(grammar).toContain("Start a Conversation")
  expect(grammar).not.toMatch(/Choose a Model|Customize Responses|Start Fresh/)
})
