// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import {
  MemoryRouter,
  HashRouter,
  useLocation,
  useNavigate,
} from "react-router-dom"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { encodeSidepanelChatWebUiHandoff, SIDEPANEL_CHAT_WEBUI_HANDOFF_SOURCE, SIDEPANEL_CHAT_WEBUI_HANDOFF_MAX_AGE_MS } from "@/services/tldw/sidepanel-chat-webui-handoff"
import { useSimpleForm } from "@/hooks/useSimpleForm"
import { useStoreMessageOption } from "@/store/option"
import { useStoreChatModelSettings } from "@/store/model"
import { useActorStore } from "@/store/actor"
import { createDefaultActorSettings } from "@/types/actor"
import type { HistorySelectionController } from "@/hooks/chat/useHistorySelection"
import type { ActorSettingsTarget } from "@/utils/actor-settings-target"
import { SidepanelImportedContextBanner } from "../SidepanelImportedContextBanner"
import { usePlaygroundQueueManagement } from "../hooks/usePlaygroundQueueManagement"
import { usePlaygroundSubmit } from "../hooks/usePlaygroundSubmit"
import { useSidepanelChatHandoffImport } from "../hooks/useSidepanelChatHandoffImport"
import { buildQueuedRequest, type QueuedRequest } from "@/utils/chat-request-queue"
import type {
  SidepanelChatHandoffPackage,
  SidepanelChatHandoffPageContext,
} from "@/services/sidepanel-chat-handoff"

const serviceMocks = vi.hoisted(() => ({
  readSidepanelChatHandoff: vi.fn(),
  consumeSidepanelChatHandoff: vi.fn(),
  buildSidepanelHandoffMessageForModel: vi.fn(
    (visibleDraft: string, context?: SidepanelChatHandoffPageContext) =>
      context
        ? `MODEL MESSAGE\nTitle: ${context.title ?? ""}\nUser draft: ${visibleDraft}`
        : visibleDraft,
  ),
}))

const storageMocks = vi.hoisted(() => ({ get: vi.fn(), remove: vi.fn() }))
vi.mock("@/utils/safe-storage", async original => ({
  ...await original<typeof import("@/utils/safe-storage")>(),
  createSafeStorage: () => storageMocks
}))
vi.mock("@/services/sidepanel-chat-handoff", () => serviceMocks)
// Model selector parsing is real; the catalog/client I/O is outside this fixture.
vi.mock("@/services/tldw", () => ({ tldwModels: {}, tldwClient: {} }))

vi.mock("~/services/tldw-server", () => ({
  defaultEmbeddingModelForRag: vi.fn(async () => "embedding-model"),
}))

vi.mock("@/services/search", () => ({
  getIsSimpleInternetSearch: vi.fn(async () => false),
}))

vi.mock("@/utils/rag-format", () => ({
  formatPinnedResults: vi.fn(() => ""),
}))

vi.mock("@/utils/chat-model-availability", () => ({
  buildAvailableChatModelIds: vi.fn(() => new Set(["openai:gpt-4o-mini"])),
  findUnavailableChatModel: vi.fn(() => null),
  normalizeChatModelId: vi.fn((model: string | null | undefined) => model ?? ""),
}))

vi.mock("@/utils/image-generation-chat", () => ({
  IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE: "image-generation-assistant",
  IMAGE_GENERATION_USER_MESSAGE_TYPE: "image-generation-user",
}))

vi.mock("../usage-metrics", () => ({
  projectTokenBudget: vi.fn(() => ({
    isOverLimit: false,
    isNearLimit: false,
  })),
}))

vi.mock("@/hooks/chat/chat-action-utils", async importOriginal => ({
  isChatSubmitSuccess: vi.fn((result: { status?: string }) =>
    result?.status === "submitted",
  ),
  normalizeChatSubmitResult: vi.fn((result) => result ?? { status: "submitted" }),
  shouldRestoreDraftAfterSubmit: (
    await importOriginal<typeof import("@/hooks/chat/chat-action-utils")>()
  ).shouldRestoreDraftAfterSubmit,
  throwIfChatSubmitUnsuccessful: vi.fn(),
}))

vi.mock("lucide-react", async importOriginal => {
  const Icon = (props: React.SVGProps<SVGSVGElement>) => <svg {...props} />
  return { ...await importOriginal<typeof import("lucide-react")>(), X: Icon }
})


const sceneIO = vi.hoisted(() => ({ read: vi.fn() }))
vi.mock("@/services/actor-settings", async original => ({
  ...await original<typeof import("@/services/actor-settings")>(),
  getActorSceneForChat: (...args: unknown[]) => sceneIO.read(...args)
}))
let accountAbort: AbortController
let historySelection: HistorySelectionController

const importedPageContext: SidepanelChatHandoffPageContext = {
  title: "Imported article",
  url: "https://example.test/article",
  snippets: [
    {
      kind: "visible-context",
      label: "Current page",
      text: "Important imported page context.",
    },
  ],
}

const buildPackage = (
  overrides: Partial<SidepanelChatHandoffPackage> = {},
): SidepanelChatHandoffPackage => ({
  id: "handoff-1",
  source: "sidepanel-chat",
  createdAt: "2026-05-29T10:00:00.000Z",
  expiresAt: "2026-05-29T10:10:00.000Z",
  draft: { text: "Imported draft" },
  pageContext: importedPageContext,
  ...overrides,
})

const notificationApi = {
  warning: vi.fn(),
  error: vi.fn(),
  info: vi.fn(),
}

const submitHarnessSendMessage = vi.fn<(payload: any) => Promise<null>>(
  async () => null,
)

const t = (_key: string, fallback?: any) =>
  typeof fallback === "string" ? fallback : _key

const LocationProbe = ({
  onChange,
}: {
  onChange?: (location: ReturnType<typeof useLocation>) => void
}) => {
  const location = useLocation()
  React.useEffect(() => {
    onChange?.(location)
  }, [location, onChange])

  return <><div data-testid="location-search">{location.search}</div><div data-testid="location-path">{location.pathname}</div><div data-testid="location-key">{location.key}</div><div data-testid="location-hash">{location.hash}</div></>
}

const HookHarness = ({
  initialDraft = "",
  ready = true,
  destination = "owner-and-chat-1",
  onLocationChange,
  ownerCurrent,
  onImportChange,
  replacementEntry,
}: {
  replacementEntry?: string
  initialDraft?: string
  ready?: boolean
  destination?: string
  onLocationChange?: (location: ReturnType<typeof useLocation>) => void
  ownerCurrent?: () => boolean
  onImportChange?: (value: ReturnType<typeof useSidepanelChatHandoffImport>) => void
}) => {
  const form = useSimpleForm({ initialValues: { message: initialDraft, image: "" } })
  const draft = form.values.message
  const setDraft = (value: string) => form.setFieldValue("message", value)
  const navigate = useNavigate()
  const destinationRef = React.useRef(destination)
  destinationRef.current = destination
  const captureGuard = React.useCallback(() => {
    const expected = destinationRef.current
    return () => destinationRef.current === expected && (ownerCurrent?.() ?? true)
  }, [ownerCurrent])
  const handoffImport = useSidepanelChatHandoffImport({
    ready,
    destinationKey: destination,
    captureGuard,
    draftValue: draft,
    getDraftRevision: form.getRevision,
    setMessageValue: (value) => setDraft(value),
    notificationApi,
    t,
  })
  React.useLayoutEffect(() => { onImportChange?.(handoffImport) }, [handoffImport, onImportChange])

  return (
    <div>
      <LocationProbe onChange={onLocationChange} />
      {replacementEntry ? <button type="button" onClick={() => navigate(replacementEntry)}>New fragment route</button> : null}
      <button type="button" onClick={() => navigate("/chat?handoff=handoff-1")}>Reopen copy route</button>
      <button type="button" onClick={() => { setDraft("OTHER VIEW DRAFT  "); navigate("/other") }}>Leave chat</button>
      <button type="button" onClick={() => { setDraft("TRANSIENT EDIT"); setDraft(draft) }}>Edit then Undo</button>
      <textarea
        aria-label="Composer"
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
      />
      {handoffImport.importedContext ? (
        <SidepanelImportedContextBanner
          context={handoffImport.importedContext}
          onRemove={handoffImport.removeImportedContext}
        />
      ) : null}
      {handoffImport.conflict ? (
        <div role="status" aria-label="Sidepanel handoff conflict">
          <pre data-testid="copied-draft">{handoffImport.conflict.handoff.draft.text}</pre>
          {handoffImport.importPending ? <p>Checking copy</p> : null}
          {handoffImport.conflictFeedback ? <p>{handoffImport.conflictFeedback}</p> : null}
          <button type="button" disabled={handoffImport.importPending} onClick={handoffImport.insertHandoffDraft}>
            Insert
          </button>
          <button type="button" disabled={handoffImport.importPending} onClick={handoffImport.replaceWithHandoffDraft}>
            Replace
          </button>
          <button type="button" onClick={handoffImport.cancelHandoffImport}>
            Cancel
          </button>
        </div>
      ) : null}
    </div>
  )
}

const baseSubmitDeps = (overrides: Record<string, unknown> = {}) => ({
  form: {
    onSubmit: (callback: (value: any) => void | Promise<void>) =>
      () => void callback({ message: "Ask about this", image: "" }),
    setFieldValue: vi.fn(),
    setFieldError: vi.fn(),
    reset: vi.fn(),
  },
  draftReady: true,
  historySelection,
  restorePromptAssistAttempt: vi.fn(),
  beginPromptAssistReset: vi.fn(() => 1),
  markPromptAssistAttemptSaved: vi.fn(),
  captureDraftOwnership: () => ({
    isCurrent: () => true,
    isOwnerCurrent: () => true,
    normalizeMessage: () => true
  }),
  captureHistorySelection: () => () => true,
  isSending: false,
  isConnectionReady: true,
  webSearch: false,
  chatMode: "normal",
  compareModeActive: false,
  compareSelectedModels: [],
  selectedModel: "openai:gpt-4o-mini",
  fileRetrievalEnabled: false,
  ragPinnedResults: [],
  selectedDocuments: [],
  uploadedFiles: [],
  currentContextSnapshot: {},
  conversationTokenCount: 0,
  characterContextTokenEstimate: 0,
  pinnedSourceTokenEstimate: 0,
  resolvedMaxContext: 100_000,
  jsonMode: false,
  sendMessage: vi.fn(async () => null),
  clearSelectedDocuments: vi.fn(),
  clearUploadedFiles: vi.fn(),
  textAreaFocus: vi.fn(),
  setLastSubmittedContext: vi.fn(),
  estimateTokensForText: vi.fn(() => 1),
  resolveSubmissionIntent: vi.fn((message: string) => ({
    message,
    handled: false,
    invalidImageCommand: false,
    isImageCommand: false,
  })),
  queueSubmission: vi.fn(),
  validateSelectedChatModelsAvailability: vi.fn(() => true),
  compareModelsSupportCapability: vi.fn(() => true),
  notificationApi,
  t,
  ...overrides,
})

const SubmitImportHarness = ({
  submitOverrides,
}: {
  submitOverrides?: Record<string, unknown>
}) => {
  const form = useSimpleForm({ initialValues: { message: "", image: "" } })
  const draft = form.values.message
  const setDraft = (value: string) => form.setFieldValue("message", value)
  const handoffImport = useSidepanelChatHandoffImport({
    ready: true,
    destinationKey: "owned-submit-chat",
    captureGuard: () => () => true,
    draftValue: draft,
    getDraftRevision: form.getRevision,
    setMessageValue: (value) => setDraft(value),
    notificationApi,
    t,
  })
  const { submitForm } = usePlaygroundSubmit(
    baseSubmitDeps({
      form,
      sendMessage: submitHarnessSendMessage,
      importedSidepanelContext: handoffImport.importedContext,
      clearImportedSidepanelContext: handoffImport.removeImportedContext,
      ...(submitOverrides ?? {}),
    }) as any,
  )

  return (
    <div>
      <textarea aria-label="Composer" value={draft} readOnly />
      {handoffImport.conflict ? <button type="button" onClick={handoffImport.insertHandoffDraft}>Insert</button> : null}
      {handoffImport.importedContext ? (
        <SidepanelImportedContextBanner
          context={handoffImport.importedContext}
          onRemove={handoffImport.removeImportedContext}
        />
      ) : null}
      <button type="button" onClick={() => submitForm()}>
        Send
      </button>
    </div>
  )
}

const renderWithRoute = (
  ui: React.ReactElement,
  initialEntry = "/chat?handoff=handoff-1",
) => render(<MemoryRouter initialEntries={[initialEntry]}>{ui}</MemoryRouter>)

describe("sidepanel chat handoff import", () => {
  beforeEach(() => {
    accountAbort = new AbortController()
    const signal = accountAbort.signal
    const isCurrent = () => !signal.aborted
    historySelection = {
      getCurrent: () => ({ status: "idle", owner: null, view: null }),
      fence: () => isCurrent,
      getSignal: () => signal,
      draftAccount: {
        requestScope: { config: { serverUrl: "https://handoff-test.example", authMode: "single-user" }, userId: 1 },
        isCurrent
      }
    } as HistorySelectionController
    useStoreChatModelSettings.getState().reset("openai")
    useActorStore.getState().reset()
    useStoreMessageOption.setState({ historyId: null, serverChatId: null, selectedModel: "openai:gpt-4o-mini", chatDraftAddress: null, chatDraftRevision: 0 })
    useStoreMessageOption.getState().startNewChatDraft(false)
    sceneIO.read.mockReset().mockImplementation(async ({ target, validate_lease }: { target: ActorSettingsTarget; validate_lease?: () => boolean }) => {
      if (!target.isCurrent() || validate_lease?.() === false) throw new Error("actor_settings_scope_changed")
      return { target, settings: createDefaultActorSettings(), originalRecord: null, origin: "default", profileUnavailable: false }
    })
    vi.clearAllMocks()
    storageMocks.get.mockReset()
    storageMocks.remove.mockReset()
    submitHarnessSendMessage.mockResolvedValue(null)
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage())
    serviceMocks.consumeSidepanelChatHandoff.mockResolvedValue(buildPackage())
  })

  afterEach(() => { accountAbort.abort(); vi.useRealTimers(); window.history.replaceState({}, "", "/") })

  // Actual receiver/simple form/router; package storage and the destination's
  // verified owner predicate are declared boundaries, not source-owner proof.
  it.each(["EXACT COPIED TEXT  ", " \n\t ", ""])("requires an explicit choice for an opaque copy %j in an empty ready destination", async text => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage({ draft: { text } }))
    renderWithRoute(<HookHarness onImportChange={value => { displayed = value }} />)
    await act(async () => {})
    expect(displayed.conflict?.handoff.draft.text).toBe(text)
    expect(screen.getByLabelText("Composer")).toHaveValue("")
    expect(displayed.importedContext).toBeNull()
    expect(displayed.importReceipt).toBeNull()
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(screen.getByTestId("location-search")).toHaveTextContent("handoff=handoff-1")
    fireEvent.click(screen.getByRole("button", { name: "Insert" }))
    await waitFor(() => expect(displayed.importedContext).toBe(importedPageContext))
    expect(screen.getByLabelText("Composer")).toHaveValue(text)
    await waitFor(() => expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledOnce())
  })

  // XP-09 review: "Open in full page" sends historySelection with the copy; the
  // Playground consumes it with replaceState, out of the router's sight, and
  // clearing the copy must not write it back.
  it.each(["Insert", "Cancel"] as const)("does not bring back a consumed history link after %s", async choice => {
    window.history.replaceState({}, "", "/options.html#/chat?handoff=handoff-1")
    try {
      renderWithRoute(<HookHarness />, "/chat?historySelection=REF&handoff=handoff-1")
      fireEvent.click(await screen.findByRole("button", { name: choice }))
      await waitFor(() => expect(screen.getByTestId("location-search")).not.toHaveTextContent("handoff="))
      expect(screen.getByTestId("location-search")).not.toHaveTextContent("historySelection")
    } finally {
      window.history.replaceState({}, "", "/")
    }
  })

  it("adds context-only page references while preserving the destination draft and reporting the actual import", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage({ draft: { text: "" } }))
    renderWithRoute(<HookHarness initialDraft="KEEP EXACT  " onImportChange={value => { displayed = value }} />)
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() => expect(displayed.importedContext).toBe(importedPageContext))
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP EXACT  ")
    expect(displayed.importReceipt?.description).toBe("Page references imported.")
    await waitFor(() => expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledOnce())
  })

  it("reviews an old literal copy on first arrival in a different verified destination", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    const text = "ACCOUNT A COPIED TEXT  "
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage({ draft: { text } }))
    // No previous destination read exists: readability in shared storage cannot
    // prove that this literal copy belongs to the currently verified account.
    renderWithRoute(<HookHarness destination="verified-account-B" ownerCurrent={() => true} onImportChange={value => { displayed = value }} />)
    await act(async () => {})
    expect(displayed.conflict?.handoff.draft.text).toBe(text)
    expect(screen.getByLabelText("Composer")).toHaveValue("")
    expect(displayed.importedContext).toBeNull()
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledOnce())
    expect(screen.getByLabelText("Composer")).toHaveValue("")
    expect(displayed.importedContext).toBeNull()
  })

  it("preserves replacement imported context when an older send removes its context", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    const replacementContext = { ...importedPageContext, title: "Replacement article", url: "https://example.test/replacement" }
    serviceMocks.readSidepanelChatHandoff.mockImplementation(async (id: string) =>
      buildPackage(id === "handoff-2" ? { id, pageContext: replacementContext } : { id }))
    renderWithRoute(<HookHarness replacementEntry="/chat?handoff=handoff-2" onImportChange={value => { displayed = value }} />)
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() => expect(displayed.importedContext).toBe(importedPageContext))
    const removeSubmittedContext = displayed.removeImportedContext
    fireEvent.click(screen.getByRole("button", { name: "New fragment route" }))
    await screen.findByRole("button", { name: "Replace" })
    fireEvent.click(screen.getByRole("button", { name: "Replace" }))
    await waitFor(() => expect(displayed.importedContext).toBe(replacementContext))
    act(() => removeSubmittedContext())
    expect(displayed.importedContext).toBe(replacementContext)
    expect(screen.getByRole("button", { name: "Remove imported context from Replacement article" })).toBeInTheDocument()
  })

  it("does not let an initially empty context callback clear a later import", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    renderWithRoute(<HookHarness onImportChange={value => { displayed = value }} />)
    const removeEmptyContext = displayed.removeImportedContext
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() => expect(displayed.importedContext).toBe(importedPageContext))
    act(() => removeEmptyContext())
    expect(displayed.importedContext).toBe(importedPageContext)
  })

  it("clips literal page selections at a complete character", () => {
    const prefix = "<div> **literal** ".padEnd(119, "x")
    const context: SidepanelChatHandoffPageContext = {
      snippets: [{ kind: "selection", text: prefix + "👩🏽‍💻more" }]
    }
    render(<SidepanelImportedContextBanner context={context} onRemove={vi.fn()} />)
    expect(screen.getByRole("region")).toHaveTextContent(prefix + "👩🏽‍💻…")
    expect(context.snippets[0].text).toBe(prefix + "👩🏽‍💻more")
  })

  it("marks a short selection already truncated during capture", () => {
    const context: SidepanelChatHandoffPageContext = {
      snippets: [{ kind: "selection", text: "Partial selection", truncated: true }]
    }
    render(<SidepanelImportedContextBanner context={context} onRemove={vi.fn()} />)
    expect(screen.getByRole("region")).toHaveTextContent("Partial selection…")
  })

  it("removes imported context from the banner and keeps the copied draft", async () => {
    const user = userEvent.setup()
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    renderWithRoute(<HookHarness onImportChange={value => { displayed = value }} />)
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() => expect(displayed.importedContext).toBe(importedPageContext))

    const banner = screen.getByRole("region", { name: "Imported sidepanel context" })
    expect(banner).toHaveClass("text-caption")
    expect(screen.getByText("Imported article")).toHaveClass("text-body")
    const remove = screen.getByRole("button", {
      name: "Remove imported context from Imported article",
    })
    remove.focus()
    await user.keyboard("{Enter}")

    expect(displayed.importedContext).toBeNull()
    expect(banner).not.toBeInTheDocument()
    expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft")
  })

  const fragmentRoute = (draft: string, route: "hash" | "query" = "hash") => {
    const encoded = encodeSidepanelChatWebUiHandoff({ source: SIDEPANEL_CHAT_WEBUI_HANDOFF_SOURCE, createdAt: Date.now(), draft })
    return route === "hash" ? `/chat?keep=query#handoff=${encoded}&keep=hash` : `/chat?keep=query&handoff=${encoded}#keep=hash`
  }

  it("reports skipped settings, history and attachments before review and after importing exact text", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    const text = "  COPIED  "
    const encoded = encodeSidepanelChatWebUiHandoff({ source: SIDEPANEL_CHAT_WEBUI_HANDOFF_SOURCE, createdAt: Date.now(), draft: text,
      selectedQuickPrompt: "literal", selectedSystemPrompt: "unqualified-prompt", historyId: "foreign-history", chatDocumentDraftId: "foreign-document", ragMediaIds: [1], fileRetrievalEnabled: false })
    renderWithRoute(<HookHarness initialDraft="KEEP  " onImportChange={value => { displayed = value }} />, `/chat#handoff=${encoded}`)
    await screen.findByRole("button", { name: "Replace" })
    expect(displayed.skippedFeedback).toMatch(/Settings.*Chat history.*Attachments/)
    expect(displayed.importReceipt).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Replace" }))
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue(text))
    expect(displayed.importReceipt?.description).toMatch(/Draft text imported.*Settings.*Chat history.*Attachments/)
    expect(serviceMocks.readSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it.each([{ selectedModel: "foreign-model" }, { chatDocumentDraftId: "foreign-document" }, { historyId: "foreign-history" }])("offers dismissal for a valid no-text copy %j without erasing the destination", async fields => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    const encoded = encodeSidepanelChatWebUiHandoff({ source: SIDEPANEL_CHAT_WEBUI_HANDOFF_SOURCE, createdAt: Date.now(), ...fields })
    renderWithRoute(<HookHarness initialDraft="KEEP  " onImportChange={value => { displayed = value }} />, `/chat?keep=query#handoff=${encoded}&keep=hash`)
    await screen.findByRole("button", { name: "Cancel" })
    expect(displayed.conflict?.handoff.hasText).toBe(false)
    expect(displayed.skippedFeedback).toBeTruthy()
    await act(async () => { await displayed.replaceWithHandoffDraft() })
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(screen.getByTestId("location-hash")).toHaveTextContent("handoff=")
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    expect(screen.getByTestId("location-hash")).toHaveTextContent("#keep=hash")
    expect(screen.getByTestId("location-search")).toHaveTextContent("?keep=query")
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(notificationApi.warning).not.toHaveBeenCalled()
  })

  it("does not let an older receipt dismissal erase the same-text replacement receipt", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    const encoded = encodeSidepanelChatWebUiHandoff({ source: SIDEPANEL_CHAT_WEBUI_HANDOFF_SOURCE, createdAt: Date.now(), draft: "COPIED", selectedModel: "foreign" })
    const entry = `/chat#handoff=${encoded}`
    const tree = (destination: string) => <MemoryRouter initialEntries={[entry]}><HookHarness destination={destination} replacementEntry={entry} onImportChange={value => { displayed = value }} /></MemoryRouter>
    const view = render(tree("A"))
    await screen.findByRole("button", { name: "Replace" })
    fireEvent.click(screen.getByRole("button", { name: "Replace" }))
    await waitFor(() => expect(displayed.importReceipt).not.toBeNull())
    const dismissOld = displayed.dismissImportReceipt
    const priorDescription = displayed.importReceipt?.description
    view.rerender(tree("B"))
    expect(displayed.importReceipt).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "New fragment route" }))
    // An identical copy has the same receipt text but a distinct receipt identity.
    await screen.findByRole("button", { name: "Replace" })
    fireEvent.click(screen.getByRole("button", { name: "Replace" }))
    await waitFor(() => expect(displayed.importReceipt).not.toBeNull())
    const replacement = displayed.importReceipt
    expect(replacement?.description).toBe(priorDescription)
    act(() => dismissOld())
    expect(displayed.importReceipt).toBe(replacement)
    act(() => displayed.dismissImportReceipt())
    expect(displayed.importReceipt).toBeNull()
  })

  it("retires the imported receipt when leaving the chat route", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    renderWithRoute(<HookHarness onImportChange={value => { displayed = value }} />, fragmentRoute("COPIED"))
    await screen.findByRole("button", { name: "Replace" })
    fireEvent.click(screen.getByRole("button", { name: "Replace" }))
    await waitFor(() => expect(displayed.importReceipt).not.toBeNull())
    fireEvent.click(screen.getByRole("button", { name: "Leave chat" }))
    expect(displayed.importReceipt).toBeNull()
  })

  it.each(["hash", "query"] as const)("waits for hydration and explicit review of exact %s draft", async route => {
    const text = "  {{user}}\n\tFROM SIDEPANEL  "
    const entry = fragmentRoute(text, route)
    const tree = (ready: boolean) => <MemoryRouter initialEntries={[entry]}><HookHarness ready={ready} /></MemoryRouter>
    const view = render(tree(false))
    await act(async () => {})
    expect(screen.queryByRole("button", { name: "Replace" })).not.toBeInTheDocument()
    fireEvent.change(screen.getByLabelText("Composer"), { target: { value: "RESTORED DESTINATION  " } })
    view.rerender(tree(true))
    await screen.findByRole("button", { name: "Replace" })
    expect(screen.getByTestId("copied-draft").textContent).toBe(text)
    expect(screen.getByLabelText("Composer")).toHaveValue("RESTORED DESTINATION  ")
    expect(serviceMocks.readSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Insert" }))
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue(`RESTORED DESTINATION  \n\n${text}`))
    await waitFor(() => {
      expect(screen.getByTestId("location-search").textContent).toBe("?keep=query")
      expect(screen.getByTestId("location-hash").textContent).toBe("#keep=hash")
    })
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it.each(["RAW TEXT", " \n\t ", ""])("requires review even for empty destination and exact draft %j", async text => {
    renderWithRoute(<HookHarness />, fragmentRoute(text))
    await screen.findByRole("button", { name: "Replace" })
    expect(screen.getByLabelText("Composer")).toHaveValue("")
    expect(screen.getByTestId("copied-draft").textContent).toBe(text)
    fireEvent.click(screen.getByRole("button", { name: "Replace" }))
    await waitFor(() => expect(screen.getByTestId("location-hash")).toHaveTextContent("#keep=hash"))
    expect(screen.getByLabelText("Composer")).toHaveValue(text)
    expect(serviceMocks.readSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it("cancels fragment review without modifying either draft or consuming local storage", async () => {
    renderWithRoute(<HookHarness initialDraft="KEEP  " />, fragmentRoute("COPIED  "))
    await screen.findByRole("button", { name: "Cancel" })
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(screen.getByTestId("location-hash")).toHaveTextContent("#keep=hash")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it("rechecks expiry before replacing a destination draft", async () => {
    const now = Date.now()
    const time = vi.spyOn(Date, "now").mockReturnValue(now)
    try {
      renderWithRoute(<HookHarness initialDraft="KEEP  " />, fragmentRoute("COPIED  "))
      await screen.findByRole("button", { name: "Replace" })
      time.mockReturnValue(now + SIDEPANEL_CHAT_WEBUI_HANDOFF_MAX_AGE_MS + 1)
      fireEvent.click(screen.getByRole("button", { name: "Replace" }))
      await waitFor(() => expect(notificationApi.warning).toHaveBeenCalledOnce())
      expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
      expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    } finally { time.mockRestore() }
  })

  it.each(["owner", "route", "destination"])("retires old fragment choices after %s changes", async boundary => {
    let current = true
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    const entry = fragmentRoute("COPIED  ")
    const ownerCurrent = () => current
    const tree = (destination = "chat-A") => <MemoryRouter initialEntries={[entry]}><HookHarness initialDraft="KEEP  " destination={destination} ownerCurrent={ownerCurrent} onImportChange={value => { displayed = value }} /></MemoryRouter>
    const view = render(tree())
    await screen.findByRole("button", { name: "Replace" })
    const replace = displayed.replaceWithHandoffDraft
    const cancel = displayed.cancelHandoffImport
    if (boundary === "owner") current = false
    else if (boundary === "route") fireEvent.click(screen.getByRole("button", { name: "Leave chat" }))
    else view.rerender(tree("chat-B"))
    const before = (screen.getByLabelText("Composer") as HTMLTextAreaElement).value
    await act(async () => { await replace(); cancel() })
    expect(screen.getByLabelText("Composer")).toHaveValue(before)
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    if (boundary !== "route") expect(screen.getByTestId("location-hash")).toHaveTextContent("handoff=")
  })

  it.each(["expired", "invalid timestamp"])("rejects an initially %s encoded query without treating it as local storage", async mode => {
    const encoded = encodeSidepanelChatWebUiHandoff({ source: SIDEPANEL_CHAT_WEBUI_HANDOFF_SOURCE, createdAt: mode === "expired" ? Date.now() - SIDEPANEL_CHAT_WEBUI_HANDOFF_MAX_AGE_MS - 1 : "bad" as unknown as number, draft: "REJECT  " })
    renderWithRoute(<HookHarness initialDraft="KEEP  " />, `/chat?handoff=${encoded}&keep=query#keep=hash`)
    await waitFor(() => expect(notificationApi.warning).toHaveBeenCalledOnce())
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(serviceMocks.readSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it("keeps a newer input revision when the fragment choice yields", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    renderWithRoute(<HookHarness initialDraft="KEEP  " onImportChange={value => { displayed = value }} />, fragmentRoute("COPIED  "))
    await screen.findByRole("button", { name: "Replace" })
    let pending!: Promise<void>
    act(() => { pending = displayed.replaceWithHandoffDraft() })
    fireEvent.change(screen.getByLabelText("Composer"), { target: { value: "NEW INPUT  " } })
    await act(async () => { await pending })
    expect(screen.getByLabelText("Composer")).toHaveValue("NEW INPUT  ")
    expect(screen.getByText(/Your draft changed while/)).toBeInTheDocument()
    expect(screen.getByTestId("location-hash")).toHaveTextContent("handoff=")
  })

  it("does not apply or erase a replacement fragment route through a yielded old choice", async () => {
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>
    const replacement = fragmentRoute("NEW COPY  ")
    renderWithRoute(<HookHarness initialDraft="KEEP  " replacementEntry={replacement} onImportChange={value => { displayed = value }} />, fragmentRoute("OLD COPY  "))
    await screen.findByRole("button", { name: "Replace" })
    let pending!: Promise<void>
    act(() => { pending = displayed.replaceWithHandoffDraft() })
    fireEvent.click(screen.getByRole("button", { name: "New fragment route" }))
    await act(async () => { await pending })
    await waitFor(() => expect(screen.getByTestId("copied-draft").textContent).toBe("NEW COPY  "))
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(screen.getByTestId("location-hash").textContent).toBe(replacement.slice(replacement.indexOf("#")))
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it("gives a fragment draft precedence without touching a different query handoff", async () => {
    const entry = fragmentRoute("FRAGMENT COPY  ").replace("?keep=query", "?keep=query&handoff=local-copy")
    renderWithRoute(<HookHarness initialDraft="KEEP  " />, entry)
    await screen.findByRole("button", { name: "Replace" })
    expect(screen.getByTestId("copied-draft").textContent).toBe("FRAGMENT COPY  ")
    expect(serviceMocks.readSidepanelChatHandoff).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Replace" }))
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("FRAGMENT COPY  "))
    expect(screen.getByTestId("location-search")).toHaveTextContent("handoff=local-copy")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it.each(["Cancel", "Replace"])("requires review of a query copy revealed after fragment %s leaves an empty draft", async action => {
    const entry = fragmentRoute("").replace("?keep=query", "?keep=query&handoff=local-copy")
    renderWithRoute(<HookHarness />, entry)
    await screen.findByRole("button", { name: action })
    expect(serviceMocks.readSidepanelChatHandoff).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: action }))
    await waitFor(() => expect(serviceMocks.readSidepanelChatHandoff).toHaveBeenCalledWith("local-copy", expect.anything()))
    await screen.findByRole("button", { name: "Replace" })
    expect(screen.getByLabelText("Composer")).toHaveValue("")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(screen.getByTestId("location-search")).toHaveTextContent("handoff=local-copy")
  })

  it.each(["StrictMode", "callback rerender"])("does not strand a held initial copy after %s", async mode => {
    let release!: (value: SidepanelChatHandoffPackage) => void;
    serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(resolve => { release = resolve }));
    const tree = (ownerCurrent?: () => boolean) => <MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}><HookHarness ownerCurrent={ownerCurrent} /></MemoryRouter>;
    const view = render(mode === "StrictMode" ? <React.StrictMode>{tree()}</React.StrictMode> : tree());
    if (mode === "callback rerender") view.rerender(tree(() => true));
    await act(async () => { release(buildPackage()) });
    await screen.findByRole("button", { name: "Insert" });
    expect(screen.getByLabelText("Composer")).toHaveValue("");
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Insert" }));
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"));
    expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledOnce();
  })

  it.each(["owner", "destination", "route"])("does not consume a displayed copy through an old Cancel after %s retirement", async boundary => {
    let current = true;
    let displayed!: ReturnType<typeof useSidepanelChatHandoffImport>;
    const ownerCurrent = () => current;
    const view = renderWithRoute(<HookHarness initialDraft="KEEP" ownerCurrent={ownerCurrent} onImportChange={value => { displayed = value }} />);
    await screen.findByRole("button", { name: "Cancel" });
    const cancel = displayed.cancelHandoffImport;
    if (boundary === "owner") current = false;
    else if (boundary === "route") fireEvent.click(screen.getByRole("button", { name: "Leave chat" }));
    else view.rerender(<MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}><HookHarness ready={false} destination="other-chat" /></MemoryRouter>);
    act(() => cancel());
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled();
  })

  it("offers a displayed copy again after the same destination stops and resumes readiness", async () => {
    const tree = (ready: boolean) => <MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}><HookHarness ready={ready} initialDraft="KEEP" /></MemoryRouter>;
    const view = render(tree(true));
    await screen.findByRole("button", { name: "Insert" });
    view.rerender(tree(false));
    fireEvent.change(screen.getByLabelText("Composer"), { target: { value: "" } });
    view.rerender(tree(true));
    await screen.findByRole("button", { name: "Insert" });
    expect(screen.getByLabelText("Composer")).toHaveValue("");
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled();
  })

  it("keeps a displayed copy reviewable after the same route receives a new navigation key", async () => {
    renderWithRoute(<HookHarness initialDraft="KEEP" />);
    await screen.findByRole("button", { name: "Insert" });
    const key = screen.getByTestId("location-key").textContent;
    fireEvent.click(screen.getByRole("button", { name: "Reopen copy route" }));
    await waitFor(() => expect(screen.getByTestId("location-key").textContent).not.toBe(key));
    await screen.findByRole("button", { name: "Insert" });
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP");
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled();
  })

  it("recaptures a retired history fence before the next explicit choice", async () => {
    let oldCurrent = true;
    const tree = (ownerCurrent: () => boolean) => <MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}><HookHarness initialDraft="KEEP" ownerCurrent={ownerCurrent} /></MemoryRouter>;
    const view = render(tree(() => oldCurrent));
    await screen.findByRole("button", { name: "Replace" });
    oldCurrent = false;
    view.rerender(tree(() => true));
    await waitFor(() => expect(screen.getByRole("button", { name: "Replace" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Replace" }));
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"));
  })

  it("allows a fresh history-owned choice while the retired choice read remains held", async () => {
    let oldCurrent = true;
    let release!: (value: SidepanelChatHandoffPackage) => void;
    const tree = (ownerCurrent: () => boolean) => <MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}><HookHarness initialDraft="KEEP" ownerCurrent={ownerCurrent} /></MemoryRouter>;
    const view = render(tree(() => oldCurrent));
    await screen.findByRole("button", { name: "Replace" });
    serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(resolve => { release = resolve }));
    fireEvent.click(screen.getByRole("button", { name: "Replace" }));
    expect(screen.getByRole("button", { name: "Replace" })).toBeDisabled();
    oldCurrent = false;
    view.rerender(tree(() => true));
    await waitFor(() => expect(screen.getByRole("button", { name: "Replace" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Replace" }));
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"));
    await act(async () => { release(buildPackage({ draft: { text: "OLD COPY" } })) });
    expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft");
    expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledOnce();
  })

  it("waits for destination hydration before checking or consuming a copy", async () => {
    const view = renderWithRoute(<HookHarness ready={false} />);
    await act(async () => {});
    expect(serviceMocks.readSidepanelChatHandoff).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("Composer"), { target: { value: "RESTORED DESTINATION  " } });
    view.rerender(<MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}><HookHarness ready /></MemoryRouter>);
    await screen.findByRole("button", { name: "Insert" });
    expect(screen.getByLabelText("Composer")).toHaveValue("RESTORED DESTINATION  ");
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled();
  })

  it.each(["initial", "choice"])("retires a held %s read when the destination changes", async mode => {
    let resolve!: (value: SidepanelChatHandoffPackage) => void;
    if (mode === "initial") serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }));
    const view = renderWithRoute(<HookHarness initialDraft={mode === "choice" ? "KEEP  " : ""} />);
    if (mode === "choice") {
      const replace = await screen.findByRole("button", { name: "Replace" });
      serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }));
      fireEvent.click(replace);
    } else await waitFor(() => expect(serviceMocks.readSidepanelChatHandoff).toHaveBeenCalledOnce());
    view.rerender(<MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}><HookHarness ready={false} destination="owner-and-chat-2" /></MemoryRouter>);
    fireEvent.change(screen.getByLabelText("Composer"), { target: { value: "OTHER DESTINATION  " } });
    await act(async () => { resolve(buildPackage()) });
    expect(screen.getByLabelText("Composer")).toHaveValue("OTHER DESTINATION  ");
    expect(screen.queryByRole("region", { name: "Imported sidepanel context" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Insert" })).not.toBeInTheDocument();
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled();
    expect(notificationApi.warning).not.toHaveBeenCalled();
  })

  it("retires imported page context on destination change without clearing current input", async () => {
    const view = renderWithRoute(<HookHarness />);
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await screen.findByRole("region", { name: "Imported sidepanel context" });
    fireEvent.change(screen.getByLabelText("Composer"), { target: { value: "NEXT DESTINATION  " } });
    view.rerender(<MemoryRouter><HookHarness destination="owner-and-chat-2" /></MemoryRouter>);
    expect(screen.queryByRole("region", { name: "Imported sidepanel context" })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Composer")).toHaveValue("NEXT DESTINATION  ");
  })

  it("explicitly imports a reviewed handoff, fills the composer, renders context, then consumes the package", async () => {
    renderWithRoute(<HookHarness />)

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() =>
      expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"),
    )

    expect(
      screen.getByRole("region", { name: "Imported sidepanel context" }),
    ).toHaveTextContent("Imported article")
    expect(screen.getByTestId("location-search").textContent).toBe("")
    await waitFor(() =>
      expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledWith(
        "handoff-1", expect.any(Function),
      ),
    )
  })

  it.each([
    ["Destination  ", "  Incoming\n\n"],
    ["  \n\t", "Incoming"],
    ["Destination\n", "   "]
  ])("inserts exact whitespace in destination %j and copy %j", async (destination, incoming) => {
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage({ draft: { text: incoming } }))
    renderWithRoute(<HookHarness initialDraft={destination} />)
    const insert = await screen.findByRole("button", { name: "Insert" })
    expect(screen.getByLabelText("Composer")).toHaveValue(destination)
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    fireEvent.click(insert)
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue(`${destination}\n\n${incoming}`))
  })

  it.each(["Insert", "Replace"])("rechecks availability before %s instead of applying an expired in-memory copy", async choice => {
    renderWithRoute(<HookHarness initialDraft="KEEP  " />)
    const action = await screen.findByRole("button", { name: choice })
    serviceMocks.readSidepanelChatHandoff.mockResolvedValueOnce(null)
    fireEvent.click(action)
    await waitFor(() => expect(notificationApi.warning).toHaveBeenCalled())
    expect(serviceMocks.readSidepanelChatHandoff).toHaveBeenCalledTimes(2)
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it("checks one pending choice, keeps Cancel available, and retires its late read", async () => {
    let resolve!: (value: SidepanelChatHandoffPackage) => void
    renderWithRoute(<HookHarness initialDraft="KEEP  " />)
    const insert = await screen.findByRole("button", { name: "Insert" })
    serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }))
    fireEvent.click(insert); fireEvent.click(insert)
    expect(insert).toBeDisabled()
    expect(screen.getByRole("button", { name: "Replace" })).toBeDisabled()
    expect(screen.getByText("Checking copy")).toBeVisible()
    expect(serviceMocks.readSidepanelChatHandoff).toHaveBeenCalledTimes(2)
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    await act(async () => { resolve(buildPackage()) })
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(screen.queryByRole("region", { name: "Imported sidepanel context" })).toBeNull()
  })

  it.each(["Insert", "Replace"])("keeps edits made during a pending %s and offers the choice again", async choice => {
    let resolve!: (value: SidepanelChatHandoffPackage) => void
    renderWithRoute(<HookHarness initialDraft="OLD  " />)
    const action = await screen.findByRole("button", { name: choice })
    serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }))
    fireEvent.click(action)
    fireEvent.change(screen.getByLabelText("Composer"), { target: { value: "NEW EXACT  \n" } })
    await act(async () => { resolve(buildPackage()) })
    expect(screen.getByLabelText("Composer")).toHaveValue("NEW EXACT  \n")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(screen.getByText(/Your draft changed while the copy was checked/)).toBeVisible()
    expect(action).not.toBeDisabled()
  })

  it.each(["Insert", "Replace"])("retires a pending %s after an edit and Undo in the same batch", async choice => {
    let resolve!: (value: SidepanelChatHandoffPackage) => void
    renderWithRoute(<HookHarness initialDraft="KEEP  " />)
    const action = await screen.findByRole("button", { name: choice })
    serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }))
    fireEvent.click(action)
    fireEvent.click(screen.getByRole("button", { name: "Edit then Undo" }))
    await act(async () => { resolve(buildPackage()) })
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(screen.getByText(/Your draft changed while the copy was checked/)).toBeVisible()
    expect(action).not.toBeDisabled()
  })

  it("retires a choice on route departure without returning to the old chat or consuming its copy", async () => {
    let resolve!: (value: SidepanelChatHandoffPackage) => void
    renderWithRoute(<HookHarness initialDraft="KEEP  " />)
    const action = await screen.findByRole("button", { name: "Replace" })
    serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }))
    fireEvent.click(action)
    fireEvent.click(screen.getByRole("button", { name: "Leave chat" }))
    await act(async () => { resolve(buildPackage()) })
    expect(screen.getByLabelText("Composer")).toHaveValue("OTHER VIEW DRAFT  ")
    expect(screen.queryByRole("button", { name: "Insert" })).toBeNull()
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(notificationApi.warning).not.toHaveBeenCalled()
  })

  it("keeps a real storage read failure retryable without consuming or changing either draft", async () => {
    const actual = await vi.importActual<typeof import("@/services/sidepanel-chat-handoff")>("@/services/sidepanel-chat-handoff")
    const now = Date.now()
    const copy = buildPackage({ createdAt: new Date(now).toISOString(), expiresAt: new Date(now + actual.SIDEPANEL_CHAT_HANDOFF_TTL_MS).toISOString() })
    storageMocks.get.mockResolvedValue(copy)
    serviceMocks.readSidepanelChatHandoff.mockImplementation(actual.readSidepanelChatHandoff)
    renderWithRoute(<HookHarness initialDraft="KEEP  " />)
    const insert = await screen.findByRole("button", { name: "Insert" })
    storageMocks.get.mockRejectedValueOnce(new Error("read failed"))
    fireEvent.click(insert)
    await screen.findByText(/The copy could not be checked/)
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
    expect(screen.getByTestId("location-search")).toHaveTextContent("handoff=handoff-1")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(storageMocks.remove).not.toHaveBeenCalled()
    expect(insert).not.toBeDisabled()
    fireEvent.click(insert)
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  \n\nImported draft"))
    expect(storageMocks.get).toHaveBeenCalledTimes(3)
  })

  it("retires an acceptance read on unmount without consuming or announcing its result", async () => {
    let resolve!: (value: SidepanelChatHandoffPackage) => void
    const view = renderWithRoute(<HookHarness initialDraft="KEEP  " />)
    const insert = await screen.findByRole("button", { name: "Insert" })
    serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }))
    fireEvent.click(insert)
    view.unmount()
    await act(async () => { resolve(buildPackage()) })
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    expect(notificationApi.warning).not.toHaveBeenCalled()
  })

  it("retires an extension hash-route departure even when both entries use the default router key", async () => {
    const originalUrl = window.location.href
    const originalState = window.history.state
    window.history.replaceState(null, "", "/options.html#/chat?handoff=handoff-1")
    let resolve!: (value: SidepanelChatHandoffPackage) => void
    const view = render(<HashRouter><HookHarness initialDraft="KEEP  " /></HashRouter>)
    try {
      const replace = await screen.findByRole("button", { name: "Replace" })
      expect(screen.getByTestId("location-key")).toHaveTextContent("default")
      serviceMocks.readSidepanelChatHandoff.mockReturnValueOnce(new Promise<SidepanelChatHandoffPackage>(r => { resolve = r }))
      fireEvent.click(replace)
      await act(async () => { window.location.hash = "/other?handoff=handoff-1" })
      await waitFor(() => expect(screen.getByTestId("location-path")).toHaveTextContent("/other"))
      expect(screen.getByTestId("location-key")).toHaveTextContent("default")
      await act(async () => { resolve(buildPackage()) })
      expect(screen.getByLabelText("Composer")).toHaveValue("KEEP  ")
      expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
      expect(screen.queryByRole("button", { name: "Insert" })).toBeNull()
    } finally {
      view.unmount()
      window.history.replaceState(originalState, "", originalUrl)
    }
  })

  it("does not consume before successful import when an existing local draft requires conflict resolution", async () => {
    renderWithRoute(<HookHarness initialDraft="Local draft" />)

    await screen.findByRole("status", {
      name: "Sidepanel handoff conflict",
    })

    expect(screen.getByLabelText("Composer")).toHaveValue("Local draft")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it("offers insert, replace, and cancel when a local draft exists", async () => {
    const user = userEvent.setup()
    let view = renderWithRoute(<HookHarness initialDraft="Local draft" />)

    expect(
      await screen.findByRole("button", { name: "Insert" }),
    ).toBeVisible()
    expect(screen.getByRole("button", { name: "Replace" })).toBeVisible()
    expect(screen.getByRole("button", { name: "Cancel" })).toBeVisible()

    await user.click(screen.getByRole("button", { name: "Insert" }))
    expect(screen.getByLabelText("Composer")).toHaveValue(
      "Local draft\n\nImported draft",
    )
    await waitFor(() =>
      expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledWith(
        "handoff-1", expect.any(Function),
      ),
    )

    view.unmount()
    vi.clearAllMocks()
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage())
    view = renderWithRoute(<HookHarness initialDraft="Local draft" />)
    await user.click(await screen.findByRole("button", { name: "Replace" }))
    expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft")
    await waitFor(() =>
      expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledWith(
        "handoff-1", expect.any(Function),
      ),
    )

    view.unmount()
    vi.clearAllMocks()
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage())
    renderWithRoute(<HookHarness initialDraft="Local draft" />)
    await user.click(await screen.findByRole("button", { name: "Cancel" }))
    expect(screen.getByLabelText("Composer")).toHaveValue("Local draft")
    await waitFor(() =>
      expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledWith(
        "handoff-1", expect.any(Function),
      ),
    )
  })

  it.each(["Insert", "Cancel", "invalid"] as const)("removes legacy unqualified character/chat pointers across URL fields after %s", async choice => {
    const qualifiedHistory = JSON.stringify({ profile_id: "current-profile", client_session_id: "current-session", owner_key: "known-owner", conversation_id: "qualified-conversation", owner_kind: "native" })
    const search = new URLSearchParams({ handoff: "handoff-1", mode: choice === "Cancel" ? "vision" : "character", characterId: "old-card", chatId: "old-chat", serverChatId: "old-server-chat", keep: "query", historySelection: qualifiedHistory })
    const hash = new URLSearchParams({ mode: choice === "Insert" ? "vision" : " CHARACTER ", character_id: "old-card-alias", chat_id: "old-chat-alias", server_chat_id: "old-server-alias", keep: "hash", historySelection: qualifiedHistory })
    if (choice === "invalid") serviceMocks.readSidepanelChatHandoff.mockResolvedValue(null)
    // Not consumed yet: the browser address still carries the history selection.
    window.history.replaceState({}, "", "/chat?" + search + "#?" + hash)
    renderWithRoute(<HookHarness initialDraft="KEEP EXACT  " />, "/chat?" + search + "#?" + hash)
    if (choice !== "invalid") fireEvent.click(await screen.findByRole("button", { name: choice }))
    else await waitFor(() => expect(notificationApi.warning).toHaveBeenCalledOnce())
    await waitFor(() => expect(new URLSearchParams(screen.getByTestId("location-search").textContent ?? "").has("handoff")).toBe(false))
    const remainingSearch = new URLSearchParams(screen.getByTestId("location-search").textContent ?? "")
    const remainingHash = new URLSearchParams((screen.getByTestId("location-hash").textContent ?? "").replace(/^#/, ""))
    for (const params of [remainingSearch, remainingHash]) {
      for (const pointer of ["characterId", "character_id", "chatId", "chat_id", "serverChatId", "server_chat_id"]) expect(params.has(pointer)).toBe(false)
      expect(params.get("historySelection")).toBe(qualifiedHistory)
    }
    expect(remainingSearch.get("keep")).toBe("query")
    expect(remainingHash.get("keep")).toBe("hash")
    expect(remainingSearch.get("mode")).toBe(choice === "Cancel" ? "vision" : null)
    expect(remainingHash.get("mode")).toBe(choice === "Insert" ? "vision" : null)
    expect(screen.getByLabelText("Composer")).toHaveValue(choice === "Insert" ? "KEEP EXACT  \n\nImported draft" : "KEEP EXACT  ")
    if (choice === "invalid") expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
    else await waitFor(() => expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledOnce())
  })

  it.each(["#/chat?mode=character&characterId=old-card&server_chat_id=old-chat&keep=hash", "#section-anchor"])("cleans only legacy pointers from a path/anchor fragment %s", async hash => {
    renderWithRoute(<HookHarness initialDraft="KEEP EXACT  " />, "/chat?handoff=handoff-1&keep=query" + hash)
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.getByTestId("location-search")).toHaveTextContent("?keep=query"))
    expect(screen.getByTestId("location-hash").textContent).toBe(hash.startsWith("#/chat?") ? "#/chat?keep=hash" : hash)
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP EXACT  ")
  })

  it("cleans legacy character pointers without removing a revealed second copy or owner-qualified history selection", async () => {
    const qualifiedHistory = JSON.stringify({ profile_id: "current-profile", client_session_id: "current-session", owner_key: "known-owner", conversation_id: "qualified-conversation", owner_kind: "local" })
    const encoded = encodeSidepanelChatWebUiHandoff({ source: SIDEPANEL_CHAT_WEBUI_HANDOFF_SOURCE, createdAt: Date.now(), draft: "FRAGMENT COPY  " })
    const search = new URLSearchParams({ handoff: "hidden-copy", mode: "character", characterId: "old-card", chatId: "old-chat", keep: "query", historySelection: qualifiedHistory })
    const hash = new URLSearchParams({ handoff: encoded, character_id: "old-card-alias", server_chat_id: "old-chat-alias", keep: "hash", historySelection: qualifiedHistory })
    serviceMocks.readSidepanelChatHandoff.mockImplementation(async (id: string) => buildPackage({ id }))
    // Not consumed yet: the browser address still carries the history selection.
    window.history.replaceState({}, "", "/chat?" + search + "#" + hash)
    renderWithRoute(<HookHarness initialDraft="KEEP EXACT  " />, "/chat?" + search + "#" + hash)
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(serviceMocks.readSidepanelChatHandoff).toHaveBeenCalledWith("hidden-copy", expect.anything()))
    const remainingSearch = new URLSearchParams(screen.getByTestId("location-search").textContent ?? "")
    const remainingHash = new URLSearchParams((screen.getByTestId("location-hash").textContent ?? "").replace(/^#/, ""))
    expect(remainingSearch.get("handoff")).toBe("hidden-copy")
    expect(remainingHash.has("handoff")).toBe(false)
    for (const params of [remainingSearch, remainingHash]) {
      for (const pointer of ["mode", "characterId", "character_id", "chatId", "chat_id", "serverChatId", "server_chat_id"]) expect(params.has(pointer)).toBe(false)
      expect(params.get("historySelection")).toBe(qualifiedHistory)
    }
    expect(remainingSearch.get("keep")).toBe("query")
    expect(remainingHash.get("keep")).toBe("hash")
    await screen.findByRole("button", { name: "Insert" })
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP EXACT  ")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })

  it("cleans legacy character params when explicitly importing a copied draft", async () => {
    renderWithRoute(
      <HookHarness />,
      "/chat?mode=character&characterId=char-1&handoff=handoff-1",
    )

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() =>
      expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"),
    )

    expect(screen.getByTestId("location-search").textContent).toBe(
      "",
    )
  })

  // W7-9a: a copy for a new Character or Persona chat opens that chat first,
  // then offers the draft and page references there.
  it.each([
    { label: "Character", routeIntent: { path: "/chat", mode: "character" as const, characterId: "char-7" }, search: "?mode=character&characterId=char-7" },
    { label: "Persona", routeIntent: { path: "/chat", mode: "character" as const }, search: "?mode=character" }
  ])("opens a new $label chat from its copy, then imports the draft there", async ({ routeIntent, search }) => {
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage({ routeIntent }))
    renderWithRoute(<HookHarness />)
    await waitFor(() => expect(screen.getByTestId("location-search").textContent).toBe(search))
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"))
    expect(screen.getByRole("region", { name: "Imported sidepanel context" })).toHaveTextContent("Imported article")
    expect(screen.getByTestId("location-search").textContent).toBe(search)
    await waitFor(() =>
      expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledWith("handoff-1", expect.any(Function))
    )
  })

  it("keeps the new Character chat open when its copy is cancelled", async () => {
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(
      buildPackage({ routeIntent: { path: "/chat", mode: "character", characterId: "char-7" } })
    )
    renderWithRoute(<HookHarness initialDraft="KEEP" />)
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(serviceMocks.consumeSidepanelChatHandoff).toHaveBeenCalledWith("handoff-1", expect.any(Function)))
    expect(screen.getByTestId("location-search").textContent).toBe("?mode=character&characterId=char-7")
    expect(screen.getByLabelText("Composer")).toHaveValue("KEEP")
    expect(screen.queryByRole("status", { name: "Sidepanel handoff conflict" })).toBeNull()
  })

  // W7-9a review: a held copy belongs to the chat its route opened. The chat
  // page consumes the character id once it applies it; any other address ends
  // the hold without a word.
  const characterIntent = { path: "/chat", mode: "character" as const, characterId: "char-7" }
  const heldTree = (destination: string, entry?: string) => (
    <MemoryRouter initialEntries={["/chat?handoff=handoff-1"]}>
      <HookHarness destination={destination} replacementEntry={entry} />
    </MemoryRouter>
  )

  it.each(["/chat?mode=character&chatId=other-chat", "/chat", "/chat?mode=character&characterId=char-8"])(
    "keeps offering a held copy while its chat opens, but not after moving to %s",
    async (elsewhere) => {
      serviceMocks.readSidepanelChatHandoff.mockResolvedValue(buildPackage({ routeIntent: characterIntent }))
      const view = render(heldTree("draft-A", "/chat?mode=character"))
      await waitFor(() => expect(screen.getByTestId("location-search").textContent).toBe("?mode=character&characterId=char-7"))
      await screen.findByRole("button", { name: "Insert" })
      // The chat page applies the character: a fresh draft, then the id leaves the address.
      view.rerender(heldTree("draft-B", "/chat?mode=character"))
      fireEvent.click(screen.getByRole("button", { name: "New fragment route" }))
      await waitFor(() => expect(screen.getByTestId("location-search").textContent).toBe("?mode=character"))
      await screen.findByRole("button", { name: "Insert" })
      const reads = serviceMocks.readSidepanelChatHandoff.mock.calls.length
      view.rerender(heldTree("draft-B", elsewhere))
      fireEvent.click(screen.getByRole("button", { name: "New fragment route" }))
      view.rerender(heldTree("other-chat", elsewhere))
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)) })
      expect(screen.queryByRole("button", { name: "Insert" })).toBeNull()
      expect(serviceMocks.readSidepanelChatHandoff.mock.calls.length).toBe(reads)
      expect(screen.getByLabelText("Composer")).toHaveValue("")
      expect(notificationApi.warning).not.toHaveBeenCalled()
    }
  )

  it("ends a held copy quietly once it expires", async () => {
    serviceMocks.readSidepanelChatHandoff
      .mockResolvedValue(null)
      .mockResolvedValueOnce(buildPackage({ routeIntent: characterIntent }))
      .mockResolvedValueOnce(buildPackage({ routeIntent: characterIntent }))
    const view = render(heldTree("draft-A"))
    await screen.findByRole("button", { name: "Insert" })
    view.rerender(heldTree("draft-B"))
    await waitFor(() => expect(serviceMocks.readSidepanelChatHandoff).toHaveBeenCalledTimes(3))
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)) })
    expect(screen.queryByRole("button", { name: "Insert" })).toBeNull()
    expect(notificationApi.warning).not.toHaveBeenCalled()
    // The hold is over: a later change in the same chat reads nothing.
    view.rerender(heldTree("draft-C"))
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)) })
    expect(serviceMocks.readSidepanelChatHandoff).toHaveBeenCalledTimes(3)
  })

  it("includes imported page context in requestOverrides.messageForModel on submit", async () => {
    const user = userEvent.setup()
    renderWithRoute(<SubmitImportHarness />)

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() =>
      expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"),
    )
    await user.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() =>
      expect(
        serviceMocks.buildSidepanelHandoffMessageForModel,
      ).toHaveBeenCalledWith("Imported draft", importedPageContext),
    )
    await waitFor(() => expect(submitHarnessSendMessage).toHaveBeenCalledOnce())
    expect(submitHarnessSendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        message: "Imported draft",
        requestOverrides: {
          messageForModel:
            "MODEL MESSAGE\nTitle: Imported article\nUser draft: Imported draft",
        },
      }),
    )
  })

  it.each(["read failure", "account retired", "new draft"])("retains imported input and context when Scene preparation meets %s", async reason => {
    let release!: (value: unknown) => void
    let reject!: (error: Error) => void
    const originalRead = sceneIO.read.getMockImplementation()!
    const held = new Promise((resolve, refuse) => { release = resolve; reject = refuse })
    sceneIO.read.mockImplementationOnce(() => held)
    renderWithRoute(<SubmitImportHarness />)
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"))
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    await waitFor(() => expect(sceneIO.read).toHaveBeenCalledOnce())
    const args = sceneIO.read.mock.calls[0][0]
    const receipt = await originalRead(args)
    await act(async () => {
      if (reason === "read failure") reject(new Error("Scene storage unavailable"))
      else {
        if (reason === "account retired") accountAbort.abort()
        else useStoreMessageOption.getState().startNewChatDraft(false)
        release(receipt)
      }
      await held.catch(() => undefined)
    })
    expect(submitHarnessSendMessage).not.toHaveBeenCalled()
    expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft")
    expect(screen.getByRole("region", { name: "Imported sidepanel context" })).toBeInTheDocument()
    if (reason === "read failure") expect(notificationApi.error).toHaveBeenCalledOnce()
    else expect(args.target.isCurrent()).toBe(false)
  })

  it("keeps a captured Scene receipt retired after a later fresh draft", async () => {
    renderWithRoute(<SubmitImportHarness />)
    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() => expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"))
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    await waitFor(() => expect(submitHarnessSendMessage).toHaveBeenCalledOnce())
    const capture = submitHarnessSendMessage.mock.calls[0][0].actorSceneSend
    expect(capture.isCurrent()).toBe(true)
    await act(async () => { accountAbort.abort(); useStoreMessageOption.getState().startNewChatDraft(false) })
    expect(capture.isCurrent()).toBe(false)
    expect(capture.scene.target.isCurrent()).toBe(false)
  })

  it("merges OpenUI request mode with imported page context request overrides", async () => {
    const user = userEvent.setup()
    const clearOpenUIRequestMode = vi.fn()
    renderWithRoute(
      <SubmitImportHarness
        submitOverrides={{
          openUIRequestMode: true,
          clearOpenUIRequestMode,
        }}
      />,
    )

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() =>
      expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"),
    )
    await user.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => expect(submitHarnessSendMessage).toHaveBeenCalledOnce())
    expect(submitHarnessSendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        message: "Imported draft",
        requestOverrides: {
          messageForModel:
            "MODEL MESSAGE\nTitle: Imported article\nUser draft: Imported draft",
          dynamicUIRequest: { renderer: "openui" },
        },
      }),
    )
    expect(clearOpenUIRequestMode).toHaveBeenCalledTimes(1)
  })

  it("sends a context-only handoff with a visible fallback prompt", async () => {
    const user = userEvent.setup()
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(
      buildPackage({ draft: { text: "" } }),
    )

    renderWithRoute(<SubmitImportHarness />)

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await screen.findByRole("region", { name: "Imported sidepanel context" })
    expect(screen.getByLabelText("Composer")).toHaveValue("")

    await user.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() =>
      expect(
        serviceMocks.buildSidepanelHandoffMessageForModel,
      ).toHaveBeenCalledWith("Summarize this page.", importedPageContext),
    )
    await waitFor(() => expect(submitHarnessSendMessage).toHaveBeenCalledOnce())
    expect(submitHarnessSendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        message: "Summarize this page.",
        requestOverrides: {
          messageForModel:
            "MODEL MESSAGE\nTitle: Imported article\nUser draft: Summarize this page.",
        },
      }),
    )
  })

  it("preserves imported page context when the send is queued", async () => {
    const user = userEvent.setup()
    const queueSubmission = vi.fn(() => ({ id: "queued-1" }))
    renderWithRoute(
      <SubmitImportHarness
        submitOverrides={{ isSending: true, queueSubmission }}
      />,
    )

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() =>
      expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"),
    )
    await user.click(screen.getByRole("button", { name: "Send" }))

    expect(queueSubmission).toHaveBeenCalledWith(
      expect.objectContaining({
        promptText: "Imported draft",
        requestOverrides: {
          messageForModel:
            "MODEL MESSAGE\nTitle: Imported article\nUser draft: Imported draft",
        },
      }),
    )
    expect(submitHarnessSendMessage).not.toHaveBeenCalled()
    expect(
      screen.queryByRole("region", { name: "Imported sidepanel context" }),
    ).not.toBeInTheDocument()
  })

  it("queues OpenUI request mode with imported page context and clears the one-shot mode", async () => {
    const user = userEvent.setup()
    const queueSubmission = vi.fn(() => ({ id: "queued-1" }))
    const clearOpenUIRequestMode = vi.fn()
    renderWithRoute(
      <SubmitImportHarness
        submitOverrides={{
          isSending: true,
          openUIRequestMode: true,
          clearOpenUIRequestMode,
          queueSubmission,
        }}
      />,
    )

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() =>
      expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"),
    )
    await user.click(screen.getByRole("button", { name: "Send" }))

    expect(queueSubmission).toHaveBeenCalledWith(
      expect.objectContaining({
        promptText: "Imported draft",
        requestOverrides: {
          messageForModel:
            "MODEL MESSAGE\nTitle: Imported article\nUser draft: Imported draft",
          dynamicUIRequest: { renderer: "openui" },
        },
      }),
    )
    expect(clearOpenUIRequestMode).toHaveBeenCalledTimes(1)
    expect(submitHarnessSendMessage).not.toHaveBeenCalled()
  })

  it("keeps imported page context when a resolved submit reports failure", async () => {
    const user = userEvent.setup()
    const sendMessage = vi.fn(async () => ({
      status: "failed" as const,
      errorMessage: "provider unavailable",
    }))
    renderWithRoute(<SubmitImportHarness submitOverrides={{ sendMessage }} />)

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await waitFor(() =>
      expect(screen.getByLabelText("Composer")).toHaveValue("Imported draft"),
    )
    await user.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => expect(sendMessage).toHaveBeenCalledTimes(1))
    expect(
      screen.getByRole("region", { name: "Imported sidepanel context" }),
    ).toBeInTheDocument()
  })

  it.each([false, true])("replays queued sidepanel context only after a successful Scene read (failure=%s)", async sceneFailure => {
    if (sceneFailure) sceneIO.read.mockRejectedValueOnce(new Error("Scene storage unavailable"))
    const queued = buildQueuedRequest({
      promptText: "Imported draft",
      sourceContext: {
        documents: [],
        isImageCommand: false,
        requestOverrides: {
          messageForModel: "MODEL MESSAGE\nUser draft: Imported draft",
        },
      },
      snapshot: {
        selectedModel: "openai:gpt-4o-mini",
        chatMode: "normal",
        webSearch: false,
        compareMode: false,
        compareSelectedModels: [],
        selectedSystemPrompt: null,
        selectedQuickPrompt: null,
        toolChoice: null,
        useOCR: false,
      },
    })
    const queueRef: { current: QueuedRequest[] } = { current: [queued] }
    const setQueuedMessages = vi.fn(
      (
        next:
          | QueuedRequest[]
          | ((prev: QueuedRequest[]) => QueuedRequest[]),
      ) => {
        queueRef.current =
          typeof next === "function" ? next(queueRef.current) : next
      },
    )
    const sendMessage = vi.fn(async () => ({ status: "submitted" as const }))

    renderHook(() =>
      usePlaygroundQueueManagement({
        historySelection,
        composerModels: [{ id: "openai:gpt-4o-mini", is_configured: true }],
        isConnectionReady: true,
        isSending: false,
        selectedModel: "openai:gpt-4o-mini",
        chatMode: "normal",
        webSearch: false,
        compareMode: false,
        compareModeActive: false,
        compareSelectedModels: [],
        selectedSystemPrompt: "",
        selectedQuickPrompt: null,
        toolChoice: "auto",
        useOCR: false,
        selectedDocuments: [],
        uploadedFiles: [],
        contextFiles: [],
        documentContext: [],
        queuedMessages: queueRef.current,
        setQueuedMessages,
        historyId: null,
        serverChatId: null,
        conversationTokenCount: 0,
        resolvedMaxContext: 100_000,
        estimateTokensForText: vi.fn(() => 1),
        characterContextTokenEstimate: 0,
        pinnedSourceTokenEstimate: 0,
        currentContextSnapshot: {},
        setLastSubmittedContext: vi.fn(),
        setSelectedModel: vi.fn(),
        setChatMode: vi.fn(),
        setWebSearch: vi.fn(),
        setCompareMode: vi.fn(),
        setCompareSelectedModels: vi.fn(),
        setSelectedSystemPrompt: vi.fn(),
        setToolChoice: vi.fn(),
        setUseOCR: vi.fn(),
        compareModelsSupportCapability: vi.fn(() => true),
        sendMessage,
        stopStreamingRequest: vi.fn(),
        form: {
          setFieldError: vi.fn(),
          reset: vi.fn(),
        },
        clearSelectedDocuments: vi.fn(),
        clearUploadedFiles: vi.fn(),
        textAreaFocus: vi.fn(),
        notificationApi,
        t,
      }),
    )

    if (sceneFailure) {
      await waitFor(() => expect(queueRef.current[0].status).toBe("blocked"))
      expect(sendMessage).not.toHaveBeenCalled()
      expect(queueRef.current).toHaveLength(1)
      expect(queueRef.current[0].promptText).toBe(queued.promptText)
      expect(queueRef.current[0].snapshot).toEqual(queued.snapshot)
      expect(queueRef.current[0].sourceContext).toEqual(queued.sourceContext)
      return
    }
    await waitFor(() => expect(sendMessage).toHaveBeenCalledTimes(1))
    expect(sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        message: "Imported draft",
        requestOverrides: expect.objectContaining({
          messageForModel: "MODEL MESSAGE\nUser draft: Imported draft",
        }),
      }),
    )
  })

  it("omits imported page context after the user removes the banner", async () => {
    const user = userEvent.setup()
    const sendMessage = vi.fn<(payload: any) => Promise<null>>(async () => null)
    const SubmitHarness = () => {
      const form = useSimpleForm({ initialValues: { message: "", image: "" } })
      const draft = form.values.message
      const setDraft = (value: string) => form.setFieldValue("message", value)
      const handoffImport = useSidepanelChatHandoffImport({
        ready: true,
        destinationKey: "owned-banner-chat",
        captureGuard: () => () => true,
        draftValue: draft,
        getDraftRevision: form.getRevision,
        setMessageValue: (value) => setDraft(value),
        notificationApi,
        t,
      })
      const { submitForm } = usePlaygroundSubmit(
        baseSubmitDeps({
          form,
          sendMessage,
          importedSidepanelContext: handoffImport.importedContext,
          clearImportedSidepanelContext: handoffImport.removeImportedContext,
        }) as any,
      )

      return (
        <div>
          <textarea aria-label="Composer" value={draft} readOnly />
          {handoffImport.conflict ? <button type="button" onClick={handoffImport.insertHandoffDraft}>Insert</button> : null}
          {handoffImport.importedContext ? (
            <SidepanelImportedContextBanner
              context={handoffImport.importedContext}
              onRemove={handoffImport.removeImportedContext}
            />
          ) : null}
          <button type="button" onClick={() => submitForm()}>
            Send
          </button>
        </div>
      )
    }

    renderWithRoute(<SubmitHarness />)

    fireEvent.click(await screen.findByRole("button", { name: "Insert" }))
    await screen.findByRole("region", { name: "Imported sidepanel context" })
    await user.click(
      screen.getByRole("button", {
        name: /remove imported context from imported article/i,
      }),
    )
    expect(
      screen.queryByRole("region", { name: "Imported sidepanel context" }),
    ).not.toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => expect(sendMessage).toHaveBeenCalledTimes(1))
    expect(sendMessage.mock.calls[0][0]).not.toHaveProperty("requestOverrides")
  })

  it("shows non-blocking feedback for expired or malformed handoffs", async () => {
    serviceMocks.readSidepanelChatHandoff.mockResolvedValue(null)

    renderWithRoute(<HookHarness initialDraft="Keep local" />)

    await waitFor(() => expect(notificationApi.warning).toHaveBeenCalled())
    expect(screen.getByLabelText("Composer")).toHaveValue("Keep local")
    expect(screen.getByTestId("location-search").textContent).toBe("")
    expect(serviceMocks.consumeSidepanelChatHandoff).not.toHaveBeenCalled()
  })
})
