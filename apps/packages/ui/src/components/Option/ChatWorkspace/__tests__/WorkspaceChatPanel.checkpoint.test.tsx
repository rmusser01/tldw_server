import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import type { HistoryTurnRecovery } from "@/db/dexie/types"
import type { useMessageOption } from "@/hooks/useMessageOption"
import type { Message } from "@/store/option"
import type { MessageRecoveryAction } from "@/components/Common/Playground/Message"
import type { HistorySelectionController } from "@/hooks/chat/useHistorySelection"
import type { EffectiveWorkspaceAssistantDefault } from "@/types/workspace"
import type { ChatWorkspaceRuntimeState, StagedWorkspaceSource } from "../types"

type SubmitPayload = Parameters<ReturnType<typeof useMessageOption>["onSubmit"]>[0]

const uuid = "00000000-0000-4000-8000-000000000001"
const state = vi.hoisted(() => ({
  onSubmit: vi.fn(), inspectRecovery: vi.fn(), referenceId: "reference-A",
  ownerKey: "native-A", conversationId: "chat-A" as string | null, messages: [] as Message[],
  recoveries: [] as Array<{ turn: HistoryTurnRecovery }>, temporaryChat: false,
  checkpointActive: true, restoring: false,
  restoreError: null as string | null,
  selectionStatus: "ready" as HistorySelectionController["status"],
  selectionError: null as string | null,
  selectedAssistant: null as { kind: "persona" | "character"; id: string; name: string } | null,
  selectedAssistantSource: "explicit" as "explicit" | "workspace"
}))
const turn: HistoryTurnRecovery = {
  persistence: "server", logical_user_message_id: uuid,
  operation_id: "old-operation", owner_key: "native-A", conversation_id: "chat-A",
  origin_view: {
    owner_key: "native-A", conversation_id: "chat-A", view_session_id: "expired-view",
    selection_revision: 1, interpretation: { kind: "parent_graph_v1" }, cursor: { kind: "empty" }
  },
  selection_digest: "a".repeat(64), request_context_digest: "b".repeat(64),
  created_at: 1, input_text: "Original recovered question", input_images: [], result_text: "", state: "unknown"
}
const admission = {
  version: 1 as const, owner_key: "native-A", conversation_id: "chat-A",
  input_message_id: "saved-user", input_message_revision: "1", selection_digest: "a".repeat(64)
}
const finalizedSelection = {
  version: 1 as const, owner_key: "native-A", conversation_id: "chat-A",
  interpretation: { kind: "parent_graph_v1" as const }, cursor: { kind: "empty" as const },
  selection_revision: 1, purpose: "send" as const, messages: [],
  fences: { conversation: "1", history: "1", settings: "1" },
  storage_context_digest: "c".repeat(64), request_context_digest: "b".repeat(64),
  selection_digest: "a".repeat(64)
}
vi.mock("@/hooks/chat/useWorkspaceChatCheckpoint", () => ({
  useWorkspaceChatCheckpoint: (options: { setDraft: (value: string) => void }) => ({
    active: state.checkpointActive, restoring: state.restoring, setDraft: options.setDraft, referenceId: state.referenceId,
    restoreError: state.restoreError,
    controller: {
      status: state.selectionStatus, error: state.selectionError, settingsQualified: true, recoveries: state.recoveries,
      inspectRecovery: state.inspectRecovery,
      owner: { kind: "native", owner_key: state.ownerKey, conversation_id: state.conversationId, validate_lease: () => true },
      getCurrent: () => ({ status: state.selectionStatus, error: state.selectionError, owner: { kind: "native", validate_lease: () => true } }),
      getReference: () => state.conversationId ? { owner_key: state.ownerKey, conversation_id: state.conversationId } : null
    }
  })
}))
vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    messages: state.messages, history: [], historyId: null, serverChatId: state.conversationId, temporaryChat: state.temporaryChat,
    onSubmit: state.onSubmit, streaming: false, isLoading: false, isProcessing: false,
    selectedModel: "test-model", selectedAssistant: state.selectedAssistant, selectedAssistantSource: state.selectedAssistantSource,
    serverChatAssistantKind: null, serverChatAssistantId: null,
    serverChatLoadState: state.conversationId ? "ready" : "idle", serverChatLoadError: null,
    setMessages: vi.fn(), stopStreamingRequest: vi.fn()
  })
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({ config: { serverUrl: "http://owner.test", authMode: "multi-user", authSource: "manual" }, userId: 1 })
}))
vi.mock("@/services/tldw-server", () => ({ fetchChatModels: async () => [] }))
vi.mock("@/services/chat-macros", () => ({ cancelChatMacroRun: vi.fn() }))
vi.mock("@/store/model", () => ({ useStoreChatModelSettings: () => ({ apiProvider: "openai" }) }))
vi.mock("@/hooks/useSetting", () => ({ useSetting: () => [undefined] }))
vi.mock("@/hooks/useDarkmode", () => ({ useDarkModeStore: (select: (value: { mode: string }) => unknown) => select({ mode: "light" }) }))
vi.mock("../MacroRunDetailDrawer", () => ({ MacroRunDetailDrawer: () => null }))
vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: ({ message, recoveryActions }: { message: string; recoveryActions: MessageRecoveryAction[] }) => (
    <article>
      {message}
      {recoveryActions.map((action) => (
        <button key={action.id} onClick={action.onClick} disabled={action.disabled}>{action.label}</button>
      ))}
    </article>
  )
}))

import { WorkspaceChatPanel } from "../WorkspaceChatPanel"
import { InspectorRail } from "../InspectorRail"
import { WorkspaceStatusStrip } from "../WorkspaceStatusStrip"

beforeEach(() => {
  state.onSubmit.mockReset().mockResolvedValue({ status: "submitted" })
  state.referenceId = "reference-A"
  state.ownerKey = "native-A"
  state.conversationId = "chat-A"
  state.messages = []
  state.temporaryChat = false
  state.checkpointActive = true
  state.restoring = false
  state.restoreError = null
  state.selectionStatus = "ready"
  state.selectionError = null
  state.selectedAssistant = null
  state.selectedAssistantSource = "explicit"
  state.recoveries = [{ turn }]
  state.inspectRecovery.mockReset().mockResolvedValue(undefined)
  turn.input_text = "Original recovered question"
  turn.logical_user_message_id = uuid
  turn.admission = admission
  turn.finalized_selection = finalizedSelection
  turn.state = "accepted_unsent"
})
const props = { workspaceId: "workspace-A", workspaceReady: true, stagedSources: [], backendAvailable: true, onClearStagedSources: () => {} }

const stagedSource: StagedWorkspaceSource = {
  sourceId: "source-1", mediaId: 101, title: "Operator Notes", type: "document",
  scopeLabel: "Workspace A", availability: "ready"
}

function RuntimeSurface({ stagedSources = [] }: { stagedSources?: StagedWorkspaceSource[] }) {
  const [runtime, setRuntime] = React.useState<ChatWorkspaceRuntimeState>({
    backendAvailable: true, streaming: false, selectedModelLabel: "test-model",
    hasModelSelected: true, selectedPersonaLabel: null, assistantSource: "none"
  })
  return <>
    <WorkspaceChatPanel {...props} stagedSources={stagedSources} onRuntimeStateChange={setRuntime} />
    <InspectorRail {...runtime} workspaceReady scopeLabel="Workspace A"
      stagedSourceCount={stagedSources.length} stagedSources={stagedSources} />
    <WorkspaceStatusStrip {...runtime} workspaceReady stagedSourceCount={stagedSources.length} />
  </>
}

function expectRailStatus(label: string) {
  expect(within(screen.getByLabelText("Chat workspace status")).getByRole("status")).toHaveTextContent(label)
  expect(within(screen.getByRole("complementary", { name: "Chat workspace inspector" })).getByText(label)).toBeInTheDocument()
}

it.each(["unknown", "accepted_unsent", "generated_unsaved"] as const)(
  "shows %s on the first send only to the owning account even without local messages", async (outcome) => {
  state.conversationId = null
  state.recoveries = []
  state.onSubmit.mockImplementationOnce(async (request: SubmitPayload) => {
    const durable = request.requestOverrides?.tldwTurn
    if (!durable || typeof durable !== "object" || !("user_message_id" in durable) ||
      typeof durable.user_message_id !== "string") throw new Error("Expected a durable input")
    state.conversationId = "chat-A"
    state.recoveries = [{ turn: {
      ...turn, state: outcome, admission: outcome === "unknown" ? undefined : admission,
      input_text: request.message, result_text: outcome === "generated_unsaved" ? "Partial answer" : "",
      logical_user_message_id: durable.user_message_id
    } }]
    return outcome === "unknown"
      ? { status: "failed", errorMessage: "Response outcome unknown" }
      : { status: "skipped", reason: "Request cancelled" }
  })
  const { rerender } = render(<RuntimeSurface />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "First send" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await screen.findByText("Verify the saved outcome in conversation history before trying again.")
  expectRailStatus(outcome === "unknown" ? "Send failed" : "Review saved outcome")
  expect(screen.getByRole("textbox")).toHaveValue("First send")
  state.ownerKey = "native-B"
  rerender(<RuntimeSurface />)
  await waitFor(() => expectRailStatus("Ready"))
  expect(state.onSubmit).toHaveBeenCalledTimes(1)
})

it("blocks typed and staged sends for a checkpoint restoration error even with an idle controller", () => {
  state.conversationId = null
  state.recoveries = []
  state.selectionStatus = "idle"
  const surface = render(<RuntimeSurface stagedSources={[stagedSource]} />)
  fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), { target: { value: "Retained draft" } })
  state.restoreError = "Workspace chat restoration failed"
  surface.rerender(<RuntimeSurface stagedSources={[stagedSource]} />)
  expectRailStatus("Chat history unavailable")
  expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled()
  expect(screen.getByRole("button", { name: "Send with staged context" })).toBeDisabled()
  fireEvent.submit(screen.getByRole("textbox", { name: "Chat workspace message" }).closest("form")!)
  expect(state.onSubmit).not.toHaveBeenCalled()
  expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("Retained draft")
  state.restoreError = null
  surface.rerender(<RuntimeSurface stagedSources={[stagedSource]} />)
  expectRailStatus("Ready")
  expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled()
  expect(screen.getByRole("button", { name: "Send with staged context" })).toBeEnabled()
  expect(state.onSubmit).not.toHaveBeenCalled()
})

it.each([
  ["unsupported_history_capability", "invalid_history_reference"],
  ["error", "history_selection_failed"],
  ["legacy_review_required", "legacy_projection_required"],
  ["stale_selection", "stale_bookmark"],
  ["invalid_history", null]
] as const)("checkpoint readiness blocks typed and staged sends for %s after restoration settles", (status, error) => {
  state.conversationId = null
  state.recoveries = []
  state.restoring = true
  state.selectionStatus = "loading"
  const surface = render(<RuntimeSurface stagedSources={[stagedSource]} />)
  fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), { target: { value: "Retained draft" } })
  expectRailStatus("Loading chat history")

  state.restoring = false
  state.selectionStatus = status
  state.selectionError = error
  surface.rerender(<RuntimeSurface stagedSources={[stagedSource]} />)

  expectRailStatus("Chat history unavailable")
  expect(screen.queryByText("Ready")).not.toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled()
  expect(screen.getByRole("button", { name: "Send with staged context" })).toBeDisabled()
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))
  fireEvent.submit(screen.getByRole("textbox", { name: "Chat workspace message" }).closest("form")!)
  expect(state.onSubmit).not.toHaveBeenCalled()
  expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("Retained draft")

  state.selectionStatus = "ready"
  state.selectionError = null
  state.conversationId = "chat-A"
  surface.rerender(<RuntimeSurface stagedSources={[stagedSource]} />)
  expectRailStatus("Ready")
  expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled()
  expect(screen.getByRole("button", { name: "Send with staged context" })).toBeEnabled()
  expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("Retained draft")
  expect(state.onSubmit).not.toHaveBeenCalled()
})

it.each(["loading", "pending", "pending_unknown"] as const)("checkpoint readiness waits for active %s even without a server-loader request", (status) => {
  state.conversationId = null
  state.recoveries = []
  state.selectionStatus = status
  state.selectionError = status === "pending_unknown" ? "confirmation_outcome_unknown" : null
  render(<RuntimeSurface stagedSources={[stagedSource]} />)
  fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), { target: { value: "Retained draft" } })
  expectRailStatus("Loading chat history")
  expect(screen.queryByText("Ready")).not.toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled()
  expect(screen.getByRole("button", { name: "Send with staged context" })).toBeDisabled()
  expect(state.onSubmit).not.toHaveBeenCalled()
})

it("checkpoint readiness preserves Ready for an empty new chat with an idle controller", () => {
  state.conversationId = null
  state.recoveries = []
  state.selectionStatus = "idle"
  render(<RuntimeSurface stagedSources={[stagedSource]} />)
  expectRailStatus("Ready")
  expect(screen.getByRole("button", { name: "Send with staged context" })).toBeEnabled()
  fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), { target: { value: "New question" } })
  expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled()
  expect(state.onSubmit).not.toHaveBeenCalled()
})

it("checkpoint readiness ignores controller state when the checkpoint is inactive", () => {
  state.checkpointActive = false
  state.conversationId = null
  state.recoveries = []
  state.selectionStatus = "unsupported_history_capability"
  state.selectionError = "invalid_history_reference"
  render(<RuntimeSurface stagedSources={[stagedSource]} />)
  expectRailStatus("Ready")
  expect(screen.getByRole("button", { name: "Send with staged context" })).toBeEnabled()
  expect(state.onSubmit).not.toHaveBeenCalled()
})

it("keeps retained recovery controls in the transcript scroller outside the composer", () => {
  render(<WorkspaceChatPanel {...props} />)
  const scroller = screen.getByRole("button", { name: "Reprepare input" }).closest(".overflow-y-auto")
  expect(scroller).toHaveClass("min-h-0", "flex-1")
  expect(scroller).not.toContainElement(screen.getByRole("textbox", { name: "Chat workspace message" }))
})

it("explicit reprepare fills only the draft and reuses logical UUID on the next explicit Send", async () => {
  render(<WorkspaceChatPanel {...props} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("Original recovered question")
  expect(state.onSubmit).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalled())
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn).toEqual({ user_message_id: uuid })
})

it("reprepare cannot copy another owner's recovery draft or UUID", () => {
  state.ownerKey = "other-owner"
  render(<WorkspaceChatPanel {...props} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("")
  expect(state.onSubmit).not.toHaveBeenCalled()
})

it("New Chat retires the pending reprepare UUID", async () => {
  const surface = render(<WorkspaceChatPanel {...props} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  state.referenceId = "new-chat"
  surface.rerender(<WorkspaceChatPanel {...props} />)
  fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), { target: { value: "New question" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalled())
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn.user_message_id).not.toBe(uuid)
})

it("CP-F2 staged insertion retires the recovery UUID without changing its prior recovery", async () => {
  const prior = structuredClone(turn)
  render(<WorkspaceChatPanel {...props} stagedSources={[{
    sourceId: "source-1", mediaId: 101, title: "Operator Notes", type: "document",
    scopeLabel: "Default workspace", availability: "ready"
  }]} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  fireEvent.click(screen.getByRole("button", { name: "Insert context summary" }))
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalledTimes(1))
  expect(state.onSubmit.mock.calls[0][0].message).not.toBe(turn.input_text)
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn.user_message_id).not.toBe(uuid)
  expect(turn).toEqual(prior)
})

it("CP-F2 direct typing retires the recovery UUID", async () => {
  render(<WorkspaceChatPanel {...props} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), { target: { value: "Changed input" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalledTimes(1))
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn.user_message_id).not.toBe(uuid)
})

it("CP-F2 direct fallback context changes the logical input identity", async () => {
  const prior = structuredClone(turn)
  render(<WorkspaceChatPanel {...props} stagedSources={[{
    sourceId: "source-1", mediaId: null, title: "Operator Notes", type: "document",
    scopeLabel: "Default workspace", availability: "unavailable"
  }]} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalledTimes(1))
  expect(state.onSubmit.mock.calls[0][0].message).toContain("Context sources:")
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn.user_message_id).not.toBe(uuid)
  expect(turn).toEqual(prior)
})

it("CP-F2 final user-text trimming cannot reuse a different recovery input", async () => {
  turn.input_text = "  Original recovered question  "
  render(<WorkspaceChatPanel {...props} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalledTimes(1))
  expect(state.onSubmit.mock.calls[0][0].message).toBe("Original recovered question")
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn.user_message_id).not.toBe(uuid)
})

it("CP-F2 ready request-local evidence preserves unchanged recovery input and identity", async () => {
  const prior = structuredClone(turn)
  render(<WorkspaceChatPanel {...props} stagedSources={[{
    sourceId: "source-1", mediaId: 101, title: "Operator Notes", type: "document",
    scopeLabel: "Default workspace", availability: "ready"
  }]} />)
  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalledTimes(1))
  expect(state.onSubmit.mock.calls[0][0].message).toBe(turn.input_text)
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn.user_message_id).toBe(uuid)
  expect(turn).toEqual(prior)
})

it.each([
  { admitted: true, assistantRow: false },
  { admitted: true, assistantRow: true },
  { admitted: false, assistantRow: false }
])("uses protected recovery after a selected durable failure (%j)", async ({ admitted, assistantRow }) => {
  state.recoveries = []
  state.onSubmit.mockImplementationOnce(async (request: SubmitPayload) => {
    const durableTurn = request.requestOverrides?.tldwTurn
    if (!durableTurn || typeof durableTurn !== "object" || !("user_message_id" in durableTurn) ||
      typeof durableTurn.user_message_id !== "string") throw new Error("Expected selected durable turn ID")
    turn.input_text = request.message
    turn.logical_user_message_id = durableTurn.user_message_id
    turn.admission = admitted ? admission : undefined
    turn.state = admitted ? "accepted_unsent" : "unknown"
    state.recoveries = [{ turn }]
    state.messages = admitted ? [{ id: "saved-user", isBot: false, message: request.message, name: "You", sources: [] }] : []
    if (assistantRow) state.messages.push({
      id: "partial-assistant", isBot: true, message: "Partial answer", parentMessageId: "saved-user", name: "Assistant", sources: []
    })
    return { status: "failed", errorMessage: "Response outcome unknown" }
  })
  render(<WorkspaceChatPanel {...props} />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Original question" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await screen.findByRole("alert")

  expect(screen.queryByRole("button", { name: "Retry same model" })).not.toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Switch model" })).not.toBeInTheDocument()
  expect(screen.queryByRole("combobox", { name: "Retry model" })).not.toBeInTheDocument()
  expect(screen.getByText("Original question", { selector: "pre" })).toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Verify saved outcome" }))
  expect(state.inspectRecovery).toHaveBeenCalledWith(state.recoveries[0])
  expect(state.onSubmit).toHaveBeenCalledTimes(1)

  if (admitted) {
    fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
    expect(screen.getByRole("textbox")).toHaveValue("Original question")
    expect(state.onSubmit).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))
    await waitFor(() => expect(state.onSubmit).toHaveBeenCalledTimes(2))
    expect(state.onSubmit.mock.calls[1][0]).toMatchObject({
      message: "Original question", requestOverrides: { tldwTurn: state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn }
    })
    expect(state.onSubmit.mock.calls[1][0].isRegenerate).not.toBe(true)
  } else {
    expect(screen.queryByRole("button", { name: "Reprepare input" })).not.toBeInTheDocument()
    expect(turn.state).toBe("unknown")
    expect(turn.admission).toBeUndefined()
  }
})

it("keeps legacy recovery available for a temporary chat without a durable turn", async () => {
  state.temporaryChat = true
  state.recoveries = []
  state.onSubmit.mockResolvedValueOnce({ status: "failed", errorMessage: "Provider unavailable" })
  render(<WorkspaceChatPanel {...props} />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Temporary question" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await screen.findByRole("alert")
  expect(state.onSubmit.mock.calls[0][0].requestOverrides.tldwTurn).toBeUndefined()
  expect(screen.getByRole("button", { name: "Switch model" })).toBeEnabled()
  fireEvent.click(screen.getByRole("button", { name: "Retry same model" }))
  await waitFor(() => expect(state.onSubmit).toHaveBeenCalledTimes(2))
  expect(state.onSubmit.mock.calls[1][0].requestOverrides.tldwTurn).toBeUndefined()
})

it("transitions unknown recovery to review when admission is verified and clears Turn 2+ sendError when recovery resolves", async () => {
  state.conversationId = "chat-A"
  state.messages = [{ id: "prior-user", isBot: false, message: "Earlier turn", name: "You", sources: [] }]
  state.recoveries = []
  let activeTurnId = ""
  state.onSubmit.mockImplementationOnce(async (request: SubmitPayload) => {
    const durable = request.requestOverrides?.tldwTurn
    if (!durable || typeof durable !== "object" || !("user_message_id" in durable) ||
      typeof durable.user_message_id !== "string") throw new Error("Expected durable turn ID")
    activeTurnId = durable.user_message_id
    state.recoveries = [{
      turn: {
        ...turn,
        state: "unknown",
        admission: undefined,
        input_text: request.message,
        logical_user_message_id: activeTurnId
      }
    }]
    return { status: "failed", errorMessage: "Response outcome unknown" }
  })
  const { rerender } = render(<RuntimeSurface />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Follow-up turn" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await screen.findByText("Verify the saved outcome in conversation history before trying again.")
  expectRailStatus("Send failed")

  // Verify saved outcome installs admission while keeping turn.state === "unknown"
  state.recoveries = [{
    turn: {
      ...turn,
      state: "unknown",
      admission,
      input_text: "Follow-up turn",
      logical_user_message_id: activeTurnId
    }
  }]
  rerender(<RuntimeSurface />)
  await waitFor(() => expectRailStatus("Review saved outcome"))

  // Resolving/dismissing the owned recovery must clear sendError and return rails to Ready
  state.recoveries = []
  rerender(<RuntimeSurface />)
  await waitFor(() => expectRailStatus("Ready"))
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})

it("clears Turn 2+ sendError when ownerKey switches away from the failed recovery", async () => {
  state.conversationId = "chat-A"
  state.messages = [{ id: "prior-user", isBot: false, message: "Earlier turn", name: "You", sources: [] }]
  state.recoveries = []
  state.onSubmit.mockImplementationOnce(async (request: SubmitPayload) => {
    const durable = request.requestOverrides?.tldwTurn
    if (!durable || typeof durable !== "object" || !("user_message_id" in durable) ||
      typeof durable.user_message_id !== "string") throw new Error("Expected durable turn ID")
    state.recoveries = [{
      turn: {
        ...turn,
        state: "unknown",
        admission: undefined,
        input_text: request.message,
        logical_user_message_id: durable.user_message_id
      }
    }]
    return { status: "failed", errorMessage: "Response outcome unknown" }
  })
  const { rerender } = render(<RuntimeSurface />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Follow-up turn" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await screen.findByRole("alert")
  expectRailStatus("Send failed")

  state.ownerKey = "native-B"
  rerender(<RuntimeSurface />)
  await waitFor(() => expectRailStatus("Ready"))
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})

it("preserves a new sendError when repreparing and resending the same logical turn ID clears the old recovery", async () => {
  state.conversationId = "chat-A"
  state.messages = [{ id: "prior-user", isBot: false, message: "Earlier turn", name: "You", sources: [] }]
  state.recoveries = []
  let activeTurnId = ""
  state.onSubmit.mockImplementationOnce(async (request: SubmitPayload) => {
    const durable = request.requestOverrides?.tldwTurn
    if (!durable || typeof durable !== "object" || !("user_message_id" in durable) ||
      typeof durable.user_message_id !== "string") throw new Error("Expected durable turn ID")
    activeTurnId = durable.user_message_id
    state.recoveries = [{
      turn: {
        ...turn,
        state: "unknown",
        admission,
        input_text: request.message,
        logical_user_message_id: activeTurnId
      }
    }]
    return { status: "failed", errorMessage: "Response outcome unknown" }
  })
  const { rerender } = render(<RuntimeSurface />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Follow-up turn" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  await screen.findByRole("alert")
  rerender(<RuntimeSurface />)
  await waitFor(() => expectRailStatus("Review saved outcome"))

  fireEvent.click(screen.getByRole("button", { name: "Reprepare input" }))
  expect(screen.getByRole("textbox")).toHaveValue("Follow-up turn")
  state.onSubmit.mockImplementationOnce(async (request: SubmitPayload) => {
    expect(request.requestOverrides?.tldwTurn).toEqual({ user_message_id: activeTurnId })
    state.recoveries = []
    return {
      status: "failed",
      errorMessage: "stale_selection",
      recoveryMessage: "Refresh conversation history before sending again."
    }
  })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Refresh conversation history before sending again."
  )
  rerender(<RuntimeSurface />)
  await waitFor(() =>
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Refresh conversation history before sending again."
    )
  )
  expectRailStatus("Send failed")
})

it("directs inherited workspace persona refusals to Research Workspace and avoids leaking raw preflight codes", async () => {
  const inheritedDefault: EffectiveWorkspaceAssistantDefault = {
    status: "available",
    source: "workspace",
    assistantKind: "persona",
    assistantId: "persona-1",
    label: "Research Guide",
    personaMemoryMode: null,
    degradedReason: null
  }
  state.selectedAssistant = { kind: "persona", id: "persona-1", name: "Research Guide" }
  state.selectedAssistantSource = "workspace"
  state.recoveries = []
  state.onSubmit.mockResolvedValueOnce({
    status: "failed",
    errorMessage: "native_history_persona_unsupported",
    recoveryMessage: "Persona conversations are not supported in native history."
  })
  const { rerender } = render(<WorkspaceChatPanel {...props} effectiveAssistantDefault={inheritedDefault} />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Inherited persona test" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "This saved chat cannot send with the workspace's default assistant. Review Default assistant in Research Workspace and try again."
  )

  state.selectedAssistant = { kind: "character", id: "char-1", name: "Tracked Character" }
  state.selectedAssistantSource = "explicit"
  state.onSubmit.mockResolvedValueOnce({ status: "failed", errorMessage: "native_history_saved_character_required" })
  rerender(<WorkspaceChatPanel {...props} />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Tracked character test" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "This saved chat cannot send with the current selection. Clear the assistant in Chat and try again."
  )

  state.selectedAssistant = null
  state.onSubmit.mockResolvedValueOnce({
    status: "failed",
    errorMessage: "stale_selection",
    recoveryMessage: "Refresh conversation history before sending again."
  })
  rerender(<WorkspaceChatPanel {...props} />)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Preflight code test" } })
  fireEvent.click(screen.getByRole("button", { name: "Send message" }))
  expect(await screen.findByRole("alert")).toHaveTextContent("Refresh conversation history before sending again.")
})
