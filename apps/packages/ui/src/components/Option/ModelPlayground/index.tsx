import React from "react"
import { HistorySelectionProvider, useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { formatSelectedHistory } from "@/db/dexie/helpers"
import { useStoreMessageOption } from "@/store/option"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { PanelRightClose, PanelRightOpen, Bug, FlaskConical } from "lucide-react"
import { Drawer, Tooltip } from "antd"
import { useDesktop } from "@/hooks/useMediaQuery"
import { useStorage } from "@plasmohq/storage/hook"
import { ModelPlaygroundChat } from "./ModelPlaygroundChat"
import { ParametersSidebar } from "./ParametersSidebar"
import { DebugPanel } from "./DebugPanel"
import { useMessageOption } from "@/hooks/useMessageOption"
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition"
import { useSmartScroll } from "@/hooks/useSmartScroll"
import { ScrollToLatestButton } from "@/components/Common/ScrollToLatestButton"
import {
  MODEL_PLAYGROUND_DEBUG_KEY,
  MODEL_PLAYGROUND_SIDEBAR_KEY
} from "@/utils/storage-migrations"

/**
 * ModelPlayground - Developer-focused chat interface
 *
 * Features:
 * - Compare mode (multi-model side-by-side) - always available
 * - Full model parameters panel
 * - Full RAG settings (all 30+ options)
 * - Debug panel (traces, tokens, timing)
 * - System prompt editor
 */
export const ModelPlayground: React.FC = () => (
  <HistorySelectionProvider
    storageKey="tldw-h1-playground-reference"
    onCapture={(capture) => {
      const display = formatSelectedHistory(capture)
      useStoreMessageOption.setState({ history: display.history, messages: display.messages })
    }}
  >
    <ModelPlaygroundContent />
  </HistorySelectionProvider>
)

const ModelPlaygroundContent: React.FC = () => {
  const { t } = useTranslation(["playground", "option", "common"])
  const navigate = useNavigate()
  const [sidebarOpen, setSidebarOpen] = useStorage(MODEL_PLAYGROUND_SIDEBAR_KEY, true)
  const isDesktop = useDesktop()
  const [drawerOpen, setDrawerOpen] = React.useState(false)
  const parametersOpen = isDesktop ? Boolean(sidebarOpen) : drawerOpen
  const configuration = t("playground:workspace.configuration", "Configuration")
  const panelId = React.useId()
  const parametersTrigger = React.useRef<HTMLButtonElement>(null)
  React.useEffect(() => {
    if (isDesktop) setDrawerOpen(false)
  }, [isDesktop])
  const [debugOpen, setDebugOpen] = useStorage(MODEL_PLAYGROUND_DEBUG_KEY, false)

  const draftAddress = useStoreMessageOption((state) => state.chatDraftAddress)
  React.useLayoutEffect(() => {
    const state = useStoreMessageOption.getState()
    if (!state.chatDraftAddress) state.startNewChatDraft()
  }, [draftAddress])

  const { messages, streaming } = useMessageOption({
    hydrateServerChat: true,
    forceCompareEnabled: true
  })
  const {
    containerRef,
    isAutoScrollToBottom,
    autoScrollToBottom,
    hasUnseenMessages
  } = useSmartScroll(messages, streaming, 120)

  const historySelection = useHistorySelectionContext()!
  const conversationId = useStoreMessageOption((state) => state.serverChatId || state.historyId)
  const hasConversation = Boolean(conversationId || messages.length)
  const handoffPending = hasConversation && (
    !historySelection.settingsQualified ||
    historySelection.status === "pending" ||
    !historySelection.reference ||
    Boolean(conversationId && historySelection.reference.conversation_id !== conversationId)
  )
  const handleGoToChat = async () => {
    const state = useStoreMessageOption.getState()
    const selectedId = state.serverChatId || state.historyId
    const current = historySelection.getCurrent()
    const reference = historySelection.getReference()
    const retained = Boolean(selectedId || state.messages.length)
    if (retained && (
      !current.settingsQualified || current.status === "pending" || !reference ||
      Boolean(selectedId && reference.conversation_id !== selectedId)
    )) return
    const source = captureChatDraftSource(historySelection.fence())
    const path = await historySelection.prepareExpansionPath()
    if (path && source.isCurrent() && (!retained || path !== "/chat")) navigate(path)
  }

  return (
    <div className="flex h-full flex-col bg-bg text-text">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-border bg-surface px-4 py-3">
        <div className="flex items-center gap-3">
          <FlaskConical className="h-5 w-5 text-primary" />
          <div>
            <h1 className="text-lg font-semibold text-text">
              {t("playground:workspace.title", "Model Playground")}
            </h1>
            <p className="text-xs text-text-muted">
              {t(
                "playground:workspace.subtitle",
                "Developer chat with compare mode and full controls"
              )}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Tooltip title={t("playground:workspace.toggleDebug", "Toggle debug panel")}>
            <button
              type="button"
              onClick={() => setDebugOpen(!debugOpen)}
              className={`rounded-lg p-2 transition-colors ${
                debugOpen
                  ? "bg-primary/10 text-primary"
                  : "text-text-muted hover:bg-surface2 hover:text-text"
              }`}
              aria-pressed={debugOpen}
            >
              <Bug className="h-4 w-4" />
            </button>
          </Tooltip>
          <Tooltip
            title={
              parametersOpen
                ? t("playground:workspace.hideSidebar", "Hide sidebar")
                : t("playground:workspace.showSidebar", "Show sidebar")
            }
          >
            <button
              type="button"
              onClick={() => {
                if (isDesktop) void setSidebarOpen(!sidebarOpen)
                else setDrawerOpen(!drawerOpen)
              }}
              className="rounded-lg p-2 text-text-muted transition-colors hover:bg-surface2 hover:text-text focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary"
              ref={parametersTrigger}
              aria-label={t("playground:workspace.modelParams", "Model Parameters")}
              aria-expanded={parametersOpen}
              aria-haspopup={isDesktop ? undefined : "dialog"}
              aria-controls={parametersOpen ? panelId : undefined}
            >
              {parametersOpen ? (
                <PanelRightClose className="h-4 w-4" />
              ) : (
                <PanelRightOpen className="h-4 w-4" />
              )}
            </button>
          </Tooltip>
          <button
            type="button"
            onClick={handleGoToChat}
            disabled={handoffPending}
            aria-busy={handoffPending}
            title={handoffPending ? t("common:loading", "Loading...") : undefined}
            className="ml-2 rounded-lg border border-border bg-surface px-3 py-1.5 text-sm font-medium text-text transition hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {t("playground:workspace.goToSimpleChat", "Simple Chat")}
          </button>
        </div>
      </div>

      {/* Main content */}
      <div className="flex min-h-0 flex-1">
        {/* Chat area */}
        <div className="relative flex min-w-0 flex-1 flex-col">
          <div
            ref={containerRef}
            role="log"
            aria-live="polite"
            aria-relevant="additions"
            aria-label={t("playground:aria.chatTranscript", "Chat messages")}
            className="custom-scrollbar flex-1 min-h-0 w-full overflow-x-hidden overflow-y-auto px-4"
          >
            <div className="mx-auto w-full max-w-4xl pb-6">
              <ModelPlaygroundChat />
            </div>
          </div>
          {/* Scroll to bottom button */}
          {!isAutoScrollToBottom && messages.length > 0 && (
            <ScrollToLatestButton
              onClick={() => autoScrollToBottom()}
              replyInProgress={streaming}
              hasUnseenMessages={hasUnseenMessages}
              className="absolute bottom-24 right-4"
            />
          )}
        </div>

        {/* Right sidebar - Parameters */}
        {isDesktop && sidebarOpen && (
          <aside id={panelId} aria-label={configuration} className="w-80 shrink-0 border-l border-border bg-surface">
            <ParametersSidebar />
          </aside>
        )}
        {!isDesktop && (
          <Drawer
            title={configuration}
            placement="right"
            size="min(100vw, 24rem)"
            open={drawerOpen}
            onClose={() => {
              setDrawerOpen(false)
              requestAnimationFrame(() => parametersTrigger.current?.focus({ preventScroll: true }))
            }}
            focusable={{ focusTriggerAfterClose: false }}
            styles={{ body: { padding: 0 } }}
            destroyOnHidden
          >
            <div id={panelId} className="h-full">
              <ParametersSidebar showHeading={false} />
            </div>
          </Drawer>
        )}
      </div>

      {/* Debug panel - bottom drawer */}
      {debugOpen && (
        <div className="h-64 shrink-0 border-t border-border bg-surface">
          <DebugPanel onClose={() => setDebugOpen(false)} />
        </div>
      )}
    </div>
  )
}

export default ModelPlayground
