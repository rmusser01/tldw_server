import { RouteLeaveActions } from "@/context/route-leave-actions"
import { normalizeRoutePath } from "@/routes/route-path-normalization"
import React from "react"
import { useLocation, useNavigate } from "react-router-dom"
import { captureChatDraftSource, confirmTemporaryChatDiscard } from "./chat-draft-transition"
import { Modal } from "antd"
import { shallow } from "zustand/shallow"
import { useStorage } from "@plasmohq/storage/hook"
import { useChatBaseState } from "@/hooks/chat/useChatBaseState"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { focusTextArea } from "@/hooks/utils/messageHelpers"
import { useStoreMessageOption } from "@/store/option"
import { chatToolStateOwned } from "@/utils/chat-tool-state"
import { useStoreMessage } from "@/store"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { useStoreChatModelSettings } from "@/store/model"
import { cleanupAntOverlays } from "@/utils/cleanup-ant-overlays"
import { requestSettingsNavigation } from "@/utils/settings-return"
import { updatePageTitle } from "@/utils/update-page-title"
import { dispatchChatRouteReplacement } from "@/utils/character-chat-mode-intent"
import { generateWorkspaceId, useWorkspaceStore } from "@/store/workspace"
import { CHAT_WORKSPACE_PATH, RESEARCH_WORKSPACE_PATH } from "@/routes/route-paths"
import { withoutNotePins } from "@/utils/note-pins"
import { planServerChatNavigation } from "@/hooks/chat/server-chat-route"

type UseClearChatOptions = {
  fromAddress?: boolean
  textareaRef?: React.RefObject<HTMLTextAreaElement | null>
}

type ResettableChatBase = {
  setMessages: (messagesOrUpdater: unknown) => void
  setHistory: (historyOrUpdater: unknown) => void
  setHistoryId: (
    historyId: string | null,
    options?: { preserveServerChatId?: boolean }
  ) => void
  setIsFirstMessage: (isFirstMessage: boolean) => void
  setIsLoading: (isLoading: boolean) => void
  setIsProcessing: (isProcessing: boolean) => void
  setStreaming: (streaming: boolean) => void
}

export const useClearChat = ({ textareaRef, fromAddress = false }: UseClearChatOptions = {}) => {
  const leaveScope = React.useContext(RouteLeaveActions)
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const historySelection = useHistorySelectionContext()
  const resetHistorySelection = historySelection?.reset
  const captureSelectionFence = historySelection?.fence
  const currentChatModelSettings = useStoreChatModelSettings()
  const [defaultInternetSearchOn] = useStorage("defaultInternetSearchOn", false)

  const primaryBase = useChatBaseState(useStoreMessageOption)
  const secondaryBase = useChatBaseState(useStoreMessage)
  const resolveClearChatPath = React.useCallback(() => {
    if (typeof window !== "undefined") {
      const hostPath = window.location.pathname.toLowerCase()
      if (hostPath.endsWith("sidepanel.html")) {
        return "/"
      }
    }
    return "/chat"
  }, [])
  const {
    setServerChatId,
    setServerChatVersion,
    setContextFiles,
    setDocumentContext,
    setUploadedFiles,
    setFileRetrievalEnabled,
    setActionInfo,
    setRagMediaIds,
    setRagSearchMode,
    setRagTopK,
    setRagEnableGeneration,
    setRagEnableCitations,
    setRagSources,
    clearQueuedMessages,
    setCompareMode,
    setCompareSelectedModels,
    clearReplyTarget,
    setWebSearch
  } = useStoreMessageOption(
    (state) => ({
      setServerChatId: state.setServerChatId,
      setServerChatVersion: state.setServerChatVersion,
      setContextFiles: state.setContextFiles,
      setDocumentContext: state.setDocumentContext,
      setUploadedFiles: state.setUploadedFiles,
      setFileRetrievalEnabled: state.setFileRetrievalEnabled,
      setActionInfo: state.setActionInfo,
      setRagMediaIds: state.setRagMediaIds,
      setRagSearchMode: state.setRagSearchMode,
      setRagTopK: state.setRagTopK,
      setRagEnableGeneration: state.setRagEnableGeneration,
      setRagEnableCitations: state.setRagEnableCitations,
      setRagSources: state.setRagSources,
      clearQueuedMessages: state.clearQueuedMessages,
      setCompareMode: state.setCompareMode,
      setCompareSelectedModels: state.setCompareSelectedModels,
      clearReplyTarget: state.clearReplyTarget,
      setWebSearch: state.setWebSearch
    }),
    shallow
  )

  const resetChat = React.useCallback((destination: string, navigationStarted: boolean) => {
    const workspace = pathname === CHAT_WORKSPACE_PATH || pathname === RESEARCH_WORKSPACE_PATH
      ? useWorkspaceStore.getState() : null
    const workspaceId = workspace?.workspaceId
    const referenceId = workspace?.workspaceChatReferenceId
    useStoreMessageOption.getState().startNewChatDraft()
    resetHistorySelection?.()
    const current = useStoreMessageOption.getState()
    dispatchChatRouteReplacement({
      serverChatId: current.serverChatId,
      historyId: current.historyId,
      restoreRevision: usePlaygroundSessionStore.getState().restoreRevision
    })
    if (typeof window !== "undefined") {
      Modal.destroyAll()
      cleanupAntOverlays()
    }
    // New chat is a navigation of its own: Back returns to the chat it left (#3119).
    if (!fromAddress && !navigationStarted) {
      const target = destination === "/chat" ? planServerChatNavigation(null) : { to: destination, replace: false }
      if (target.replace) navigate(target.to, { replace: true })
      else navigate(target.to)
    }
    if (workspaceId && referenceId) {
      useWorkspaceStore.setState(state => state.workspaceId === workspaceId && state.workspaceChatReferenceId === referenceId
        ? { workspaceChatReferenceId: generateWorkspaceId() } : state)
    }
    const resetBaseState = (base: ResettableChatBase) => {
      base.setMessages([])
      base.setHistory([])
      base.setHistoryId(null)
      base.setIsFirstMessage(true)
      base.setIsLoading(false)
      base.setIsProcessing(false)
      base.setStreaming(false)
    }
    resetBaseState(primaryBase)
    resetBaseState(secondaryBase)
    setServerChatId(null)
    setServerChatVersion(null)
    setContextFiles([])
    updatePageTitle()
    currentChatModelSettings.reset(useStoreChatModelSettings.getState().apiProvider)
    if (chatToolStateOwned()) {
      // /chat: a new chat starts from the defaults, not from the chat it left.
      setWebSearch(Boolean(defaultInternetSearchOn))
      useStoreMessageOption.getState().setToolChoice("none")
      useStoreMessageOption.getState().setSelectedSystemPrompt(null)
    } else if (defaultInternetSearchOn) {
      setWebSearch(true)
    }
    focusTextArea(textareaRef)
    setDocumentContext(null)
    setUploadedFiles([])
    setFileRetrievalEnabled(false)
    setActionInfo(null)
    setRagMediaIds(null)
    setRagSearchMode("hybrid")
    setRagTopK(null)
    setRagEnableGeneration(false)
    setRagEnableCitations(false)
    setRagSources([])
    clearQueuedMessages()
    setCompareMode(false)
    setCompareSelectedModels([])
    useStoreMessageOption.setState({
      compareSelectionByCluster: {},
      compareCanonicalByCluster: {},
      compareContinuationModeByCluster: {},
      compareSplitChats: {},
      compareActiveModelsByCluster: {},
      compareParentByHistory: {},
      // Attached notes belong to a message in the old chat (decision [4]).
      ragPinnedResults: withoutNotePins(useStoreMessageOption.getState().ragPinnedResults)
    })
    clearReplyTarget()
    usePlaygroundSessionStore.getState().clearSession()
    return true
  }, [
    clearQueuedMessages,
    clearReplyTarget,
    currentChatModelSettings,
    defaultInternetSearchOn,
    fromAddress,
    navigate,
    pathname,
    resetHistorySelection,
    setActionInfo,
    setCompareMode,
    setCompareSelectedModels,
    setContextFiles,
    setDocumentContext,
    setFileRetrievalEnabled,
    primaryBase,
    secondaryBase,
    setRagEnableCitations,
    setRagEnableGeneration,
    setRagMediaIds,
    setRagSearchMode,
    setRagSources,
    setRagTopK,
    setServerChatId,
    setServerChatVersion,
    setUploadedFiles,
    setWebSearch,
    textareaRef
  ])

  return React.useCallback((options?: { discardTemporaryConfirmed: true } | React.SyntheticEvent) => {
    const source = captureChatDraftSource(captureSelectionFence?.())
    const destination = resolveClearChatPath()
    if (!requestSettingsNavigation(destination) || !source.isCurrent()) return false
    const confirmed = options &&
      "discardTemporaryConfirmed" in options &&
      options.discardTemporaryConfirmed === true
    if (!confirmed && !confirmTemporaryChatDiscard()) return false
    if (!source.isCurrent()) return false
    const leaveActions = leaveScope?.current
    if (fromAddress || normalizeRoutePath(pathname) !== "/notes" || !leaveActions) return resetChat(destination, false)

    // The router holds this navigation until the editor has resolved its save prompt.
    if (leaveActions.pending || leaveActions.settling) return false
    if (!leaveActions.guarding) return resetChat(destination, false)
    leaveActions.pending = {
      destination,
      commit: () => source.isCurrent() && resetChat(destination, true)
    }
    try {
      navigate(destination)
      return true
    } catch (error) {
      leaveActions.pending = null
      throw error
    }
  }, [captureSelectionFence, fromAddress, leaveScope, navigate, pathname, resetChat, resolveClearChatPath])
}
