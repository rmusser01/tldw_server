import { usePromptInventory } from "@/hooks/usePromptInventory"
import { usePromptLocalAuthority } from "@/hooks/usePromptLocalAuthority"
import { resolvePromptOwnerId } from "@/services/prompt-local-owner"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { Dropdown, Empty, Input, Modal, Tooltip, notification } from "antd"
import type { InputRef } from "antd"
import type { TextAreaRef } from "antd/es/input/TextArea"
import type { ItemType, MenuItemType } from "antd/es/menu/interface"
import { BookIcon, CloudIcon, ComputerIcon, ZapIcon, Search } from "lucide-react"
import React, { useState, useMemo, useRef, useEffect } from "react"
import { useTranslation } from "react-i18next"
import { upsertServerLibraryPromptCopy } from "@/db/dexie/helpers"
import { getDesignSystemState } from "@/design-system"
import { useStorage } from "@plasmohq/storage/hook"
import {
  OPEN_PROMPT_SELECT_EVENT,
  type PromptSelectOpenDetail
} from "@/utils/prompt-select-events"
import {
  normalizeFocusSelector,
  scheduleFocusFirstVisibleElement
} from "@/utils/focus-return"
import { IconButton } from "./IconButton"
import { PromptAssistMenu } from "./PromptAssist/PromptAssistMenu"
import { PromptAssistPanel } from "./PromptAssist/PromptAssistPanel"
import {
  usePromptAssist,
  type PromptTargetAdapter
} from "./PromptAssist/usePromptAssist"
import type { PromptImproveModelSelection } from "@/services/prompt-improvement"
import {
  fetchPromptCapabilities,
  recordPromptUseServer,
  revalidatePromptCapabilities
} from "@/services/prompts-api"
import { hasUnresolvedTemplateTokens } from "@/utils/template-guards"
import { useRecipePersistenceOwner } from "@/hooks/useRecipePersistenceOwner"
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { useStoreMessageOption } from "@/store/option"
import {
  getServerPromptDetail,
  isServerPromptLibraryUnconfiguredError,
  listAllServerPrompts,
  type ServerPromptBrief
} from "@/services/server-prompt-library"
import {
  matchesLocalPromptSearch,
  matchesServerPromptSearch,
  mergePromptLibraries,
  resolveServerPromptApplication,
  type LocalPromptPickerEntry
} from "./prompt-select-library"
import {
  captureSystemPromptOverrideSnapshot,
  normalizeSystemPromptOverrideValue,
  resolveEffectiveSystemPromptState,
  resolveSelectedSystemPromptContent,
  restoreSystemPromptOverrideSnapshot,
  type SystemPromptOverrideSnapshot
} from "./system-prompt-utils"

const PromptRecipeBuilder = React.lazy(() =>
  import("./PromptAssist/recipes/PromptRecipeBuilder").then(
    ({ PromptRecipeBuilder }) => ({ default: PromptRecipeBuilder })
  )
)

type Props = {
  setSelectedSystemPrompt: (promptId: string | undefined) => void
  setSelectedQuickPrompt: (prompt: string | undefined) => void
  selectedSystemPrompt: string | undefined
  systemPrompt: string | undefined
  setSystemPrompt: (prompt: string | undefined) => void
  selectedModel?: string | null
  currentProvider?: string | null
  promptAssistContextKey?: string
  promptAssistBackendKey?: string | null
  promptAssistAuthorizationRevision?: string | null
  onSelectModel?: () => void
  onOpenChange?: (open: boolean) => void
  className?: string
  iconClassName?: string
}

type ServerPromptSelection = {
  key: string
  status: "loading" | "error"
  isCurrent: () => boolean
}

const serverPromptMenuKey = (prompt: ServerPromptBrief) =>
  `__server_prompt__:${prompt.uuid || prompt.id}`

const PromptSourceBadge: React.FC<{ label: string }> = ({ label }) => (
  <span className="ml-auto flex-shrink-0 rounded border border-border px-1 text-[10px] leading-4 text-text-subtle">
    {label}
  </span>
)

type SystemPromptUndoSnapshot = {
  override: SystemPromptOverrideSnapshot
  editorDraft: string
}

type RecipeSystemPromptUndoSnapshot = SystemPromptUndoSnapshot & {
  selectedSystemPrompt: string | undefined
}

export const PromptSelect: React.FC<Props> = (props) => {
  const authority = usePromptLocalAuthority()
  return <PromptSelectForOwner key={authority.ready ? authority.ownerId ?? "local" : "resolving"} {...props}
    expectedOwnerId={authority.ownerId}
    ownerPending={!authority.ready && !authority.localOnlyReady && !authority.unavailable}
    ownerUnavailable={authority.unavailable}
    onRetryOwner={authority.retry} />
}

const PromptSelectForOwner: React.FC<Props & {
  expectedOwnerId: string | null
  ownerPending: boolean
  ownerUnavailable: boolean
  onRetryOwner: () => void
}> = ({
  expectedOwnerId,
  ownerPending,
  ownerUnavailable,
  onRetryOwner,
  setSelectedQuickPrompt,
  setSelectedSystemPrompt,
  selectedSystemPrompt,
  systemPrompt,
  setSystemPrompt,
  selectedModel,
  currentProvider,
  promptAssistContextKey = "system-prompt",
  promptAssistBackendKey = null,
  promptAssistAuthorizationRevision = null,
  onSelectModel,
  onOpenChange,
  className = "text-text-muted",
  iconClassName = "size-5"
}) => {
  const { t } = useTranslation("option")
  const [menuDensity] = useStorage("menuDensity", "comfortable")
  const [searchText, setSearchText] = useState("")
  const historySelection = useHistorySelectionContext()
  const renderedHistoryFence = historySelection?.fence()
  const draftRevision = useStoreMessageOption(state => state.chatDraftRevision)
  const quickPromptRevision = useStoreMessageOption(state => state.quickPromptRevision)
  const [serverPromptSelection, setServerPromptSelection] =
    useState<ServerPromptSelection | null>(null)
  const serverPromptSelectionRef = useRef<ServerPromptSelection | null>(null)
  const dropdownRevisionRef = useRef(0)
  const [dropdownOpen, setDropdownOpenState] = useState(false)
  const setDropdownOpen = React.useCallback((open: boolean) => {
    dropdownRevisionRef.current += 1
    if (!open) serverPromptSelectionRef.current = null
    setDropdownOpenState(open)
  }, [])
  const [editorOpen, setEditorOpen] = useState(false)
  const disclosureOpen = dropdownOpen || editorOpen
  useEffect(() => { onOpenChange?.(disclosureOpen) }, [disclosureOpen, onOpenChange])
  const [editorLoading, setEditorLoading] = useState(false)
  const [editorDraft, setEditorDraft] = useState("")
  const [editorTemplateContent, setEditorTemplateContent] = useState("")
  const [editorOverrideActive, setEditorOverrideActive] = useState(false)
  const [recipeMode, setRecipeMode] = useState(false)
  const { owner: recipeOwner, loading: recipeOwnerLoading } =
    useRecipePersistenceOwner(recipeMode && editorOpen)
  const [authorizedRecipeOwner, setAuthorizedRecipeOwner] =
    React.useState<typeof recipeOwner>(null)
  const [recipeUndo, setRecipeUndo] =
    useState<RecipeSystemPromptUndoSnapshot | null>(null)
  const searchInputRef = useRef<InputRef | null>(null)
  const editorInputRef = useRef<TextAreaRef | null>(null)
  const editorFocusRequestedRef = useRef(false)
  const returnFocusSelectorRef = useRef<string | null>(null)
  const editorDraftRef = useRef("")
  const editorTemplateContentRef = useRef("")
  const editorRevisionRef = useRef(0)
  const editorLookupEpochRef = useRef(0)
  const editorMountedRef = useRef(true)
  const editorOpenRef = useRef(false)
  const rawSystemPromptRef = useRef(systemPrompt)
  const assistEntryDraftRef = useRef("")

  rawSystemPromptRef.current = systemPrompt

  const modelSelection = useMemo<PromptImproveModelSelection | null>(() => {
    const normalizedModel = selectedModel?.trim()
    if (!normalizedModel) return null
    const normalizedProvider = currentProvider?.trim()
    return {
      selected_model: normalizedModel,
      ...(normalizedProvider ? { provider_hint: normalizedProvider } : {})
    }
  }, [currentProvider, selectedModel])
  const modelSelectionRef = useRef(modelSelection)
  modelSelectionRef.current = modelSelection

  const normalizedPromptAssistBackendKey =
    promptAssistBackendKey?.trim() || null
  const normalizedPromptAssistAuthorizationRevision =
    promptAssistAuthorizationRevision?.trim() || null
  const editorLifecycleKey = JSON.stringify([
    promptAssistContextKey,
    selectedSystemPrompt ?? "",
    currentProvider?.trim() ?? "",
    selectedModel?.trim() ?? "",
    normalizedPromptAssistBackendKey ?? ""
  ])
  const editorLifecycleKeyRef = useRef(editorLifecycleKey)
  if (editorLifecycleKeyRef.current !== editorLifecycleKey) {
    editorLifecycleKeyRef.current = editorLifecycleKey
    editorLookupEpochRef.current += 1
  }

  const serverSelectionIsCurrent = serverPromptSelection?.isCurrent() ?? true
  React.useLayoutEffect(() => {
    serverPromptSelectionRef.current = null
    setServerPromptSelection(null)
  }, [draftRevision, quickPromptRevision, editorLifecycleKey, normalizedPromptAssistAuthorizationRevision, serverSelectionIsCurrent])

  const { data: promptCapabilities } = useQuery({
    queryKey: [
      "promptCapabilities",
      normalizedPromptAssistBackendKey,
      normalizedPromptAssistAuthorizationRevision
    ],
    queryFn: fetchPromptCapabilities,
    enabled: Boolean(normalizedPromptAssistBackendKey),
    retry: false
  })
  const promptAssistCapability = !promptCapabilities
    ? "unknown"
    : promptCapabilities.availability === "available" &&
        promptCapabilities.prompt_improvement_v1.supported
      ? "supported"
      : "unsupported"
  const {
    data: resolvedRecipeCapabilities,
    isFetching: recipeCapabilitiesFetching,
    isError: recipeCapabilitiesError,
    refetch: refetchRecipeCapabilities
  } = useQuery({
    queryKey: [
      "promptCapabilities",
      recipeOwner?.ownerId ?? null,
      recipeOwner?.authorizationRevision ?? null
    ],
    queryFn: revalidatePromptCapabilities,
    enabled: false,
    retry: false
  })
  const recipeQueryClient = useQueryClient()
  React.useEffect(() => {
    if (!recipeOwner) return
    let current = true
    // An earlier open's initial fetch may still be in flight. Do not deduplicate
    // this open's authorization check onto that older request.
    void recipeQueryClient
      .cancelQueries({
        queryKey: [
          "promptCapabilities",
          recipeOwner.ownerId,
          recipeOwner.authorizationRevision
        ],
        exact: true
      })
      .then(async () => {
        if (!current) return
        const result = await refetchRecipeCapabilities()
        if (current && result.isSuccess) setAuthorizedRecipeOwner(recipeOwner)
      })
    return () => {
      current = false
    }
  }, [recipeOwner, recipeQueryClient, refetchRecipeCapabilities])
  const recipeCapabilities =
    recipeOwner &&
    !recipeOwnerLoading &&
    authorizedRecipeOwner === recipeOwner &&
    !recipeCapabilitiesFetching &&
    !recipeCapabilitiesError
      ? resolvedRecipeCapabilities
      : undefined

  const updateEditorDraft = React.useCallback((nextDraft: string) => {
    editorLookupEpochRef.current += 1
    setEditorLoading(false)
    editorDraftRef.current = nextDraft
    editorRevisionRef.current += 1
    setEditorDraft(nextDraft)
  }, [])

  const applySystemPromptCandidate = React.useCallback(
    (candidate: string) => {
      const normalized = normalizeSystemPromptOverrideValue({
        draft: candidate,
        templateContent: editorTemplateContentRef.current
      })
      updateEditorDraft(candidate)
      setSystemPrompt(normalized)
      setEditorOverrideActive(
        Boolean(selectedSystemPrompt) && normalized.trim().length > 0
      )
    },
    [selectedSystemPrompt, setSystemPrompt, updateEditorDraft]
  )

  const promptTargetAdapter = useMemo<PromptTargetAdapter>(
    () => ({
      target: "system",
      read: () => editorDraftRef.current,
      readRevision: () => String(editorRevisionRef.current),
      apply: applySystemPromptCandidate,
      captureUndo: (): SystemPromptUndoSnapshot => ({
        override: captureSystemPromptOverrideSnapshot(
          rawSystemPromptRef.current
        ),
        editorDraft: editorDraftRef.current
      }),
      restoreUndo: (snapshot) => {
        const restored = snapshot as SystemPromptUndoSnapshot
        const rawOverride = restoreSystemPromptOverrideSnapshot(
          restored.override
        )
        updateEditorDraft(restored.editorDraft)
        setSystemPrompt(rawOverride)
        setEditorOverrideActive(
          Boolean(selectedSystemPrompt) &&
            typeof rawOverride === "string" &&
            rawOverride.trim().length > 0 &&
            rawOverride !== editorTemplateContentRef.current
        )
      }
    }),
    [
      applySystemPromptCandidate,
      selectedSystemPrompt,
      setSystemPrompt,
      updateEditorDraft
    ]
  )

  const promptAssist = usePromptAssist({
    adapter: promptTargetAdapter,
    readActiveRoute: () =>
      modelSelectionRef.current ?? { selected_model: "" },
    limits:
      promptCapabilities?.prompt_improvement_v1.supported === true
        ? promptCapabilities.prompt_improvement_v1.limits
        : null,
    contextKey: editorLifecycleKey,
    surfaceOpen: editorOpen
  })

  useEffect(() => {
    editorMountedRef.current = true
    return () => {
      editorMountedRef.current = false
      editorLookupEpochRef.current += 1
    }
  }, [])

  useEffect(() => {
    setEditorLoading(false)
    setRecipeMode(false)
    setRecipeUndo(null)
  }, [editorLifecycleKey])

  const requestEditorFocus = React.useCallback(() => {
    editorFocusRequestedRef.current = true
    if (editorInputRef.current) {
      editorFocusRequestedRef.current = false
      editorInputRef.current.focus()
    }
  }, [])

  useEffect(() => {
    if (
      !editorOpen ||
      recipeMode ||
      !editorFocusRequestedRef.current ||
      (promptAssist.state.status !== "idle" &&
        promptAssist.state.status !== "applied")
    ) {
      return
    }
    editorFocusRequestedRef.current = false
    editorInputRef.current?.focus()
  }, [editorOpen, recipeMode, promptAssist.state.status])

  const restorePromptSelectFocus = React.useCallback((isCurrent: () => boolean = () => true) => {
    const returnFocusSelector =
      returnFocusSelectorRef.current ?? "[data-testid='chat-prompt-select']"
    returnFocusSelectorRef.current = null

    scheduleFocusFirstVisibleElement(returnFocusSelector, undefined, isCurrent)
  }, [])

  const {
    data,
    isLoading: promptsLoading,
    isError: promptsError,
    refetch: refetchPrompts
  } = usePromptInventory("getAllPromptsForSelect")

  // The user's server prompt library, listed in full once the picker opens.
  const {
    data: serverLibrary,
    isFetching: serverPromptsFetching,
    isError: serverPromptsFailed,
    error: serverPromptsError,
    refetch: refetchServerPrompts
  } = useQuery({
    queryKey: ["promptSelectServerLibrary", normalizedPromptAssistBackendKey, expectedOwnerId],
    queryFn: ({ signal }) => listAllServerPrompts({ signal, expectedOwnerId }),
    enabled: dropdownOpen && Boolean(expectedOwnerId),
    staleTime: 60_000,
    retry: false
  })
  const serverPromptsPending = ownerPending || (serverPromptsFetching && !serverLibrary)
  // "No server configured" is not an outage: the picker just stays local.
  const serverPromptsUnavailable = ownerUnavailable || (
    serverPromptsFailed &&
    !serverPromptsFetching &&
    !isServerPromptLibraryUnconfiguredError(serverPromptsError))

  const mergedLibrary = useMemo(
    () => mergePromptLibraries(data ?? [], serverLibrary?.prompts ?? []),
    [data, serverLibrary]
  )

  // Filter prompts based on search text
  const filteredData = useMemo<LocalPromptPickerEntry[]>(
    () =>
      mergedLibrary.localEntries.filter((entry) =>
        matchesLocalPromptSearch(entry.prompt, searchText)
      ),
    [mergedLibrary, searchText]
  )
  const filteredServerPrompts = useMemo<ServerPromptBrief[]>(
    () =>
      mergedLibrary.serverOnly.filter((prompt) =>
        matchesServerPromptSearch(prompt, searchText)
      ),
    [mergedLibrary, searchText]
  )

  const handlePromptChange = React.useCallback((value?: string) => {
    serverPromptSelectionRef.current = null
    setServerPromptSelection(null)
    if (!value) {
      setSelectedSystemPrompt(undefined)
      setSelectedQuickPrompt(undefined)
      return
    }
    const prompt = data?.find((prompt) => prompt.id === value)
    if (!prompt) return
    const systemText = prompt.system_prompt || (prompt.is_system ? prompt.content : "")
    const userText = prompt.user_prompt || (!prompt.is_system ? prompt.content : "")
    if (
      hasUnresolvedTemplateTokens(systemText) ||
      hasUnresolvedTemplateTokens(userText)
    ) {
      notification.warning({
        message: t("promptSelect.templateVariablesTitle", {
          defaultValue: "Prompt contains template variables"
        }),
        description: t("promptSelect.templateVariablesDesc", {
          defaultValue:
            "Replace {{variables}} in the message or open Prompts to fill them before sending."
        })
      })
    }
    if (typeof prompt.serverLibraryId === "number" && prompt.serverLibraryId > 0) {
      void recordPromptUseServer(prompt.serverLibraryId)
    }
    if (prompt?.is_system) {
      setSelectedSystemPrompt(prompt.id)
      if (prompt.user_prompt?.trim()) {
        setSelectedQuickPrompt(prompt.user_prompt)
      }
    } else {
      setSelectedSystemPrompt(undefined)
      setSelectedQuickPrompt(prompt.content)
    }
  }, [data, setSelectedSystemPrompt, setSelectedQuickPrompt, t])

  const selectedPromptLabel = useMemo(() => {
    if (!selectedSystemPrompt || !data) return null
    const prompt = data.find((item) => item.id === selectedSystemPrompt)
    return prompt?.title || null
  }, [data, selectedSystemPrompt])

  const promptLoadingLabel = t(
    "promptSelect.loadingPrompts",
    "Loading prompts"
  )
  const promptUnavailableLabel = t(
    "promptSelect.libraryUnavailable",
    "Prompt library unavailable"
  )
  const promptRetryLabel = t(
    "promptSelect.retryPromptLibrary",
    "Retry prompt library"
  )
  const serverLibraryLabel = t("promptSelect.serverLibrary", "Server library")
  const serverSourceLabel = t("promptSelect.sourceServer", "Server")
  const localAndServerSourceLabel = t(
    "promptSelect.sourceLocalAndServer",
    "Local + server"
  )
  const serverLoadingLabel = t(
    "promptSelect.loadingServerPrompts",
    "Loading server prompts"
  )
  const serverUnavailableLabel = t(
    "promptSelect.serverLibraryUnavailable",
    "Server prompts unavailable"
  )
  const serverRetryLabel = t(
    "promptSelect.retryServerPrompts",
    "Retry server prompts"
  )
  const noLocalPromptsLabel = t(
    "promptSelect.noLocalPrompts",
    "No prompts on this device"
  )
  const serverPromptApplyingLabel = t(
    "promptSelect.loadingServerPrompt",
    "Loading prompt…"
  )
  const serverPromptFailedLabel = t(
    "promptSelect.serverPromptLoadFailed",
    "Couldn't load this prompt from the server. Select it to retry."
  )

  // antd closes the dropdown after any menu click; server actions keep it open
  // so their loading and error feedback stays visible.
  const keepMenuOpenRef = useRef(false)
  const holdMenuOpen = React.useCallback(() => {
    keepMenuOpenRef.current = true
    queueMicrotask(() => {
      keepMenuOpenRef.current = false
    })
  }, [])

  // Apply a server prompt the way a local one is applied: system prompts are
  // selected by local id (via a linked local copy, which is what the chat
  // pipeline resolves), quick prompts by their text.
  const applyServerPrompt = React.useCallback(
    async (serverPrompt: ServerPromptBrief) => {
      const state = useStoreMessageOption.getState()
      if (state.chatDraftRevision !== draftRevision || state.quickPromptRevision !== quickPromptRevision) return
      const selectionKey = serverPromptMenuKey(serverPrompt)
      if (serverPromptSelectionRef.current?.key === selectionKey) return
      const lookupEpoch = editorLookupEpochRef.current
      const source = captureChatDraftSource(() => editorMountedRef.current && (renderedHistoryFence?.() ?? true))
      if (!source.isCurrent()) return
      const attempt: ServerPromptSelection = {
        key: selectionKey, status: "loading", isCurrent: source.isQuickPromptCurrent
      }
      serverPromptSelectionRef.current = attempt
      setServerPromptSelection(attempt)
      const isCurrent = () => source.isQuickPromptCurrent() &&
        editorLookupEpochRef.current === lookupEpoch && serverPromptSelectionRef.current === attempt
      const focusOwner = document.activeElement
      try {
        const detail = await getServerPromptDetail(serverPrompt.id, expectedOwnerId)
        await resolvePromptOwnerId(expectedOwnerId)
        const application = resolveServerPromptApplication(detail)
        if (application.kind === "empty") {
          throw new Error("Server prompt has no prompt text")
        }
        if (!isCurrent()) return
        if (application.kind === "system") {
          const localCopy = await upsertServerLibraryPromptCopy(detail, expectedOwnerId)
          await recipeQueryClient.invalidateQueries({
            queryKey: ["getAllPromptsForSelect"]
          })
          void recipeQueryClient.invalidateQueries({
            queryKey: ["fetchAllPrompts"]
          })
          if (!isCurrent()) return
          setSelectedSystemPrompt(localCopy.id)
          if (application.userContent) {
            if (!source.isQuickPromptCurrent() || serverPromptSelectionRef.current !== attempt) return
            const publicationRevision = useStoreMessageOption.getState().quickPromptRevision
            setSelectedQuickPrompt(application.userContent)
            const published = useStoreMessageOption.getState()
            if (!source.isCurrent() || published.quickPromptRevision !== publicationRevision + 1 ||
              published.selectedQuickPrompt !== application.userContent) return
          } else if (!source.isQuickPromptCurrent()) {
            return
          }
        } else {
          setSelectedSystemPrompt(undefined)
          if (!source.isQuickPromptCurrent() || serverPromptSelectionRef.current !== attempt) return
          const publicationRevision = useStoreMessageOption.getState().quickPromptRevision
          setSelectedQuickPrompt(application.content)
          const published = useStoreMessageOption.getState()
          if (!source.isCurrent() || published.quickPromptRevision !== publicationRevision + 1 ||
            published.selectedQuickPrompt !== application.content) return
        }
        if (
          hasUnresolvedTemplateTokens(detail.system_prompt ?? undefined) ||
          hasUnresolvedTemplateTokens(detail.user_prompt ?? undefined)
        ) {
          notification.warning({
            message: t("promptSelect.templateVariablesTitle", {
              defaultValue: "Prompt contains template variables"
            }),
            description: t("promptSelect.templateVariablesDesc", {
              defaultValue:
                "Replace {{variables}} in the message or open Prompts to fill them before sending."
            })
          })
        }
        void recordPromptUseServer(serverPrompt.id)
        if (!source.isCurrent() || serverPromptSelectionRef.current !== attempt) return
        const publishedRevision = useStoreMessageOption.getState().quickPromptRevision
        serverPromptSelectionRef.current = null
        setServerPromptSelection(null)
        setDropdownOpen(false)
        const closedRevision = dropdownRevisionRef.current
        restorePromptSelectFocus(() => source.isCurrent() &&
          useStoreMessageOption.getState().quickPromptRevision === publishedRevision &&
          dropdownRevisionRef.current === closedRevision &&
          (document.activeElement === focusOwner ||
            (document.activeElement === document.body && !focusOwner?.isConnected)))
      } catch {
        if (!isCurrent()) return
        serverPromptSelectionRef.current = null
        setServerPromptSelection({ ...attempt, status: "error" })
      }
    },
    [
      draftRevision,
      quickPromptRevision,
      renderedHistoryFence,
      expectedOwnerId,
      recipeQueryClient,
      restorePromptSelectFocus,
      setDropdownOpen,
      setSelectedQuickPrompt,
      setSelectedSystemPrompt,
      t
    ]
  )

  const openSystemPromptEditor = React.useCallback(async () => {
    setDropdownOpen(false)
    promptAssist.dismiss()
    setRecipeMode(false)
    setRecipeUndo(null)
    editorOpenRef.current = true
    setEditorOpen(true)
    const lookupEpoch = ++editorLookupEpochRef.current
    const lifecycleKey = editorLifecycleKeyRef.current
    setEditorLoading(true)
    const resolved = await resolveEffectiveSystemPromptState({
      selectedSystemPrompt,
      systemPrompt
    })
    if (
      !editorMountedRef.current ||
      !editorOpenRef.current ||
      editorLookupEpochRef.current !== lookupEpoch ||
      editorLifecycleKeyRef.current !== lifecycleKey
    ) {
      return
    }
    editorTemplateContentRef.current = resolved.templateContent
    editorDraftRef.current = resolved.effectiveContent
    editorRevisionRef.current += 1
    setEditorTemplateContent(resolved.templateContent)
    setEditorDraft(resolved.effectiveContent)
    setEditorOverrideActive(resolved.overrideActive)
    setEditorLoading(false)
  }, [promptAssist, selectedSystemPrompt, systemPrompt, setDropdownOpen])

  const handleEditorSave = React.useCallback(() => {
    const nextValue = normalizeSystemPromptOverrideValue({
      draft: editorDraft,
      templateContent: editorTemplateContent
    })
    setSystemPrompt(nextValue)
    promptAssist.notifySendOrSave()
    editorOpenRef.current = false
    editorLookupEpochRef.current += 1
    setEditorLoading(false)
    setEditorOpen(false)
    setRecipeMode(false)
    setRecipeUndo(null)
  }, [editorDraft, editorTemplateContent, promptAssist, setSystemPrompt])

  const handleEditorReset = React.useCallback(async () => {
    setRecipeUndo(null)
    const lookupEpoch = ++editorLookupEpochRef.current
    const lifecycleKey = editorLifecycleKeyRef.current
    setEditorLoading(true)
    const nextValue = await resolveSelectedSystemPromptContent(
      selectedSystemPrompt
    )
    if (
      !editorMountedRef.current ||
      !editorOpenRef.current ||
      editorLookupEpochRef.current !== lookupEpoch ||
      editorLifecycleKeyRef.current !== lifecycleKey
    ) {
      return
    }
    editorTemplateContentRef.current = nextValue
    editorDraftRef.current = nextValue
    editorRevisionRef.current += 1
    setEditorTemplateContent(nextValue)
    setEditorDraft(nextValue)
    setEditorOverrideActive(false)
    setSystemPrompt(nextValue)
    promptAssist.notifySendOrSave()
    setEditorLoading(false)
  }, [promptAssist, selectedSystemPrompt, setSystemPrompt])

  const closeEditor = React.useCallback(() => {
    promptAssist.dismiss()
    editorOpenRef.current = false
    editorLookupEpochRef.current += 1
    setEditorLoading(false)
    setEditorOpen(false)
    setRecipeMode(false)
    setRecipeUndo(null)
  }, [promptAssist])

  const handleSelectModel = React.useCallback(() => {
    if (!onSelectModel) return
    promptAssist.dismiss()
    editorOpenRef.current = false
    editorLookupEpochRef.current += 1
    setEditorLoading(false)
    setEditorOpen(false)
    window.setTimeout(onSelectModel, 0)
  }, [onSelectModel, promptAssist])

  const enterPromptAssist = React.useCallback(
    (action: () => void) => {
      setRecipeUndo(null)
      assistEntryDraftRef.current = editorDraftRef.current
      action()
    },
    []
  )

  const cancelPromptAssist = React.useCallback(() => {
    editorLookupEpochRef.current += 1
    setEditorLoading(false)
    editorDraftRef.current = assistEntryDraftRef.current
    editorRevisionRef.current += 1
    setEditorDraft(assistEntryDraftRef.current)
    promptAssist.dismiss()
  }, [promptAssist])

  const enterRecipeMode = React.useCallback(() => {
    promptAssist.dismiss()
    setRecipeMode(true)
  }, [promptAssist])

  const leaveRecipeMode = React.useCallback(() => {
    setRecipeMode(false)
    requestEditorFocus()
  }, [requestEditorFocus])

  const applyRecipe = React.useCallback(
    (compiledText: string) => {
      setRecipeUndo({
        override: captureSystemPromptOverrideSnapshot(rawSystemPromptRef.current),
        editorDraft: editorDraftRef.current,
        selectedSystemPrompt
      })
      applySystemPromptCandidate(compiledText)
      setRecipeMode(false)
      editorFocusRequestedRef.current = true
    },
    [applySystemPromptCandidate, selectedSystemPrompt]
  )

  const undoRecipe = React.useCallback(() => {
    if (!recipeUndo) return
    const rawOverride = restoreSystemPromptOverrideSnapshot(recipeUndo.override)
    updateEditorDraft(recipeUndo.editorDraft)
    setSystemPrompt(rawOverride)
    setSelectedSystemPrompt(recipeUndo.selectedSystemPrompt)
    setEditorOverrideActive(
      Boolean(recipeUndo.selectedSystemPrompt) &&
        typeof rawOverride === "string" &&
        rawOverride.trim().length > 0 &&
        rawOverride !== editorTemplateContentRef.current
    )
    setRecipeUndo(null)
    requestEditorFocus()
  }, [recipeUndo, requestEditorFocus, setSelectedSystemPrompt, setSystemPrompt, updateEditorDraft])

  // Group prompts by category: Favorites, System, Quick
  const groupedMenuItems = useMemo<ItemType[]>(() => {
    const hasCurrentSystemPrompt =
      typeof systemPrompt === "string" && systemPrompt.trim().length > 0
    const currentSystemPromptRecoveryItems: ItemType[] = hasCurrentSystemPrompt
      ? [
          {
            key: "__edit_current_system_prompt__",
            label: t(
              "promptSelect.editCurrentSystemPrompt",
              "Edit current system prompt"
            ),
            onClick: () => {
              void openSystemPromptEditor()
            }
          },
          {
            key: "__clear_current_system_prompt__",
            label: t(
              "promptSelect.clearCurrentSystemPrompt",
              "Clear current system prompt"
            ),
            onClick: () => {
              setSystemPrompt("")
              setDropdownOpen(false)
              restorePromptSelectFocus()
            }
          }
        ]
      : []

    if (promptsLoading) {
      return [
        {
          key: "__prompts_loading__",
          label: (
            <span role="status" aria-label={promptLoadingLabel}>
              {promptLoadingLabel}
            </span>
          )
        }
      ]
    }

    const withRecoveryItems = (items: ItemType[]): ItemType[] => [
      ...items,
      ...(currentSystemPromptRecoveryItems.length > 0
        ? [
            {
              key: "__current_system_prompt_divider__",
              type: "divider" as const
            },
            ...currentSystemPromptRecoveryItems
          ]
        : [])
    ]

    const createServerPromptItem = (
      serverPrompt: ServerPromptBrief
    ): MenuItemType => {
      const key = serverPromptMenuKey(serverPrompt)
      const selectionStatus =
        serverPromptSelection?.key === key ? serverPromptSelection.status : null
      return {
        key,
        label: (
          <div className="w-56 py-0.5">
            <div className="flex items-center gap-2">
              <CloudIcon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
              <span className="truncate font-medium">{serverPrompt.name}</span>
              <PromptSourceBadge label={serverSourceLabel} />
            </div>
            {selectionStatus === "loading" ? (
              <p
                role="status"
                className="text-xs text-text-subtle line-clamp-1 mt-0.5 ml-6">
                {serverPromptApplyingLabel}
              </p>
            ) : selectionStatus === "error" ? (
              <p role="alert" className="text-xs text-danger mt-0.5 ml-6">
                {serverPromptFailedLabel}
              </p>
            ) : serverPrompt.author ? (
              <p className="text-xs text-text-subtle line-clamp-1 mt-0.5 ml-6">
                {t("promptSelect.serverPromptAuthor", {
                  defaultValue: "by {{author}}",
                  author: serverPrompt.author
                })}
              </p>
            ) : null}
          </div>
        ),
        onClick: () => {
          holdMenuOpen()
          void applyServerPrompt(serverPrompt)
        }
      }
    }

    // Server library: its prompts (copies already on this device are shown
    // once, as the local entry) or its loading / unavailable state.
    const serverSectionItems: ItemType[] = []
    if (filteredServerPrompts.length > 0) {
      serverSectionItems.push({
        key: "__server_library__",
        type: "group",
        label: serverLibraryLabel,
        children: filteredServerPrompts.map(createServerPromptItem)
      })
      if (serverLibrary?.truncated) {
        serverSectionItems.push({
          key: "__server_prompts_truncated__",
          disabled: true,
          label: t("promptSelect.serverLibraryTruncated", {
            defaultValue: "Showing the first {{shown}} of {{total}} server prompts",
            shown: serverLibrary.prompts.length,
            total: serverLibrary.totalItems
          })
        })
      }
    } else if (serverPromptsPending) {
      serverSectionItems.push({
        key: "__server_prompts_loading__",
        disabled: true,
        label: (
          <span role="status" aria-label={serverLoadingLabel}>
            {serverLoadingLabel}
          </span>
        )
      })
    } else if (serverPromptsUnavailable) {
      serverSectionItems.push(
        {
          key: "__server_prompts_error__",
          disabled: true,
          label: serverUnavailableLabel
        },
        {
          key: "__server_prompts_retry__",
          label: serverRetryLabel,
          onClick: () => {
            holdMenuOpen()
            if (ownerUnavailable) onRetryOwner()
            else void refetchServerPrompts()
          }
        }
      )
    }

    if (promptsError) {
      return withRecoveryItems([
        {
          key: "__prompts_error__",
          label: promptUnavailableLabel
        },
        {
          key: "__prompts_retry__",
          label: promptRetryLabel,
          onClick: () => {
            void refetchPrompts()
          }
        },
        ...serverSectionItems
      ])
    }

    if (filteredData.length === 0 && filteredServerPrompts.length === 0) {
      // Never claim the library is empty while the server's answer is pending.
      if (serverPromptsPending) return withRecoveryItems(serverSectionItems)
      return withRecoveryItems([
        {
          key: "empty",
          label: (
            <Empty
              description={
                serverPromptsUnavailable
                  ? noLocalPromptsLabel
                  : searchText
                    ? t("noMatchingPrompts", "No matching prompts")
                    : t("promptSelect.noSavedPrompts", "No saved prompts")
              }
            />
          )
        },
        ...serverSectionItems
      ])
    }

    const favorites = filteredData.filter(({ prompt }) => prompt.favorite)
    const systemPrompts = filteredData.filter(
      ({ prompt }) => !prompt.favorite && prompt.is_system
    )
    const quickPrompts = filteredData.filter(
      ({ prompt }) => !prompt.favorite && !prompt.is_system
    )

    const createPromptItem = ({
      prompt,
      source
    }: LocalPromptPickerEntry): MenuItemType => ({
      key: prompt.id,
      label: (
        <div className="w-56 py-0.5">
          <div className="flex items-center gap-2">
            {prompt.is_system ? (
              <ComputerIcon className="w-4 h-4 flex-shrink-0" />
            ) : (
              <ZapIcon className="w-4 h-4 flex-shrink-0" />
            )}
            {prompt?.favorite && (
              <span className="text-warn flex-shrink-0" title="Favorite">★</span>
            )}
            <span className="truncate font-medium">{prompt.title}</span>
            {source === "both" ? (
              <PromptSourceBadge label={localAndServerSourceLabel} />
            ) : null}
          </div>
          {prompt.content && (
            <p className="text-xs text-text-subtle line-clamp-1 mt-0.5 ml-6">
              {prompt.content}
            </p>
          )}
        </div>
      ),
      onClick: () => {
        if (selectedSystemPrompt === prompt.id) {
          setSelectedSystemPrompt(undefined)
        } else {
          handlePromptChange(prompt.id)
        }
        setDropdownOpen(false)
        restorePromptSelectFocus()
      }
    })

    const items: ItemType[] = []

    if (favorites.length > 0) {
      items.push({
        type: 'group',
        label: t("promptSelect.favorites", "Favorites"),
        children: favorites.map(createPromptItem)
      })
    }

    if (systemPrompts.length > 0) {
      items.push({
        type: 'group',
        label: t("promptSelect.system", "System prompts"),
        children: systemPrompts.map(createPromptItem)
      })
    }

    if (quickPrompts.length > 0) {
      items.push({
        type: 'group',
        label: t("promptSelect.quick", "Quick prompts"),
        children: quickPrompts.map(createPromptItem)
      })
    }

    items.push(...serverSectionItems)

    if (items.length > 0) {
      items.push({
        key: "__prompt_actions_divider__",
        type: "divider"
      })
    }

    items.push({
      key: "__edit_system_prompt__",
      label: t("promptSelect.editSystemPrompt", "Edit system prompt"),
      onClick: () => {
        void openSystemPromptEditor()
      }
    })

    if (currentSystemPromptRecoveryItems.length > 0) {
      items.push(...currentSystemPromptRecoveryItems)
    }

    return items
  }, [
    filteredData,
    filteredServerPrompts,
    searchText,
    selectedSystemPrompt,
    systemPrompt,
    promptsLoading,
    promptsError,
    promptLoadingLabel,
    promptUnavailableLabel,
    promptRetryLabel,
    refetchPrompts,
    serverLibrary,
    serverPromptsPending,
    ownerUnavailable,
    onRetryOwner,
    serverPromptsUnavailable,
    serverPromptSelection,
    serverLibraryLabel,
    serverSourceLabel,
    localAndServerSourceLabel,
    serverLoadingLabel,
    serverUnavailableLabel,
    serverRetryLabel,
    noLocalPromptsLabel,
    serverPromptApplyingLabel,
    serverPromptFailedLabel,
    refetchServerPrompts,
    applyServerPrompt,
    holdMenuOpen,
    t,
    handlePromptChange,
    openSystemPromptEditor,
    restorePromptSelectFocus,
    setDropdownOpen,
    setSelectedSystemPrompt,
    setSystemPrompt
  ])

  // Focus search input when dropdown opens
  useEffect(() => {
    if (typeof window === "undefined") return

    const handleOpenPromptSelect = (event: Event) => {
      const detail = (event as CustomEvent<PromptSelectOpenDetail>).detail
      returnFocusSelectorRef.current = normalizeFocusSelector(
        detail?.returnFocusSelector
      )
      if (detail?.search) setSearchText(detail.search)
      setDropdownOpen(true)
    }

    window.addEventListener(OPEN_PROMPT_SELECT_EVENT, handleOpenPromptSelect)
    return () => {
      window.removeEventListener(OPEN_PROMPT_SELECT_EVENT, handleOpenPromptSelect)
    }
  }, [setDropdownOpen])

  useEffect(() => {
    if (!dropdownOpen) {
      setSearchText("") // Clear search when closed
      // Closing the picker abandons a server prompt that is still loading.
      serverPromptSelectionRef.current = null
      setServerPromptSelection(null)
      return
    }

    let frameId: number | null = null
    let attempts = 0
    let canceled = false
    const focusWhenReady = () => {
      if (canceled) return
      if (searchInputRef.current) {
        searchInputRef.current.focus()
        return
      }
      if (attempts < 10) {
        attempts += 1
        frameId = window.requestAnimationFrame(focusWhenReady)
      }
    }

    frameId = window.requestAnimationFrame(focusWhenReady)

    return () => {
      canceled = true
      if (frameId !== null) {
        window.cancelAnimationFrame(frameId)
      }
    }
  }, [dropdownOpen])

  useEffect(() => {
    if (!dropdownOpen) return

    const handleEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return
      setDropdownOpen(false)
      restorePromptSelectFocus()
    }

    window.addEventListener("keydown", handleEscape)
    window.addEventListener("keyup", handleEscape)
    return () => {
      window.removeEventListener("keydown", handleEscape)
      window.removeEventListener("keyup", handleEscape)
    }
  }, [dropdownOpen, restorePromptSelectFocus, setDropdownOpen])

  const triggerLabel = promptsLoading
    ? promptLoadingLabel
    : promptsError
      ? promptUnavailableLabel
      : selectedPromptLabel || t("promptSelect.label", "Prompt")
  const triggerAriaLabel = promptsLoading
    ? promptLoadingLabel
    : promptsError
      ? promptUnavailableLabel
      : (t("selectAPrompt") as string)

  return (
    <>
      <Dropdown
        open={dropdownOpen}
        onOpenChange={(nextOpen, info) => {
          if (!nextOpen && info?.source === "menu" && keepMenuOpenRef.current) {
            keepMenuOpenRef.current = false
            return
          }
          setDropdownOpen(nextOpen)
          if (!nextOpen) {
            restorePromptSelectFocus()
          }
        }}
        menu={{
          items: groupedMenuItems,
          style: {
            maxHeight: 400,
            overflowY: "auto"
          },
          className: `no-scrollbar ${menuDensity === 'compact' ? 'menu-density-compact' : 'menu-density-comfortable'}`,
          activeKey: selectedSystemPrompt
        }}
        popupRender={(menu) => (
          <div
            className="bg-surface rounded-lg shadow-lg border border-border"
            onKeyDown={(e) => {
              if (e.key !== "Escape") return
              setDropdownOpen(false)
              restorePromptSelectFocus()
              e.stopPropagation()
            }}
          >
            <div
              className="p-2 border-b border-border"
              onKeyDownCapture={(e) => {
                if (e.key !== "Escape") return
                e.preventDefault()
                setDropdownOpen(false)
                restorePromptSelectFocus()
                e.stopPropagation()
              }}
            >
              <Input
                ref={searchInputRef}
                placeholder={t("searchPrompts", "Search prompts...")}
                prefix={<Search className="size-4 text-text-subtle" />}
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                allowClear
                size="small"
                onKeyDown={(e) => {
                  e.stopPropagation()
                }}
              />
            </div>
            {menu}
          </div>
        )}
        placement={"topLeft"}
        trigger={["click"]}>
        {/* Hover help sits where the upward menu opens; hide it while the
            menu is open so it never covers a menu item. */}
        <Tooltip title={triggerAriaLabel} open={dropdownOpen ? false : undefined}>
          <IconButton
            ariaLabel={triggerAriaLabel}
            hasPopup="menu"
            dataTestId="chat-prompt-select"
            className={className}>
            <BookIcon className={iconClassName} />
            <span className="ml-1 hidden max-w-[120px] truncate text-xs font-medium text-text sm:inline">
              {triggerLabel}
            </span>
          </IconButton>
        </Tooltip>
      </Dropdown>
      <Modal
        open={editorOpen}
        title={t("promptSelect.editSystemPrompt", "Edit system prompt")}
        onCancel={closeEditor}
        footer={
          !recipeMode &&
          (promptAssist.state.status === "idle" ||
          promptAssist.state.status === "applied") ? (
            <div className="flex items-center justify-end gap-2">
              <button type="button" onClick={closeEditor}>
                {t("common:cancel", "Cancel")}
              </button>
              <button
                type="button"
                onClick={() => {
                  void handleEditorReset()
                }}
              >
                {t("common:reset", "Reset")}
              </button>
              {promptAssist.state.status === "idle" ? (
                <PromptAssistMenu
                  draft={editorDraft}
                  capability={promptAssistCapability}
                  modelSelection={modelSelection}
                  onImproveNow={() =>
                    enterPromptAssist(promptAssist.improveNow)
                  }
                  onReviewChanges={() =>
                    enterPromptAssist(promptAssist.reviewChanges)
                  }
                  onBuildFromRecipe={enterRecipeMode}
                  onSelectModel={onSelectModel ? handleSelectModel : undefined}
                />
              ) : null}
              {recipeUndo ? (
                <button type="button" onClick={undoRecipe}>
                  {t("common:promptAssist.undoRecipe", "Undo recipe")}
                </button>
              ) : null}
              <button type="button" onClick={handleEditorSave}>
                {t("common:save", "Save")}
              </button>
            </div>
          ) : null
        }>
        {recipeMode ? (
          <React.Suspense
            fallback={
              <p role="status">
                {t("common:promptAssist.recipeLoading", "Loading recipe builder…")}
              </p>
            }>
            <PromptRecipeBuilder
              target="system"
              capabilities={recipeCapabilities}
              persistenceScope={recipeOwner?.ownerId ?? null}
              onApply={applyRecipe}
              onBack={leaveRecipeMode}
            />
          </React.Suspense>
        ) : (
        <div className="space-y-3">
          {editorOverrideActive ? (
            <div className="text-xs text-text-subtle">
              {t(
                "promptSelect.overrideActive",
                "Override active: this conversation is currently using a custom system prompt instead of the selected template."
              )}
            </div>
          ) : null}
          <Input.TextArea
            ref={editorInputRef}
            rows={6}
            placeholder={t(
              "promptSelect.systemPromptPlaceholder",
              "Enter system prompt"
            )}
            value={editorDraft}
            onChange={(event) => {
              setRecipeUndo(null)
              updateEditorDraft(event.target.value)
              promptAssist.notifyTargetEdited()
            }}
          />
          {editorLoading ? (
            <div className="text-xs text-text-subtle">
              {t("common:loading.title", getDesignSystemState("loading")?.label)}
            </div>
          ) : null}
        </div>
        )}
        {!recipeMode && (promptAssist.state.status !== "idle" ||
        promptAssist.state.notice === "no_change" ? (
          <PromptAssistPanel
            state={promptAssist.state}
            onCancel={cancelPromptAssist}
            onRetry={promptAssist.retry}
            onSelectModel={onSelectModel ? handleSelectModel : undefined}
            onCandidateChange={promptAssist.editCandidate}
            onApply={promptAssist.applyCandidate}
            onConfirmReplace={promptAssist.confirmReplaceCurrent}
            onUndo={promptAssist.undo}
            onRequestReturnFocus={requestEditorFocus}
          />
        ) : null)}
      </Modal>
    </>
  )
}
