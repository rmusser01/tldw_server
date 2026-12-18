import React from "react"
import { Button, Input, Modal, Skeleton, Switch } from "antd"
import { useTranslation } from "react-i18next"
import { useShallow } from "zustand/react/shallow"
import { X } from "lucide-react"

import { AssistantSelect } from "@/components/Common/AssistantSelect"
import { dispatchOpenAssistantSelect, type AssistantSelectOpenDetail } from "@/utils/assistant-select-events"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { useActorStore } from "@/store/actor"
import { createDefaultActorSettings, type ActorSettings } from "@/types/actor"
import { getAssistantSelectionMode, isProtectedTrackedPersonaUnavailable, type AssistantSelection } from "@/types/assistant-selection"
import { isSavedRoleplayConversation } from "@/hooks/chat/roleplay-resume-source"
import { nativeCharacterPreflightMessage } from "@/hooks/chat/native-character-preflight"
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition"
import type { ModelSettingsOperation } from "@/hooks/chat/model-settings-operation"
import { captureCurrentActorSceneTarget, useActorSceneHistoryId } from "@/hooks/chat/actor-scene-source"
import type { ActorSettingsTarget } from "@/utils/actor-settings-target"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import {
  getActorSceneForChat,
  saveActorSettingsForChat,
  type ActorSceneRead,
  type ActorSceneRecord
} from "@/services/actor-settings"

import { openCharactersWorkspace } from "@/utils/characters-route"
import { PlayerPersonaControl } from "./PlayerPersonaControl"
import { RolePlaySetupPreview, playerRoleGuidance } from "./RolePlaySetupPreview"
import type { RolePlayState } from "./role-play-state"
import { SavedRolePlaySetupsPanel } from "./SavedRolePlaySetupsPanel"
import { assistantSwitchStartsNewChat, type SwitchChat } from "./character-switch"
import { openActorSettings } from "./playground-cockpit-actions"
import { useInstructionsSummary } from "./PlaygroundInstructions"
import { instructionsSourceLabel, type InstructionsCharacter } from "./InstructionsSheet"
import { useBuddyManagementStore } from "@/store/buddy-management"
import { PRESETS, type PresetKey } from "./playground-features"
import {
  clearRolePlayScene,
  countHiddenSceneDetails,
  resetRolePlayScene,
  summarizeRolePlayScene
} from "./role-play-scene"
import type {
  StartupTemplateBundle,
  StartupTemplateRolePlayMetadata
} from "./startup-template-bundles"

export type RolePlaySetupApplyPayload = {
  identitySelection?: AssistantSelection
  clearIdentity?: boolean
  sceneSettings?: ActorSettings
}

export type RolePlaySetupSavePayload = {
  name: string
  rolePlay: StartupTemplateRolePlayMetadata
}

export type RolePlayApplyGuard = (() => boolean) & {
  acceptNextAction?: (revision: number) => boolean
  acceptRestoreCancelled?: (revision: number) => boolean
}

export type RolePlayApplyContext = {
  /** Exact component-local proposal; never a persisted or server operation ID. */
  applicationId?: object
  isCurrent?: () => boolean
  onActionStarted?: (revision: number) => boolean
  onRestoreCancelled?: (revision: number) => boolean
  settingsOperation?: ModelSettingsOperation
  onDestination?: (destination: {
    historyId: string | null
    serverChatId: string | null
    isCurrent: () => boolean
    /** The producer retains its exact acknowledged destination independently of this drawer. */
    sceneTarget?: ActorSettingsTarget
    settingsOperation?: ModelSettingsOperation
  }) => void
}

type RolePlaySetupDrawerProps = {
  trackedSelectionLoading?: boolean
  open: boolean
  beforeState: RolePlayState
  historyId: string | null
  serverChatId: string | null
  characterId?: string | number | null
  trackedCharacterDraft?: boolean
  currentSystemPrompt?: string | null
  ragPinnedResultIds?: string[]
  savedRolePlaySetups?: StartupTemplateBundle[]
  savedSetupDraftName?: string
  savedSetupNameFallback?: string
  onClose: () => void
  /** Behavior is this chat's instructions: edited in the Instructions sheet. */
  onEditInstructions?: () => void
  onApply: (payload: RolePlaySetupApplyPayload, context?: RolePlayApplyContext) => boolean | void | Promise<boolean | void>
  /** Retain the initiating action; admit only its exact synchronous producer receipts. */
  captureApplyGuard?: () => RolePlayApplyGuard
  onSavedSetupDraftNameChange?: (name: string) => void
  onSaveRolePlaySetup?: (payload: RolePlaySetupSavePayload) => void
  onPreviewSavedSetup?: (id: string) => void
  onApplySavedSetup?: (setup: StartupTemplateBundle, context?: RolePlayApplyContext) => boolean | void | Promise<boolean | void>
  onSavedSetupApplied?: () => void
  onRenameSavedSetup?: (id: string, name: string) => void
  onDeleteSavedSetup?: (id: string) => void
  returnFocusRef?: React.RefObject<HTMLElement>
  /** A request to open the assistant picker that opened this sheet; its picker opens once mounted. */
  openPickerRequest?: AssistantSelectOpenDetail | null
  onPickerRequestHandled?: () => void
  /** Lets Behavior say "{{name}}'s own prompt" when a saved character chat sends the character's. */
  instructionsCharacter?: InstructionsCharacter | null
}

const recomputeActive = (state: Omit<RolePlayState, "active">): RolePlayState => ({
  ...state,
  active: Boolean(
    state.identity ||
      state.behavior ||
      state.scene ||
      state.generationStyle ||
      state.context.pinnedCount > 0 ||
      state.context.hasExternalContext
  )
})

const getDraft = (draft: ActorSettings | null): ActorSettings =>
  draft ?? createDefaultActorSettings()

const isPresetKey = (value: string | null | undefined): value is PresetKey =>
  PRESETS.some((preset) => preset.key === value)

export const RolePlaySetupDrawer: React.FC<RolePlaySetupDrawerProps> = ({
  open,
  trackedSelectionLoading = false,
  beforeState,
  historyId,
  serverChatId,
  characterId,
  trackedCharacterDraft,
  currentSystemPrompt,
  ragPinnedResultIds = [],
  savedRolePlaySetups = [],
  savedSetupDraftName = "",
  savedSetupNameFallback = "New setup",
  onClose,
  onEditInstructions,
  onApply,
  captureApplyGuard,
  onSavedSetupDraftNameChange,
  onSaveRolePlaySetup,
  onPreviewSavedSetup,
  onApplySavedSetup,
  onSavedSetupApplied,
  onRenameSavedSetup,
  onDeleteSavedSetup,
  returnFocusRef,
  openPickerRequest = null,
  onPickerRequestHandled,
  instructionsCharacter
}) => {
  const { t } = useTranslation(["playground", "common", "option"])
  const personaGuidanceId = React.useId()
  const savedSetupsId = React.useId()
  const [previewOpen, setPreviewOpen] = React.useState(false)
  const [savedSetupsOpen, setSavedSetupsOpen] = React.useState(false)
  // Opened to start a character chat (a request with applyAs): the first pick applies at once,
  // through Apply. Opened from its row, picks stay staged until Apply.
  const applyOnPickRef = React.useRef(Boolean(openPickerRequest?.applyAs))
  const [applyPick, setApplyPick] = React.useState(false)
  const applyIfRequested = React.useCallback(() => {
    if (!applyOnPickRef.current) return
    applyOnPickRef.current = false
    setApplyPick(true)
  }, [])
  React.useEffect(() => {
    if (!openPickerRequest) return
    onPickerRequestHandled?.()
    // After this render, so the sheet's own picker is listening.
    const frame = window.requestAnimationFrame(() => dispatchOpenAssistantSelect(openPickerRequest))
    return () => window.cancelAnimationFrame(frame)
    // Once, on mount: the request belongs to the open that mounted the sheet.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const applyScene = useActorStore(state => state.applyScene)
  const [modal, modalContextHolder] = Modal.useModal()
  const editRevisionRef = React.useRef(0)
  const baselineSceneRef = React.useRef<string | undefined>(undefined)
  const sceneReadRef = React.useRef<ActorSceneRead | null>(null)
  const sceneReviewRef = React.useRef<object | null>(null)
  const [reviewingScene, setReviewingScene] = React.useState(false)
  const sceneAccountRef = React.useRef<ActorSettingsTarget["account"]>(undefined)
  const [profileUnavailable, setProfileUnavailable] = React.useState(false)
  const [loading, setLoading] = React.useState(false)
  const [saving, setSaving] = React.useState(false)
  const applyingRef = React.useRef(false)
  const applyingDestinationRef = React.useRef<{
    historyId: string | null
    serverChatId: string | null
    isCurrent: () => boolean
    sceneTarget: ActorSettingsTarget
    expectedRecord: ActorSceneRecord | null
  } | null>(null)
  const acceptedSettingsRef = React.useRef<{
    intent: string
    destination: NonNullable<typeof applyingDestinationRef.current>
  } | null>(null)
  const settingsApplicationRef = React.useRef<{
    id: object
    intent: string
    destination: NonNullable<typeof applyingDestinationRef.current> | null
  } | null>(null)
  const activeAttemptRef = React.useRef<object | null>(null)
  const pendingCharacterRef = React.useRef<{
    attempt: object
    source: typeof characterId
    expected: string | null
  } | null>(null)
  const mountedRef = React.useRef(true)
  const lifetimeRef = React.useRef({ open, revision: 0 })
  if (lifetimeRef.current.open !== open) {
    lifetimeRef.current = { open, revision: lifetimeRef.current.revision + 1 }
    acceptedSettingsRef.current = null
    settingsApplicationRef.current = null
    applyingDestinationRef.current = null
    activeAttemptRef.current = null
    applyingRef.current = false
  }
  // Copy updates must not reload the owned scene over staged edits.
  const translationRef = React.useRef(t)
  translationRef.current = t
  const scopeRef = React.useRef({ open, historyId, serverChatId })
  scopeRef.current = { open, historyId, serverChatId }
  React.useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])
  const contentRef = React.useRef<HTMLDivElement>(null)
  const [sceneDraft, setSceneDraft] = React.useState<ActorSettings | null>(null)
  const [stagedIdentity, setStagedIdentity] =
    React.useState<AssistantSelection | null>(null)
  const [applyError, setApplyError] = React.useState<string | null>(null)
  const [clearIdentity, setClearIdentity] = React.useState(false)
  const [sceneLoadError, setSceneLoadError] = React.useState<string | null>(null)
  const [sceneReadRevision, setSceneReadRevision] = React.useState(0)
  const readSourceRef = React.useRef<(() => boolean) | null>(null)
  const dismissalSourceRef = React.useRef<(() => boolean) | null>(null)
  const loadedSceneRef = React.useRef<RolePlayApplyGuard | null>(null)
  const draftRevision = useStoreMessageOption((state) => state.chatDraftRevision)
  const restoreRevision = usePlaygroundSessionStore(
    (state) => state.restoreRevision
  )
  const selectionRevision = usePlaygroundSessionStore(
    (state) => state.sourceSelectionRevision
  )
  const historySelection = useHistorySelectionContext()
  const { sceneHistoryId, isSceneHistoryIdCurrent } = useActorSceneHistoryId(historySelection, historyId, serverChatId)
  const personaIdentityUnavailable = isProtectedTrackedPersonaUnavailable(Boolean(historySelection), stagedIdentity?.kind, getAssistantSelectionMode(stagedIdentity))
  // The same rule Apply routes by, so a row says "Starts a new chat" only when it will.
  const switchChat = useStoreMessageOption(
    useShallow((state): SwitchChat => ({
      serverChatId: state.serverChatId,
      historyId: state.historyId,
      temporaryChat: state.temporaryChat,
      serverChatMetaLoaded: state.serverChatMetaLoaded,
      serverChatAssistantKind: state.serverChatAssistantKind,
      serverChatAssistantId: state.serverChatAssistantId,
      serverChatCharacterId: state.serverChatCharacterId
    }))
  )
  const switchHistory = {
    present: Boolean(historySelection),
    ownerKind: historySelection?.getCurrent().owner?.kind ?? null
  }
  const startsNewChat = (selection: AssistantSelection | null) =>
    assistantSwitchStartsNewChat(selection, switchChat, switchHistory)
  const newChatNote = t("playground:composer.startsNewChat", "Starts a new chat")
  const instructionsSummary = useInstructionsSummary()
  const avatarHostReady = useBuddyManagementStore((state) => state.hostReady)
  const avatarName = useBuddyManagementStore((state) => state.currentName)
  const historySelectionRef = React.useRef(historySelection)
  historySelectionRef.current = historySelection
  const selectionSignal = historySelection?.getSignal()
  const captureSelectionFence = historySelection?.fence
  // Identity storage can publish before Apply receives its destination.
  // Keep the source scene only for this attempt's expected character.
  const pendingCharacter = pendingCharacterRef.current
  const sceneCharacterId =
    pendingCharacter &&
    pendingCharacter.attempt === activeAttemptRef.current &&
    pendingCharacter.expected === (characterId == null ? null : String(characterId))
      ? pendingCharacter.source
      : characterId
  const sceneView = {
    open,
    historyId: sceneHistoryId,
    serverChatId,
    characterId: sceneCharacterId,
    draftRevision,
    restoreRevision,
    selectionRevision,
    sceneReadRevision,
    selectionSignal,
    captureSelectionFence,
    captureApplyGuard
  }
  const sceneViewRef = React.useRef(sceneView)
  if (
    Object.keys(sceneView).some(
      (key) =>
        sceneView[key as keyof typeof sceneView] !==
        sceneViewRef.current[key as keyof typeof sceneView]
    )
  )
    sceneViewRef.current = sceneView
  const renderedSceneView = sceneViewRef.current


  const dismissalSource = dismissalSourceRef.current
  const loadedScene = loadedSceneRef.current
  const isDraftCurrent = React.useCallback(() => mountedRef.current &&
    !applyingRef.current && sceneViewRef.current === renderedSceneView &&
    Boolean(loadedScene?.()), [loadedScene, renderedSceneView])
  const stage = React.useCallback((change: () => void) => {
    if (!isDraftCurrent()) return
    editRevisionRef.current++
    change()
  }, [isDraftCurrent])

  const closeAndReturnFocus = React.useCallback((returnFocus = true) => {
    if (applyingRef.current) return
    onClose()
    // The parent can unmount the drawer immediately; restore after its portal
    // has released background focus suppression.
    if (returnFocus)
      window.requestAnimationFrame(() => returnFocusRef?.current?.focus())
  }, [onClose, returnFocusRef])

  /** `then` runs after the sheet closes (never on "Keep editing"), and takes focus instead of the opener. */
  const requestClose = React.useCallback((then?: () => void) => {
    if (
      !mountedRef.current ||
      !scopeRef.current.open ||
      applyingRef.current ||
      sceneViewRef.current !== renderedSceneView ||
      dismissalSourceRef.current !== dismissalSource ||
      !dismissalSource?.()
    )
      return
    const dirty =
      stagedIdentity !== null ||
      clearIdentity ||
      (baselineSceneRef.current !== undefined &&
        JSON.stringify(sceneDraft) !== baselineSceneRef.current)
    if (!dirty) {
      closeAndReturnFocus(!then)
      then?.()
      return
    }
    const revision = editRevisionRef.current
    const lifetimeRevision = lifetimeRef.current.revision
    const canDismiss = () =>
      dismissalSourceRef.current === dismissalSource &&
      dismissalSource() &&
      mountedRef.current &&
      scopeRef.current.open &&
      !applyingRef.current &&
      sceneViewRef.current === renderedSceneView &&
      lifetimeRef.current.revision === lifetimeRevision &&
      editRevisionRef.current === revision
    modal.confirm({
      title: t(
        "playground:composer.discardSetupTitle",
        "Discard unsaved changes?"
      ),
      content: t(
        "playground:composer.discardSetupHelp",
        "Your character and scene changes will be discarded."
      ),
      okText: t("common:discard", "Discard"),
      cancelText: t("common:keepEditing", "Keep editing"),
      onOk: () => {
        if (!canDismiss()) return
        closeAndReturnFocus(!then)
        then?.()
      }
    })
  }, [
    clearIdentity,
    closeAndReturnFocus,
    dismissalSource,
    modal,
    renderedSceneView,
    sceneDraft,
    stagedIdentity,
    t
  ])

  React.useEffect(() => {
    if (!open || saving) return
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.isComposing) return
      const content = contentRef.current
      const dialog = content?.closest('[role="dialog"]')
      const target = event.target instanceof Element ? event.target : null
      // Shell capture handlers can stop Ant's bubble listener. Keep dismissal
      // local to this drawer, leaving nested menus and dialogs in control.
      if (!dialog || target?.closest('[role="dialog"]') !== dialog) return
      if (content?.querySelector('[aria-expanded="true"]')) return
      event.preventDefault()
      event.stopPropagation()
      requestClose()
    }
    window.addEventListener("keydown", handleEscape, true)
    return () => window.removeEventListener("keydown", handleEscape, true)
  }, [open, saving, requestClose])

  React.useEffect(() => {
    if (!open) return
    const ownDestination = applyingDestinationRef.current
    // The exact acknowledged destination can precede its parent props publication.
    if (ownDestination?.isCurrent()) return

    acceptedSettingsRef.current = null
    settingsApplicationRef.current = null
    applyingDestinationRef.current = null
    activeAttemptRef.current = null
    applyingRef.current = false
    setSaving(false)
    let cancelled = false
    const applyIsCurrent: RolePlayApplyGuard =
      captureApplyGuard?.() ?? (() => true)
    const hadAuthority = applyIsCurrent()
    const selectionIsCurrent = captureSelectionFence?.() ?? (() => true)
    const sourceView = sceneViewRef.current
    const target = captureCurrentActorSceneTarget(historySelectionRef.current, () => true, isSceneHistoryIdCurrent)
    const draftAccount = historySelectionRef.current?.draftAccount
    const account =
      draftAccount?.requestScope &&
      draftAccount.isCurrent() &&
      chatDraftOwnerKey(draftAccount.requestScope) === target?.accountKey
        ? {
            requestScope: structuredClone(draftAccount.requestScope),
            isCurrent: draftAccount.isCurrent
          }
        : !draftAccount
          ? target?.account
          : undefined
    const source = useStoreMessageOption.getState()
    const propsMatchSource =
      isSceneHistoryIdCurrent(source.historyId, scopeRef.current.historyId) && source.serverChatId === serverChatId
    const viewIsCurrent = () =>
      Object.keys(sourceView).every(
        (key) =>
          key === "restoreRevision" ||
          sceneViewRef.current[key as keyof typeof sceneView] ===
            sourceView[key as keyof typeof sourceView]
      )
    const sourceGuard = captureChatDraftSource(
      () => !cancelled && selectionIsCurrent() && viewIsCurrent(), isSceneHistoryIdCurrent
    )
    const sourceIsCurrent = sourceGuard.isCurrent
    const isCurrent: RolePlayApplyGuard = Object.assign(
      () => sourceIsCurrent() && applyIsCurrent() && target?.isCurrent() === true,
      {
        ...(applyIsCurrent.acceptNextAction
          ? {
              acceptNextAction: (revision: number) =>
                sourceIsCurrent() &&
                target?.isCurrent() === true &&
                account?.isCurrent() !== false &&
                applyIsCurrent.acceptNextAction?.(revision) === true
            }
          : {}),
        acceptRestoreCancelled: (revision: number) => {
          if (
            cancelled ||
            !selectionIsCurrent() ||
            !viewIsCurrent() ||
            target?.isCurrent() !== true ||
            account?.isCurrent() === false
          )
            return false
          if (
            applyIsCurrent.acceptRestoreCancelled
              ? !applyIsCurrent.acceptRestoreCancelled(revision)
              : !applyIsCurrent()
          )
            return false
          return sourceGuard.acceptRestoreCancelled(revision) && isCurrent()
        }
      }
    )
    readSourceRef.current = isCurrent
    // Unverified error panels can dismiss without granting settings authority.
    dismissalSourceRef.current = () =>
      sourceIsCurrent() && (!hadAuthority || applyIsCurrent())
    loadedSceneRef.current = null
    sceneReadRef.current = null
    sceneReviewRef.current = null
    setReviewingScene(false)
    sceneAccountRef.current = account
    baselineSceneRef.current = undefined
    setProfileUnavailable(false)
    setApplyError(null)
    if (!target || !propsMatchSource || !isCurrent()) {
      setLoading(false)
      setSceneLoadError(
        translationRef.current(
          "playground:composer.sceneLoadError",
          "Scene settings could not be loaded. Existing chat setup was left unchanged."
        )
      )
      return () => {
        cancelled = true
      }
    }
    setLoading(true)
    setSceneDraft(null)
    setStagedIdentity(null)
    setClearIdentity(false)
    setSceneLoadError(null)

    const load = async () => {
      try {
        const read = await getActorSceneForChat({
          target,
          characterId: sceneCharacterId,
          validate_lease: isCurrent
        })
        if (!isCurrent()) return
        sceneReadRef.current = read
        loadedSceneRef.current = isCurrent
        setProfileUnavailable(read.profileUnavailable)
        baselineSceneRef.current = JSON.stringify(read.settings)
        setSceneDraft(read.settings)
      } catch (error) {
        // A retired owner invalidates its pending read when the sheet closes
        // or the chat changes. Only that cancellation is expected.
        if (
          !isCurrent() &&
          error instanceof Error &&
          error.cause instanceof Error &&
          error.cause.message === "actor_settings_scope_changed"
        ) return
        console.error("Failed to load role-play scene settings", error)
        if (isCurrent()) {
          setSceneLoadError(
            translationRef.current(
              "playground:composer.sceneLoadError",
              "Scene settings could not be loaded. Existing chat setup was left unchanged."
            )
          )
        }
      } finally {
        if (isCurrent()) {
          setLoading(false)
        }
      }
    }

    void load()
    return () => {
      if (!applyingDestinationRef.current?.isCurrent()) cancelled = true
    }
  }, [
    sceneCharacterId,
    sceneHistoryId,
    isSceneHistoryIdCurrent,
    open,
    serverChatId,
    draftRevision,
    restoreRevision,
    selectionRevision,
    sceneReadRevision,
    selectionSignal,
    captureSelectionFence,
    captureApplyGuard
  ])

  const scenePreview = React.useMemo(
    () => summarizeRolePlayScene(sceneDraft),
    [sceneDraft]
  )

  const afterState = React.useMemo(() => {
    const next = {
      identity: clearIdentity ? null : stagedIdentity ?? beforeState.identity,
      behavior: beforeState.behavior,
      scene: scenePreview.active
        ? {
            active: true,
            summary: scenePreview.summary
          }
        : null,
      generationStyle: beforeState.generationStyle,
      context: beforeState.context
    }
    return recomputeActive(next)
  }, [
    beforeState.behavior,
    beforeState.context,
    beforeState.generationStyle,
    beforeState.identity,
    clearIdentity,
    scenePreview.active,
    scenePreview.summary,
    stagedIdentity
  ])

  const updateSceneEnabled = React.useCallback((checked: boolean) => {
    stage(() => setSceneDraft((current) => ({ ...getDraft(current), isEnabled: checked })))
  }, [stage])

  const updateSceneNotes = React.useCallback(
    (event: React.ChangeEvent<HTMLTextAreaElement>) => {
      const value = event.target.value
      stage(() => setSceneDraft((current) => ({ ...getDraft(current), notes: value })))
    },
    [stage]
  )

  const updateAspectValue = React.useCallback(
    (aspectId: string, value: string) => {
      stage(() => setSceneDraft((current) => {
        const base = getDraft(current)
        return {
          ...base,
          aspects: (base.aspects || []).map((aspect) =>
            aspect.id === aspectId ? { ...aspect, value } : aspect
          )
        }
      }))
    },
    [stage]
  )

  const applyWithScene = React.useCallback(
    async (
      scene: ActorSettings | null,
      intent: string,
      applySettings: (
        context: RolePlayApplyContext
      ) => boolean | void | Promise<boolean | void>,
      onApplied?: () => void,
      expectedCharacterId?: string | null
    ) => {
      if (
        sceneViewRef.current !== renderedSceneView ||
        applyingRef.current ||
        loading ||
        sceneLoadError ||
        !loadedSceneRef.current?.()
      )
        return
      const original = sceneReadRef.current
      const originalAccount = sceneAccountRef.current
      if (!original) return
      const sceneProposal = scene ? structuredClone(scene) : null
      const attempt = {}
      sceneReviewRef.current = null
      activeAttemptRef.current = attempt
      applyingRef.current = true
      setSaving(true)
      setApplyError(null)
      const lifetimeRevision = lifetimeRef.current.revision
      let settingsAccepted = false
      const sourceIsCurrent = loadedSceneRef.current
      let isCurrent = () =>
        Boolean(sourceIsCurrent?.()) &&
        mountedRef.current &&
        lifetimeRef.current.revision === lifetimeRevision &&
        scopeRef.current.open &&
        isSceneHistoryIdCurrent(scopeRef.current.historyId, historyId) &&
        scopeRef.current.serverChatId === serverChatId
      try {
        let application = settingsApplicationRef.current
        if (
          !application ||
          application.intent !== intent ||
          (application.destination && !application.destination.isCurrent())
        ) {
          application = { id: {}, intent, destination: null }
          settingsApplicationRef.current = application
        }
        const proposal = application
        let destination = {
          historyId,
          serverChatId,
          sceneTarget: original.target,
          expectedRecord: original.originalRecord
        }
        let notified = false
        const onDestination: NonNullable<
          RolePlayApplyContext["onDestination"]
        > = (next) => {
          notified = true
          const sameTarget =
            !next.sceneTarget || next.sceneTarget.key === original.target.key
          const target = sameTarget ? original.target : next.sceneTarget!
          if (
            (!sameTarget &&
              (target.address?.kind !== "fresh" ||
                !originalAccount ||
                !originalAccount.isCurrent() ||
                target.accountKey !== original.target.accountKey)) ||
            !target.isCurrent()
          ) {
            isCurrent = () => false
            return
          }
          destination = {
            historyId: next.historyId,
            serverChatId: next.serverChatId,
            sceneTarget: target,
            expectedRecord: sameTarget ? original.originalRecord : null
          }
          const destinationHistoryIdCurrent = (current: string | null, original: string | null) => target.address?.kind === "native" ? isSceneHistoryIdCurrent(current, original) : current === original
          const restoreRevision =
            usePlaygroundSessionStore.getState().restoreRevision
          const acknowledgedView = sceneViewRef.current
          const acknowledgedSignal = historySelectionRef.current?.getSignal()
          let acknowledgedSourceIsCurrent = () => true
          const originalCharacter =
            characterId == null ? null : String(characterId)
          isCurrent = () => {
            const current = useStoreMessageOption.getState()
            const props = scopeRef.current
            const propsMatch =
              (destinationHistoryIdCurrent(props.historyId, historyId) &&
                props.serverChatId === serverChatId) ||
              (destinationHistoryIdCurrent(props.historyId, next.historyId) &&
                props.serverChatId === next.serverChatId)
            return (
              mountedRef.current &&
              lifetimeRef.current.revision === lifetimeRevision &&
              next.isCurrent() &&
              target.isCurrent() &&
              originalAccount?.isCurrent() !== false &&
              acknowledgedSourceIsCurrent() &&
              sceneViewRef.current.sceneReadRevision ===
                renderedSceneView.sceneReadRevision &&
              sceneViewRef.current.captureApplyGuard ===
                acknowledgedView.captureApplyGuard &&
              sceneViewRef.current.captureSelectionFence ===
                acknowledgedView.captureSelectionFence &&
              historySelectionRef.current?.getSignal() === acknowledgedSignal &&
              [originalCharacter, expectedCharacterId].includes(
                sceneViewRef.current.characterId == null
                  ? null
                  : String(sceneViewRef.current.characterId)
              ) &&
              props.open &&
              propsMatch &&
              destinationHistoryIdCurrent(current.historyId, next.historyId) &&
              current.serverChatId === next.serverChatId &&
              usePlaygroundSessionStore.getState().restoreRevision ===
                restoreRevision
            )
          }
          if (isCurrent()) {
            // Model retirement blocks writes, but must still allow this source to dismiss.
            const applyIsCurrent = captureApplyGuard?.() ?? (() => true)
            const selectionIsCurrent = captureSelectionFence?.() ?? (() => true)
            acknowledgedSourceIsCurrent = captureChatDraftSource(
              () => applyIsCurrent() && selectionIsCurrent(), destinationHistoryIdCurrent
            ).isCurrent
            dismissalSourceRef.current = acknowledgedSourceIsCurrent
          }
          proposal.destination = { ...destination, isCurrent }
          applyingDestinationRef.current = proposal.destination
          loadedSceneRef.current = isCurrent
        }
        const accepted = acceptedSettingsRef.current
        if (accepted?.intent === intent && accepted.destination.isCurrent()) {
          destination = accepted.destination
          isCurrent = accepted.destination.isCurrent
          applyingDestinationRef.current = accepted.destination
        } else {
          acceptedSettingsRef.current = null
          const applied = await applySettings({
            applicationId: proposal.id,
            isCurrent: () => Boolean(isCurrent()),
            ...(sourceIsCurrent?.acceptNextAction
              ? {
                  onActionStarted: (() => {
                    let accepted = false
                    return (revision: number) => {
                      if (
                        accepted ||
                        activeAttemptRef.current !== attempt ||
                        !mountedRef.current ||
                        lifetimeRef.current.revision !== lifetimeRevision ||
                        !scopeRef.current.open ||
                        sourceIsCurrent.acceptNextAction?.(revision) !== true
                      )
                        return false
                      accepted = true
                      if (!isCurrent()) return false
                      if (expectedCharacterId !== undefined) {
                        pendingCharacterRef.current = {
                          attempt,
                          source: characterId,
                          expected: expectedCharacterId
                        }
                      }
                      return true
                    }
                  })()
                }
              : {}),
            onRestoreCancelled: (() => {
              let accepted = false
              return (revision: number) => {
                if (
                  accepted ||
                  activeAttemptRef.current !== attempt ||
                  !mountedRef.current ||
                  lifetimeRef.current.revision !== lifetimeRevision ||
                  !scopeRef.current.open ||
                  sourceIsCurrent?.acceptRestoreCancelled?.(revision) !== true ||
                  !isCurrent()
                )
                  return false
                accepted = true
                proposal.destination = { ...destination, isCurrent }
                applyingDestinationRef.current = proposal.destination
                return true
              }
            })(),
            onDestination
          })
          if (applied === false) return
          // Silent callers can retain only the still-current original destination.
          if (!notified && isCurrent()) {
            onDestination({
              historyId,
              serverChatId,
              sceneTarget: original.target,
              isCurrent
            })
          }
          if (!isCurrent()) return
          acceptedSettingsRef.current = {
            intent,
            destination: { ...destination, isCurrent }
          }
        }
        settingsAccepted = true
        if (sceneProposal) {
          const saved = await saveActorSettingsForChat({
            historyId: destination.historyId,
            serverChatId: destination.serverChatId,
            settings: sceneProposal,
            target: destination.sceneTarget,
            expectedRecord: destination.expectedRecord,
            validate_lease: isCurrent
          })
          if (!isCurrent()) return
          if (!saved) throw new Error("Scene settings save failed")
          const preview = summarizeRolePlayScene(sceneProposal)
          if (
            !applyScene({
              target: destination.sceneTarget,
              settings: sceneProposal,
              preview: preview.prompt,
              tokenCount: preview.tokenCount
            })
          )
            return
          if (!isCurrent()) return
        }
        if (!isCurrent()) return
        onApplied?.()
        if (!isCurrent()) return
        acceptedSettingsRef.current = null
        settingsApplicationRef.current = null
        applyingRef.current = false
        closeAndReturnFocus()
      } catch (error) {
        if (!isCurrent()) return
        setApplyError(
          nativeCharacterPreflightMessage(error, t) ??
            (settingsAccepted
              ? t(
                  "playground:composer.rolePlayScenePartialSaveError",
                  "The character was applied, but the scene couldn't be saved. Your changes are still here; retry Apply."
                )
              : t(
                  "playground:composer.rolePlayApplyError",
                  "Settings could not be applied. Your draft is still here; retry Apply."
                ))
        )
      } finally {
        if (pendingCharacterRef.current?.attempt === attempt) pendingCharacterRef.current = null
        if (activeAttemptRef.current === attempt) {
          activeAttemptRef.current = null
          applyingDestinationRef.current =
            acceptedSettingsRef.current?.destination.isCurrent()
              ? acceptedSettingsRef.current.destination
              : settingsApplicationRef.current?.destination?.isCurrent()
                ? settingsApplicationRef.current.destination
                : null
          applyingRef.current = false
          if (
            mountedRef.current &&
            lifetimeRef.current.revision === lifetimeRevision
          )
            setSaving(false)
        }
      }
    },
    [
      closeAndReturnFocus,
      isSceneHistoryIdCurrent,
      captureApplyGuard,
      captureSelectionFence,
      characterId,
      historyId,
      loading,
      sceneLoadError,
      renderedSceneView,
      serverChatId,
      applyScene,
      t
    ]
  )

  const handleApply = React.useCallback(async () => {
    if (personaIdentityUnavailable) return
    const payload: RolePlaySetupApplyPayload = {}
    if (clearIdentity) payload.clearIdentity = true
    else if (stagedIdentity) payload.identitySelection = stagedIdentity

    const intent = JSON.stringify(payload)
    if (sceneDraft) {
      payload.sceneSettings = sceneDraft
    }

    await applyWithScene(sceneDraft, intent, (context) => onApply(payload, context), undefined,
      clearIdentity || stagedIdentity?.kind === "persona" ? null : stagedIdentity?.id)
  }, [
    applyWithScene,
    clearIdentity,
    onApply,
    personaIdentityUnavailable,
    sceneDraft,
    stagedIdentity
  ])

  // The requested pick applies once Apply could be pressed (the same conditions as its button).
  const applyAllowed = !personaIdentityUnavailable && !loading && !reviewingScene && !sceneLoadError
  React.useEffect(() => {
    if (!applyPick || !applyAllowed || !loadedSceneRef.current?.()) return
    setApplyPick(false)
    void handleApply()
  }, [applyAllowed, applyPick, handleApply])

  const reviewSavedScene = React.useCallback(async () => {
    const accepted = acceptedSettingsRef.current
    const destination = accepted?.destination
    if (
      !accepted ||
      !destination?.isCurrent() ||
      !isDraftCurrent() ||
      reviewingScene
    )
      return
    const revision = editRevisionRef.current
    const lifetime = lifetimeRef.current.revision
    const attempt = {}
    sceneReviewRef.current = attempt
    const isCurrent = () =>
      sceneReviewRef.current === attempt &&
      acceptedSettingsRef.current === accepted &&
      destination.isCurrent() &&
      isDraftCurrent() &&
      editRevisionRef.current === revision &&
      lifetimeRef.current.revision === lifetime
    setReviewingScene(true)
    try {
      const read = await getActorSceneForChat({
        target: destination.sceneTarget,
        validate_lease: isCurrent
      })
      if (!isCurrent()) return
      modal.confirm({
        title: t(
          "playground:composer.sceneReviewTitle",
          "Review the current saved scene"
        ),
        content: (
          <div>
            <p>
              {t(
                "playground:composer.sceneReviewHelp",
                "Your staged edits are still in the editor. Review the saved scene below before choosing to use your edits. Save will still check for newer changes."
              )}
            </p>
            <pre className="max-h-64 overflow-auto whitespace-pre-wrap">
              {
                summarizeRolePlayScene({ ...read.settings, isEnabled: true })
                  .prompt
              }
            </pre>
          </div>
        ),
        okText: t(
          "playground:composer.sceneReviewUseEdits",
          "Use my staged edits"
        ),
        cancelText: t("common:keepEditing", "Keep editing"),
        onOk: () => {
          if (!isCurrent()) return
          sceneReviewRef.current = null
          destination.expectedRecord = read.originalRecord
          sceneReadRef.current = read
          setApplyError(null)
        },
        onCancel: () => {
          if (sceneReviewRef.current === attempt) sceneReviewRef.current = null
        }
      })
    } catch (error) {
      console.error("Failed to review saved role-play scene", error)
      if (isCurrent())
        setApplyError(
          t(
            "playground:composer.sceneLoadError",
            "Scene settings could not be loaded. Existing chat setup was left unchanged."
          )
        )
      if (sceneReviewRef.current === attempt) sceneReviewRef.current = null
    } finally {
      if (mountedRef.current && lifetimeRef.current.revision === lifetime)
        setReviewingScene(false)
    }
  }, [isDraftCurrent, modal, reviewingScene, t])

  const buildRolePlaySetupSavePayload =
    React.useCallback((): RolePlaySetupSavePayload => {
      const identity =
        afterState.identity &&
        (afterState.identity.kind === "character" ||
          afterState.identity.kind === "persona") &&
        afterState.identity.id &&
        afterState.identity.name
          ? {
              kind: afterState.identity.kind,
              id: afterState.identity.id,
              name: afterState.identity.name
            }
          : null
      const behaviorPrompt = String(currentSystemPrompt || "").trim()
      // A library prompt alone has no text here to save; saving its name
      // would label a setup that restores nothing.
      const behavior =
        afterState.behavior &&
        !(afterState.behavior.source === "custom" && !behaviorPrompt)
          ? {
              source: afterState.behavior.source,
              templateId: afterState.behavior.templateId ?? null,
              templateTitle: afterState.behavior.title ?? null,
              templateCategory: null,
              systemPrompt: behaviorPrompt,
              modified: afterState.behavior.modified
            }
          : null
      const generationKey = isPresetKey(afterState.generationStyle?.key)
        ? afterState.generationStyle.key
        : null
      const generationPreset = generationKey
        ? PRESETS.find((preset) => preset.key === generationKey)
        : null
      const context =
        beforeState.context.pinnedCount > 0
          ? {
              ragPinnedCount: beforeState.context.pinnedCount,
              ragPinnedResultIds: ragPinnedResultIds.slice(0, 12)
            }
          : null
      const rolePlay: StartupTemplateRolePlayMetadata = {
        source: "role-play-setup",
        identity,
        behavior,
        scene: scenePreview.active ? getDraft(sceneDraft) : null,
        generation:
          generationKey && generationPreset
            ? {
                presetKey: generationKey,
                settings: generationPreset.settings
              }
            : null,
        context
      }
      return {
        name: savedSetupDraftName.trim() || savedSetupNameFallback,
        rolePlay
      }
    }, [
      afterState.behavior,
      afterState.generationStyle?.key,
      afterState.identity,
      beforeState.context.pinnedCount,
      currentSystemPrompt,
      ragPinnedResultIds,
      savedSetupDraftName,
      savedSetupNameFallback,
      sceneDraft,
      scenePreview.active
    ])

  const handleSaveCurrentRolePlaySetup = React.useCallback(() => {
    if (!onSaveRolePlaySetup || !isDraftCurrent()) return
    onSaveRolePlaySetup(buildRolePlaySetupSavePayload())
  }, [buildRolePlaySetupSavePayload, isDraftCurrent, onSaveRolePlaySetup])

  const handleApplySavedSetup = React.useCallback(
    async (setup: StartupTemplateBundle) => {
      const nextScene =
        setup.rolePlay?.source === "role-play-setup"
          ? setup.rolePlay.scene ?? createDefaultActorSettings()
          : null
      const intent = JSON.stringify({
        ...setup,
        rolePlay: setup.rolePlay ? { ...setup.rolePlay, scene: null } : null
      })
      await applyWithScene(
        nextScene,
        intent,
        (context) => onApplySavedSetup?.(setup, context),
        onSavedSetupApplied,
        setup.rolePlay
          ? setup.rolePlay.identity?.kind === "character" ? String(setup.rolePlay.identity.id) : null
          : setup.character?.id == null ? null : String(setup.character.id)
      )
    },
    [applyWithScene, onApplySavedSetup, onSavedSetupApplied]
  )

  const draft = getDraft(sceneDraft)
  // The character and scene draft lock while loading, saving or after a failed scene read; Avatar, Behavior and the Scene Director don't edit it.
  const draftLocked = saving || loading || Boolean(sceneLoadError) || !isDraftCurrent()
  const selectedIdentity: AssistantSelection | null = clearIdentity
    ? null
    : stagedIdentity ??
      (
        beforeState.identity?.kind !== "assistant" &&
        beforeState.identity?.id && beforeState.identity.name
          ? {
              kind: beforeState.identity.kind,
              id: beforeState.identity.id,
              name: beforeState.identity.name
            }
          : null
      )
  const aspects = draft.aspects ?? []
  const liveDraft = useStoreMessageOption(state => state.chatDraftAddress)
  const nativeCharacter = useStoreMessageOption(state => state.serverChatCharacterId)
  const owner = historySelection?.getCurrent().owner
  const account = historySelection?.draftAccount
  const playerScope = serverChatId
    ? isSavedRoleplayConversation(historySelection) && owner?.kind === "native" &&
      owner.conversation_id === serverChatId && owner.validate_lease() &&
      String(nativeCharacter) === selectedIdentity?.id ? owner.request_scope : null
    : trackedCharacterDraft && !historyId && liveDraft?.kind === "fresh" &&
      !liveDraft.temporary && liveDraft.scope.type === "global" && account?.isCurrent()
        ? account.requestScope : null
  const playerOwner = playerScope ? chatDraftOwnerKey(playerScope) : null
  const playerAspect = aspects.find(aspect => aspect.target === "user" && aspect.key === "user_role")
  const hiddenSceneDetails = countHiddenSceneDetails(draft) - (playerAspect?.value?.trim() ? 1 : 0)
  const playerRoleHint = playerRoleGuidance({
    savedCharacter: isSavedRoleplayConversation(historySelection),
    trackedCharacter: Boolean(historySelection && stagedIdentity?.kind === "character" && getAssistantSelectionMode(stagedIdentity) !== "overlay"),
    templateIgnoresScene: draft.templateMode === "ignore",
    enabled: draft.isEnabled,
    character: selectedIdentity?.kind === "character"
  })

  return (
    <Modal
      closeIcon={<X className="h-4 w-4 text-text-muted" aria-hidden="true" />}
      width={600}
      open={open}
      onCancel={() => requestClose()}
      maskClosable={false}
      keyboard={!saving}
      footer={
        <div className="space-y-2 break-words text-body">
          {personaIdentityUnavailable && (
            <p id={personaGuidanceId} role="status" className="text-text-muted">
              {t("option:assistant.trackedPersonaUnavailable", "Tracked persona chat is unavailable here. Use a persona prompt overlay in a regular chat, or choose a character for tracked chat.")}
            </p>
          )}
          {applyError ? (
            <p role="alert" className="rounded-md border border-danger/40 bg-danger/10 p-2 text-text">
              {applyError}
            </p>
          ) : null}
          {sceneLoadError && !readSourceRef.current?.() ? (
            <p>
              {t(
                "playground:composer.sceneSourceUnavailable",
                "Close this panel and check your account verification and selected chat before reopening scene settings."
              )}
            </p>
          ) : null}
          <div className="flex flex-wrap items-center justify-between gap-2">
            {onSaveRolePlaySetup &&
            onSavedSetupDraftNameChange &&
            onPreviewSavedSetup &&
            onApplySavedSetup &&
            onRenameSavedSetup &&
            onDeleteSavedSetup ? (
              <Button
                type="text"
                aria-expanded={savedSetupsOpen}
                aria-controls={savedSetupsId}
                onClick={() => setSavedSetupsOpen((current) => !current)}>
                {t("playground:composer.savedSetups", "Saved setups")}
              </Button>
            ) : <span />}
            <div className="flex flex-wrap justify-end gap-2">
            {applyError && acceptedSettingsRef.current?.destination.isCurrent() ? (
              <Button loading={reviewingScene} disabled={saving || !isDraftCurrent()} onClick={() => void reviewSavedScene()}>
                {t("playground:composer.sceneReviewAction", "Review saved scene")}
              </Button>
            ) : null}
            {sceneLoadError && readSourceRef.current?.() ? (
              <Button
                onClick={() => {
                  if (
                    sceneViewRef.current === renderedSceneView &&
                    readSourceRef.current?.()
                  ) setSceneReadRevision(value => value + 1)
                }}>
                {t("common:retry", "Retry")}
              </Button>
            ) : null}
            <Button disabled={saving} onClick={() => closeAndReturnFocus()}>
              {t("common:cancel", "Cancel")}
            </Button>
            <Button
              type="primary"
              aria-label={t("common:apply", "Apply")}
              loading={saving}
              disabled={personaIdentityUnavailable || loading || reviewingScene || Boolean(sceneLoadError) || !loadedSceneRef.current?.()}
              aria-describedby={personaIdentityUnavailable ? personaGuidanceId : undefined}
              onClick={handleApply}>
              {t("common:apply", "Apply")}
            </Button>
            </div>
          </div>
        </div>
      }
      title={t("playground:composer.characterScene", "Character & scene")}>
      {modalContextHolder}
      <div ref={contentRef} className="min-w-0 space-y-4 break-words text-body" data-testid="role-play-setup-drawer">
        {loading && !sceneDraft ? (
          <div role="status" aria-live="polite">
            <Skeleton active />
            <span className="sr-only">
              {t(
                "playground:composer.sceneLoading",
                "Loading scene settings..."
              )}
            </span>
          </div>
        ) : null}
        {sceneLoadError ? (
          <p role="alert" className="rounded-md border border-warn/40 bg-warn/10 p-2 text-caption text-warn">
            {sceneLoadError}
          </p>
        ) : null}

        {profileUnavailable && !sceneLoadError ? (
          <p role="status">{t("playground:actor.defaultUnavailable",
            "Character defaults are unavailable. You can still edit and save this scene.")}</p>
        ) : null}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border p-3">
          <p className="text-xs text-text-muted">{t("playground:composer.transcriptHelp", "Continuing a SillyTavern scene? Review its JSONL transcript in Characters.")}</p>
          <Button disabled={saving} onClick={() => requestClose(() => void openCharactersWorkspace({ from: "roleplay", focus: "transcript" }))}>{t("option:assistant.bringSavedChat", "Bring a saved chat")}</Button>
        </div>
        <section
          aria-label={t("playground:composer.characterSceneSections", "Character & scene sections")}
          className="space-y-4">
          <section
            aria-label={t("playground:composer.context.character", "Character")}
            className="rounded-md border border-border bg-surface p-3">
            <fieldset disabled={draftLocked} className="min-w-0 space-y-1">
              <h3 className="text-label font-semibold text-text">
                {t("playground:composer.context.character", "Character")}
              </h3>
              <p className="text-xs font-medium text-text-muted">{t("playground:composer.aiPlays", "AI plays")}</p>
              <AssistantSelect
                variant="dropdown"
                selection={selectedIdentity}
                allowPersonaOverlay
                trackedSelectionLoading={trackedSelectionLoading}
                markSelected
                labelOverride={clearIdentity ? t("playground:composer.noCharacter", "No character") : undefined}
                onSelectionChange={(selection) => stage(() => {
                  // The chat's own character keeps it as it is; re-applying it as tracked could start a new chat no row labelled.
                  const current = beforeState.identity
                  const same = Boolean(
                    selection && current?.id && current.kind === selection.kind && current.id === String(selection.id)
                  )
                  setStagedIdentity(same ? null : selection)
                  setClearIdentity(false)
                  applyIfRequested()
                })}
                noneOption={{
                  label: t("playground:composer.noCharacter", "No character"),
                  selected: afterState.identity == null,
                  note: startsNewChat(null) ? newChatNote : null,
                  onSelect: () => stage(() => {
                    setStagedIdentity(null)
                    setClearIdentity(Boolean(beforeState.identity))
                    applyIfRequested()
                  })
                }}
                entryNote={(candidate) => (startsNewChat(candidate) ? newChatNote : null)}
                hideActorSettings
                showLabel
                className="inline-flex min-h-9 w-full items-center justify-start gap-2 rounded-md border border-border bg-surface2 px-3 py-2 text-text"
                iconClassName="h-4 w-4"
              />
              {/* Tracked: the sheet passes no selectionModePreference, so its character picks apply as tracked. */}
              {startsNewChat({ kind: "character", id: "", name: "", metadata: { selectionMode: "tracked" } }) ? (
                <p className="text-caption text-text-subtle">
                  {switchChat.temporaryChat
                    ? t(
                        "playground:composer.switchStartsNewChatTemporary",
                        "Switching character starts a new chat, and this temporary chat isn't kept."
                      )
                    : t(
                        "playground:composer.switchStartsNewChat",
                        "Switching character starts a new chat. This one stays in History, and your draft comes with you."
                      )}
                </p>
              ) : null}
            </fieldset>
            {open && selectedIdentity?.kind === "character" && (
              stagedIdentity && getAssistantSelectionMode(stagedIdentity) !== "overlay" && historySelection
                ? <p className="text-xs text-text-muted">Apply the character first, then reopen Character & scene to choose who you play.</p>
                : !stagedIdentity && playerOwner && <PlayerPersonaControl
                    key={JSON.stringify([playerOwner, selectedIdentity.id, historyId, serverChatId, draftRevision])}
                    ownerKey={playerOwner} historyId={historyId} serverChatId={serverChatId}
                    characterId={selectedIdentity.id} characterName={selectedIdentity.name}
                  />
            )}
          </section>
          <section
            aria-label={t("playground:composer.context.scene", "Scene")}
            className="space-y-3 rounded-md border border-border bg-surface p-3">
            <fieldset disabled={draftLocked} className="min-w-0 space-y-3">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <h3 className="text-label font-semibold text-text">
                    {t("playground:composer.context.scene", "Scene")}
                  </h3>
                  <p className="text-caption text-text-muted">
                    {scenePreview.tokenCount > 0
                      ? `${scenePreview.tokenCount} tokens`
                      : scenePreview.active
                        ? t("playground:composer.sceneDraftEnabled", "Scene draft enabled")
                        : t("playground:composer.sceneInactive", "No scene draft")}
                  </p>
                </div>
                <Switch
                  checked={draft.isEnabled}
                  onChange={updateSceneEnabled}
                  aria-label={t("playground:composer.sceneEnabled", "Scene enabled")}
                />
              </div>

              {playerAspect && (
                <label className="block space-y-1 text-xs text-text">
                  <span className="font-medium">{t("playground:composer.sceneRole", "Scene role")}</span>
                  <Input
                    aria-label={t("playground:composer.sceneRole", "Scene role")}
                    value={playerAspect.value}
                    disabled={!draft.isEnabled}
                    onChange={event => updateAspectValue(playerAspect.id, event.target.value)}
                    placeholder={t("playground:composer.playerRoleHint", "Your role in this scene")}
                  />
                  <span className="block text-text-muted">{playerRoleHint}</span>
                </label>
              )}

              <Input.TextArea
                  aria-label={t("playground:composer.sceneNotes", "Scene notes")}
                  value={draft.notes}
                  onChange={updateSceneNotes}
                  rows={3}
                  placeholder={t(
                    "playground:composer.sceneNotesPlaceholder",
                    "Describe the current scene context."
                  )}
                />

                <div className="flex flex-wrap gap-2">
                  <Button onClick={() => stage(() => setSceneDraft(clearRolePlayScene(sceneDraft)))}>
                    {t("playground:composer.clearScene", "Clear scene")}
                  </Button>
                  <Button onClick={() => stage(() => setSceneDraft(resetRolePlayScene()))}>
                    {t("playground:composer.resetScene", "Reset scene")}
                  </Button>
                </div>
                {hiddenSceneDetails > 0 ? (
                  <p className="text-caption text-text-subtle">
                    {t(
                      "playground:composer.sceneAlsoClears",
                      hiddenSceneDetails === 1
                        ? "Also clears {{count}} Scene Director detail."
                        : "Also clears {{count}} Scene Director details.",
                      { count: hiddenSceneDetails }
                    )}
                  </p>
                ) : null}
            </fieldset>
            <Button type="link" disabled={saving} onClick={() => requestClose(openActorSettings)}>
              {t("playground:composer.openSceneDirector", "Open Scene Director")}
            </Button>
          </section>
          {avatarHostReady ? (
            <section
              aria-label={t("playground:composer.avatar", "Avatar")}
              className="flex items-center justify-between gap-3 rounded-md border border-border bg-surface p-3">
              <div className="min-w-0">
                <h3 className="text-label font-semibold text-text">{t("playground:composer.avatar", "Avatar")}</h3>
                <p className="min-w-0 break-words text-body text-text">{avatarName ?? t("playground:composer.avatarNone", "No avatar")}</p>
                <p className="text-caption text-text-muted">
                  {t("playground:composer.avatarDecoration", "Decoration only; doesn't change the conversation")}
                </p>
              </div>
              {/* Opens over the sheet, so the draft here stays. */}
              <Button
                disabled={saving}
                onClick={() =>
                  useBuddyManagementStore
                    .getState()
                    .show(serverChatId ? { scope_type: "conversation", scope_id: serverChatId } : null, null)
                }>
                {t("playground:composer.avatarChange", "Change")}
              </Button>
            </section>
          ) : null}

          <section
            aria-label={t("playground:composer.context.behavior", "Behavior")}
            className="space-y-1 rounded-md border border-border bg-surface p-3"
            data-testid="role-play-behavior">
            <h3 className="text-label font-semibold text-text">
              {t("playground:composer.context.behavior", "Behavior")}
            </h3>
            <div className="flex min-h-9 flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-surface2 px-3 py-1.5">
              {instructionsSummary ? (
                <span className="flex min-w-0 flex-wrap items-center gap-1 text-body text-text">
                  <span className="min-w-0 break-words">{instructionsSourceLabel(instructionsSummary, t, instructionsCharacter)}</span>
                  {instructionsSummary.edited ? (
                    <span className="text-caption text-text-muted">{t("playground:instructions.edited", "(edited)")}</span>
                  ) : null}
                </span>
              ) : <span />}
              {onEditInstructions ? (
                <Button size="small" className="!h-auto !whitespace-normal" disabled={saving} onClick={onEditInstructions}>
                  {t("playground:composer.editInInstructions", "Edit in Instructions")}
                </Button>
              ) : null}
            </div>
          </section>
        </section>

        <details className="space-y-2" onToggle={event => setPreviewOpen(event.currentTarget.open)}>
          <summary className="cursor-pointer rounded-md border border-border bg-surface p-3 text-sm font-semibold text-text">
            {t("playground:composer.reviewScene", "Review scene")}
          </summary>
          {previewOpen && <RolePlaySetupPreview before={beforeState} after={afterState} playerRole={playerAspect?.value} playerRoleHint={playerRoleHint} />}
        </details>

        {onSaveRolePlaySetup &&
        onSavedSetupDraftNameChange &&
        onPreviewSavedSetup &&
        onApplySavedSetup &&
        onRenameSavedSetup &&
        onDeleteSavedSetup &&
        savedSetupsOpen ? (
          <fieldset id={savedSetupsId} disabled={draftLocked} className="min-w-0 space-y-2">
            <SavedRolePlaySetupsPanel
              setups={savedRolePlaySetups}
              draftName={savedSetupDraftName}
              nameFallback={savedSetupNameFallback}
              onDraftNameChange={onSavedSetupDraftNameChange}
              onSaveCurrent={handleSaveCurrentRolePlaySetup}
              onPreviewSetup={onPreviewSavedSetup}
              onApplySetup={handleApplySavedSetup}
              onRenameSetup={onRenameSavedSetup}
              onDeleteSetup={onDeleteSavedSetup}
              t={t}
            />
          </fieldset>
        ) : null}
      </div>
    </Modal>
  )
}
