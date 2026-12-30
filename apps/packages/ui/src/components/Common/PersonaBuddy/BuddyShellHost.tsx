import React from "react"
import { useBuddyManagementStore } from "@/store/buddy-management"
import { createPortal } from "react-dom"

import { useSetting } from "@/hooks/useSetting"
import { useMediaQuery } from "@/hooks/useMediaQuery"
import { usePersonaLiveControl } from "@/hooks/usePersonaLiveControl"
import { useSelectedAssistant } from "@/hooks/useSelectedAssistant"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import {
  getBuddyPreferences,
  getPersonaBuddyPreferences,
  updateBuddyPreferences,
  updatePersonaBuddyPreferences
} from "@/services/persona-buddy"
import {
  getPersonaVisualPack,
  listPersonaVisualPacks
} from "@/services/persona-visuals"
import { PERSONA_BUDDY_SHELL_ENABLED_SETTING } from "@/services/settings/ui-settings"
import {
  clampPersonaBuddyShellPosition,
  DEFAULT_PERSONA_BUDDY_SHELL_POSITIONS,
  usePersonaBuddyShellStore,
  type PersonaBuddyShellPosition
} from "@/store/persona-buddy-shell"
import { usePersonaVisualRuntimeStore } from "@/store/persona-visual-runtime"
import type {
  PersonaBuddyPositionBucket,
  PersonaBuddyPreferences,
  PersonaBuddyOverridePreferences,
  PersonaBuddyLiveControlView,
  PersonaBuddyRenderContext,
  PersonaBuddySummary
} from "@/types/persona-buddy"
import {
  isPersonaVisualCustomStateIdText,
  PERSONA_VISUAL_PACK_ACTIVATED_EVENT
} from "@/types/persona-visuals"
import type {
  PersonaAmbientMode,
  PersonaVisualPack,
  PersonaVisualStateId
} from "@/types/persona-visuals"

import { useBuddyShellRenderContext } from "./BuddyShellRenderContext"
import { BuddyShellDock } from "./BuddyShellDock"
import {
  getPrimaryPersonaVisualDiagnostic,
  type PersonaVisualDiagnostic,
  type PersonaVisualDiagnosticCode
} from "./personaVisualDiagnostics"
import { resolvePersonaVisualState } from "./personaVisualState"
import { getAssetsById, resolveSpriteAnimationForState, videoManifestFor } from "./personaVisualAssets"
import type { PersonaVisualVideoPresentation } from "./personaVisualTypes"
import { resolveEffectiveAmbientMode } from "./personaCompanionPolicy"
import { PersonaVisualRequestContext } from "./PersonaVisualRequestContext"
import { hasLinkedAssetPaths, isLinkedShellPack } from "./shellCharacterArtwork"
import { useShellCharacterBinding, type ShellCharacterBinding } from "./shellCharacterBinding"
import { usePersonaCompanion } from "./usePersonaCompanion"

type BuddyShellHostProps = {
  root: "web" | "sidepanel"
}

type DragState = {
  pointerId: number
  startClientX: number
  startClientY: number
  startPosition: PersonaBuddyShellPosition
  currentPosition: PersonaBuddyShellPosition
  dragging: boolean
  target: HTMLElement
}

type PendingDragReaction = {
  interactionIdentity: string
  generation: number
}

type ResolvedPersonaShellState = {
  hasTargetPersona: boolean
  activePersonaId: string | null
  fallbackName: string | null
  buddySummary: PersonaBuddySummary | null
}

const BUDDY_DRAG_THRESHOLD_PX = 8
const BUDDY_CLICK_DELAY_MS = 300
const BUDDY_NUDGE_DURATION_MS = 160

const ensurePortalRoot = () => {
  if (typeof document === "undefined") return null
  return document.getElementById("tldw-portal-root")
}

const isPersonaSelection = (
  value: unknown
): value is {
  kind: "persona"
  id: string
  name: string
  buddy_summary?: PersonaBuddySummary | null
} => {
  if (!value || typeof value !== "object") {
    return false
  }
  const candidate = value as Record<string, unknown>
  return (
    candidate.kind === "persona" &&
    typeof candidate.id === "string" &&
    typeof candidate.name === "string"
  )
}

const hasExplicitBuddySummary = (
  renderContext:
    | {
        buddy_summary?: PersonaBuddySummary | null
      }
    | null
    | undefined
) =>
  Boolean(
    renderContext &&
    Object.prototype.hasOwnProperty.call(renderContext, "buddy_summary")
  )

const resolveActivePersonaSelection = ({
  renderContext,
  selectedAssistant
}: {
  renderContext: PersonaBuddyRenderContext | null | undefined
  selectedAssistant: unknown
}): ResolvedPersonaShellState => {
  if (!renderContext?.surface_active) {
    return {
      hasTargetPersona: false,
      activePersonaId: null,
      fallbackName: null,
      buddySummary: null
    }
  }

  const selectedPersona = isPersonaSelection(selectedAssistant)
    ? selectedAssistant
    : null
  const canUseSelectedAssistantFallback =
    renderContext.persona_source === "selected-assistant-fallback" &&
    selectedPersona
  const selectionMatches =
    canUseSelectedAssistantFallback &&
    (!renderContext.active_persona_id ||
      selectedPersona.id === renderContext.active_persona_id)
  const hasExplicitTargetPersona =
    Boolean(renderContext.active_persona_id) || Boolean(selectionMatches)

  if (hasExplicitBuddySummary(renderContext)) {
    if (renderContext.buddy_summary) {
      return {
        hasTargetPersona: true,
        activePersonaId:
          renderContext.active_persona_id || selectedPersona?.id || null,
        fallbackName: renderContext.buddy_summary.persona_name,
        buddySummary: renderContext.buddy_summary
      }
    }

    return {
      hasTargetPersona: hasExplicitTargetPersona,
      activePersonaId:
        renderContext.active_persona_id || selectedPersona?.id || null,
      fallbackName: selectionMatches ? selectedPersona.name : null,
      buddySummary: null
    }
  }

  if (selectionMatches) {
    return {
      hasTargetPersona: true,
      activePersonaId: selectedPersona.id,
      fallbackName: selectedPersona.name,
      buddySummary: selectedPersona.buddy_summary ?? null
    }
  }

  return {
    hasTargetPersona: false,
    activePersonaId: null,
    fallbackName: null,
    buddySummary: null
  }
}

const hasVisualPackAssetMap = (pack: PersonaVisualPack | null): boolean =>
  Boolean(pack?.assets_by_id && Object.keys(pack.assets_by_id).length > 0)

type PersonaVisualPackLoadStatus = "idle" | "loading" | "loaded" | "error"

type PersonaVisualRenderErrorState = {
  key: string
  error: PersonaVisualDiagnosticCode
}

type BuddyShellHostInnerProps = {
  root: "web" | "sidepanel"
  renderContext: NonNullable<ReturnType<typeof useBuddyShellRenderContext>>
  selectedAssistant: unknown
  binding: ShellCharacterBinding | null
}

const BuddyShellHostInner: React.FC<BuddyShellHostInnerProps> = ({
  root,
  renderContext,
  selectedAssistant,
  binding
}) => {
  const dockRef = React.useRef<HTMLDivElement | null>(null)
  const dragStateRef = React.useRef<DragState | null>(null)
  const pendingDragReactionRef = React.useRef<PendingDragReaction | null>(null)
  const clickTimerRef = React.useRef<number | null>(null)
  const nudgeTimerRef = React.useRef<number | null>(null)
  const [dragPosition, setDragPosition] = React.useState<PersonaBuddyShellPosition | null>(null)
  const [isDragging, setIsDragging] = React.useState(false)
  const [focusWithin, setFocusWithin] = React.useState(false)
  const [nudgeActive, setNudgeActive] = React.useState(false)
  const [visibility, setVisibility] = React.useState<"visible" | "hidden">(
    () => typeof document !== "undefined" && document.visibilityState === "hidden"
      ? "hidden"
      : "visible"
  )
  const [viewport, setViewport] = React.useState(() => ({
    width: typeof window === "undefined" ? 0 : window.innerWidth,
    height: typeof window === "undefined" ? 0 : window.innerHeight
  }))
  const reducedMotion = useMediaQuery("(prefers-reduced-motion: reduce)")

  const positionBucket: PersonaBuddyPositionBucket =
    renderContext?.position_bucket ??
    (root === "sidepanel" ? "sidepanel-desktop" : "web-desktop")

  const isOpen = usePersonaBuddyShellStore((state) => state.isOpen)
  const setOpen = usePersonaBuddyShellStore((state) => state.setOpen)
  const closeControls = React.useCallback(() => {
    setFocusWithin(false)
    setOpen(false)
  }, [setOpen])
  const resetSessionState = usePersonaBuddyShellStore(
    (state) => state.resetSessionState
  )
  const setPosition = usePersonaBuddyShellStore((state) => state.setPosition)
  const firstUseHintDismissed = usePersonaBuddyShellStore(
    (state) => state.firstUseHintDismissed
  )
  const dismissFirstUseHint = usePersonaBuddyShellStore(
    (state) => state.dismissFirstUseHint
  )
  const position = usePersonaBuddyShellStore(
    (state) =>
      state.positions[positionBucket] ??
      DEFAULT_PERSONA_BUDDY_SHELL_POSITIONS[positionBucket]
  )

  React.useEffect(() => {
    resetSessionState()
  }, [resetSessionState])

  React.useEffect(() => {
    if (!isOpen) return
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") closeControls()
    }
    window.addEventListener("keydown", closeOnEscape)
    return () => window.removeEventListener("keydown", closeOnEscape)
  }, [closeControls, isOpen])

  React.useLayoutEffect(() => {
    const clampPersistedPosition = () => {
      const nextViewport = {
        width: window.innerWidth,
        height: window.innerHeight
      }
      setViewport((current) =>
        current.width === nextViewport.width && current.height === nextViewport.height
          ? current
          : nextViewport
      )
      if (!dockRef.current) {
        return
      }

      const rect = dockRef.current.getBoundingClientRect()
      const clampedPosition = clampPersonaBuddyShellPosition(
        position,
        positionBucket,
        {
          viewportWidth: nextViewport.width,
          viewportHeight: nextViewport.height,
          shellWidth: rect.width,
          shellHeight: rect.height,
          margin: 16
        }
      )

      if (
        clampedPosition.x !== position.x ||
        clampedPosition.y !== position.y
      ) {
        setPosition(positionBucket, clampedPosition)
      }
    }

    clampPersistedPosition()
    const resizeObserver =
      typeof ResizeObserver === "undefined"
        ? null
        : new ResizeObserver(clampPersistedPosition)
    if (dockRef.current) {
      resizeObserver?.observe(dockRef.current)
    }
    window.addEventListener("resize", clampPersistedPosition)
    return () => {
      resizeObserver?.disconnect()
      window.removeEventListener("resize", clampPersistedPosition)
    }
  }, [isOpen, position, positionBucket, renderContext, setPosition])

  const resolvedPersona = React.useMemo(
    () =>
      resolveActivePersonaSelection({
        renderContext,
        selectedAssistant
      }),
    [renderContext, selectedAssistant]
  )
  const [globalPreferences, setGlobalPreferences] =
    React.useState<PersonaBuddyPreferences>({
      ambient_mode: "expressive",
      version: null,
      stored: false
    })
  const [personaPreferenceResult, setPersonaPreferenceResult] = React.useState<{
    personaId: string
    preferences: PersonaBuddyOverridePreferences
  } | null>(null)
  const [preferenceReadFailed, setPreferenceReadFailed] = React.useState(true)
  const [ambientPreferenceMessage, setAmbientPreferenceMessage] =
    React.useState<string | null>(null)
  const preferenceReadGenerationRef = React.useRef(0)
  const globalPreferenceMutationGenerationRef = React.useRef(0)
  const pendingGlobalPreferenceMutationRef = React.useRef<number | null>(null)
  const personaPreferenceMutationGenerationRef = React.useRef(0)
  const activePreferencePersonaId = String(
    resolvedPersona.activePersonaId ?? ""
  ).trim()
  const activePreferencePersonaIdRef = React.useRef(activePreferencePersonaId)
  activePreferencePersonaIdRef.current = activePreferencePersonaId
  const personaPreferenceFocusEpoch = React.useMemo(
    () => Symbol("persona-preference-focus"),
    [activePreferencePersonaId]
  )
  const personaPreferenceFocusEpochRef = React.useRef(personaPreferenceFocusEpoch)
  personaPreferenceFocusEpochRef.current = personaPreferenceFocusEpoch
  const personaPreferences =
    personaPreferenceResult?.personaId === activePreferencePersonaId
      ? personaPreferenceResult.preferences
      : null
  const isCurrentPreferenceRead = React.useCallback(
    (personaId: string, generation: number) =>
      activePreferencePersonaIdRef.current === personaId &&
      preferenceReadGenerationRef.current === generation,
    []
  )
  const isCurrentPersonaPreferenceMutation = React.useCallback(
    (personaId: string, focusEpoch: symbol, generation: number) =>
      activePreferencePersonaIdRef.current === personaId &&
      personaPreferenceFocusEpochRef.current === focusEpoch &&
      personaPreferenceMutationGenerationRef.current === generation,
    []
  )

  const refreshAmbientPreferences = React.useCallback(async (
    personaId = activePreferencePersonaId
  ) => {
    const generation = ++preferenceReadGenerationRef.current
    const globalMutationGeneration = globalPreferenceMutationGenerationRef.current
    const globalMutationWasPending = pendingGlobalPreferenceMutationRef.current !== null
    if (!personaId) {
      setPersonaPreferenceResult(null)
      setPreferenceReadFailed(true)
      return false
    }
    try {
      const [globalResult, personaResult] = await Promise.all([
        getBuddyPreferences(),
        getPersonaBuddyPreferences(personaId)
      ])
      if (!isCurrentPreferenceRead(personaId, generation)) return false
      if (
        !globalMutationWasPending &&
        globalPreferenceMutationGenerationRef.current === globalMutationGeneration
      ) {
        setGlobalPreferences(globalResult)
      }
      setPersonaPreferenceResult({ personaId, preferences: personaResult })
      setPreferenceReadFailed(false)
      return true
    } catch {
      if (isCurrentPreferenceRead(personaId, generation)) {
        setPreferenceReadFailed(true)
      }
      return false
    }
  }, [activePreferencePersonaId, isCurrentPreferenceRead])

  React.useEffect(() => {
    setPersonaPreferenceResult(null)
    setPreferenceReadFailed(true)
    setAmbientPreferenceMessage(null)
    void refreshAmbientPreferences(activePreferencePersonaId)
  }, [activePreferencePersonaId, refreshAmbientPreferences])

  const effectiveAmbientMode = resolveEffectiveAmbientMode({
    persona: personaPreferences?.ambient_mode,
    global: globalPreferences.ambient_mode,
    readFailed: preferenceReadFailed || personaPreferences === null,
    surface: root
  })

  const handleGlobalAmbientModeChange = React.useCallback(
    async (mode: PersonaAmbientMode) => {
      if (!activePreferencePersonaId) return
      const generation = ++globalPreferenceMutationGenerationRef.current
      pendingGlobalPreferenceMutationRef.current = generation
      const previous = globalPreferences
      setGlobalPreferences({
        ambient_mode: mode,
        version: previous.version,
        stored: true
      })
      setAmbientPreferenceMessage(null)
      try {
        const updated = await updateBuddyPreferences({
          ambient_mode: mode,
          expected_version: previous.version
        })
        if (globalPreferenceMutationGenerationRef.current === generation) {
          setGlobalPreferences(updated)
        }
      } catch (error) {
        if (globalPreferenceMutationGenerationRef.current !== generation) return
        if ((error as { status?: number })?.status === 409) {
          if (pendingGlobalPreferenceMutationRef.current === generation) {
            pendingGlobalPreferenceMutationRef.current = null
          }
          if (await refreshAmbientPreferences(activePreferencePersonaIdRef.current)) {
            setAmbientPreferenceMessage("Settings changed elsewhere. Latest values were loaded.")
          }
        } else {
          setGlobalPreferences(previous)
          setAmbientPreferenceMessage("Avatar settings could not be saved.")
        }
      } finally {
        if (pendingGlobalPreferenceMutationRef.current === generation) {
          pendingGlobalPreferenceMutationRef.current = null
        }
      }
    },
    [
      activePreferencePersonaId,
      globalPreferences,
      refreshAmbientPreferences
    ]
  )

  const handlePersonaAmbientModeChange = React.useCallback(
    async (mode: PersonaAmbientMode | null) => {
      const personaId = activePreferencePersonaId
      const previous = personaPreferences
      if (!personaId || !previous) return
      const focusEpoch = personaPreferenceFocusEpoch
      const generation = ++personaPreferenceMutationGenerationRef.current
      setPersonaPreferenceResult({
        personaId,
        preferences: {
          ambient_mode: mode,
          version: previous.version,
          stored: mode !== null
        }
      })
      setAmbientPreferenceMessage(null)
      try {
        const updated = await updatePersonaBuddyPreferences(personaId, {
          ambient_mode: mode,
          expected_version: previous.version
        })
        if (isCurrentPersonaPreferenceMutation(personaId, focusEpoch, generation)) {
          setPersonaPreferenceResult({ personaId, preferences: updated })
        }
      } catch (error) {
        if (!isCurrentPersonaPreferenceMutation(personaId, focusEpoch, generation)) return
        if ((error as { status?: number })?.status === 409) {
          if (
            await refreshAmbientPreferences(personaId) &&
            isCurrentPersonaPreferenceMutation(personaId, focusEpoch, generation)
          ) {
            setAmbientPreferenceMessage("Settings changed elsewhere. Latest values were loaded.")
          }
        } else {
          setPersonaPreferenceResult({ personaId, preferences: previous })
          setAmbientPreferenceMessage("Avatar settings could not be saved.")
        }
      }
    },
    [
      activePreferencePersonaId,
      isCurrentPersonaPreferenceMutation,
      personaPreferences,
      personaPreferenceFocusEpoch,
      refreshAmbientPreferences
    ]
  )
  const { capabilities } = useServerCapabilities()
  const liveControlEnabled = Boolean(capabilities?.hasPersonaLiveControl)
  const liveControl = usePersonaLiveControl({
    autoLoad: resolvedPersona.hasTargetPersona && liveControlEnabled,
    defaultPersonaId: resolvedPersona.activePersonaId,
    surface: renderContext.surface_id
  })
  const [visualPack, setVisualPack] = React.useState<PersonaVisualPack | null>(
    null
  )
  const [visualPackLoadStatus, setVisualPackLoadStatus] =
    React.useState<PersonaVisualPackLoadStatus>("idle")
  const [visualPackLoadError, setVisualPackLoadError] =
    React.useState<unknown>(null)
  const [visualPackRefreshNonce, setVisualPackRefreshNonce] = React.useState(0)
  const visualPackRequestRef = React.useRef<{
    personaId: string
    refreshNonce: number
    promise: Promise<PersonaVisualPack | null>
  } | null>(null)
  const [visualRenderError, setVisualRenderError] =
    React.useState<PersonaVisualRenderErrorState | null>(null)
  const runtimeOverride = usePersonaVisualRuntimeStore(
    (state) => state.override
  )
  const setVisualRuntimeDiagnostics = usePersonaVisualRuntimeStore(
    (state) => state.setRuntimeDiagnostics
  )
  const clearVisualRuntimeDiagnostics = usePersonaVisualRuntimeStore(
    (state) => state.clearRuntimeDiagnostics
  )
  const clearExpiredVisualOverride = usePersonaVisualRuntimeStore(
    (state) => state.clearExpired
  )
  const visualDiagnosticsSourceId = `${root}:${
    renderContext.surface_id || "unknown"
  }`

  React.useEffect(() => {
    clearExpiredVisualOverride()
    if (typeof window === "undefined") return undefined
    const timer = window.setInterval(() => clearExpiredVisualOverride(), 1000)
    return () => window.clearInterval(timer)
  }, [clearExpiredVisualOverride])

  React.useEffect(() => {
    if (typeof window === "undefined") return undefined
    const refreshPack = () => {
      visualPackRequestRef.current = null
      setVisualPack(null)
      setVisualPackRefreshNonce((current) => current + 1)
    }
    const handleVisibility = () => {
      const hidden = document.visibilityState === "hidden"
      setVisibility(hidden ? "hidden" : "visible")
      // Another tab can change the active pack without a local activation event.
      if (binding && !hidden) refreshPack()
    }
    const handlePackActivated = (event: Event) => {
      const detail = (event as CustomEvent<{ personaId?: unknown }>).detail
      const eventPersonaId = String(detail?.personaId ?? "").trim()
      const activePersonaId = String(
        resolvedPersona.activePersonaId ?? ""
      ).trim()
      if (eventPersonaId && eventPersonaId === activePersonaId) refreshPack()
    }
    document.addEventListener("visibilitychange", handleVisibility)
    window.addEventListener(
      PERSONA_VISUAL_PACK_ACTIVATED_EVENT,
      handlePackActivated
    )
    return () => {
      document.removeEventListener("visibilitychange", handleVisibility)
      window.removeEventListener(
        PERSONA_VISUAL_PACK_ACTIVATED_EVENT,
        handlePackActivated
      )
    }
  }, [binding, resolvedPersona.activePersonaId])

  React.useEffect(() => {
    const activePersonaId = String(resolvedPersona.activePersonaId || "").trim()
    if (!resolvedPersona.hasTargetPersona || !activePersonaId) {
      visualPackRequestRef.current = null
      setVisualPack(null)
      setVisualPackLoadStatus("idle")
      setVisualPackLoadError(null)
      return undefined
    }

    let request = visualPackRequestRef.current
    if (
      !request ||
      request.personaId !== activePersonaId ||
      request.refreshNonce !== visualPackRefreshNonce
    ) {
      setVisualPack(null)
      setVisualPackLoadStatus("loading")
      setVisualPackLoadError(null)
      request = {
        personaId: activePersonaId,
        refreshNonce: visualPackRefreshNonce,
        promise: (async () => {
          if (binding && !binding.isCurrent()) return null
          const response = binding
            ? await listPersonaVisualPacks(activePersonaId, binding.requestScope)
            : await listPersonaVisualPacks(activePersonaId)
          const listed =
            response.active_pack ??
            response.packs.find((pack) => pack.status === "active") ??
            null
          if (!listed || (binding && !isLinkedShellPack(listed, binding))) return null
          const activePack = hasVisualPackAssetMap(listed)
            ? listed
            : binding
              ? await getPersonaVisualPack(activePersonaId, listed.id, undefined, binding.requestScope)
              : await getPersonaVisualPack(activePersonaId, listed.id)
          if (binding && (!activePack || !isLinkedShellPack(activePack, binding) ||
            activePack.id !== listed.id || activePack.user_id !== listed.user_id ||
            activePack.revision_number !== listed.revision_number ||
            activePack.version !== listed.version || !hasLinkedAssetPaths(activePack))) return null
          return activePack
        })()
      }
      visualPackRequestRef.current = request
    }

    // Keep this lifetime's request through Strict Mode/Fast Refresh replay.
    // Cleanup cancels only the consumer; identity/activation creates new work.
    let cancelled = false
    void request.promise.then(
      (activePack) => {
        if (!cancelled && visualPackRequestRef.current === request) {
          setVisualPack(activePack)
          setVisualPackLoadStatus("loaded")
        }
      },
      (error) => {
        if (!cancelled && visualPackRequestRef.current === request) {
          setVisualPack(null)
          setVisualPackLoadStatus("error")
          setVisualPackLoadError(error)
        }
      }
    )

    return () => {
      cancelled = true
    }
  }, [
    binding,
    resolvedPersona.activePersonaId,
    resolvedPersona.hasTargetPersona,
    visualPackRefreshNonce
  ])

  const buddySummary = resolvedPersona.buddySummary
  const isDormant = resolvedPersona.hasTargetPersona && !buddySummary?.has_buddy
  const applicableRuntimeOverride =
    runtimeOverride &&
    runtimeOverride.personaId === resolvedPersona.activePersonaId &&
    (!renderContext.live_session_id ||
      !runtimeOverride.sessionId ||
      runtimeOverride.sessionId === renderContext.live_session_id)
      ? runtimeOverride
      : null
  const videoManifest = videoManifestFor(visualPack)
  const spriteManifest = videoManifest?.fallback_manifest ?? visualPack?.manifest
  const availableStates = React.useMemo(
    () => Array.from(new Set([
      ...Object.keys(spriteManifest?.states ?? {}),
      ...Object.keys(videoManifest?.states ?? {})
    ])) as PersonaVisualStateId[],
    [spriteManifest, videoManifest]
  )
  const runtimeStateIds = React.useMemo(() => {
    return Array.from(
      new Set([
        ...availableStates,
        ...Object.keys(spriteManifest?.state_catalog ?? {})
      ])
    ).filter(isPersonaVisualCustomStateIdText)
  }, [availableStates, spriteManifest])
  const visualState =
    renderContext.visual_state ??
    resolvePersonaVisualState({
      liveVoiceState: renderContext.live_voice_state,
      activeToolName: renderContext.active_tool_name,
      activeToolStatus: renderContext.active_tool_status,
      wakeArmed: renderContext.wake_armed,
      recovering:
        Boolean(renderContext.recovery_mode) &&
        renderContext.recovery_mode !== "none",
      runtimeOverride: applicableRuntimeOverride,
      runtimeStateIds,
      authoredTriggers: spriteManifest?.authored_triggers,
      mcpRuntimeReason: applicableRuntimeOverride?.reason
    })
  const videoTiming = React.useMemo(() => {
    const mirrorSafeStates: PersonaVisualStateId[] = []
    const videoDurations: Partial<Record<PersonaVisualStateId, number>> = {}
    const videoRasterStates: PersonaVisualStateId[] = []
    if (!videoManifest) return { mirrorSafeStates, videoDurations, videoRasterStates }
    const assets = getAssetsById(visualPack)
    for (const state of availableStates) {
      const mapping = videoManifest.states[state]
      if (!mapping) continue
      const clip = videoManifest.animations[mapping.animation_id]
      if (!clip) continue
      if (clip.mirror_safe) mirrorSafeStates.push(state)
      const asset = assets[clip.asset_id]
      if (asset?.mime_type === "video/webm") {
        videoDurations[state] = asset.duration_ms ?? 0
        if (resolveSpriteAnimationForState(videoManifest.fallback_manifest, state, false)) videoRasterStates.push(state)
      }
    }
    return { mirrorSafeStates, videoDurations, videoRasterStates }
  }, [availableStates, videoManifest, visualPack])
  const companion = usePersonaCompanion({
    personaId: resolvedPersona.activePersonaId,
    packId: visualPack?.id ?? null,
    packRevision: visualPack?.revision_number ?? visualPack?.version ?? null,
    semanticState: visualState,
    mode: effectiveAmbientMode,
    surface: root,
    visibility,
    controlsOpen: isOpen,
    focusWithin,
    dragging: isDragging,
    reducedMotion,
    behavior: visualPack?.companion_behavior ?? null,
    availableStates,
    ...videoTiming,
    horizontalBounds: {
      min: 16 - position.x,
      max: Math.max(16 - position.x, viewport.width - position.x - 80)
    }
  })
  const {
    snapshot: companionSnapshot,
    react: companionReact,
    completeAction: completeCompanionAction,
    videoActionPresented,
    videoActionRetrying,
    videoActionUsingFallback
  } = companion
  const dragInteractionIdentity = `${activePreferencePersonaId}:${visualPack?.id ?? ""}:${
    visualPack?.revision_number ?? visualPack?.version ?? ""
  }:${visualState}:${visibility}:${reducedMotion ? 1 : 0}`
  const interactionIdentity = `${dragInteractionIdentity}:${companionSnapshot.generation}`
  const interactionIdentityRef = React.useRef(interactionIdentity)
  interactionIdentityRef.current = interactionIdentity
  const dragInteractionIdentityRef = React.useRef(dragInteractionIdentity)
  dragInteractionIdentityRef.current = dragInteractionIdentity
  const companionGenerationRef = React.useRef(companionSnapshot.generation)
  companionGenerationRef.current = companionSnapshot.generation

  const clearDeferredInteractions = React.useCallback(() => {
    if (clickTimerRef.current !== null) {
      window.clearTimeout(clickTimerRef.current)
      clickTimerRef.current = null
    }
    if (nudgeTimerRef.current !== null) {
      window.clearTimeout(nudgeTimerRef.current)
      nudgeTimerRef.current = null
    }
    setNudgeActive(false)
  }, [])

  React.useEffect(() => {
    clearDeferredInteractions()
  }, [clearDeferredInteractions, interactionIdentity])

  React.useEffect(() => {
    if (
      pendingDragReactionRef.current &&
      pendingDragReactionRef.current.interactionIdentity !== dragInteractionIdentity
    ) {
      pendingDragReactionRef.current = null
    }
  }, [dragInteractionIdentity])

  const acknowledgeWithoutState = React.useCallback(() => {
    if (reducedMotion || visualState !== "idle") {
      clearDeferredInteractions()
      return
    }
    const scheduledIdentity = interactionIdentityRef.current
    if (nudgeTimerRef.current !== null) window.clearTimeout(nudgeTimerRef.current)
    setNudgeActive(true)
    nudgeTimerRef.current = window.setTimeout(() => {
      if (interactionIdentityRef.current !== scheduledIdentity) return
      setNudgeActive(false)
      nudgeTimerRef.current = null
    }, BUDDY_NUDGE_DURATION_MS)
  }, [clearDeferredInteractions, reducedMotion, visualState])

  const reactToBuddy = React.useCallback(
    (trigger: "click" | "space" | "drag") => {
      if (!companionReact(trigger)) acknowledgeWithoutState()
    },
    [acknowledgeWithoutState, companionReact]
  )

  const scheduleBuddyClick = React.useCallback(() => {
    if (clickTimerRef.current !== null) {
      window.clearTimeout(clickTimerRef.current)
      clickTimerRef.current = null
      setOpen(true)
      return
    }
    const scheduledIdentity = interactionIdentityRef.current
    clickTimerRef.current = window.setTimeout(() => {
      clickTimerRef.current = null
      if (interactionIdentityRef.current !== scheduledIdentity) return
      reactToBuddy("click")
    }, BUDDY_CLICK_DELAY_MS)
  }, [reactToBuddy, setOpen])

  const handleBuddyPointerDown = React.useCallback(
    (event: React.PointerEvent<HTMLElement>) => {
      if (event.button !== 0) return
      pendingDragReactionRef.current = null
      const startPosition = {
        x: position.x + companionSnapshot.transientOffsetX,
        y: position.y
      }
      dragStateRef.current = {
        pointerId: event.pointerId,
        startClientX: event.clientX,
        startClientY: event.clientY,
        startPosition,
        currentPosition: startPosition,
        dragging: false,
        target: event.currentTarget
      }
      event.currentTarget.setPointerCapture?.(event.pointerId)
      event.preventDefault()
    },
    [companionSnapshot.transientOffsetX, position]
  )

  React.useEffect(() => {
    const handlePointerMove = (event: PointerEvent) => {
      const drag = dragStateRef.current
      if (!drag || drag.pointerId !== event.pointerId || !dockRef.current) return
      const deltaX = event.clientX - drag.startClientX
      const deltaY = event.clientY - drag.startClientY
      if (!drag.dragging && Math.hypot(deltaX, deltaY) < BUDDY_DRAG_THRESHOLD_PX) return
      if (!drag.dragging) {
        drag.dragging = true
        setIsDragging(true)
        if (clickTimerRef.current !== null) {
          window.clearTimeout(clickTimerRef.current)
          clickTimerRef.current = null
        }
      }
      const rect = dockRef.current.getBoundingClientRect()
      drag.currentPosition = clampPersonaBuddyShellPosition(
        {
          x: drag.startPosition.x + deltaX,
          y: drag.startPosition.y + deltaY
        },
        positionBucket,
        {
          viewportWidth: window.innerWidth,
          viewportHeight: window.innerHeight,
          shellWidth: rect.width,
          shellHeight: rect.height,
          margin: 16
        }
      )
      setDragPosition(drag.currentPosition)
    }
    const finishPointer = (event: PointerEvent, cancelled: boolean) => {
      const drag = dragStateRef.current
      if (!drag || drag.pointerId !== event.pointerId) return
      drag.target.releasePointerCapture?.(drag.pointerId)
      if (cancelled) {
        pendingDragReactionRef.current = null
      }
      if (drag.dragging) {
        setDragPosition(null)
        setIsDragging(false)
        if (!cancelled) {
          setPosition(positionBucket, drag.currentPosition)
          pendingDragReactionRef.current = {
            interactionIdentity: dragInteractionIdentityRef.current,
            generation: companionGenerationRef.current
          }
        }
      } else if (!cancelled) {
        scheduleBuddyClick()
      }
      dragStateRef.current = null
    }
    const handlePointerUp = (event: PointerEvent) => finishPointer(event, false)
    const handlePointerCancel = (event: PointerEvent) => finishPointer(event, true)
    window.addEventListener("pointermove", handlePointerMove)
    window.addEventListener("pointerup", handlePointerUp)
    window.addEventListener("pointercancel", handlePointerCancel)
    return () => {
      window.removeEventListener("pointermove", handlePointerMove)
      window.removeEventListener("pointerup", handlePointerUp)
      window.removeEventListener("pointercancel", handlePointerCancel)
    }
  }, [positionBucket, scheduleBuddyClick, setPosition])

  React.useEffect(() => {
    const pending = pendingDragReactionRef.current
    if (!pending || isDragging || companionSnapshot.suspension === "drag") return
    pendingDragReactionRef.current = null
    if (
      pending.interactionIdentity !== dragInteractionIdentity ||
      companionSnapshot.generation < pending.generation ||
      companionSnapshot.generation > pending.generation + 1
    ) return
    reactToBuddy("drag")
  }, [
    companionSnapshot.generation,
    companionSnapshot.suspension,
    dragInteractionIdentity,
    isDragging,
    reactToBuddy
  ])

  React.useEffect(() => () => {
    if (clickTimerRef.current !== null) window.clearTimeout(clickTimerRef.current)
    if (nudgeTimerRef.current !== null) window.clearTimeout(nudgeTimerRef.current)
    pendingDragReactionRef.current = null
  }, [])

  const handleBuddyKeyDown = React.useCallback(
    (event: React.KeyboardEvent<HTMLButtonElement>) => {
      if (event.key === "Enter") {
        event.preventDefault()
        setOpen(true)
      } else if (event.key === " ") {
        event.preventDefault()
        reactToBuddy("space")
      }
    },
    [reactToBuddy, setOpen]
  )
  const visualRenderKey = `${resolvedPersona.activePersonaId || ""}:${
    visualPack?.id || ""
  }:${visualState}`
  const activeVisualRenderError =
    visualRenderError?.key === visualRenderKey ? visualRenderError.error : null
  const handleVisualRenderError = React.useCallback(
    (error: PersonaVisualDiagnosticCode | null) => {
      if (!error) {
        setVisualRenderError((current) =>
          current?.key === visualRenderKey ? null : current
        )
        return
      }
      setVisualRenderError({ key: visualRenderKey, error })
    },
    [visualRenderKey]
  )
  const rendererActionToken = companionSnapshot.actionToken
  const rendererGeneration = companionSnapshot.generation
  const handleVideoPresented = React.useCallback(
    (presentation: PersonaVisualVideoPresentation) => {
      if (rendererActionToken === null || companionGenerationRef.current !== rendererGeneration) return
      videoActionPresented(rendererGeneration, rendererActionToken, presentation)
    },
    [rendererActionToken, rendererGeneration, videoActionPresented]
  )
  const handleVideoRetry = React.useCallback(() => {
    if (rendererActionToken === null || companionGenerationRef.current !== rendererGeneration) return
    videoActionRetrying(rendererGeneration, rendererActionToken)
  }, [rendererActionToken, rendererGeneration, videoActionRetrying])
  const handleVideoFallback = React.useCallback(() => {
    if (rendererActionToken === null || companionGenerationRef.current !== rendererGeneration) return
    videoActionUsingFallback(rendererGeneration, rendererActionToken)
  }, [rendererActionToken, rendererGeneration, videoActionUsingFallback])
  const handleVisualFailure = React.useCallback(
    (error: PersonaVisualDiagnosticCode) => {
      if (companionGenerationRef.current !== rendererGeneration) return
      handleVisualRenderError(error)
      if (rendererActionToken !== null) {
        completeCompanionAction(rendererActionToken, false)
      }
    },
    [completeCompanionAction, handleVisualRenderError, rendererActionToken, rendererGeneration]
  )
  const handleVisualComplete = React.useCallback(() => {
    if (rendererActionToken !== null && companionGenerationRef.current === rendererGeneration) {
      completeCompanionAction(rendererActionToken, true)
    }
  }, [completeCompanionAction, rendererActionToken, rendererGeneration])
  const visualDiagnostic: PersonaVisualDiagnostic | null = React.useMemo(
    () =>
      getPrimaryPersonaVisualDiagnostic({
        pack: visualPack,
        visualState,
        loadStatus: visualPackLoadStatus,
        loadError: visualPackLoadError,
        renderError: activeVisualRenderError,
        includeNoActivePack: visualPackLoadStatus === "loaded"
      }),
    [
      activeVisualRenderError,
      visualPack,
      visualPackLoadError,
      visualPackLoadStatus,
      visualState
    ]
  )
  const liveControlView: PersonaBuddyLiveControlView | null = liveControlEnabled
    ? {
        ...liveControl,
        voiceIsListening: renderContext.live_voice_is_listening ?? undefined,
        voiceState: renderContext.live_voice_state ?? null
      }
    : null

  React.useEffect(() => {
    const activePersonaId = String(resolvedPersona.activePersonaId || "").trim()
    if (!resolvedPersona.hasTargetPersona || !activePersonaId) {
      clearVisualRuntimeDiagnostics(visualDiagnosticsSourceId)
      return undefined
    }

    setVisualRuntimeDiagnostics({
      sourceId: visualDiagnosticsSourceId,
      personaId: activePersonaId,
      sessionId: renderContext.live_session_id ?? null,
      packId: visualPack?.id ?? null,
      packTitle: visualPack?.title ?? null,
      packLoadStatus: visualPackLoadStatus,
      visualState,
      diagnostic: visualDiagnostic,
      updatedAt: Date.now()
    })
    return () => {
      clearVisualRuntimeDiagnostics(visualDiagnosticsSourceId)
    }
  }, [
    clearVisualRuntimeDiagnostics,
    renderContext.live_session_id,
    resolvedPersona.activePersonaId,
    resolvedPersona.hasTargetPersona,
    setVisualRuntimeDiagnostics,
    visualDiagnostic,
    visualDiagnosticsSourceId,
    visualPack?.id,
    visualPack?.title,
    visualPackLoadStatus,
    visualState
  ])
  const portalRoot = ensurePortalRoot()

  if (!resolvedPersona.hasTargetPersona) {
    return null
  }

  if (!portalRoot) {
    return null
  }

  const dockSummary: PersonaBuddySummary = buddySummary
    ? buddySummary
    : {
        has_buddy: false,
        persona_name: resolvedPersona.fallbackName || "Persona",
        role_summary: null,
        visual: null
      }
  const dockPosition = dragPosition ?? {
    x: position.x + companionSnapshot.transientOffsetX,
    y: position.y
  }
  const requestedState = companionSnapshot.requestedState
  const visualFacing = videoManifest && (
    requestedState === "ambient.turn.left" ||
    requestedState === "ambient.turn.right" ||
    !videoTiming.mirrorSafeStates.includes(requestedState)
  ) ? "right" : companionSnapshot.turnPresentationFacing ?? companionSnapshot.facing

  const allowCharacterCue =
    visualState === "idle" && !applicableRuntimeOverride &&
    !renderContext.live_voice_is_listening &&
    (!renderContext.live_voice_state || renderContext.live_voice_state === "idle") &&
    !renderContext.active_tool_name && !renderContext.active_tool_status &&
    !renderContext.wake_armed && (!renderContext.recovery_mode || renderContext.recovery_mode === "none") &&
    !focusWithin && !isDragging && !nudgeActive

  return createPortal(
    <BuddyShellDock
      characterBinding={visibility === "visible" && binding?.personaId === resolvedPersona.activePersonaId ? binding : null}
      characterBusy={!allowCharacterCue}
      buddySummary={dockSummary}
      personaId={resolvedPersona.activePersonaId}
      isOpen={isOpen}
      isDormant={isDormant}
      visualPack={visualPack}
      visualState={companionSnapshot.requestedState}
      visualGeneration={companionSnapshot.generation}
      visualActionToken={companionSnapshot.actionToken}
      visualRasterFallback={companionSnapshot.rasterFallback}
      companionPhase={companionSnapshot.phase}
      companionSuspension={companionSnapshot.suspension}
      companionTransientOffsetX={companionSnapshot.transientOffsetX}
      reducedMotion={reducedMotion}
      visualFacing={visualFacing}
      nudgeActive={nudgeActive}
      visualDiagnostic={visualDiagnostic}
      liveControl={liveControlView}
      onVisualRenderError={handleVisualRenderError}
      onVideoPresented={handleVideoPresented}
      onVideoRetry={handleVideoRetry}
      onVideoFallback={handleVideoFallback}
      onVisualFailure={handleVisualFailure}
      onVisualComplete={handleVisualComplete}
      position={dockPosition}
      onDragHandlePointerDown={handleBuddyPointerDown}
      onDragHandleKeyDown={(event) => {
        if (event.key === "Home") {
          event.preventDefault()
          usePersonaBuddyShellStore.getState().resetPosition(positionBucket)
          return
        }
        const step = event.shiftKey ? 40 : 10
        const delta: Record<string, [number, number]> = {
          ArrowLeft: [-step, 0],
          ArrowRight: [step, 0],
          ArrowUp: [0, -step],
          ArrowDown: [0, step]
        }
        const change = delta[event.key]
        if (!change) return
        event.preventDefault()
        const rect = dockRef.current?.getBoundingClientRect()
        setPosition(
          positionBucket,
          clampPersonaBuddyShellPosition(
            { x: position.x + change[0], y: position.y + change[1] },
            positionBucket,
            {
              viewportWidth: window.innerWidth,
              viewportHeight: window.innerHeight,
              shellWidth: rect?.width ?? 160,
              shellHeight: rect?.height ?? 90
            }
          )
        )
      }}
      onOpenControls={() => setOpen(true)}
      onCloseControls={closeControls}
      onBuddyPointerDown={handleBuddyPointerDown}
      onBuddyKeyDown={handleBuddyKeyDown}
      onFocusWithinChange={setFocusWithin}
      showFirstUseHint={!firstUseHintDismissed}
      onDismissFirstUseHint={dismissFirstUseHint}
      globalAmbientMode={globalPreferences.ambient_mode}
      personaAmbientMode={personaPreferences?.ambient_mode ?? null}
      effectiveAmbientMode={effectiveAmbientMode}
      ambientSurface={root}
      ambientPreferenceMessage={ambientPreferenceMessage}
      onGlobalAmbientModeChange={(mode) => void handleGlobalAmbientModeChange(mode)}
      onPersonaAmbientModeChange={(mode) => void handlePersonaAmbientModeChange(mode)}
      dockRef={dockRef}
    />,
    portalRoot
  )
}

export const BuddyShellHost: React.FC<BuddyShellHostProps> = ({ root }) => {
  const independentAttached = useBuddyManagementStore((s) => s.attached)
  const route = useBuddyShellRenderContext()
  const link = useShellCharacterBinding()
  const binding = root === "web" && (!route || route.active_persona_id === link?.personaId) &&
    link?.isCurrent() ? link : null
  const renderContext = React.useMemo<PersonaBuddyRenderContext | null>(() => {
    if (route || !binding) return route
    return {
      surface_id: "linked-character",
      surface_active: true,
      active_persona_id: binding.personaId,
      position_bucket: "web-desktop",
      persona_source: "route-local",
      buddy_summary: binding.buddySummary
    }
  }, [route, binding])
  const [selectedAssistant] = useSelectedAssistant()
  const [buddyShellEnabled] = useSetting(PERSONA_BUDDY_SHELL_ENABLED_SETTING)

  if (!buddyShellEnabled || independentAttached) {
    return null
  }

  if (!renderContext?.surface_active) {
    return null
  }

  return (
    <PersonaVisualRequestContext.Provider value={{ requestScope: binding?.requestScope }}>
      <BuddyShellHostInner
        key={binding?.revision}
        binding={binding}
        root={root}
        renderContext={renderContext}
        selectedAssistant={selectedAssistant}
      />
    </PersonaVisualRequestContext.Provider>
  )
}

export default BuddyShellHost
