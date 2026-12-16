import React from "react"
import { ShellCharacterLayer } from "./ShellCharacterLayer"
import type { ShellCharacterBinding } from "./shellCharacterBinding"
import { GuideArtwork } from "./GuideArtwork"
import { AvatarPat } from "./AvatarPat"
import { useGuideSlot } from "./guide-slot"
import { getAssetsById, videoManifestFor } from "./personaVisualAssets"

import type { PersonaBuddyShellPosition } from "@/store/persona-buddy-shell"
import type {
  PersonaBuddyLiveControlView,
  PersonaBuddySummary
} from "@/types/persona-buddy"
import type {
  PersonaVisualPack,
  PersonaAmbientMode,
  PersonaVisualStateId
} from "@/types/persona-visuals"

import { BuddyShellPopover } from "./BuddyShellPopover"
import type { PersonaCompanionSnapshot } from "./personaCompanionEngine"
import {
  getPersonaVisualDiagnosticToneClassName,
  type PersonaVisualDiagnostic
} from "./personaVisualDiagnostics"
import {
  getPersonaVisualRenderer,
  PersonaVisualRendererHost
} from "./personaVisualRenderers"
import type { PersonaVisualRenderError, PersonaVisualVideoPresentation } from "./personaVisualTypes"

type BuddyShellDockProps = {
  characterBinding?: ShellCharacterBinding | null
  characterBusy?: boolean
  buddySummary: PersonaBuddySummary
  personaId?: string | null
  isOpen: boolean
  isDormant?: boolean
  visualPack?: PersonaVisualPack | null
  visualState?: PersonaVisualStateId
  visualGeneration?: number
  visualActionToken?: number | null
  visualRasterFallback?: boolean
  companionPhase?: PersonaCompanionSnapshot["phase"]
  companionSuspension?: PersonaCompanionSnapshot["suspension"]
  companionTransientOffsetX?: number
  reducedMotion?: boolean
  visualFacing?: "left" | "right"
  nudgeActive?: boolean
  visualDiagnostic?: PersonaVisualDiagnostic | null
  liveControl?: PersonaBuddyLiveControlView | null
  onVisualRenderError?: (error: PersonaVisualRenderError | null) => void
  onVisualReady?: () => void
  onVideoPresented?: (presentation: PersonaVisualVideoPresentation) => void
  onVideoRetry?: () => void
  onVideoFallback?: () => void
  onVisualFailure?: (error: PersonaVisualRenderError) => void
  onVisualComplete?: () => void
  position: PersonaBuddyShellPosition
  onDragHandlePointerDown?: (event: React.PointerEvent<HTMLDivElement>) => void
  onDragHandleKeyDown?: (event: React.KeyboardEvent<HTMLDivElement>) => void
  onOpenControls: () => void
  onCloseControls: () => void
  onBuddyPointerDown: (event: React.PointerEvent<HTMLButtonElement>) => void
  onBuddyKeyDown: (event: React.KeyboardEvent<HTMLButtonElement>) => void
  onFocusWithinChange?: (focused: boolean) => void
  showFirstUseHint?: boolean
  onDismissFirstUseHint?: () => void
  globalAmbientMode?: PersonaAmbientMode
  personaAmbientMode?: PersonaAmbientMode | null
  effectiveAmbientMode?: PersonaAmbientMode
  ambientSurface?: "web" | "sidepanel"
  ambientPreferenceMessage?: string | null
  onGlobalAmbientModeChange?: (mode: PersonaAmbientMode) => void
  onPersonaAmbientModeChange?: (mode: PersonaAmbientMode | null) => void
  dockRef: React.Ref<HTMLDivElement>
}

export const BuddyShellDock: React.FC<BuddyShellDockProps> = ({
  characterBinding,
  characterBusy = false,
  buddySummary,
  personaId = null,
  isOpen,
  isDormant = false,
  visualPack = null,
  visualState = "idle",
  visualGeneration = 0,
  visualActionToken = null,
  visualRasterFallback = false,
  companionPhase = "idle",
  companionSuspension = "none",
  companionTransientOffsetX = 0,
  reducedMotion = false,
  visualFacing = "right",
  nudgeActive = false,
  visualDiagnostic = null,
  liveControl = null,
  onVisualRenderError,
  onVisualReady,
  onVideoPresented,
  onVideoRetry,
  onVideoFallback,
  onVisualFailure,
  onVisualComplete,
  position,
  onDragHandlePointerDown,
  onDragHandleKeyDown,
  onOpenControls,
  onCloseControls,
  onBuddyPointerDown,
  onBuddyKeyDown,
  onFocusWithinChange,
  showFirstUseHint = false,
  onDismissFirstUseHint,
  globalAmbientMode,
  personaAmbientMode,
  effectiveAmbientMode,
  ambientSurface,
  ambientPreferenceMessage,
  onGlobalAmbientModeChange,
  onPersonaAmbientModeChange,
  dockRef
}) => {
  const visualRenderer = visualPack
    ? getPersonaVisualRenderer(visualPack.renderer_type)
    : null
  const canMountVisualRenderer =
    !isDormant && Boolean(visualPack?.manifest && visualRenderer)
  const controlsButton = React.useRef<HTMLButtonElement>(null)
  const openPageHelp = () => {
    controlsButton.current?.focus()
    onCloseControls()
    window.dispatchEvent(new Event("tldw:open-help-modal"))
  }
  const slot = useGuideSlot((state) => state.slot)
  const guideManifest = visualPack?.renderer_type === "video_clips"
    ? videoManifestFor(visualPack)?.fallback_manifest
    : visualPack?.manifest
  const guideAssets = React.useMemo(
    () => (slot && visualPack ? getAssetsById(visualPack) : null),
    [slot, visualPack]
  )
  const showVisualDiagnostic =
    Boolean(visualDiagnostic) &&
    (isOpen || visualDiagnostic?.severity !== "info")
  const focusedLiveSession = liveControl?.focusedSession ?? null
  const hasCurrentReview =
    liveControl?.feedback?.status === "review" &&
    liveControl.feedback.sessionId === focusedLiveSession?.sessionId &&
    liveControl.feedback.personaId === focusedLiveSession?.personaId &&
    (!personaId || personaId === focusedLiveSession?.personaId)
  const urgentCount = Math.max(
    focusedLiveSession?.pendingApprovalCount ?? 0,
    hasCurrentReview ? 1 : 0
  )
  const liveStatusLabel = urgentCount > 0
    ? "Needs approval"
    : focusedLiveSession?.lifecycle === "recovering"
      ? "Recovering"
      : focusedLiveSession?.lifecycle === "offline"
        ? "Offline"
        : liveControl?.streamState === "error"
          ? "Error"
          : null

  return (
    <div
      ref={dockRef}
      data-testid="persona-buddy-dock"
      data-dormant={isDormant ? "true" : "false"}
      data-companion-phase={companionPhase}
      data-companion-suspension={companionSuspension}
      data-companion-generation={visualGeneration}
      data-companion-requested-state={visualState}
      data-companion-effective-mode={effectiveAmbientMode}
      data-companion-transient-offset-x={companionTransientOffsetX}
      className="group fixed z-[1100] flex max-h-[calc(100dvh-32px)] flex-col gap-2 overflow-y-auto"
      onFocusCapture={() => onFocusWithinChange?.(true)}
      onBlurCapture={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          onFocusWithinChange?.(false)
        }
      }}
      style={{
        visibility: slot && !liveStatusLabel ? "hidden" : undefined,
        left: position.x,
        top: position.y
      }}
    >
      {slot && !liveStatusLabel && canMountVisualRenderer && guideManifest && guideAssets && (
        <GuideArtwork
            slot={slot}
            manifest={guideManifest}
            assets={guideAssets}
            state={
              visualState === "thinking" ||
              visualState === "listening" ||
              visualState === "tool_running"
                ? visualState
                : "idle"
            }
            animate={!reducedMotion}
          />
        )}
      <div
        data-testid="persona-buddy-drag-handle"
        role="button"
        tabIndex={0}
        aria-label="Move avatar with arrow keys; Home resets position"
        onPointerDown={onDragHandlePointerDown}
        onKeyDown={onDragHandleKeyDown}
        className="shrink-0 cursor-grab rounded-full border border-border bg-bg/95 px-3 py-1 text-xs font-medium text-text-muted shadow-sm backdrop-blur active:cursor-grabbing focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary"
      >
        Drag avatar
      </div>
      <div className="flex items-center gap-1">
        <button
          type="button"
          onPointerDown={onBuddyPointerDown}
          onKeyDown={onBuddyKeyDown}
          disabled={isDormant}
          aria-expanded={isOpen}
          aria-label={`Avatar for ${buddySummary.persona_name}`}
          className="relative flex h-16 w-16 shrink-0 cursor-grab items-center justify-center rounded-2xl border border-border bg-bg/90 p-2 shadow-lg backdrop-blur focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary active:cursor-grabbing"
        >
          {canMountVisualRenderer && visualPack ? (
            <AvatarPat
              enabled={
                !reducedMotion && !isOpen && !liveStatusLabel && visualState === "idle"
              }
            >
              <div
                data-testid="persona-buddy-visual-wrapper"
                className="relative flex h-12 w-12 shrink-0 items-center justify-center overflow-hidden rounded-xl bg-surface2 transition-transform duration-150"
                style={{
                  transform: `${visualFacing === "left" ? "scaleX(-1)" : "scaleX(1)"} ${nudgeActive ? "translateX(4px)" : "translateX(0)"}`
                }}
              >
                <PersonaVisualRendererHost
                  pack={visualPack}
                  requestedState={visualState}
                  generation={visualGeneration}
                  actionToken={visualActionToken}
                  rasterFallback={visualRasterFallback}
                  reducedMotion={reducedMotion}
                  fallbackLabel={buddySummary.persona_name}
                  className="max-h-10 max-w-10 object-contain"
                  onRenderError={onVisualRenderError}
                  onReady={onVisualReady}
                  onVideoPresented={onVideoPresented}
                  onVideoRetry={onVideoRetry}
                  onVideoFallback={onVideoFallback}
                  onFailure={onVisualFailure}
                  onComplete={onVisualComplete}
                />
                {characterBinding && (
                  <ShellCharacterLayer
                    binding={characterBinding}
                    pack={visualPack}
                    reducedMotion={reducedMotion}
                    busy={characterBusy || !!slot || isOpen || !!liveStatusLabel ||
                      liveControl?.feedback?.status === "pending" ||
                      visualState !== "idle" || companionPhase !== "idle"}
                  />
                )}
              </div>
            </AvatarPat>
          ) : (
            <span aria-hidden="true" className="h-3 w-3 rounded-full bg-text-muted/50" />
          )}
          {liveStatusLabel ? (
            <div
              data-testid="persona-buddy-live-status"
              className="absolute -bottom-6 left-0 whitespace-nowrap rounded-full border border-border bg-bg/95 px-2 py-0.5 text-caption font-medium text-text-muted shadow-sm"
            >
              {liveStatusLabel}
            </div>
          ) : null}
          {urgentCount > 0 ? (
            <span
              data-testid="persona-buddy-urgent-badge"
              className="inline-flex min-h-5 min-w-5 shrink-0 items-center justify-center rounded-full bg-danger px-1.5 text-caption font-semibold text-white"
            >
              {urgentCount}
            </span>
          ) : null}
        </button>

        <button
          type="button"
          ref={controlsButton}
          aria-label="Open avatar controls"
          onClick={onOpenControls}
          className="inline-flex size-7 shrink-0 items-center justify-center rounded-lg [@media(pointer:coarse)]:size-11 border border-border bg-bg text-sm text-text opacity-0 shadow-sm transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 [@media(pointer:coarse)]:opacity-100"
        >
          ⋯
        </button>
      </div>

      {showFirstUseHint ? (
        <div data-testid="persona-buddy-first-use-hint" className="max-w-[220px] rounded-lg border border-border bg-bg/95 px-3 py-2 text-xs text-text-muted shadow-sm">
          Click to react · double-click for controls · drag to move
          <button type="button" className="ml-2 font-medium text-text" onClick={onDismissFirstUseHint}>
            Got it
          </button>
        </div>
      ) : null}

      {showVisualDiagnostic && visualDiagnostic ? (
        <div
          data-testid="persona-buddy-visual-diagnostic"
          data-severity={visualDiagnostic.severity}
          className={`max-w-[220px] shrink-0 rounded-lg border px-3 py-2 text-xs leading-5 shadow-sm backdrop-blur ${getPersonaVisualDiagnosticToneClassName(visualDiagnostic.severity)}`}
        >
          <div className="font-medium text-inherit">
            {visualDiagnostic.title}
          </div>
          <div>{visualDiagnostic.message}</div>
        </div>
      ) : null}

      {/* Closing keeps the draft and pending request within this Persona lifetime. */}
      <BuddyShellPopover
        key={personaId?.trim() || ""}
        isOpen={isOpen && !isDormant}
        buddySummary={buddySummary}
        personaId={personaId}
        visualDiagnostic={visualDiagnostic}
        liveControl={liveControl}
        globalAmbientMode={globalAmbientMode}
        personaAmbientMode={personaAmbientMode}
        effectiveAmbientMode={effectiveAmbientMode}
        ambientSurface={ambientSurface}
        ambientPreferenceMessage={ambientPreferenceMessage}
        onGlobalAmbientModeChange={onGlobalAmbientModeChange}
        onPersonaAmbientModeChange={onPersonaAmbientModeChange}
        onClose={onCloseControls}
        onOpenPageHelp={ambientSurface === "sidepanel" ? undefined : openPageHelp}
      />
    </div>
  )
}

export default BuddyShellDock
