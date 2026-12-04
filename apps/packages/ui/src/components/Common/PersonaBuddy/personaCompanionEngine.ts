import type {
  PersonaAmbientMode,
  PersonaCompanionBehavior,
  PersonaCompanionBehaviorEntry,
  PersonaVisualStateId
} from "@/types/persona-visuals"

import {
  createPersonaCompanionDiagnostic,
  type PersonaCompanionDiagnosticEvent
} from "./personaCompanionDiagnostics"
import { resolveEffectiveAmbientMode } from "./personaCompanionPolicy"
import { PERSONA_VIDEO_FRAME_TIMEOUT_MS, type PersonaVisualVideoPresentation } from "./personaVisualTypes"

export type { PersonaCompanionDiagnosticEvent }

export type PersonaCompanionTimer = unknown

export type PersonaCompanionRuntime = {
  now: () => number
  random: () => number
  setTimer: (callback: () => void, delayMs: number) => PersonaCompanionTimer
  clearTimer: (timer: PersonaCompanionTimer) => void
  diagnose?: (event: PersonaCompanionDiagnosticEvent) => void
}

export type PersonaCompanionTiming = {
  ambientMinMs?: number
  ambientMaxMs?: number
  actionDurationMs?: number
  movementDistancePx?: number
}

export type PersonaCompanionInput = {
  personaId?: string | null
  packId?: string | null
  packRevision?: string | number | null
  semanticState?: PersonaVisualStateId
  mode: PersonaAmbientMode
  surface: string
  visibility: "visible" | "hidden"
  controlsOpen: boolean
  focusWithin: boolean
  dragging: boolean
  reducedMotion: boolean
  behavior?: PersonaCompanionBehavior | null
  availableStates?: Iterable<PersonaVisualStateId>
  mirrorSafeStates?: Iterable<PersonaVisualStateId>
  videoDurations?: Partial<Record<PersonaVisualStateId, number>>
  videoRasterStates?: readonly PersonaVisualStateId[]
  horizontalBounds?: { min: number; max: number }
  timing?: PersonaCompanionTiming
}

export type PersonaCompanionSnapshot = {
  generation: number
  phase: "idle" | "action"
  actionToken: number | null
  requestedState: PersonaVisualStateId
  facing: "left" | "right"
  turnPresentationFacing?: "left" | "right"
  rasterFallback?: true
  transientOffsetX: number
  suspension:
    | "none"
    | "semantic"
    | "hidden"
    | "controls"
    | "focus"
    | "drag"
    | "reduced_motion"
    | "surface"
}

export type PersonaVisualLeaseSource = string

export type PersonaVisualStateLease = {
  source: PersonaVisualLeaseSource
  state: PersonaVisualStateId
  release: () => void
}

export type PersonaCompanionReactionTrigger = "click" | "space" | "drag"

export interface PersonaCompanionEngine {
  update(input: PersonaCompanionInput): void
  react(trigger: PersonaCompanionReactionTrigger): boolean
  acquireLease(
    source: PersonaVisualLeaseSource,
    state: PersonaVisualStateId,
    ttlMs: number
  ): PersonaVisualStateLease
  completeAction(actionToken: number, succeeded: boolean): void
  videoActionPresented(generation: number, actionToken: number, presentation: PersonaVisualVideoPresentation): void
  videoActionRetrying(generation: number, actionToken: number): void
  videoActionUsingFallback(generation: number, actionToken: number): void
  getSnapshot(): PersonaCompanionSnapshot
  subscribe(listener: () => void): () => void
  dispose(): void
}

type NormalizedEntry = PersonaCompanionBehaviorEntry & {
  suggested_weight: number
  suggested_cooldown_ms: number
}

type NormalizedInput = Omit<
  PersonaCompanionInput,
  | "behavior"
  | "availableStates"
  | "mirrorSafeStates"
  | "horizontalBounds"
  | "timing"
> & {
  personaId: string | null
  packId: string | null
  packRevision: string | number | null
  semanticState: PersonaVisualStateId
  entries: NormalizedEntry[]
  availableStates: Set<PersonaVisualStateId>
  mirrorSafeStates: Set<PersonaVisualStateId>
  horizontalBounds: { min: number; max: number }
  timing: Required<PersonaCompanionTiming>
  signature: string
}

type LeaseRecord = {
  token: number
  state: PersonaVisualStateId
  expiresAt: number
}

type PreparedMove = {
  entry: NormalizedEntry
  desiredFacing: "left" | "right"
  targetOffsetX: number
}

type ActiveAction = {
  token: number
  entry: NormalizedEntry
  trigger: "ambient" | "click" | "drag"
  pendingMove?: PreparedMove
  targetOffsetX?: number
  video?: "waiting" | "presented" | "retrying" | "resumed" | "fallback"
  motion?: {
    startOffsetX: number
    targetOffsetX: number
    startAt: number
    endAt: number
  }
}

const AMBIENT_MIN_MS = 30_000
const AMBIENT_MAX_MS = 90_000
const ACTION_MIN_MS = 150
const ACTION_MAX_MS = 8_000
const VIDEO_ACTION_MAX_MS = 10_000
const VIDEO_STARTUP_MAX_MS = 8_000
const VIDEO_END_GRACE_MS = 750
const COOLDOWN_MAX_MS = 86_400_000
const WEIGHT_MAX = 1_000_000
const LEASE_MIN_MS = 150
const LEASE_MAX_MS = 86_400_000
const DEFAULT_ACTION_MS = 1_000
const DEFAULT_MOVEMENT_PX = 48
const MOTION_TICK_MS = 16
let nextActionToken = 0

const clampNumber = (
  value: unknown,
  minimum: number,
  maximum: number,
  fallback: number
): number =>
  typeof value === "number" && Number.isFinite(value)
    ? Math.min(maximum, Math.max(minimum, value))
    : fallback

const randomUnit = (random: () => number): number => {
  const value = random()
  return typeof value === "number" && Number.isFinite(value)
    ? Math.min(1 - Number.EPSILON, Math.max(0, value))
    : 0
}

const isValidHorizontalMovement = (movement: unknown): boolean => {
  if (
    typeof movement !== "object" ||
    movement === null ||
    Array.isArray(movement)
  ) {
    return false
  }
  const {
    direction,
    motion_start_ratio: start,
    motion_end_ratio: end
  } = movement as Record<string, unknown>
  return (
    direction === "horizontal" &&
    typeof start === "number" &&
    Number.isFinite(start) &&
    start >= 0 &&
    start <= 1 &&
    typeof end === "number" &&
    Number.isFinite(end) &&
    end >= 0 &&
    end <= 1 &&
    start <= end
  )
}

const normalizeEntry = (
  entry: PersonaCompanionBehaviorEntry
): NormalizedEntry | null => {
  const weight = entry.suggested_weight
  const cooldown = entry.suggested_cooldown_ms
  const hasMovement = Object.prototype.hasOwnProperty.call(entry, "movement")
  const movement = entry.movement as unknown
  const validMovement = isValidHorizontalMovement(movement)
  if (
    (weight !== undefined &&
      (typeof weight !== "number" || !Number.isFinite(weight) || weight < 0)) ||
    (cooldown !== undefined &&
      (typeof cooldown !== "number" ||
        !Number.isFinite(cooldown) ||
        cooldown < 0)) ||
    (entry.category === "move" ? !hasMovement || !validMovement : hasMovement)
  ) {
    return null
  }
  return {
    ...entry,
    suggested_weight:
      weight === undefined ? 1 : Math.min(WEIGHT_MAX, weight),
    suggested_cooldown_ms:
      cooldown === undefined ? 0 : Math.min(COOLDOWN_MAX_MS, cooldown)
  }
}

const normalizeInput = (input: PersonaCompanionInput): NormalizedInput => {
  const mode = resolveEffectiveAmbientMode({
    persona: input.mode,
    readFailed: false,
    surface: input.surface
  })
  const rawMin = clampNumber(
    input.timing?.ambientMinMs,
    AMBIENT_MIN_MS,
    AMBIENT_MAX_MS,
    AMBIENT_MIN_MS
  )
  const rawMax = clampNumber(
    input.timing?.ambientMaxMs,
    AMBIENT_MIN_MS,
    AMBIENT_MAX_MS,
    AMBIENT_MAX_MS
  )
  const ambientMinMs = Math.min(rawMin, rawMax)
  const ambientMaxMs = Math.max(rawMin, rawMax)
  const rawBounds = input.horizontalBounds
  const firstBound = clampNumber(rawBounds?.min, -1_000_000, 1_000_000, 0)
  const secondBound = clampNumber(rawBounds?.max, -1_000_000, 1_000_000, 0)
  const horizontalBounds = {
    min: Math.min(firstBound, secondBound),
    max: Math.max(firstBound, secondBound)
  }
  const movementLimit = horizontalBounds.max - horizontalBounds.min
  const timing = {
    ambientMinMs,
    ambientMaxMs,
    actionDurationMs: clampNumber(
      input.timing?.actionDurationMs,
      ACTION_MIN_MS,
      ACTION_MAX_MS,
      DEFAULT_ACTION_MS
    ),
    movementDistancePx: clampNumber(
      input.timing?.movementDistancePx,
      0,
      movementLimit,
      Math.min(DEFAULT_MOVEMENT_PX, movementLimit)
    )
  }
  const entries = (input.behavior?.entries ?? [])
    .map(normalizeEntry)
    .filter((entry): entry is NormalizedEntry => entry !== null)
  const availableStates = new Set(
    input.availableStates ?? entries.map((entry) => entry.state)
  )
  const mirrorSafeStates = new Set(input.mirrorSafeStates ?? [])
  const serializable = {
    ...input,
    mode,
    behavior: entries,
    availableStates: [...availableStates].sort(),
    mirrorSafeStates: [...mirrorSafeStates].sort(),
    horizontalBounds,
    timing
  }

  return {
    ...input,
    mode,
    personaId: input.personaId ?? null,
    packId: input.packId ?? null,
    packRevision: input.packRevision ?? null,
    semanticState: input.semanticState ?? "idle",
    entries,
    availableStates,
    mirrorSafeStates,
    horizontalBounds,
    timing,
    signature: JSON.stringify(serializable)
  }
}

const semanticPriority = (state: PersonaVisualStateId): number => {
  if (state === "error") return 90
  if (state === "approval_needed") return 80
  if (state === "offline") return 70
  if (state === "wake_armed") return 60
  if (state === "listening") return 50
  if (state === "thinking") return 40
  if (state === "speaking") return 30
  if (state === "tool_running") return 20
  return state === "idle" ? 0 : 20
}

const createDefaultRuntime = (): PersonaCompanionRuntime => ({
  now: () => performance.now(),
  random: Math.random,
  setTimer: (callback, delayMs) => setTimeout(callback, delayMs),
  clearTimer: (timer) => clearTimeout(timer as ReturnType<typeof setTimeout>)
})

export const createPersonaCompanionEngine = (
  runtime: PersonaCompanionRuntime = createDefaultRuntime()
): PersonaCompanionEngine => {
  let input = normalizeInput({
    mode: "off",
    surface: "web",
    visibility: "visible",
    controlsOpen: false,
    focusWithin: false,
    dragging: false,
    reducedMotion: false
  })
  let hasInput = false
  let disposed = false
  let generation = 0
  let leaseToken = 0
  let scheduledTimer: PersonaCompanionTimer | null = null
  let ambientDueAt: number | null = null
  let actionDueAt: number | null = null
  let motionDueAt: number | null = null
  let currentAction: ActiveAction | null = null
  let lastAmbientState: PersonaVisualStateId | null = null
  let transientOffsetX = 0
  let facing: "left" | "right" = "right"
  const listeners = new Set<() => void>()
  const leases = new Map<PersonaVisualLeaseSource, LeaseRecord>()
  const lastSelectedAt = new Map<PersonaVisualStateId, number>()
  let snapshot: PersonaCompanionSnapshot = {
    generation,
    phase: "idle",
    actionToken: null,
    requestedState: "idle",
    facing,
    transientOffsetX,
    suspension: "none"
  }

  const diagnose = (event: PersonaCompanionDiagnosticEvent) => {
    runtime.diagnose?.(
      createPersonaCompanionDiagnostic({
        ...event,
        personaId: input.personaId ?? undefined,
        packId: input.packId ?? undefined
      })
    )
  }

  const clearScheduledTimer = () => {
    if (scheduledTimer !== null) runtime.clearTimer(scheduledTimer)
    scheduledTimer = null
  }

  const advanceGeneration = () => {
    generation += 1
    clearScheduledTimer()
  }

  const notifySnapshot = (
    next: Omit<PersonaCompanionSnapshot, "generation" | "actionToken" | "rasterFallback">
  ) => {
    const actionToken = currentAction?.token ?? null
    const rasterFallback = currentAction?.video === "fallback" ? true : undefined
    const changed =
      snapshot.generation !== generation ||
      snapshot.phase !== next.phase ||
      snapshot.actionToken !== actionToken ||
      snapshot.requestedState !== next.requestedState ||
      snapshot.facing !== next.facing ||
      snapshot.turnPresentationFacing !== next.turnPresentationFacing ||
      snapshot.rasterFallback !== rasterFallback ||
      snapshot.transientOffsetX !== next.transientOffsetX ||
      snapshot.suspension !== next.suspension
    if (!changed) return
    snapshot = { generation, actionToken, ...next, ...(rasterFallback ? { rasterFallback } : {}) }
    listeners.forEach((listener) => listener())
  }

  const expireLeases = (): boolean => {
    const now = runtime.now()
    let expired = false
    for (const [source, lease] of leases) {
      if (lease.expiresAt <= now) {
        leases.delete(source)
        expired = true
      }
    }
    return expired
  }

  const winningSemanticState = (): PersonaVisualStateId => {
    let winning = input.semanticState
    for (const lease of leases.values()) {
      if (semanticPriority(lease.state) > semanticPriority(winning)) {
        winning = lease.state
      }
    }
    return winning
  }

  const suspensionFor = (semanticState: PersonaVisualStateId) => {
    if (semanticState !== "idle") return "semantic" as const
    if (input.visibility === "hidden") return "hidden" as const
    if (input.controlsOpen) return "controls" as const
    if (input.focusWithin) return "focus" as const
    if (input.dragging) return "drag" as const
    if (input.reducedMotion) return "reduced_motion" as const
    if (input.surface !== "web" && input.surface !== "sidepanel") {
      return "surface" as const
    }
    return "none" as const
  }

  const directInteractionEligible = (semanticState: PersonaVisualStateId) =>
    semanticState === "idle" &&
    input.visibility === "visible" &&
    !input.controlsOpen &&
    !input.dragging &&
    (input.surface === "web" || input.surface === "sidepanel")

  const nextAmbientInterval = (): number => {
    const range = input.timing.ambientMaxMs - input.timing.ambientMinMs
    return input.timing.ambientMinMs + Math.floor(randomUnit(runtime.random) * range)
  }

  const ensureAmbientDue = () => {
    if (ambientDueAt === null) ambientDueAt = runtime.now() + nextAmbientInterval()
  }

  const chooseWeighted = (candidates: NormalizedEntry[]): NormalizedEntry => {
    const total = candidates.reduce(
      (sum, candidate) => sum + candidate.suggested_weight,
      0
    )
    if (total <= 0) return candidates[0]
    let target = randomUnit(runtime.random) * total
    for (const candidate of candidates) {
      target -= candidate.suggested_weight
      if (target < 0) return candidate
    }
    return candidates[candidates.length - 1]
  }

  const actionDuration = (state: PersonaVisualStateId) =>
    clampNumber(input.videoDurations?.[state], ACTION_MIN_MS, VIDEO_ACTION_MAX_MS, input.timing.actionDurationMs)

  const isDirectionalTurn = (state: PersonaVisualStateId) =>
    state === "ambient.turn.left" || state === "ambient.turn.right"

  const findTurnEntry = (desiredFacing: "left" | "right"): NormalizedEntry | null => {
    const exact = input.entries.find(
      (entry) =>
        entry.trigger === "ambient" &&
        entry.state === `ambient.turn.${desiredFacing}` &&
        input.availableStates.has(entry.state)
    )
    if (exact) return exact
    const videoTurns = input.entries.filter((entry) =>
      entry.trigger === "ambient" &&
      entry.state.startsWith("ambient.turn.") &&
      !isDirectionalTurn(entry.state) &&
      input.availableStates.has(entry.state) &&
      input.videoDurations?.[entry.state] !== undefined &&
      entry.suggested_weight > 0 &&
      (desiredFacing === "right" || input.mirrorSafeStates.has(entry.state))
    )
    return videoTurns.length ? chooseWeighted(videoTurns) : null
  }

  const startMotion = (action: ActiveAction, startAt: number, duration: number, notBefore = startAt) => {
    if (action.targetOffsetX === undefined) return
    const movement = action.entry.movement
    const motionStart = Math.max(notBefore, startAt + duration * (movement?.motion_start_ratio ?? 0))
    action.motion = {
      startOffsetX: transientOffsetX,
      targetOffsetX: action.targetOffsetX,
      startAt: motionStart,
      endAt: Math.max(motionStart, startAt + duration * (movement?.motion_end_ratio ?? 1))
    }
    motionDueAt = action.motion.startAt
  }

  const startAction = (action: Omit<ActiveAction, "token" | "motion" | "video">) => {
    const usesVideo = !input.reducedMotion && input.videoDurations?.[action.entry.state] !== undefined
    currentAction = {
      ...action,
      token: ++nextActionToken,
      video: usesVideo ? "waiting" : undefined
    }
    const now = runtime.now()
    const duration = input.timing.actionDurationMs
    actionDueAt = now + (usesVideo ? VIDEO_STARTUP_MAX_MS : duration)
    if (!usesVideo) startMotion(currentAction, now, duration)
    advanceGeneration()
  }

  const startPreparedMove = (
    prepared: PreparedMove,
    trigger: "ambient" | "click" | "drag"
  ) => {
    if (
      prepared.desiredFacing === facing ||
      input.mirrorSafeStates.has(prepared.entry.state)
    ) {
      facing = prepared.desiredFacing
    }
    startAction({
      entry: prepared.entry,
      trigger,
      targetOffsetX: prepared.targetOffsetX
    })
  }

  const applyMotion = (now: number) => {
    const motion = currentAction?.motion
    if (!motion || now < motion.startAt) return
    const progress = motion.endAt === motion.startAt
      ? 1
      : Math.min(1, Math.max(0, (now - motion.startAt) / (motion.endAt - motion.startAt)))
    transientOffsetX = clampNumber(
      motion.startOffsetX + (motion.targetOffsetX - motion.startOffsetX) * progress,
      input.horizontalBounds.min,
      input.horizontalBounds.max,
      motion.startOffsetX
    )
    motionDueAt = progress >= 1
      ? null
      : Math.min(motion.endAt, now + MOTION_TICK_MS)
  }

  const startEntry = (
    entry: NormalizedEntry,
    trigger: "ambient" | "click" | "drag"
  ) => {
    if (entry.category !== "move") {
      startAction({ entry, trigger })
      return
    }

    const leftRoom = transientOffsetX - input.horizontalBounds.min
    const rightRoom = input.horizontalBounds.max - transientOffsetX
    const desiredFacing: "left" | "right" =
      leftRoom > 0 && rightRoom > 0
        ? randomUnit(runtime.random) < 0.5
          ? "left"
          : "right"
        : leftRoom > 0
          ? "left"
          : "right"
    const signedDistance = desiredFacing === "left" ? -1 : 1
    const targetOffsetX = clampNumber(
      transientOffsetX + signedDistance * input.timing.movementDistancePx,
      input.horizontalBounds.min,
      input.horizontalBounds.max,
      transientOffsetX
    )
    const prepared = { entry, desiredFacing, targetOffsetX }
    const turn = desiredFacing !== facing ? findTurnEntry(desiredFacing) : null
    if (turn) {
      startAction({ entry: turn, trigger, pendingMove: prepared })
      return
    }
    startPreparedMove(prepared, trigger)
  }

  const ambientCandidates = () =>
    input.entries.filter(
      (entry) =>
        entry.trigger === "ambient" &&
        !String(entry.state).startsWith("ambient.turn.") &&
        input.availableStates.has(entry.state) &&
        entry.suggested_weight > 0 &&
        (input.mode === "roaming" || entry.category !== "move")
    )

  const startAmbient = () => {
    const all = ambientCandidates()
    if (all.length === 0) {
      diagnose({ event: "ambient_skipped", failureClass: "empty_set" })
      ensureAmbientDue()
      return
    }
    const now = runtime.now()
    let eligible = all.filter(
      (entry) =>
        now - (lastSelectedAt.get(entry.state) ?? Number.NEGATIVE_INFINITY) >=
        entry.suggested_cooldown_ms
    )
    if (eligible.length === 0) {
      diagnose({ event: "ambient_skipped", failureClass: "cooldown" })
      ensureAmbientDue()
      return
    }
    if (
      lastAmbientState &&
      eligible.length > 1 &&
      eligible.some((entry) => entry.state !== lastAmbientState)
    ) {
      eligible = eligible.filter((entry) => entry.state !== lastAmbientState)
    }
    const selected = chooseWeighted(eligible)
    lastAmbientState = selected.state
    lastSelectedAt.set(selected.state, now)
    diagnose({ event: "ambient_selected", state: selected.state })
    startEntry(selected, "ambient")
  }

  const startRasterFallback = (action: ActiveAction, now: number) => {
    applyMotion(now)
    action.video = "fallback"
    const duration = input.timing.actionDurationMs
    actionDueAt = now + duration
    startMotion(action, now, duration)
  }

  const finishAction = (actionToken: number, succeeded: boolean) => {
    if (!currentAction || currentAction.token !== actionToken) {
      diagnose({ event: "stale_generation", failureClass: "stale_action" })
      return false
    }
    const completed = currentAction
    if (completed.motion) {
      if (succeeded) transientOffsetX = completed.motion.targetOffsetX
      else applyMotion(runtime.now())
    }
    currentAction = null
    actionDueAt = null
    motionDueAt = null
    advanceGeneration()
    if (completed.pendingMove) {
      if (
        succeeded ||
        input.mirrorSafeStates.has(completed.pendingMove.entry.state)
      ) {
        facing = completed.pendingMove.desiredFacing
      }
      startPreparedMove(completed.pendingMove, completed.trigger)
      return true
    }
    ambientDueAt = null
    return true
  }

  const scheduleNext = () => {
    clearScheduledTimer()
    if (disposed) return
    const dueTimes = [
      actionDueAt,
      motionDueAt,
      ambientDueAt,
      ...[...leases.values()].map((lease) => lease.expiresAt)
    ].filter((due): due is number => due !== null && Number.isFinite(due))
    if (dueTimes.length === 0) return
    const due = Math.min(...dueTimes)
    const scheduledGeneration = generation
    const scheduledActionToken = currentAction?.token ?? null
    scheduledTimer = runtime.setTimer(() => {
      scheduledTimer = null
      if (disposed || scheduledGeneration !== generation) {
        diagnose({
          event: "stale_generation",
          failureClass: "stale_timer"
        })
        return
      }
      const now = runtime.now()
      if (expireLeases()) advanceGeneration()
      if (motionDueAt !== null && motionDueAt <= now) applyMotion(now)
      if (actionDueAt !== null && actionDueAt <= now) {
        const video = currentAction?.video
        if (scheduledActionToken === null) {
          diagnose({ event: "stale_generation", failureClass: "stale_timer" })
        } else if (
          currentAction?.token === scheduledActionToken && video && video !== "fallback" &&
          input.videoRasterStates?.includes(currentAction.entry.state)
        ) {
          // A late native callback must not complete the new raster action.
          currentAction.token = ++nextActionToken
          startRasterFallback(currentAction, now)
          advanceGeneration()
        } else {
          finishAction(scheduledActionToken, !currentAction?.pendingMove && (!video || video === "fallback"))
        }
      }
      if (ambientDueAt !== null && ambientDueAt <= now && !currentAction) {
        ambientDueAt = null
        startAmbient()
      }
      settle()
    }, Math.max(0, due - runtime.now()))
  }

  const settle = () => {
    const semanticState = winningSemanticState()
    const suspension = suspensionFor(semanticState)
    if (currentAction && currentAction.trigger !== "ambient") {
      notifySnapshot({
        phase: "action",
        requestedState: currentAction.entry.state,
        facing,
        transientOffsetX,
        suspension: "none"
      })
      scheduleNext()
      return
    }
    if (suspension !== "none") {
      ambientDueAt = null
      notifySnapshot({
        phase: "idle",
        requestedState: semanticState,
        facing,
        transientOffsetX,
        suspension
      })
      scheduleNext()
      return
    }
    if (currentAction) {
      notifySnapshot({
        phase: "action",
        requestedState: currentAction.entry.state,
        facing,
        turnPresentationFacing: isDirectionalTurn(currentAction.entry.state)
          ? undefined
          : currentAction.pendingMove?.desiredFacing,
        transientOffsetX,
        suspension: "none"
      })
      scheduleNext()
      return
    }
    if (input.mode !== "off") ensureAmbientDue()
    notifySnapshot({
      phase: "idle",
      requestedState: "idle",
      facing,
      transientOffsetX,
      suspension: "none"
    })
    scheduleNext()
  }

  const cancelActionForInputChange = () => {
    applyMotion(runtime.now())
    if (currentAction?.trigger === "ambient") {
      diagnose({
        event: "ambient_preempted",
        state: currentAction.pendingMove?.entry.state ?? currentAction.entry.state,
        failureClass: "preempted"
      })
    }
    currentAction = null
    actionDueAt = null
    motionDueAt = null
    ambientDueAt = null
  }

  return {
    update(nextInput) {
      if (disposed) return
      const normalized = normalizeInput(nextInput)
      if (hasInput && normalized.signature === input.signature) return
      const identityChanged =
        hasInput &&
        (normalized.personaId !== input.personaId ||
          normalized.packId !== input.packId ||
          normalized.packRevision !== input.packRevision ||
          normalized.surface !== input.surface)
      if (currentAction) cancelActionForInputChange()
      if (identityChanged) {
        transientOffsetX = 0
        ambientDueAt = null
      }
      if (normalized.dragging && !input.dragging) transientOffsetX = 0
      input = normalized
      hasInput = true
      transientOffsetX = clampNumber(
        transientOffsetX,
        input.horizontalBounds.min,
        input.horizontalBounds.max,
        0
      )
      advanceGeneration()
      settle()
    },
    react(trigger) {
      if (disposed) return false
      if (expireLeases()) advanceGeneration()
      const semantic = winningSemanticState()
      if (
        !directInteractionEligible(semantic) ||
        currentAction
      ) {
        settle()
        return false
      }
      const authoredTrigger = trigger === "space" ? "click" : trigger
      const candidates = input.entries.filter(
        (entry) =>
          entry.trigger === authoredTrigger &&
          input.availableStates.has(entry.state) &&
          entry.suggested_weight > 0
      )
      if (candidates.length === 0) return false
      ambientDueAt = null
      startEntry(chooseWeighted(candidates), authoredTrigger)
      settle()
      return true
    },
    acquireLease(source, state, ttlMs) {
      const token = ++leaseToken
      if (!disposed) {
        leases.set(source, {
          token,
          state,
          expiresAt:
            runtime.now() +
            clampNumber(ttlMs, LEASE_MIN_MS, LEASE_MAX_MS, LEASE_MIN_MS)
        })
        if (currentAction) cancelActionForInputChange()
        advanceGeneration()
        settle()
      }
      let released = false
      return {
        source,
        state,
        release() {
          if (released || disposed) return
          released = true
          if (leases.get(source)?.token !== token) return
          leases.delete(source)
          advanceGeneration()
          settle()
        }
      }
    },
    completeAction(actionToken, succeeded) {
      if (disposed) {
        diagnose({ event: "stale_generation", failureClass: "stale_action" })
        return
      }
      const video = currentAction?.video
      if (succeeded && currentAction?.token === actionToken && (video === "waiting" || video === "retrying")) return
      if (finishAction(actionToken, succeeded)) settle()
    },
    videoActionPresented(expectedGeneration, actionToken, { durationMs, elapsedMs }) {
      if (disposed || expectedGeneration !== generation || currentAction?.token !== actionToken) {
        diagnose({ event: "stale_generation", failureClass: "stale_action" })
        return
      }
      const resuming = currentAction.video === "retrying"
      if (currentAction.video !== "waiting" && !resuming) return
      const now = runtime.now()
      if (actionDueAt === null || now >= actionDueAt) return
      const duration = clampNumber(
        durationMs > 0 ? durationMs : undefined,
        ACTION_MIN_MS,
        VIDEO_ACTION_MAX_MS,
        actionDuration(currentAction.entry.state)
      )
      const startedAt = now - clampNumber(elapsedMs, 0, duration, 0)
      currentAction.video = resuming ? "resumed" : "presented"
      actionDueAt = startedAt + duration + VIDEO_END_GRACE_MS
      startMotion(currentAction, startedAt, duration, resuming ? now : startedAt)
      applyMotion(now)
      settle()
    },
    videoActionRetrying(expectedGeneration, actionToken) {
      if (disposed || expectedGeneration !== generation || currentAction?.token !== actionToken) {
        diagnose({ event: "stale_generation", failureClass: "stale_action" })
        return
      }
      if (currentAction.video !== "presented") return
      const now = runtime.now()
      if (actionDueAt === null || now >= actionDueAt) return
      currentAction.video = "retrying"
      currentAction.motion = undefined
      motionDueAt = null
      actionDueAt = now + PERSONA_VIDEO_FRAME_TIMEOUT_MS + VIDEO_END_GRACE_MS
      settle()
    },
    videoActionUsingFallback(expectedGeneration, actionToken) {
      if (disposed || expectedGeneration !== generation || currentAction?.token !== actionToken) {
        diagnose({ event: "stale_generation", failureClass: "stale_action" })
        return
      }
      if (!currentAction.video || currentAction.video === "fallback") return
      const now = runtime.now()
      if (actionDueAt === null || now >= actionDueAt) return
      startRasterFallback(currentAction, now)
      settle()
    },
    getSnapshot: () => snapshot,
    subscribe(listener) {
      if (disposed) return () => undefined
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    dispose() {
      if (disposed) return
      disposed = true
      clearScheduledTimer()
      leases.clear()
      listeners.clear()
      currentAction = null
      ambientDueAt = null
      actionDueAt = null
      motionDueAt = null
    }
  }
}
