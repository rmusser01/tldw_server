import React from "react"
import {
  Compass,
  CornerDownRight,
  Loader2,
  PauseCircle,
  PlayCircle,
  Square,
  AlertCircle,
} from "lucide-react"
import type { ACPSessionState } from "@/services/acp/types"
import type { ExecutionHostCapabilityMode } from "@/services/execution-host/execution-host-types"
import { cn } from "@/libs/utils"

export type AgentRunSendMode = "steer" | "redirect" | "queue"

export interface AgentLiveRunBarProps {
  sessionId?: string | null
  state?: ACPSessionState | null
  dispatchHeld?: boolean
  capabilityMode?: ExecutionHostCapabilityMode
  sendMode: AgentRunSendMode
  onSendModeChange?: (mode: AgentRunSendMode) => void
  onStop?: () => void
  onToggleDispatchHold?: (nextHeld: boolean) => void
  contextEpochBannerReason?: string | null
  onAdoptContextEpoch?: () => void
  onDiscardQueuedOnEpoch?: () => void
  className?: string
}

const ACTIVE_BAR_STATES = new Set<ACPSessionState>([
  "running",
  "waiting_permission",
  "waiting_ask_user",
  "reconciling",
  "held",
])

const getStatusLabel = (state: ACPSessionState | null | undefined, held: boolean): string => {
  if (held && (!state || state === "connected" || state === "held")) return "Dispatches held"
  switch (state) {
    case "running":
      return "Agent running"
    case "waiting_permission":
      return "Waiting approval"
    case "waiting_ask_user":
      return "Waiting for input"
    case "reconciling":
      return "Reconciling"
    case "held":
      return "Dispatches held"
    default:
      return "Agent active"
  }
}

/**
 * Compact Zone 3 Live Run Bar (A09-A10 + D6 context-epoch banner).
 * Calm default: renders null when no active/held agent run and no D6 epoch banner exists.
 */
export const AgentLiveRunBar: React.FC<AgentLiveRunBarProps> = ({
  sessionId,
  state,
  dispatchHeld = false,
  capabilityMode = "tab_fallback",
  sendMode,
  onSendModeChange,
  onStop,
  onToggleDispatchHold,
  contextEpochBannerReason,
  onAdoptContextEpoch,
  onDiscardQueuedOnEpoch,
  className,
}) => {
  const showRunBar = Boolean(sessionId && (dispatchHeld || (state && ACTIVE_BAR_STATES.has(state))))
  const showEpochBanner = Boolean(contextEpochBannerReason)

  if (!showRunBar && !showEpochBanner) {
    return null
  }

  return (
    <div
      data-testid="agent-live-run-container"
      className={cn("mb-2 flex min-w-0 flex-col gap-1.5 text-caption text-text", className)}
    >
      {showEpochBanner ? (
        <div
          data-testid="agent-context-epoch-banner"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warn/50 bg-surface2 px-3 py-1.5"
        >
          <span className="flex min-w-0 items-start gap-1.5">
            <AlertCircle className="mt-px size-3.5 shrink-0 text-warn" aria-hidden="true" />
            <span className="min-w-0 break-words">
              Queued follow-ups paused after context change ({contextEpochBannerReason}).
            </span>
          </span>
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            {onDiscardQueuedOnEpoch ? (
              <button
                type="button"
                onClick={onDiscardQueuedOnEpoch}
                className="min-h-7 rounded-lg border border-border px-2 py-0.5 text-text-muted hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                Clear queued
              </button>
            ) : null}
            {onAdoptContextEpoch ? (
              <button
                type="button"
                onClick={onAdoptContextEpoch}
                className="min-h-7 rounded-lg bg-primary px-2.5 py-0.5 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                Adopt new context
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      {showRunBar ? (
        <div
          data-testid="agent-live-run-bar"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface px-3 py-1.5"
        >
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-2 font-medium">
              {state === "running" || state === "reconciling" ? (
                <Loader2 className="size-3.5 shrink-0 animate-spin text-primary" aria-hidden="true" />
              ) : (
                <PauseCircle className="size-3.5 shrink-0 text-warn" aria-hidden="true" />
              )}
              {getStatusLabel(state, dispatchHeld)}
            </span>
            <span
              data-testid="agent-execution-host-mode"
              className="rounded border border-border bg-surface2 px-1.5 py-0.5 text-text-muted"
            >
              {capabilityMode === "shared_worker" ? "Cross-tab host" : "Tab host"}
            </span>
          </div>

          <div className="flex min-w-0 flex-wrap items-center gap-1">
            {onSendModeChange ? (
              <div
                role="group"
                aria-label="In-flight delivery mode"
                className="inline-flex min-w-0 max-w-full flex-wrap rounded-md border border-border bg-surface2 p-0.5"
              >
                {(
                  [
                    { id: "steer", label: "Steer", icon: Compass },
                    { id: "redirect", label: "Redirect", icon: CornerDownRight },
                    { id: "queue", label: "Queue", icon: PlayCircle },
                  ] as const
                ).map((mode) => {
                  const Icon = mode.icon
                  const active = sendMode === mode.id
                  return (
                    <button
                      key={mode.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onSendModeChange(mode.id)}
                      className={cn(
                        "inline-flex min-h-7 items-center gap-1 rounded-lg px-2 py-0.5 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus",
                        active
                          ? "bg-primary text-primary-foreground"
                          : "text-text-muted hover:text-text"
                      )}
                    >
                      <Icon className="size-3 shrink-0" aria-hidden="true" />
                      {mode.label}
                    </button>
                  )
                })}
              </div>
            ) : null}

            {onToggleDispatchHold ? (
              <button
                type="button"
                onClick={() => onToggleDispatchHold(!dispatchHeld)}
                className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-border bg-surface2 px-2 py-1 font-medium hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {dispatchHeld ? (
                  <>
                    <PlayCircle className="size-3 shrink-0 text-primary" aria-hidden="true" />
                    Resume
                  </>
                ) : (
                  <>
                    <PauseCircle className="size-3 shrink-0 text-warn" aria-hidden="true" />
                    Hold
                  </>
                )}
              </button>
            ) : null}

            {onStop ? (
              <button
                type="button"
                onClick={onStop}
                className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-danger/40 px-2 py-1 font-medium text-danger hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <Square className="size-3 shrink-0" aria-hidden="true" />
                Stop
              </button>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  )
}

export default AgentLiveRunBar
