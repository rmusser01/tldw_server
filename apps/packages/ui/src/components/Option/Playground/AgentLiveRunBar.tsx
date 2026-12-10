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
    <div data-testid="agent-live-run-container" className={cn("mb-2 flex flex-col gap-1.5", className)}>
      {showEpochBanner ? (
        <div
          data-testid="agent-context-epoch-banner"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warn/50 bg-surface2 px-3 py-1.5 text-xs text-text"
        >
          <span className="inline-flex items-center gap-1.5">
            <AlertCircle className="size-3.5 shrink-0 text-warn" aria-hidden="true" />
            <span>
              Queued follow-ups paused after context change ({contextEpochBannerReason}).
            </span>
          </span>
          <div className="flex items-center gap-1.5">
            {onDiscardQueuedOnEpoch ? (
              <button
                type="button"
                onClick={onDiscardQueuedOnEpoch}
                className="rounded border border-border px-2 py-0.5 text-[11px] text-text-muted hover:bg-surface"
              >
                Clear queued
              </button>
            ) : null}
            {onAdoptContextEpoch ? (
              <button
                type="button"
                onClick={onAdoptContextEpoch}
                className="rounded bg-primary px-2.5 py-0.5 text-[11px] font-medium text-primary-foreground hover:bg-primaryStrong"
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
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface px-3 py-1.5 text-xs text-text"
        >
          <div className="flex items-center gap-2">
            {state === "running" || state === "reconciling" ? (
              <Loader2 className="size-3.5 animate-spin text-primary" aria-hidden="true" />
            ) : (
              <PauseCircle className="size-3.5 text-warn" aria-hidden="true" />
            )}
            <span className="font-medium text-text">
              {getStatusLabel(state, dispatchHeld)}
            </span>
            <span
              data-testid="agent-execution-host-mode"
              className="rounded border border-border bg-surface2 px-1.5 py-0.5 text-[10px] text-text-muted"
            >
              {capabilityMode === "shared_worker" ? "Cross-tab host" : "Tab host"}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1">
            {onSendModeChange ? (
              <div
                role="group"
                aria-label="In-flight delivery mode"
                className="inline-flex rounded-md border border-border bg-surface2 p-0.5"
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
                        "inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-focus",
                        active
                          ? "bg-primary text-primary-foreground"
                          : "text-text-muted hover:text-text"
                      )}
                    >
                      <Icon className="size-3" aria-hidden="true" />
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
                className="inline-flex items-center gap-1 rounded-md border border-border bg-surface2 px-2 py-1 text-[11px] font-medium text-text hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {dispatchHeld ? (
                  <>
                    <PlayCircle className="size-3 text-primary" aria-hidden="true" />
                    Resume
                  </>
                ) : (
                  <>
                    <PauseCircle className="size-3 text-warn" aria-hidden="true" />
                    Hold
                  </>
                )}
              </button>
            ) : null}

            {onStop ? (
              <button
                type="button"
                onClick={onStop}
                className="inline-flex items-center gap-1 rounded-md border border-danger/40 px-2 py-1 text-[11px] font-medium text-danger hover:bg-surface2 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <Square className="size-3" aria-hidden="true" />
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
