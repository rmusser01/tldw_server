import React from "react"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"
import { AgentPlanStrip } from "./AgentPlanStrip"
import { AgentPinnedDecisionSlot } from "./AgentPinnedDecisionSlot"
import { AgentLiveRunBar, type AgentRunSendMode } from "./AgentLiveRunBar"

export interface AgentZone3DockProps {
  hasActiveSteerDraft?: boolean
  sendMode?: AgentRunSendMode
  onSendModeChange?: (mode: AgentRunSendMode) => void
  onPauseQueue?: () => void
  onClearQueue?: () => void
}

/**
 * Store-connected Zone 3 composite mounted inside PlaygroundForm.tsx.
 * Calm default: returns null (0 DOM nodes) when no active agent run, plan,
 * pending decision, pending lesson proposal, or D6 context-epoch banner exists.
 */
export const AgentZone3Dock: React.FC<AgentZone3DockProps> = ({
  hasActiveSteerDraft = false,
  sendMode = "steer",
  onSendModeChange,
  onPauseQueue,
  onClearQueue,
}) => {
  const activeSessionId = useAgentWorkbenchStore((s) => s.activeSessionId)
  const capabilityMode = useAgentWorkbenchStore((s) => s.capabilityMode)
  const activeRun = useAgentWorkbenchStore((s) =>
    s.activeSessionId ? s.runsBySessionId[s.activeSessionId] : undefined
  )
  const lessonProposals = useAgentWorkbenchStore((s) => s.lessonProposals)
  const contextEpochBannerReason = useAgentWorkbenchStore((s) => s.contextEpochBannerReason)
  const clearContextEpochBanner = useAgentWorkbenchStore((s) => s.clearContextEpochBanner)
  const resolvePermissionLocally = useAgentWorkbenchStore((s) => s.resolvePermissionLocally)
  const resolveAskUserLocally = useAgentWorkbenchStore((s) => s.resolveAskUserLocally)
  const removeLessonProposal = useAgentWorkbenchStore((s) => s.removeLessonProposal)

  const planTasks = activeRun?.planTasks || []
  const pendingPermissions = activeRun?.pendingPermissions || []
  const pendingAskUsers = activeRun?.pendingAskUsers || []
  const hasPendingLessons = lessonProposals.some((p) => p.status === "pending_review")

  const hasRunActivity = Boolean(
    activeSessionId &&
      activeRun &&
      (activeRun.dispatchHeld ||
        activeRun.state === "running" ||
        activeRun.state === "waiting_permission" ||
        activeRun.state === "waiting_ask_user" ||
        activeRun.state === "reconciling" ||
        activeRun.state === "held")
  )

  if (
    planTasks.length === 0 &&
    pendingPermissions.length === 0 &&
    pendingAskUsers.length === 0 &&
    !hasPendingLessons &&
    !hasRunActivity &&
    !contextEpochBannerReason
  ) {
    return null
  }

  return (
    <div data-testid="agent-zone3-dock" className="w-full">
      <AgentPlanStrip tasks={planTasks} />
      <AgentPinnedDecisionSlot
        sessionId={activeSessionId}
        activeAttemptId={activeRun?.attemptId}
        activeGeneration={activeRun?.generation}
        pendingPermissions={pendingPermissions}
        pendingAskUsers={pendingAskUsers}
        pendingLessons={lessonProposals}
        hasActiveSteerDraft={hasActiveSteerDraft}
        onApprovePermission={(params) => {
          if (!activeSessionId) return
          resolvePermissionLocally(activeSessionId, params.requestId)
          void browserExecutionHost.approveDecision({
            sessionId: activeSessionId,
            requestId: params.requestId,
            approved: params.approved,
            scope: params.scope,
            attemptId: params.attemptId,
            generation: params.generation,
          })
        }}
        onRevokeSessionGrants={() => {
          if (!activeSessionId) return
          void browserExecutionHost.revokeSessionGrants(activeSessionId)
        }}
        onAnswerAskUser={(params) => {
          if (!activeSessionId) return
          resolveAskUserLocally(activeSessionId, params.requestId)
          void browserExecutionHost.answerAskUser({
            sessionId: activeSessionId,
            requestId: params.requestId,
            selectedOptionIds: params.selectedOptionIds,
            freeText: params.freeText,
            attemptId: params.attemptId,
            generation: params.generation,
          })
        }}
        onDismissLesson={(id) => removeLessonProposal(id)}
      />
      <AgentLiveRunBar
        sessionId={activeSessionId}
        state={activeRun?.state}
        dispatchHeld={activeRun?.dispatchHeld}
        capabilityMode={capabilityMode}
        sendMode={sendMode}
        onSendModeChange={onSendModeChange}
        onStop={() => {
          if (!activeSessionId) return
          onPauseQueue?.()
          void browserExecutionHost.cancelAttempt(
            activeSessionId,
            activeRun?.attemptId,
            activeRun?.generation
          )
        }}
        onToggleDispatchHold={(held) => {
          if (!activeSessionId) return
          void browserExecutionHost.setDispatchHold(activeSessionId, held)
        }}
        contextEpochBannerReason={contextEpochBannerReason}
        onAdoptContextEpoch={() => clearContextEpochBanner()}
        onDiscardQueuedOnEpoch={() => {
          onClearQueue?.()
          clearContextEpochBanner()
        }}
      />
    </div>
  )
}

export default AgentZone3Dock
