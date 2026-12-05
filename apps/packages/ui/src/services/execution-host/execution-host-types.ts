/**
 * Browser Execution Host (D3) protocol & snapshot types.
 *
 * Ensures active ACP runs and persistent PTY terminal streams survive
 * `/chat` view unmounts, route navigation, and Zone 4 tab switches.
 */

import type {
  ACPApprovalScope,
  ACPExtendedUsage,
  ACPPendingAskUser,
  ACPPendingPermission,
  ACPPlanTaskItem,
  ACPSessionState,
  ACPWSServerMessage,
} from "@/services/acp/types"

export type ExecutionHostCapabilityMode = "shared_worker" | "tab_fallback"

export interface ExecutionHostEventEnvelope {
  sessionId: string
  attemptId?: string | null
  hostGeneration: number
  sequence: number
  timestamp: number
  payload: ACPWSServerMessage
}

export interface ExecutionHostPTYChunk {
  terminalId: string
  workspaceId: string
  seq: number
  data: string
  timestamp: number
}

export interface ExecutionHostPTYEvent {
  type: "output" | "state" | "exited" | "closed" | "cleanup_warning" | "error"
  terminalId: string
  workspaceId: string
  hostGeneration: number
  seq?: number
  data?: string
  exitCode?: number | null
  cols?: number
  rows?: number
  running?: boolean
  authorityLane?: "user_cli" | "agent_shell"
  warning?: string | null
  code?: string
}

export interface AgentRunSnapshot {
  sessionId: string
  conversationId?: string | null
  workspaceId?: string | null
  title: string
  state: ACPSessionState
  attemptId: string | null
  generation: number
  dispatchHeld: boolean
  dispatchHoldReason?: string | null
  planTasks: ACPPlanTaskItem[]
  pendingPermissions: ACPPendingPermission[]
  pendingAskUsers: ACPPendingAskUser[]
  usage: ACPExtendedUsage | null
  lastSequence: number
  updatedAt: number
  errorMessage?: string | null
  isFleetChild?: boolean
  parentSessionId?: string | null
}

export interface ManagedTerminalSnapshot {
  terminalId: string
  workspaceId: string
  cwd: string
  authorityLane: "user_cli" | "agent_shell"
  cols: number
  rows: number
  running: boolean
  exitCode: number | null
  lastSeq: number
  scrollback: ExecutionHostPTYChunk[]
  cleanupWarning?: string | null
}

export interface TurnDiffFileSnapshot {
  path: string
  old_sha256: string | null
  new_sha256: string | null
  patch: string
  hunks: Array<{
    index: number
    old_start: number
    old_count: number
    new_start: number
    new_count: number
  }>
  reverted: boolean
}

export interface TurnDiffFeedbackEntry {
  id: string
  file_path: string
  hunk_index: number
  line_number?: number | null
  comment: string
  status: string
  created_at: string
}

export interface TurnDiffSnapshot {
  id: string
  workspace_id: string
  attempt_id: string
  root_path: string
  reverted: boolean
  created_at: string
  files: TurnDiffFileSnapshot[]
  feedback: TurnDiffFeedbackEntry[]
}

export interface FleetChildSnapshot {
  child_id: string
  parent_session_id: string
  child_session_id: string
  label: string
  status: "running" | "completed" | "failed" | "cancelled" | string
  consent_scope: string
  worktree_id?: string | null
  parent_child_id?: string | null
  budget_tokens?: number | null
  used_tokens: number
  result_summary: string
  created_at: string
  completed_at?: string | null
}

export interface WorktreeSummary {
  worktree_id: string
  workspace_id: string
  parent_session_id: string
  child_session_id: string
  branch_name: string
  worktree_path: string
  base_commit: string
  status: "active" | "applied" | "discarded" | "failed_setup" | string
  error?: string | null
  patch?: string
  status_lines?: string[]
  has_changes?: boolean
}

export interface LessonProposalSnapshot {
  proposal_id: string
  actor_role: "supervisor" | "subagent" | "user" | string
  source_session_id?: string | null
  source_attempt_id?: string | null
  target_note_id?: string | null
  expected_note_version?: number | null
  title: string
  markdown: string
  payload_sha256: string
  status: "pending_review" | "applied" | "promoted" | string
  committed_note_id?: string | null
  created_at: string
}

export interface ExecutionHostApproveCommand {
  sessionId: string
  requestId: string
  approved: boolean
  scope?: ACPApprovalScope
  batchApproveTier?: string
  attemptId?: string | null
  generation?: number
}

export interface ExecutionHostAskUserCommand {
  sessionId: string
  requestId: string
  selectedOptionIds?: string[]
  freeText?: string | null
  attemptId?: string | null
  generation?: number
}

export type SharedWorkerInboundMessage =
  | { type: "lease_acquire"; requestedGeneration?: number }
  | { type: "session_event"; envelope: ExecutionHostEventEnvelope }
  | { type: "pty_event"; event: ExecutionHostPTYEvent }
  | { type: "replay_session"; sessionId: string; afterSequence: number }

export type SharedWorkerOutboundMessage =
  | { type: "lease_granted"; hostGeneration: number; isOwner?: boolean }
  | { type: "lease_revoked"; hostGeneration: number }
  | { type: "session_event"; envelope: ExecutionHostEventEnvelope }
  | { type: "pty_event"; event: ExecutionHostPTYEvent }
