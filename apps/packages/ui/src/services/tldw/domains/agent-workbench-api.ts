/**
 * Typed REST client for Horizon 3 Agent Workbench APIs:
 *  - Private Scratch Workspaces (W02)
 *  - Workspace-confined file read & search (W03)
 *  - Per-turn diffs, anchored feedback & sha256-guarded Undo (W07)
 *  - Persistent reattachable PTY terminals (W05-W06)
 *  - Subagent Fleets, Supervisor Mailbox & Survivor Git Worktrees (A12-A14, W08)
 *  - Agent Lessons to Notes & Managed Skill/Instruction Promotion (X11-X12)
 */

import { fetchACPRequest, type ACPClientConfig } from "@/services/acp/client"
import type {
  FleetChildSnapshot,
  LessonProposalSnapshot,
  TurnDiffSnapshot,
  WorktreeSummary,
} from "@/services/execution-host/execution-host-types"

export class AgentWorkbenchApiError extends Error {
  status: number
  code?: string
  detail?: unknown

  constructor(message: string, status: number, code?: string, detail?: unknown) {
    super(message)
    this.name = "AgentWorkbenchApiError"
    this.status = status
    this.code = code
    this.detail = detail
  }
}

async function requestJson<T>(
  config: ACPClientConfig,
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const response = await fetchACPRequest(config, path, options)
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }))
    const detail = body && typeof body === "object" && "detail" in body ? body.detail : body
    const code =
      detail && typeof detail === "object" && "code" in detail
        ? String((detail as Record<string, unknown>).code)
        : undefined
    const message =
      detail && typeof detail === "object" && "message" in detail
        ? String((detail as Record<string, unknown>).message)
        : typeof detail === "string"
          ? detail
          : `HTTP ${response.status}`
    throw new AgentWorkbenchApiError(message, response.status, code, detail)
  }
  return response.json()
}

export class AgentWorkbenchApiClient {
  constructor(private config: ACPClientConfig) {}

  // Scratch Workspaces (W02)
  createScratchWorkspace(sessionKey: string, ttlHours = 72) {
    return requestJson<{
      scratch_id: string
      root_path: string
      session_key: string
      expires_at: string
      status: string
    }>(this.config, "/api/v1/workspaces/scratch", {
      method: "POST",
      body: JSON.stringify({ session_key: sessionKey, ttl_hours: ttlHours }),
    })
  }

  promoteScratchWorkspace(scratchId: string, workspaceName: string) {
    return requestJson<{
      scratch_id: string
      workspace_id: string
      root_id: string
      root_path: string
      status: string
    }>(
      this.config,
      `/api/v1/workspaces/scratch/${encodeURIComponent(scratchId)}/promote`,
      {
        method: "POST",
        body: JSON.stringify({ workspace_name: workspaceName }),
      }
    )
  }

  cleanupScratchWorkspace(scratchId: string) {
    return requestJson<{ scratch_id: string; deleted: boolean }>(
      this.config,
      `/api/v1/workspaces/scratch/${encodeURIComponent(scratchId)}`,
      { method: "DELETE" }
    )
  }

  // Confined Workspace Files (W03)
  readWorkspaceFile(workspaceId: string, filePath: string) {
    return requestJson<{
      workspace_id: string
      path: string
      content: string
      size_bytes: number
      sha256: string
      truncated: boolean
    }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/files/read?path=${encodeURIComponent(filePath)}`
    )
  }

  searchWorkspaceFiles(workspaceId: string, query: string) {
    return requestJson<{
      workspace_id: string
      query: string
      matches: Array<{ path: string; line: number; text: string }>
    }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/files/search?q=${encodeURIComponent(query)}`
    )
  }

  // Per-Turn Diffs, Anchored Feedback & Guarded Undo (W07)
  getTurnDiff(workspaceId: string, attemptId: string) {
    return requestJson<TurnDiffSnapshot>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/turns/${encodeURIComponent(attemptId)}/diff`
    )
  }

  addTurnDiffFeedback(
    workspaceId: string,
    attemptId: string,
    payload: { file_path: string; hunk_index?: number; line_number?: number; comment: string }
  ) {
    return requestJson<{ id: string }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/turns/${encodeURIComponent(attemptId)}/feedback`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  undoTurnDiff(
    workspaceId: string,
    attemptId: string,
    payload: {
      paths?: string[]
      expected_new_sha256_by_path?: Record<string, string | null>
    }
  ) {
    return requestJson<{ reverted_paths: string[]; attempt_id: string }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/turns/${encodeURIComponent(attemptId)}/undo`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  // Persistent PTY Terminals (W05-W06)
  listWorkspaceTerminals(workspaceId: string) {
    return requestJson<{
      workspace_id: string
      terminals: Array<{
        terminal_id: string
        workspace_id: string
        cwd: string
        authority_lane: "user_cli" | "agent_shell"
        cols: number
        rows: number
        running: boolean
        exit_code: number | null
        last_seq: number
      }>
    }>(this.config, `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/terminals`)
  }

  createWorkspaceTerminal(
    workspaceId: string,
    payload: { authority_lane?: "user_cli" | "agent_shell"; cols?: number; rows?: number } = {}
  ) {
    return requestJson<{
      terminal_id: string
      workspace_id: string
      cwd: string
      authority_lane: "user_cli" | "agent_shell"
      cols: number
      rows: number
      running: boolean
      exit_code: number | null
      last_seq: number
    }>(this.config, `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/terminals`, {
      method: "POST",
      body: JSON.stringify(payload),
    })
  }

  closeWorkspaceTerminal(workspaceId: string, terminalId: string) {
    return requestJson<{
      terminal_id: string
      closed: boolean
      cleanup_complete: boolean
      warning?: string | null
    }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/terminals/${encodeURIComponent(terminalId)}`,
      { method: "DELETE" }
    )
  }

  // Survivor Worktrees (W08)
  listWorkspaceWorktrees(workspaceId: string, parentSessionId?: string) {
    const query = parentSessionId
      ? `?parent_session_id=${encodeURIComponent(parentSessionId)}`
      : ""
    return requestJson<{ workspace_id: string; worktrees: WorktreeSummary[] }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/worktrees${query}`
    )
  }

  diffWorkspaceWorktree(workspaceId: string, worktreeId: string) {
    return requestJson<WorktreeSummary>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/worktrees/${encodeURIComponent(worktreeId)}/diff`
    )
  }

  applyWorkspaceWorktree(workspaceId: string, worktreeId: string, expectedBaseCommit?: string) {
    return requestJson<{ worktree_id: string; status: string; patch_bytes: number }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/worktrees/${encodeURIComponent(worktreeId)}/apply`,
      {
        method: "POST",
        body: JSON.stringify({ expected_base_commit: expectedBaseCommit ?? null }),
      }
    )
  }

  discardWorkspaceWorktree(workspaceId: string, worktreeId: string) {
    return requestJson<{ worktree_id: string; status: string }>(
      this.config,
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/worktrees/${encodeURIComponent(worktreeId)}/discard`,
      { method: "POST" }
    )
  }

  // Subagent Fleets & Supervisor Mailbox (A12-A14)
  listFleetChildren(parentSessionId: string) {
    return requestJson<{
      parent_session_id: string
      children: FleetChildSnapshot[]
      running_count: number
      total_used_tokens: number
    }>(
      this.config,
      `/api/v1/agent-orchestration/fleets/${encodeURIComponent(parentSessionId)}/children`
    )
  }

  spawnFleetChild(
    parentSessionId: string,
    payload: {
      label?: string
      workspace_id?: string
      use_worktree?: boolean
      budget_tokens?: number
    }
  ) {
    return requestJson<{ child: FleetChildSnapshot; worktree?: WorktreeSummary | null }>(
      this.config,
      `/api/v1/agent-orchestration/fleets/${encodeURIComponent(parentSessionId)}/children`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  cancelFleetChild(parentSessionId: string, childId: string, reason = "cancelled_by_user") {
    return requestJson<{ child: FleetChildSnapshot }>(
      this.config,
      `/api/v1/agent-orchestration/fleets/${encodeURIComponent(parentSessionId)}/children/${encodeURIComponent(childId)}/cancel`,
      {
        method: "POST",
        body: JSON.stringify({ reason }),
      }
    )
  }

  steerFleetChild(parentSessionId: string, childId: string, content: string) {
    return requestJson<Record<string, unknown>>(
      this.config,
      `/api/v1/agent-orchestration/fleets/${encodeURIComponent(parentSessionId)}/children/${encodeURIComponent(childId)}/steer`,
      {
        method: "POST",
        body: JSON.stringify({ content }),
      }
    )
  }

  followUpFleetChild(parentSessionId: string, childId: string, content: string) {
    return requestJson<Record<string, unknown>>(
      this.config,
      `/api/v1/agent-orchestration/fleets/${encodeURIComponent(parentSessionId)}/children/${encodeURIComponent(childId)}/follow-up`,
      {
        method: "POST",
        body: JSON.stringify({ content }),
      }
    )
  }

  // Agent Lessons & Skill Re-Trust (X11-X12)
  listLessonProposals(status?: string) {
    const query = status ? `?status=${encodeURIComponent(status)}` : ""
    return requestJson<{ proposals: LessonProposalSnapshot[] }>(
      this.config,
      `/api/v1/agent-lessons/proposals${query}`
    )
  }

  applyLessonProposal(
    proposalId: string,
    payload: { expected_payload_sha256: string; expected_note_version?: number | null },
    idempotencyKey?: string
  ) {
    return requestJson<{ proposal_id: string; note_id: string; status: string }>(
      this.config,
      `/api/v1/agent-lessons/proposals/${encodeURIComponent(proposalId)}/apply`,
      {
        method: "POST",
        headers: idempotencyKey ? { "Idempotency-Key": idempotencyKey } : undefined,
        body: JSON.stringify(payload),
      }
    )
  }

  promoteLessonProposal(
    proposalId: string,
    payload: {
      destination: "workspace_instructions" | "managed_skill"
      workspace_id?: string
      instruction_file?: string
      expected_root_id?: string
      expected_file_sha256?: string
      skill_name?: string
      expected_skill_version?: number
      approve_trust?: boolean
    }
  ) {
    return requestJson<Record<string, unknown>>(
      this.config,
      `/api/v1/agent-lessons/proposals/${encodeURIComponent(proposalId)}/promote`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    )
  }

  approveSkillTrust(skillName: string, expectedVersion: number, expectedContentSha256: string) {
    return requestJson<{ skill_name: string; version: number; trusted: boolean }>(
      this.config,
      `/api/v1/skills/${encodeURIComponent(skillName)}/trust`,
      {
        method: "POST",
        body: JSON.stringify({
          expected_version: expectedVersion,
          expected_content_sha256: expectedContentSha256,
        }),
      }
    )
  }
}
