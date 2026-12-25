/**
 * Zustand store for Horizon 3 Agent Workbench state (Zone 3 + Zone 4 + D3 Execution Host).
 *
 * Lives independently of `/chat` and `PlaygroundWorkbenchSlot` mount lifecycles so
 * active runs, pending approvals/ask-user cards, plan checklists, persistent PTY
 * scrollback, turn diffs, fleet trees, and lesson proposals survive tab switches
 * and route navigation.
 */

import { create } from "zustand"
import type {
  ACPExtendedUsage,
  ACPPendingAskUser,
  ACPPendingPermission,
  ACPPlanTaskItem,
  ACPSessionState,
} from "@/services/acp/types"
import type {
  AgentRunSnapshot,
  ExecutionHostCapabilityMode,
  ExecutionHostEventEnvelope,
  ExecutionHostPTYEvent,
  FleetChildSnapshot,
  LessonProposalSnapshot,
  ManagedTerminalSnapshot,
  TurnDiffSnapshot,
  WorktreeSummary,
} from "@/services/execution-host/execution-host-types"

const MAX_TERMINAL_CHUNKS_IN_STORE = 1000

export interface AgentWorkbenchState {
  capabilityMode: ExecutionHostCapabilityMode
  activeSessionId: string | null
  activeWorkspaceId: string | null
  activeScratchId: string | null
  activeScratchRootPath: string | null
  agentModeEnabled: boolean
  runsBySessionId: Record<string, AgentRunSnapshot>
  terminalsById: Record<string, ManagedTerminalSnapshot>
  turnDiffsByAttemptId: Record<string, TurnDiffSnapshot>
  fleetByParentSessionId: Record<string, FleetChildSnapshot[]>
  worktreesByWorkspaceId: Record<string, WorktreeSummary[]>
  lessonProposals: LessonProposalSnapshot[]
  /** D6 context epoch tracking for queued drafts across branch/edit/compaction */
  contextEpochRevision: number
  contextEpochBannerReason: string | null

  setCapabilityMode: (mode: ExecutionHostCapabilityMode) => void
  setAgentModeEnabled: (enabled: boolean) => void
  setActiveSessionId: (sessionId: string | null) => void
  setActiveWorkspaceBinding: (params: {
    workspaceId?: string | null
    scratchId?: string | null
    scratchRootPath?: string | null
  }) => void
  upsertRun: (
    sessionId: string,
    patch: Partial<Omit<AgentRunSnapshot, "sessionId">>
  ) => void
  ingestExecutionHostEvent: (envelope: ExecutionHostEventEnvelope) => void
  resolvePermissionLocally: (sessionId: string, requestId: string) => void
  resolveAskUserLocally: (sessionId: string, requestId: string) => void
  upsertTerminal: (terminal: Partial<ManagedTerminalSnapshot> & { terminalId: string; workspaceId: string }) => void
  ingestTerminalEvent: (event: ExecutionHostPTYEvent) => void
  removeTerminal: (terminalId: string) => void
  setTurnDiff: (diff: TurnDiffSnapshot) => void
  setFleetChildren: (parentSessionId: string, children: FleetChildSnapshot[]) => void
  setWorktrees: (workspaceId: string, worktrees: WorktreeSummary[]) => void
  setLessonProposals: (proposals: LessonProposalSnapshot[]) => void
  removeLessonProposal: (proposalId: string) => void
  bumpContextEpoch: (reason: string) => void
  clearContextEpochBanner: () => void
  reset: () => void
}

const createDefaultRun = (sessionId: string): AgentRunSnapshot => ({
  sessionId,
  conversationId: null,
  workspaceId: null,
  title: `Agent ${sessionId.slice(0, 8)}`,
  state: "connected",
  attemptId: null,
  generation: 0,
  dispatchHeld: false,
  dispatchHoldReason: null,
  planTasks: [],
  pendingPermissions: [],
  pendingAskUsers: [],
  usage: null,
  lastSequence: 0,
  updatedAt: Date.now(),
  errorMessage: null,
  isFleetChild: false,
  parentSessionId: null,
})

const initialState = {
  capabilityMode: "tab_fallback" as ExecutionHostCapabilityMode,
  activeSessionId: null as string | null,
  activeWorkspaceId: null as string | null,
  activeScratchId: null as string | null,
  activeScratchRootPath: null as string | null,
  agentModeEnabled: false,
  runsBySessionId: {} as Record<string, AgentRunSnapshot>,
  terminalsById: {} as Record<string, ManagedTerminalSnapshot>,
  turnDiffsByAttemptId: {} as Record<string, TurnDiffSnapshot>,
  fleetByParentSessionId: {} as Record<string, FleetChildSnapshot[]>,
  worktreesByWorkspaceId: {} as Record<string, WorktreeSummary[]>,
  lessonProposals: [] as LessonProposalSnapshot[],
  contextEpochRevision: 0,
  contextEpochBannerReason: null as string | null,
}

export const useAgentWorkbenchStore = create<AgentWorkbenchState>((set) => ({
  ...initialState,

  setCapabilityMode: (capabilityMode) => set({ capabilityMode }),

  setAgentModeEnabled: (agentModeEnabled) => set({ agentModeEnabled }),

  setActiveSessionId: (activeSessionId) => set({ activeSessionId }),

  setActiveWorkspaceBinding: ({ workspaceId, scratchId, scratchRootPath }) =>
    set((state) => ({
      activeWorkspaceId: workspaceId !== undefined ? workspaceId : state.activeWorkspaceId,
      activeScratchId: scratchId !== undefined ? scratchId : state.activeScratchId,
      activeScratchRootPath:
        scratchRootPath !== undefined ? scratchRootPath : state.activeScratchRootPath,
    })),

  upsertRun: (sessionId, patch) =>
    set((state) => {
      const existing = state.runsBySessionId[sessionId] || createDefaultRun(sessionId)
      return {
        runsBySessionId: {
          ...state.runsBySessionId,
          [sessionId]: {
            ...existing,
            ...patch,
            sessionId,
            updatedAt: patch.updatedAt ?? Date.now(),
          },
        },
      }
    }),

  ingestExecutionHostEvent: (envelope) =>
    set((state) => {
      const { sessionId, payload, sequence, timestamp } = envelope
      const existing = state.runsBySessionId[sessionId] || createDefaultRun(sessionId)
      const next: AgentRunSnapshot = {
        ...existing,
        lastSequence: Math.max(existing.lastSequence, sequence),
        updatedAt: timestamp || Date.now(),
      }

      if (payload.type === "connected") {
        next.state = payload.active_attempt ? "running" : "connected"
        if (payload.active_attempt) {
          next.attemptId = payload.active_attempt.attempt_id
          next.generation = payload.active_attempt.generation
        }
        if (Array.isArray(payload.pending_permissions)) {
          next.pendingPermissions = payload.pending_permissions.map((p) => ({
            ...p,
            requestedAt: new Date(),
          }))
          if (next.pendingPermissions.length > 0) {
            next.state = "waiting_permission"
          }
        }
        if (Array.isArray(payload.pending_ask_user)) {
          next.pendingAskUsers = payload.pending_ask_user.map((a) => ({
            ...a,
            requestedAt: new Date(),
          }))
          if (next.pendingAskUsers.length > 0 && next.pendingPermissions.length === 0) {
            next.state = "waiting_ask_user"
          }
        }
        if (payload.plan && Array.isArray(payload.plan.tasks)) {
          next.planTasks = payload.plan.tasks as ACPPlanTaskItem[]
        }
        if (payload.dispatch_hold) {
          next.dispatchHeld = Boolean(payload.dispatch_hold.held)
          next.dispatchHoldReason = payload.dispatch_hold.reason ?? null
        }
      } else if (payload.type === "permission_request") {
        const perm: ACPPendingPermission = {
          ...payload,
          requestedAt: new Date(),
        }
        const filtered = next.pendingPermissions.filter((p) => p.request_id !== perm.request_id)
        next.pendingPermissions = [...filtered, perm]
        next.state = "waiting_permission"
      } else if (payload.type === "ask_user_request") {
        const ask: ACPPendingAskUser = {
          ...payload,
          requestedAt: new Date(),
        }
        const filtered = next.pendingAskUsers.filter((a) => a.request_id !== ask.request_id)
        next.pendingAskUsers = [...filtered, ask]
        if (next.pendingPermissions.length === 0) {
          next.state = "waiting_ask_user"
        }
      } else if (payload.type === "plan_update") {
        // Strictly distinct from thought_chunk (A05)
        next.planTasks = Array.isArray(payload.tasks) ? [...payload.tasks] : []
      } else if (payload.type === "dispatch_hold_changed") {
        next.dispatchHeld = Boolean(payload.held)
        next.dispatchHoldReason = payload.reason ?? null
        if (next.dispatchHeld && next.state === "connected") {
          next.state = "held"
        } else if (!next.dispatchHeld && next.state === "held") {
          next.state = "connected"
        }
      } else if (payload.type === "usage_update") {
        next.usage = payload.usage as ACPExtendedUsage
      } else if (payload.type === "update") {
        if (payload.prompt_active === true && next.pendingPermissions.length === 0 && next.pendingAskUsers.length === 0) {
          next.state = "running"
        }
        if (payload.attempt_id) next.attemptId = payload.attempt_id
        if (typeof payload.generation === "number") next.generation = payload.generation
      } else if (payload.type === "prompt_complete" || payload.type === "prompt_settled") {
        next.state = next.dispatchHeld ? "held" : "connected"
        next.pendingPermissions = []
        next.pendingAskUsers = []
      } else if (payload.type === "error") {
        next.state = "error"
        next.errorMessage = payload.message || payload.code
      }

      return {
        runsBySessionId: {
          ...state.runsBySessionId,
          [sessionId]: next,
        },
      }
    }),

  resolvePermissionLocally: (sessionId, requestId) =>
    set((state) => {
      const existing = state.runsBySessionId[sessionId]
      if (!existing) return state
      const remaining = existing.pendingPermissions.filter((p) => p.request_id !== requestId)
      const nextState: ACPSessionState =
        remaining.length > 0
          ? "waiting_permission"
          : existing.pendingAskUsers.length > 0
            ? "waiting_ask_user"
            : "running"
      return {
        runsBySessionId: {
          ...state.runsBySessionId,
          [sessionId]: {
            ...existing,
            pendingPermissions: remaining,
            state: nextState,
            updatedAt: Date.now(),
          },
        },
      }
    }),

  resolveAskUserLocally: (sessionId, requestId) =>
    set((state) => {
      const existing = state.runsBySessionId[sessionId]
      if (!existing) return state
      const remaining = existing.pendingAskUsers.filter((a) => a.request_id !== requestId)
      const nextState: ACPSessionState =
        existing.pendingPermissions.length > 0
          ? "waiting_permission"
          : remaining.length > 0
            ? "waiting_ask_user"
            : "running"
      return {
        runsBySessionId: {
          ...state.runsBySessionId,
          [sessionId]: {
            ...existing,
            pendingAskUsers: remaining,
            state: nextState,
            updatedAt: Date.now(),
          },
        },
      }
    }),

  upsertTerminal: (terminal) =>
    set((state) => {
      const existing = state.terminalsById[terminal.terminalId] || {
        terminalId: terminal.terminalId,
        workspaceId: terminal.workspaceId,
        cwd: "",
        authorityLane: "user_cli" as const,
        cols: 120,
        rows: 32,
        running: true,
        exitCode: null,
        lastSeq: 0,
        scrollback: [],
      }
      return {
        terminalsById: {
          ...state.terminalsById,
          [terminal.terminalId]: {
            ...existing,
            ...terminal,
          },
        },
      }
    }),

  ingestTerminalEvent: (event) =>
    set((state) => {
      const existing = state.terminalsById[event.terminalId] || {
        terminalId: event.terminalId,
        workspaceId: event.workspaceId,
        cwd: "",
        authorityLane: event.authorityLane || ("user_cli" as const),
        cols: event.cols ?? 120,
        rows: event.rows ?? 32,
        running: true,
        exitCode: null,
        lastSeq: 0,
        scrollback: [],
      }
      const next: ManagedTerminalSnapshot = { ...existing }
      if (event.type === "output" && typeof event.data === "string") {
        const seq = event.seq ?? existing.lastSeq + 1
        if (!existing.scrollback.some((c) => c.seq === seq)) {
          const appended = [
            ...existing.scrollback,
            {
              terminalId: event.terminalId,
              workspaceId: event.workspaceId,
              seq,
              data: event.data,
              timestamp: Date.now(),
            },
          ]
          next.scrollback =
            appended.length > MAX_TERMINAL_CHUNKS_IN_STORE
              ? appended.slice(appended.length - MAX_TERMINAL_CHUNKS_IN_STORE)
              : appended
          next.lastSeq = Math.max(existing.lastSeq, seq)
        }
      } else if (event.type === "state") {
        if (typeof event.cols === "number") next.cols = event.cols
        if (typeof event.rows === "number") next.rows = event.rows
        if (typeof event.running === "boolean") next.running = event.running
        if (event.authorityLane) next.authorityLane = event.authorityLane
      } else if (event.type === "exited" || event.type === "closed") {
        next.running = false
        if (event.exitCode !== undefined) next.exitCode = event.exitCode
      } else if (event.type === "cleanup_warning") {
        next.running = false
        next.cleanupWarning = event.warning || "Terminal process cleanup was incomplete."
      }
      return {
        terminalsById: {
          ...state.terminalsById,
          [event.terminalId]: next,
        },
      }
    }),

  removeTerminal: (terminalId) =>
    set((state) => {
      const next = { ...state.terminalsById }
      delete next[terminalId]
      return { terminalsById: next }
    }),

  setTurnDiff: (diff) =>
    set((state) => ({
      turnDiffsByAttemptId: {
        ...state.turnDiffsByAttemptId,
        [diff.attempt_id]: diff,
      },
    })),

  setFleetChildren: (parentSessionId, children) =>
    set((state) => ({
      fleetByParentSessionId: {
        ...state.fleetByParentSessionId,
        [parentSessionId]: children,
      },
    })),

  setWorktrees: (workspaceId, worktrees) =>
    set((state) => ({
      worktreesByWorkspaceId: {
        ...state.worktreesByWorkspaceId,
        [workspaceId]: worktrees,
      },
    })),

  setLessonProposals: (lessonProposals) => set({ lessonProposals }),

  removeLessonProposal: (proposalId) =>
    set((state) => ({
      lessonProposals: state.lessonProposals.filter((p) => p.proposal_id !== proposalId),
    })),

  bumpContextEpoch: (reason) =>
    set((state) => ({
      contextEpochRevision: state.contextEpochRevision + 1,
      contextEpochBannerReason: reason,
    })),

  clearContextEpochBanner: () => set({ contextEpochBannerReason: null }),

  reset: () => set({ ...initialState }),
}))
