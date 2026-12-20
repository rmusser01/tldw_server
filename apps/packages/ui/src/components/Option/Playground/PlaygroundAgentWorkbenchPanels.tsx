import React, { useEffect, useMemo } from "react"
import { useTranslation } from "react-i18next"
import { useAnnounce } from "@/components/a11y/LiveAnnouncer"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { buildACPClientConfig } from "@/services/acp/connection"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import {
  AgentWorkbenchApiClient,
} from "@/services/tldw/domains/agent-workbench-api"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"
import type { PlaygroundWorkbenchTab } from "./PlaygroundWorkbenchSlot"
import { WorkbenchChangesPanel } from "./WorkbenchChangesPanel"
import { WorkbenchTerminalPanel } from "./WorkbenchTerminalPanel"
import { WorkbenchFleetPanel } from "./WorkbenchFleetPanel"
import { PlaygroundWorkspaceBindingBar } from "./PlaygroundWorkspaceBindingBar"
import type {
  FleetChildSnapshot,
  WorktreeSummary,
} from "@/services/execution-host/execution-host-types"

const EMPTY_FLEET_CHILDREN: FleetChildSnapshot[] = []
const EMPTY_WORKTREES: WorktreeSummary[] = []

/**
 * Synchronizes `/chat` query parameters (`?mode=agent`, `?workspace=<id>`, `?session=<acpId>`)
 * and `tldw:open-workbench-tab` CustomEvents into `useAgentWorkbenchStore` and Zone 4 tabs.
 */
export function useAgentWorkbenchRouteSync(
  onOpenWorkbenchTab: (tab: PlaygroundWorkbenchTab) => void
) {
  useEffect(() => {
    if (typeof window === "undefined") return
    const syncFromUrl = () => {
      const params = new URLSearchParams(window.location.search)
      const mode = params.get("mode")
      const workspaceParam = params.get("workspace")
      const sessionParam = params.get("session")
      const store = useAgentWorkbenchStore.getState()

      if (mode === "agent") {
        store.setAgentModeEnabled(true)
        onOpenWorkbenchTab("inspect")
      }
      if (workspaceParam) {
        store.setAgentModeEnabled(true)
        store.setActiveWorkspaceBinding({ workspaceId: workspaceParam })
        onOpenWorkbenchTab("inspect")
      }
      if (sessionParam) {
        store.setAgentModeEnabled(true)
        store.setActiveSessionId(sessionParam)
        browserExecutionHost.attachSession(sessionParam)
      }
    }

    syncFromUrl()
    window.addEventListener("popstate", syncFromUrl)

    const handleOpenTab = (ev: Event) => {
      const detail = (ev as CustomEvent<{ tab?: PlaygroundWorkbenchTab }>).detail
      if (!detail?.tab) return
      const store = useAgentWorkbenchStore.getState()
      if (detail.tab === "changes" || detail.tab === "terminal" || detail.tab === "fleet") {
        store.setAgentModeEnabled(true)
      }
      onOpenWorkbenchTab(detail.tab)
    }
    window.addEventListener("tldw:open-workbench-tab", handleOpenTab)

    return () => {
      window.removeEventListener("popstate", syncFromUrl)
      window.removeEventListener("tldw:open-workbench-tab", handleOpenTab)
    }
  }, [onOpenWorkbenchTab])
}

export const ConnectedChangesPanel: React.FC = () => {
  const { config } = useCanonicalConnectionConfig()
  const turnDiffsByAttemptId = useAgentWorkbenchStore((s) => s.turnDiffsByAttemptId)
  const setTurnDiff = useAgentWorkbenchStore((s) => s.setTurnDiff)
  const api = useMemo(
    () => (config ? new AgentWorkbenchApiClient(buildACPClientConfig(config)) : null),
    [config]
  )
  const diffs = useMemo(() => Object.values(turnDiffsByAttemptId), [turnDiffsByAttemptId])

  const refresh = async (attemptId: string, revertedPaths?: string[]) => {
    const previous = turnDiffsByAttemptId[attemptId]
    const refreshed = await api?.getTurnDiff(previous.workspace_id, attemptId).catch(() => null)
    // A reset or a newer snapshot owns the panel now.
    if (useAgentWorkbenchStore.getState().turnDiffsByAttemptId[attemptId] !== previous) {
      return { refreshFailed: true }
    }
    if (refreshed) {
      setTurnDiff(refreshed)
    } else if (revertedPaths?.length) {
      // The write was accepted. Keep confirmed paths out of subsequent undo actions.
      const files = previous.files.map(file =>
        revertedPaths.includes(file.path) ? { ...file, reverted: true } : file
      )
      setTurnDiff({ ...previous, files, reverted: files.every(file => file.reverted) })
    }
    return { refreshFailed: !refreshed }
  }

  return (
    <WorkbenchChangesPanel
      turnDiffs={diffs}
      disconnected={!api}
      onAddFeedback={async (params) => {
        if (!api) return
        await api.addTurnDiffFeedback(params.workspaceId, params.attemptId, {
          file_path: params.filePath,
          hunk_index: params.hunkIndex,
          comment: params.comment,
        })
        return refresh(params.attemptId)
      }}
      onGuardedUndo={async (params) => {
        if (!api) return
        const result = await api.undoTurnDiff(params.workspaceId, params.attemptId, {
          paths: params.paths,
          expected_new_sha256_by_path: params.expectedNewSha256ByPath,
        })
        return refresh(params.attemptId, result.reverted_paths)
      }}
    />
  )
}

export const ConnectedTerminalPanel: React.FC = () => {
  const { config, loading } = useCanonicalConnectionConfig()
  const activeWorkspaceId = useAgentWorkbenchStore((s) => s.activeWorkspaceId)
  const activeScratchId = useAgentWorkbenchStore((s) => s.activeScratchId)
  const upsertTerminal = useAgentWorkbenchStore((s) => s.upsertTerminal)
  const api = useMemo(
    () => (config ? new AgentWorkbenchApiClient(buildACPClientConfig(config)) : null),
    [config]
  )
  const effectiveWorkspaceId = activeWorkspaceId || activeScratchId
  const [revision, retry] = React.useReducer((value: number) => value + 1, 0)
  const request = useMemo(() => ({ api, effectiveWorkspaceId, revision }), [api, effectiveWorkspaceId, revision])
  const [loaded, setLoaded] = React.useState<{ request: typeof request; error?: unknown } | null>(null)

  useEffect(() => {
    if (!api || !effectiveWorkspaceId) return
    let cancelled = false
    void api
      .listWorkspaceTerminals(effectiveWorkspaceId)
      .then((res) => {
        if (cancelled) return
        if (!Array.isArray(res?.terminals)) throw new Error("Invalid terminal list")
        for (const item of res.terminals) {
          const existing = useAgentWorkbenchStore.getState().terminalsById[item.terminal_id]
          upsertTerminal({
            terminalId: item.terminal_id,
            workspaceId: item.workspace_id,
            cwd: item.cwd,
            authorityLane: item.authority_lane,
            cols: item.cols,
            rows: item.rows,
            running: item.running,
            exitCode: item.exit_code,
            lastSeq: existing ? Math.max(existing.lastSeq, item.last_seq) : item.last_seq,
            scrollback: existing?.scrollback ?? [],
          })
        }
        setLoaded({ request })
      })
      .catch((error: unknown) => {
        if (!cancelled) setLoaded({ request, error })
      })
    return () => {
      cancelled = true
    }
  }, [api, effectiveWorkspaceId, request, upsertTerminal])

  return (
    <WorkbenchTerminalPanel
      key={effectiveWorkspaceId}
      workspaceId={effectiveWorkspaceId}
      disconnected={!api && !loading}
      listing={Boolean(effectiveWorkspaceId && (api ? loaded?.request !== request : loading))}
      listFailure={loaded?.request === request && "error" in loaded ? { error: loaded.error, retry } : undefined}
      onCreateTerminal={async (wsId) => {
        if (!api) return null
        const created = await api.createWorkspaceTerminal(wsId, { authority_lane: "user_cli" })
        const snap = {
          terminalId: created.terminal_id,
          workspaceId: created.workspace_id,
          cwd: created.cwd,
          authorityLane: created.authority_lane,
          cols: created.cols,
          rows: created.rows,
          running: created.running,
          exitCode: created.exit_code,
          lastSeq: created.last_seq,
          scrollback: [],
        }
        upsertTerminal(snap)
        return snap
      }}
      onCloseTerminal={async (wsId, terminalId) => {
        if (!api) return
        return api.closeWorkspaceTerminal(wsId, terminalId)
      }}
    />
  )
}

export const ConnectedFleetPanel: React.FC = () => {
  const { config } = useCanonicalConnectionConfig()
  const activeSessionId = useAgentWorkbenchStore((s) => s.activeSessionId)
  const activeWorkspaceId = useAgentWorkbenchStore((s) => s.activeWorkspaceId)
  const activeRun = useAgentWorkbenchStore((s) =>
    s.activeSessionId ? s.runsBySessionId[s.activeSessionId] : undefined
  )
  const childrenRuns = useAgentWorkbenchStore((s) =>
    s.activeSessionId
      ? s.fleetByParentSessionId[s.activeSessionId] ?? EMPTY_FLEET_CHILDREN
      : EMPTY_FLEET_CHILDREN
  )
  const worktrees = useAgentWorkbenchStore((s) =>
    s.activeWorkspaceId
      ? s.worktreesByWorkspaceId[s.activeWorkspaceId] ?? EMPTY_WORKTREES
      : EMPTY_WORKTREES
  )
  const setFleetChildren = useAgentWorkbenchStore((s) => s.setFleetChildren)
  const setWorktrees = useAgentWorkbenchStore((s) => s.setWorktrees)
  const api = useMemo(
    () => (config ? new AgentWorkbenchApiClient(buildACPClientConfig(config)) : null),
    [config]
  )

  const updateWorktree = (id: string, changes: Partial<WorktreeSummary>) => {
    if (!activeWorkspaceId) return
    const latest = useAgentWorkbenchStore.getState().worktreesByWorkspaceId[activeWorkspaceId]
    const original = worktrees.find(w => w.worktree_id === id)
    if (!original || !latest?.includes(original)) return
    setWorktrees(activeWorkspaceId, latest.map(w => w === original ? { ...w, ...changes } : w))
  }

  const refreshWorktrees = async (result: { worktree_id: string; status: string }) => {
    if (!api || !activeWorkspaceId) return
    const refreshed = await api.listWorkspaceWorktrees(activeWorkspaceId).catch(() => null)
    if (refreshed && useAgentWorkbenchStore.getState().worktreesByWorkspaceId[activeWorkspaceId] === worktrees) {
      setWorktrees(activeWorkspaceId, refreshed.worktrees)
    } else {
      updateWorktree(result.worktree_id, { status: result.status })
    }
    return { refreshFailed: !refreshed }
  }

  return (
    <WorkbenchFleetPanel
      key={JSON.stringify([activeSessionId, activeWorkspaceId])}
      disconnected={!api}
      parentSessionId={activeSessionId}
      childrenRuns={childrenRuns}
      worktrees={worktrees}
      usage={activeRun?.usage}
      onCancelChild={async (childId) => {
        if (!api || !activeSessionId) return
        const { child } = await api.cancelFleetChild(activeSessionId, childId)
        const refreshed = await api.listFleetChildren(activeSessionId).catch(() => null)
        const latest = useAgentWorkbenchStore.getState().fleetByParentSessionId[activeSessionId]
        if (refreshed && latest === childrenRuns) {
          setFleetChildren(activeSessionId, refreshed.children)
        } else if (latest) {
          const original = childrenRuns.find(run => run.child_id === childId)
          setFleetChildren(activeSessionId, latest.map(run => run === original ? child : run))
        }
        return { refreshFailed: !refreshed }
      }}
      onSteerChild={async (childId, content) => {
        if (!api || !activeSessionId) return
        await api.steerFleetChild(activeSessionId, childId, content)
      }}
      onFollowUpChild={async (childId, content) => {
        if (!api || !activeSessionId) return
        await api.followUpFleetChild(activeSessionId, childId, content)
      }}
      onPreviewWorktreeDiff={async (worktreeId) => {
        if (!api || !activeWorkspaceId) return
        const diffed = await api.diffWorkspaceWorktree(activeWorkspaceId, worktreeId)
        updateWorktree(worktreeId, diffed)
      }}
      onApplyWorktree={async (worktreeId, baseCommit) => {
        if (!api || !activeWorkspaceId) return
        return refreshWorktrees(await api.applyWorkspaceWorktree(activeWorkspaceId, worktreeId, baseCommit))
      }}
      onDiscardWorktree={async (worktreeId) => {
        if (!api || !activeWorkspaceId) return
        return refreshWorktrees(await api.discardWorkspaceWorktree(activeWorkspaceId, worktreeId))
      }}
    />
  )
}

export const ConnectedWorkspaceBindingBar: React.FC<{ sessionKey: string }> = ({
  sessionKey,
}) => {
  const { config, loading } = useCanonicalConnectionConfig()
  const activeWorkspaceId = useAgentWorkbenchStore((s) => s.activeWorkspaceId)
  const activeScratchId = useAgentWorkbenchStore((s) => s.activeScratchId)
  const setActiveWorkspaceBinding = useAgentWorkbenchStore((s) => s.setActiveWorkspaceBinding)
  const setAgentModeEnabled = useAgentWorkbenchStore((s) => s.setAgentModeEnabled)
  const api = useMemo(
    () => (config ? new AgentWorkbenchApiClient(buildACPClientConfig(config)) : null),
    [config]
  )

  const { t } = useTranslation(["playground", "common"])
  const announce = useAnnounce()
  const [pending, setPending] = React.useState(false)
  const [error, setError] = React.useState("")
  const request = React.useRef<symbol | null>(null)

  useEffect(() => {
    setPending(false)
    setError("")
    return () => {
      request.current = null
    }
  }, [sessionKey, api, activeWorkspaceId, activeScratchId])

  const submitScratch = async (name?: string) => {
    if (!api || loading || request.current) return
    const submission = Symbol()
    request.current = submission
    setPending(true)
    setError("")
    try {
      if (activeScratchId && name) {
        const promoted = await api.promoteScratchWorkspace(activeScratchId, name)
        if (request.current !== submission) return
        if (!promoted.workspace_id || promoted.scratch_id !== activeScratchId || promoted.status !== "promoted") {
          throw new Error("Invalid scratch promotion")
        }
        setActiveWorkspaceBinding({ workspaceId: promoted.workspace_id, scratchId: null, scratchRootPath: null })
        announce(t("playground:scratchWorkspace.promoted", "Workspace promoted and selected."))
      } else {
        const created = await api.createScratchWorkspace(sessionKey)
        if (request.current !== submission) return
        if (!created.scratch_id || !created.root_path || created.status !== "active") {
          throw new Error("Invalid scratch workspace")
        }
        setActiveWorkspaceBinding({ workspaceId: null, scratchId: created.scratch_id, scratchRootPath: created.root_path })
        setAgentModeEnabled(true)
        announce(t("playground:scratchWorkspace.created", "Private scratch workspace ready."))
      }
    } catch (cause) {
      if (request.current !== submission) return
      const summary = activeScratchId
        ? t("playground:scratchWorkspace.promoteFailed", "Could not confirm workspace promotion.")
        : t("playground:scratchWorkspace.createFailed", "Could not confirm scratch workspace creation.")
      setError(formatServerRequestErrorToast(cause, summary, t, "reviewWorkspaces", { connectionRecovery: "reviewWorkspaces" }))
    } finally {
      if (request.current === submission) {
        request.current = null
        setPending(false)
      }
    }
  }

  return (
    <PlaygroundWorkspaceBindingBar
      key={sessionKey}
      scratchError={error}
      scratchPending={pending}
      scratchUnavailable={loading
        ? t("playground:scratchWorkspace.loading", "Checking the server connection.")
        : !api ? t("playground:scratchWorkspace.offline", "Connect to the server to create or promote a private scratch workspace.") : undefined}
      workspaces={
        activeWorkspaceId
          ? [{ id: activeWorkspaceId, name: activeWorkspaceId, rootReady: true }]
          : []
      }
      activeWorkspaceId={activeWorkspaceId}
      activeScratchId={activeScratchId}
      onSelectWorkspace={(wsId) => {
        setActiveWorkspaceBinding({ workspaceId: wsId })
        if (wsId) setAgentModeEnabled(true)
      }}
      onStartScratch={() => void submitScratch()}
      onPromoteScratch={(name) => void submitScratch(name)}
    />
  )
}
