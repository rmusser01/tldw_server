import React from "react"
import { Plus, RefreshCw, Search } from "lucide-react"
import { useNavigate } from "react-router-dom"
import { Button } from "@/components/Common/Button"
import { Alert } from "@/components/ui/primitives"
import { useTldwApiClient } from "@/hooks/useTldwApiClient"
import { buildResearchWorkspacePath, buildResearchWorkspaceReturnPath } from "@/routes/route-paths"
import {
  createOwnedWorkspaceDirectoryContext,
  createOwnedWorkspaceLifecycleContext
} from "@/services/owned-workspace-opening"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
  MANUAL_SESSION_KEY,
  REFRESH_ROTATION_KEY
} from "@/services/tldw/single-user-credential"
import type { OwnedWorkspaceScope } from "@/store/owned-workspace-state"
import type {
  WorkspaceApiResponse,
  WorkspacePatchRequest,
  WorkspaceProfile
} from "@/services/tldw/domains/workspace-api"
import { WorkspaceCreateDialog } from "./WorkspaceCreateDialog"
import { WorkspaceList } from "./WorkspaceList"
import { WorkspaceMetadataDialog } from "./WorkspaceMetadataDialog"
import { WorkspaceProjectRootPanel } from "./WorkspaceProjectRootPanel"
import { WorkspaceReconciliationPanel } from "./WorkspaceReconciliationPanel"
import { useWorkspaceDirectoryDetails } from "./useWorkspaceDirectoryDetails"
import {
  normalizeWorkspaceManagerItem,
  type WorkspaceManagerItem
} from "./workspace-manager-models"

type ProfileFilter = "all" | WorkspaceProfile
type AttentionFilter = "all" | "needs_attention"
type CreateDialog = { id: string; profile: WorkspaceProfile }
type MetadataEditor = { item: WorkspaceManagerItem; descriptionDraft?: string }
type Directory = { scope: OwnedWorkspaceScope; request: AbortController; getContext: Awaited<ReturnType<typeof createOwnedWorkspaceDirectoryContext>>["getContext"] }
const sameScope = (left: OwnedWorkspaceScope, right: OwnedWorkspaceScope) =>
  left.serverBase === right.serverBase &&
  left.principalId === right.principalId &&
  left.organizationId === right.organizationId
const LIFECYCLE_REVIEW_MESSAGE =
  "Workspace change could not be confirmed. Refresh and review before trying again."

const isAccountError = (error: unknown): boolean => {
  if (!error || typeof error !== "object") return false
  return (
    ("status" in error && [401, 403, 412].includes(Number(error.status))) ||
    ("reason" in error && error.reason === "denied")
  )
}

const createWorkspaceId = (): string => {
  const cryptoApi = globalThis.crypto
  const randomUUID = cryptoApi?.randomUUID
  if (typeof randomUUID === "function") return randomUUID.call(cryptoApi)
  if (typeof cryptoApi?.getRandomValues === "function") {
    const values = new Uint32Array(2)
    cryptoApi.getRandomValues(values)
    return `workspace-${values[0].toString(36)}-${values[1].toString(36)}`
  }
  const perfTime =
    typeof globalThis.performance?.now === "function"
      ? globalThis.performance.now()
      : 0
  return `workspace-${Date.now().toString(36)}-${perfTime.toString(36)}-${Math.random()
    .toString(36)
    .slice(2)}`
}

const errorText = (error: unknown): string =>
  error instanceof Error ? error.message : "Unknown Workspace error"

export const WorkspacesManagerPage = () => {
  const api = useTldwApiClient()
  const navigate = useNavigate()
  const [workspaces, setWorkspaces] = React.useState<WorkspaceApiResponse[]>([])
  const [loading, setLoading] = React.useState(true)
  const [error, setError] = React.useState<string | null>(null)
  const [searchQuery, setSearchQuery] = React.useState("")
  const [profileFilter, setProfileFilter] = React.useState<ProfileFilter>("all")
  const [attentionFilter, setAttentionFilter] =
    React.useState<AttentionFilter>("all")
  const [showArchived, setShowArchived] = React.useState(false)
  const [creating, setCreating] = React.useState<CreateDialog | null>(null)
  const [editing, setEditing] = React.useState<MetadataEditor | null>(null)
  const [selectedItemId, setSelectedItemId] = React.useState<string | null>(null)
  const [mutationError, setMutationError] = React.useState<string | null>(null)
  const [mutating, setMutating] = React.useState(false)

  const [directory, setDirectory] = React.useState<Directory | null>(null)
  const viewScope = React.useRef<OwnedWorkspaceScope | null>(null)
  const requestRef = React.useRef<AbortController | null>(null)
  const mutationPending = React.useRef(false)
  const lifecyclePending = React.useRef<{
    scope: OwnedWorkspaceScope
    controller: AbortController
  } | null>(null)
  const reviewRequired = React.useRef<OwnedWorkspaceScope | null>(null)
  const [needsReview, setNeedsReview] = React.useState(false)

  const stopRequests = React.useCallback(() => {
    if (lifecyclePending.current) {
      reviewRequired.current = lifecyclePending.current.scope
      lifecyclePending.current.controller.abort()
    }
    lifecyclePending.current = null
    requestRef.current?.abort()
    requestRef.current = null
    mutationPending.current = false
  }, [])

  const discardDirectory = React.useCallback(() => {
    lifecyclePending.current?.controller.abort()
    lifecyclePending.current = null
    mutationPending.current = false
    viewScope.current = null
    setDirectory(null)
    setWorkspaces([])
    setSelectedItemId(null)
    setCreating(null)
    setEditing(null)
    setMutationError(null)
    setMutating(false)
    setNeedsReview(false)
  }, [])

  const clearDirectory = React.useCallback(() => {
    stopRequests()
    discardDirectory()
  }, [discardDirectory, stopRequests])

  const suspendDirectory = React.useCallback(() => {
    stopRequests()
    setLoading(true)
    setMutating(false)
  }, [stopRequests])

  const loadWorkspaces = React.useCallback(
    async (explicitReview = true) => {
      // Manual refresh retires reads, but a verified archive can still settle.
      if (explicitReview && lifecyclePending.current) requestRef.current?.abort()
      else suspendDirectory()
      const request = new AbortController()
      requestRef.current = request
      const current = () =>
        requestRef.current === request && !request.signal.aborted
      setLoading(true)
      setError(null)
      try {
        const context = await createOwnedWorkspaceDirectoryContext(
          request.signal
        )
        if (!current()) return
        if (viewScope.current && !sameScope(viewScope.current, context.scope))
          discardDirectory()
        const response = await context.list()
        if (!current()) return
        const workspaces = Array.isArray(response.items) ? response.items : []
        setWorkspaces(workspaces)
        viewScope.current = context.scope
        setDirectory({ scope: context.scope, request, getContext: context.getContext })
        const previousFailure = reviewRequired.current
        const stillNeedsReview =
          !explicitReview &&
          previousFailure != null &&
          sameScope(previousFailure, context.scope)
        if (!stillNeedsReview) reviewRequired.current = null
        setNeedsReview(stillNeedsReview)
        setMutationError(stillNeedsReview ? LIFECYCLE_REVIEW_MESSAGE : null)
        setSelectedItemId((current) =>
          current && workspaces.some((item) => item.id === current)
            ? current
            : (workspaces[0]?.id ?? null)
        )
      } catch (caught) {
        if (!current()) return
        if (isAccountError(caught)) discardDirectory()
        setError(errorText(caught))
        request.abort()
      } finally {
        if (requestRef.current === request) setLoading(false)
      }
    },
    [discardDirectory, suspendDirectory]
  )

  React.useEffect(() => {
    const start = () => void loadWorkspaces(false)
    const suspend = suspendDirectory
    const unsubscribe = watchChatAccountChanges((changed, _config, event) => {
      if (!changed && !event) return
      if ((event as CustomEvent<{ kind?: string }> | undefined)?.detail?.kind === "logout") {
        clearDirectory()
        setError("Workspace access ended.")
        setLoading(false)
      } else start()
    })
    const visibility = () => {
      if (document.visibilityState === "hidden") suspend()
      else start()
    }
    const storage = (event: StorageEvent) => {
      if (event.key === MANUAL_SESSION_KEY || event.key === REFRESH_ROTATION_KEY) start()
    }
    window.addEventListener("focus", start)
    window.addEventListener("pageshow", start)
    window.addEventListener("pagehide", suspend)
    window.addEventListener("storage", storage)
    document.addEventListener("visibilitychange", visibility)
    start()
    return () => {
      stopRequests()
      unsubscribe()
      window.removeEventListener("focus", start)
      window.removeEventListener("pageshow", start)
      window.removeEventListener("pagehide", suspend)
      window.removeEventListener("storage", storage)
      document.removeEventListener("visibilitychange", visibility)
    }
  }, [clearDirectory, loadWorkspaces, stopRequests, suspendDirectory])

  // Each render's callbacks retain their directory ticket, including child callbacks.
  const isCurrentDirectory = () =>
    directory != null &&
    requestRef.current === directory.request &&
    !directory.request.signal.aborted

  const guardDirectoryEvent = (event: React.SyntheticEvent) => {
    if (isCurrentDirectory()) return
    event.preventDefault()
    event.stopPropagation()
  }
  const viewKey = directory ? JSON.stringify(directory.scope) : "unverified"

  const beginMutation = () => {
    if (
      !isCurrentDirectory() ||
      mutationPending.current ||
      reviewRequired.current
    )
      return false
    mutationPending.current = true
    setMutating(true)
    setMutationError(null)
    return true
  }

  const finishMutation = () => {
    if (!isCurrentDirectory()) return
    mutationPending.current = false
    lifecyclePending.current = null
    setMutating(false)
  }

  const candidates = React.useMemo(() => {
    const query = searchQuery.trim().toLowerCase()
    return workspaces.filter(workspace => {
      if (!showArchived && workspace.archived) return false
      if (profileFilter !== "all" && workspace.workspace_profile !== profileFilter) return false
      const name = workspace.name || workspace.banner_title || workspace.id
      return name.toLowerCase().includes(query) || workspace.id.toLowerCase().includes(query)
    })
  }, [workspaces, profileFilter, searchQuery, showArchived])

  const wanted = React.useMemo(() => {
    if (attentionFilter === "needs_attention") return candidates.filter(row => !row.archived)
    const selected = candidates.find(row => row.id === selectedItemId) ?? candidates[0]
    return selected ? [selected] : []
  }, [candidates, selectedItemId, attentionFilter])
  const { details, retry } = useWorkspaceDirectoryDetails(wanted, directory?.request.signal ?? null, directory?.getContext)
  React.useLayoutEffect(() => {
    if (!directory || directory.request.signal.aborted) return
    const current = [...details.values()].filter(row => row.directory === directory.request.signal)
    const verified = current.some(row => row.context != null)
    const denied = current.some(({ error }) =>
      isAccountError(error) &&
      !(verified && (error as { status?: number }).status === 403)
    )
    if (denied) {
      clearDirectory()
      setError("Workspace access changed.")
    }
  }, [details, directory, clearDirectory])

  const detailFor = (row: { id: string; version: number }) => {
    const entry = details.get(row.id)
    return entry && entry.directory === directory?.request.signal && entry.version === row.version ? entry : undefined
  }
  const items = workspaces.map(workspace => normalizeWorkspaceManagerItem(workspace, detailFor(workspace)?.context))
  const visibleIds = new Set(candidates.map(row => row.id))
  const filteredItems = items.filter(row => {
    if (!visibleIds.has(row.id)) return false
    if (attentionFilter === "all") return true
    const state = detailFor(row)?.context?.attention_state
    return !row.archived && (state === "needs_attention" || state === "blocked")
  })
  const checkingAttention = attentionFilter === "needs_attention" && wanted.some(row => !detailFor(row))
  const failedAttention = attentionFilter === "needs_attention"
    ? wanted.filter(row => detailFor(row)?.context === null) : []

  const selectedItem = filteredItems.find(item => item.id === selectedItemId) ?? filteredItems[0]
  const selectedDetail = selectedItem && detailFor(selectedItem)

  const acceptWorkspace = (workspace: WorkspaceApiResponse) => {
    if (!isCurrentDirectory()) return
    setSelectedItemId(workspace.id)
    setWorkspaces(current => current.some(row => row.id === workspace.id)
      ? current.map(row => row.id === workspace.id
        ? { description: row.description, ...workspace }
        : row)
      : [workspace, ...current])
  }

  const openCreateDialog = (profile: WorkspaceProfile) => {
    if (!isCurrentDirectory() || mutationPending.current || reviewRequired.current) return
    setMutationError(null)
    setCreating({ id: createWorkspaceId(), profile })
  }

  const finishMetadataSave = (
    workspace: WorkspaceApiResponse,
    submittedDescription?: string | null,
    previous?: WorkspaceManagerItem
  ) => {
    if (!isCurrentDirectory()) return
    acceptWorkspace(workspace)
    setCreating(null)
    if (
      typeof submittedDescription === "string" &&
      (workspace.description === undefined || (workspace.description ?? "") !== submittedDescription)
    ) {
      setEditing({
        item: normalizeWorkspaceManagerItem({ description: previous?.description, ...workspace }),
        descriptionDraft: submittedDescription
      })
      setMutationError(previous
        ? "The server did not save the description. Your draft is still here."
        : "Workspace created. The server did not save the description. Your draft is still here.")
      return
    }
    setEditing(null)
  }

  const createWorkspace = async (name: string, description: string): Promise<void> => {
    if (!creating || !beginMutation()) return
    try {
      const workspace = await api.upsertWorkspace(creating.id, {
        name,
        ...(description && { description }),
        study_materials_policy: "workspace",
        workspace_profile: creating.profile
      })
      finishMetadataSave(workspace, description || undefined)
    } catch (caught) {
      if (isCurrentDirectory()) setMutationError(errorText(caught))
    } finally {
      finishMutation()
    }
  }

  const updateWorkspaceMetadata = async (
    item: WorkspaceManagerItem,
    changes: Pick<WorkspacePatchRequest, "name" | "description">
  ): Promise<void> => {
    if (!beginMutation()) return
    try {
      const workspace = await api.patchWorkspace(item.id, {
        ...changes,
        version: item.version
      })
      finishMetadataSave(workspace, changes.description, item)
    } catch (caught) {
      if (isCurrentDirectory()) setMutationError(errorText(caught))
    } finally {
      finishMutation()
    }
  }

  const updateArchived = async (
    item: WorkspaceManagerItem,
    archived: boolean
  ): Promise<void> => {
    if (!directory || !beginMutation()) return
    const controller = new AbortController()
    lifecyclePending.current = { scope: directory.scope, controller }
    try {
      const context = await createOwnedWorkspaceLifecycleContext(
        item.id,
        directory.scope,
        controller.signal
      )
      if (!isCurrentDirectory()) return
      const workspace = await context.setArchived(archived, item.version)
      if (controller.signal.aborted) return
      if (!isCurrentDirectory()) {
        // The refreshed list may predate this commit. Read it again, never replay the write.
        lifecyclePending.current = null
        void loadWorkspaces(false)
        return
      }
      acceptWorkspace(workspace)
    } catch (caught) {
      if (controller.signal.aborted) return
      if (isAccountError(caught)) {
        clearDirectory()
        setError("Workspace access changed.")
        return
      }
      // A failed write may have committed. Never replay its version or intent.
      reviewRequired.current = directory.scope
      if (!isCurrentDirectory()) {
        void loadWorkspaces(false)
        return
      }
      setNeedsReview(true)
      setMutationError(LIFECYCLE_REVIEW_MESSAGE)
    } finally {
      if (lifecyclePending.current?.controller === controller) {
        lifecyclePending.current = null
        mutationPending.current = false
        setMutating(false)
      }
    }
  }

  return (
    <section className="flex h-full min-h-0 w-full flex-col bg-bg text-text">
      <div className="border-b border-border px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold text-text">Workspaces</h1>
            <p className="mt-1 text-sm text-text-muted">
              Server-backed research and project Workspace directory.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button
              variant="secondary"
              disabled={loading || !!error || !directory || mutating || needsReview}
              icon={<Plus className="h-4 w-4" />}
              onClick={() => openCreateDialog("research")}
            >
              New Research Workspace
            </Button>
            <Button
              variant="primary"
              disabled={loading || !!error || !directory || mutating || needsReview}
              icon={<Plus className="h-4 w-4" />}
              onClick={() => openCreateDialog("project")}
            >
              New Project Workspace
            </Button>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <label className="relative min-w-[240px] flex-1 max-w-md">
            <span className="sr-only">Search Workspaces</span>
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-text-muted"
              aria-hidden="true"
            />
            <input
              type="search"
              aria-label="Search Workspaces"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              className={[
                "w-full rounded-md border border-border bg-surface",
                "py-2 pl-9 pr-3 text-sm text-text outline-none",
                "focus:border-primary focus:ring-2 focus:ring-primary/20"
              ].join(" ")}
              placeholder="Search by name or id"
            />
          </label>
          <Button
            size="sm"
            variant={profileFilter === "all" ? "primary" : "outline"}
            onClick={() => setProfileFilter("all")}
          >
            All
          </Button>
          <Button
            size="sm"
            variant={profileFilter === "research" ? "primary" : "outline"}
            onClick={() => setProfileFilter("research")}
          >
            Research
          </Button>
          <Button
            size="sm"
            variant={profileFilter === "project" ? "primary" : "outline"}
            onClick={() => setProfileFilter("project")}
          >
            Project
          </Button>
          <Button
            size="sm"
            variant={attentionFilter === "needs_attention" ? "danger" : "outline"}
            onClick={() =>
              setAttentionFilter((current) =>
                current === "needs_attention" ? "all" : "needs_attention"
              )
            }
          >
            Needs attention
          </Button>
          <label className="ml-auto inline-flex items-center gap-2 text-sm text-text-muted">
            <input
              type="checkbox"
              checked={showArchived}
              onChange={(event) => setShowArchived(event.target.checked)}
            />
            Show archived
          </label>
          <Button
            size="sm"
            variant="ghost"
            ariaLabel="Refresh Workspace directory"
            icon={<RefreshCw className="h-4 w-4" />}
            onClick={() => void loadWorkspaces()}
            loading={loading}
          >
            Refresh
          </Button>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-hidden">
        {loading ? (
          <div className="p-6 text-sm text-text-muted">Loading Workspaces</div>
        ) : error ? (
          <div className="p-4">
            <Alert
              variant="error"
              title="Workspaces are unavailable"
              action={{ label: "Retry", onClick: () => void loadWorkspaces() }}
            >
              Reconnect to your tldw server to manage Workspaces.
            </Alert>
          </div>
        ) : null}
        <div
          key={viewKey}
          hidden={loading || !!error}
          className="h-full min-h-0"
          onClickCapture={guardDirectoryEvent}
          onSubmitCapture={guardDirectoryEvent}
        >
          {!directory ? null : items.length === 0 ? (
          <>
            <WorkspaceReconciliationPanel
              serverWorkspaces={items}
              onServerWorkspaceCreated={acceptWorkspace}
            />
            <div className="p-6">
              <div className="max-w-xl rounded-lg border border-border bg-surface p-5">
                <h2 className="text-base font-semibold text-text">
                  No server-backed Workspaces yet
                </h2>
                <p className="mt-2 text-sm text-text-muted">
                  Create a Workspace here when you want a durable server record for
                  research sources, notes, project files, and future agent sessions.
                </p>
                <div className="mt-4 flex flex-wrap gap-2">
                  <Button onClick={() => openCreateDialog("research")}>
                    Create Research Workspace
                  </Button>
                  <Button
                    variant="primary"
                    onClick={() => openCreateDialog("project")}
                  >
                    Create Project Workspace
                  </Button>
                </div>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="flex items-center justify-between gap-3 px-4 py-2 text-sm text-text-muted">
              <span>
                Showing {filteredItems.length} of {items.length} Workspaces
              </span>
              {checkingAttention && <span role="status">Checking Workspace attention…</span>}
            </div>
            {failedAttention.length > 0 && <Alert variant="warning"
              title={`Could not check attention for ${failedAttention.map(row => row.name || row.id).join(", ")}`}
              action={{ label: "Retry details", onClick: () => retry(failedAttention.map(row => row.id)) }}
            />}
            <WorkspaceReconciliationPanel
              serverWorkspaces={items}
              onServerWorkspaceCreated={acceptWorkspace}
            />
            {filteredItems.length === 0 ? (
              <div className="p-6 text-sm text-text-muted">
                {!checkingAttention && !failedAttention.length && "No Workspaces match the current filters."}
              </div>
            ) : (
              <div className="grid h-full min-h-0 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(320px,380px)]">
                <WorkspaceList
                  items={filteredItems}
                  hasDetails={item => Boolean(detailFor(item)?.context)}
                  selectedId={selectedItem?.id ?? null}
                  onSelect={(item) => setSelectedItemId(item.id)}
                  onOpen={(item) =>
                    navigate(
                      item.profile === "research" ? buildResearchWorkspacePath(item.id) : buildResearchWorkspaceReturnPath({
                        sourceWorkspaceId: item.id
                      })
                    )
                  }
                  onEdit={(item) => {
                    if (!isCurrentDirectory() || mutationPending.current || reviewRequired.current) return
                    setMutationError(null)
                    setEditing({ item })
                  }}
                  onArchive={(item) => void updateArchived(item, true)}
                  onUnarchive={(item) => void updateArchived(item, false)}
                />
                {selectedItem && (
                  <div hidden={!selectedDetail?.context} className="min-h-0">

                  <WorkspaceProjectRootPanel
                    key={selectedItem.id}
                    item={selectedItem}
                    signal={directory.request.signal}
                    active={!!selectedDetail?.context && !loading && !error && isCurrentDirectory()}
                    onWorkspaceUpdated={acceptWorkspace}
                    onRootsUpdated={() => { if (isCurrentDirectory()) void loadWorkspaces(false) }}
                    onRefreshContext={() => { if (isCurrentDirectory()) void loadWorkspaces() }}
                  />
                  </div>
                )}
                {selectedItem && !selectedDetail?.context && (selectedDetail ? (
                  <>
                  <p>Some Workspace details could not load.</p>
                  <Alert variant="warning" title={`Could not load details for ${selectedItem.name}`}
                    action={{ label: "Retry details", onClick: () => retry([selectedItem.id]) }} />
                  </>
                ) : <p role="status" className="p-4 text-sm text-text-muted">Loading Workspace details…</p>)}
              </div>
            )}
          </>
        )}
        </div>
      </div>

      {!loading &&
        !error &&
        mutationError &&
        !creating &&
        !editing && (
          <div className="border-t border-border p-3">
            <Alert
              variant="error"
              title={mutationError}
              action={
                needsReview
                  ? {
                      label: "Refresh and review",
                      onClick: () => void loadWorkspaces()
                    }
                  : undefined
              }
            />
          </div>
        )}

      <div
        key={viewKey}
        hidden={loading || !!error}
        onClickCapture={guardDirectoryEvent}
        onSubmitCapture={guardDirectoryEvent}
      >
        <WorkspaceCreateDialog
          open={creating != null}
          profile={creating?.profile ?? "research"}
          submitting={mutating}
          error={mutationError}
          onClose={() => {
            if (!isCurrentDirectory()) return
            setCreating(null)
            setMutationError(null)
          }}
          onSubmit={createWorkspace}
        />
        <WorkspaceMetadataDialog
          item={editing?.item ?? null}
          descriptionDraft={editing?.descriptionDraft}
          submitting={mutating}
          error={mutationError}
          onClose={() => {
            if (!isCurrentDirectory()) return
            setEditing(null)
            setMutationError(null)
          }}
          onSubmit={updateWorkspaceMetadata}
        />
      </div>
    </section>
  )
}
