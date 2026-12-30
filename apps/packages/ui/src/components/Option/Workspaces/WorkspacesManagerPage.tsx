import React from "react"
import { Plus, RefreshCw, Search } from "lucide-react"
import { useNavigate } from "react-router-dom"
import { Button } from "@/components/Common/Button"
import { Alert } from "@/components/ui/primitives"
import { useTldwApiClient } from "@/hooks/useTldwApiClient"
import { buildResearchWorkspacePath, buildResearchWorkspaceReturnPath } from "@/routes/route-paths"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { resolveServicePromptScope } from "@/services/service-prompts"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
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
  const [account, changeAccount] = React.useReducer(current => current + 1, 0)
  return <WorkspacesDirectory key={account} onAccountChange={changeAccount} />
}

const WorkspacesDirectory = ({ onAccountChange }: { onAccountChange: () => void }) => {
  const api = useTldwApiClient()
  const navigate = useNavigate()
  const [workspaces, setWorkspaces] = React.useState<WorkspaceApiResponse[]>([])
  const accountRequest = React.useRef<AbortController | null>(null)
  const request = React.useRef<AbortController | null>(null)
  const [directoryScope, setDirectoryScope] = React.useState<{
    account: AbortSignal
    read: AbortSignal
    requestScope: ServicePromptRequestScope
  } | null>(null)
  const directory = directoryScope?.read ?? null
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

  const loadWorkspaces = React.useCallback(async () => {
    const account = accountRequest.current?.signal
    if (!account || account.aborted) return
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    setDirectoryScope(null)
    setLoading(true)
    setError(null)
    try {
      const requestScope = await resolveServicePromptScope({
        signal: controller.signal,
        verifyBrowserPrincipal: true
      })
      if (controller.signal.aborted) return
      const response = await api.listWorkspaces({ signal: controller.signal, requestScope })
      if (controller.signal.aborted) return
      setWorkspaces(Array.isArray(response.items) ? response.items : [])
      setDirectoryScope({ account, read: controller.signal, requestScope })
    } catch (caught) {
      if (controller.signal.aborted) return
      setError(errorText(caught))
      setWorkspaces([])
      setSelectedItemId(null)
    } finally {
      if (!controller.signal.aborted) setLoading(false)
    }
  }, [api])

  React.useEffect(() => {
    const account = new AbortController()
    accountRequest.current = account
    const retire = () => {
      account.abort()
      request.current?.abort()
    }
    const unsubscribe = watchChatAccountChanges(changed => {
      if (!changed) return
      retire()
      onAccountChange()
    })
    void loadWorkspaces()
    return () => {
      retire()
      unsubscribe()
    }
  }, [loadWorkspaces, onAccountChange])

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
  const { details, retry } = useWorkspaceDirectoryDetails(wanted, directory, directoryScope?.requestScope)
  const detailFor = (row: { id: string; version: number }) => {
    const entry = details.get(row.id)
    return entry && entry.directory === directory && entry.version === row.version ? entry : undefined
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
    if (!directoryScope || directoryScope.account.aborted) return
    setSelectedItemId(workspace.id)
    if (directoryScope.read.aborted) {
      // A same-account refresh may have read the list before this write settled.
      void loadWorkspaces()
      return
    }
    setWorkspaces(current => current.some(row => row.id === workspace.id)
      ? current.map(row => row.id === workspace.id
        ? { description: row.description, ...workspace }
        : row)
      : [workspace, ...current])
  }

  const refreshFromDirectory = () => {
    if (directoryScope && !directoryScope.account.aborted) void loadWorkspaces()
  }

  const openCreateDialog = (profile: WorkspaceProfile) => {
    setMutationError(null)
    setCreating({ id: createWorkspaceId(), profile })
  }

  const finishMetadataSave = (
    workspace: WorkspaceApiResponse,
    submittedDescription?: string | null,
    previous?: WorkspaceManagerItem
  ) => {
    if (!directory || directory.aborted) return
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
    if (!directory || directory.aborted || !creating) return
    setMutating(true)
    setMutationError(null)
    try {
      const workspace = await api.upsertWorkspace(creating.id, {
        name,
        ...(description && { description }),
        study_materials_policy: "workspace",
        workspace_profile: creating.profile
      })
      finishMetadataSave(workspace, description || undefined)
    } catch (caught) {
      setMutationError(errorText(caught))
    } finally {
      setMutating(false)
    }
  }

  const updateWorkspaceMetadata = async (
    item: WorkspaceManagerItem,
    changes: Pick<WorkspacePatchRequest, "name" | "description">
  ): Promise<void> => {
    if (!directory || directory.aborted) return
    setMutating(true)
    setMutationError(null)
    try {
      const workspace = await api.patchWorkspace(item.id, {
        ...changes,
        version: item.version
      })
      finishMetadataSave(workspace, changes.description, item)
    } catch (caught) {
      setMutationError(errorText(caught))
    } finally {
      setMutating(false)
    }
  }

  const updateArchived = async (
    item: WorkspaceManagerItem,
    archived: boolean
  ): Promise<void> => {
    if (!directory || directory.aborted) return
    setMutating(true)
    setMutationError(null)
    try {
      const workspace = await api.patchWorkspace(item.id, {
        archived,
        version: item.version
      })
      acceptWorkspace(workspace)
    } catch (caught) {
      setMutationError(errorText(caught))
    } finally {
      setMutating(false)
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
              disabled={!directory || mutating}
              icon={<Plus className="h-4 w-4" />}
              onClick={() => openCreateDialog("research")}
            >
              New Research Workspace
            </Button>
            <Button
              variant="primary"
              disabled={!directory || mutating}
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
        ) : items.length === 0 ? (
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
                    setMutationError(null)
                    setEditing({ item })
                  }}
                  onArchive={(item) => void updateArchived(item, true)}
                  onUnarchive={(item) => void updateArchived(item, false)}
                />
                {selectedItem && (selectedDetail?.context ? (
                  <WorkspaceProjectRootPanel
                    key={selectedItem.id}
                    item={selectedItem}
                    onWorkspaceUpdated={acceptWorkspace}
                    onRootsUpdated={refreshFromDirectory}
                    onRefreshContext={refreshFromDirectory}
                  />
                ) : selectedDetail ? (
                  <Alert variant="warning" title={`Could not load details for ${selectedItem.name}`}
                    action={{ label: "Retry details", onClick: () => retry([selectedItem.id]) }} />
                ) : <p role="status" className="p-4 text-sm text-text-muted">Loading Workspace details…</p>)}
              </div>
            )}
          </>
        )}
      </div>

      {mutationError && !creating && !editing && (
        <div className="border-t border-border p-3">
          <Alert variant="error" title={mutationError} />
        </div>
      )}

      <WorkspaceCreateDialog
        open={creating != null}
        profile={creating?.profile ?? "research"}
        submitting={mutating}
        error={mutationError}
        onClose={() => {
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
          setEditing(null)
          setMutationError(null)
        }}
        onSubmit={updateWorkspaceMetadata}
      />
    </section>
  )
}
