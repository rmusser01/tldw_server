import { useCallback, useEffect, useRef, useState } from "react"
import { Button, Card, Empty, List, Space, Tag, Typography } from "antd"
import { ProductStateAlert as Alert } from "@/components/Option/productStatePrimitives"

import {
  addWorkspaceSetMember,
  createWorkspaceSetObject,
  deleteWorkspaceSetMember,
  deleteWorkspaceSetObject,
  listSharedWorkspaces,
  listWorkspaceSetMembers,
  listWorkspaceSetObjects,
  updateWorkspaceSetObject,
  type McpHubDrillTarget,
  type McpHubSharedWorkspace,
  type McpHubWorkspaceSetObject
} from "@/services/tldw/mcp-hub"

import { parseLineList } from "./policyHelpers"

type WorkspaceSetsTabProps = {
  drillTarget?: McpHubDrillTarget | null
  focusSource?: string | null
  focusWorkspaceId?: string | null
  onDrillHandled?: (requestId: number) => void
}

export const WorkspaceSetsTab = ({
  drillTarget = null,
  focusSource = null,
  focusWorkspaceId = null,
  onDrillHandled
}: WorkspaceSetsTabProps) => {
  const handledDrillRequestRef = useRef<number | null>(null)
  const [objects, setObjects] = useState<McpHubWorkspaceSetObject[]>([])
  const [objectsLoaded, setObjectsLoaded] = useState(false)
  const pendingEdit = useRef<{ id: number; onOpened?: () => void } | null>(null)
  const [memberDetails, setMemberDetails] = useState<Record<number, string[] | "loading" | "error">>({})
  const [savedMetadata, setSavedMetadata] = useState<string | null>(null)
  const [membershipPending, setMembershipPending] = useState(false)
  const [registryError, setRegistryError] = useState(false)
  const [sharedEntries, setSharedEntries] = useState<McpHubSharedWorkspace[]>([])
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [createOpen, setCreateOpen] = useState(false)
  const [editingId, setEditingId] = useState<number | null>(null)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [ownerScopeType, setOwnerScopeType] = useState<"user" | "team" | "org" | "global">("user")
  const [ownerScopeId, setOwnerScopeId] = useState("")
  const [workspaceIdsText, setWorkspaceIdsText] = useState("")
  const [selectedSharedWorkspaceIds, setSelectedSharedWorkspaceIds] = useState<string[]>([])
  const [isActive, setIsActive] = useState(true)

  const loadSharedRegistry = useCallback(async () => {
    try {
      const entries = await listSharedWorkspaces()
      setSharedEntries(Array.isArray(entries) ? entries : [])
      setRegistryError(false)
    } catch {
      setRegistryError(true)
    }
  }, [])

  const loadObjects = useCallback(async () => {
    setLoading(true)
    setErrorMessage(null)
    const registry = loadSharedRegistry()
    try {
      const rows = await listWorkspaceSetObjects({ include_members: true })
      setObjects(Array.isArray(rows) ? rows : [])
      setMemberDetails({})
    } catch {
      setErrorMessage("Failed to load workspace sets.")
    } finally {
      await registry
      setLoading(false)
      setObjectsLoaded(true)
    }
  }, [loadSharedRegistry])

  useEffect(() => {
    void loadObjects()
  }, [loadObjects])

  const resetForm = () => {
    pendingEdit.current = null
    setSavedMetadata(null)
    setMembershipPending(false)
    setErrorMessage(null)
    setCreateOpen(false)
    setEditingId(null)
    setName("")
    setDescription("")
    setOwnerScopeType("user")
    setOwnerScopeId("")
    setWorkspaceIdsText("")
    setSelectedSharedWorkspaceIds([])
    setIsActive(true)
  }

  const knownMembers = useCallback((row: McpHubWorkspaceSetObject) => {
    const detail = memberDetails[row.id]
    return Array.isArray(detail) ? detail : row.member_workspace_ids
  }, [memberDetails])

  const loadMembers = useCallback(async (id: number) => {
    setMemberDetails((previous) => ({ ...previous, [id]: "loading" }))
    try {
      const rows = await listWorkspaceSetMembers(id)
      const ids = rows.map((member) => member.workspace_id)
      setMemberDetails((previous) => ({ ...previous, [id]: ids }))
      return ids
    } catch {
      setMemberDetails((previous) => ({ ...previous, [id]: "error" }))
      return null
    }
  }, [])

  const openForEdit = useCallback(async (workspaceSet: McpHubWorkspaceSetObject, onOpened?: () => void) => {
    const intent = { id: workspaceSet.id, onOpened }
    pendingEdit.current = intent
    const ids = knownMembers(workspaceSet) ?? (await loadMembers(workspaceSet.id))
    if (!ids || pendingEdit.current !== intent) return
    pendingEdit.current = null
    setSavedMetadata(null)
    setMembershipPending(false)
    setErrorMessage(null)
    setCreateOpen(true)
    setEditingId(workspaceSet.id)
    setName(workspaceSet.name)
    setDescription(String(workspaceSet.description || ""))
    setOwnerScopeType(
      (workspaceSet.owner_scope_type as "user" | "team" | "org" | "global") || "user"
    )
    setOwnerScopeId(workspaceSet.owner_scope_id ? String(workspaceSet.owner_scope_id) : "")
    setWorkspaceIdsText(ids.join("\n"))
    setSelectedSharedWorkspaceIds(ids)
    setIsActive(workspaceSet.is_active)
    onOpened?.()
  }, [knownMembers, loadMembers])

  useEffect(() => {
    if (
      !drillTarget ||
      drillTarget.tab !== "workspace-sets" ||
      drillTarget.object_kind !== "workspace_set_object"
    ) {
      return
    }
    if (
      handledDrillRequestRef.current === drillTarget.request_id ||
      saving ||
      loading ||
      !objectsLoaded
    ) {
      return
    }
    const workspaceSet = objects.find(
      (row) => String(row.id) === String(drillTarget.object_id)
    )
    if (workspaceSet) {
      handledDrillRequestRef.current = drillTarget.request_id
      void openForEdit(workspaceSet, () => onDrillHandled?.(drillTarget.request_id))
    }
  }, [drillTarget, loading, saving, objects, objectsLoaded, onDrillHandled, openForEdit])

  const syncMembers = async (id: number, isNew: boolean) => {
    // A response can be lost after the server commits. Reconcile against the persisted IDs.
    const currentIds = isNew ? [] : (await listWorkspaceSetMembers(id)).map((row) => row.workspace_id)
    const desired = new Set(
      ownerScopeType === "user" ? parseLineList(workspaceIdsText) : selectedSharedWorkspaceIds
    )
    const current = new Set(currentIds)
    const writes = [
      ...Array.from(desired)
        .filter((member) => !current.has(member))
        .map((member) => addWorkspaceSetMember(id, member)),
      ...currentIds
        .filter((member) => !desired.has(member))
        .map((member) => deleteWorkspaceSetMember(id, member))
    ]
    const results = await Promise.allSettled(writes)
    return results.every((result) => result.status === "fulfilled")
  }

  const handleSave = async () => {
    if (!name.trim() || saving) return
    setSaving(true)
    setErrorMessage(null)
    try {
      const payload = {
        name: name.trim(),
        description: description.trim() || null,
        owner_scope_type: ownerScopeType,
        owner_scope_id: ownerScopeType === "global" ? null : Number(ownerScopeId || 0) || null,
        is_active: isActive
      }
      let persistedPayload = payload
      let id = editingId
      if (id === null) {
        const created = await createWorkspaceSetObject(payload)
        id = created.id
        setEditingId(id)
        if (ownerScopeType === "user" && payload.owner_scope_id === null && created.owner_scope_id != null) {
          persistedPayload = { ...payload, owner_scope_id: created.owner_scope_id }
          setOwnerScopeId(String(created.owner_scope_id))
        }
      } else if (JSON.stringify(payload) !== savedMetadata) {
        await updateWorkspaceSetObject(id, payload)
      }
      setSavedMetadata(JSON.stringify(persistedPayload))
      const complete = await syncMembers(id, editingId === null).catch(() => false)
      if (!complete) {
        setMembershipPending(true)
        await loadObjects()
        return
      }
      resetForm()
      await loadObjects()
    } catch {
      setErrorMessage(editingId ? "Failed to update workspace set." : "Failed to create workspace set.")
    } finally {
      setSaving(false)
    }
  }

  const handleDelete = async (workspaceSetObjectId: number) => {
    if (typeof window !== "undefined" && !window.confirm("Delete this workspace set?")) {
      return
    }
    setErrorMessage(null)
    try {
      await deleteWorkspaceSetObject(workspaceSetObjectId)
      if (editingId === workspaceSetObjectId) resetForm()
      await loadObjects()
    } catch {
      setErrorMessage("Failed to delete workspace set.")
    }
  }

  const normalizedFocusWorkspaceId = String(focusWorkspaceId ?? "").trim()
  const matchingWorkspaceSets = normalizedFocusWorkspaceId
    ? objects.filter((row) => knownMembers(row)?.includes(normalizedFocusWorkspaceId))
    : []
  const focusMembershipComplete = objects.every((row) => Array.isArray(knownMembers(row)))
  const shouldShowFocusState =
    Boolean(normalizedFocusWorkspaceId) && objectsLoaded && !loading && !errorMessage
  const focusTitle =
    matchingWorkspaceSets.length === 1
      ? `${normalizedFocusWorkspaceId} is included in 1 MCP workspace set.`
      : `${normalizedFocusWorkspaceId} is included in ${matchingWorkspaceSets.length} MCP workspace sets.`

  return (
    <Space orientation="vertical" size="middle" style={{ width: "100%" }}>
      <Typography.Text type="secondary">
        Reusable workspace sets let assignments share the same trusted workspace membership without
        duplicating inline ids.
      </Typography.Text>
      {registryError ? (
        <Alert type="warning" title="Could not load the shared workspace registry." showIcon description={
          <Button size="small" onClick={() => void loadSharedRegistry()}>Retry shared workspace registry</Button>
        } />
      ) : null}
      {errorMessage ? <Alert type="error" title={errorMessage} showIcon /> : null}
      {shouldShowFocusState && focusMembershipComplete && matchingWorkspaceSets.length > 0 ? (
        <Alert
          data-testid="mcp-workspace-context-status"
          type="info"
          showIcon
          title={focusTitle}
          description={
            focusSource === "research-workspace"
              ? "This context came from Research Workspace. MCP Hub owns the workspace-set membership and policy assignment."
              : "MCP Hub owns workspace-set membership and policy assignment."
          }
        />
      ) : null}
      {shouldShowFocusState && focusMembershipComplete && matchingWorkspaceSets.length === 0 ? (
        <Alert
          data-testid="mcp-workspace-context-status"
          type="warning"
          showIcon
          title={`No MCP workspace set includes ${normalizedFocusWorkspaceId} yet.`}
          description="Create or edit a workspace set here to make this workspace available to MCP policy assignments."
        />
      ) : null}

      {shouldShowFocusState && !focusMembershipComplete ? (
        <Alert type="info" showIcon title={`Load the remaining workspace ids to check membership for ${normalizedFocusWorkspaceId}.`} />
      ) : null}

      <Button
        type="primary"
        disabled={saving}
        onClick={() => {
          resetForm()
          setCreateOpen(true)
        }}
      >
        New Workspace Set
      </Button>

      {createOpen ? (
        <Card title={editingId ? "Edit Workspace Set" : "Create Workspace Set"}>
          {membershipPending ? (
            <Alert type="warning" showIcon title="Workspace set saved. Some membership changes could not be confirmed."
              description="Retry to apply the remaining changes." />
          ) : null}
          <fieldset disabled={saving} style={{ border: 0, padding: 0, margin: 0, minWidth: 0 }}>
          <Space orientation="vertical" size="middle" style={{ width: "100%" }}>
            <Space orientation="vertical" style={{ width: "100%" }}>
              <label htmlFor="mcp-workspace-set-name">Workspace Set Name</label>
              <input
                id="mcp-workspace-set-name"
                aria-label="Workspace Set Name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="Primary Workspace Set"
              />
            </Space>
            <Space orientation="vertical" style={{ width: "100%" }}>
              <label htmlFor="mcp-workspace-set-description">Description</label>
              <input
                id="mcp-workspace-set-description"
                aria-label="Workspace Set Description"
                value={description}
                onChange={(event) => setDescription(event.target.value)}
                placeholder="Reusable trusted workspace membership for research personas"
              />
            </Space>
            <Space>
              <Space orientation="vertical">
                <label htmlFor="mcp-workspace-set-scope-type">Owner Scope</label>
                <select
                  id="mcp-workspace-set-scope-type"
                  aria-label="Workspace Set Owner Scope"
                  value={ownerScopeType}
                  onChange={(event) =>
                    setOwnerScopeType(event.target.value as "user" | "team" | "org" | "global")
                  }
                >
                  <option value="user">user</option>
                  <option value="team">team</option>
                  <option value="org">org</option>
                  <option value="global">global</option>
                </select>
              </Space>
              {ownerScopeType !== "global" ? (
                <Space orientation="vertical">
                  <label htmlFor="mcp-workspace-set-scope-id">Owner Scope Id</label>
                  <input
                    id="mcp-workspace-set-scope-id"
                    aria-label="Workspace Set Owner Scope Id"
                    value={ownerScopeId}
                    onChange={(event) => setOwnerScopeId(event.target.value)}
                    placeholder={ownerScopeType === "user" ? "7" : ownerScopeType === "team" ? "21" : "9"}
                  />
                </Space>
              ) : null}
            </Space>
            {ownerScopeType === "user" ? (
              <Space orientation="vertical" style={{ width: "100%" }}>
                <label htmlFor="mcp-workspace-set-workspace-ids">Workspace ids</label>
                <textarea
                  id="mcp-workspace-set-workspace-ids"
                  aria-label="Workspace ids"
                  value={workspaceIdsText}
                  onChange={(event) => setWorkspaceIdsText(event.target.value)}
                  rows={4}
                />
                <Typography.Text type="secondary">
                  One trusted workspace id per line. Only server-known workspaces for the current user are
                  accepted.
                </Typography.Text>
              </Space>
            ) : (
              <Space orientation="vertical" style={{ width: "100%" }}>
                <label htmlFor="mcp-workspace-set-shared-workspaces">Shared workspace ids</label>
                <select
                  id="mcp-workspace-set-shared-workspaces"
                  aria-label="Shared workspace ids"
                  multiple
                  value={selectedSharedWorkspaceIds}
                  onChange={(event) =>
                    setSelectedSharedWorkspaceIds(
                      Array.from(event.currentTarget.selectedOptions).map((option) => option.value)
                    )
                  }
                  size={Math.max(4, Math.min(sharedEntries.length, 8))}
                >
                  {sharedEntries.map((entry) => (
                    <option key={entry.id} value={entry.workspace_id}>
                      {`${entry.display_name} (${entry.workspace_id})`}
                    </option>
                  ))}
                </select>
                <Typography.Text type="secondary">
                  Shared-scope workspace sets select from the admin-managed shared registry.
                </Typography.Text>
              </Space>
            )}
            <label>
              <input
                type="checkbox"
                checked={isActive}
                onChange={(event) => setIsActive(event.target.checked)}
              />
              <span style={{ marginLeft: 8 }}>Active</span>
            </label>
            <Space>
              <Button
                type="primary"
                onClick={() => void handleSave()}
                loading={saving}
                disabled={ownerScopeType !== "user" && registryError && !sharedEntries.length}
              >
                {membershipPending ? "Retry membership changes" : editingId ? "Update Workspace Set" : "Save Workspace Set"}
              </Button>
              <Button onClick={resetForm}>Cancel</Button>
            </Space>
          </Space>
          </fieldset>
        </Card>
      ) : null}

      <List
        bordered
        loading={loading}
        dataSource={objects}
        locale={{ emptyText: <Empty description="No workspace sets yet" /> }}
        renderItem={(workspaceSet) => (
          <List.Item>
            <Space orientation="vertical" size={4} style={{ width: "100%" }}>
              <Space wrap>
                <Typography.Text strong>{workspaceSet.name}</Typography.Text>
                <Tag>{workspaceSet.owner_scope_type}</Tag>
                {workspaceSet.owner_scope_id ? <Tag>{`scope ${workspaceSet.owner_scope_id}`}</Tag> : null}
                {workspaceSet.is_active ? <Tag color="green">active</Tag> : <Tag>inactive</Tag>}
                <Button size="small" disabled={saving || memberDetails[workspaceSet.id] === "loading"} onClick={() => void openForEdit(workspaceSet)}>
                  Edit
                </Button>
                <Button size="small" danger disabled={saving} onClick={() => void handleDelete(workspaceSet.id)}>
                  Delete
                </Button>
              </Space>
              {workspaceSet.description ? (
                <Typography.Text type="secondary">{workspaceSet.description}</Typography.Text>
              ) : null}
              {workspaceSet.readiness_summary && !workspaceSet.readiness_summary.is_multi_root_ready ? (
                <Alert
                  type="warning"
                  showIcon
                  title={
                    workspaceSet.readiness_summary.warning_message ||
                    "This workspace source is not currently multi-root-ready."
                  }
                  description={[
                    workspaceSet.readiness_summary.conflicting_workspace_ids?.length
                      ? `Workspaces: ${workspaceSet.readiness_summary.conflicting_workspace_ids.join(", ")}`
                      : null,
                    workspaceSet.readiness_summary.conflicting_workspace_roots?.length
                      ? `Roots: ${workspaceSet.readiness_summary.conflicting_workspace_roots.join(", ")}`
                      : null,
                    workspaceSet.readiness_summary.unresolved_workspace_ids?.length
                      ? `Unresolved workspaces: ${workspaceSet.readiness_summary.unresolved_workspace_ids.join(", ")}`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(" ")}
                />
              ) : null}
              {knownMembers(workspaceSet) == null ? (
                <Space>
                  {memberDetails[workspaceSet.id] === "error" ? (
                    <Typography.Text role="alert" type="danger">Could not load workspace ids.</Typography.Text>
                  ) : null}
                  <Button size="small" disabled={saving} loading={memberDetails[workspaceSet.id] === "loading"}
                    onClick={() => {
                      const editor = pendingEdit.current
                      if (editor?.id === workspaceSet.id) void openForEdit(workspaceSet, editor.onOpened)
                      else void loadMembers(workspaceSet.id)
                    }}>
                    {memberDetails[workspaceSet.id] === "error" ? "Retry workspace ids" : "Load workspace ids"}
                  </Button>
                </Space>
              ) : knownMembers(workspaceSet)?.length ? (
                <Space wrap size={4}>
                  {knownMembers(workspaceSet)?.map((id) => <Tag key={id} color="purple">{id}</Tag>)}
                </Space>
              ) : (
                <Typography.Text type="secondary">No workspace ids configured yet.</Typography.Text>
              )}
            </Space>
          </List.Item>
        )}
      />
    </Space>
  )
}
