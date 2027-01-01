import React, { useState, useRef, useCallback, useEffect } from "react"
import { useTranslation } from "react-i18next"
import type { TFunction } from "i18next"
import {
  Card,
  Table,
  Button,
  Input,
  Modal,
  Select,
  Space,
  Popconfirm,
  message,
  Form,
  InputNumber,
  Tag
} from "antd"
import {
  PlusOutlined,
  DeleteOutlined,
  ReloadOutlined,
  TeamOutlined
} from "@ant-design/icons"
import { Alert } from "@/components/ui/primitives"
import {
  deriveAdminGuardFromError,
  sanitizeAdminErrorMessage
} from "./admin-error-utils"
import { tldwClient, type TldwConfig } from "@/services/tldw/TldwApiClient"

import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { deriveConnectionAuthorityId } from "@/services/chat-surface-scope"
import { useAdminRequestScope, useAdminMutation } from "./admin-request-scope"

type RosterPage = { page: number; pageSize: number }

type WorkspaceProps = {
  config: TldwConfig
  rosterPages: Map<string, RosterPage>
  onGuardError: (error: unknown) => void
  onReadError: (error: unknown) => void
}

// ── Types ──

interface Org {
  id: number
  name: string
  slug?: string
  member_count?: number
  created_at?: string
}

interface OrgMember extends TeamMember {
  added_at?: string | null
  joined_at?: string | null
}

interface Team {
  id: number
  name: string
  org_id: number
  member_count?: number
}

interface TeamMember {
  user_id: number
  username?: string | null
  role: string
}

// ── Server-side paging helpers ──

// The orgs/teams endpoints return either a plain array (today's backend for
// members/teams) or an {items, total} envelope. Normalize the rows...
const extractRows = (result: any, ...keys: string[]): any[] => {
  if (Array.isArray(result)) return result
  for (const key of keys) {
    if (Array.isArray(result?.[key])) return result[key]
  }
  return []
}

// ...and derive a usable antd total. When the server reports no total, keep a
// phantom next page while the current page is full (offset + rows + 1) so
// operators can keep paging through plain-array responses.
const pageTotal = (result: any, rows: any[], pageSize: number, offset: number): number => {
  if (typeof result?.total === "number") return result.total
  return offset + rows.length + (rows.length >= pageSize ? 1 : 0)
}

// Expanded content unmounts on collapse so its reads retire. Keep only the
// selected page for a subsequent authorized read of this same roster.
const useRosterPage = (
  pages: Map<string, RosterPage>, resource: string, refreshButton?: React.RefObject<HTMLButtonElement | null>
) => {
  const [{ page, pageSize }, setPage] = useState(() => pages.get(resource) ?? { page: 1, pageSize: 20 })
  const probedEnd = useRef<number | undefined>(undefined)
  const pageControl = useRef<Element | null>(null)
  const changePage = useCallback((page: number, pageSize: number) => {
    const active = document.activeElement
    pageControl.current = active?.closest(".ant-pagination") ? active : null
    const next = { page, pageSize }
    pages.set(resource, next)
    setPage(next)
  }, [pages, resource])

  const totalForPage = useCallback((result: { total?: number } | undefined, rows: unknown[]) => {
    const offset = (page - 1) * pageSize
    const total = pageTotal(result, rows, pageSize, offset)
    const withoutTotal = typeof result?.total !== "number"
    const end = probedEnd.current
    probedEnd.current = undefined
    if (offset > 0 && rows.length === 0 && total <= offset) {
      if (withoutTotal) probedEnd.current = total
      if (pageControl.current && document.activeElement === pageControl.current) refreshButton?.current?.focus()
      changePage(Math.max(1, Math.ceil(total / pageSize)), pageSize)
    }
    // The empty lookahead established the exact end for the returning page.
    // A later explicit refresh can discover records added since that read.
    if (withoutTotal && rows.length === pageSize && end === offset + rows.length) return end
    return total
  }, [changePage, page, pageSize, refreshButton])

  return { page, pageSize, changePage, totalForPage }
}

const membershipRoleOptions = (t: TFunction) => [
  { value: "owner", label: t("settings:adminOrgs.roleOwner", "Owner") },
  { value: "admin", label: t("settings:adminOrgs.roleAdmin", "Admin") },
  { value: "lead", label: t("settings:adminOrgs.roleLead", "Lead") },
  { value: "member", label: t("settings:adminOrgs.roleMember", "Member") }
]

const memberIdentityColumns = (members: TeamMember[], t: TFunction) => [
  { title: t("settings:adminOrgs.colUserId", "User ID"), dataIndex: "user_id", key: "user_id", width: 100 },
  ...(members.some(member => member.username) ? [{
    title: t("settings:adminOrgs.colUsername", "Username"),
    dataIndex: "username",
    key: "username",
    render: (name?: string) => name || "—"
  }] : [])
]

// ── Org Members Sub-Table ──

const OrgMembersTable: React.FC<{ orgId: number } & WorkspaceProps> = ({ orgId, config, rosterPages, onGuardError, onReadError }) => {
  const { t } = useTranslation(["settings", "common"])
  const roleOptions = membershipRoleOptions(t)
  const refreshButton = useRef<HTMLButtonElement>(null)
  const [members, setMembers] = useState<OrgMember[]>([])
  const [loading, setLoading] = useState(true)
  const [addModalOpen, setAddModalOpen] = useState(false)
  const [addForm] = Form.useForm()
  const { page, pageSize, changePage, totalForPage } = useRosterPage(rosterPages, `org:${orgId}:members`, refreshButton)
  const [total, setTotal] = useState(0)


  const captureScope = useAdminRequestScope(config)
  const { runMutation, mutating } = useAdminMutation(captureScope, onGuardError)
  const [loadError, setLoadError] = useState<string | null>(null)
  const readRequest = useRef(0)

  const loadMembers = useCallback(async () => {
    const scope = captureScope()
    if (!scope) return
    const request = ++readRequest.current
    const current = () => !scope.abortSignal.aborted && request === readRequest.current
    setLoading(true)
    setLoadError(null)
    try {
      const offset = (page - 1) * pageSize
      const result = await tldwClient.listOrgMembers(orgId, { limit: pageSize, offset }, scope)
      if (!current()) return
      const rows = extractRows(result, "items", "data", "members")
      setMembers(rows)
      setTotal(totalForPage(result, rows))
    } catch (error) {
      if (!current()) return
      setMembers([])
      setTotal(0)
      onReadError(error)
      setLoadError(sanitizeAdminErrorMessage(error, "Organization members unavailable"))
    } finally {
      if (current()) setLoading(false)
    }
  }, [captureScope, orgId, onReadError, page, pageSize, totalForPage])

  useEffect(() => { void loadMembers() }, [loadMembers])

  const handleAddMember = () => runMutation(
    t("settings:adminOrgs.addMemberFailed", "Failed to save membership"), async (scope) => {
      const values = await addForm.validateFields()
      if (scope.abortSignal.aborted) return
      await tldwClient.addOrgMember(orgId, { user_id: values.user_id, role: values.role }, scope)
      if (scope.abortSignal.aborted) return
      message.success(t("settings:adminOrgs.memberAdded", "Member added"))
      setAddModalOpen(false)
      addForm.resetFields()
      await loadMembers()
    }
  )

  const handleRemove = (userId: number) => runMutation(t("settings:adminOrgs.removeMemberFailed", "Failed to remove member"), async (scope) => {
    await tldwClient.removeOrgMember(orgId, userId, scope)
    if (scope.abortSignal.aborted) return
    message.success(t("settings:adminOrgs.memberRemoved", "Member removed"))
    await loadMembers()
  })

  const handleRoleChange = (userId: number, role: string) => runMutation(t("settings:adminOrgs.updateRoleFailed", "Failed to update role"), async (scope) => {
    await tldwClient.updateOrgMemberRole(orgId, userId, { role }, scope)
    if (scope.abortSignal.aborted) return
    message.success(t("settings:adminOrgs.roleUpdated", "Role updated"))
    await loadMembers()
  })

  const columns = [
    ...memberIdentityColumns(members, t),
    {
      title: t("settings:adminOrgs.colRole", "Role"),
      dataIndex: "role",
      key: "role",
      width: 160,
      render: (role: string, record: OrgMember) => (
        <Select
          value={role}
          size="small"
          style={{ width: 130 }}
          disabled={mutating || loading || Boolean(loadError)}
          onChange={(val) => handleRoleChange(record.user_id, val)}
          options={roleOptions}
        />
      )
    },
    {
      title: t("settings:adminOrgs.colJoined", "Joined"),
      key: "added_at",
      render: (_value: unknown, member: OrgMember) => {
        const timestamp = member.added_at ?? member.joined_at
        const date = timestamp ? new Date(timestamp) : null
        return date && Number.isFinite(date.getTime()) ? date.toLocaleDateString() : "—"
      }
    },
    {
      title: t("settings:adminOrgs.colActions", "Actions"),
      key: "actions",
      width: 80,
      render: (_: any, record: OrgMember) => (
        <Popconfirm
          title={t("settings:adminOrgs.removeMemberConfirm", "Remove this member?")}
          onConfirm={() => handleRemove(record.user_id)}
          okText={t("settings:adminOrgs.remove", "Remove")}
          okButtonProps={{ danger: true }}
        >
          <Button type="text" size="small" danger disabled={mutating || loading || Boolean(loadError)} icon={<DeleteOutlined />} />
        </Popconfirm>
      )
    }
  ]

  return (
    <div style={{ marginBottom: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <strong>{t("settings:adminOrgs.orgMembers", "Organization Members")}</strong>
        <Space>
          <Button ref={refreshButton} size="small" icon={<ReloadOutlined />} onClick={() => void loadMembers()}>
            {t("common:refresh", "Refresh")}
          </Button>
          <Button size="small" type="primary" disabled={mutating || loading || Boolean(loadError)} icon={<PlusOutlined />} onClick={() => setAddModalOpen(true)}>
            {t("settings:adminOrgs.addMember", "Add Member")}
          </Button>
        </Space>
      </div>
      {loadError && <Alert variant="error" title={t("settings:adminOrgs.OrgMembersTableUnavailable", "Organization members unavailable")}>
        <Space orientation="vertical">
          <span>{loadError}</span>
          <Button onClick={() => {
            refreshButton.current?.focus()
            void loadMembers()
          }}>{t("common:retry", "Retry")}</Button>
        </Space>
      </Alert>}
      <Table
        dataSource={members}
        columns={columns}
        rowKey="user_id"
        loading={loading}
        pagination={{
          current: page,
          pageSize,
          total,
          hideOnSinglePage: true,
          showTotal: (tot) => t("settings:adminOrgs.paginationTotal", "Total {{total}} items", { total: tot }),
          onChange: changePage
        }}
        size="small"
      />
      <Modal
        title={t("settings:adminOrgs.addOrgMemberTitle", "Add Organization Member")}
        open={addModalOpen}
        onCancel={() => { if (!mutating) { setAddModalOpen(false); addForm.resetFields() } }}
        onOk={handleAddMember}
        confirmLoading={mutating}
        closable={!mutating}
        maskClosable={!mutating}
        cancelButtonProps={{ disabled: mutating }}
      >
        <Form form={addForm} layout="vertical">
          <Form.Item name="user_id" label={t("settings:adminOrgs.colUserId", "User ID")} rules={[{ required: true, message: t("settings:adminOrgs.userIdRequired", "User ID is required") }]}>
            <InputNumber style={{ width: "100%" }} min={1} placeholder={t("settings:adminOrgs.userIdPlaceholder", "Enter user ID")} />
          </Form.Item>
          <Form.Item name="role" label={t("settings:adminOrgs.colRole", "Role")} initialValue="member">
            <Select
              options={roleOptions}
            />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}

// ── Team Members Sub-Table ──

const TeamMembersTable: React.FC<{ teamId: number } & WorkspaceProps> = ({ teamId, config, rosterPages, onGuardError, onReadError }) => {
  const { t } = useTranslation(["settings", "common"])
  const roleOptions = membershipRoleOptions(t)
  const refreshButton = useRef<HTMLButtonElement>(null)
  const [members, setMembers] = useState<TeamMember[]>([])
  const [loading, setLoading] = useState(true)
  const [addModalOpen, setAddModalOpen] = useState(false)
  const [addForm] = Form.useForm()
  // Server-side paging (the backend honors these once the endpoint adopts
  // limit/offset like its siblings; phantom totals bridge plain arrays).
  const { page, pageSize, changePage } = useRosterPage(rosterPages, `team:${teamId}:members`)
  const [total, setTotal] = useState(0)


  const captureScope = useAdminRequestScope(config)
  const { runMutation, mutating } = useAdminMutation(captureScope, onGuardError)
  const [loadError, setLoadError] = useState<string | null>(null)
  const readRequest = useRef(0)

  const loadMembers = useCallback(async () => {
    const scope = captureScope()
    if (!scope) return
    const request = ++readRequest.current
    const current = () => !scope.abortSignal.aborted && request === readRequest.current
    setLoading(true)
    setLoadError(null)
    try {
      const offset = (page - 1) * pageSize
      const result = await tldwClient.listTeamMembers(teamId, { limit: pageSize, offset }, scope)
      if (!current()) return
      const rows = extractRows(result, "items", "data", "members")
      setMembers(rows)
      setTotal(pageTotal(result, rows, pageSize, offset))
    } catch (error) {
      if (!current()) return
      setMembers([])
      setTotal(0)
      onReadError(error)
      setLoadError(sanitizeAdminErrorMessage(error, "Team members unavailable"))
    } finally {
      if (current()) setLoading(false)
    }
  }, [captureScope, teamId, onReadError, page, pageSize])

  useEffect(() => { void loadMembers() }, [loadMembers])

  const handleAddMember = () => runMutation(
    t("settings:adminOrgs.addMemberFailed", "Failed to save membership"), async (scope) => {
      const values = await addForm.validateFields()
      if (scope.abortSignal.aborted) return
      await tldwClient.addTeamMember(teamId, { user_id: values.user_id, role: values.role }, scope)
      if (scope.abortSignal.aborted) return
      message.success(t("settings:adminOrgs.memberAdded", "Team member added"))
      setAddModalOpen(false)
      addForm.resetFields()
      await loadMembers()
    }
  )

  const handleRemove = (userId: number) => runMutation(t("settings:adminOrgs.removeMemberFailed", "Failed to remove member"), async (scope) => {
    await tldwClient.removeTeamMember(teamId, userId, scope)
    if (scope.abortSignal.aborted) return
    message.success(t("settings:adminOrgs.memberRemoved", "Member removed"))
    await loadMembers()
  })

  const handleRoleChange = (userId: number, role: string) => runMutation(t("settings:adminOrgs.updateRoleFailed", "Failed to update role"), async (scope) => {
    await tldwClient.updateTeamMemberRole(teamId, userId, { role }, scope)
    if (scope.abortSignal.aborted) return
    message.success(t("settings:adminOrgs.roleUpdated", "Role updated"))
    await loadMembers()
  })

  const columns = [
    ...memberIdentityColumns(members, t),
    {
      title: t("settings:adminOrgs.colRole", "Role"),
      dataIndex: "role",
      key: "role",
      width: 160,
      render: (role: string, record: TeamMember) => (
        <Select
          value={role}
          size="small"
          style={{ width: 130 }}
          disabled={mutating || loading || Boolean(loadError)}
          onChange={(val) => handleRoleChange(record.user_id, val)}
          options={roleOptions}
        />
      )
    },
    {
      title: t("settings:adminOrgs.colActions", "Actions"),
      key: "actions",
      width: 80,
      render: (_: any, record: TeamMember) => (
        <Popconfirm
          title={t("settings:adminOrgs.removeTeamMemberConfirm", "Remove this team member?")}
          onConfirm={() => handleRemove(record.user_id)}
          okText={t("settings:adminOrgs.remove", "Remove")}
          okButtonProps={{ danger: true }}
        >
          <Button type="text" size="small" danger disabled={mutating || loading || Boolean(loadError)} icon={<DeleteOutlined />} />
        </Popconfirm>
      )
    }
  ]

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <strong>{t("settings:adminOrgs.teamMembers", "Team Members")}</strong>
        <Space>
          <Button ref={refreshButton} size="small" icon={<ReloadOutlined />} onClick={() => void loadMembers()}>
            {t("common:refresh", "Refresh")}
          </Button>
          <Button size="small" type="primary" disabled={mutating || loading || Boolean(loadError)} icon={<PlusOutlined />} onClick={() => setAddModalOpen(true)}>
            {t("settings:adminOrgs.addMember", "Add Member")}
          </Button>
        </Space>
      </div>
      {loadError && <Alert variant="error" title={t("settings:adminOrgs.TeamMembersTableUnavailable", "Team members unavailable")}>
        <Space orientation="vertical">
          <span>{loadError}</span>
          <Button onClick={() => {
            refreshButton.current?.focus()
            void loadMembers()
          }}>{t("common:retry", "Retry")}</Button>
        </Space>
      </Alert>}
      <Table
        dataSource={members}
        columns={columns}
        rowKey="user_id"
        loading={loading}
        pagination={{
          current: page,
          pageSize,
          total,
          hideOnSinglePage: true,
          showTotal: (tot) => t("settings:adminOrgs.paginationTotal", "Total {{total}} items", { total: tot }),
          onChange: changePage
        }}
        size="small"
      />
      <Modal
        title={t("settings:adminOrgs.addTeamMemberTitle", "Add Team Member")}
        open={addModalOpen}
        onCancel={() => { if (!mutating) { setAddModalOpen(false); addForm.resetFields() } }}
        onOk={handleAddMember}
        confirmLoading={mutating}
        closable={!mutating}
        maskClosable={!mutating}
        cancelButtonProps={{ disabled: mutating }}
      >
        <Form form={addForm} layout="vertical">
          <Form.Item name="user_id" label={t("settings:adminOrgs.colUserId", "User ID")} rules={[{ required: true, message: t("settings:adminOrgs.userIdRequired", "User ID is required") }]}>
            <InputNumber style={{ width: "100%" }} min={1} placeholder={t("settings:adminOrgs.userIdPlaceholder", "Enter user ID")} />
          </Form.Item>
          <Form.Item name="role" label={t("settings:adminOrgs.colRole", "Role")} initialValue="member">
            <Select
              options={roleOptions}
            />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}

// ── Teams Sub-Table (inside org expanded row) ──

type TeamsTableProps = WorkspaceProps & {
  orgId: number
  expandedTeamIds: readonly React.Key[]
  onExpandTeams: (ids: readonly React.Key[]) => void
}

const TeamsTable = ({ orgId, config, rosterPages, onGuardError, onReadError, expandedTeamIds, onExpandTeams }: TeamsTableProps) => {
  const { t } = useTranslation(["settings", "common"])
  const refreshButton = useRef<HTMLButtonElement>(null)
  const [teams, setTeams] = useState<Team[]>([])
  const [loading, setLoading] = useState(true)
  const [createModalOpen, setCreateModalOpen] = useState(false)
  const [createForm] = Form.useForm()
  const { page, pageSize, changePage, totalForPage } = useRosterPage(rosterPages, `org:${orgId}:teams`, refreshButton)
  const [total, setTotal] = useState(0)


  const captureScope = useAdminRequestScope(config)
  const { runMutation, mutating } = useAdminMutation(captureScope, onGuardError)
  const [loadError, setLoadError] = useState<string | null>(null)
  const readRequest = useRef(0)

  const loadTeams = useCallback(async () => {
    const scope = captureScope()
    if (!scope) return
    const request = ++readRequest.current
    const current = () => !scope.abortSignal.aborted && request === readRequest.current
    setLoading(true)
    setLoadError(null)
    try {
      const offset = (page - 1) * pageSize
      const result = await tldwClient.listTeams(orgId, { limit: pageSize, offset }, scope)
      if (!current()) return
      const rows = extractRows(result, "items", "data", "teams")
      setTeams(rows)
      setTotal(totalForPage(result, rows))
    } catch (error) {
      if (!current()) return
      setTeams([])
      setTotal(0)
      onReadError(error)
      setLoadError(sanitizeAdminErrorMessage(error, "Teams unavailable"))
    } finally {
      if (current()) setLoading(false)
    }
  }, [captureScope, orgId, onReadError, page, pageSize, totalForPage])

  useEffect(() => { void loadTeams() }, [loadTeams])

  const handleCreateTeam = () => runMutation(
    t("settings:adminOrgs.createTeamFailed", "Failed to save membership"), async (scope) => {
      const values = await createForm.validateFields()
      if (scope.abortSignal.aborted) return
      await tldwClient.createTeam(orgId, { name: values.name }, scope)
      if (scope.abortSignal.aborted) return
      message.success(t("settings:adminOrgs.teamCreated", "Team created"))
      setCreateModalOpen(false)
      createForm.resetFields()
      await loadTeams()
    }
  )

  const teamColumns = [
    {
      title: t("settings:adminOrgs.colTeamName", "Team Name"),
      dataIndex: "name",
      key: "name"
    },
    {
      title: t("settings:adminOrgs.colMemberCount", "Member Count"),
      dataIndex: "member_count",
      key: "member_count",
      width: 120,
      render: (v: number) => v ?? "\u2014"
    }
  ]

  return (
    <div style={{ marginTop: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <strong><TeamOutlined /> {t("settings:adminOrgs.teams", "Teams")}</strong>
        <Space>
          <Button ref={refreshButton} size="small" icon={<ReloadOutlined />} onClick={() => loadTeams()}>
            {t("common:refresh", "Refresh")}
          </Button>
          <Button size="small" type="primary" disabled={mutating || loading || Boolean(loadError)} icon={<PlusOutlined />} onClick={() => setCreateModalOpen(true)}>
            {t("settings:adminOrgs.createTeam", "Create Team")}
          </Button>
        </Space>
      </div>
      {loadError && <Alert variant="error" title={t("settings:adminOrgs.TeamsTableUnavailable", "Teams unavailable")}>
        <Space orientation="vertical"><span>{loadError}</span><Button onClick={() => void loadTeams()}>{t("common:retry", "Retry")}</Button></Space>
      </Alert>}
      <Table
        dataSource={teams}
        columns={teamColumns}
        rowKey="id"
        loading={loading}
        pagination={{
          current: page,
          pageSize,
          total,
          hideOnSinglePage: true,
          showTotal: (tot) => t("settings:adminOrgs.paginationTotal", "Total {{total}} items", { total: tot }),
          onChange: changePage
        }}
        size="small"
        expandable={{
          defaultExpandedRowKeys: expandedTeamIds,
          onExpandedRowsChange: onExpandTeams,
          expandedRowRender: (team: Team, _index, _indent, expanded) => expanded ? (
            <TeamMembersTable teamId={team.id} config={config} rosterPages={rosterPages} onGuardError={onGuardError} onReadError={onReadError} />
          ) : null
        }}
      />
      <Modal
        title={t("settings:adminOrgs.createTeamTitle", "Create Team")}
        open={createModalOpen}
        onCancel={() => { if (!mutating) { setCreateModalOpen(false); createForm.resetFields() } }}
        onOk={handleCreateTeam}
        confirmLoading={mutating}
        closable={!mutating}
        maskClosable={!mutating}
        cancelButtonProps={{ disabled: mutating }}
      >
        <Form form={createForm} layout="vertical">
          <Form.Item name="name" label={t("settings:adminOrgs.teamNameLabel", "Team Name")} rules={[{ required: true, message: t("settings:adminOrgs.teamNameRequired", "Team name is required") }]}>
            <Input placeholder={t("settings:adminOrgs.teamNamePlaceholder", "Enter team name")} />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}

// ── Main Page ──

const ORG_PAGE_SIZE = 20
type DirectoryView = { q: string; page: number; legacyEnd?: number }

const OrgsTeamsPage: React.FC = () => {
  const { config, authorityLoading } = useCanonicalConnectionConfig()
  const { t } = useTranslation("settings")
  if (!config || authorityLoading) return <p role="status">{t("admin.resolvingConnection", "Resolving admin connection…")}</p>
  return <OrgsTeamsWorkspace key={deriveConnectionAuthorityId(config)} config={config} />
}

const OrgsTeamsWorkspace = ({ config }: { config: TldwConfig }) => {
  const { t } = useTranslation(["settings", "common"])
  const [adminGuard, setAdminGuard] = useState<"forbidden" | "notFound" | null>(null)

  const [orgs, setOrgs] = useState<Org[]>([])
  const [orgsLoading, setOrgsLoading] = useState(false)
  const [searchText, setSearchText] = useState("")
  const [directory, setDirectory] = useState<DirectoryView>({ q: "", page: 1 })
  const [orgsTotal, setOrgsTotal] = useState(0)

  const [createOrgModalOpen, setCreateOrgModalOpen] = useState(false)
  const [createOrgForm] = Form.useForm()


  const captureScope = useAdminRequestScope(config)
  const orgsRequest = useRef(0)
  const directoryCheck = useRef<Promise<void> | null>(null)
  const directoryRefresh = useRef<HTMLButtonElement>(null)
  const guardRetry = useRef<HTMLButtonElement>(null)
  const returnFocus = useRef(false)
  // Save selection IDs across a directory denial. Rows are fetched again after access returns.
  const expandedOrgs = useRef<readonly React.Key[]>([])
  const expandedTeams = useRef(new Map<number, readonly React.Key[]>())
  const rosterPages = useRef(new Map<string, RosterPage>())
  const [orgsError, setOrgsError] = useState<string | null>(null)

  const markAdminGuardFromError = useCallback((err: any) => {
    const guardState = deriveAdminGuardFromError(err)
    if (guardState) setAdminGuard(guardState)
  }, [])

  const { runMutation, mutating } = useAdminMutation(captureScope, markAdminGuardFromError)

  const loadOrgs = useCallback(async (retryGuard = false) => {
    const scope = captureScope()
    if (!scope) return
    const request = ++orgsRequest.current
    const current = () => !scope.abortSignal.aborted && request === orgsRequest.current
    setOrgsLoading(true)
    setOrgsError(null)
    try {
      const offset = (directory.page - 1) * ORG_PAGE_SIZE
      const result = await tldwClient.listOrgs({ q: directory.q || undefined, limit: ORG_PAGE_SIZE, offset }, scope)
      if (!current()) return
      const rows = extractRows(result, "items", "data", "organizations")
      // Older servers may return a complete array or one offset page without a total.
      let total = pageTotal(result, rows, ORG_PAGE_SIZE, offset)
      if (typeof result?.total !== "number") {
        if (rows.length > ORG_PAGE_SIZE) total = rows.length
        else if (rows.length === ORG_PAGE_SIZE && directory.legacyEnd != null) total = directory.legacyEnd
      }
      setOrgs(rows)
      setOrgsTotal(total)
      if (retryGuard) {
        returnFocus.current = document.activeElement === guardRetry.current
        setAdminGuard(null)
      }
      if (offset > 0 && rows.length === 0 && total <= offset) {
        setDirectory({
          q: directory.q, page: Math.max(1, Math.ceil(total / ORG_PAGE_SIZE)),
          legacyEnd: typeof result?.total === "number" ? undefined : total
        })
      }
    } catch (error) {
      if (!current()) return
      markAdminGuardFromError(error)
      setOrgs([])
      setOrgsError(sanitizeAdminErrorMessage(error, "Organizations unavailable"))
    } finally {
      if (current()) setOrgsLoading(false)
    }
  }, [captureScope, directory, markAdminGuardFromError])

  const onReadError = useCallback((error: unknown) => {
    if (deriveAdminGuardFromError(error) !== "forbidden") {
      markAdminGuardFromError(error)
      return
    }
    // A roster can be forbidden while its directory remains accessible.
    if (!directoryCheck.current) {
      directoryCheck.current = loadOrgs().finally(() => { directoryCheck.current = null })
    }
  }, [loadOrgs, markAdminGuardFromError])

  useEffect(() => { void loadOrgs() }, [loadOrgs])
  useEffect(() => {
    if (!adminGuard && returnFocus.current) {
      directoryRefresh.current?.focus()
      returnFocus.current = false
    }
  }, [adminGuard])

  const showDirectory = (view: DirectoryView) => {
    orgsRequest.current++
    if (view.q !== directory.q) {
      expandedOrgs.current = []
      expandedTeams.current.clear()
      rosterPages.current.clear()
      setOrgsTotal(0)
    }
    if (view.q !== directory.q || view.page !== directory.page) setOrgs([])
    setDirectory(view)
  }

  const handleCreateOrg = () => runMutation(t("settings:adminOrgs.createOrgFailed", "Failed to create organization"), async (scope) => {
    const values = await createOrgForm.validateFields()
    if (scope.abortSignal.aborted) return
    const payload: { name: string; slug?: string } = { name: values.name }
    if (values.slug) payload.slug = values.slug
    await tldwClient.createOrg(payload, scope)
    if (scope.abortSignal.aborted) return
    message.success(t("settings:adminOrgs.orgCreated", "Organization created"))
    setCreateOrgModalOpen(false)
    createOrgForm.resetFields()
    setDirectory(current => ({ q: current.q, page: current.page }))
  })

  const orgColumns = [
    {
      title: t("settings:adminOrgs.colName", "Name"),
      dataIndex: "name",
      key: "name",
      render: (name: string) => <strong>{name}</strong>
    },
    {
      title: t("settings:adminOrgs.colSlug", "Slug"),
      dataIndex: "slug",
      key: "slug",
      render: (v: string) => v ? <Tag>{v}</Tag> : "\u2014"
    },
    {
      title: t("settings:adminOrgs.colMembers", "Members"),
      dataIndex: "member_count",
      key: "member_count",
      width: 100,
      render: (v: number) => v ?? "\u2014"
    },
    {
      title: t("settings:adminOrgs.colCreated", "Created"),
      dataIndex: "created_at",
      key: "created_at",
      width: 140,
      render: (v: string) => (v ? new Date(v).toLocaleDateString() : "\u2014")
    }
  ]

  // ── Render ──

  if (adminGuard === "forbidden") {
    return (
      <Alert variant="error" title={t("settings:adminOrgs.forbiddenTitle", "Access Denied")}>
        <Space orientation="vertical">
          <span>{t("settings:adminOrgs.forbiddenBody", "You don't have permission to manage organizations.")}</span>
          <Button autoFocus ref={guardRetry} loading={orgsLoading} onClick={() => void loadOrgs(true)}>
            {t("common:retry", "Retry")}
          </Button>
        </Space>
      </Alert>
    )
  }
  if (adminGuard === "notFound") {
    return (
      <Alert variant="warning" title={t("settings:adminOrgs.notFoundTitle", "Not Available")}>
        {t("settings:adminOrgs.notFoundBody", "Organization management is not available on this server.")}
      </Alert>
    )
  }

  return (
    <div style={{ padding: "24px", maxWidth: 1200 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
        <h1 style={{ margin: 0, fontSize: "1.5rem", fontWeight: 600 }}>{t("settings:adminOrgs.title", "Organizations & Teams")}</h1>
      </div>

      {orgsError && <Alert variant="error" title={t("settings:adminOrgs.orgsUnavailable", "Organizations unavailable")}>
        <span>{orgsError}</span><Button onClick={() => void loadOrgs()}>{t("common:retry", "Retry")}</Button>
      </Alert>}
      <Card
        title={t("settings:adminOrgs.orgsCardTitle", "Organizations")}
        extra={
          <Space>
            <Input.Search
              placeholder={t("settings:adminOrgs.searchOrgs", "Search orgs...")}
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              onSearch={value => showDirectory({ q: value.trim(), page: 1 })}
              style={{ width: 220 }}
              size="small"
              allowClear
            />
            <Button ref={directoryRefresh} size="small" icon={<ReloadOutlined />} onClick={() => {
              if (directory.legacyEnd != null) showDirectory({ q: directory.q, page: directory.page })
              else void loadOrgs()
            }}>
              {t("common:refresh", "Refresh")}
            </Button>
            <Button size="small" type="primary" icon={<PlusOutlined />} onClick={() => setCreateOrgModalOpen(true)}>
              {t("settings:adminOrgs.createOrg", "Create Org")}
            </Button>
          </Space>
        }
      >
        <Table
          key={directory.q}
          dataSource={orgs}
          columns={orgColumns}
          rowKey="id"
          loading={orgsLoading}
          pagination={{
            current: directory.page, pageSize: ORG_PAGE_SIZE, total: orgsTotal,
            hideOnSinglePage: true, showSizeChanger: false,
            onChange: page => showDirectory({ ...directory, page })
          }}
          size="small"
          expandable={{
            defaultExpandedRowKeys: expandedOrgs.current,
            onExpandedRowsChange: ids => { expandedOrgs.current = ids },
            expandedRowRender: (org: Org, _index, _indent, expanded) => expanded ? (
              <div style={{ paddingLeft: 16 }}>
                <OrgMembersTable orgId={org.id} config={config} rosterPages={rosterPages.current} onGuardError={markAdminGuardFromError} onReadError={onReadError} />
                <TeamsTable
                  orgId={org.id}
                  config={config}
                  rosterPages={rosterPages.current}
                  onGuardError={markAdminGuardFromError}
                  onReadError={onReadError}
                  expandedTeamIds={expandedTeams.current.get(org.id) ?? []}
                  onExpandTeams={ids => { expandedTeams.current.set(org.id, ids) }}
                />
              </div>
            ) : null
          }}
        />
      </Card>

      {/* Create Org Modal */}
      <Modal
        title={t("settings:adminOrgs.createOrgTitle", "Create Organization")}
        open={createOrgModalOpen}
        onCancel={() => { if (!mutating) { setCreateOrgModalOpen(false); createOrgForm.resetFields() } }}
        onOk={handleCreateOrg}
        confirmLoading={mutating}
        closable={!mutating}
        maskClosable={!mutating}
        cancelButtonProps={{ disabled: mutating }}
      >
        <Form form={createOrgForm} layout="vertical">
          <Form.Item name="name" label={t("settings:adminOrgs.orgNameLabel", "Organization Name")} rules={[{ required: true, message: t("settings:adminOrgs.orgNameRequired", "Name is required") }]}>
            <Input placeholder={t("settings:adminOrgs.orgNamePlaceholder", "Enter organization name")} />
          </Form.Item>
          <Form.Item name="slug" label={t("settings:adminOrgs.slugLabel", "Slug (optional)")}>
            <Input placeholder={t("settings:adminOrgs.slugPlaceholder", "e.g. my-org")} />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}

export default OrgsTeamsPage
