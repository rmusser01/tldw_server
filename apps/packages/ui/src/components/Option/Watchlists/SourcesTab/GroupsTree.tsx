import React, { useEffect, useMemo, useState } from "react"
import { Button, Form, Input, Modal, Popconfirm, Select, Skeleton, Tooltip, Tree } from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { ChevronDown, ChevronRight, FolderPlus, Pencil, Trash2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import {
  createWatchlistGroup,
  deleteWatchlistGroup,
  updateWatchlistGroup
} from "@/services/watchlists"
import type { WatchlistGroup } from "@/types/watchlists"
import {
  collectDescendantGroupIds,
  isGroupParentAssignmentCyclic
} from "./group-hierarchy"
import { trackWatchlistsPreventionTelemetry } from "@/utils/watchlists-prevention-telemetry"
import { useRestoreFocusOnClose } from "../shared/focus-management"

interface GroupsTreeProps {
  groups: WatchlistGroup[]
  selectedGroupId: number | null
  loading: boolean
  sourceCountsByGroupId?: Record<number, number>
  onSelect: (groupId: number | null) => void
  onRefresh: () => void
}

type TreeNode = {
  title: React.ReactNode
  key: string
  children?: TreeNode[]
}

const buildTree = (
  groups: WatchlistGroup[],
  sourceCountsByGroupId?: Record<number, number>
): TreeNode[] => {
  const nodes = new Map<number, TreeNode>()
  const roots: TreeNode[] = []

  groups.forEach((group) => {
    const count = sourceCountsByGroupId?.[group.id]
    const title =
      typeof count === "number" ? (
        <span className="inline-flex items-center gap-1.5">
          <span>{group.name}</span>
          <span className="text-xs text-text-muted tabular-nums">({count})</span>
        </span>
      ) : (
        group.name
      )
    nodes.set(group.id, { title, key: String(group.id), children: [] })
  })

  groups.forEach((group) => {
    const node = nodes.get(group.id)
    if (!node) return
    if (group.parent_group_id && nodes.has(group.parent_group_id)) {
      const parent = nodes.get(group.parent_group_id)
      if (parent) parent.children?.push(node)
    } else {
      roots.push(node)
    }
  })

  return roots
}

const isBelowXlViewport = (): boolean => {
  if (typeof window === "undefined") return false
  if (typeof window.matchMedia === "function") {
    return window.matchMedia("(max-width: 1279px)").matches
  }
  return window.innerWidth < 1280
}

export const GroupsTree: React.FC<GroupsTreeProps> = ({
  groups,
  selectedGroupId,
  loading,
  sourceCountsByGroupId,
  onSelect,
  onRefresh
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const [editorOpen, setEditorOpen] = useState(false)
  useRestoreFocusOnClose(editorOpen)
  const [editorMode, setEditorMode] = useState<"create" | "edit">("create")
  const [saving, setSaving] = useState(false)
  const [compactViewport, setCompactViewport] = useState<boolean>(isBelowXlViewport)
  const [collapsed, setCollapsed] = useState<boolean>(() => isBelowXlViewport() && selectedGroupId == null)
  const [form] = Form.useForm()

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return
    const media = window.matchMedia("(max-width: 1279px)")
    const handleChange = (event: MediaQueryListEvent) => {
      setCompactViewport(event.matches)
      if (!event.matches) {
        setCollapsed(false)
      }
    }
    setCompactViewport(media.matches)
    if (typeof media.addEventListener === "function") {
      media.addEventListener("change", handleChange)
      return () => media.removeEventListener("change", handleChange)
    }
    media.addListener?.(handleChange)
    return () => media.removeListener?.(handleChange)
  }, [])

  const treeData = useMemo(
    () => buildTree(groups, sourceCountsByGroupId),
    [groups, sourceCountsByGroupId]
  )
  const selectedGroup = useMemo(
    () => groups.find((group) => group.id === selectedGroupId) ?? null,
    [groups, selectedGroupId]
  )
  const blockedParentIds = useMemo(() => {
    if (editorMode !== "edit" || !selectedGroup) return new Set<number>()
    const blocked = collectDescendantGroupIds(groups, selectedGroup.id)
    blocked.add(selectedGroup.id)
    return blocked
  }, [editorMode, groups, selectedGroup])
  const parentOptions = useMemo(
    () =>
      groups
        .filter((group) => !blockedParentIds.has(group.id))
        .map((group) => ({
          label: group.name,
          value: group.id
        })),
    [blockedParentIds, groups]
  )

  const openCreateEditor = () => {
    setEditorMode("create")
    form.resetFields()
    setEditorOpen(true)
  }

  const openEditEditor = () => {
    if (!selectedGroup) return
    setEditorMode("edit")
    form.setFieldsValue({
      name: selectedGroup.name,
      description: selectedGroup.description || undefined,
      parent_group_id: selectedGroup.parent_group_id || undefined
    })
    setEditorOpen(true)
  }

  const handleSubmit = async () => {
    try {
      const values = await form.validateFields()
      setSaving(true)

      if (editorMode === "edit" && selectedGroup) {
        const nextParentGroupId =
          typeof values.parent_group_id === "number" ? values.parent_group_id : undefined
        if (
          isGroupParentAssignmentCyclic(
            groups,
            selectedGroup.id,
            nextParentGroupId
          )
        ) {
          void trackWatchlistsPreventionTelemetry({
            type: "watchlists_validation_blocked",
            surface: "groups_tree",
            rule: "group_cycle_parent",
            remediation: "choose_non_descendant_parent"
          })
          message.error(
            t(
              "watchlists:groups.parentCycleError",
              "Cannot move a group into itself or one of its descendants."
            )
          )
          return
        }
        await updateWatchlistGroup(selectedGroup.id, {
          name: values.name,
          description: values.description || undefined,
          parent_group_id: (nextParentGroupId ?? null) as unknown as number | undefined
        })
        message.success(t("watchlists:groups.updated", "Group updated"))
      } else {
        await createWatchlistGroup({
          name: values.name,
          description: values.description || undefined,
          parent_group_id: values.parent_group_id || undefined
        })
        message.success(t("watchlists:groups.created", "Group created"))
      }

      setEditorOpen(false)
      form.resetFields()
      onRefresh()
    } catch (err) {
      if (err && typeof err === "object" && "errorFields" in err) return
      if (editorMode === "edit") {
        console.error("Failed to update group:", err)
        message.error(t("watchlists:groups.updateError", "Failed to update group"))
      } else {
        console.error("Failed to create group:", err)
        message.error(t("watchlists:groups.createError", "Failed to create group"))
      }
    } finally {
      setSaving(false)
    }
  }

  const handleDelete = async () => {
    if (!selectedGroupId) return
    try {
      await deleteWatchlistGroup(selectedGroupId)
      message.success(t("watchlists:groups.deleted", "Group deleted"))
      onSelect(null)
      onRefresh()
    } catch (err) {
      console.error("Failed to delete group:", err)
      message.error(t("watchlists:groups.deleteError", "Failed to delete group"))
    }
  }

  const isContentVisible = !compactViewport || !collapsed

  return (
    <div className="rounded-lg border border-border p-3 space-y-3" data-testid="groups-tree-panel">
      <div className="flex items-center justify-between gap-2">
        <div className="flex flex-wrap items-baseline gap-x-2 text-sm">
          {compactViewport && groups.length > 0 ? (
            <button
              type="button"
              className="inline-flex items-center gap-1.5 font-medium text-text hover:text-primary"
              aria-expanded={isContentVisible}
              onClick={() => setCollapsed((prev) => !prev)}
              data-testid="groups-tree-collapse-toggle"
            >
              {isContentVisible ? (
                <ChevronDown className="h-4 w-4" aria-hidden />
              ) : (
                <ChevronRight className="h-4 w-4" aria-hidden />
              )}
              <span>
                {t("watchlists:groups.title", "Groups")} ({groups.length})
              </span>
              {!isContentVisible && selectedGroup && (
                <span className="text-xs font-normal text-text-muted">
                  · {selectedGroup.name}
                </span>
              )}
            </button>
          ) : (
            <span className="font-medium">
              {t("watchlists:groups.title", "Groups")}
              {groups.length > 0 ? ` (${groups.length})` : ""}
            </span>
          )}
          {!loading && treeData.length === 0 && (
            <span className="text-xs text-text-muted">
              {t("watchlists:groups.emptyHint", "Sort feeds into groups to filter them together.")}
            </span>
          )}
        </div>
        <Tooltip title={t("watchlists:groups.create", "Create Group")}>
          <Button
            size="small"
            type="text"
            aria-label={t("watchlists:groups.create", "Create Group")}
            icon={<FolderPlus className="h-4 w-4" />}
            onClick={openCreateEditor}
          />
        </Tooltip>
      </div>

      {isContentVisible && groups.length > 0 && <div className="flex flex-wrap items-center justify-between gap-2">
        <Button
          size="small"
          onClick={() => onSelect(null)}
          disabled={!selectedGroupId}
        >
          {t("watchlists:groups.all", "All feeds")}
        </Button>
        <div className="flex items-center gap-2">
          {selectedGroupId && (
            <Button
              size="small"
              icon={<Pencil className="h-3.5 w-3.5" />}
              onClick={openEditEditor}
            >
              {t("watchlists:groups.edit", "Edit Group")}
            </Button>
          )}
          {selectedGroupId && (
            <Popconfirm
              title={t("watchlists:groups.deleteConfirm", "Delete this group?")}
              onConfirm={handleDelete}
              okText={t("common:yes", "Yes")}
              cancelText={t("common:no", "No")}
            >
              <Button size="small" danger icon={<Trash2 className="h-3.5 w-3.5" />}>
                {t("common:delete", "Delete")}
              </Button>
            </Popconfirm>
          )}
        </div>
      </div>}

      {isContentVisible && (loading ? (
        <Skeleton active paragraph={{ rows: 4 }} />
      ) : treeData.length === 0 ? null : (
        <Tree
          treeData={treeData}
          selectedKeys={selectedGroupId ? [String(selectedGroupId)] : []}
          onSelect={(keys) => {
            const next = keys.length ? Number(keys[0]) : null
            onSelect(Number.isNaN(next as number) ? null : next)
          }}
          showLine
        />
      ))}

      <Modal
        rootClassName="watchlists-portal"
        title={
          editorMode === "edit"
            ? t("watchlists:groups.edit", "Edit Group")
            : t("watchlists:groups.create", "Create Group")
        }
        open={editorOpen}
        onCancel={() => setEditorOpen(false)}
        onOk={handleSubmit}
        okText={
          editorMode === "edit"
            ? t("common:save", "Save")
            : t("common:create", "Create")
        }
        cancelText={t("common:cancel", "Cancel")}
        confirmLoading={saving}
        destroyOnHidden
      >
        <Form form={form} layout="vertical" className="mt-4">
          <Form.Item
            name="name"
            label={t("watchlists:groups.fields.name", "Name")}
            rules={[
              {
                required: true,
                message: t("watchlists:groups.nameRequired", "Please enter a name")
              }
            ]}
          >
            <Input placeholder={t("watchlists:groups.namePlaceholder", "News Sources")} />
          </Form.Item>
          <Form.Item
            name="description"
            label={t("watchlists:groups.fields.description", "Description")}
          >
            <Input placeholder={t("watchlists:groups.descriptionPlaceholder", "Optional description")} />
          </Form.Item>
          <Form.Item
            name="parent_group_id"
            label={t("watchlists:groups.fields.parent", "Parent Group")}
          >
            <Select
              allowClear
              placeholder={t("watchlists:groups.none", "None")}
              options={parentOptions}
            />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}
