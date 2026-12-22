import React, { useCallback, useEffect, useMemo, useState } from "react"
import {
  Button,
  Empty,
  Modal,
  Select,
  Space,
  Spin,
  Table,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { Alert, Badge } from "@/components/ui/primitives"
import type { ColumnsType } from "antd/es/table"
import { Edit, Link2, Plus, RefreshCw, Trash2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useInvalidateWatchlists, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import {
  fetchWatchlistJobs,
  fetchWatchlistTemplates,
  deleteWatchlistTemplate,
  updateWatchlistJob
} from "@/services/watchlists"
import type { WatchlistJob, WatchlistTemplate } from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { findActiveTemplateUsage, findAllTemplateUsage } from "./template-usage"
import { getTemplateDisplay } from "./template-display"
import { TemplateEditor } from "./TemplateEditor"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import { useRestoreFocusOnClose } from "../shared/focus-management"

const TEMPLATE_USAGE_CHECK_PAGE_SIZE = 200
const TEMPLATE_USAGE_CHECK_MAX_PAGES = 10
const templateIdentity = (template: WatchlistTemplate) =>
  `${template.name}:${String(template.format || "md").toLowerCase()}`

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

const withAssignedTemplateOutputPrefs = (
  existingPrefs: unknown,
  templateName: string,
  templateFormat?: string | null
): Record<string, unknown> => {
  const root = isRecord(existingPrefs) ? { ...existingPrefs } : {}
  const existingPipeline = isRecord(root.briefing_pipeline)
    ? { ...root.briefing_pipeline }
    : {}
  const existingText = isRecord(existingPipeline.text)
    ? { ...existingPipeline.text }
    : {}
  const normalizedFormat =
    String(templateFormat || "").toLowerCase() === "html" ? "html" : "md"

  delete root.template_version
  delete existingText.template_version

  return {
    ...root,
    template_name: templateName,
    format: normalizedFormat,
    briefing_pipeline: {
      ...existingPipeline,
      text: {
        ...existingText,
        template_name: templateName,
        format: normalizedFormat
      }
    }
  }
}

const getJobCurrentTemplateName = (job: WatchlistJob | undefined): string | null => {
  if (!job || !isRecord(job.output_prefs)) return null
  const pipeline = isRecord(job.output_prefs.briefing_pipeline)
    ? job.output_prefs.briefing_pipeline
    : null
  const text = pipeline && isRecord(pipeline.text) ? pipeline.text : null
  const candidate = text?.template_name ?? job.output_prefs.template_name
  return typeof candidate === "string" && candidate.trim().length > 0
    ? candidate.trim()
    : null
}

export const TemplatesTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const { isConstrained } = useWatchlistsViewport()
  const [modalApi, modalContextHolder] = Modal.useModal()

  const templatesQuery = useWatchlistsQuery("templates", null, ({ signal }) => fetchWatchlistTemplates(signal))
  const templates = templatesQuery.data?.items
  const templatesLoading = templatesQuery.isFetching

  // Load jobs globally (across all watchlists) for accurate "Used by monitors" & assignment.
  // Fetch subsequent pages only when the catalog exceeds one page (bounded to 5 pages / 1000 monitors).
  const globalJobsQuery = useWatchlistsQuery(
    "jobs-global",
    { page: 1, size: TEMPLATE_USAGE_CHECK_PAGE_SIZE },
    async ({ signal }) => {
      const first = await fetchWatchlistJobs(
        { page: 1, size: TEMPLATE_USAGE_CHECK_PAGE_SIZE },
        signal
      )
      const items = Array.isArray(first?.items) ? [...first.items] : []
      const total = typeof first?.total === "number" ? first.total : items.length
      let page = 2
      while (items.length < total && page <= 5 && first?.has_more !== false) {
        const next = await fetchWatchlistJobs(
          { page, size: TEMPLATE_USAGE_CHECK_PAGE_SIZE },
          signal
        )
        const nextItems = Array.isArray(next?.items) ? next.items : []
        if (nextItems.length === 0) break
        items.push(...nextItems)
        if (!next?.has_more) break
        page += 1
      }
      return { ...first, items, total }
    }
  )
  const globalJobs = useMemo(
    () => (Array.isArray(globalJobsQuery.data?.items) ? globalJobsQuery.data.items : []),
    [globalJobsQuery.data?.items]
  )

  const invalidate = useInvalidateWatchlists()

  // Local state for editor & assign modal
  const [editorOpen, setEditorOpen] = useState(false)
  const [editingTemplate, setEditingTemplate] = useState<WatchlistTemplate | null>(null)
  const [checkingTemplateDeleteName, setCheckingTemplateDeleteName] = useState<string | null>(null)
  const [assignTemplate, setAssignTemplate] = useState<WatchlistTemplate | null>(null)
  useRestoreFocusOnClose(Boolean(assignTemplate))
  const [assignJobId, setAssignJobId] = useState<number | undefined>(undefined)
  const [assignLoading, setAssignLoading] = useState(false)

  const safeTemplates = Array.isArray(templates) ? templates : []

  useEffect(() => {
    if (templatesQuery.errorUpdatedAt) {
      message.error(t("watchlists:templates.fetchError", "Failed to load templates"))
    }
  }, [templatesQuery.errorUpdatedAt, t])

  const handleCreate = () => {
    setEditingTemplate(null)
    setEditorOpen(true)
  }

  const handleEdit = (template: WatchlistTemplate) => {
    setEditingTemplate(template)
    setEditorOpen(true)
  }

  const handleOpenAssign = (template: WatchlistTemplate) => {
    setAssignTemplate(template)
    setAssignJobId(undefined)
  }

  const handleConfirmAssign = async () => {
    if (!assignTemplate || assignJobId == null) return
    const targetJob = globalJobs.find((job) => job.id === assignJobId)
    if (!targetJob) return
    setAssignLoading(true)
    try {
      const nextOutputPrefs = withAssignedTemplateOutputPrefs(
        targetJob.output_prefs,
        assignTemplate.name,
        assignTemplate.format
      )
      await updateWatchlistJob(targetJob.id, { output_prefs: nextOutputPrefs })
      message.success(
        t("watchlists:templates.assignedSuccess", "Assigned {{template}} to {{monitor}}.", {
          template: getTemplateDisplay(assignTemplate, t).name,
          monitor: targetJob.name
        })
      )
      setAssignTemplate(null)
      setAssignJobId(undefined)
      void invalidate("jobs", "jobs-global", "templates")
    } catch (err) {
      console.error("Failed to assign template to monitor:", err)
      message.error(
        t("watchlists:templates.assignError", "Failed to assign template to monitor.")
      )
    } finally {
      setAssignLoading(false)
    }
  }

  const handleDelete = useCallback(async (template: WatchlistTemplate) => {
    try {
      await deleteWatchlistTemplate(template.name)
      message.success(t("watchlists:templates.deleted", "Template deleted"))
      void invalidate("templates", "template", "template-versions")
    } catch (err) {
      console.error("Failed to delete template:", err)
      message.error(t("watchlists:templates.deleteError", "Failed to delete template"))
    }
  }, [invalidate, t])

  // Load jobs globally across ALL watchlists so deleting a template used by another watchlist warns accurately
  const loadJobsForTemplateUsageCheck = useCallback(async (): Promise<WatchlistJob[]> => {
    const allJobs: WatchlistJob[] = []
    let page = 1

    while (page <= TEMPLATE_USAGE_CHECK_MAX_PAGES) {
      const response = await fetchWatchlistJobs({
        page,
        size: TEMPLATE_USAGE_CHECK_PAGE_SIZE
      })
      const pageItems = Array.isArray(response.items) ? response.items : []
      allJobs.push(...pageItems)
      if (
        pageItems.length < TEMPLATE_USAGE_CHECK_PAGE_SIZE ||
        allJobs.length >= Number(response.total || 0)
      ) {
        break
      }
      page += 1
    }

    return allJobs
  }, [])

  const requestDeleteConfirmation = useCallback(async (template: WatchlistTemplate) => {
    setCheckingTemplateDeleteName(template.name)
    let activeUsage: Array<{ id: number; name: string }> = []
    try {
      const jobs = await loadJobsForTemplateUsageCheck()
      activeUsage = findActiveTemplateUsage(jobs, template.name)
    } catch (err) {
      console.error("Failed to check template usage:", err)
      message.warning(
        t(
          "watchlists:templates.deleteUsageLookupError",
          "Could not verify active monitor usage before deletion."
        )
      )
    } finally {
      setCheckingTemplateDeleteName(null)
    }

    const usageCount = activeUsage.length
    modalApi.confirm({
      rootClassName: "watchlists-portal",
      title: usageCount > 0
        ? t(
            "watchlists:templates.deleteConfirmInUseTitle",
            "Template is used by active monitors"
          )
        : t("watchlists:templates.deleteConfirm", "Delete this template?"),
      content: usageCount > 0 ? (
        <div className="space-y-2">
          <p>
            {t(
              "watchlists:templates.deleteConfirmInUseDescription",
              "This template is referenced by {{count}} active monitors. Deleting it may affect scheduled reports.",
              {
                count: usageCount
              }
            )}
          </p>
          <ul className="list-disc pl-5">
            {activeUsage.slice(0, 5).map((job) => (
              <li key={job.id}>{job.name}</li>
            ))}
          </ul>
          {usageCount > 5 && (
            <p className="text-xs text-text-muted">
              {t(
                "watchlists:templates.deleteConfirmInUseMore",
                "+{{count}} more active monitors",
                {
                  count: usageCount - 5
                }
              )}
            </p>
          )}
        </div>
      ) : (
        t("watchlists:templates.deleteConfirmDescription", "This action cannot be undone.")
      ),
      okText: usageCount > 0
        ? t("watchlists:templates.deleteConfirmForce", "Delete anyway")
        : t("watchlists:templates.delete", "Delete"),
      cancelText: t("common:cancel", "Cancel"),
      okButtonProps: { danger: true },
      onOk: () => handleDelete(template)
    })
  }, [handleDelete, loadJobsForTemplateUsageCheck, modalApi, t])

  const handleEditorClose = (saved?: boolean) => {
    setEditorOpen(false)
    setEditingTemplate(null)
    if (saved) {
      void invalidate("templates", "template", "template-versions")
    }
  }

  const renderUsedByMonitors = (template: WatchlistTemplate) => {
    const usage = findAllTemplateUsage(globalJobs, template.name)
    if (usage.length === 0) {
      return (
        <span className="text-xs text-text-subtle">
          {t("watchlists:templates.unused", "Unused")}
        </span>
      )
    }
    const visible = usage.slice(0, 2)
    const remaining = usage.length - visible.length
    return (
      <div className="flex flex-wrap gap-1" data-testid={`template-used-by-${template.name}`}>
        {visible.map((job) => (
          <Badge key={job.id} variant="secondary" size="sm">{job.name}</Badge>
        ))}
        {remaining > 0 && (
          <Badge variant="secondary" size="sm">
            {t("watchlists:templates.usedByMore", "+{{count}} more", { count: remaining })}
          </Badge>
        )}
      </div>
    )
  }

  const columns: ColumnsType<WatchlistTemplate> = [
    {
      title: t("watchlists:templates.columns.name", "Name"),
      dataIndex: "name",
      key: "name",
      ellipsis: true,
      render: (_: string, record) => (
        <span className="inline-flex flex-wrap items-center gap-1.5" title={record.name}>
          <span className="font-medium">{getTemplateDisplay(record, t).name}</span>
          {record.read_only && (
            <span
              className="rounded border border-border bg-surface2 px-1.5 py-0.5 text-xs font-medium text-text-muted"
              data-testid={`template-readonly-badge-${record.name}`}
            >
              {t("watchlists:templates.readOnlyDefaultBadge", "Read-only default — Save as copy")}
            </span>
          )}
        </span>
      )
    },
    {
      title: t("watchlists:templates.columns.description", "Description"),
      dataIndex: "description",
      key: "description",
      ellipsis: true,
      render: (_: string | null, record) => (
        <span className="text-sm text-text-muted">
          {getTemplateDisplay(record, t).description || t("watchlists:templates.noDescription", "No description")}
        </span>
      )
    },
    {
      title: t("watchlists:templates.columns.format", "Format"),
      dataIndex: "format",
      key: "format",
      width: 100,
      render: (format: string) => (
        <span className="text-sm uppercase">{format || "md"}</span>
      )
    },
    {
      title: t("watchlists:templates.columns.usedBy", "Used by monitors"),
      key: "used_by",
      width: 220,
      render: (_, record) => renderUsedByMonitors(record)
    },
    {
      title: t("watchlists:templates.columns.updated", "Updated"),
      dataIndex: "updated_at",
      key: "updated_at",
      width: 150,
      render: (date: string | null) =>
        date ? (
          <span className="text-sm text-text-muted">
            {formatRelativeTime(date, t)}
          </span>
        ) : (
          <span className="text-sm text-text-subtle">-</span>
        )
    },
    {
      title: t("watchlists:templates.columns.actions", "Actions"),
      key: "actions",
      width: 180,
      align: "center",
      render: (_, record) => {
        const displayName = getTemplateDisplay(record, t).name
        return (
        <Space size="small">
          <Tooltip title={t("watchlists:templates.assignToMonitor", "Assign to monitor")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:templates.assignToMonitorAria", "Assign {{name}} to monitor", { name: displayName })}
              icon={<Link2 className="h-4 w-4" />}
              data-testid={`template-assign-${record.name}`}
              onClick={() => handleOpenAssign(record)}
            />
          </Tooltip>
          <Tooltip
            title={
              record.read_only
                ? t("watchlists:templates.viewOrCopy", "View / Save as copy")
                : t("watchlists:templates.edit", "Edit")
            }
          >
            <Button
              type="text"
              size="small"
              aria-label={
                record.read_only
                  ? t("watchlists:templates.viewOrCopyAria", "View or copy {{name}}", { name: displayName })
                  : t("watchlists:templates.editAria", "Edit {{name}}", { name: displayName })
              }
              icon={<Edit className="h-4 w-4" />}
              onClick={() => handleEdit(record)}
            />
          </Tooltip>
          <Tooltip
            title={
              record.read_only
                ? t(
                    "watchlists:templates.readOnlyCannotDelete",
                    "Published default templates are read-only"
                  )
                : t("watchlists:templates.delete", "Delete")
            }
          >
            <Button
              type="text"
              size="small"
              danger
              disabled={Boolean(record.read_only)}
              aria-label={t("watchlists:templates.deleteAria", "Delete {{name}}", { name: displayName })}
              icon={<Trash2 className="h-4 w-4" />}
              loading={checkingTemplateDeleteName === record.name}
              onClick={() => void requestDeleteConfirmation(record)}
            />
          </Tooltip>
        </Space>
        )
      }
    }
  ]

  const renderConstrainedTemplateList = () => (
    <div className="space-y-3" data-testid="watchlists-templates-constrained-list">
      {safeTemplates.map((template) => {
        const versionCount = Number(template.history_count || template.available_versions?.length || 0)
        const formatLabel = String(template.format || "md").toUpperCase()
        return (
          <article
            key={templateIdentity(template)}
            className="rounded-lg border border-border bg-surface p-3"
            data-testid={`watchlists-template-card-${template.name}-${String(template.format || "md").toLowerCase()}`}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-1.5 font-medium text-text" title={template.name}>
                  <span>{getTemplateDisplay(template, t).name}</span>
                  {template.read_only && (
                    <span
                      className="rounded border border-border bg-surface2 px-1.5 py-0.5 text-xs font-medium text-text-muted"
                      data-testid={`template-readonly-badge-${template.name}`}
                    >
                      {t("watchlists:templates.readOnlyDefaultBadge", "Read-only default — Save as copy")}
                    </span>
                  )}
                </div>
                <div className="text-sm text-text-muted">
                  {getTemplateDisplay(template, t).description || t("watchlists:templates.noDescription", "No description")}
                </div>
              </div>
              <span className="rounded border border-border px-2 py-0.5 text-xs font-medium text-text-muted">
                {formatLabel}
              </span>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-2 text-sm">
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:templates.columns.updated", "Updated")}
                </div>
                <span className="text-text-muted">
                  {template.updated_at ? formatRelativeTime(template.updated_at, t) : "-"}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:templates.versionLabel", "Version")}
                </div>
                <span className="text-text-muted">
                  {template.version ? `v${template.version}` : t("watchlists:templates.latestVersion", "Latest")}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:templates.historyLabel", "History")}
                </div>
                <span className="text-text-muted">
                  {t("watchlists:templates.versionCount", "{{count}} versions", {
                    count: versionCount
                  })}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:templates.columns.usedBy", "Used by monitors")}
                </div>
                {renderUsedByMonitors(template)}
              </div>
            </div>

            <div className="mt-3 flex flex-wrap justify-end gap-2">
              {(() => {
                const displayName = getTemplateDisplay(template, t).name
                return (
                  <>
                    <Button
                      type="text"
                      size="small"
                      className="min-h-11 min-w-11"
                      aria-label={t("watchlists:templates.assignToMonitorAria", "Assign {{name}} to monitor", {
                        name: displayName
                      })}
                      icon={<Link2 className="h-4 w-4" />}
                      onClick={() => handleOpenAssign(template)}
                    />
                    <Button
                      type="text"
                      size="small"
                      className="min-h-11 min-w-11"
                      aria-label={
                        template.read_only
                          ? t("watchlists:templates.viewOrCopyAria", "View or copy {{name}}", {
                              name: displayName
                            })
                          : t("watchlists:templates.editAria", "Edit {{name}}", { name: displayName })
                      }
                      icon={<Edit className="h-4 w-4" />}
                      onClick={() => handleEdit(template)}
                    />
                    <Button
                      type="text"
                      size="small"
                      danger
                      disabled={Boolean(template.read_only)}
                      className="min-h-11 min-w-11"
                      aria-label={t("watchlists:templates.deleteAria", "Delete {{name}}", {
                        name: displayName
                      })}
                      icon={<Trash2 className="h-4 w-4" />}
                      loading={checkingTemplateDeleteName === template.name}
                      onClick={() => void requestDeleteConfirmation(template)}
                    />
                  </>
                )
              })()}
            </div>
          </article>
        )
      })}
    </div>
  )

  return (
    <div className="space-y-4">
      {modalContextHolder}

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <Button
          type="primary"
          icon={<Plus className="h-4 w-4" />}
          onClick={handleCreate}
        >
          {t("watchlists:templates.create", "Create Template")}
        </Button>
        <Button
          icon={<RefreshCw className="h-4 w-4" />}
          onClick={() => void templatesQuery.refetch()}
          loading={templatesLoading}
        >
          {t("common:refresh", "Refresh")}
        </Button>
      </div>

      {/* Description */}
      <div className="space-y-1 text-sm text-text-muted">
        <div>{t("watchlists:templates.description", "Templates for generating briefing outputs.")}</div>
        <div className="text-xs text-text-subtle" data-testid="watchlists-templates-shared-notice">
          {t(
            "watchlists:templates.sharedWithCollectionsNotice",
            "Templates are shared across your Watchlists and Collections outputs."
          )}
        </div>
      </div>

      {templatesQuery.isError && (
        <Alert
          variant="error"
          title={t("watchlists:templates.fetchError", "Failed to load templates")}
          action={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void templatesQuery.refetch(),
            loading: templatesLoading
          }}
        />
      )}

      {/* Table */}
      {safeTemplates.length === 0 && !templatesLoading && !templatesQuery.isError ? (
        <Empty
          description={t("watchlists:templates.empty", "No templates yet")}
          image={Empty.PRESENTED_IMAGE_SIMPLE}
        >
          <Button type="primary" onClick={handleCreate}>
            {t("watchlists:templates.createFirst", "Create your first template")}
          </Button>
        </Empty>
      ) : (
        isConstrained ? (
          templatesLoading ? (
            <div
              className="flex justify-center py-6"
              data-testid="watchlists-templates-constrained-loading"
            >
              <Spin size="small" />
            </div>
          ) : (
            renderConstrainedTemplateList()
          )
        ) : (
          <Table
            dataSource={safeTemplates}
            columns={columns}
            rowKey={templateIdentity}
            aria-label={t("watchlists:templates.tableAria", "Templates table")}
            loading={templatesLoading}
            pagination={false}
            size="middle"
          />
        )
      )}

      {/* Template Editor Modal */}
      <TemplateEditor
        template={editingTemplate}
        open={editorOpen}
        onClose={handleEditorClose}
      />

      {/* Assign Template to Monitor Modal */}
      {Modal && typeof Modal === "function" ? (
        <Modal
          rootClassName="watchlists-portal"
          open={Boolean(assignTemplate)}
          title={t("watchlists:templates.assignModalTitle", "Assign template to monitor")}
          onCancel={() => {
            setAssignTemplate(null)
            setAssignJobId(undefined)
          }}
          onOk={() => void handleConfirmAssign()}
          okText={t("watchlists:templates.assignAction", "Assign")}
          cancelText={t("common:cancel", "Cancel")}
          okButtonProps={{ disabled: assignJobId == null, loading: assignLoading }}
        >
          <div className="space-y-3">
            <p className="text-sm text-text-muted">
              {t(
                "watchlists:templates.assignModalDescription",
                "Choose a monitor to use \"{{name}}\" for its written briefings.",
                {
                  name: assignTemplate ? getTemplateDisplay(assignTemplate, t).name : ""
                }
              )}
            </p>
            <Select
              className="w-full"
              aria-label={t("watchlists:templates.assignMonitorPlaceholder", "Select a monitor")}
              placeholder={t("watchlists:templates.assignMonitorPlaceholder", "Select a monitor")}
              value={assignJobId}
              onChange={(value) => setAssignJobId(value != null ? Number(value) : undefined)}
              options={globalJobs.map((job) => {
                const currentTpl = getJobCurrentTemplateName(job)
                return {
                  value: job.id,
                  label: currentTpl ? `${job.name} (${currentTpl})` : job.name
                }
              })}
            />
            {assignJobId != null && (() => {
              const selectedJob = globalJobs.find((job) => job.id === assignJobId)
              const currentTpl = getJobCurrentTemplateName(selectedJob)
              return (
                <p className="text-xs text-text-muted" data-testid="template-assign-current-summary">
                  {currentTpl
                    ? t(
                        "watchlists:templates.assignCurrentTemplate",
                        "Currently using: {{current}}. Assigning updates the monitor format to {{format}} and clears any pinned version.",
                        {
                          current: currentTpl,
                          format: String(assignTemplate?.format || "md").toUpperCase()
                        }
                      )
                    : t(
                        "watchlists:templates.assignNoCurrentTemplate",
                        "Currently using default briefing template. Assigning sets format to {{format}}.",
                        { format: String(assignTemplate?.format || "md").toUpperCase() }
                      )}
                </p>
              )
            })()}
          </div>
        </Modal>
      ) : null}
    </div>
  )
}
