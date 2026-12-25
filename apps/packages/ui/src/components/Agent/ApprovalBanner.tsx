/**
 * ApprovalBanner - Sticky banner for pending tool approvals
 */

import { FC, useMemo, useCallback, useLayoutEffect, useRef, type MouseEvent } from "react"
import { useTranslation } from "react-i18next"
import { Button, Tooltip, Modal } from "antd"
import {
  AlertTriangle,
  BookText,
  FileEdit,
  Terminal,
  GitCommit,
  Trash2,
  Eye,
  Check,
  X,
  ChevronUp
} from "lucide-react"
import type { PendingApproval } from "@/services/agent/types"

interface ApprovalBannerProps {
  approvals: PendingApproval[]
  onApprove: (ids: string[]) => void
  onReject: (ids: string[]) => void
  onViewDetails?: () => void
  className?: string
  expanded?: boolean
  onToggleExpanded?: () => void
  onLastApprovalResolved?: () => void
}

// Categorize approvals by type
type ApprovalCategoryKey =
  | "writes"
  | "deletes"
  | "git"
  | "exec"
  | "read"
  | "notebook"
  | "other"

interface ApprovalCategory {
  key: ApprovalCategoryKey
  label: string
  icon: FC<{ className?: string }>
  color: string
  approvals: PendingApproval[]
}

// Get icon for tool type
function getToolIcon(toolName: string): FC<{ className?: string }> {
  const category = getToolCategory(toolName)

  if (category === "writes") {
    return FileEdit
  }
  if (category === "deletes") {
    return Trash2
  }
  if (category === "git") {
    return GitCommit
  }
  if (category === "exec") {
    return Terminal
  }
  if (category === "read") {
    return Eye
  }
  if (category === "notebook") {
    return BookText
  }
  return FileEdit
}

// Get category for tool
function getToolCategory(toolName: string): ApprovalCategoryKey {
  if (
    toolName.startsWith("fs.write") ||
    toolName.startsWith("fs.apply_patch") ||
    toolName.startsWith("fs.mkdir")
  ) {
    return "writes"
  }
  if (toolName.startsWith("fs.delete")) {
    return "deletes"
  }
  if (
    toolName.startsWith("fs.read") ||
    toolName.startsWith("fs.list") ||
    toolName.startsWith("search.") ||
    toolName.startsWith("workspace.")
  ) {
    return "read"
  }
  if (toolName.startsWith("notebook.")) {
    return "notebook"
  }
  if (toolName.startsWith("git.")) {
    return "git"
  }
  if (toolName.startsWith("exec.")) {
    return "exec"
  }
  return "other"
}

export const ApprovalBanner: FC<ApprovalBannerProps> = ({
  approvals,
  onApprove,
  onReject,
  onViewDetails,
  className = "",
  expanded = false,
  onToggleExpanded,
  onLastApprovalResolved
}) => {
  const { t } = useTranslation("common")

  // Group approvals by category
  const categories = useMemo(() => {
    const groups: Record<ApprovalCategoryKey, PendingApproval[]> = {
      writes: [],
      deletes: [],
      git: [],
      exec: [],
      read: [],
      notebook: [],
      other: []
    }

    for (const approval of approvals) {
      groups[getToolCategory(approval.toolName)].push(approval)
    }

    const result: ApprovalCategory[] = []

    if (groups.writes.length) {
      result.push({
        key: "writes",
        label: t("fileChanges", "File changes"),
        icon: FileEdit,
        color: "text-primary",
        approvals: groups.writes
      })
    }
    if (groups.deletes.length) {
      result.push({
        key: "deletes",
        label: t("deletions", "Deletions"),
        icon: Trash2,
        color: "text-danger",
        approvals: groups.deletes
      })
    }
    if (groups.git.length) {
      result.push({
        key: "git",
        label: t("gitOperations", "Git operations"),
        icon: GitCommit,
        color: "text-primary",
        approvals: groups.git
      })
    }
    if (groups.exec.length) {
      result.push({
        key: "exec",
        label: t("commands", "Commands"),
        icon: Terminal,
        color: "text-accent",
        approvals: groups.exec
      })
    }

    if (groups.read.length) {
      result.push({
        key: "read",
        label: t("fileAccess", "File access"),
        icon: Eye,
        color: "text-primary",
        approvals: groups.read
      })
    }

    if (groups.notebook.length) {
      result.push({
        key: "notebook",
        label: t("notebookEdits", "Notebook edits"),
        icon: BookText,
        color: "text-success",
        approvals: groups.notebook
      })
    }

    if (groups.other.length) {
      result.push({
        key: "other",
        label: t("otherOperations", "Other operations"),
        icon: FileEdit,
        color: "text-text-subtle",
        approvals: groups.other
      })
    }

    return result
  }, [approvals, t])
  const pendingApprovals = useMemo(
    () => approvals.filter(approval => approval.status === "pending"),
    [approvals]
  )
  const allIds = useMemo(
    () => pendingApprovals.map(approval => approval.toolCallId),
    [pendingApprovals]
  )
  const pendingCount = pendingApprovals.length
  const banner = useRef<HTMLDivElement>(null)
  const keyboardAction = useRef<{
    id: string
    index: number
    action: "approve" | "reject"
    source: HTMLElement
  } | null>(null)

  const resolveOne = (
    event: MouseEvent<HTMLElement>, id: string, index: number, action: "approve" | "reject"
  ) => {
    keyboardAction.current = event.detail === 0 && document.activeElement === event.currentTarget
      ? { id, index, action, source: event.currentTarget } : null
    if (action === "approve") onApprove([id])
    else onReject([id])
  }

  useLayoutEffect(() => {
    const request = keyboardAction.current
    if (!request || pendingApprovals.some(item => item.toolCallId === request.id)) return
    keyboardAction.current = null
    if (document.activeElement !== document.body && document.activeElement !== request.source) return
    const buttons = banner.current?.querySelectorAll<HTMLButtonElement>(`[data-approval-action="${request.action}"]`)
    const next = buttons?.[Math.min(request.index, buttons.length - 1)]
    if (next) next.focus()
    else onLastApprovalResolved?.()
  }, [pendingApprovals, onLastApprovalResolved])

  // Confirm before rejecting all pending actions
  const handleRejectAll = useCallback(() => {
    Modal.confirm({
      title: t("confirmRejectAllTitle", "Reject all pending actions?"),
      content: t(
        "confirmRejectAllContent",
        "This will cancel all {{count}} pending operations. This action cannot be undone.",
        { count: pendingCount }
      ),
      okText: t("rejectAll", "Reject All"),
      okButtonProps: { danger: true },
      cancelText: t("cancel", "Cancel"),
      onOk: () => onReject(allIds)
    })
  }, [t, pendingCount, onReject, allIds])

  // Nothing to approve
  if (approvals.length === 0) {
    return null
  }

  return (
    <div
      ref={banner}
      className={`border-t border-warn/30 bg-warn/10 ${className}`}
      role="region"
      aria-label={t("pendingApprovalsRegion", "Pending approvals requiring your action")}
      aria-expanded={expanded}
    >
      {/* Collapsed view */}
      <div className="flex items-center justify-between px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="rounded-full bg-warn/10 p-1.5">
            <AlertTriangle className="size-4 text-warn" />
          </div>

          <div className="flex items-center gap-2">
            <span
              className="font-medium text-warn"
              aria-live="polite"
              aria-atomic="true"
            >
              {pendingCount} {pendingCount === 1 ? t("actionPending", "action pending") : t("actionsPending", "actions pending")}
            </span>

            {/* Category badges */}
            <div className="flex items-center gap-1.5">
              {categories.map((cat, idx) => {
                const Icon = cat.icon
                const tooltipLabel =
                  typeof cat.label === "string"
                    ? cat.label.toLowerCase()
                    : String(cat.label).toLowerCase()
                return (
                  <Tooltip key={idx} title={`${cat.approvals.length} ${tooltipLabel}`}>
                    <span className={`flex items-center gap-1 rounded-full bg-surface px-2 py-0.5 text-xs ${cat.color}`}>
                      <Icon className="size-3" />
                      {cat.approvals.length}
                    </span>
                  </Tooltip>
                )
              })}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {onViewDetails && (
            <Button
              size="small"
              icon={<Eye className="size-3.5" />}
              onClick={onViewDetails}
            >
              {t("viewDetails", "View Details")}
            </Button>
          )}

          <Button
            size="small"
            type="primary"
            icon={<Check className="size-3.5" />}
            onClick={() => onApprove(allIds)}
            className="border-success bg-success hover:bg-success"
          >
            {t("approveAll", "Approve All")}
          </Button>

          <Button
            size="small"
            danger
            icon={<X className="size-3.5" />}
            onClick={handleRejectAll}
          >
            {t("rejectAll", "Reject All")}
          </Button>

          {onToggleExpanded && (
            <Button
              size="small"
              type="text"
              onClick={onToggleExpanded}
              aria-expanded={expanded}
              aria-label={expanded
                ? t("collapseApprovals", "Collapse approval details")
                : t("expandApprovals", "Expand approval details")
              }
              icon={<ChevronUp className={`size-4 text-warn transition-transform ${expanded ? "" : "rotate-180"}`} />}
            />
          )}
        </div>
      </div>

      {/* Expanded view with individual items */}
      {expanded && (
        <div className="max-h-48 space-y-2 overflow-y-auto border-t border-warn/30 px-4 py-2">
          {pendingApprovals.map((approval, index) => {
            const Icon = getToolIcon(approval.toolName)
            const isRisky = approval.tier === "individual"

            return (
              <div
                key={approval.toolCallId}
                className={`flex items-center justify-between rounded-lg px-3 py-2 ${
                  isRisky
                    ? "border border-danger/30 bg-danger/10"
                    : "border border-border bg-surface"
                }`}
              >
                <div className="flex items-center gap-3 min-w-0 flex-1">
                  <Icon className={`size-4 flex-shrink-0 ${isRisky ? "text-danger" : "text-text-subtle"}`} />

                  <div className="min-w-0 flex-1">
                    <div className="font-medium text-sm truncate">
                      {approval.toolName}
                    </div>
                    <div className="truncate text-xs text-text-subtle">
                      {formatApprovalArgs(approval, t)}
                    </div>
                  </div>

                  {isRisky && (
                    <Tooltip
                      title={t(
                        "riskyOperationTooltip",
                        "This operation is potentially destructive and requires individual approval for safety."
                      )}
                    >
                      <span className="cursor-help rounded bg-danger/10 px-1.5 py-0.5 text-xs font-medium text-danger">
                        {t("requiresApproval", "Requires approval")}
                      </span>
                    </Tooltip>
                  )}
                </div>

                <div className="flex items-center gap-1 ml-2">
                  <Tooltip title={t("approve", "Approve")}>
                    <Button
                      size="small"
                      type="text"
                      data-approval-action="approve"
                      onClick={event => resolveOne(event, approval.toolCallId, index, "approve")}
                      aria-label={t("approve", "Approve")}
                      icon={<Check className="size-4 text-success" />}
                      className="hover:bg-success/10"
                    />
                  </Tooltip>
                  <Tooltip title={t("reject", "Reject")}>
                    <Button
                      size="small"
                      type="text"
                      data-approval-action="reject"
                      onClick={event => resolveOne(event, approval.toolCallId, index, "reject")}
                      aria-label={t("reject", "Reject")}
                      icon={<X className="size-4 text-danger" />}
                      className="hover:bg-danger/10"
                    />
                  </Tooltip>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

/**
 * Format approval arguments for display
 */
function formatApprovalArgs(
  approval: PendingApproval,
  t: (key: string, fallback: string) => string
): string {
  const args = approval.args ?? {}

  switch (approval.toolName) {
    case "fs.write":
      return String(args.path ?? "")
    case "fs.apply_patch":
      return t("applyPatch", "Apply patch")
    case "fs.mkdir":
      return String(args.path ?? "")
    case "fs.delete":
      return `${args.path ?? ""}${
        args.recursive ? ` ${t("recursive", "(recursive)")}` : ""
      }`
    case "git.add":
      return Array.isArray(args.paths) ? args.paths.join(", ") : ""
    case "git.commit":
      return typeof args.message === "string"
        ? `"${args.message.substring(0, 40)}${args.message.length > 40 ? "..." : ""}"`
        : ""
    case "exec.run":
      return args.command_id ?? ""
    default:
      try {
        const jsonStr = JSON.stringify(args)
        return jsonStr.length > 50 ? `${jsonStr.substring(0, 50)}...` : jsonStr
      } catch {
        return t("complexArguments", "[Complex arguments]")
      }
  }
}

export default ApprovalBanner
