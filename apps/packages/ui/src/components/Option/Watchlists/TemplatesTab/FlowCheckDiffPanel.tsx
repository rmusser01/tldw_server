import React from "react"
import { Button, Radio, Space } from "antd"
import { useTranslation } from "react-i18next"

import { Alert } from "@/components/ui/primitives"
import type { TemplateComposerFlowCheckMode, TemplateComposerFlowIssue } from "@/services/watchlists"

interface FlowCheckDiffPanelProps {
  diff: string
  mode?: TemplateComposerFlowCheckMode
  issues?: TemplateComposerFlowIssue[]
  showHeader?: boolean
  onModeChange?: (mode: TemplateComposerFlowCheckMode) => void
  onAcceptChunk: (chunkId: string) => void
  onRejectChunk: (chunkId: string) => void
  onRevertAll?: () => void
}

export const FlowCheckDiffPanel: React.FC<FlowCheckDiffPanelProps> = ({
  diff,
  mode = "suggest_only",
  issues = [],
  showHeader = true,
  onModeChange,
  onAcceptChunk,
  onRejectChunk,
  onRevertAll
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const trimmedDiff = String(diff || "").trim()

  return (
    <div className="space-y-3 rounded-lg border border-border p-3" data-testid="flow-check-diff-panel">
      {showHeader ? (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-medium text-text-muted">
            {t("watchlists:templates.flowCheck.title", "Final flow-check")}
          </div>
          <Radio.Group
            value={mode}
            onChange={(event) => onModeChange?.(event.target.value as TemplateComposerFlowCheckMode)}
            size="small"
            optionType="button"
          >
            <Radio.Button value="suggest_only">
              {t("watchlists:templates.flowCheck.suggestOnly", "Suggest only")}
            </Radio.Button>
            <Radio.Button value="auto_apply">
              {t("watchlists:templates.flowCheck.autoApply", "Auto apply")}
            </Radio.Button>
          </Radio.Group>
        </div>
      ) : null}

      {issues.length > 0 ? (
        <Alert
          variant="warning"
          title={t("watchlists:templates.flowCheck.issuesTitle", "Flow issues")}
        >
          <ul className="list-inside list-disc">
            {issues.map((issue, index) => (
              <li key={`${issue.section_id ?? "flow-issue"}-${index}`}>
                {issue.message}
              </li>
            ))}
          </ul>
        </Alert>
      ) : null}

      {trimmedDiff ? (
        <pre
          className="max-h-64 overflow-auto rounded bg-surface p-3 text-xs leading-5 font-mono"
          role="region"
          aria-label={t("watchlists:templates.flowCheck.diffAria", "Template flow-check diff")}
        >
          {trimmedDiff.split("\n").map((line, index) => {
            const isAdded = line.startsWith("+") && !line.startsWith("+++")
            const isRemoved = line.startsWith("-") && !line.startsWith("---")
            const isHunk = line.startsWith("@@")
            const isHeader = line.startsWith("---") || line.startsWith("+++")
            const lineClass = isAdded
              ? "block bg-success/10 text-success px-1 rounded-sm"
              : isRemoved
                ? "block bg-danger/10 text-danger px-1 rounded-sm"
                : isHunk
                  ? "block text-primary font-medium px-1"
                  : isHeader
                    ? "block text-text-muted font-medium px-1"
                    : "block px-1"
            return (
              <span
                key={`${index}-${line.slice(0, 16)}`}
                className={lineClass}
                data-diff-line={isAdded ? "added" : isRemoved ? "removed" : isHunk ? "hunk" : "context"}
              >
                {line || " "}
              </span>
            )
          })}
        </pre>
      ) : (
        <Alert
          variant="info"
          title={t("watchlists:templates.flowCheck.noDiffTitle", "No diff available yet")}
        >
          {t(
            "watchlists:templates.flowCheck.noDiffDescription",
            "Run flow-check to generate suggestions."
          )}
        </Alert>
      )}

      <Space size={8}>
        <Button type="primary" onClick={() => onAcceptChunk("all")}>
          {t("watchlists:templates.flowCheck.accept", "Accept")}
        </Button>
        <Button onClick={() => onRejectChunk("all")}>
          {t("watchlists:templates.flowCheck.reject", "Reject")}
        </Button>
        {onRevertAll ? (
          <Button onClick={onRevertAll}>
            {t("watchlists:templates.flowCheck.revert", "Revert")}
          </Button>
        ) : null}
      </Space>
    </div>
  )
}

export default FlowCheckDiffPanel
