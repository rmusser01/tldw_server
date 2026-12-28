import React, { useCallback, useEffect, useRef, useState } from "react"
import { Button, Radio, Select, Spin } from "antd"
import DOMPurify from "dompurify"
import { marked } from "marked"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives/Alert"
import {
  flowCheckWatchlistTemplateSections,
  previewWatchlistTemplate,
  type TemplateComposerFlowCheckMode,
  type TemplateComposerFlowIssue,
  type TemplateComposerFlowSection
} from "@/services/watchlists"
import { trackWatchlistsPreventionTelemetry } from "@/utils/watchlists-prevention-telemetry"
import { mapWatchlistsError } from "../shared/watchlists-error"
import { FlowCheckDiffPanel } from "./FlowCheckDiffPanel"

export const SAMPLE_PREVIEW_RUN_ID = -1

export const SAMPLE_WATCHLIST_PREVIEW_CONTEXT = {
  title: "Weekly AI & Security Briefing",
  generated_at: "May 15, 2026, 8:00 AM",
  item_count: 3,
  has_briefing_summary: true,
  briefing_summary:
    "Three notable developments this week: a new open-weight reasoning release, a critical browser sandbox advisory, and updated enterprise telemetry guidance.",
  has_llm_summaries: true,
  has_groups: true,
  groups: [
    {
      name: "AI Models",
      item_count: 1,
      summary: "Open-weight reasoning models gained faster quantized inference.",
      items: [
        {
          title: "Open-Weight Reasoning Model v2 Released",
          url: "https://example.org/models/v2",
          summary: "Benchmarks show 28% lower latency on local hardware.",
          llm_summary: "New open-weight model improves local reasoning speed by 28%.",
          published_at: "May 14, 2026",
          tags: ["ai", "open-source"]
        }
      ]
    },
    {
      name: "Security Advisories",
      item_count: 2,
      summary: "Patch priority focuses on browser isolation and TLS defaults.",
      items: [
        {
          title: "Browser Sandbox Escape Patch Issued",
          url: "https://example.org/security/sandbox-patch",
          summary: "Vendors shipped an emergency patch addressing CVE-2026-1042.",
          llm_summary: "Emergency browser update closes an actively reported sandbox bypass.",
          published_at: "May 15, 2026",
          tags: ["security", "cve"]
        },
        {
          title: "Updated TLS 1.3 Deployment Checklist",
          url: "https://example.org/security/tls-checklist",
          summary: "Guidance deprecates legacy cipher suites for edge proxies.",
          llm_summary: "New checklist recommends disabling legacy cipher fallbacks.",
          published_at: "May 13, 2026",
          tags: ["security", "infrastructure"]
        }
      ]
    }
  ],
  items: [
    {
      title: "Open-Weight Reasoning Model v2 Released",
      url: "https://example.org/models/v2",
      summary: "Benchmarks show 28% lower latency on local hardware.",
      llm_summary: "New open-weight model improves local reasoning speed by 28%.",
      published_at: "May 14, 2026",
      tags: ["ai", "open-source"]
    },
    {
      title: "Browser Sandbox Escape Patch Issued",
      url: "https://example.org/security/sandbox-patch",
      summary: "Vendors shipped an emergency patch addressing CVE-2026-1042.",
      llm_summary: "Emergency browser update closes an actively reported sandbox bypass.",
      published_at: "May 15, 2026",
      tags: ["security", "cve"]
    },
    {
      title: "Updated TLS 1.3 Deployment Checklist",
      url: "https://example.org/security/tls-checklist",
      summary: "Guidance deprecates legacy cipher suites for edge proxies.",
      llm_summary: "New checklist recommends disabling legacy cipher fallbacks.",
      published_at: "May 13, 2026",
      tags: ["security", "infrastructure"]
    }
  ]
} as const

const resolvePath = (scope: Record<string, unknown>, expr: string): unknown => {
  const trimmed = expr.trim()
  if (!trimmed) return undefined
  if (
    (trimmed.startsWith("'") && trimmed.endsWith("'")) ||
    (trimmed.startsWith('"') && trimmed.endsWith('"'))
  ) {
    return trimmed.slice(1, -1)
  }
  if (trimmed === "true" || trimmed === "True") return true
  if (trimmed === "false" || trimmed === "False") return false
  const parts = trimmed.split(".")
  let current: unknown = scope
  for (const part of parts) {
    if (current == null || typeof current !== "object") return undefined
    current = (current as Record<string, unknown>)[part]
  }
  return current
}

const applySampleFilter = (baseVal: unknown, rawFilter: string): unknown => {
  const filter = rawFilter.trim()
  if (filter === "length" || filter === "count") {
    if (Array.isArray(baseVal) || typeof baseVal === "string") return baseVal.length
    if (baseVal && typeof baseVal === "object") return Object.keys(baseVal).length
    return 0
  }
  if (filter === "upper") return baseVal == null ? "" : String(baseVal).toUpperCase()
  if (filter === "lower") return baseVal == null ? "" : String(baseVal).toLowerCase()
  if (filter === "trim") return baseVal == null ? "" : String(baseVal).trim()
  if (filter === "first") return Array.isArray(baseVal) ? baseVal[0] : baseVal
  if (filter === "last") return Array.isArray(baseVal) ? baseVal[baseVal.length - 1] : baseVal
  const defaultMatch = /^default\(\s*(['"])(.*?)\1\s*\)$/.exec(filter)
  if (defaultMatch) {
    return baseVal != null && String(baseVal).trim() !== "" ? baseVal : defaultMatch[2]
  }
  const joinMatch = /^join\(\s*(['"])(.*?)\1\s*\)$/.exec(filter)
  if (joinMatch) {
    return Array.isArray(baseVal) ? baseVal.join(joinMatch[2]) : ""
  }
  return baseVal
}

const evaluateSampleExpression = (scope: Record<string, unknown>, rawExpr: string): unknown => {
  const expr = rawExpr.trim()
  // Handle simple chained filters like `items | length`, `x | default('foo')`, `tags | join(", ")`
  const pipeIndex = expr.indexOf("|")
  if (pipeIndex !== -1) {
    const lhs = expr.slice(0, pipeIndex).trim()
    const filterChain = expr.slice(pipeIndex + 1).split("|")
    let current = evaluateSampleExpression(scope, lhs)
    for (const filter of filterChain) {
      current = applySampleFilter(current, filter)
    }
    return current
  }
  // Handle `a or b or ''`
  if (/\s+or\s+/.test(expr)) {
    const branches = expr.split(/\s+or\s+/)
    for (const branch of branches) {
      const value = evaluateSampleExpression(scope, branch)
      if (value != null && value !== "" && value !== false) {
        return value
      }
    }
    return ""
  }
  return resolvePath(scope, expr)
}

const isTruthy = (value: unknown): boolean => {
  if (Array.isArray(value)) return value.length > 0
  return Boolean(value)
}

/**
 * Lightweight deterministic Jinja2 subset renderer used exclusively for
 * built-in sample-data preview before the user has any completed runs.
 */
export const renderSampleJinjaTemplate = (
  template: string,
  scope: Record<string, unknown> = SAMPLE_WATCHLIST_PREVIEW_CONTEXT as unknown as Record<string, unknown>
): string => {
  // Strip Jinja comments {# ... #}
  let output = String(template || "").replace(/\{#[\s\S]*?#\}/g, "")

  // Resolve innermost {% for var in expr %}...{% endfor %} blocks iteratively
  const forRegex =
    /\{%\s*for\s+([a-zA-Z_]\w*)\s+in\s+([a-zA-Z0-9_.]+)\s*%\}([\s\S]*?)\{%\s*endfor\s*%\}/g
  for (let pass = 0; pass < 4; pass += 1) {
    let changed = false
    output = output.replace(forRegex, (_match, varName: string, iterExpr: string, body: string) => {
      if (body.includes("{% for ")) {
        // Defer outer loop until inner loop resolves
        return _match
      }
      changed = true
      const collection = resolvePath(scope, iterExpr)
      if (!Array.isArray(collection)) return ""
      return collection
        .map((entry) => renderSampleJinjaTemplate(body, { ...scope, [varName]: entry }))
        .join("\n")
    })
    if (!changed) break
  }

  // Resolve {% if ... %}...{% elif ... %}...{% else %}...{% endif %} blocks
  const ifRegex = /\{%\s*if\s+([\s\S]*?)\s*%\}([\s\S]*?)\{%\s*endif\s*%\}/g
  for (let pass = 0; pass < 4; pass += 1) {
    let changed = false
    output = output.replace(ifRegex, (_match, condExpr: string, body: string) => {
      if (body.includes("{% if ")) {
        return _match
      }
      changed = true
      const branchParts = body.split(/(\{%\s*(?:elif\s+[\s\S]*?|else)\s*%\})/)
      const branches: Array<{ cond: string | null; content: string }> = [
        { cond: condExpr.trim(), content: branchParts[0] ?? "" }
      ]
      for (let i = 1; i < branchParts.length; i += 2) {
        const tag = branchParts[i] ?? ""
        const content = branchParts[i + 1] ?? ""
        const elifMatch = /^\{%\s*elif\s+([\s\S]*?)\s*%\}$/.exec(tag)
        branches.push({ cond: elifMatch ? elifMatch[1].trim() : null, content })
      }
      for (const branch of branches) {
        if (branch.cond === null || isTruthy(evaluateSampleExpression(scope, branch.cond))) {
          return renderSampleJinjaTemplate(branch.content, scope)
        }
      }
      return ""
    })
    if (!changed) break
  }

  // Substitute {{ expr }}
  output = output.replace(/\{\{([\s\S]*?)\}\}/g, (_match, expr: string) => {
    const resolved = evaluateSampleExpression(scope, expr)
    if (resolved == null) return ""
    return Array.isArray(resolved) ? resolved.join(", ") : String(resolved)
  })

  return output.trim()
}

interface TemplatePreviewPaneProps {
  content: string
  format: "md" | "html"
  /** Available runs to preview against (id + label) */
  runs?: Array<{ id: number; label: string }>
  selectedRunId?: number
  onSelectedRunIdChange?: (runId?: number) => void
  sections?: TemplateComposerFlowSection[]
  onApplyFlowSections?: (sections: TemplateComposerFlowSection[]) => void
}

export const TemplatePreviewPane: React.FC<TemplatePreviewPaneProps> = ({
  content,
  format,
  runs,
  selectedRunId: controlledRunId,
  onSelectedRunIdChange,
  sections,
  onApplyFlowSections
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [mode, setMode] = useState<"static" | "live">("live")
  const [uncontrolledRunId, setUncontrolledRunId] = useState<number | undefined>(SAMPLE_PREVIEW_RUN_ID)
  const isControlledRun = controlledRunId !== undefined || Boolean(onSelectedRunIdChange)
  const selectedRunId = isControlledRun
    ? (controlledRunId ?? SAMPLE_PREVIEW_RUN_ID)
    : uncontrolledRunId
  const setSelectedRunId = useCallback(
    (nextRunId?: number) => {
      if (onSelectedRunIdChange) {
        onSelectedRunIdChange(nextRunId)
      } else {
        setUncontrolledRunId(nextRunId)
      }
    },
    [onSelectedRunIdChange]
  )

  const [liveRendered, setLiveRendered] = useState("")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [warnings, setWarnings] = useState<string[]>([])
  const [flowMode, setFlowMode] = useState<TemplateComposerFlowCheckMode>("suggest_only")
  const [flowIssues, setFlowIssues] = useState<TemplateComposerFlowIssue[]>([])
  const [flowDiff, setFlowDiff] = useState("")
  const [flowSections, setFlowSections] = useState<TemplateComposerFlowSection[]>([])
  const [flowLoading, setFlowLoading] = useState(false)
  const [flowError, setFlowError] = useState<string | null>(null)
  const preFlowSectionsSnapshotRef = useRef<TemplateComposerFlowSection[] | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const isSampleRun = selectedRunId === SAMPLE_PREVIEW_RUN_ID

  const handleModeChange = (nextMode: "static" | "live") => {
    setMode(nextMode)
    void trackWatchlistsPreventionTelemetry({
      type: "watchlists_template_preview_mode_changed",
      surface: "template_editor",
      mode: nextMode
    })
  }

  // Static preview: render markup locally (no Jinja2 evaluation)
  const staticHtml = React.useMemo(() => {
    if (!content) return ""
    if (format === "md") {
      const rendered = marked.parse(content)
      return DOMPurify.sanitize(String(rendered), { USE_PROFILES: { html: true } })
    }
    return DOMPurify.sanitize(content, { USE_PROFILES: { html: true } })
  }, [content, format])

  // Live preview: debounced server-side render OR local sample render
  const fetchLivePreview = useCallback(async () => {
    if (!selectedRunId || !content.trim()) {
      setLiveRendered("")
      setWarnings([])
      setError(null)
      return
    }
    if (selectedRunId === SAMPLE_PREVIEW_RUN_ID) {
      setLoading(false)
      setError(null)
      setWarnings([])
      setLiveRendered(renderSampleJinjaTemplate(content))
      return
    }

    if (abortRef.current) {
      abortRef.current.abort()
    }
    abortRef.current = new AbortController()

    setLoading(true)
    setError(null)
    try {
      const result = await previewWatchlistTemplate(content, selectedRunId, format, abortRef.current.signal)
      setLiveRendered(result.rendered)
      setWarnings(result.warnings || [])
      setError(null)
      void trackWatchlistsPreventionTelemetry({
        type: "watchlists_template_preview_rendered",
        surface: "template_editor",
        mode: "live",
        status: "success",
        warning_count: Array.isArray(result.warnings) ? result.warnings.length : 0,
        run_id: selectedRunId
      })
    } catch (err: any) {
      if (err?.name === "AbortError") return
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:templates.preview.context", "template preview"),
        fallbackMessage: t("watchlists:templates.preview.error", "Preview failed"),
        operationLabel: t("watchlists:errors.operation.load", "load")
      })
      setError(mapped.description || mapped.title)
      setLiveRendered("")
      setWarnings([])
      void trackWatchlistsPreventionTelemetry({
        type: "watchlists_template_preview_rendered",
        surface: "template_editor",
        mode: "live",
        status: "error",
        warning_count: 0,
        run_id: selectedRunId
      })
    } finally {
      setLoading(false)
    }
  }, [content, selectedRunId, format])

  // Debounce live preview (or render sample data immediately)
  useEffect(() => {
    if (mode !== "live" || !selectedRunId) return
    if (selectedRunId === SAMPLE_PREVIEW_RUN_ID) {
      void fetchLivePreview()
      return
    }
    if (debounceRef.current) clearTimeout(debounceRef.current)
    debounceRef.current = setTimeout(() => {
      void fetchLivePreview()
    }, 500)
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current)
    }
  }, [content, selectedRunId, mode, fetchLivePreview])

  useEffect(() => {
    return () => {
      if (abortRef.current) abortRef.current.abort()
      if (debounceRef.current) clearTimeout(debounceRef.current)
    }
  }, [])

  const runFlowCheck = useCallback(async () => {
    if (!selectedRunId || selectedRunId === SAMPLE_PREVIEW_RUN_ID) {
      return
    }

    const currentSections = Array.isArray(sections)
      ? sections.map((section) => ({ ...section }))
      : []
    preFlowSectionsSnapshotRef.current = currentSections

    setFlowLoading(true)
    setFlowError(null)

    try {
      const result = await flowCheckWatchlistTemplateSections({
        run_id: selectedRunId,
        mode: flowMode,
        sections: currentSections
      })

      setFlowIssues(Array.isArray(result.issues) ? result.issues : [])
      setFlowDiff(String(result.diff || ""))
      setFlowSections(Array.isArray(result.sections) ? result.sections : [])

      if (result.mode === "auto_apply" && Array.isArray(result.sections) && result.sections.length > 0) {
        onApplyFlowSections?.(result.sections)
      }
    } catch (err: any) {
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:templates.preview.flowCheckContext", "template flow check"),
        fallbackMessage: t("watchlists:templates.preview.flowCheckError", "Flow-check failed"),
        operationLabel: t("watchlists:errors.operation.load", "load")
      })
      setFlowError(`${mapped.title} ${mapped.description}`.trim())
      setFlowIssues([])
      setFlowDiff("")
      setFlowSections([])
    } finally {
      setFlowLoading(false)
    }
  }, [flowMode, onApplyFlowSections, sections, selectedRunId, t])

  const acceptFlowDiff = useCallback(
    (_chunkId?: string) => {
      if (flowSections.length > 0) {
        onApplyFlowSections?.(flowSections)
      }
      setFlowDiff("")
      setFlowIssues([])
      setFlowSections([])
      setFlowError(null)
    },
    [flowSections, onApplyFlowSections]
  )

  const rejectFlowDiff = useCallback((_chunkId?: string) => {
    setFlowDiff("")
    setFlowIssues([])
    setFlowSections([])
    setFlowError(null)
  }, [])

  const revertFlowDiff = useCallback(() => {
    if (preFlowSectionsSnapshotRef.current && preFlowSectionsSnapshotRef.current.length > 0) {
      onApplyFlowSections?.(preFlowSectionsSnapshotRef.current)
    }
    preFlowSectionsSnapshotRef.current = null
    setFlowDiff("")
    setFlowIssues([])
    setFlowSections([])
    setFlowError(null)
  }, [onApplyFlowSections])

  const livePreviewHtml = React.useMemo(() => {
    if (!liveRendered) return ""
    if (format === "md") {
      const rendered = marked.parse(liveRendered)
      return DOMPurify.sanitize(String(rendered), { USE_PROFILES: { html: true } })
    }
    return DOMPurify.sanitize(liveRendered, { USE_PROFILES: { html: true } })
  }, [liveRendered, format])

  const hasRuns = Array.isArray(runs) && runs.length > 0
  const runOptions = [
    {
      value: SAMPLE_PREVIEW_RUN_ID,
      label: t("watchlists:templates.preview.sampleDataOption", "Sample briefing data (built-in)")
    },
    ...(runs || []).map((r) => ({
      value: r.id,
      label: r.label
    }))
  ]

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <Radio.Group
          value={mode}
          onChange={(e) => handleModeChange(e.target.value as "static" | "live")}
          size="small"
        >
          <Radio.Button value="static">
            {t("watchlists:templates.preview.mode.static", "Static markup")}
          </Radio.Button>
          <Radio.Button value="live">
            {t("watchlists:templates.preview.mode.live", "Live (render with run data)")}
          </Radio.Button>
        </Radio.Group>

        <Select
          value={selectedRunId}
          aria-label={t("watchlists:templates.preview.runAria", "Preview run or sample data")}
          onChange={(value) => setSelectedRunId(value != null ? Number(value) : undefined)}
          placeholder={t("watchlists:templates.preview.runPlaceholder", "Select a run or sample data…")}
          size="small"
          className="min-w-[220px]"
          allowClear
          options={runOptions}
        />

        {loading && <Spin size="small" />}
      </div>

      <div className="text-xs text-text-muted" data-testid="template-preview-mode-note">
        {mode === "static"
          ? t(
              "watchlists:templates.preview.staticNote",
              "Static preview renders markdown/html locally and does not evaluate Jinja2 control flow."
            )
          : isSampleRun
            ? t(
                "watchlists:templates.preview.sampleNote",
                "Live preview is rendering locally with built-in sample briefing data."
              )
            : t(
                "watchlists:templates.preview.liveNote",
                "Live preview renders with data from a completed run to validate loops, variables, and conditionals."
              )}
      </div>

      {mode === "live" && !hasRuns && !isSampleRun && (
        <Alert
          variant="warning"
          title={t(
            "watchlists:templates.preview.noRunsTitle",
            "No completed runs available for live preview."
          )}
          action={{
            label: t("watchlists:templates.preview.useSampleData", "Preview with sample data"),
            onClick: () => setSelectedRunId(SAMPLE_PREVIEW_RUN_ID)
          }}
        >
          {t(
            "watchlists:templates.preview.noRunsDescription",
            "Run a monitor once from Activity, then return here to preview templates with real data."
          )}
        </Alert>
      )}

      {mode === "live" && hasRuns && !selectedRunId && (
        <Alert
          variant="info"
          title={t(
            "watchlists:templates.preview.selectRunTitle",
            "Select a run to preview the template with real data."
          )}
        />
      )}

      {error && (
        <Alert
          variant="error"
          title={t("watchlists:templates.preview.renderErrorTitle", "Live preview failed")}
        >
          <div>
            <div>
              {t(
                "watchlists:templates.preview.renderErrorHint",
                "Check template syntax or choose another run, then try live preview again."
              )}
            </div>
            <div className="mt-1 text-xs text-text-muted">{error}</div>
          </div>
        </Alert>
      )}

      {warnings.length > 0 && (
        <Alert
          variant="warning"
          title={t("watchlists:templates.preview.renderWarningsTitle", "Render warnings")}
        >
          <ul className="mb-0 pl-4">
            {warnings.map((warning, index) => (
              <li key={`${warning}-${index}`}>{warning}</li>
            ))}
          </ul>
        </Alert>
      )}

      {mode === "static" ? (
        staticHtml ? (
          <div className="p-4 bg-surface rounded-lg border border-border overflow-auto max-h-96">
            <div
              className="prose dark:prose-invert max-w-[68ch]"
              dangerouslySetInnerHTML={{ __html: staticHtml }}
            />
          </div>
        ) : (
          <div className="text-sm text-text-muted p-4">
            {t("watchlists:templates.preview.empty", "Nothing to preview yet.")}
          </div>
        )
      ) : (
        livePreviewHtml ? (
          <div
            className="p-4 bg-surface rounded-lg border border-border overflow-auto max-h-96"
            data-testid="template-preview-live-output"
          >
            <div
              className="prose dark:prose-invert max-w-[68ch]"
              dangerouslySetInnerHTML={{ __html: livePreviewHtml }}
            />
          </div>
        ) : !loading && selectedRunId ? (
          <div className="text-sm text-text-muted p-4">
            {t(
              "watchlists:templates.preview.liveEmpty",
              "No preview content yet. The template will render after a short delay."
            )}
          </div>
        ) : null
      )}

      <div className="rounded-lg border border-border p-3 space-y-2">
        <div className="flex flex-wrap items-center gap-3">
          <div className="text-xs font-medium text-text-muted">
            {t("watchlists:templates.flowCheck.title", "Structural flow-check (heuristic)")}
          </div>
          <Radio.Group
            value={flowMode}
            onChange={(event) => setFlowMode(event.target.value)}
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
          <Button
            size="small"
            onClick={() => void runFlowCheck()}
            loading={flowLoading}
            disabled={!selectedRunId || isSampleRun}
            title={
              !selectedRunId || isSampleRun
                ? t(
                    "watchlists:templates.flowCheck.selectCompletedRunTooltip",
                    "Select a completed run to run structural lint"
                  )
                : undefined
            }
            data-testid="template-flow-check-run"
          >
            {t("watchlists:templates.flowCheck.run", "Run flow-check")}
          </Button>
        </div>

        {(!selectedRunId || isSampleRun) && (
          <div
            className="text-xs text-text-muted"
            data-testid="template-flow-check-sample-hint"
          >
            {t(
              "watchlists:templates.flowCheck.selectCompletedRunTooltip",
              "Select a completed run to run structural lint"
            )}
          </div>
        )}

        {flowError ? <Alert variant="error" title={flowError} /> : null}

        {(flowDiff || flowIssues.length > 0) ? (
          <FlowCheckDiffPanel
            diff={flowDiff}
            mode={flowMode}
            issues={flowIssues}
            showHeader={false}
            onModeChange={setFlowMode}
            onAcceptChunk={() => acceptFlowDiff()}
            onRejectChunk={() => rejectFlowDiff()}
            onRevertAll={() => revertFlowDiff()}
          />
        ) : null}
      </div>
    </div>
  )
}

export default TemplatePreviewPane
