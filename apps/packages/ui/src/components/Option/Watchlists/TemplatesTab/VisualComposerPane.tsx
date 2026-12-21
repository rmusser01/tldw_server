import React from "react"
import { Button, Input, Select, Space, Switch, Tooltip } from "antd"
import { ArrowDown, ArrowUp } from "lucide-react"
import { useTranslation } from "react-i18next"

import { Alert } from "@/components/ui/primitives/Alert"
import type { TemplateComposerSectionResult } from "@/services/watchlists"

import {
  CORE_BLOCK_DEFINITIONS,
  createComposerNode,
  getComposerBlockLabel,
  type ComposerAst,
  type ComposerNode,
  type ComposerNodeType,
  isPromptCapableBlock
} from "./composer-types"

interface VisualComposerPaneProps {
  ast: ComposerAst
  onChange: (nextAst: ComposerAst) => void
  format?: "md" | "html"
  runs?: Array<{ id: number; label: string }>
  selectedRunId?: number
  onSelectedRunIdChange?: (runId?: number) => void
  onGenerateSection?: (input: {
    run_id: number
    block_id: string
    prompt: string
    input_scope: "all_items" | "top_items" | "selected_items"
    style?: string
    length_target: "short" | "medium" | "long"
  }) => Promise<TemplateComposerSectionResult>
}

type GenerateState = {
  loading: boolean
  error?: string
  warnings?: string[]
}

const DEFAULT_PROMPT_BY_BLOCK: Record<ComposerNodeType, string> = {
  HeaderBlock: "",
  IntroSummaryBlock: "Write a concise intro in 2-3 sentences.",
  ItemLoopBlock: "Refine each item summary for readability and flow.",
  GroupSectionBlock: "Generate section transitions between grouped topics.",
  CtaFooterBlock: "Draft a short call-to-action closing paragraph.",
  FinalFlowCheckBlock: "Ensure the complete draft flows naturally end-to-end.",
  RawCodeBlock: ""
}

const readConfigString = (node: ComposerNode, key: string, fallback = ""): string => {
  const value = node.config?.[key]
  return typeof value === "string" ? value : fallback
}

const withUpdatedNode = (
  nodes: ComposerNode[],
  nodeId: string,
  updater: (node: ComposerNode) => ComposerNode
): ComposerNode[] => nodes.map((node) => (node.id === nodeId ? updater(node) : node))

export const VisualComposerPane: React.FC<VisualComposerPaneProps> = ({
  ast,
  onChange,
  format = "md",
  runs = [],
  selectedRunId,
  onSelectedRunIdChange,
  onGenerateSection
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [generateState, setGenerateState] = React.useState<Record<string, GenerateState>>({})

  const nodes = Array.isArray(ast?.nodes) ? ast.nodes : []

  const getBlockLabel = (type: ComposerNodeType): string =>
    t(`watchlists:templates.visual.blocks.${type}`, getComposerBlockLabel(type))

  const pushNode = (type: ComposerNodeType) => {
    const existingIds = new Set(nodes.map((node) => node.id))
    onChange({
      ...ast,
      nodes: [...nodes, createComposerNode(type, undefined, existingIds, format)]
    })
  }

  const removeNode = (nodeId: string) => {
    onChange({
      ...ast,
      nodes: nodes.filter((node) => node.id !== nodeId)
    })
  }

  const moveNode = (index: number, direction: -1 | 1) => {
    const targetIndex = index + direction
    if (targetIndex < 0 || targetIndex >= nodes.length) return
    const nextNodes = [...nodes]
    const [moved] = nextNodes.splice(index, 1)
    nextNodes.splice(targetIndex, 0, moved)
    onChange({
      ...ast,
      nodes: nextNodes
    })
  }

  const toggleNodeEnabled = (nodeId: string, enabled: boolean) => {
    onChange({
      ...ast,
      nodes: withUpdatedNode(nodes, nodeId, (node) => ({ ...node, enabled }))
    })
  }

  const updateNodeSource = (nodeId: string, source: string) => {
    onChange({
      ...ast,
      nodes: withUpdatedNode(nodes, nodeId, (node) => ({ ...node, source }))
    })
  }

  const updateNodeConfig = (nodeId: string, key: string, value: string) => {
    onChange({
      ...ast,
      nodes: withUpdatedNode(nodes, nodeId, (node) => ({
        ...node,
        config: { ...(node.config || {}), [key]: value }
      }))
    })
  }

  const runSectionGeneration = async (node: ComposerNode) => {
    if (!onGenerateSection || !selectedRunId) return

    const prompt =
      readConfigString(node, "prompt", DEFAULT_PROMPT_BY_BLOCK[node.type]).trim() ||
      DEFAULT_PROMPT_BY_BLOCK[node.type]
    if (!prompt.trim()) return

    const style = readConfigString(node, "style", "").trim()
    const lengthTarget = (readConfigString(node, "length_target", "medium") || "medium") as
      | "short"
      | "medium"
      | "long"

    setGenerateState((previous) => ({
      ...previous,
      [node.id]: { loading: true }
    }))

    try {
      const result = await onGenerateSection({
        run_id: selectedRunId,
        block_id: node.id,
        prompt,
        input_scope: "all_items",
        style: style || undefined,
        length_target: lengthTarget
      })

      onChange({
        ...ast,
        nodes: withUpdatedNode(nodes, node.id, (existing) => ({
          ...existing,
          source: result.content,
          config: {
            ...(existing.config || {}),
            prompt,
            style,
            length_target: lengthTarget
          }
        }))
      })

      setGenerateState((previous) => ({
        ...previous,
        [node.id]: {
          loading: false,
          warnings: Array.isArray(result.warnings) ? result.warnings : []
        }
      }))
    } catch (error: unknown) {
      setGenerateState((previous) => ({
        ...previous,
        [node.id]: {
          loading: false,
          error:
            error instanceof Error
              ? error.message
              : t("watchlists:templates.visual.generateFailed", "Section generation failed")
        }
      }))
    }
  }

  return (
    <div className="space-y-3" data-testid="visual-composer-pane">
      <div className="rounded-lg border border-border p-3">
        <div className="mb-2 text-xs font-medium text-text-muted">
          {t("watchlists:templates.visual.title", "Visual block composer")}
        </div>
        <Space size={8} wrap>
          {CORE_BLOCK_DEFINITIONS.map((definition) => (
            <Button
              key={definition.type}
              size="small"
              onClick={() => pushNode(definition.type)}
              data-testid={`visual-add-${definition.type}`}
            >
              {t("watchlists:templates.visual.addBlock", "Add {{label}}", {
                label: getBlockLabel(definition.type)
              })}
            </Button>
          ))}
          <Button
            size="small"
            onClick={() => pushNode("RawCodeBlock")}
            data-testid="visual-add-raw-code"
          >
            {t("watchlists:templates.visual.addRawCode", "Add Raw Code")}
          </Button>
        </Space>
      </div>

      {onGenerateSection ? (
        <div className="rounded-lg border border-border p-3 space-y-1.5">
          <div className="text-xs font-medium text-text-muted">
            {t("watchlists:templates.visual.sectionGeneration", "Run-backed section draft (deterministic)")}
          </div>
          <Select
            value={selectedRunId}
            aria-label={t("watchlists:templates.visual.selectRunPlaceholder", "Select run for section draft")}
            onChange={(value) => onSelectedRunIdChange?.(value ? Number(value) : undefined)}
            placeholder={t(
              "watchlists:templates.visual.selectRunPlaceholder",
              "Select run for section draft"
            )}
            className="min-w-[220px]"
            options={runs.map((run) => ({ value: run.id, label: run.label }))}
            allowClear
          />
        </div>
      ) : null}

      {nodes.length === 0 ? (
        <Alert
          variant="info"
          aria-live="off"
          title={t("watchlists:templates.visual.emptyTitle", "No visual blocks yet")}
        >
          {t(
            "watchlists:templates.visual.emptyDescription",
            "Add blocks above to start building this template."
          )}
        </Alert>
      ) : null}

      {nodes.map((node, index) => {
        const state = generateState[node.id]
        const label = getBlockLabel(node.type)
        const isEnabled = node.enabled !== false
        const prompt = readConfigString(node, "prompt", DEFAULT_PROMPT_BY_BLOCK[node.type])
        const style = readConfigString(node, "style", "")
        const lengthTarget =
          (readConfigString(node, "length_target", "medium") || "medium") as "short" | "medium" | "long"

        const generateButton = (
          <Button
            size="small"
            onClick={() => runSectionGeneration(node)}
            loading={Boolean(state?.loading)}
            disabled={!selectedRunId || !isEnabled}
            data-testid={`visual-generate-${node.id}`}
          >
            {t("watchlists:templates.visual.generateSection", "Draft section from run")}
          </Button>
        )

        return (
          <div
            key={node.id}
            className={`rounded-lg border border-border p-3 space-y-2 ${isEnabled ? "" : "opacity-65"}`}
            data-testid={`visual-block-${node.id}`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="text-xs font-medium text-text">{label}</span>
                {!isEnabled && (
                  <span className="text-[11px] text-text-muted">
                    ({t("watchlists:templates.visual.disabled", "Disabled")})
                  </span>
                )}
              </div>
              <Space size={6} wrap>
                <Switch
                  size="small"
                  checked={isEnabled}
                  onChange={(checked) => toggleNodeEnabled(node.id, checked)}
                  aria-label={t("watchlists:templates.visual.toggleBlock", "Enable {{label}} block", {
                    label
                  })}
                  data-testid={`visual-toggle-${node.id}`}
                />
                <Button
                  size="small"
                  icon={<ArrowUp className="h-3.5 w-3.5" aria-hidden />}
                  disabled={index === 0}
                  onClick={() => moveNode(index, -1)}
                  aria-label={t("watchlists:templates.visual.moveUp", "Move {{label}} up", {
                    label
                  })}
                  data-testid={`visual-move-up-${node.id}`}
                />
                <Button
                  size="small"
                  icon={<ArrowDown className="h-3.5 w-3.5" aria-hidden />}
                  disabled={index === nodes.length - 1}
                  onClick={() => moveNode(index, 1)}
                  aria-label={t("watchlists:templates.visual.moveDown", "Move {{label}} down", {
                    label
                  })}
                  data-testid={`visual-move-down-${node.id}`}
                />
                <Button
                  danger
                  size="small"
                  onClick={() => removeNode(node.id)}
                  aria-label={t("watchlists:templates.visual.removeBlockAria", "Remove {{label}} block", {
                    label
                  })}
                  data-testid={`visual-remove-${node.id}`}
                >
                  {t("common:remove", "Remove")}
                </Button>
              </Space>
            </div>

            {isPromptCapableBlock(node.type) ? (
              <div className="grid grid-cols-1 gap-2 md:grid-cols-[1fr_180px_140px]">
                <Input
                  value={prompt}
                  aria-label={t("watchlists:templates.visual.promptAria", "{{label}} prompt", { label })}
                  onChange={(event) => updateNodeConfig(node.id, "prompt", event.currentTarget.value)}
                  placeholder={t(
                    "watchlists:templates.visual.promptPlaceholder",
                    "Inline prompt for this section"
                  )}
                />
                <Input
                  value={style}
                  aria-label={t("watchlists:templates.visual.styleAria", "{{label}} style hint", { label })}
                  onChange={(event) => updateNodeConfig(node.id, "style", event.currentTarget.value)}
                  placeholder={t("watchlists:templates.visual.stylePlaceholder", "Style hint")}
                />
                <Select
                  value={lengthTarget}
                  aria-label={t("watchlists:templates.visual.lengthAria", "{{label}} length", { label })}
                  onChange={(value) => updateNodeConfig(node.id, "length_target", String(value))}
                  options={[
                    { value: "short", label: t("watchlists:templates.visual.length.short", "Short") },
                    { value: "medium", label: t("watchlists:templates.visual.length.medium", "Medium") },
                    { value: "long", label: t("watchlists:templates.visual.length.long", "Long") }
                  ]}
                />
              </div>
            ) : null}

            <Input.TextArea
              value={node.source}
              rows={6}
              aria-label={t("watchlists:templates.visual.sourceAria", "{{label}} content source", { label })}
              onChange={(event) => updateNodeSource(node.id, event.currentTarget.value)}
              placeholder={t(
                "watchlists:templates.visual.sourcePlaceholder",
                "Block content/Jinja source"
              )}
            />

            {onGenerateSection && isPromptCapableBlock(node.type) ? (
              <div className="space-y-1">
                {!selectedRunId ? (
                  <Tooltip
                    title={t(
                      "watchlists:templates.visual.generateDisabledHint",
                      "Select a completed run above to draft this section from run items."
                    )}
                  >
                    <span className="inline-block">{generateButton}</span>
                  </Tooltip>
                ) : (
                  generateButton
                )}
                {state?.error ? (
                  <Alert variant="error" title={state.error} />
                ) : null}
                {state?.warnings?.length ? (
                  <Alert variant="warning" title={state.warnings.join("; ")} />
                ) : null}
              </div>
            ) : null}
          </div>
        )
      })}
    </div>
  )
}

export default VisualComposerPane
