import React, { useEffect, useMemo, useRef, useState } from "react"
import { Segmented, Select } from "antd"
import { Sparkles } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives"
import { PromptAssistPanel } from "@/components/Common/PromptAssist/PromptAssistPanel"
import { usePromptAssist } from "@/components/Common/PromptAssist/usePromptAssist"
import type { PromptTargetAdapter } from "@/components/Common/PromptAssist/usePromptAssist"
import {
  fetchPromptCapabilities,
  type PromptCapabilities
} from "@/services/prompts-api"
import { getLlmProviders } from "@/services/prompt-studio"
import {
  normalizeExecuteProvidersCatalog,
  getExecuteProviderOptions,
  getExecuteModelOptions,
  getExecuteDefaultProvider,
  getExecuteDefaultModel
} from "./Studio/Prompts/execute-playground-provider-utils"

type PromptEditorAssistTabProps = {
  open: boolean
  systemPrompt: string
  userPrompt: string
  onApplySystemPrompt: (nextText: string) => void
  onApplyUserPrompt: (nextText: string) => void
  initialTarget?: "system" | "user_message"
  contextKey: string
}

export const PromptEditorAssistTab: React.FC<PromptEditorAssistTabProps> = ({
  open,
  systemPrompt,
  userPrompt,
  onApplySystemPrompt,
  onApplyUserPrompt,
  initialTarget = "system",
  contextKey
}) => {
  const { t } = useTranslation(["settings", "common"])
  const [target, setTarget] = useState<"system" | "user_message">(initialTarget)
  const revisionRef = useRef(0)
  const textRef = useRef(target === "system" ? systemPrompt : userPrompt)

  useEffect(() => {
    setTarget(initialTarget)
  }, [initialTarget])

  const currentText = target === "system" ? systemPrompt : userPrompt
  useEffect(() => {
    if (textRef.current !== currentText) {
      textRef.current = currentText
      revisionRef.current += 1
    }
  }, [currentText])

  const [capabilities, setCapabilities] = useState<PromptCapabilities | null>(null)
  const [providersData, setProvidersData] = useState<unknown>(null)

  useEffect(() => {
    if (!open) return
    let cancelled = false
    fetchPromptCapabilities()
      .then((res) => {
        if (!cancelled) setCapabilities(res)
      })
      .catch(() => {
        if (!cancelled) setCapabilities(null)
      })
    getLlmProviders()
      .then((res) => {
        if (!cancelled) setProvidersData(res)
      })
      .catch(() => {
        if (!cancelled) setProvidersData(null)
      })
    return () => {
      cancelled = true
    }
  }, [open])

  const catalog = useMemo(
    () => normalizeExecuteProvidersCatalog((providersData as any)?.data ?? providersData),
    [providersData]
  )
  const [selectedProvider, setSelectedProvider] = useState<string | undefined>(undefined)
  const [selectedModel, setSelectedModel] = useState<string | undefined>(undefined)

  const effectiveProvider = selectedProvider || getExecuteDefaultProvider(catalog) || undefined
  const effectiveModel = selectedModel || getExecuteDefaultModel(catalog, effectiveProvider) || undefined
  const providerOptions = useMemo(() => getExecuteProviderOptions(catalog), [catalog])
  const modelOptions = useMemo(
    () => getExecuteModelOptions(catalog, effectiveProvider),
    [catalog, effectiveProvider]
  )

  const selectedModelRef = useRef(effectiveModel)
  const selectedProviderRef = useRef(effectiveProvider)
  useEffect(() => {
    selectedModelRef.current = effectiveModel
    selectedProviderRef.current = effectiveProvider
  }, [effectiveModel, effectiveProvider])

  const adapter = useMemo<PromptTargetAdapter>(
    () => ({
      target,
      read: () => textRef.current,
      readRevision: () => String(revisionRef.current),
      apply: (candidate: string) => {
        textRef.current = candidate
        revisionRef.current += 1
        if (target === "system") {
          onApplySystemPrompt(candidate)
        } else {
          onApplyUserPrompt(candidate)
        }
      },
      captureUndo: () => textRef.current,
      restoreUndo: (snapshot: unknown) => {
        const previous = typeof snapshot === "string" ? snapshot : ""
        textRef.current = previous
        revisionRef.current += 1
        if (target === "system") {
          onApplySystemPrompt(previous)
        } else {
          onApplyUserPrompt(previous)
        }
      }
    }),
    [target, onApplySystemPrompt, onApplyUserPrompt]
  )

  const assist = usePromptAssist({
    adapter,
    readActiveRoute: () => ({
      selected_model: selectedModelRef.current || "",
      api_provider: selectedProviderRef.current || undefined
    }),
    limits:
      capabilities?.prompt_improvement_v1.supported === true
        ? capabilities.prompt_improvement_v1.limits
        : null,
    contextKey: `${contextKey}:${target}`,
    surfaceOpen: open
  })

  const supported = capabilities?.prompt_improvement_v1.supported === true
  const hasDraft = currentText.trim().length > 0
  const hasModel = Boolean(effectiveModel?.trim())
  const canRun = supported && hasDraft && hasModel && assist.state.status !== "analyzing"

  return (
    <div
      className="flex h-full flex-col gap-4 overflow-y-auto p-4"
      data-testid="prompt-editor-assist-tab"
    >
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-text">
            <Sparkles className="size-4 text-primary-text" />
            {t("common:promptAssist.title", "Improve prompt")}
          </span>
          <Segmented
            size="small"
            value={target}
            onChange={(val) => setTarget(val as "system" | "user_message")}
            options={[
              {
                label: t("managePrompts.form.systemPrompt.shortLabel", {
                  defaultValue: "System"
                }),
                value: "system"
              },
              {
                label: t("managePrompts.form.userPrompt.shortLabel", {
                  defaultValue: "User"
                }),
                value: "user_message"
              }
            ]}
          />
        </div>
        <p className="text-xs text-text-muted">
          {t("managePrompts.assist.description", {
            defaultValue:
              "Critique clarity, edge cases, and structure while preserving {{variables}} and formatting tags."
          })}
        </p>
      </div>

      {!supported && (
        <Alert
          variant="info"
          title={t("managePrompts.assist.unavailableTitle", {
            defaultValue: "Connect to server for AI prompt improvement"
          })}
        >
          {t("managePrompts.assist.unavailableDesc", {
            defaultValue:
              "AI prompt improvement uses POST /api/v1/prompts/improve and requires a connected server with a configured LLM provider."
          })}
        </Alert>
      )}

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <Select
          size="small"
          aria-label="Provider"
          placeholder="Select provider"
          allowClear
          value={effectiveProvider}
          onChange={(val) => {
            setSelectedProvider(val)
            setSelectedModel(undefined)
          }}
          options={providerOptions}
          data-testid="prompt-assist-provider-select"
        />
        <Select
          size="small"
          aria-label="Model"
          placeholder="Select model"
          allowClear
          showSearch
          value={effectiveModel}
          onChange={(val) => setSelectedModel(val)}
          options={modelOptions}
          data-testid="prompt-assist-model-select"
        />
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={!canRun}
          onClick={() => void assist.reviewChanges()}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primaryStrong disabled:cursor-not-allowed disabled:opacity-50"
          data-testid="prompt-assist-review-btn"
        >
          <Sparkles className="size-3.5" />
          {t("common:promptAssist.reviewChanges", "Review changes")}
        </button>
        <button
          type="button"
          disabled={!canRun}
          onClick={() => void assist.improveNow()}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50"
          data-testid="prompt-assist-improve-now-btn"
        >
          {t("common:promptAssist.improveNow", "Improve now")}
        </button>
      </div>

      {!hasDraft && (
        <p className="text-xs text-text-muted">
          {t("managePrompts.assist.emptyTarget", {
            defaultValue: "Write a draft in the selected field to run AI review."
          })}
        </p>
      )}

      {assist.state.status !== "idle" && (
        <PromptAssistPanel
          state={assist.state}
          onCancel={assist.dismiss}
          onRetry={assist.retry}
          onCandidateChange={assist.editCandidate}
          onApply={assist.applyCandidate}
          onConfirmReplace={assist.confirmReplaceCurrent}
          onUndo={assist.undo}
        />
      )}
    </div>
  )
}
