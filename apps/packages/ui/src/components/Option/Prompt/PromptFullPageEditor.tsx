import React, { useCallback, useEffect, useRef, useState } from "react"
import { Collapse, Form, Input, Modal, Segmented, Select } from "antd"
import { useTranslation } from "react-i18next"
import { ArrowLeft, History, Play, Save, Sparkles } from "lucide-react"
import { Alert } from "@/components/ui/primitives"
import type { PromptFormat, StructuredPromptDefinition } from "@/db/dexie/types"
import {
  previewStructuredPromptServer,
  type StructuredPromptPreviewResponse
} from "@/services/prompts-api"
import { PromptEditorPreview } from "./PromptEditorPreview"
import { PromptEditorAssistTab } from "./PromptEditorAssistTab"
import {
  PromptFewShotEditor,
  normalizeFewShotPairs,
  pairsToStudioFewShotExamples,
  type FewShotPair
} from "./PromptFewShotEditor"
import { StructuredPromptEditor } from "./Structured/StructuredPromptEditor"
import { SingleFieldRecipeEditor } from "@/components/Common/PromptAssist/recipes/SingleFieldRecipeEditor"
import { CLEAR_TASK_RECIPE } from "@/components/Common/PromptAssist/recipes/built-in-recipes"
import type {
  RecipeSource,
  RecipeTarget,
  SavedRecipeSource,
  SingleTextRecipeDefinition
} from "@/components/Common/PromptAssist/recipes/types"
import { parseRecipeDefinition } from "@/components/Common/PromptAssist/recipes/recipe-editor-state"
import { useFormDraft, formatDraftAge } from "@/hooks/useFormDraft"
import {
  estimatePromptTokens,
  getPromptTokenBudgetState,
} from "./prompt-length-utils"
import { validateTemplateVariableSyntax } from "./prompt-template-variable-utils"
import {
  convertLegacyPromptToStructuredDefinition,
  createDefaultStructuredPromptDefinition,
  renderStructuredPromptLegacySnapshot,
  stableSerializePromptSnapshot
} from "./structured-prompt-utils"
import {
  classifyPromptRecipe,
  cloneSavedRecipeSource
} from "./prompt-recipe-library"

const { TextArea } = Input

type PromptFullPageEditorProps = {
  draftScopeKey?: string
  open: boolean
  onClose: () => void
  mode: "create" | "edit"
  initialValues?: Record<string, any> | null
  onSubmit: (values: any) => boolean | void | Promise<boolean | void>
  isLoading: boolean
  allTags: string[]
  savedRecipes?: readonly SavedRecipeSource[]
  recipePersistenceAvailable?: boolean
  recipePersistenceUnavailableReason?: string
  onApplyRecipe?: (compiledText: string, target: RecipeTarget) => void
  onSaveRecipeAsNew?: (
    definition: SingleTextRecipeDefinition
  ) => void | Promise<void>
  onUpdateRecipe?: (
    savedSourceId: string,
    definition: SingleTextRecipeDefinition
  ) => void | Promise<void>
  onQuickTest?: () => void
  onViewHistory?: () => void
}

const DRAFT_KEY_PREFIX = "tldw-prompt-fullpage-draft-"

const normalizePromptDraftSnapshot = (
  values: Record<string, any> | null | undefined
) => {
  const normalizeString = (value: unknown) =>
    typeof value === "string" ? value.trim() : ""
  const keywords = Array.isArray(values?.keywords)
    ? values.keywords
        .map((keyword: unknown) =>
          typeof keyword === "string" ? keyword.trim() : ""
        )
        .filter((keyword: string) => keyword.length > 0)
        .sort()
    : []

  return {
    name: normalizeString(values?.name),
    author: normalizeString(values?.author),
    details: normalizeString(values?.details),
    system_prompt: normalizeString(values?.system_prompt),
    user_prompt: normalizeString(values?.user_prompt),
    promptFormat:
      values?.promptFormat === "structured" ? "structured" : "legacy",
    structuredPromptDefinition:
      values?.promptFormat === "structured" &&
      values?.structuredPromptDefinition &&
      typeof values.structuredPromptDefinition === "object"
        ? values.structuredPromptDefinition
        : null,
    keywords,
    fewShotPairs: normalizeFewShotPairs(
      values?.fewShotPairs ?? values?.fewShotExamples ?? values?.few_shot_examples
    ),
    changeDescription: normalizeString(values?.changeDescription)
  }
}

const applyRoleTextToStructuredDefinition = (
  definition: StructuredPromptDefinition,
  role: "system" | "user",
  nextText: string
): StructuredPromptDefinition => {
  const trimmed = nextText.trim()
  const roleGroup = role === "system" ? ["system", "developer"] : ["user"]
  const existingBlocks = Array.isArray(definition.blocks) ? definition.blocks : []
  const keptBlocks = existingBlocks.filter((block) => !roleGroup.includes(block.role))
  const matchingBlocks = existingBlocks.filter((block) => roleGroup.includes(block.role))
  const nextOrder = matchingBlocks[0]?.order ?? (role === "system" ? 10 : 20)
  const updatedBlocks = trimmed
    ? [
        ...keptBlocks,
        {
          id: matchingBlocks[0]?.id ?? (role === "system" ? "legacy_system" : "legacy_user"),
          name:
            matchingBlocks[0]?.name ??
            (role === "system" ? "System Instructions" : "User Prompt"),
          role,
          kind: matchingBlocks[0]?.kind ?? (role === "system" ? "instructions" : "task"),
          content: trimmed,
          enabled: true,
          order: nextOrder,
          is_template: trimmed.includes("{{")
        }
      ].sort((a, b) => a.order - b.order)
    : keptBlocks
  return {
    ...definition,
    blocks: updatedBlocks.length > 0 ? updatedBlocks : existingBlocks
  }
}

export const PromptFullPageEditor: React.FC<PromptFullPageEditorProps> = ({
  open,
  draftScopeKey = "local",
  onClose,
  mode,
  initialValues,
  onSubmit,
  isLoading,
  allTags,
  savedRecipes = [],
  recipePersistenceAvailable,
  recipePersistenceUnavailableReason,
  onApplyRecipe,
  onSaveRecipeAsNew,
  onUpdateRecipe,
  onQuickTest,
  onViewHistory,
}) => {
  const { t } = useTranslation(["settings", "common"])
  const [form] = Form.useForm()
  const [dirty, setDirty] = useState(false)
  const saveInFlightRef = React.useRef(false)
  const previousFocusRef = useRef<HTMLElement | null>(null)
  const [mobilePane, setMobilePane] = useState<"edit" | "preview" | "improve">("edit")
  const [contextPaneTab, setContextPaneTab] = useState<"preview" | "improve">("preview")
  const [assistInitialTarget, setAssistInitialTarget] = useState<"system" | "user_message">("system")
  const [unsavedModalOpen, setUnsavedModalOpen] = useState(false)
  const [promptFormat, setPromptFormat] = useState<PromptFormat>("legacy")
  const [structuredTarget, setStructuredTarget] = useState<
    "conversation" | "system" | "user_message"
  >("conversation")
  const [hasStructuredDraft, setHasStructuredDraft] = useState(false)
  const projectedLegacySnapshotRef = useRef<{
    system_prompt: string
    user_prompt: string
  } | null>(null)
  const [fewShotPairs, setFewShotPairs] = useState<FewShotPair[]>([])
  const [structuredPromptDefinition, setStructuredPromptDefinition] =
    useState<StructuredPromptDefinition>(createDefaultStructuredPromptDefinition())
  const [structuredPreviewResult, setStructuredPreviewResult] =
    useState<StructuredPromptPreviewResponse | null>(null)
  const [structuredPreviewLoading, setStructuredPreviewLoading] = useState(false)

  useEffect(() => {
    if (open) {
      previousFocusRef.current =
        document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null
    } else if (previousFocusRef.current) {
      previousFocusRef.current.focus?.()
      previousFocusRef.current = null
    }
  }, [open])

  const draftKey = `${DRAFT_KEY_PREFIX}${JSON.stringify([draftScopeKey, mode, mode === "edit" ? initialValues?.id || "new" : "new"])}`
  const { hasDraft, draftData, clearDraft, saveDraft, applyDraft, lastSaved } = useFormDraft({
    storageKey: draftKey,
    formType: mode,
    editId: mode === "edit" ? initialValues?.id : undefined,
    autoSaveInterval: 5000,
  })

  const systemPromptValue = Form.useWatch("system_prompt", form) || ""
  const userPromptValue = Form.useWatch("user_prompt", form) || ""
  const initialSnapshot = React.useMemo(
    () => normalizePromptDraftSnapshot(initialValues),
    [initialValues]
  )
  const recipeClassification = React.useMemo(
    () => classifyPromptRecipe(initialValues),
    [initialValues]
  )
  const initialRecipeSource = React.useMemo(() => {
    if (recipeClassification.kind !== "recipe") return undefined
    const supplied = initialValues?.recipeSource as RecipeSource | undefined
    if (supplied?.source_kind === "built_in") {
      return structuredClone(supplied)
    }
    return cloneSavedRecipeSource(initialValues)
  }, [initialValues, recipeClassification])
  const targetSavedRecipes = React.useMemo(() => {
    if (recipeClassification.kind !== "recipe") return []
    return savedRecipes.filter((source) => {
      try {
        return (
          parseRecipeDefinition(source.definition).assembly_config
            .target_role === recipeClassification.target
        )
      } catch {
        return false
      }
    })
  }, [recipeClassification, savedRecipes])

  useEffect(() => {
    if (!open) return

    if (initialValues) {
      form.setFieldsValue({
        name: initialValues.name || "",
        author: initialValues.author || "",
        details: initialValues.details || "",
        system_prompt: initialValues.system_prompt || "",
        user_prompt: initialValues.user_prompt || "",
        promptFormat:
          initialValues.promptFormat === "structured" ? "structured" : "legacy",
        promptSchemaVersion:
          initialValues.promptSchemaVersion ??
          (initialValues.promptFormat === "structured" ? 1 : null),
        structuredPromptDefinition:
          initialValues.structuredPromptDefinition ||
          createDefaultStructuredPromptDefinition(),
        keywords: initialValues.keywords || [],
        changeDescription: initialValues.changeDescription || "",
      })
      setPromptFormat(
        initialValues.promptFormat === "structured" ? "structured" : "legacy"
      )
      setStructuredPromptDefinition(
        initialValues.structuredPromptDefinition ||
          createDefaultStructuredPromptDefinition()
      )
      setHasStructuredDraft(initialValues.promptFormat === "structured")
      setFewShotPairs(
        normalizeFewShotPairs(
          initialValues.fewShotExamples ?? initialValues.few_shot_examples
        )
      )
    } else {
      form.resetFields()
      setPromptFormat("legacy")
      setStructuredPromptDefinition(createDefaultStructuredPromptDefinition())
      setHasStructuredDraft(false)
      setFewShotPairs([])
    }

    projectedLegacySnapshotRef.current = null
    setStructuredTarget("conversation")
    setContextPaneTab("preview")
    setMobilePane("edit")
    setUnsavedModalOpen(false)
    setStructuredPreviewResult(null)
    setDirty(false)
  }, [open, initialValues, form])

  useEffect(() => {
    if (!open) return
    if (hasDraft && draftData) {
      const recovered = applyDraft()
      if (recovered) {
        form.setFieldsValue(recovered)
        setPromptFormat(
          recovered.promptFormat === "structured" ? "structured" : "legacy"
        )
        setStructuredPromptDefinition(
          recovered.structuredPromptDefinition ||
            createDefaultStructuredPromptDefinition()
        )
        setFewShotPairs(
          normalizeFewShotPairs(
            recovered.fewShotPairs ??
              recovered.fewShotExamples ??
              recovered.few_shot_examples
          )
        )
        setStructuredPreviewResult(null)
        setDirty(true)
        return
      }
    }

  }, [open, hasDraft, draftData, applyDraft, form])

  useEffect(() => {
    if (!open) return
    form.setFieldValue("promptFormat", promptFormat)
    form.setFieldValue(
      "promptSchemaVersion",
      promptFormat === "structured" ? 1 : null
    )
    form.setFieldValue(
      "structuredPromptDefinition",
      promptFormat === "structured" ? structuredPromptDefinition : null
    )
  }, [form, open, promptFormat, structuredPromptDefinition])

  useEffect(() => {
    if (!open || !dirty) return
    saveDraft({ ...form.getFieldsValue(true), fewShotPairs })
  }, [open, dirty, promptFormat, structuredPromptDefinition, fewShotPairs, form, saveDraft])

  useEffect(() => {
    if (!open || !dirty) return
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault()
    }
    window.addEventListener("beforeunload", handler)
    return () => window.removeEventListener("beforeunload", handler)
  }, [open, dirty])

  const handleRequestClose = useCallback(() => {
    const currentSnapshot = normalizePromptDraftSnapshot({
      ...form.getFieldsValue(true),
      fewShotPairs
    })
    const hasDirtyValues =
      dirty ||
      stableSerializePromptSnapshot(currentSnapshot) !==
        stableSerializePromptSnapshot(initialSnapshot)

    if (hasDirtyValues) {
      setUnsavedModalOpen(true)
      return
    }

    clearDraft()
    onClose()
  }, [clearDraft, dirty, fewShotPairs, form, initialSnapshot, onClose])

  const handleConfirmDiscard = useCallback(() => {
    setUnsavedModalOpen(false)
    clearDraft()
    setDirty(false)
    onClose()
  }, [clearDraft, onClose])

  useEffect(() => {
    if (!open) return
    const handler = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "s") {
        e.preventDefault()
        if (!isLoading && !saveInFlightRef.current) form.submit()
      }
      if (e.key === "Escape") {
        e.preventDefault()
        handleRequestClose()
      }
    }
    window.addEventListener("keydown", handler)
    return () => window.removeEventListener("keydown", handler)
  }, [open, form, handleRequestClose, isLoading])

  const handleFinish = async (values: any) => {
    if (isLoading || saveInFlightRef.current) return
    saveInFlightRef.current = true
    const keywords = Array.isArray(values.keywords)
      ? values.keywords
          .map((k: string) => (typeof k === "string" ? k.trim() : ""))
          .filter((k: string) => k.length > 0)
          .sort()
      : []
    const structuredSnapshot =
      promptFormat === "structured"
        ? renderStructuredPromptLegacySnapshot(structuredPromptDefinition)
        : null

    try {
      const accepted = await onSubmit({
        ...values,
        promptFormat,
        promptSchemaVersion: promptFormat === "structured" ? 1 : null,
        structuredPromptDefinition:
          promptFormat === "structured" ? structuredPromptDefinition : null,
        fewShotExamples: pairsToStudioFewShotExamples(fewShotPairs),
        keywords,
        name: (values.name || "").trim(),
        author: (values.author || "").trim(),
        details: (values.details || "").trim(),
        system_prompt: (
          structuredSnapshot?.systemPrompt ?? values.system_prompt ?? ""
        ).trim(),
        user_prompt: (
          structuredSnapshot?.userPrompt ?? values.user_prompt ?? ""
        ).trim(),
      })
      if (accepted === false) return
      clearDraft()
      setDirty(false)
    } catch {
      // The mutation reports the error; retain the draft and navigation guard.
      setDirty(true)
    } finally {
      saveInFlightRef.current = false
    }
  }

  const handleConvertToStructured = useCallback(() => {
    const currentValues = form.getFieldsValue(true)
    const matchesProjectedLegacy =
      projectedLegacySnapshotRef.current !== null &&
      currentValues?.system_prompt ===
        projectedLegacySnapshotRef.current.system_prompt &&
      currentValues?.user_prompt ===
        projectedLegacySnapshotRef.current.user_prompt

    if (!hasStructuredDraft || !matchesProjectedLegacy) {
      setStructuredPromptDefinition(
        convertLegacyPromptToStructuredDefinition(
          currentValues?.system_prompt,
          currentValues?.user_prompt
        )
      )
    }
    projectedLegacySnapshotRef.current = null
    setHasStructuredDraft(true)
    setPromptFormat("structured")
    setStructuredPreviewResult(null)
    setDirty(true)
  }, [form, hasStructuredDraft])

  const handleSwitchToPlain = useCallback(() => {
    const legacySnapshot = renderStructuredPromptLegacySnapshot(
      structuredPromptDefinition
    )
    projectedLegacySnapshotRef.current = {
      system_prompt: legacySnapshot.systemPrompt,
      user_prompt: legacySnapshot.userPrompt
    }
    form.setFieldsValue({
      system_prompt: legacySnapshot.systemPrompt,
      user_prompt: legacySnapshot.userPrompt
    })
    setPromptFormat("legacy")
    setStructuredTarget("conversation")
    setStructuredPreviewResult(null)
    setDirty(true)
  }, [form, structuredPromptDefinition])

  const handleStructuredPreview = useCallback(
    async (variables: Record<string, string>) => {
      try {
        setStructuredPreviewLoading(true)
        const result = await previewStructuredPromptServer({
          prompt_format: "structured",
          prompt_schema_version: 1,
          prompt_definition: structuredPromptDefinition,
          variables
        })
        setStructuredPreviewResult(result)
      } catch {
        setStructuredPreviewResult(null)
      } finally {
        setStructuredPreviewLoading(false)
      }
    },
    [structuredPromptDefinition]
  )

  const templateFieldValidator = (_: any, value: string) => {
    if (!value) return Promise.resolve()
    const result = validateTemplateVariableSyntax(value)
    if (!result.isValid) {
      const msg = result.code === "unmatched_braces"
        ? "Unmatched {{ or }} braces"
        : `Invalid template variable: ${result.invalidTokens?.[0] ?? ""}`
      return Promise.reject(msg)
    }
    return Promise.resolve()
  }

  const structuredLegacySnapshot = React.useMemo(
    () =>
      promptFormat === "structured"
        ? recipeClassification.kind === "ordinary"
          ? renderStructuredPromptLegacySnapshot(structuredPromptDefinition)
          : null
        : null,
    [promptFormat, recipeClassification.kind, structuredPromptDefinition]
  )
  const previewSystemPrompt =
    structuredLegacySnapshot?.systemPrompt || systemPromptValue
  const previewUserPrompt =
    structuredLegacySnapshot?.userPrompt || userPromptValue
  const sysTokens = estimatePromptTokens(previewSystemPrompt)
  const userTokens = estimatePromptTokens(previewUserPrompt)
  const sysBudget = getPromptTokenBudgetState(sysTokens)
  const userBudget = getPromptTokenBudgetState(userTokens)

  const tokenLabel = (count: number, tokens: number, budget: string) => {
    const color =
      budget === "danger"
        ? "text-danger"
        : budget === "warning"
        ? "text-warn-text"
        : "text-text-muted"
    return (
      <span className={`text-xs ${color}`}>
        {count} chars / ~{tokens} tokens
      </span>
    )
  }

  if (!open) return null

  const title =
    mode === "edit"
      ? initialValues?.name
        ? `Editing: ${initialValues.name}`
        : "Edit Prompt"
      : "New Prompt"

  if (recipeClassification.kind === "quarantined_recipe") {
    return (
      <div
        className="fixed inset-0 z-50 flex flex-col bg-bg"
        data-testid="prompt-full-page-editor"
      >
        <div className="flex items-center border-b border-border px-4 py-2">
          <button
            type="button"
            onClick={onClose}
            className="flex min-h-11 items-center gap-1 rounded px-2 py-1 text-sm text-text-muted hover:bg-surface2 hover:text-text"
          >
            <ArrowLeft className="size-4" />
            Back to Prompts
          </button>
        </div>
        <div className="mx-auto w-full max-w-2xl p-6">
          <Alert
            variant="error"
            title={t("managePrompts.recipe.unavailableTitle", {
              defaultValue: "Recipe unavailable"
            })}
          >
            {t("managePrompts.recipe.unavailableDescription", {
              defaultValue:
                "This saved recipe cannot be opened safely. Its structured definition is invalid or uses an unsupported version."
            })}
          </Alert>
        </div>
      </div>
    )
  }

  if (recipeClassification.kind === "recipe" && initialRecipeSource) {
    return (
      <div
        className="fixed inset-0 z-50 flex flex-col bg-bg"
        data-testid="prompt-full-page-editor"
      >
        <div className="flex items-center justify-between border-b border-border px-4 py-2">
          <button
            type="button"
            onClick={onClose}
            className="flex min-h-11 items-center gap-1 rounded px-2 py-1 text-sm text-text-muted hover:bg-surface2 hover:text-text"
          >
            <ArrowLeft className="size-4" />
            Back to Prompts
          </button>
          <span className="truncate text-sm font-medium text-text">{title}</span>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
          <div className="mx-auto max-w-6xl">
            <SingleFieldRecipeEditor
              target={
                recipeClassification.target === "system"
                  ? "system"
                  : "user_message"
              }
              initialSource={initialRecipeSource}
              savedRecipes={targetSavedRecipes}
              persistenceAvailable={recipePersistenceAvailable}
              persistenceUnavailableReason={recipePersistenceUnavailableReason}
              onApply={(compiledText) =>
                onApplyRecipe?.(
                  compiledText,
                  recipeClassification.target === "system"
                    ? "system"
                    : "user_message"
                )
              }
              onSaveAsNew={onSaveRecipeAsNew}
              onUpdate={onUpdateRecipe}
            />
          </div>
        </div>
      </div>
    )
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="prompt-full-editor-title"
      className="fixed inset-0 z-50 flex flex-col bg-bg"
      data-testid="prompt-full-page-editor"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-3 py-2 sm:px-4">
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <button
            type="button"
            onClick={handleRequestClose}
            aria-label="Back to Prompts"
            className="inline-flex min-h-9 shrink-0 items-center gap-1 rounded px-2 py-1 text-sm text-text-muted hover:bg-surface2 hover:text-text"
            data-testid="full-editor-back"
          >
            <ArrowLeft className="size-4" aria-hidden="true" />
            <span className="hidden sm:inline">Back to Prompts</span>
            <span className="sm:hidden">Back</span>
          </button>
          <span
            id="prompt-full-editor-title"
            className="truncate text-sm font-medium text-text"
          >
            {title}
          </span>
          {lastSaved && (
            <span className="hidden text-xs text-text-muted lg:inline">
              Draft saved {formatDraftAge(lastSaved)}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 sm:gap-2">
          <button
            type="button"
            onClick={() => {
              setContextPaneTab("improve")
              setMobilePane("improve")
            }}
            className="inline-flex min-h-9 items-center gap-1 rounded border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-text hover:bg-surface2 sm:text-sm"
            data-testid="full-editor-improve-btn"
          >
            <Sparkles className="size-3.5 text-primary-text" />
            <span className="hidden sm:inline">Improve</span>
          </button>
          {onQuickTest && (
            <button
              type="button"
              onClick={onQuickTest}
              className="inline-flex min-h-9 items-center gap-1 rounded border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-text hover:bg-surface2 sm:text-sm"
              data-testid="full-editor-quick-test"
            >
              <Play className="size-3.5" />
              <span className="hidden sm:inline">Test</span>
            </button>
          )}
          {onViewHistory && (
            <button
              type="button"
              onClick={onViewHistory}
              className="inline-flex min-h-9 items-center gap-1 rounded border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-text hover:bg-surface2 sm:text-sm"
              data-testid="full-editor-history"
            >
              <History className="size-3.5" />
              <span className="hidden sm:inline">History</span>
            </button>
          )}
          <button
            type="button"
            onClick={handleRequestClose}
            className="hidden min-h-9 rounded px-3 py-1.5 text-sm text-text-muted hover:bg-surface2 sm:inline-flex sm:items-center"
            data-testid="full-editor-cancel"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={() => form.submit()}
            disabled={isLoading}
            className="inline-flex min-h-9 items-center gap-1 rounded bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primaryStrong disabled:opacity-50"
            data-testid="full-editor-save"
          >
            <Save className="size-3.5" />
            {isLoading ? "Saving..." : "Save"}
          </button>
        </div>
      </div>

      {/* Mobile sticky pane switcher — keeps header/save always accessible without obstructive FABs */}
      <div className="flex items-center justify-center border-b border-border bg-surface px-3 py-1.5 md:hidden">
        <Segmented
          size="small"
          block
          className="w-full"
          value={mobilePane}
          onChange={(val) => {
            const next = val as "edit" | "preview" | "improve"
            setMobilePane(next)
            if (next === "preview" || next === "improve") {
              setContextPaneTab(next)
            }
          }}
          options={[
            { label: "Edit", value: "edit" },
            { label: "Preview", value: "preview" },
            { label: "Improve", value: "improve" }
          ]}
        />
      </div>

      <div className="flex flex-1 min-h-0">
        <fieldset
          disabled={isLoading}
          className={`${
            mobilePane === "edit" ? "block" : "hidden md:block"
          } min-w-0 flex-1 overflow-y-auto border-r border-border p-4 sm:p-6 md:flex-[55]`}
        >
          <Form
            form={form}
            disabled={isLoading}
            layout="vertical"
            onFinish={handleFinish}
            onValuesChange={(_changed, values) => {
              setDirty(true)
              saveDraft({ ...values, fewShotPairs })
            }}
            className="mx-auto max-w-2xl space-y-6"
          >
            <div>
              <h3 className="mb-3 text-sm font-semibold text-text">Identity</h3>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <Form.Item
                  name="name"
                  label="Title"
                  rules={[{ required: true, message: "Title is required" }]}
                >
                  <Input
                    autoFocus
                    placeholder="e.g. Code Review Assistant"
                    data-testid="full-editor-name"
                  />
                </Form.Item>
                <Form.Item name="author" label="Author">
                  <Input placeholder="Optional" data-testid="full-editor-author" />
                </Form.Item>
              </div>
            </div>

            <div>
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-text">
                  Prompt Content
                </h3>
                {promptFormat === "legacy" ? (
                  <button
                    type="button"
                    onClick={handleConvertToStructured}
                    className="rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text hover:border-primary/40 hover:text-primary-text"
                  >
                    Convert to structured
                  </button>
                ) : (
                  <div className="flex flex-wrap items-center gap-2">
                    <Segmented
                      size="small"
                      value={structuredTarget}
                      onChange={(val) =>
                        setStructuredTarget(
                          val as "conversation" | "system" | "user_message"
                        )
                      }
                      options={[
                        { label: "Full Conversation", value: "conversation" },
                        { label: "System Recipe", value: "system" },
                        { label: "User Recipe", value: "user_message" }
                      ]}
                      data-testid="structured-target-selector"
                    />
                    <button
                      type="button"
                      onClick={handleSwitchToPlain}
                      className="rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text-muted hover:bg-surface2 hover:text-text"
                      data-testid="switch-to-plain-btn"
                    >
                      Switch to Plain
                    </button>
                  </div>
                )}
              </div>
              {promptFormat === "structured" && (
                <Alert
                  variant="info"
                  className="mb-4"
                  title={t("managePrompts.fullEditor.structuredPromptTitle", {
                    defaultValue: "Structured prompt"
                  })}
                >
                  {t("managePrompts.fullEditor.structuredPromptDesc", {
                    defaultValue:
                      "This prompt now uses ordered blocks. The raw system and user fields are locked for compatibility; save and preview use the structured definition."
                  })}
                </Alert>
              )}
              <Form.Item
                name="system_prompt"
                label={
                  <span className="inline-flex items-center gap-2">
                    <span>AI Instructions (System Prompt)</span>
                    {promptFormat === "legacy" && (
                      <button
                        type="button"
                        onClick={() => {
                          setAssistInitialTarget("system")
                          setContextPaneTab("improve")
                          setMobilePane("improve")
                        }}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-primary-text hover:bg-primary/10"
                      >
                        <Sparkles className="size-3" />
                        Improve
                      </button>
                    )}
                  </span>
                }
                rules={[{ validator: templateFieldValidator }]}
              >
                <TextArea
                  autoSize={{ minRows: 6, maxRows: 30 }}
                  placeholder="You are a helpful assistant that..."
                  data-testid="full-editor-system-prompt"
                  disabled={promptFormat === "structured"}
                />
              </Form.Item>
              <div className="mb-4 -mt-2">
                {tokenLabel(previewSystemPrompt.length, sysTokens, sysBudget)}
              </div>

              <Form.Item
                name="user_prompt"
                label={
                  <span className="inline-flex items-center gap-2">
                    <span>Message Template (User Prompt)</span>
                    {promptFormat === "legacy" && (
                      <button
                        type="button"
                        onClick={() => {
                          setAssistInitialTarget("user_message")
                          setContextPaneTab("improve")
                          setMobilePane("improve")
                        }}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-primary-text hover:bg-primary/10"
                      >
                        <Sparkles className="size-3" />
                        Improve
                      </button>
                    )}
                  </span>
                }
                rules={[{ validator: templateFieldValidator }]}
              >
                <TextArea
                  autoSize={{ minRows: 4, maxRows: 20 }}
                  placeholder="Analyze the following: {{input}}"
                  data-testid="full-editor-user-prompt"
                  disabled={promptFormat === "structured"}
                />
              </Form.Item>
              <div className="-mt-2">
                {tokenLabel(previewUserPrompt.length, userTokens, userBudget)}
              </div>

              {promptFormat === "structured" && structuredTarget === "conversation" && (
                <div className="mt-4">
                  <StructuredPromptEditor
                    value={structuredPromptDefinition}
                    onChange={(nextValue) => {
                      setStructuredPromptDefinition(nextValue)
                      setHasStructuredDraft(true)
                      setStructuredPreviewResult(null)
                      setDirty(true)
                    }}
                    previewResult={structuredPreviewResult}
                    previewLoading={structuredPreviewLoading}
                    onPreview={handleStructuredPreview}
                  />
                </div>
              )}

              {promptFormat === "structured" && structuredTarget !== "conversation" && (
                <div className="mt-4">
                  <SingleFieldRecipeEditor
                    target={structuredTarget}
                    initialSource={CLEAR_TASK_RECIPE}
                    savedRecipes={savedRecipes}
                    persistenceAvailable={recipePersistenceAvailable}
                    persistenceUnavailableReason={recipePersistenceUnavailableReason}
                    onApply={(compiledText) => {
                      if (structuredTarget === "system") {
                        form.setFieldValue("system_prompt", compiledText)
                      } else {
                        form.setFieldValue("user_prompt", compiledText)
                      }
                      onApplyRecipe?.(compiledText, structuredTarget)
                    }}
                    onSaveAsNew={onSaveRecipeAsNew}
                    onUpdate={onUpdateRecipe}
                  />
                </div>
              )}
            </div>

            <div>
              <h3 className="mb-3 text-sm font-semibold text-text">
                Organization
              </h3>
              <Form.Item name="keywords" label="Tags">
                <Select
                  mode="tags"
                  placeholder="Add tags..."
                  options={allTags.map((tag) => ({ label: tag, value: tag }))}
                  data-testid="full-editor-keywords"
                />
              </Form.Item>
              <Form.Item name="details" label="Notes">
                <TextArea
                  autoSize={{ minRows: 2, maxRows: 6 }}
                  placeholder="Internal notes about this prompt..."
                  data-testid="full-editor-details"
                />
              </Form.Item>
            </div>

            <Collapse
              ghost
              items={[
                {
                  key: "few-shot",
                  label: (
                    <span className="text-sm font-medium text-text-muted">
                      Few-Shot Examples ({fewShotPairs.length})
                    </span>
                  ),
                  children: (
                    <PromptFewShotEditor
                      value={fewShotPairs}
                      disabled={isLoading}
                      onChange={(next) => {
                        setFewShotPairs(next)
                        setDirty(true)
                      }}
                    />
                  ),
                },
                {
                  key: "advanced",
                  label: (
                    <span className="text-sm font-medium text-text-muted">
                      Advanced
                    </span>
                  ),
                  children: (
                    <div className="space-y-4">
                      <Form.Item
                        name="changeDescription"
                        label="Change Description"
                      >
                        <Input placeholder="What changed in this version?" />
                      </Form.Item>
                    </div>
                  ),
                },
              ]}
            />
          </Form>
        </fieldset>

        <div
          className={`${
            mobilePane === "edit" ? "hidden md:flex" : "flex flex-1"
          } min-w-0 flex-col bg-surface md:flex-[45]`}
        >
          <div className="hidden items-center justify-between border-b border-border px-4 py-2 md:flex">
            <Segmented
              size="small"
              value={contextPaneTab}
              onChange={(val) => setContextPaneTab(val as "preview" | "improve")}
              options={[
                { label: "Live Preview", value: "preview" },
                { label: "AI Improve", value: "improve" }
              ]}
              data-testid="full-editor-context-tabs"
            />
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">
            {contextPaneTab === "preview" ? (
              <PromptEditorPreview
                systemPrompt={previewSystemPrompt}
                userPrompt={previewUserPrompt}
              />
            ) : (
              <PromptEditorAssistTab
                open={open && contextPaneTab === "improve"}
                systemPrompt={previewSystemPrompt}
                userPrompt={previewUserPrompt}
                initialTarget={assistInitialTarget}
                contextKey={`${draftScopeKey}:${initialValues?.id || "new"}`}
                onApplySystemPrompt={(next) => {
                  form.setFieldValue("system_prompt", next)
                  if (promptFormat === "structured") {
                    const updatedDef = applyRoleTextToStructuredDefinition(
                      structuredPromptDefinition,
                      "system",
                      next
                    )
                    setStructuredPromptDefinition(updatedDef)
                    setStructuredPreviewResult(null)
                    saveDraft({
                      ...form.getFieldsValue(true),
                      structuredPromptDefinition: updatedDef,
                      fewShotPairs
                    })
                  } else {
                    saveDraft({ ...form.getFieldsValue(true), fewShotPairs })
                  }
                  setDirty(true)
                }}
                onApplyUserPrompt={(next) => {
                  form.setFieldValue("user_prompt", next)
                  if (promptFormat === "structured") {
                    const updatedDef = applyRoleTextToStructuredDefinition(
                      structuredPromptDefinition,
                      "user",
                      next
                    )
                    setStructuredPromptDefinition(updatedDef)
                    setStructuredPreviewResult(null)
                    saveDraft({
                      ...form.getFieldsValue(true),
                      structuredPromptDefinition: updatedDef,
                      fewShotPairs
                    })
                  } else {
                    saveDraft({ ...form.getFieldsValue(true), fewShotPairs })
                  }
                  setDirty(true)
                }}
              />
            )}
          </div>
        </div>
      </div>

      <Modal
        open={unsavedModalOpen}
        onCancel={() => setUnsavedModalOpen(false)}
        title={t("managePrompts.drawer.unsavedTitle", {
          defaultValue: "Unsaved changes"
        })}
        footer={
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setUnsavedModalOpen(false)}
              className="rounded border border-border px-3 py-1.5 text-sm text-text hover:bg-surface2"
            >
              {t("common:cancel", { defaultValue: "Cancel" })}
            </button>
            <button
              type="button"
              onClick={handleConfirmDiscard}
              className="rounded border border-danger/40 px-3 py-1.5 text-sm text-danger hover:bg-danger/10"
              data-testid="full-editor-discard-changes"
            >
              {t("managePrompts.drawer.discard", { defaultValue: "Discard" })}
            </button>
            <button
              type="button"
              onClick={() => {
                setUnsavedModalOpen(false)
                form.submit()
              }}
              className="rounded bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primaryStrong"
              data-testid="full-editor-save-before-close"
            >
              {t("common:save", { defaultValue: "Save" })}
            </button>
          </div>
        }
      >
        <p className="text-sm text-text-muted">
          {t("managePrompts.drawer.unsavedChanges", {
            defaultValue: "You have unsaved changes. Would you like to save or discard them?"
          })}
        </p>
      </Modal>
    </div>
  )
}
