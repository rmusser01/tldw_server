import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Checkbox,
  Divider,
  Form,
  Input,
  Modal,
  Radio,
  Select,
  Space,
  Tabs
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useAntdModal } from "@/hooks/useAntdModal"
import { useTranslation } from "react-i18next"
import { useFetchWatchlistsQuery, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { Alert } from "@/components/ui/primitives"
import { useWatchlistsStore } from "@/store/watchlists"
import {
  composeWatchlistTemplateSection,
  createWatchlistTemplate,
  fetchWatchlistJobs,
  fetchWatchlistRuns,
  getWatchlistTemplate,
  getWatchlistTemplateVersions,
  validateWatchlistTemplate,
  type TemplateComposerFlowSection
} from "@/services/watchlists"
import type {
  WatchlistTemplate,
  WatchlistTemplateCreate
} from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import {
  buildWatchlistsModalChrome,
  useWatchlistsViewport,
  WatchlistsHelpTooltip
} from "../shared"
import { mapWatchlistsError } from "../shared/watchlists-error"
import { TemplateCodeEditor, type TemplateCodeEditorHandle } from "./TemplateCodeEditor"
import { TemplateVariablesPanel } from "./TemplateVariablesPanel"
import { TemplateSnippetPalette } from "./TemplateSnippetPalette"
import { TemplatePreviewPane } from "./TemplatePreviewPane"
import { VisualComposerPane } from "./VisualComposerPane"
import {
  buildTemplateSavePayload,
  hasTemplateAdvancedContext,
  shouldWarnOnTemplateModeChange,
  type TemplateAuthoringMode
} from "./template-mode"
import {
  buildTemplateFromRecipe,
  createDefaultTemplateRecipeOptions,
  TEMPLATE_RECIPE_DEFINITIONS,
  type TemplateRecipeId,
  type TemplateRecipeOptions
} from "./template-recipes"
import {
  COMPOSER_SCHEMA_VERSION,
  createEmptyComposerAst,
  getDefaultBlockSource,
  type ComposerAst
} from "./composer-types"
import {
  compileComposerAstToTemplate,
  computeComposerSyncHash,
  parseTemplateToComposerAst
} from "./composer-roundtrip"
import { trackWatchlistsPreventionTelemetry } from "@/utils/watchlists-prevention-telemetry"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"

const createDefaultComposerAst = (format: "md" | "html"): ComposerAst => ({
  schema_version: COMPOSER_SCHEMA_VERSION,
  nodes: [
    {
      id: "header-1",
      type: "HeaderBlock",
      source: getDefaultBlockSource("HeaderBlock", format),
      enabled: true
    },
    {
      id: "intro-summary-1",
      type: "IntroSummaryBlock",
      source: getDefaultBlockSource("IntroSummaryBlock", format),
      enabled: true
    },
    {
      id: "item-loop-1",
      type: "ItemLoopBlock",
      source: getDefaultBlockSource("ItemLoopBlock", format),
      enabled: true
    }
  ]
})

const isPublishedReadOnlyError = (error: unknown): boolean => {
  const text = (error instanceof Error ? error.message : String(error || "")).toLowerCase()
  return text.includes("published_template_read_only")
}

interface TemplateEditorProps {
  template: WatchlistTemplate | null
  open: boolean
  onClose: (saved?: boolean) => void
}

export const TemplateEditor: React.FC<TemplateEditorProps> = ({
  template,
  open,
  onClose
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const modal = useAntdModal()
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const [form] = Form.useForm()
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false)
  const [saving, setSaving] = useState(false)
  const [loadingVersion, setLoadingVersion] = useState(false)
  const [activeTab, setActiveTab] = useState<"visual" | "editor" | "preview">("visual")
  const [authoringMode, setAuthoringMode] = useState<TemplateAuthoringMode>("basic")
  const [showReferencePanel, setShowReferencePanel] = useState(true)
  const [referencePanelTab, setReferencePanelTab] = useState<"variables" | "snippets">("variables")
  const [selectedVersion, setSelectedVersion] = useState<number | undefined>(undefined)
  const [loadedVersion, setLoadedVersion] = useState<number | null>(null)
  const [loadedContentBaseline, setLoadedContentBaseline] = useState("")
  const [loadedReadOnly, setLoadedReadOnly] = useState(false)
  const [saveAsCopyMode, setSaveAsCopyMode] = useState(false)
  const [composerAst, setComposerAst] = useState<ComposerAst>(createEmptyComposerAst())
  const [composerNeedsRepair, setComposerNeedsRepair] = useState(false)
  const [selectedRunId, setSelectedRunId] = useState<number | undefined>(undefined)
  const editorRef = useRef<TemplateCodeEditorHandle>(null)
  const [validationErrors, setValidationErrors] = useState<Array<{ line?: number | null; column?: number | null; message: string }>>([])
  const [validationServiceWarning, setValidationServiceWarning] = useState<string | null>(null)
  const fetchQuery = useFetchWatchlistsQuery()
  const templateName = template?.name
  const versionsQuery = useWatchlistsQuery("template-versions", templateName,
    ({ signal }) => getWatchlistTemplateVersions(templateName!, signal), { enabled: open && Boolean(templateName) })
  const templateVersions = versionsQuery.data?.items ?? []
  const runParams = { watchlist_id: selectedWatchlistId ?? undefined, status: "succeeded,partial", size: 20 }
  const runsQuery = useWatchlistsQuery("runs", runParams,
    ({ signal }) => fetchWatchlistRuns(runParams, signal), { enabled: open })
  const jobsQuery = useWatchlistsQuery(
    "jobs",
    { watchlist_id: selectedWatchlistId ?? undefined, page: 1, size: 100 },
    ({ signal }) =>
      typeof fetchWatchlistJobs === "function"
        ? fetchWatchlistJobs({ watchlist_id: selectedWatchlistId ?? undefined, page: 1, size: 100 }, signal)
        : Promise.resolve({ items: [], total: 0 }),
    { enabled: open }
  )
  const jobNameById = useMemo(
    () => new Map((jobsQuery.data?.items ?? []).map((job) => [job.id, job.name])),
    [jobsQuery.data?.items]
  )
  const availableRuns = (runsQuery.data?.items ?? []).map((run) => {
    const monitorName = run.job_id != null ? jobNameById.get(run.job_id) : undefined
    const relativeTime = run.started_at ? formatRelativeTime(run.started_at, t, { compact: true }) : null
    const parts = [
      monitorName || t("watchlists:templates.preview.runLabel", "Monitor"),
      `#${run.id}`,
      ...(relativeTime ? [relativeTime] : [])
    ]
    return {
      id: run.id,
      label: parts.join(" · ")
    }
  })
  const [selectedRecipeId, setSelectedRecipeId] = useState<TemplateRecipeId>("briefing_md")
  const [recipeOptions, setRecipeOptions] = useState<TemplateRecipeOptions>(
    createDefaultTemplateRecipeOptions()
  )
  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)
  const { isConstrained } = useWatchlistsViewport()
  const modalChrome = buildWatchlistsModalChrome(isConstrained, 1200, {
    maxHeight: "72dvh",
    overflowY: "auto"
  })

  const isEditing = !!template && !saveAsCopyMode
  const isReadOnlyTemplate = Boolean((loadedReadOnly || template?.read_only) && !saveAsCopyMode)
  const authoringContext = isEditing ? "edit" : "create"
  const formatValue = Form.useWatch("format", form)
  const contentValue = Form.useWatch("content", form)
  const resolvedFormat: "md" | "html" = formatValue === "md" ? "md" : "html"
  const selectedRecipeDefinition = useMemo(
    () =>
      TEMPLATE_RECIPE_DEFINITIONS.find((definition) => definition.id === selectedRecipeId) ||
      TEMPLATE_RECIPE_DEFINITIONS[0],
    [selectedRecipeId]
  )

  const syncComposerFromContent = (content: string) => {
    setComposerAst(parseTemplateToComposerAst(content))
  }

  const applyComposerAst = (nextAst: ComposerAst) => {
    setComposerAst(nextAst)
    setComposerNeedsRepair(false)
    const compiled = compileComposerAstToTemplate(nextAst)
    form.setFieldsValue({ content: compiled })
  }

  useLayoutEffect(() => {
    if (open) {
      if (!wasOpenRef.current) {
        restoreFocusTargetRef.current = getFocusableActiveElement()
      }
      wasOpenRef.current = true
      return
    }

    if (wasOpenRef.current) {
      wasOpenRef.current = false
      restoreFocusToElement(restoreFocusTargetRef.current)
    }
  }, [open])

  const fetchTemplate = useCallback((name: string, version?: number) =>
    fetchQuery("template", { name, version }, ({ signal }) =>
      getWatchlistTemplate(name, version == null ? undefined : { version }, signal)),
  [fetchQuery])

  const applyLoadedTemplate = useCallback((result: WatchlistTemplate) => {
    const resolvedContent = result.content || ""
    const hasExplicitComposer = Boolean(
      (result.composer_ast && typeof result.composer_ast === "object") ||
      resolvedContent.includes("{# tldw:block")
    )
    const resolvedComposerAst =
      result.composer_ast && typeof result.composer_ast === "object"
        ? (result.composer_ast as unknown as ComposerAst)
        : parseTemplateToComposerAst(resolvedContent)
    form.setFieldsValue({
      name: result.name,
      description: result.description || "",
      content: resolvedContent,
      format: result.format || "html"
    })
    setLoadedVersion(typeof result.version === "number" ? result.version : null)
    setLoadedContentBaseline(resolvedContent)
    setLoadedReadOnly(Boolean(result.read_only ?? template?.read_only))
    setComposerAst(resolvedComposerAst)
    setComposerNeedsRepair(result.composer_sync_status === "needs_repair")
    return hasExplicitComposer
  }, [form, template?.read_only])

  const loadTemplate = async (name: string, version?: number) => {
    setLoadingVersion(true)
    try {
      applyLoadedTemplate(await fetchTemplate(name, version))
    } finally {
      setLoadingVersion(false)
    }
  }

  useEffect(() => {
    let active = true
    if (open) {
      setHasUnsavedChanges(false)
    }
    if (open && templateName) {
      setSelectedRunId(undefined)
      setSaveAsCopyMode(false)
      setValidationServiceWarning(null)
      setLoadedReadOnly(Boolean(template?.read_only))
      void trackWatchlistsPreventionTelemetry({
        type: "watchlists_authoring_started",
        surface: "template_editor",
        mode: "advanced",
        context: "edit"
      })
      fetchTemplate(templateName)
        .then((result) => {
          if (!active) return
          const hasExplicitComposer = applyLoadedTemplate(result)
          setSelectedVersion(undefined)
          setAuthoringMode("advanced")
          // Hand-written Jinja templates open directly on Editor instead of triggering Visual out-of-sync
          setActiveTab(hasExplicitComposer ? "visual" : "editor")
          setSelectedRecipeId("briefing_md")
          setRecipeOptions(createDefaultTemplateRecipeOptions())
        })
        .catch((err) => {
          if (!active) return
          console.error("Failed to load template:", err)
          message.error(t("watchlists:templates.loadError", "Failed to load template"))
          setSelectedVersion(undefined)
          setLoadedVersion(null)
          setLoadedContentBaseline("")
          setComposerAst(createEmptyComposerAst())
          setComposerNeedsRepair(false)
          setAuthoringMode("advanced")
          setActiveTab("editor")
          setSelectedRecipeId("briefing_md")
          setRecipeOptions(createDefaultTemplateRecipeOptions())
        })
    } else if (open) {
      setSelectedRunId(undefined)
      setSaveAsCopyMode(false)
      setLoadedReadOnly(false)
      setValidationServiceWarning(null)
      void trackWatchlistsPreventionTelemetry({
        type: "watchlists_authoring_started",
        surface: "template_editor",
        mode: "basic",
        context: "create"
      })
      form.resetFields()
      const initialAst = createDefaultComposerAst("html")
      const initialContent = compileComposerAstToTemplate(initialAst)
      form.setFieldsValue({ format: "html", content: initialContent })
      setSelectedVersion(undefined)
      setLoadedVersion(null)
      setLoadedContentBaseline(initialContent)
      setComposerAst(initialAst)
      setComposerNeedsRepair(false)
      setAuthoringMode("basic")
      setActiveTab("visual")
      setSelectedRecipeId("briefing_md")
      setRecipeOptions(createDefaultTemplateRecipeOptions())
    }
    return () => { active = false }
  }, [applyLoadedTemplate, fetchTemplate, open, templateName, form, t])

  useEffect(() => {
    if (!open || activeTab !== "visual") return
    const currentContent = String(form.getFieldValue("content") || "").trim()
    const compiled = compileComposerAstToTemplate(composerAst).trim()
    if (compiled !== currentContent) {
      const reparsed = parseTemplateToComposerAst(currentContent)
      setComposerAst(reparsed)
      const recompiled = compileComposerAstToTemplate(reparsed).trim()
      // Only flag repair when content had no tldw:block markers and differs from compiled output
      if (recompiled !== currentContent) {
        setComposerNeedsRepair(true)
      } else {
        setComposerNeedsRepair(false)
      }
    }
  }, [activeTab, contentValue, form, open])

  const handleLoadSelectedVersion = async () => {
    if (!template || !selectedVersion) return
    try {
      await loadTemplate(template.name, selectedVersion)
      message.success(
        t("watchlists:templates.versionLoaded", "Loaded template version {{version}}", { version: selectedVersion })
      )
    } catch (err) {
      console.error("Failed to load template version:", err)
      message.error(t("watchlists:templates.versionLoadError", "Failed to load template version"))
    }
  }

  const handleLoadLatest = async () => {
    if (!template) return
    try {
      await loadTemplate(template.name)
      setSelectedVersion(undefined)
      message.success(t("watchlists:templates.latestLoaded", "Loaded latest template version"))
    } catch (err) {
      console.error("Failed to load latest template version:", err)
      message.error(t("watchlists:templates.latestLoadError", "Failed to load latest template"))
    }
  }

  const handleStartSaveAsCopy = () => {
    const currentName = String(form.getFieldValue("name") || template?.name || "template").trim()
    const copyName = currentName.endsWith("-copy") ? `${currentName}-2` : `${currentName}-copy`
    setSaveAsCopyMode(true)
    form.setFieldsValue({ name: copyName })
    message.info(
      t(
        "watchlists:templates.saveAsCopyNotice",
        "Saving as a new editable copy ({{name}}). You can customize the name before saving.",
        { name: copyName }
      )
    )
  }

  const handleSave = async () => {
    if (isReadOnlyTemplate) {
      handleStartSaveAsCopy()
      return
    }
    try {
      const values = await form.validateFields()
      // Server-side validation
      setValidationServiceWarning(null)
      try {
        const validation = await validateWatchlistTemplate(values.content, values.format)
        if (!validation.valid) {
          setValidationErrors(validation.errors)
          message.error(
            t(
              "watchlists:templates.syntaxErrorBeforeSave",
              "Could not save template. Fix syntax errors, then try again."
            )
          )
          return
        }
        setValidationErrors([])
      } catch (validationErr) {
        const mappedValidationError = mapWatchlistsError(validationErr, {
          t,
          context: t("watchlists:templates.validationContext", "template syntax"),
          fallbackMessage: t(
            "watchlists:templates.validationUnavailable",
            "Template syntax check could not reach the server."
          ),
          operationLabel: t("watchlists:errors.operation.validate", "validate")
        })
        setValidationServiceWarning(mappedValidationError.description)
        setValidationErrors([])
        message.warning(
          t(
            "watchlists:templates.validationUnavailableWarning",
            "Server syntax check was unavailable; proceeding to save."
          )
        )
      }
      setSaving(true)
      const content = String(values.content || "")
      const currentAstMatchesContent =
        compileComposerAstToTemplate(composerAst).trim() === content.trim()
      const astToSave = currentAstMatchesContent
        ? composerAst
        : parseTemplateToComposerAst(content)
      const compiledFromAst = compileComposerAstToTemplate(astToSave)
      const composerSyncStatus =
        compiledFromAst.trim() === content.trim() ? "in_sync" : "needs_repair"
      if (!currentAstMatchesContent) {
        setComposerAst(astToSave)
      }
      const payload: WatchlistTemplateCreate = {
        ...buildTemplateSavePayload(values, isEditing),
        composer_ast: astToSave as unknown as Record<string, unknown>,
        composer_schema_version: astToSave.schema_version || "1.0.0",
        composer_sync_hash: computeComposerSyncHash(content, astToSave),
        composer_sync_status: composerSyncStatus
      }
      await createWatchlistTemplate(payload)
      void trackWatchlistsPreventionTelemetry({
        type: "watchlists_authoring_saved",
        surface: "template_editor",
        mode: authoringMode,
        context: authoringContext
      })
      message.success(
        isEditing
          ? t("watchlists:templates.updated", "Template updated")
          : t("watchlists:templates.created", "Template created")
      )
      setHasUnsavedChanges(false)
      onClose(true)
    } catch (err: any) {
      if (err.errorFields) return
      console.error("Failed to save template:", err)
      if (isPublishedReadOnlyError(err)) {
        setLoadedReadOnly(true)
        message.error(
          t(
            "watchlists:templates.readOnlySaveError",
            "Published default templates are read-only. Click \"Save as copy\" to save your changes under a new name."
          )
        )
        return
      }
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:templates.context", "template"),
        fallbackMessage: t("watchlists:templates.saveError", "Failed to save template"),
        operationLabel: t("watchlists:errors.operation.save", "save")
      })
      message.error(mapped.description || t("watchlists:templates.saveError", "Failed to save template"))
    } finally {
      setSaving(false)
    }
  }

  useEffect(() => {
    if (!open || isEditing) return
    const touched = form.isFieldTouched("content")
    if (touched) return
    if (formatValue === "md" || formatValue === "html") {
      const nextAst = createDefaultComposerAst(formatValue)
      const compiled = compileComposerAstToTemplate(nextAst)
      form.setFieldsValue({ content: compiled })
      setComposerAst(nextAst)
      setComposerNeedsRepair(false)
    }
  }, [formatValue, form, isEditing, open])

  const hasVersionDrift = useMemo(() => {
    if (!isEditing || typeof loadedVersion !== "number") return false
    return String(contentValue || "") !== loadedContentBaseline
  }, [contentValue, isEditing, loadedContentBaseline, loadedVersion])

  const composerSections = useMemo<TemplateComposerFlowSection[]>(
    () =>
      (composerAst.nodes || [])
        .map((node) => ({
          id: node.id,
          content: String(node.source || "")
        }))
        .filter((section) => section.content.trim().length > 0),
    [composerAst]
  )

  const applyFlowSectionsToComposer = (sections: TemplateComposerFlowSection[]) => {
    if (!Array.isArray(sections) || sections.length === 0) return
    const sectionMap = new Map(sections.map((section) => [section.id, section.content]))
    const nextAst: ComposerAst = {
      ...composerAst,
      nodes: (composerAst.nodes || []).map((node) =>
        sectionMap.has(node.id)
          ? { ...node, source: String(sectionMap.get(node.id) || "") }
          : node
      )
    }
    applyComposerAst(nextAst)
  }

  const handleRepairVisualLayout = () => {
    const currentContent = String(form.getFieldValue("content") || "")
    const reparsed = parseTemplateToComposerAst(currentContent)
    setComposerAst(reparsed)
    form.setFieldsValue({ content: compileComposerAstToTemplate(reparsed) })
    setComposerNeedsRepair(false)
    message.success(
      t(
        "watchlists:templates.repairVisualLayoutSuccess",
        "Visual layout re-synced from the current template code."
      )
    )
  }

  const hasAdvancedTemplateContext =
    hasTemplateAdvancedContext({
      isEditing,
      selectedVersion,
      activeTab,
      hasVersionDrift,
      validationErrorCount: validationErrors.length
    }) || (isEditing && activeTab === "editor" && showReferencePanel)

  const handleAuthoringModeChange = (nextMode: TemplateAuthoringMode) => {
    if (shouldWarnOnTemplateModeChange({
      currentMode: authoringMode,
      nextMode,
      hasAdvancedContext: hasAdvancedTemplateContext
    })) {
      message.info(
        t(
          "watchlists:templates.modeHiddenToolsNotice",
          "Advanced template tools are hidden in Basic mode. Your content and version context are preserved."
        )
      )
    }
    void trackWatchlistsPreventionTelemetry({
      type: "watchlists_authoring_mode_changed",
      surface: "template_editor",
      from_mode: authoringMode,
      to_mode: nextMode,
      context: authoringContext
    })
    setAuthoringMode(nextMode)
  }

  const insertSnippet = (snippet: string) => {
    let newContent = ""
    if (editorRef.current) {
      editorRef.current.insertSnippet(snippet)
      const newVal = editorRef.current.getValue()
      newContent = String(newVal || "")
      form.setFieldsValue({ content: newContent })
    } else {
      const current = String(form.getFieldValue("content") || "")
      const needsSpacer = current.length > 0 && !current.endsWith("\n")
      newContent = `${current}${needsSpacer ? "\n\n" : ""}${snippet}`
      form.setFieldsValue({ content: newContent })
    }
    syncComposerFromContent(newContent)
    setActiveTab("editor")
  }

  const setRecipeOption = (
    key: keyof TemplateRecipeOptions,
    checked: boolean
  ) => {
    setRecipeOptions((previous) => ({
      ...previous,
      [key]: checked
    }))
  }

  const handleApplyRecipe = () => {
    const generated = buildTemplateFromRecipe(selectedRecipeId, recipeOptions)
    const valuesToSet: Record<string, string> = {
      content: generated.content
    }
    if (!isEditing) {
      valuesToSet.format = generated.format
      const currentName = String(form.getFieldValue("name") || "").trim()
      const currentDescription = String(form.getFieldValue("description") || "").trim()
      if (!currentName) {
        valuesToSet.name = generated.suggestedName
      }
      if (!currentDescription) {
        valuesToSet.description = generated.suggestedDescription
      }
    }
    form.setFieldsValue(valuesToSet)
    form.setFields([
      { name: "content", touched: true },
      ...(!isEditing ? [{ name: "format", touched: true }] : [])
    ])
    syncComposerFromContent(generated.content)
    void trackWatchlistsPreventionTelemetry({
      type: "watchlists_template_recipe_applied",
      surface: "template_editor",
      recipe: selectedRecipeId,
      mode: authoringMode
    })
    setValidationErrors([])
    message.success(t("watchlists:templates.recipe.applied", "Template recipe applied."))
  }

  const handleGenerateComposerSection = async (input: {
    run_id: number
    block_id: string
    prompt: string
    input_scope: "all_items" | "top_items" | "selected_items"
    style?: string
    length_target: "short" | "medium" | "long"
  }) => composeWatchlistTemplateSection(input)

  const QUICK_SNIPPETS = useMemo(
    () =>
      resolvedFormat === "html"
        ? [
            {
              label: t("watchlists:templates.snippetLoop", "Items loop"),
              snippet:
                "{% for item in items %}\n<article class=\"item\">\n  <h2><a href=\"{{ item.url }}\">{{ item.title }}</a></h2>\n  <p>{{ item.summary }}</p>\n</article>\n{% endfor %}"
            },
            {
              label: t("watchlists:templates.snippetGroupsLoop", "Groups loop"),
              snippet:
                "{% for group in groups %}\n<section>\n  <h2>{{ group.name }}</h2>\n  <ul>{% for item in group.items %}<li><a href=\"{{ item.url }}\">{{ item.title }}</a></li>{% endfor %}</ul>\n</section>\n{% endfor %}"
            },
            {
              label: t("watchlists:templates.snippetBriefingSummary", "Briefing summary"),
              snippet:
                "{% if has_briefing_summary %}\n<section class=\"summary\"><p>{{ briefing_summary }}</p></section>\n{% endif %}"
            },
            {
              label: t("watchlists:templates.snippetSummary", "Summary block"),
              snippet: "{% if item.summary %}\n<p>{{ item.summary }}</p>\n{% endif %}"
            },
            {
              label: t("watchlists:templates.snippetGeneratedAt", "Generated timestamp"),
              snippet: "<time>{{ generated_at }}</time>"
            }
          ]
        : [
            {
              label: t("watchlists:templates.snippetLoop", "Items loop"),
              snippet: "{% for item in items %}\n## {{ item.title }}\n{{ item.summary }}\n{% endfor %}"
            },
            {
              label: t("watchlists:templates.snippetGroupsLoop", "Groups loop"),
              snippet:
                "{% for group in groups %}\n## {{ group.name }}\n{% for item in group.items %}\n- {{ item.title }}\n{% endfor %}\n{% endfor %}"
            },
            {
              label: t("watchlists:templates.snippetBriefingSummary", "Briefing summary"),
              snippet: "{% if has_briefing_summary %}\n{{ briefing_summary }}\n{% endif %}"
            },
            {
              label: t("watchlists:templates.snippetSummary", "Summary block"),
              snippet: "{% if item.summary %}\n{{ item.summary }}\n{% endif %}"
            },
            {
              label: t("watchlists:templates.snippetGeneratedAt", "Generated timestamp"),
              snippet: "{{ generated_at }}"
            }
          ],
    [resolvedFormat, t]
  )

  const tabItems = [
    {
      key: "visual",
      label: t("watchlists:templates.visual.tab", "Visual"),
      children: (
        <VisualComposerPane
          ast={composerAst}
          onChange={applyComposerAst}
          format={resolvedFormat}
          runs={availableRuns}
          selectedRunId={selectedRunId}
          onSelectedRunIdChange={setSelectedRunId}
          onGenerateSection={handleGenerateComposerSection}
        />
      )
    },
    {
      key: "editor",
      label: t("watchlists:templates.editor.tab", "Editor"),
      children: (
        authoringMode === "advanced" ? (
          <div className="space-y-3">
            <div className="rounded-lg border border-border p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1 text-xs font-medium text-text-muted">
                  {t("watchlists:templates.quickInsert", "Quick insert snippets")}
                  <WatchlistsHelpTooltip topic="jinja2" />
                </div>
                <Button
                  size="small"
                  type="link"
                  aria-expanded={showReferencePanel}
                  data-testid="template-editor-toggle-reference"
                  onClick={() => setShowReferencePanel((prev) => !prev)}
                >
                  {showReferencePanel
                    ? t("watchlists:templates.hideReferencePanel", "Hide variables & snippets")
                    : t("watchlists:templates.showReferencePanel", "Show variables & snippets")}
                </Button>
              </div>
              <div className="flex flex-wrap gap-2">
                {QUICK_SNIPPETS.map((s, i) => (
                  <Button key={i} size="small" onClick={() => insertSnippet(s.snippet)}>
                    {s.label}
                  </Button>
                ))}
              </div>
            </div>
            <div
              className={
                showReferencePanel && !isConstrained
                  ? "grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_320px]"
                  : "space-y-4"
              }
            >
              <Form.Item
                name="content"
                rules={[{ required: true, message: t("watchlists:templates.contentRequired", "Template content is required") }]}
                className="mb-0 min-w-0"
              >
                <TemplateCodeEditor
                  ref={editorRef}
                  value={contentValue || ""}
                  onChange={(v) => form.setFieldsValue({ content: v })}
                  format={resolvedFormat}
                  height={400}
                  validationErrors={validationErrors}
                />
              </Form.Item>

              {showReferencePanel && (
                <aside
                  className="rounded-lg border border-border bg-surface p-3 space-y-3"
                  data-testid="template-editor-reference-sidebar"
                  aria-label={t("watchlists:templates.docs.tab", "Variables & Snippets")}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-text-muted">
                      {t("watchlists:templates.docs.tab", "Variables & Snippets")}
                    </span>
                    <Radio.Group
                      size="small"
                      optionType="button"
                      value={referencePanelTab}
                      onChange={(e) => setReferencePanelTab(e.target.value as "variables" | "snippets")}
                    >
                      <Radio.Button value="variables">
                        {t("watchlists:templates.docs.variables", "Variables")}
                      </Radio.Button>
                      <Radio.Button value="snippets">
                        {t("watchlists:templates.docs.snippets", "Snippets")}
                      </Radio.Button>
                    </Radio.Group>
                  </div>
                  {referencePanelTab === "variables" ? (
                    <TemplateVariablesPanel onInsert={insertSnippet} />
                  ) : (
                    <TemplateSnippetPalette
                      format={resolvedFormat}
                      onInsert={insertSnippet}
                    />
                  )}
                </aside>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-2">
            <div className="rounded-lg border border-border bg-surface p-3" data-testid="template-recipe-builder">
              <div className="mb-2 flex items-center justify-between gap-2">
                <div className="text-xs font-medium text-text-muted">
                  {t("watchlists:templates.recipe.title", "Recipe builder")}
                </div>
                <Button
                  size="small"
                  data-testid="template-recipe-apply"
                  onClick={handleApplyRecipe}
                >
                  {t("watchlists:templates.recipe.apply", "Apply recipe")}
                </Button>
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                <div>
                  <div className="mb-1 text-xs text-text-muted">
                    {t("watchlists:templates.recipe.recipeType", "Template recipe")}
                  </div>
                  <Select
                    size="small"
                    aria-label={t("watchlists:templates.recipe.recipeType", "Template recipe")}
                    value={selectedRecipeId}
                    onChange={(value) => setSelectedRecipeId(value as TemplateRecipeId)}
                    options={TEMPLATE_RECIPE_DEFINITIONS.map((definition) => ({
                      value: definition.id,
                      label: t(definition.labelKey, definition.fallbackLabel)
                    }))}
                  />
                  <div className="mt-1 text-xs text-text-muted">
                    {t(
                      selectedRecipeDefinition.descriptionKey,
                      selectedRecipeDefinition.fallbackDescription
                    )}
                  </div>
                </div>
                <div className="space-y-1">
                  <Checkbox
                    checked={recipeOptions.includeLinks}
                    onChange={(event) => setRecipeOption("includeLinks", event.target.checked)}
                  >
                    {t("watchlists:templates.recipe.options.includeLinks", "Include source links")}
                  </Checkbox>
                  {selectedRecipeDefinition.supports.executiveSummary ? (
                    <Checkbox
                      checked={recipeOptions.includeExecutiveSummary}
                      onChange={(event) =>
                        setRecipeOption("includeExecutiveSummary", event.target.checked)
                      }
                    >
                      {t(
                        "watchlists:templates.recipe.options.includeExecutiveSummary",
                        "Include executive summary section"
                      )}
                    </Checkbox>
                  ) : null}
                  {selectedRecipeDefinition.supports.publishedAt ? (
                    <Checkbox
                      checked={recipeOptions.includePublishedAt}
                      onChange={(event) =>
                        setRecipeOption("includePublishedAt", event.target.checked)
                      }
                    >
                      {t(
                        "watchlists:templates.recipe.options.includePublishedAt",
                        "Include published timestamp"
                      )}
                    </Checkbox>
                  ) : null}
                  {selectedRecipeDefinition.supports.tags ? (
                    <Checkbox
                      checked={recipeOptions.includeTags}
                      onChange={(event) => setRecipeOption("includeTags", event.target.checked)}
                    >
                      {t("watchlists:templates.recipe.options.includeTags", "Include item tags")}
                    </Checkbox>
                  ) : null}
                </div>
              </div>
            </div>
            <div className="text-xs text-text-muted">
              {t(
                "watchlists:templates.modeBasicEditorHint",
                "Start in Basic mode with plain text or Markdown. Switch to Advanced only if you need variables, loops, or version tools."
              )}
            </div>
            <Form.Item
              name="content"
              rules={[{ required: true, message: t("watchlists:templates.contentRequired", "Template content is required") }]}
              className="mb-0"
            >
              <Input.TextArea
                rows={18}
                value={contentValue || ""}
                onChange={(event) => form.setFieldsValue({ content: event.target.value })}
                placeholder={t(
                  "watchlists:templates.contentPlaceholder",
                  "Start with plain text or Markdown. Advanced users can add Jinja2 tags later."
                )}
              />
            </Form.Item>
          </div>
        )
      )
    },
    {
      key: "preview",
      label: t("watchlists:templates.preview.tab", "Preview"),
      children: (
        <TemplatePreviewPane
          content={contentValue || ""}
          format={resolvedFormat}
          runs={availableRuns}
          selectedRunId={selectedRunId}
          onSelectedRunIdChange={setSelectedRunId}
          sections={composerSections}
          onApplyFlowSections={applyFlowSectionsToComposer}
        />
      )
    }
  ]

  const handleRequestClose = useCallback(() => {
    const isContentDirty =
      !isReadOnlyTemplate &&
      (hasUnsavedChanges ||
        (loadedContentBaseline.length > 0 &&
          typeof contentValue === "string" &&
          contentValue !== loadedContentBaseline))
    if (isContentDirty && typeof modal?.confirm === "function") {
      modal.confirm({
        rootClassName: "watchlists-portal",
        title: t("watchlists:forms.discardTitle", "Discard unsaved changes?"),
        content: t(
          "watchlists:forms.discardBody",
          "You have unsaved edits in this form. Closing now will discard them."
        ),
        okText: t("watchlists:forms.discardAction", "Discard changes"),
        okButtonProps: { danger: true },
        cancelText: t("watchlists:forms.keepEditing", "Keep editing"),
        onOk: () => {
          setHasUnsavedChanges(false)
          onClose()
        }
      })
      return
    }
    setHasUnsavedChanges(false)
    onClose()
  }, [contentValue, hasUnsavedChanges, isReadOnlyTemplate, loadedContentBaseline, modal, onClose, t])

  return (
    <Modal
      rootClassName="watchlists-portal"
      title={
        isEditing
          ? t("watchlists:templates.editTitle", "Edit Template")
          : t("watchlists:templates.createTitle", "Create Template")
      }
      open={open}
      onCancel={handleRequestClose}
      data-testid="template-editor-modal"
      width={modalChrome.width}
      style={modalChrome.style}
      styles={modalChrome.styles}
      footer={
        <Space
          wrap
          className={isConstrained ? "w-full justify-end" : undefined}
        >
          <Button onClick={handleRequestClose}>
            {t("common:cancel", "Cancel")}
          </Button>
          {isReadOnlyTemplate ? (
            <Button
              type="primary"
              data-testid="template-editor-save-as-copy"
              onClick={handleStartSaveAsCopy}
            >
              {t("watchlists:templates.saveAsCopy", "Save as copy")}
            </Button>
          ) : (
            <Button type="primary" onClick={handleSave} loading={saving}>
              {saveAsCopyMode
                ? t("watchlists:templates.saveCopyAction", "Save copy")
                : t("common:save", "Save")}
            </Button>
          )}
        </Space>
      }
    >
      <Form
        form={form}
        layout="vertical"
        className="mt-4"
        onValuesChange={() => setHasUnsavedChanges(true)}
      >
        {isReadOnlyTemplate && (
          <Alert
            className="mb-4"
            variant="info"
            data-testid="template-editor-readonly-banner"
            title={t("watchlists:templates.readOnlyDefaultBadge", "Read-only default — Save as copy")}
            action={{
              label: t("watchlists:templates.saveAsCopy", "Save as copy"),
              onClick: handleStartSaveAsCopy
            }}
          >
            {t(
              "watchlists:templates.readOnlyDefaultDescription",
              "Published default templates cannot be overwritten in place. Save a copy to customize this template."
            )}
          </Alert>
        )}
        {validationServiceWarning && (
          <Alert
            className="mb-4"
            variant="warning"
            data-testid="template-editor-validation-warning"
            title={t("watchlists:templates.validationWarningTitle", "Syntax verification unavailable")}
          >
            {validationServiceWarning}
          </Alert>
        )}
        <div className="mb-4 rounded-lg border border-border bg-surface p-3">
          <div className="mb-2 text-sm font-medium">
            {t("watchlists:templates.modeLabel", "Editing mode")}
          </div>
          <Radio.Group
            value={authoringMode}
            onChange={(event) =>
              handleAuthoringModeChange(event.target.value as TemplateAuthoringMode)
            }
            optionType="button"
            buttonStyle="solid"
            size="small"
          >
            <Radio.Button value="basic" data-testid="template-editor-mode-basic">
              {t("watchlists:templates.modeBasic", "Basic")}
            </Radio.Button>
            <Radio.Button value="advanced" data-testid="template-editor-mode-advanced">
              {t("watchlists:templates.modeAdvanced", "Advanced")}
            </Radio.Button>
          </Radio.Group>
          <div className="mt-2 text-xs text-text-muted">
            {authoringMode === "basic"
              ? t(
                "watchlists:templates.modeHelpBasic",
                "Basic mode is no-code: pick a recipe, edit text, and preview your output."
              )
              : t(
                "watchlists:templates.modeHelpAdvanced",
                "Advanced mode adds Jinja2 snippets, variable docs, and version tools."
              )}
          </div>
          {authoringMode === "basic" && hasAdvancedTemplateContext && (
            <div className="mt-2 text-xs text-text-muted">
              {t(
                "watchlists:templates.modeHiddenToolsNotice",
                "Advanced template tools are hidden in Basic mode. Your content and version context are preserved."
              )}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Form.Item
            name="name"
            label={t("watchlists:templates.fields.name", "Template Name")}
            rules={[{ required: true, message: t("watchlists:templates.nameRequired", "Name is required") }]}
          >
            <Input
              placeholder={t("watchlists:templates.namePlaceholder", "my-briefing-template")}
              disabled={isEditing}
            />
          </Form.Item>

          <Form.Item
            name="format"
            label={t("watchlists:templates.fields.format", "Output Format")}
            extra={
              isEditing
                ? t(
                    "watchlists:templates.formatLockedHint",
                    "Format is locked after creation to keep template keys consistent."
                  )
                : undefined
            }
          >
            <Radio.Group disabled={isEditing}>
              <Radio value="html">HTML</Radio>
              <Radio value="md">Markdown</Radio>
            </Radio.Group>
          </Form.Item>

          <Form.Item
            name="description"
            label={t("watchlists:templates.fields.description", "Description")}
          >
            <Input placeholder={t("watchlists:templates.descriptionPlaceholder", "Optional description...")} />
          </Form.Item>
        </div>

        {isEditing && authoringMode === "advanced" && (
          <>
            <Divider className="my-3" />
            <div className="mb-4 rounded-lg border border-border p-3">
              <div className="mb-2 text-sm font-medium">
                {t("watchlists:templates.versionTools", "Version tools")}
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-[1fr_auto_auto]">
                <Select
                  allowClear
                  aria-label={t("watchlists:templates.selectVersion", "Select a historical version")}
                  value={selectedVersion}
                  onChange={(value) => setSelectedVersion(value)}
                  placeholder={t("watchlists:templates.selectVersion", "Select a historical version")}
                  options={templateVersions.map((entry) => ({
                    value: entry.version,
                    label: entry.is_current
                      ? t("watchlists:templates.versionCurrent", "v{{version}} (current)", { version: entry.version })
                      : t("watchlists:templates.versionOption", "v{{version}}", { version: entry.version })
                  }))}
                />
                <Button onClick={handleLoadSelectedVersion} disabled={!selectedVersion} loading={loadingVersion}>
                  {t("watchlists:templates.loadVersion", "Load version")}
                </Button>
                <Button onClick={handleLoadLatest} loading={loadingVersion}>
                  {t("watchlists:templates.loadLatest", "Load latest")}
                </Button>
              </div>
              {typeof loadedVersion === "number" && (
                <div className="mt-2 text-xs text-text-muted">
                  {t("watchlists:templates.loadedVersionHint", "Currently loaded: v{{version}}. Saving restores this content as a new latest version.", { version: loadedVersion })}
                </div>
              )}
              {hasVersionDrift && (
                <Alert
                  className="mt-3"
                  variant="warning"
                  title={t("watchlists:templates.unsavedDrift", "Current editor content differs from the loaded version.")}
                />
              )}
            </div>
          </>
        )}

        {isEditing && authoringMode === "basic" && (
          <div className="mb-4 text-xs text-text-muted">
            {t(
              "watchlists:templates.modeVersionToolsHidden",
              "Version tools are available in Advanced mode."
            )}
          </div>
        )}

        {activeTab === "visual" && composerNeedsRepair && (
          <Alert
            className="mb-4"
            variant="warning"
            title={t(
              "watchlists:templates.visualOutOfSyncTitle",
              "Visual layout may be out of sync"
            )}
            action={{
              label: t("watchlists:templates.repairVisualLayout", "Repair layout"),
              onClick: handleRepairVisualLayout,
              "data-testid": "template-editor-repair-visual-layout"
            }}
          >
            {t(
              "watchlists:templates.visualOutOfSyncDescription",
              "The template was edited in code mode and the visual block layout may need repair."
            )}
          </Alert>
        )}

        <Tabs
          activeKey={activeTab}
          onChange={(key) => setActiveTab(key as "visual" | "editor" | "preview")}
          items={tabItems}
        />
      </Form>
    </Modal>
  )
}
