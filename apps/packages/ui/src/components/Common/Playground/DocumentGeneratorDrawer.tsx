import { EMPTY_CHAT_MODELS, useChatModelCatalog } from "@/hooks/useChatModelCatalog"
import React from "react"
import {
  Button,
  Drawer,
  Form,
  Input,
  InputNumber,
  Modal,
  Select,
  Switch,
  Tag,
  Tooltip
} from "antd"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import { useTranslation } from "react-i18next"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { useUiModeStore } from "@/store/ui-mode"
import { useChatDeveloperTools } from "@/hooks/useChatDeveloperTools"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { Alert } from "@/components/ui/primitives"
import { ModalFooter } from "@/components/ui/layout"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"
import { RefreshCw, Trash2 } from "lucide-react"

const Markdown = React.lazy(() => import("../Markdown"))

type DocumentGeneratorDrawerProps = {
  open: boolean
  onClose: () => void
  conversationId?: string | null
  defaultModel?: string | null
  seedMessage?: string | null
  seedMessageId?: string | null
}

type DocumentJob = {
  job_id: string
  status?: string
  document_type?: string
  created_at?: string
  completed_at?: string
  progress_percentage?: number | null
  failure?: string
}

type GeneratedDocument = {
  id: number
  title?: string
  content?: string
  document_type?: string
  created_at?: string
  provider?: string
  model?: string
  generation_time_ms?: number
  token_count?: number
}



const DOCUMENT_TYPES = [
  "summary",
  "timeline",
  "briefing",
  "study_guide",
  "q_and_a",
  "meeting_notes"
] as const

type DocumentType = (typeof DOCUMENT_TYPES)[number]

type GeneratorFormState = {
  documentType: DocumentType
  selectedModel: string
  manualModel: string
  manualProvider: string
  customPrompt: string
  useSpecificMessage: boolean
  specificMessage: string
  asyncGeneration: boolean
}

type GeneratorFormAction =
  | Partial<GeneratorFormState>
  | ((prev: GeneratorFormState) => Partial<GeneratorFormState>)

const INITIAL_FORM_STATE: GeneratorFormState = {
  documentType: "summary",
  selectedModel: "",
  manualModel: "",
  manualProvider: "",
  customPrompt: "",
  useSpecificMessage: false,
  specificMessage: "",
  asyncGeneration: true
}

const formatTimestamp = (value?: string) => {
  if (!value) return ""
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString()
}

const extractDocumentList = (res: unknown): GeneratedDocument[] => {
  if (!res || typeof res !== "object") return []
  const data = res as Record<string, unknown>
  const list = data.documents || data.items || data.results
  return Array.isArray(list) ? (list as GeneratedDocument[]) : []
}

const hasValidationErrorFields = (err: unknown) =>
  Boolean(err && typeof err === "object" && "errorFields" in err)

const jobIsActive = (job: DocumentJob) => !job.status || job.status === "pending" || job.status === "in_progress"

// Job ids and previews belong to the chat that opened the drawer.
export const DocumentGeneratorDrawer = (props: DocumentGeneratorDrawerProps) =>
  props.open ? <DocumentGeneratorSession key={props.conversationId} {...props} /> : null

const DocumentGeneratorSession: React.FC<DocumentGeneratorDrawerProps> = ({
  open,
  onClose,
  conversationId,
  defaultModel,
  seedMessage,
  seedMessageId
}) => {
  const { t } = useTranslation(["playground", "common"])
  const message = useAnnouncingMessage()
  const mounted = React.useRef(false)
  React.useLayoutEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const { capabilities } = useServerCapabilities()
  const uiMode = useUiModeStore((state) => state.mode)
  const [developerToolsEnabled] = useChatDeveloperTools()
  const showPromptPresetTools = uiMode === "pro" || developerToolsEnabled
  const [promptForm] = Form.useForm()
  const [formState, setFormState] = React.useReducer(
    (prev: GeneratorFormState, action: GeneratorFormAction) => ({
      ...prev,
      ...(typeof action === "function" ? action(prev) : action)
    }),
    INITIAL_FORM_STATE
  )
  const [isGenerating, setIsGenerating] = React.useState(false)
  const [documents, setDocuments] = React.useState<GeneratedDocument[]>([])
  const [jobs, setJobs] = React.useState<DocumentJob[]>([])
  const [docsLoading, setDocsLoading] = React.useState(false)
  const [promptLoading, setPromptLoading] = React.useState(false)
  const [activeDoc, setActiveDoc] = React.useState<GeneratedDocument | null>(null)
  const initializedRef = React.useRef(false)

  const {
    documentType,
    selectedModel,
    manualModel,
    manualProvider,
    customPrompt,
    useSpecificMessage,
    specificMessage,
    asyncGeneration
  } = formState

  const { data: composerModels = EMPTY_CHAT_MODELS } = useChatModelCatalog(open)

  const modelOptions = React.useMemo(() => {
    return composerModels
      .filter((model) => model?.model)
      .map((model) => ({
        value: model.model,
        label: model.nickname || model.model,
        provider: String(model.provider || "custom").toLowerCase()
      }))
  }, [composerModels])

  const modelMeta = React.useMemo(() => {
    const map = new Map<string, { label: string; provider: string }>()
    modelOptions.forEach((model) => {
      map.set(model.value, {
        label: model.label,
        provider: model.provider
      })
    })
    return map
  }, [modelOptions])

  const activeProvider = React.useMemo(() => {
    if (modelOptions.length === 0) return manualProvider
    return modelMeta.get(selectedModel)?.provider || ""
  }, [manualProvider, modelMeta, modelOptions.length, selectedModel])

  const activeModel = React.useMemo(() => {
    if (modelOptions.length === 0) return manualModel
    return selectedModel
  }, [manualModel, modelOptions.length, selectedModel])

  const docTypeOptions = React.useMemo(
    () =>
      DOCUMENT_TYPES.map((type) => ({
        value: type,
        label: t(
          `playground:documentGenerator.types.${type}`,
          type.replace(/_/g, " ")
        )
      })),
    [t]
  )

  const resetDefaults = React.useCallback(() => {
    const fallbackModel =
      (defaultModel && modelMeta.has(defaultModel) && defaultModel) ||
      modelOptions[0]?.value ||
      ""
    if (modelOptions.length > 0) {
      setFormState({
        selectedModel: fallbackModel,
        manualModel: INITIAL_FORM_STATE.manualModel,
        manualProvider: INITIAL_FORM_STATE.manualProvider
      })
    } else {
      setFormState({
        selectedModel: INITIAL_FORM_STATE.selectedModel,
        manualModel: defaultModel || INITIAL_FORM_STATE.manualModel,
        manualProvider: INITIAL_FORM_STATE.manualProvider
      })
    }
    setFormState({
      customPrompt: INITIAL_FORM_STATE.customPrompt,
      useSpecificMessage: Boolean(seedMessage),
      specificMessage: seedMessage || INITIAL_FORM_STATE.specificMessage
    })
  }, [defaultModel, modelMeta, modelOptions, seedMessage])

  React.useEffect(() => {
    if (open && !initializedRef.current) {
      initializedRef.current = true
      resetDefaults()
    }
    if (!open) {
      initializedRef.current = false
    }
  }, [open, resetDefaults])

  React.useEffect(() => {
    if (!open || modelOptions.length === 0) return
    if (!selectedModel) {
      const fallback =
        (defaultModel && modelMeta.has(defaultModel) && defaultModel) ||
        modelOptions[0]?.value ||
        ""
      if (fallback) {
        setFormState({ selectedModel: fallback })
      }
    }
  }, [defaultModel, modelMeta, modelOptions, open, selectedModel])

  React.useEffect(() => {
    if (!open) return
    if (seedMessage && seedMessage !== specificMessage) {
      setFormState({
        useSpecificMessage: true,
        specificMessage: seedMessage
      })
    }
  }, [open, seedMessage, specificMessage])

  const ensureTldwClient = React.useCallback(async () => {
    if (!mounted.current) return false
    await tldwClient.initialize()
    return mounted.current
  }, [])

  const refreshDocuments = React.useCallback(async () => {
    if (!conversationId) return
    setDocsLoading(true)
    try {
      if (!(await ensureTldwClient())) return
      const res = await tldwClient.listChatDocuments({
        conversation_id: conversationId,
        limit: 50
      })
      const list = extractDocumentList(res)
      setDocuments(list)
    } catch (error) {
      if (!mounted.current) return
      message.error(formatServerRequestErrorToast(
        error, t("playground:documentGenerator.errors.load", "Could not load documents."), t
      ))
    } finally {
      setDocsLoading(false)
    }
  }, [conversationId, ensureTldwClient, message, t])

  React.useEffect(() => {
    if (!open || !conversationId) return
    void refreshDocuments()
  }, [open, conversationId, refreshDocuments])

  const loadPromptConfig = React.useCallback(async () => {
    setPromptLoading(true)
    try {
      if (!(await ensureTldwClient())) return
      const res = await tldwClient.getChatDocumentPrompt(documentType)
      promptForm.setFieldsValue({
        system_prompt: res?.system_prompt ?? "",
        user_prompt: res?.user_prompt ?? "",
        temperature: res?.temperature ?? 0.7,
        max_tokens: res?.max_tokens ?? 2000
      })
    } catch (error) {
      if (!mounted.current) return
      message.error(formatServerRequestErrorToast(
        error, t("playground:documentGenerator.errors.loadPrompt", "Could not load the prompt preset."), t
      ))
    } finally {
      setPromptLoading(false)
    }
  }, [documentType, ensureTldwClient, message, promptForm, t])

  React.useEffect(() => {
    if (!open || !showPromptPresetTools) return
    void loadPromptConfig()
  }, [open, showPromptPresetTools, documentType, loadPromptConfig])

  const refreshing = React.useRef(false)
  const refreshJobs = React.useCallback(async (manual = false) => {
    const active = jobs.filter(jobIsActive)
    if (!active.length || refreshing.current) return
    refreshing.current = true
    const reportFailure = (error: unknown) => {
      if (manual && mounted.current) message.error(formatServerRequestErrorToast(
        error, t("playground:documentGenerator.errors.jobStatus", "Could not check document generation."), t
      ))
    }
    try {
      if (!(await ensureTldwClient())) return
      const updates = new Map<string, DocumentJob>()
      const errors: unknown[] = []
      await Promise.all(active.map(async job => {
        try {
          const res = await tldwClient.getChatDocumentJob(job.job_id)
          if (!mounted.current || !res?.status) return
          updates.set(job.job_id, {
            ...job,
            status: res.status,
            progress_percentage: res.progress_percentage,
            failure: res.status === "failed" ? formatServerRequestErrorToast(
              res.error_message, t("playground:documentGenerator.errors.generate", "Could not generate the document."), t
            ) : undefined
          })
        } catch (err) {
          console.debug("Failed to refresh job", job.job_id, err)
          errors.push(err)
        }
      }))
      if (!mounted.current) return
      if (errors.length) reportFailure(errors[0])
      // A new job or a cancellation can arrive while status requests are pending.
      if (updates.size) setJobs(current => current.map(job =>
        jobIsActive(job) ? updates.get(job.job_id) ?? job : job
      ))
    } catch (error) {
      reportFailure(error)
    } finally {
      refreshing.current = false
    }
  }, [ensureTldwClient, jobs, message, t])

  const reported = React.useRef(new Set<string>())
  React.useEffect(() => {
    let completed = false
    for (const job of jobs) {
      if (jobIsActive(job) || reported.current.has(job.job_id)) continue
      reported.current.add(job.job_id)
      if (job.status === "completed") {
        completed = true
        message.success(t("playground:documentGenerator.generated", "Document generated."))
      } else if (job.status === "cancelled") {
        message.success(t("playground:documentGenerator.jobCancelled", "Job cancelled."))
      } else if (job.failure) {
        message.error(job.failure)
      }
    }
    if (completed) void refreshDocuments()
  }, [jobs, message, refreshDocuments, t])

  React.useEffect(() => {
    if (!jobs.some(jobIsActive)) return
    const id = window.setInterval(() => { void refreshJobs() }, 5000)
    return () => window.clearInterval(id)
  }, [jobs, refreshJobs])

  const handleGenerate = async () => {
    if (!conversationId) return
    if (!activeModel || !activeProvider) {
      message.error(
        t(
          "playground:documentGenerator.errors.missingModel",
          "Select a model and provider first."
        )
      )
      return
    }
    setIsGenerating(true)
    try {
      if (!(await ensureTldwClient())) return
      const payload = {
        conversation_id: conversationId,
        document_type: documentType,
        provider: activeProvider,
        model: activeModel,
        custom_prompt: customPrompt.trim() || undefined,
        specific_message:
          useSpecificMessage && specificMessage.trim()
            ? specificMessage.trim()
            : undefined,
        async_generation: asyncGeneration,
        stream: false
      }
      const res = await tldwClient.generateChatDocument(payload)
      if (!mounted.current) return
      if (res?.job_id) {
        setJobs((prev) => [
          {
            job_id: res.job_id,
            status: res.status,
            document_type: res.document_type,
            created_at: res.created_at
          },
          ...prev
        ])
        message.success(
          t(
            "playground:documentGenerator.jobQueued",
            "Document generation queued."
          )
        )
      } else {
        message.success(
          t(
            "playground:documentGenerator.generated",
            "Document generated."
          )
        )
        void refreshDocuments()
      }
    } catch (error) {
      if (!mounted.current) return
      message.error(formatServerRequestErrorToast(
        error, t("playground:documentGenerator.errors.generate", "Could not generate the document."), t
      ))
    } finally {
      setIsGenerating(false)
    }
  }

  const handleDeleteDocument = async (documentId: number) => {
    Modal.confirm({
      title: t("playground:documentGenerator.deleteTitle", "Delete document?"),
      content: t(
        "playground:documentGenerator.deleteBody",
        "This will permanently remove the generated document."
      ),
      okText: t("common:delete", "Delete"),
      okButtonProps: { danger: true },
      cancelText: t("common:cancel", "Cancel"),
      onOk: async () => {
        try {
          if (!(await ensureTldwClient())) return
          await tldwClient.deleteChatDocument(documentId)
          if (!mounted.current) return
          setDocuments((prev) => prev.filter((doc) => doc.id !== documentId))
          message.success(t("common:deleted", "Deleted"))
        } catch (error) {
          if (!mounted.current) return
          message.error(formatServerRequestErrorToast(
            error, t("playground:documentGenerator.errors.delete", "Could not delete the document."), t
          ))
        }
      }
    })
  }

  const handleCancelJob = async (jobId: string) => {
    try {
      if (!(await ensureTldwClient())) return
      await tldwClient.cancelChatDocumentJob(jobId)
      if (!mounted.current) return
      setJobs((prev) =>
        prev.map((job) =>
          job.job_id === jobId && jobIsActive(job) ? { ...job, status: "cancelled" } : job
        )
      )
    } catch (error) {
      if (!mounted.current) return
      message.error(formatServerRequestErrorToast(
        error, t("playground:documentGenerator.errors.cancel", "Could not cancel document generation."), t
      ))
    }
  }

  const savePromptConfig = async () => {
    try {
      const values = await promptForm.validateFields()
      if (!(await ensureTldwClient())) return
      await tldwClient.saveChatDocumentPrompt({
        document_type: documentType,
        system_prompt: values.system_prompt,
        user_prompt: values.user_prompt,
        temperature: values.temperature,
        max_tokens: values.max_tokens
      })
      if (!mounted.current) return
      message.success(
        t(
          "playground:documentGenerator.promptSaved",
          "Prompt preset saved."
        )
      )
    } catch (error) {
      if (hasValidationErrorFields(error)) return
      if (!mounted.current) return
      message.error(formatServerRequestErrorToast(
        error, t("playground:documentGenerator.errors.savePrompt", "Could not save the prompt preset."), t
      ))
    }
  }

  const hasChatDocuments = Boolean(capabilities?.hasChatDocuments)
  const canGenerate = React.useMemo(
    () =>
      Boolean(conversationId) &&
      Boolean(activeModel) &&
      Boolean(activeProvider) &&
      hasChatDocuments,
    [conversationId, activeModel, activeProvider, hasChatDocuments]
  )

  return (
    <Drawer
      open={open}
      onClose={onClose}
      styles={{ wrapper: { width: 480 } }}
      title={t("playground:documentGenerator.title", "Document generator")}
      destroyOnHidden={false}
    >
      {capabilities && !capabilities.hasChatDocuments && (
        <Alert
          variant="warning"
          role="status"
          aria-live="polite"
          data-testid="document-generator-capability-alert"
          className="mb-4"
        >
          {t(
            "playground:documentGenerator.unavailable",
            "Document generation is not available on this server."
          )}
        </Alert>
      )}
      {!conversationId && (
        <Alert
          variant="info"
          role="status"
          aria-live="polite"
          data-testid="document-generator-conversation-alert"
          className="mb-4"
        >
          {t(
            "playground:documentGenerator.noConversation",
            "Start a server-backed chat to generate documents."
          )}
        </Alert>
      )}

      <div className="space-y-4 text-caption">
        <div className="space-y-1">
          <div className="text-label font-semibold uppercase text-text-subtle">
            {t("playground:documentGenerator.source", "Source")}
          </div>
          <div className="break-words text-text-muted">
            {conversationId
              ? t(
                  "playground:documentGenerator.sourceId",
                  "Conversation {{id}}",
                  { id: conversationId }
                )
              : t(
                  "playground:documentGenerator.sourceMissing",
                  "No active conversation yet."
                )}
          </div>
          {seedMessageId && (
            <div className="break-words text-text-subtle">
              {t(
                "playground:documentGenerator.sourceMessageId",
                "Message {{id}}",
                { id: seedMessageId }
              )}
            </div>
          )}
        </div>

        <div className="space-y-3">
          <div>
            <div className="font-medium text-text">
              {t("playground:documentGenerator.documentType", "Document type")}
            </div>
            <Select<DocumentType>
              value={documentType}
              onChange={(value) => setFormState({ documentType: value })}
              options={docTypeOptions}
              className="w-full"
            />
          </div>

          <div>
            <div className="font-medium text-text">
              {t("playground:documentGenerator.model", "Model")}
            </div>
            {modelOptions.length > 0 ? (
              <Select
                value={selectedModel}
                onChange={(value) => setFormState({ selectedModel: value })}
                options={modelOptions}
                className="w-full"
                showSearch
                optionFilterProp="label"
              />
            ) : (
              <div className="grid grid-cols-1 gap-2">
                <Input
                  value={manualModel}
                  onChange={(e) => setFormState({ manualModel: e.target.value })}
                  placeholder={t(
                    "playground:documentGenerator.modelPlaceholder",
                    "Model ID"
                  )}
                />
                <Input
                  value={manualProvider}
                  onChange={(e) => setFormState({ manualProvider: e.target.value })}
                  placeholder={t(
                    "playground:documentGenerator.providerPlaceholder",
                    "Provider name"
                  )}
                />
              </div>
            )}
            {activeProvider && (
              <div className="mt-1 break-words text-text-subtle">
                {t(
                  "playground:documentGenerator.providerLabel",
                  "Provider: {{provider}}",
                  { provider: activeProvider }
                )}
              </div>
            )}
          </div>

          <div>
            <div className="flex items-center justify-between">
              <div className="font-medium text-text">
                {t(
                  "playground:documentGenerator.specificMessage",
                  "Focus on a specific message"
                )}
              </div>
              <Switch
                checked={useSpecificMessage}
                onChange={(value) => setFormState({ useSpecificMessage: value })}
              />
            </div>
            <Input.TextArea
              value={specificMessage}
              onChange={(e) =>
                setFormState({ specificMessage: e.target.value })
              }
              rows={3}
              disabled={!useSpecificMessage}
              placeholder={t(
                "playground:documentGenerator.specificMessagePlaceholder",
                "Optional: paste a message excerpt to focus on."
              )}
              className="mt-2"
            />
          </div>

          <div>
            <div className="font-medium text-text">
              {t("playground:documentGenerator.customPrompt", "Custom prompt")}
            </div>
            <Input.TextArea
              value={customPrompt}
              onChange={(e) => setFormState({ customPrompt: e.target.value })}
              rows={3}
              placeholder={t(
                "playground:documentGenerator.customPromptPlaceholder",
                "Optional instructions for the generated document."
              )}
            />
          </div>

          <div className="flex items-center justify-between">
            <div className="font-medium text-text">
              {t(
                "playground:documentGenerator.asyncGeneration",
                "Generate asynchronously"
              )}
            </div>
            <Switch
              checked={asyncGeneration}
              onChange={(value) => setFormState({ asyncGeneration: value })}
            />
          </div>
        </div>

        {showPromptPresetTools && (
          <div className="rounded-md border border-border bg-surface2 p-3">
            <div className="flex items-center justify-between">
              <div>
                <div className="font-semibold text-text">
                  {t(
                    "playground:documentGenerator.promptPresetTitle",
                    "Prompt preset"
                  )}
                </div>
                <div className="text-text-muted">
                  {t(
                    "playground:documentGenerator.promptPresetHint",
                    "Customize the system/user prompts used for this document type."
                  )}
                </div>
              </div>
              <Tooltip
                title={t(
                  "playground:documentGenerator.promptReload",
                  "Reload from server"
                ) as string}
              >
                <Button
                  size="small"
                  onClick={() => void loadPromptConfig()}
                  loading={promptLoading}
                  aria-label={t(
                    "playground:documentGenerator.promptReload",
                    "Reload from server"
                  ) as string}
                  title={t(
                    "playground:documentGenerator.promptReload",
                    "Reload from server"
                  ) as string}
                >
                  <RefreshCw className="h-3 w-3" />
                </Button>
              </Tooltip>
            </div>
            <div className="mt-3">
              <Form form={promptForm} layout="vertical">
                <Form.Item
                  name="system_prompt"
                  label={t(
                    "playground:documentGenerator.systemPrompt",
                    "System prompt"
                  )}
                  rules={[{ required: true }]}
                >
                  <Input.TextArea rows={3} />
                </Form.Item>
                <Form.Item
                  name="user_prompt"
                  label={t(
                    "playground:documentGenerator.userPrompt",
                    "User prompt"
                  )}
                  rules={[{ required: true }]}
                >
                  <Input.TextArea rows={3} />
                </Form.Item>
                <div className="grid grid-cols-2 gap-3">
                  <Form.Item
                    name="temperature"
                    label={t(
                      "playground:documentGenerator.temperature",
                      "Temperature"
                    )}
                  >
                    <InputNumber min={0} max={2} step={0.1} className="w-full" />
                  </Form.Item>
                  <Form.Item
                    name="max_tokens"
                    label={t(
                      "playground:documentGenerator.maxTokens",
                      "Max tokens"
                    )}
                  >
                    <InputNumber min={100} max={10000} step={50} className="w-full" />
                  </Form.Item>
                </div>
                <div className="flex justify-end">
                  <Button
                    onClick={savePromptConfig}
                    type="primary"
                    title={t("common:save", "Save") as string}
                  >
                    {t("common:save", "Save")}
                  </Button>
                </div>
              </Form>
            </div>
          </div>
        )}

        <ModalFooter
          align="left"
          hideCancel
          data-testid="document-generator-drawer-footer"
          actions={[
            {
              label: t("common:generate", "Generate"),
              onClick: () => {
                void handleGenerate()
              },
              loading: isGenerating,
              disabled: !canGenerate,
              title: t("common:generate", "Generate") as string,
              variant: "primary"
            },
            {
              label: t("common:refresh", "Refresh"),
              onClick: () => {
                void refreshDocuments()
              },
              disabled: !conversationId,
              title: t("common:refresh", "Refresh") as string
            }
          ]}
        />

        <div className="space-y-2">
          <div className="text-label font-semibold uppercase text-text-subtle">
            {t(
              "playground:documentGenerator.documentsTitle",
              "Generated documents"
            )}
          </div>
          {docsLoading ? (
            <div className="text-text-muted">
              {t("playground:documentGenerator.loading", "Loading…")}
            </div>
          ) : documents.length === 0 ? (
            <div className="text-text-muted">
              {t(
                "playground:documentGenerator.noDocuments",
                "No documents yet."
              )}
            </div>
          ) : (
            <div className="space-y-2">
              {documents.map((doc) => (
                <div
                  key={doc.id}
                  className="rounded-md border border-border bg-surface p-2"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0 flex-1 basis-32 break-words">
                      <div className="text-body font-medium text-text">
                        {doc.title || doc.document_type || "Document"}
                      </div>
                      <div className="text-text-subtle">
                        {doc.document_type && (
                          <span className="mr-2">
                            {t(
                              `playground:documentGenerator.types.${doc.document_type}`,
                              doc.document_type?.replace(/_/g, " ")
                            )}
                          </span>
                        )}
                        {formatTimestamp(doc.created_at)}
                      </div>
                    </div>
                    <div className="flex items-center gap-1">
                      <Button
                        size="small"
                        onClick={() => setActiveDoc(doc)}
                        title={t("common:view", "View") as string}
                      >
                        {t("common:view", "View")}
                      </Button>
                      <Button
                        size="small"
                        danger
                        onClick={() => handleDeleteDocument(doc.id)}
                        aria-label={t("common:delete", "Delete") as string}
                        title={t("common:delete", "Delete") as string}
                      >
                        <Trash2 className="h-3 w-3" />
                      </Button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {jobs.length > 0 && (
          <div className="space-y-2">
            <div className="text-label font-semibold uppercase text-text-subtle">
              {t(
                "playground:documentGenerator.jobsTitle",
                "Generation jobs"
              )}
            </div>
            <div className="space-y-2">
              {jobs.map((job) => (
                <div
                  key={job.job_id}
                  className="rounded-md border border-border bg-surface2 p-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0 flex-1 basis-32 break-words">
                      <div className="flex flex-wrap items-center gap-2">
                        <Tag>{job.document_type || "doc"}</Tag>
                        <span className="text-text-subtle">
                          {job.status || "pending"}
                        </span>
                      </div>
                      <div className="text-text-subtle">
                        {job.job_id}
                      </div>
                      {job.progress_percentage != null && (
                        <div className="text-text-subtle">
                          {t(
                            "playground:documentGenerator.progress",
                            "{{percent}}% complete",
                            { percent: job.progress_percentage }
                          )}
                        </div>
                      )}
                      {job.failure && (
                        <div className="text-danger">
                          {job.failure}
                        </div>
                      )}
                    </div>
                    <div className="flex items-center gap-1">
                      <Button
                        size="small"
                        disabled={!jobIsActive(job)}
                        onClick={() => void refreshJobs(true)}
                        title={t("common:refresh", "Refresh") as string}
                      >
                        {t("common:refresh", "Refresh")}
                      </Button>
                      {jobIsActive(job) && (
                        <Button
                          size="small"
                          danger
                          onClick={() => handleCancelJob(job.job_id)}
                          title={t("common:cancel", "Cancel") as string}
                        >
                          {t("common:cancel", "Cancel")}
                        </Button>
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      <Modal
        open={Boolean(activeDoc)}
        onCancel={() => setActiveDoc(null)}
        footer={null}
        width={720}
        title={activeDoc?.title || activeDoc?.document_type || "Document"}
      >
        {activeDoc?.content ? (
          <React.Suspense
            fallback={
              <div className="text-body text-text-muted">
                {t("playground:documentGenerator.loading", "Loading…")}
              </div>
            }
          >
            <Markdown
              message={activeDoc.content}
              className="prose max-w-none dark:prose-invert"
            />
          </React.Suspense>
        ) : (
          <div className="text-body text-text-muted">
            {t(
              "playground:documentGenerator.noContent",
              "No content available."
            )}
          </div>
        )}
      </Modal>
    </Drawer>
  )
}

export default DocumentGeneratorDrawer
