import { useState, useEffect, useMemo, useRef, useCallback } from 'react'
import { Modal, Button, Select, Input, Spin } from 'antd'
import { useSelectedModel } from '@/hooks/chat/useSelectedModel'
import { useTranslation } from 'react-i18next'
import { bgRequest, bgStream } from '@/services/background-proxy'
import { tldwModels } from '@/services/tldw'
import { ANALYSIS_PRESETS } from "@/components/Media/analysisPresets"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { createSafeStorage } from "@/utils/safe-storage"
import { parseProviderQualifiedModelSelection, resolveApiProviderForModel } from "@/utils/resolve-api-provider"
import { quickIngestAuthority, useQuickIngestAuthority } from "@/services/tldw/quick-ingest-authority"
import { buildFriendlyErrorMessage, decodeChatErrorPayload } from "@/utils/chat-error-message"
import { parseBillingLimitError } from "@/utils/billing-error"
import { DEFAULT_ANALYSIS_SUMMARY_PROMPT } from "@/utils/default-prompts"
import {
  extractMediaDetailAnalysis
} from "@/utils/media-detail-content"

interface AnalysisTimeoutConfig {
  chatRequestTimeoutMs?: number
  requestTimeoutMs?: number
  chatStreamIdleTimeoutMs?: number
  streamIdleTimeoutMs?: number
}

interface SavedAnalysisPrompts {
  systemPrompt?: string
  userPrefix?: string
}

interface AnalysisModalProps {
  open: boolean
  onClose: () => void
  mediaId: string | number
  onAnalysisGenerated?: (analysisText: string, prompt?: string) => void
}

const MIN_ANALYSIS_TIMEOUT_MS = 120_000
const MIN_ANALYSIS_STREAM_IDLE_TIMEOUT_MS = 120_000
const LOCAL_TIMEOUT_STORAGE = createSafeStorage({ area: 'local' })

const toPositiveNumber = (value: unknown): number => {
  const num = Number(value)
  return Number.isFinite(num) && num > 0 ? num : 0
}

const normalizePersistedModelSelection = (value: unknown): string => {
  if (typeof value !== 'string') return ''
  const trimmed = value.trim()
  if (!trimmed) return ''
  try {
    const parsed = JSON.parse(trimmed)
    return typeof parsed === 'string' ? parsed.trim() : trimmed
  } catch {
    return trimmed
  }
}

const isUsageLimitError = (error: unknown) =>
  (error as { status?: number } | null)?.status === 402

const readAnalysisFrame = (chunk: string): {
  delta: string | null
  sourceHash?: string
  terminalError: boolean
} | null => {
  let payload = chunk.trim()
  if (payload.startsWith('data:')) payload = payload.slice(5).trim()
  if (!payload || payload === '[DONE]') return null
  try {
    const parsed = JSON.parse(payload)
    const delta =
      parsed?.choices?.[0]?.delta?.content ??
      parsed?.choices?.[0]?.message?.content ??
      parsed?.choices?.[0]?.text ??
      parsed?.content
    return {
      delta: typeof delta === 'string' ? delta : null,
      sourceHash: parsed?.tldw_media_source_sha256,
      terminalError: parsed?.event === 'stream_transport_interrupted' || Boolean(parsed?.error),
    }
  } catch {
    return null
  }
}

const getAnalysisErrorCode = (error: unknown): string | undefined => {
  const failure = error as { code?: string; details?: { detail?: { code?: string } } } | null
  return failure?.details?.detail?.code || failure?.code
}

const isAnalysisSizeError = (error: unknown): boolean => {
  const code = getAnalysisErrorCode(error)
  return (error as { status?: number } | null)?.status === 413 || code === 'media_analysis_too_large' ||
    code === 'media_analysis_context_too_large' || code === 'context_length_exceeded' ||
    code === 'model_context_window_exceeded'
}

export function AnalysisModal(props: AnalysisModalProps) {
  const owner = useQuickIngestAuthority()
  const captured = owner ? quickIngestAuthority.capture({ sessionBound: false }) : null
  return captured ? <OwnedAnalysisModal key={JSON.stringify([owner, captured.authorityRevision, props.mediaId])} {...props} /> : null
}

function OwnedAnalysisModal({
  open,
  onClose,
  mediaId,
  onAnalysisGenerated
}: AnalysisModalProps) {
  const operation = useMemo(() => quickIngestAuthority.capture({ sessionBound: false }), [])
  const { t } = useTranslation(['review', 'common'])
  const messageApi = useAntdMessage()
  const { selectedModel, setSelectedModel } = useSelectedModel()
  const [modelsLoading, setModelsLoading] = useState(open)
  const [models, setModels] = useState<Array<{
    id: string; name?: string; modelId: string; requestModel: string; provider?: string; providerConflict: boolean
  }>>([])
  const [systemPrompt, setSystemPrompt] = useState(DEFAULT_ANALYSIS_SUMMARY_PROMPT)
  const [userPrefix, setUserPrefix] = useState('')
  const [generating, setGenerating] = useState(false)
  const [showPresets, setShowPresets] = useState(false)
  const [outcome, setOutcome] = useState<'summary' | 'claims' | 'custom'>(
    'summary',
  )
  const [advanced, setAdvanced] = useState(false)
  const [savedAnalysisVersion, setSavedAnalysisVersion] = useState<
    string | null
  >(null)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [analysisPreview, setAnalysisPreview] = useState("")
  const [cancelledGeneration, setCancelledGeneration] = useState(false)
  const activeAbortControllerRef = useRef<AbortController | null>(null)
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const cancelledByUserRef = useRef(false)

  const buildTimeoutMessage = () => {
    const summary = t('common:error.friendlyTimeoutSummary', 'Your chat timed out.')
    const hint = t(
      'common:error.friendlyTimeoutHint',
      'The server stopped streaming responses. Try again, or open Health & diagnostics to check server status.'
    )
    return `${summary} ${hint}`.trim()
  }

  const isTimeoutError = (err: unknown) => {
    const msg =
      err instanceof Error
        ? err.message
        : typeof err === "string"
          ? err
          : ""
    const lowered = msg.toLowerCase()
    return (
      lowered.includes("timeout") ||
      lowered.includes("timed out")
    )
  }

  const isAbortError = (err: unknown) => {
    if (err instanceof Error && err.name === 'AbortError') return true
    const msg =
      err instanceof Error
        ? err.message
        : typeof err === 'string'
          ? err
          : ''
    return msg.toLowerCase().includes('abort')
  }

  const presets = useMemo(
    () =>
      ANALYSIS_PRESETS.map((preset) => ({
        name: t(preset.nameKey, preset.nameDefault),
        system: preset.systemPrompt,
        user: preset.userPrefix ?? ''
      })),
    [t]
  )
  const normalizedSelectedModel = useMemo(
    () => normalizePersistedModelSelection(selectedModel),
    [selectedModel]
  )
  const selectedModelKey = useMemo(() => {
    if (!normalizedSelectedModel) return undefined
    return normalizedSelectedModel.startsWith("tldw:")
      ? normalizedSelectedModel
      : `tldw:${normalizedSelectedModel}`
  }, [normalizedSelectedModel])
  const effectiveModelKey = useMemo(() => {
    if (modelsLoading || models.length === 0) return undefined
    const selection = parseProviderQualifiedModelSelection(selectedModelKey)
    const modelId = selection.modelId.replace(/^tldw:/, "")
    const matches = models.filter((model) =>
      !model.providerConflict && model.modelId === modelId &&
      (!selection.provider || model.provider === selection.provider)
    )
    if (matches.length === 1) return matches[0].id
    if (matches.length > 1 || selection.provider) return undefined
    // Preserve removed unqualified-model recovery without choosing an ambiguous ID.
    const first = models[0]
    return !first.providerConflict && models.filter((model) => model.modelId === first.modelId).length === 1
      ? first.id
      : undefined
  }, [models, modelsLoading, selectedModelKey])
  useEffect(() => {
    if (!open) {
      setAnalysisPreview("")
      setSavedAnalysisVersion(null)
      setCancelledGeneration(false)
    }
  }, [open])

  const clearGenerationTimer = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
  }, [])

  const handleCancelGeneration = useCallback((showMessage = true) => {
    cancelledByUserRef.current = true
    try {
      activeAbortControllerRef.current?.abort()
    } catch {}
    clearGenerationTimer()
    setGenerating(false)
    setElapsedSeconds(0)
    setAnalysisPreview('')
    setCancelledGeneration(true)
    if (showMessage) {
      messageApi.info(t('mediaPage.analysisGenerationCancelled', 'Analysis generation cancelled'))
    }
  }, [clearGenerationTimer, messageApi, t])

  useEffect(() => {
    return () => {
      try {
        activeAbortControllerRef.current?.abort()
      } catch {}
      clearGenerationTimer()
    }
  }, [clearGenerationTimer])

  const handleModalClose = useCallback(() => {
    if (generating) {
      handleCancelGeneration(false)
    }
    onClose()
  }, [generating, handleCancelGeneration, onClose])

  const getAnalysisTimeouts = async () => {
    try {
      const cfg = await LOCAL_TIMEOUT_STORAGE
        .get<AnalysisTimeoutConfig>('tldwConfig')
        .catch(() => null)
      const configuredRequest =
        toPositiveNumber(cfg?.chatRequestTimeoutMs) ||
        toPositiveNumber(cfg?.requestTimeoutMs)
      const configuredStreamIdle =
        toPositiveNumber(cfg?.chatStreamIdleTimeoutMs) ||
        toPositiveNumber(cfg?.streamIdleTimeoutMs)
      return {
        requestTimeoutMs: Math.max(configuredRequest, MIN_ANALYSIS_TIMEOUT_MS),
        streamIdleTimeoutMs: Math.max(configuredStreamIdle, MIN_ANALYSIS_STREAM_IDLE_TIMEOUT_MS)
      }
    } catch {
      return {
        requestTimeoutMs: MIN_ANALYSIS_TIMEOUT_MS,
        streamIdleTimeoutMs: MIN_ANALYSIS_STREAM_IDLE_TIMEOUT_MS
      }
    }
  }

  // Check the current server catalog each time analysis opens.
  useEffect(() => {
    if (!open) {
      setModels([])
      setModelsLoading(true)
      return
    }
    let cancelled = false
    ;(async () => {
      try {
        const chatModels = await tldwModels.getChatModels(true, { requireFresh: true })
        const allModels = chatModels.map((m) => {
          const parsed = parseProviderQualifiedModelSelection(m.id)
          const metadataProvider = parseProviderQualifiedModelSelection(
            `${m.chatProvider || m.provider || ""}:model`
          ).provider
          const providerConflict = Boolean(parsed.provider && metadataProvider && parsed.provider !== metadataProvider)
          const provider = parsed.provider || metadataProvider
          const modelId = parsed.modelId.replace(/^tldw:/, "")
          return {
            id: `tldw:${provider ? `${provider}:` : ""}${modelId}`,
            name: m.name || m.id,
            modelId,
            requestModel: m.id.replace(/^tldw:/, ""),
            provider,
            providerConflict,
          }
        })
        if (!cancelled) {
          setModels(allModels || [])
        }
      } catch {
        if (!cancelled) {
          console.warn('Analysis model catalog unavailable')
          setModels([])
        }
      } finally {
        if (!cancelled) setModelsLoading(false)
      }
    })()

    return () => {
      cancelled = true
    }
  }, [open])

  // Load saved prompts from storage
  useEffect(() => {
    if (open) {
      let cancelled = false
      ;(async () => {
        try {
          const storage = createSafeStorage({ area: 'local' })
          const data = await storage.get<SavedAnalysisPrompts>('media:analysisPrompts').catch(() => null)
          if (!cancelled && data && typeof data === 'object') {
            if (typeof data.systemPrompt === 'string') setSystemPrompt(data.systemPrompt)
            if (typeof data.userPrefix === 'string') setUserPrefix(data.userPrefix)
          }
        } catch (err) {
          console.warn('Failed to load saved prompts:', err)
        }
      })()

      return () => {
        cancelled = true
      }
    }
  }, [open])

  const handleSaveAsDefault = async () => {
    try {
      const storage = createSafeStorage({ area: 'local' })
      await storage.set('media:analysisPrompts', { systemPrompt, userPrefix })
      messageApi.success(t('mediaPage.savedAsDefault', 'Saved as default prompts'))
    } catch {
      messageApi.error(t('mediaPage.savePromptsFailed', 'Failed to save prompts'))
    }
  }

  const handleGenerate = async () => {
    const effectiveModel = effectiveModelKey
    if (!effectiveModel) {
      messageApi.warning(
        t(
          'mediaPage.noModelSelected',
          'Select a model before generating analysis'
        )
      )
      return
    }
    if (generating || (activeAbortControllerRef.current && !activeAbortControllerRef.current.signal.aborted)) return
    operation.assertCurrent()
    const catalogModel = models.find((model) => model.id === effectiveModel)
    const normalizedModel = catalogModel?.requestModel || effectiveModel.replace(/^tldw:/, "").trim()
    cancelledByUserRef.current = false
    setCancelledGeneration(false)
    const abortController = new AbortController()
    activeAbortControllerRef.current = abortController
    const signal = AbortSignal.any([operation.signal, abortController.signal])
    setGenerating(true)
    setElapsedSeconds(0)
    setAnalysisPreview("")
    setSavedAnalysisVersion(null)
    const startTime = Date.now()
    timerRef.current = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startTime) / 1000))
    }, 1000)
    const saveAsVersion = async (analysisText: string, sourceHash?: string) => {
      if (!mediaId || !sourceHash || !/^[0-9a-f]{64}$/.test(sourceHash)) return false
      try {
        let savedDetail = await bgRequest<any>({
          servicePromptConfig: operation.requestScope.config,
          abortSignal: signal,
          path: `/api/v1/media/${mediaId}/versions`,
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: {
            analysis_content: analysisText,
            source_sha256: sourceHash,
            prompt: systemPrompt
          }
        })
        if (cancelledByUserRef.current || signal.aborted)
          return false
        let persistedAnalysis = extractMediaDetailAnalysis(savedDetail)
        if (persistedAnalysis.trim() !== analysisText.trim()) {
          const refreshedDetail = await bgRequest<any>({
            servicePromptConfig: operation.requestScope.config,
            abortSignal: signal,
            path: `/api/v1/media/${mediaId}`,
            method: 'GET'
          })
          persistedAnalysis = extractMediaDetailAnalysis(refreshedDetail)
          savedDetail = refreshedDetail
        }
        if (cancelledByUserRef.current || signal.aborted)
          return false
        const matches = persistedAnalysis.trim() === analysisText.trim()
        if (matches) {
          const versions = Array.isArray(savedDetail?.versions)
            ? savedDetail.versions
            : []
          const matchingVersions = versions.filter(
            (version: { analysis_content?: string }) =>
              version.analysis_content?.trim() === analysisText.trim(),
          )
          const versionNumber = Math.max(
            0,
            ...matchingVersions.map(
              (version: { version_number?: number }) =>
                Number(version.version_number) || 0,
            ),
          )
          setSavedAnalysisVersion(
            String(versionNumber || savedDetail?.version_number || 'latest'),
          )
        }
        return matches
      } catch (err) {
        if (getAnalysisErrorCode(err) === 'media_analysis_source_changed') throw err
        console.error('Failed to save analysis as version:', err)
        return false
      }
    }

    try {
      const resolvedApiProvider = await resolveApiProviderForModel({ modelId: effectiveModel })
      if (signal.aborted) return
      operation.assertCurrent()
      const { requestTimeoutMs, streamIdleTimeoutMs } = await getAnalysisTimeouts()
      const analysisPath = `/api/v1/chat/completions/media/${mediaId}` as const
      const requestBody = {
        model: normalizedModel || effectiveModel,
        ...(resolvedApiProvider ? { api_provider: resolvedApiProvider } : {}),
        messages: [
          { role: 'system', content: systemPrompt },
          {
            role: 'user',
            content: userPrefix
          }
        ]
      }

      let analysisText = ''
      let sourceHash: string | undefined
      let streamError: unknown = null

      try {
        let lastPreviewAt = 0
        let streamedText = ""
        let firstFrame = true
        for await (const chunk of bgStream({
          servicePromptConfig: operation.requestScope.config,
          path: analysisPath,
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: { ...requestBody, stream: true },
          expectDoneSentinel: true,
          streamIdleTimeoutMs,
          abortSignal: signal
        })) {
          if (cancelledByUserRef.current || signal.aborted) {
            return
          }
          const frame = readAnalysisFrame(chunk)
          if (!frame) continue
          if (frame.terminalError) throw new Error('Analysis stream ended before completion')
          if (firstFrame) {
            sourceHash = frame.sourceHash
            firstFrame = false
          }
          const { delta } = frame
          if (delta) {
            streamedText += delta
            analysisText = streamedText
            const now = Date.now()
            if (now - lastPreviewAt > 120) {
              setAnalysisPreview(streamedText)
              lastPreviewAt = now
            }
          }
        }
        if (analysisText) {
          setAnalysisPreview(analysisText)
        }
      } catch (err) {
        if (cancelledByUserRef.current || signal.aborted || isAbortError(err)) {
          return
        }
        if (isUsageLimitError(err)) throw err
        if (isAnalysisSizeError(err) || getAnalysisErrorCode(err) === 'media_analysis_no_content') throw err
        streamError = err
      }

      if (cancelledByUserRef.current || signal.aborted) return
      if (streamError) { analysisText = ''; setAnalysisPreview('') }
      if (!analysisText) {
        const resp = await bgRequest<any>({
          abortSignal: signal,
          servicePromptConfig: operation.requestScope.config,
          path: analysisPath,
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: { ...requestBody, stream: false },
          timeoutMs: requestTimeoutMs
        })
        analysisText =
          resp?.choices?.[0]?.message?.content || resp?.content || ''
        sourceHash = resp?.tldw_media_source_sha256
        if (analysisText) setAnalysisPreview(analysisText)
      }
      if (cancelledByUserRef.current || signal.aborted) return

      if (!analysisText) {
        messageApi.error(t('mediaPage.noAnalysisReturned', 'No analysis returned from API'))
        return
      }

      const persisted = await saveAsVersion(analysisText, sourceHash)
      if (cancelledByUserRef.current || signal.aborted) return
      if (persisted) {
        onAnalysisGenerated?.(analysisText, systemPrompt)
        messageApi.success(t('mediaPage.analysisGeneratedAndSaved', 'Analysis generated and saved'))
      } else {
        messageApi.error(t('mediaPage.analysisSaveFailed', 'Failed to save analysis to media item'))
      }
    } catch (err) {
      if (cancelledByUserRef.current || signal.aborted || isAbortError(err)) {
        return
      }
      if (isUsageLimitError(err)) {
        messageApi.error(
          parseBillingLimitError(err)?.category === 'llm_tokens_month'
            ? t('mediaPage.analysisMonthlyTokenLimit', 'Your workspace reached its monthly AI token limit. Check your usage limits or contact support.')
            : t('mediaPage.analysisUsageLimit', 'This analysis exceeds a usage limit. Check your usage limits or contact support.')
        )
        return
      }
      if (getAnalysisErrorCode(err) === 'media_analysis_source_changed') {
        messageApi.error(t('mediaPage.analysisSourceChanged', 'This item changed during analysis. Run the analysis again.'))
      } else if (getAnalysisErrorCode(err) === 'media_analysis_no_content') {
        messageApi.warning(t('mediaPage.noContentForAnalysis', 'No content available for analysis'))
      } else if (getAnalysisErrorCode(err) === 'media_analysis_too_large') {
        messageApi.error(t('mediaPage.analysisItemSizeLimit', 'This item exceeds the analysis size limit. Split it into smaller parts.'))
      } else if (isAnalysisSizeError(err)) {
        messageApi.error(t(
          'mediaPage.analysisTooLarge',
          'This item is too large to analyze in one request. Choose a model with a larger context window or split the item into smaller parts.'
        ))
      } else if (isTimeoutError(err)) {
        messageApi.error(buildTimeoutMessage())
      } else {
        const errorText = String((err as Error)?.message || err || '').toLowerCase()
        const friendly = decodeChatErrorPayload(buildFriendlyErrorMessage(err))
        messageApi.error(
          errorText.includes('analysis api provider is required')
            ? t(
                'mediaPage.analysisProviderRequired',
                'Choose an analysis provider, then retry analysis.'
              )
            : friendly
              ? `${friendly.summary} ${friendly.hint}`
              : t('mediaPage.analysisRetry', 'Analysis failed. Try again or choose another model.')
        )
      }
      console.warn('Analysis generation failed:', isAnalysisSizeError(err) ? 'too_large' : isTimeoutError(err) ? 'timeout' : 'provider_failure')
    } finally {
      if (activeAbortControllerRef.current === abortController) {
        clearGenerationTimer()
        activeAbortControllerRef.current = null
        setGenerating(false)
        setElapsedSeconds(0)
      }
    }
  }

  return (
    <Modal
      title={t('mediaPage.generateAnalysis', 'Generate Analysis')}
      open={open}
      onCancel={handleModalClose}
      width={700}
      footer={[
        <Button key="save" onClick={handleSaveAsDefault}>
          {t('mediaPage.savePromptDefaults', {
            defaultValue: 'Save prompt defaults',
          })}
        </Button>,
        <Button key="cancel" onClick={handleModalClose}>
          {t('common:cancel', 'Cancel')}
        </Button>,
        generating ? (
          <Button key="cancel-generation" danger onClick={() => handleCancelGeneration(true)}>
            {t('mediaPage.cancelGeneration', 'Cancel generation')}
          </Button>
        ) : null,
        <Button
          key="generate"
          type="primary"
          loading={generating}
          onClick={handleGenerate}
          disabled={
            !effectiveModelKey
          }
        >
          {t('mediaPage.generateAnalysis', 'Generate Analysis')}
        </Button>
      ].filter(Boolean)}
    >
      <div className="space-y-4">
        <div
          className="flex flex-wrap gap-2"
          role="group"
          aria-label={t('mediaPage.analysisOutcome', {
            defaultValue: 'Analysis outcome',
          })}
        >
          {(['summary', 'claims', 'custom'] as const).map((choice) => (
            <Button
              key={choice}
              type={outcome === choice ? 'primary' : 'default'}
              aria-pressed={outcome === choice}
              onClick={() => {
                setOutcome(choice)
                if (choice === 'summary') {
                  setSystemPrompt(DEFAULT_ANALYSIS_SUMMARY_PROMPT)
                  setUserPrefix('')
                }
                if (choice === 'claims') {
                  setSystemPrompt(
                    'Extract the key takeaways and verifiable assertions from the source. For each point, quote supporting evidence, note uncertainty, and distinguish evidence from conclusions.',
                  )
                  setUserPrefix('')
                }
                setAdvanced(choice === 'custom')
              }}
            >
              {choice === 'summary'
                ? t('mediaPage.summaryOutcome', { defaultValue: 'Summary' })
                : choice === 'claims'
                  ? t('mediaPage.claimsOutcome', { defaultValue: 'Key takeaways' })
                  : t('mediaPage.customOutcome', {
                      defaultValue: 'Custom analysis',
                    })}
            </Button>
          ))}
        </div>
        {savedAnalysisVersion && (
          <p role="status" className="rounded-md border border-success/40 bg-success/10 px-2.5 py-1.5 text-xs text-success">
            {t('mediaPage.savedAnalysisVersion', {
              defaultValue: 'Saved analysis · version {{version}}',
              version: savedAnalysisVersion,
            })}
          </p>
        )}
        {cancelledGeneration && !generating && (
          <div className="rounded-md border border-warn/40 bg-warn/10 p-2 text-xs text-warn">
            {t('mediaPage.analysisGenerationCancelled', 'Analysis generation cancelled')}
          </div>
        )}
        {/* M9: Show indeterminate spinner with elapsed time instead of misleading progress bar */}
        {generating && (
          <div className="rounded-md border border-primary bg-surface2 p-3">
            <div className="flex items-center gap-3">
              <Spin size="small" />
              <div className="flex-1">
                <div className="text-sm font-medium text-primaryStrong">
                  {t('mediaPage.generatingAnalysis', 'Generating analysis...')}
                </div>
                <div className="text-xs text-primary">
                  {t('mediaPage.elapsedTime', 'Elapsed: {{seconds}}s', { seconds: elapsedSeconds })}
                </div>
              </div>
            </div>
          </div>
        )}
        {(generating || analysisPreview) && (
          <div aria-live="polite">
            <label className="block text-sm font-medium text-text mb-2">
              {t('mediaPage.analysis', 'Analysis')}
            </label>
            <Input.TextArea
              value={analysisPreview}
              placeholder={t('mediaPage.generatingAnalysis', 'Generating analysis...')}
              rows={6}
              readOnly
              className="text-sm"
            />
          </div>
        )}
        <div>
          <label
            htmlFor="media-analysis-model"
            className="block text-sm font-medium text-text mb-2">
            {t('mediaPage.model', 'Model')}
          </label>
          <Select
            id="media-analysis-model"
            aria-label={t('mediaPage.model', 'Model')}
            value={effectiveModelKey}
            loading={modelsLoading}
            onChange={(value) => {
              void setSelectedModel(value).catch(() => {
                messageApi.error(t('mediaPage.modelSelectionSaveFailed', 'The model choice could not be saved on this device. Select it again to retry.'))
              })
            }}
            className="w-full"
            placeholder={t('mediaPage.selectModel', 'Select a model')}
            notFoundContent={
              models.length === 0
                ? t('mediaPage.noModelsAvailable', 'No models available')
                : undefined
            }
          >
            {models.map((model) => (
              <Select.Option key={model.id} value={model.id} disabled={model.providerConflict}>
                {model.name || model.id}
              </Select.Option>
            ))}
          </Select>
          {!modelsLoading && !models.some((model) => !model.providerConflict) && (
            <p role="status" className="mt-2 text-sm text-text-secondary">
              {t('mediaPage.analysisNoAvailableModels', 'No models are available for analysis. Check your server connection and provider setup, then reopen this dialog.')}
            </p>
          )}
        </div>

        <Button onClick={() => setAdvanced(value => !value)} aria-expanded={advanced}>{t('mediaPage.advancedAnalysis', { defaultValue: 'Advanced' })}</Button>
        {advanced && <>
        <div>
          <div className="flex items-center justify-between mb-2">
            <label className="block text-sm font-medium text-text">
              {t('mediaPage.promptPresets', 'Prompt Presets')}
            </label>
            <Button
              size="small"
              type="link"
              onClick={() => setShowPresets(!showPresets)}
            >
              {showPresets
                ? t('mediaPage.hidePresets', 'Hide Presets')
                : t('mediaPage.showPresets', 'Show Presets')}
            </Button>
          </div>
          {showPresets && (
            <div className="flex flex-wrap gap-2 mb-3">
              {presets.map((preset, idx) => (
                <Button
                  key={idx}
                  size="small"
                  onClick={() => {
                    setSystemPrompt(preset.system)
                    setUserPrefix(preset.user)
                  }}
                >
                  {preset.name}
                </Button>
              ))}
            </div>
          )}
        </div>

        {/* System Prompt */}
        <div>
          <label
            htmlFor="systemPrompt"
            className="block text-sm font-medium text-text mb-2">
            {t('mediaPage.systemPromptLabel', 'System Prompt')}
          </label>
          <Input.TextArea
            id="systemPrompt"
            aria-label={t('mediaPage.systemPromptLabel', 'System Prompt')}
            value={systemPrompt}
            onChange={(e) => setSystemPrompt(e.target.value)}
            rows={4}
            placeholder={t(
              'mediaPage.systemPromptPlaceholder',
              'Enter system prompt...'
            )}
            className="text-sm"
          />
        </div>

        {/* User Prefix */}
        <div>
          <label
            htmlFor="userPromptPrefix"
            className="block text-sm font-medium text-text mb-2">
            {t('mediaPage.userPromptPrefixLabel', 'User Prompt Prefix')}
            <span className="text-xs text-text-muted ml-2">
              {t(
                'mediaPage.prependedBeforeContent',
                '(prepended before content)'
              )}
            </span>
          </label>
          <Input.TextArea
            id="userPromptPrefix"
            aria-label={t('mediaPage.userPromptPrefixLabel', 'User Prompt Prefix')}
            value={userPrefix}
            onChange={(e) => setUserPrefix(e.target.value)}
            rows={3}
            placeholder={t(
              'mediaPage.userPrefixPlaceholder',
              'Optional: Enter text to prepend before the media content...'
            )}
            className="text-sm"
          />
        </div>
        </>}
      </div>
    </Modal>
  )
}
