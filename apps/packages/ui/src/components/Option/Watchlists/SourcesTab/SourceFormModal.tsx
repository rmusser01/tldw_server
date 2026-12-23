import React, { useEffect, useLayoutEffect, useRef, useState } from "react"
import { Button, Form, Input, Modal, Select, Switch } from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useAntdModal } from "@/hooks/useAntdModal"
import { ExternalLink } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives"
import { fetchWatchlistGroups, testWatchlistSource, testWatchlistSourceDraft } from "@/services/watchlists"
import type { JobPreviewResult, SourcePreviewDiagnostics, SourceType, WatchlistGroup } from "@/types/watchlists"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { formatErrorMessage } from "@/utils/format-error-message"
import { buildWatchlistsModalChrome, useWatchlistsViewport } from "../shared"
import { mapWatchlistsError } from "../shared/watchlists-error"
import {
  buildSourceSettingsPayload,
  SOURCE_SETTINGS_FORM_FIELDS,
  sourceSettingsAreEqual,
  sourceSettingsToFormValues
} from "./source-settings"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"

type SourceFormMode = "create" | "edit"

type SourceFormInitialValues = {
  id?: number
  name: string
  url: string
  source_type: SourceType
  tags?: string[]
  group_ids?: number[]
  settings?: Record<string, unknown> | null
}

interface SourceFormModalProps {
  open: boolean
  onClose: () => void
  onSubmit: (values: {
    name: string
    url: string
    source_type: SourceType
    tags: string[]
    group_ids?: number[]
    settings?: Record<string, unknown> | null
  }) => Promise<void>
  initialValues?: SourceFormInitialValues
  mode?: SourceFormMode
  existingTags: string[]
  groups?: WatchlistGroup[]
  forumsEnabled?: boolean
}

const SOURCE_422_FIELD_MAP: Record<string, string> = {
  name: "name",
  url: "url",
  source_type: "source_type",
  tags: "tags",
  group_ids: "group_ids",
  skip_article_fetch: "skip_article_fetch",
  top_n: "source_top_n",
  discover_method: "discover_method",
  list_url: "scrape_list_url",
  limit: "scrape_limit",
  item_selector: "scrape_item_selector",
  link_selector: "scrape_link_selector",
  title_selector: "scrape_title_selector",
  summary_selector: "scrape_summary_selector",
  content_selector: "scrape_content_selector",
  date_selector: "scrape_date_selector",
  guid_selector: "scrape_guid_selector"
}

const detectSourceTypeFromUrl = (rawUrl: string): SourceType | null => {
  const trimmed = rawUrl.trim()
  if (!/^https?:\/\//i.test(trimmed)) return null
  if (
    /(?:\/feed(?:\/|$|\?)|\/rss(?:\/|$|\?)|\.xml(?:$|\?)|\.rss(?:$|\?)|\.atom(?:$|\?)|feeds\/videos\.xml|[?&](?:format|alt)=(?:rss|atom))/i.test(
      trimmed
    )
  ) {
    return "rss"
  }
  if (/(?:\.html?(?:$|\?)|\/(?:blog|news|articles|changelog|releases)(?:\/|$|\?))/i.test(trimmed)) {
    return "site"
  }
  return null
}

const extract422FieldErrors = (
  detail: unknown
): Array<{ name: string; errors: string[] }> => {
  if (typeof detail === "string" && detail.trim().length > 0) {
    return [{ name: "url", errors: [detail.trim()] }]
  }
  if (!Array.isArray(detail)) return []
  const errorsByField = new Map<string, string[]>()
  for (const entry of detail) {
    if (!entry || typeof entry !== "object") continue
    const record = entry as { loc?: unknown[]; msg?: unknown }
    const msg = typeof record.msg === "string" ? record.msg.trim() : ""
    if (!msg) continue
    const locParts = Array.isArray(record.loc)
      ? record.loc.map((part) => String(part))
      : []
    const matchedKey = [...locParts].reverse().find((part) => part in SOURCE_422_FIELD_MAP)
    const fieldName = matchedKey ? SOURCE_422_FIELD_MAP[matchedKey] : "url"
    const existing = errorsByField.get(fieldName) ?? []
    existing.push(msg)
    errorsByField.set(fieldName, existing)
  }
  return Array.from(errorsByField.entries()).map(([name, errors]) => ({
    name,
    errors
  }))
}

const toText = (value: unknown, fallback = ""): string =>
  typeof value === "string" && value.trim().length > 0 ? value : fallback

const resolveTestSourceErrorHint = (
  rawMessage: string,
  t: (...args: any[]) => unknown
): string => {
  const normalized = rawMessage.toLowerCase()

  if (normalized.includes("forum_sources_disabled")) {
    return toText(
      t(
        "watchlists:sources.form.testSourceErrorHintForumDisabled",
        "Forum feeds are not enabled yet. Switch type to RSS Feed or Website."
      ),
      "Forum feeds are not enabled yet. Switch type to RSS Feed or Website."
    )
  }
  if (normalized.includes("invalid_youtube_rss_url")) {
    return toText(
      t(
        "watchlists:sources.form.testSourceErrorHintYoutube",
        "Use a canonical YouTube feed URL (channel_id or playlist_id) and retry."
      ),
      "Use a canonical YouTube feed URL (channel_id or playlist_id) and retry."
    )
  }
  if (normalized.includes("source_not_found")) {
    return toText(
      t(
        "watchlists:sources.form.testSourceErrorHintNotFound",
        "This saved feed no longer exists. Refresh feeds and open it again."
      ),
      "This saved feed no longer exists. Refresh feeds and open it again."
    )
  }
  if (
    normalized.includes("failed to fetch") ||
    normalized.includes("network") ||
    normalized.includes("timeout")
  ) {
    return toText(
      t(
        "watchlists:sources.form.testSourceErrorHintNetwork",
        "Check server connectivity, then run Test Feed again."
      ),
      "Check server connectivity, then run Test Feed again."
    )
  }
  return toText(
    t(
      "watchlists:sources.form.testSourceErrorHintGeneric",
      "Review URL and feed type, then retry. If this persists, check server logs."
    ),
    "Review URL and feed type, then retry. If this persists, check server logs."
  )
}

const toDiagnosticList = (value: unknown): string[] => {
  if (!Array.isArray(value)) return []
  return value.filter((item): item is string => typeof item === "string" && item.length > 0)
}

const buildDiagnosticsLines = (
  diagnostics: SourcePreviewDiagnostics | null | undefined,
  t: (...args: any[]) => unknown
): string[] => {
  if (!diagnostics) return []
  const lines: string[] = []
  if (diagnostics.fetch_mode) {
    lines.push(
      toText(
        t("watchlists:sources.form.fetchModeLine", "Fetch mode: {{value}}", {
          value: diagnostics.fetch_mode
        }),
        `Fetch mode: ${diagnostics.fetch_mode}`
      )
    )
  }
  if (typeof diagnostics.fetch_status === "number") {
    lines.push(
      toText(
        t("watchlists:sources.form.fetchStatusLine", "Fetch status: HTTP {{value}}", {
          value: diagnostics.fetch_status
        }),
        `Fetch status: HTTP ${diagnostics.fetch_status}`
      )
    )
  }
  if (diagnostics.fetch_error) {
    lines.push(
      toText(
        t("watchlists:sources.form.fetchErrorLine", "Fetch issue: {{value}}", {
          value: diagnostics.fetch_error
        }),
        `Fetch issue: ${diagnostics.fetch_error}`
      )
    )
  }
  lines.push(...toDiagnosticList(diagnostics.selector_errors))
  lines.push(...toDiagnosticList(diagnostics.selector_warnings))
  lines.push(...toDiagnosticList(diagnostics.no_match_warnings))
  lines.push(...toDiagnosticList(diagnostics.non_unique_warnings))
  lines.push(...toDiagnosticList(diagnostics.fragile_selector_warnings))
  if (diagnostics.dedupe_preview_key) {
    lines.push(
      toText(
        t("watchlists:sources.form.dedupePreviewKeyLine", "Dedupe preview key: {{value}}", {
          value: diagnostics.dedupe_preview_key
        }),
        `Dedupe preview key: ${diagnostics.dedupe_preview_key}`
      )
    )
  }
  return lines
}

export const SourceFormModal: React.FC<SourceFormModalProps> = ({
  open,
  onClose,
  onSubmit,
  initialValues,
  mode,
  existingTags,
  groups,
  forumsEnabled = false
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const modal = useAntdModal()
  const [form] = Form.useForm()
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [testingSource, setTestingSource] = useState(false)
  const [testResult, setTestResult] = useState<JobPreviewResult | null>(null)
  const [testError, setTestError] = useState<string | null>(null)
  const [testErrorHint, setTestErrorHint] = useState<string | null>(null)
  const [fetchedGroups, setFetchedGroups] = useState<WatchlistGroup[]>([])
  const [selectedSourceType, setSelectedSourceType] = useState<SourceType>(
    initialValues?.source_type ?? "rss"
  )
  const [advancedRulesOpen, setAdvancedRulesOpen] = useState<boolean>(
    initialValues?.source_type === "site"
  )
  const [autoDetectedType, setAutoDetectedType] = useState<SourceType | null>(null)
  const userSelectedTypeRef = useRef(Boolean(initialValues))
  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)
  const { isConstrained } = useWatchlistsViewport()

  const availableGroups = groups ?? fetchedGroups

  useEffect(() => {
    if (!open || groups !== undefined || typeof fetchWatchlistGroups !== "function") return
    const controller = new AbortController()
    void fetchWatchlistGroups({ page: 1, size: 200 }, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted && Array.isArray(res?.items)) {
          setFetchedGroups(res.items)
        }
      })
      .catch(() => {
        // Group picker stays optional if lookup fails
      })
    return () => controller.abort()
  }, [open, groups])

  const formMode = mode ?? (typeof initialValues?.id === "number" ? "edit" : "create")
  const isEditing = formMode === "edit"
  const testSourceId = typeof initialValues?.id === "number" ? initialValues.id : null
  const modalChrome = buildWatchlistsModalChrome(isConstrained, 520)
  const diagnosticsLines = buildDiagnosticsLines(testResult?.diagnostics, t)
  const samplePreviewItems = Array.isArray(testResult?.items) ? testResult.items.slice(0, 5) : []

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

  // Reset form when modal opens/closes or initialValues change
  useEffect(() => {
    if (open) {
      if (initialValues) {
        userSelectedTypeRef.current = true
        setAutoDetectedType(null)
        setSelectedSourceType(initialValues.source_type)
        setAdvancedRulesOpen(initialValues.source_type === "site")
        const normalizedGroupIds = Array.isArray(initialValues.group_ids)
          ? initialValues.group_ids.map(Number).filter(Number.isFinite)
          : []
        form.setFieldsValue({
          name: initialValues.name,
          url: initialValues.url,
          source_type: initialValues.source_type,
          tags: initialValues.tags || [],
          group_ids: normalizedGroupIds,
          ...sourceSettingsToFormValues(initialValues.settings)
        })
      } else {
        userSelectedTypeRef.current = false
        setAutoDetectedType(null)
        setSelectedSourceType("rss")
        setAdvancedRulesOpen(false)
        form.resetFields()
        form.setFieldsValue({
          source_type: "rss",
          tags: [],
          group_ids: [],
          ...sourceSettingsToFormValues(null)
        })
      }
      setHasUnsavedChanges(false)
      setTestResult(null)
      setTestError(null)
      setTestErrorHint(null)
    }
  }, [open, initialValues, form])

  const handleSubmit = async () => {
    try {
      const values = await form.validateFields()
      const settingsPayload = buildSourceSettingsPayload(initialValues?.settings, values)
      const hasInitialSettings =
        Boolean(initialValues?.settings) &&
        Object.keys(initialValues?.settings || {}).length > 0
      const normalizedGroupIds = Array.isArray(values.group_ids)
        ? values.group_ids.map(Number).filter(Number.isFinite)
        : undefined
      const shouldIncludeGroupIds =
        normalizedGroupIds !== undefined &&
        (normalizedGroupIds.length > 0 || Array.isArray(initialValues?.group_ids))
      const payload = {
        name: String(values.name || ""),
        url: String(values.url || ""),
        source_type: values.source_type as SourceType,
        tags: Array.isArray(values.tags) ? values.tags : [],
        ...(shouldIncludeGroupIds ? { group_ids: normalizedGroupIds } : {}),
        ...(settingsPayload || hasInitialSettings ? { settings: settingsPayload || null } : {})
      }
      setSubmitting(true)
      await onSubmit(payload)
      setHasUnsavedChanges(false)
      form.resetFields()
    } catch (err) {
      if (err && typeof err === "object" && "errorFields" in err) return
      const error = err as { status?: number; details?: { detail?: unknown } } | null
      const reason = formatErrorMessage(
        error?.details?.detail ?? err,
        t("watchlists:sources.saveError", "Failed to save source")
      )
      const mapped422Fields =
        error?.status === 422 ? extract422FieldErrors(error.details?.detail) : []
      if (mapped422Fields.length > 0) {
        form.setFields(mapped422Fields)
      } else {
        message.error(reason)
      }
    } finally {
      setSubmitting(false)
    }
  }

  const handleCancel = () => {
    const finishClose = () => {
      setHasUnsavedChanges(false)
      form.resetFields()
      setTestResult(null)
      setTestError(null)
      setTestErrorHint(null)
      onClose()
    }
    if (hasUnsavedChanges && typeof modal?.confirm === "function") {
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
        onOk: finishClose
      })
      return
    }
    finishClose()
  }

  const handleTestSource = async () => {
    try {
      const values = await form.validateFields([
        "url",
        "source_type",
        ...SOURCE_SETTINGS_FORM_FIELDS
      ])
      const draftUrl = String(values?.url ?? "")
      const draftType = String(values?.source_type ?? "")
      const settingsPayload = buildSourceSettingsPayload(initialValues?.settings, values)
      const isSavedSourceUnchanged =
        !!testSourceId &&
        !!initialValues &&
        draftUrl === String(initialValues.url) &&
        draftType === String(initialValues.source_type) &&
        sourceSettingsAreEqual(initialValues.settings, settingsPayload)

      setTestingSource(true)
      setTestError(null)
      setTestErrorHint(null)

      const preview = isSavedSourceUnchanged
        ? await testWatchlistSource(testSourceId, { limit: 10 })
        : await testWatchlistSourceDraft(
            {
              url: draftUrl,
              source_type: draftType as SourceType,
              settings: settingsPayload || null
            },
            { limit: 10 }
          )

      setTestResult(preview)
      const previewCount = Number(preview?.total || 0)
      if (previewCount > 0) {
        message.success(
          t(
            "watchlists:sources.form.testSourceSuccess",
            "Test succeeded: found {{count}} preview items.",
            { count: previewCount }
          )
        )
      } else {
        message.warning(
          t(
            "watchlists:sources.form.testSourceNoItems",
            "Test completed, but no preview items were returned."
          )
        )
      }
    } catch (err) {
      if (err && typeof err === "object" && "errorFields" in err) {
        return
      }
      console.warn("Source test failed:", err)
      const fallback = t("watchlists:sources.form.testSourceError", "Source test failed")
      const mapped = mapWatchlistsError(err, {
        t,
        context: t("watchlists:sources.form.testSourceContext", "feed preflight"),
        fallbackMessage: fallback,
        operationLabel: t("watchlists:errors.operation.test", "test")
      })
      setTestResult(null)
      setTestError(mapped.title)
      const contextualHint = resolveTestSourceErrorHint(mapped.rawMessage, t)
      setTestErrorHint(`${mapped.description} ${contextualHint}`.trim())
      if (mapped.severity === "warning") {
        message.warning(mapped.title)
      } else {
        message.error(mapped.title)
      }
    } finally {
      setTestingSource(false)
    }
  }

  return (
    <Modal
      rootClassName="watchlists-portal"
      title={
        isEditing
          ? t("watchlists:sources.editSource", "Edit Source")
          : t("watchlists:sources.addSource", "Add Source")
      }
      open={open}
      onOk={handleSubmit}
      onCancel={handleCancel}
      okText={
        isEditing
          ? t("common:save", "Save")
          : t("common:create", "Create")
      }
      cancelText={t("common:cancel", "Cancel")}
      confirmLoading={submitting}
      destroyOnHidden
      data-testid="source-form-modal"
      width={modalChrome.width}
      style={modalChrome.style}
      styles={modalChrome.styles}
    >
      <Form
        form={form}
        layout="vertical"
        className="mt-4"
        onValuesChange={() => setHasUnsavedChanges(true)}
        initialValues={{
          source_type: "rss",
          tags: []
        }}
      >
        <Form.Item
          name="name"
          label={t("watchlists:sources.form.name", "Name")}
          rules={[
            {
              required: true,
              message: t("watchlists:sources.form.nameRequired", "Please enter a name")
            },
            {
              max: 200,
              message: t(
                "watchlists:sources.form.nameTooLong",
                "Name must be less than 200 characters"
              )
            }
          ]}
        >
          <Input
            placeholder={t(
              "watchlists:sources.form.namePlaceholder",
              "e.g., Tech News Daily"
            )}
          />
        </Form.Item>

        <Form.Item
          name="url"
          label={t("watchlists:sources.form.url", "URL")}
          rules={[
            {
              required: true,
              message: t("watchlists:sources.form.urlRequired", "Please enter a URL")
            },
            {
              type: "url",
              message: t("watchlists:sources.form.urlInvalid", "Please enter a valid URL")
            }
          ]}
        >
          <Input
            placeholder={t(
              "watchlists:sources.form.urlPlaceholder",
              "e.g., https://example.com/feed.xml"
            )}
            onChange={(event) => {
              if (isEditing || userSelectedTypeRef.current) return
              const detected = detectSourceTypeFromUrl(event.target.value)
              if (detected) {
                setAutoDetectedType(detected)
                if (detected !== selectedSourceType) {
                  setSelectedSourceType(detected)
                  setAdvancedRulesOpen(detected === "site")
                  form.setFieldsValue({ source_type: detected })
                }
              } else {
                setAutoDetectedType(null)
              }
            }}
          />
        </Form.Item>

        <Form.Item
          name="source_type"
          label={t("watchlists:sources.form.type", "Type")}
          extra={
            <div className="space-y-1">
              {autoDetectedType && (
                <div className="text-xs text-primary" data-testid="source-form-auto-detected-type">
                  {autoDetectedType === "rss"
                    ? t("watchlists:sources.form.autoDetectedRss", "Auto-detected RSS/Atom feed from URL.")
                    : t("watchlists:sources.form.autoDetectedSite", "Auto-detected Website from URL.")}
                </div>
              )}
              {!forumsEnabled && (
                <div>
                  {t(
                    "watchlists:sources.form.forumDisabledHelp",
                    "Forum monitoring is coming soon. Use RSS Feed or Website for now."
                  )}
                </div>
              )}
            </div>
          }
          rules={[
            {
              required: true,
              message: t("watchlists:sources.form.typeRequired", "Please select a type")
            }
          ]}
        >
          <Select
            onChange={(value) => {
              const nextType = value as SourceType
              userSelectedTypeRef.current = true
              setAutoDetectedType(null)
              setSelectedSourceType(nextType)
              setAdvancedRulesOpen(nextType === "site")
            }}
            options={[
              {
                label: t("watchlists:sources.types.rss", "RSS Feed"),
                value: "rss"
              },
              {
                label: t("watchlists:sources.types.site", "Website"),
                value: "site"
              },
              {
                label: forumsEnabled
                  ? t("watchlists:sources.types.forum", "Forum")
                  : t("watchlists:sources.types.forumComingSoon", "Forum (coming soon)"),
                value: "forum",
                disabled: !forumsEnabled
              }
            ]}
          />
        </Form.Item>

        <div className="mb-4 space-y-2">
          <div className="flex items-center gap-2">
            <Button
              size="small"
              onClick={() => void handleTestSource()}
              loading={testingSource}
            >
              {t("watchlists:sources.form.testSource", "Test Feed")}
            </Button>
            <span className="text-xs text-text-muted">
              {isEditing
                ? t(
                    "watchlists:sources.form.testSourceHint",
                    "Runs a quick fetch preview for this feed. Unsaved URL/type edits are tested."
                  )
                : t(
                    "watchlists:sources.form.testSourceDraftHint",
                    "Run Test Feed to validate URL/type connectivity before saving."
                  )}
            </span>
          </div>
          {testResult && (
            <Alert
              variant={Number(testResult.total || 0) > 0 ? "success" : "warning"}
              title={t("watchlists:sources.form.testSourceSummary", "Test Summary")}
            >
              <div className="space-y-2">
                <div>
                  {t(
                    "watchlists:sources.form.testSourceSummaryDescription",
                    "{{count}} preview items, {{ingestable}} to collect, {{filtered}} left out by filters.",
                    {
                      count: Number(testResult.total || 0),
                      ingestable: Number(testResult.ingestable || 0),
                      filtered: Number(testResult.filtered || 0)
                    }
                  )}
                </div>
                {samplePreviewItems.length > 0 && (
                  <ul
                    className="m-0 list-disc space-y-1 pl-4 text-xs"
                    data-testid="source-test-sample-items"
                  >
                    {samplePreviewItems.map((item, idx) => {
                      const itemUrl = safeExternalUrl(item.url)
                      const label = item.title?.trim() || item.url?.trim() || `Item #${idx + 1}`
                      return (
                        <li key={`${item.url || "item"}-${idx}`} className="break-words">
                          {itemUrl ? (
                            <a
                              href={itemUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 underline hover:opacity-80"
                            >
                              <span>{label}</span>
                              <ExternalLink className="h-3 w-3 shrink-0" aria-hidden />
                            </a>
                          ) : (
                            <span>{label}</span>
                          )}
                        </li>
                      )
                    })}
                  </ul>
                )}
              </div>
            </Alert>
          )}
          {diagnosticsLines.length > 0 && (
            <Alert
              variant="info"
              title={t(
                "watchlists:sources.form.validationDiagnostics",
                "Validation diagnostics"
              )}
            >
              <div className="space-y-1">
                {diagnosticsLines.map((line) => (
                  <div key={line}>{line}</div>
                ))}
              </div>
            </Alert>
          )}
          {testError && (
            <Alert
              variant="error"
              title={testError}
              action={{
                label: t("watchlists:errors.retry", "Retry"),
                onClick: () => void handleTestSource(),
                loading: testingSource
              }}
            >
              {testErrorHint || testError}
            </Alert>
          )}
        </div>

        {selectedSourceType !== "site" && (
          <Form.Item
            name="skip_article_fetch"
            label={t(
              "watchlists:sources.form.skipArticleFetch",
              "Use feed summary only (skip full article fetch)"
            )}
            valuePropName="checked"
            extra={t(
              "watchlists:sources.form.skipArticleFetchHelp",
              "Keep RSS/Atom entry summaries without downloading each linked article page."
            )}
          >
            <Switch data-testid="source-form-skip-article-fetch" />
          </Form.Item>
        )}

        <details
          className="mb-4 rounded-md border border-border p-3"
          open={advancedRulesOpen}
          onToggle={(event) => setAdvancedRulesOpen(event.currentTarget.open)}
          data-testid="source-form-advanced-rules"
        >
          <summary className="cursor-pointer text-sm font-medium">
            {t("watchlists:sources.form.advancedRules", "Advanced fetch and extraction rules")}
          </summary>
          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
            <Form.Item
              name="source_top_n"
              label={t("watchlists:sources.form.topN", "Top links limit")}
              extra={t(
                "watchlists:sources.form.topNHelp",
                "For websites without scrape rules, choose how many discovered links to inspect."
              )}
            >
              <Input
                placeholder={t("watchlists:sources.form.topNPlaceholder", "e.g., 10")}
              />
            </Form.Item>
            <Form.Item
              name="discover_method"
              label={t("watchlists:sources.form.discoverMethod", "Discovery method")}
            >
              <Select
                options={[
                  {
                    label: t("watchlists:sources.form.discoverAuto", "Auto"),
                    value: "auto"
                  },
                  {
                    label: t("watchlists:sources.form.discoverFrontpage", "Front page links"),
                    value: "frontpage"
                  },
                  {
                    label: t("watchlists:sources.form.discoverSearch", "Search provider"),
                    value: "search"
                  }
                ]}
              />
            </Form.Item>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <Form.Item
              name="scrape_list_url"
              label={t("watchlists:sources.form.scrapeListUrl", "List page URL")}
            >
              <Input
                placeholder={t(
                  "watchlists:sources.form.scrapeListUrlPlaceholder",
                  "Defaults to source URL"
                )}
              />
            </Form.Item>
            <Form.Item
              name="scrape_limit"
              label={t("watchlists:sources.form.scrapeLimit", "Scrape item limit")}
            >
              <Input
                placeholder={t("watchlists:sources.form.scrapeLimitPlaceholder", "e.g., 20")}
              />
            </Form.Item>
            <Form.Item
              name="scrape_item_selector"
              label={t("watchlists:sources.form.itemSelector", "Item selector")}
            >
              <Input
                placeholder={t(
                  "watchlists:sources.form.itemSelectorPlaceholder",
                  "css:article"
                )}
              />
            </Form.Item>
            <Form.Item
              name="scrape_link_selector"
              label={t("watchlists:sources.form.linkSelector", "Link XPath")}
            >
              <Input
                placeholder={t(
                  "watchlists:sources.form.linkSelectorPlaceholder",
                  ".//a/@href"
                )}
              />
            </Form.Item>
            <Form.Item
              name="scrape_title_selector"
              label={t("watchlists:sources.form.titleSelector", "Title selector")}
            >
              <Input
                placeholder={t("watchlists:sources.form.titleSelectorPlaceholder", "css:h2")}
              />
            </Form.Item>
            <Form.Item
              name="scrape_summary_selector"
              label={t("watchlists:sources.form.summarySelector", "Summary selector")}
            >
              <Input
                placeholder={t(
                  "watchlists:sources.form.summarySelectorPlaceholder",
                  "css:.summary"
                )}
              />
            </Form.Item>
            <Form.Item
              name="scrape_content_selector"
              label={t("watchlists:sources.form.contentSelector", "Content selector")}
            >
              <Input
                placeholder={t(
                  "watchlists:sources.form.contentSelectorPlaceholder",
                  "css:.article-body"
                )}
              />
            </Form.Item>
            <Form.Item
              name="scrape_date_selector"
              label={t("watchlists:sources.form.dateSelector", "Published date selector")}
            >
              <Input
                placeholder={t("watchlists:sources.form.dateSelectorPlaceholder", "css:time")}
              />
            </Form.Item>
            <Form.Item
              name="scrape_guid_selector"
              label={t("watchlists:sources.form.guidSelector", "Dedupe identity XPath")}
              extra={t(
                "watchlists:sources.form.guidSelectorHelp",
                "Optional stable per-item identity when URLs alone are not reliable."
              )}
            >
              <Input
                placeholder={t(
                  "watchlists:sources.form.guidSelectorPlaceholder",
                  ".//@data-id"
                )}
              />
            </Form.Item>
          </div>
        </details>

        <Form.Item
          name="group_ids"
          label={t("watchlists:groups.title", "Groups")}
          extra={t(
            "watchlists:sources.form.groupsHelp",
            "Assign this feed to one or more groups."
          )}
        >
          <Select
            mode="multiple"
            allowClear
            placeholder={t("watchlists:sources.importGroupPlaceholder", "None")}
            optionFilterProp="label"
            options={availableGroups.map((group) => ({
              label: group.name,
              value: group.id
            }))}
            data-testid="source-form-groups-select"
          />
        </Form.Item>

        <Form.Item
          name="tags"
          label={t("watchlists:sources.form.tags", "Tags")}
          extra={t(
            "watchlists:sources.form.tagsHelp",
            "Add tags to organize and filter your sources"
          )}
        >
          <Select
            mode="tags"
            placeholder={t(
              "watchlists:sources.form.tagsPlaceholder",
              "Add or select tags"
            )}
            options={existingTags.map((tag) => ({
              label: tag,
              value: tag
            }))}
            tokenSeparators={[","]}
          />
        </Form.Item>
      </Form>
    </Modal>
  )
}
