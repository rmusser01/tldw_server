import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Button, Modal, Select, Space, Switch, Table, Upload } from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import type { RcFile } from "antd/es/upload/interface"
import { UploadCloud } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Alert, Badge } from "@/components/ui/primitives"
import { useIsCurrentWatchlistsAccount, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import {
  createWatchlistGroup,
  fetchWatchlistSources,
  importOpml,
  updateWatchlistSource
} from "@/services/watchlists"
import type { SourcesImportResponse, WatchlistGroup, WatchlistTag } from "@/types/watchlists"
import {
  buildWatchlistsModalChrome,
  useWatchlistsViewport,
  WatchlistsHelpTooltip
} from "../shared"
import { useRestoreFocusOnClose } from "../shared/focus-management"
import { tagColorToBadgeVariant } from "../shared/StatusTag"
import { buildOpmlPreflightSummary, type OpmlPreflightItem, type OpmlPreflightStatus } from "./opml-preflight"

const EXISTING_URL_LOOKUP_PAGE_SIZE = 200
const EXISTING_URL_LOOKUP_MAX_PAGES = 10
const PREVIEW_ROW_LIMIT = 200
const FOLDER_GROUP_PATCH_CONCURRENCY = 5

const runWithConcurrency = async <T,>(
  items: T[],
  limit: number,
  worker: (item: T) => Promise<void>
): Promise<void> => {
  if (items.length === 0) return
  let nextIndex = 0
  const workers = Array.from({ length: Math.min(Math.max(1, limit), items.length) }, async () => {
    while (nextIndex < items.length) {
      const current = items[nextIndex]
      nextIndex += 1
      try {
        await worker(current)
      } catch {
        // Individual source patch failures stay isolated.
      }
    }
  })
  await Promise.all(workers)
}

interface SourcesBulkImportProps {
  open: boolean
  onClose: () => void
  groups: WatchlistGroup[]
  tags: WatchlistTag[]
  defaultGroupId?: number | null
  watchlistId?: number | null
  onImported: () => void
}

const PREVIEW_STATUS_COLOR: Record<OpmlPreflightStatus, string> = {
  ready: "green",
  duplicate_existing: "orange",
  duplicate_file: "gold",
  missing_url: "red",
  invalid_url: "red"
}

type ImportFailureReasonCode =
  | "duplicate_existing"
  | "duplicate_file"
  | "missing_url"
  | "invalid_url"
  | "auth"
  | "timeout"
  | "network"
  | "import_error"

interface ImportFailureItem {
  name?: string | null
  url: string
  folder?: string | null
  status: string
  error?: string | null
  reasonCode: ImportFailureReasonCode
}

const escapeXml = (value: string): string =>
  value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;")

const inferImportFailureReasonCode = (error: string | null | undefined): ImportFailureReasonCode => {
  const normalized = String(error || "").toLowerCase()
  if (normalized.includes("duplicate")) return "duplicate_existing"
  if (normalized.includes("missing") && normalized.includes("url")) return "missing_url"
  if (normalized.includes("invalid") && normalized.includes("url")) return "invalid_url"
  if (
    normalized.includes("401") ||
    normalized.includes("403") ||
    normalized.includes("unauthorized") ||
    normalized.includes("forbidden")
  ) {
    return "auth"
  }
  if (normalized.includes("timeout") || normalized.includes("timed out")) return "timeout"
  if (
    normalized.includes("failed to fetch") ||
    normalized.includes("networkerror") ||
    normalized.includes("connection")
  ) {
    return "network"
  }
  return "import_error"
}

const isRetryableFailure = (reasonCode: ImportFailureReasonCode): boolean =>
  reasonCode !== "duplicate_existing" &&
  reasonCode !== "duplicate_file" &&
  reasonCode !== "missing_url" &&
  reasonCode !== "invalid_url"

const buildOpmlFromFailureItems = (items: ImportFailureItem[]): string => {
  const ungrouped: ImportFailureItem[] = []
  const byFolder = new Map<string, ImportFailureItem[]>()
  for (const item of items) {
    const folder = typeof item.folder === "string" ? item.folder.trim() : ""
    if (folder) {
      const list = byFolder.get(folder) ?? []
      list.push(item)
      byFolder.set(folder, list)
    } else {
      ungrouped.push(item)
    }
  }
  const formatFeedOutline = (item: ImportFailureItem, indent: string) => {
    const title = item.name && item.name.trim().length > 0 ? item.name : item.url
    return `${indent}<outline text="${escapeXml(title)}" xmlUrl="${escapeXml(item.url)}" />`
  }
  const lines: string[] = [
    ...ungrouped.map((item) => formatFeedOutline(item, "    "))
  ]
  for (const [folderName, folderItems] of byFolder.entries()) {
    lines.push(`    <outline text="${escapeXml(folderName)}" title="${escapeXml(folderName)}">`)
    for (const item of folderItems) {
      lines.push(formatFeedOutline(item, "      "))
    }
    lines.push("    </outline>")
  }
  return `<?xml version="1.0" encoding="UTF-8"?>\n<opml version="2.0">\n  <head>\n    <title>Failed Watchlists Import Retry</title>\n  </head>\n  <body>\n${lines.join("\n")}\n  </body>\n</opml>\n`
}

const downloadText = (content: string, filename: string, mimeType: string): void => {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement("a")
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  document.body.removeChild(anchor)
  URL.revokeObjectURL(url)
}

const toFileFromUploadInput = (file: RcFile | File | { originFileObj?: File | RcFile }): File | null => {
  if (file instanceof File) return file
  if ("originFileObj" in file && file.originFileObj instanceof File) return file.originFileObj
  if (typeof (file as File).text === "function") return file as File
  return null
}

export const SourcesBulkImport: React.FC<SourcesBulkImportProps> = ({
  open,
  onClose,
  groups,
  tags,
  defaultGroupId,
  watchlistId,
  onImported
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const [active, setActive] = useState(true)
  const [selectedTags, setSelectedTags] = useState<string[]>([])
  const [selectedGroupId, setSelectedGroupId] = useState<number | null>(defaultGroupId ?? null)
  const [createGroupsFromFolders, setCreateGroupsFromFolders] = useState(false)
  const [importing, setImporting] = useState(false)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [preflight, setPreflight] = useState<ReturnType<typeof buildOpmlPreflightSummary> | null>(null)
  const [result, setResult] = useState<SourcesImportResponse | null>(null)
  const [retryingFailedOnly, setRetryingFailedOnly] = useState(false)
  const { isConstrained } = useWatchlistsViewport()
  useRestoreFocusOnClose(open)
  const modalChrome = buildWatchlistsModalChrome(isConstrained, 900)
  const previewGeneration = useRef(0)
  const isCurrentAccount = useIsCurrentWatchlistsAccount()

  const resetState = useCallback(() => {
    setActive(true)
    setSelectedTags([])
    setSelectedGroupId(defaultGroupId ?? null)
    setCreateGroupsFromFolders(false)
    setImporting(false)
    setSelectedFile(null)
    setPreflight(null)
    setResult(null)
    setRetryingFailedOnly(false)
  }, [defaultGroupId])

  const urlLookup = {
    watchlist_id: watchlistId ?? undefined,
    size: EXISTING_URL_LOOKUP_PAGE_SIZE,
    maxPages: EXISTING_URL_LOOKUP_MAX_PAGES
  }
  const { data: existingUrls, isFetching: existingUrlsLoading, error: existingUrlsError, refetch } =
    useWatchlistsQuery("sources", { ...urlLookup, catalog: "urls" }, async ({ signal }) => {
      const urls: string[] = []
      for (let page = 1; page <= urlLookup.maxPages; page += 1) {
        const response = await fetchWatchlistSources({
          watchlist_id: urlLookup.watchlist_id,
          page,
          size: urlLookup.size
        }, signal)
        const pageItems = Array.isArray(response.items) ? response.items : []
        urls.push(...pageItems.map((item) => item.url).filter(Boolean))
        if (pageItems.length < urlLookup.size || urls.length >= Number(response.total || 0)) {
          break
        }
      }
      return urls
    }, { enabled: open })

  useEffect(() => {
    previewGeneration.current += 1
    resetState()
  }, [open, resetState, watchlistId])

  useEffect(() => {
    if (open && existingUrlsError) {
      message.warning(
        t(
          "watchlists:sources.importPreviewLookupError",
          "Could not load existing feeds for duplicate checks."
        )
      )
    }
  }, [existingUrlsError, open, t])

  const summary = useMemo(() => {
    if (!result?.items?.length) return null
    const created = result.items.filter((item) => item.status === "created").length
    const skipped = result.items.filter((item) => item.status === "skipped").length
    const errors = result.items.filter((item) => item.status === "error").length
    return { created, skipped, errors }
  }, [result])

  const canCommitImport = Boolean(
    selectedFile &&
    preflight &&
    preflight.ready > 0 &&
    !preflight.parseError &&
    !importing
  )

  const handlePreflight = useCallback(async (file: File) => {
    const generation = ++previewGeneration.current
    setSelectedFile(file)
    setPreflight(null)
    setResult(null)
    try {
      const opml = await file.text()
      if (!isCurrentAccount() || generation !== previewGeneration.current) return
      const urls = existingUrls ?? (existingUrlsError
        ? []
        : (await refetch({ cancelRefetch: false })).data ?? [])
      if (!isCurrentAccount() || generation !== previewGeneration.current) return
      const preview = buildOpmlPreflightSummary(opml, { existingUrls: urls })
      setPreflight(preview)
    } catch (err) {
      if (!isCurrentAccount() || generation !== previewGeneration.current) return
      console.error("OPML preview failed:", err)
      setPreflight(null)
      message.error(
        t("watchlists:sources.importPreviewError", "Failed to preview OPML file")
      )
    }
  }, [existingUrls, existingUrlsError, isCurrentAccount, refetch, t])

  const assignFolderGroupsForResponse = useCallback(
    async (
      responseItems: SourcesImportResponse["items"] | undefined,
      folderNames: string[],
      folderByUrl: Map<string, string>
    ) => {
      if (
        !createGroupsFromFolders ||
        folderNames.length === 0 ||
        typeof createWatchlistGroup !== "function" ||
        typeof updateWatchlistSource !== "function"
      ) {
        return
      }
      const groupIdByLowerName = new Map<string, number>()
      groups.forEach((group) => {
        groupIdByLowerName.set(group.name.trim().toLowerCase(), group.id)
      })
      for (const folderName of folderNames) {
        const key = folderName.trim().toLowerCase()
        if (!key || groupIdByLowerName.has(key)) continue
        try {
          const created = await createWatchlistGroup({ name: folderName.trim() })
          if (created?.id != null) {
            groupIdByLowerName.set(key, created.id)
          }
        } catch (groupErr) {
          console.error(`Failed to create OPML folder group "${folderName}":`, groupErr)
        }
      }
      const createdWithIds = (responseItems || []).filter(
        (item) => item.status === "created" && typeof item.id === "number" && item.url
      )
      await runWithConcurrency(
        createdWithIds,
        FOLDER_GROUP_PATCH_CONCURRENCY,
        async (item) => {
          const folderName = folderByUrl.get(item.url.trim())
          if (!folderName) return
          const folderGroupId = groupIdByLowerName.get(folderName.trim().toLowerCase())
          if (folderGroupId == null) return
          const targetGroupIds = Array.from(
            new Set([
              ...(selectedGroupId != null ? [selectedGroupId] : []),
              folderGroupId
            ])
          )
          await updateWatchlistSource(item.id as number, { group_ids: targetGroupIds })
        }
      )
    },
    [createGroupsFromFolders, groups, selectedGroupId]
  )

  const handleCommitImport = async () => {
    if (!isCurrentAccount() || !selectedFile || !preflight) return
    if (preflight.parseError || preflight.ready === 0) {
      message.warning(
        t(
          "watchlists:sources.importPreviewNothingToImport",
          "No valid feed entries to import."
        )
      )
      return
    }

    setImporting(true)
    try {
      const response = await importOpml(selectedFile, {
        feedCount: preflight.total,
        active,
        tags: selectedTags,
        group_id: selectedGroupId ?? undefined,
        watchlist_id: watchlistId ?? undefined
      })
      const folderByUrl = new Map<string, string>()
      preflight.items.forEach((item) => {
        if (item.url && item.folder) {
          folderByUrl.set(item.url.trim(), item.folder)
        }
      })
      await assignFolderGroupsForResponse(response.items, preflight.folders, folderByUrl)
      setResult(response)
      onImported()
      if (response.errors > 0) {
        message.warning(
          t("watchlists:sources.importSummaryDesc", "{{created}} created, {{skipped}} skipped, {{errors}} errors", {
            created: response.created,
            skipped: response.skipped,
            errors: response.errors
          })
        )
      } else {
        message.success(t("watchlists:sources.imported", "OPML imported"))
      }
    } catch (err) {
      console.error("OPML import failed:", err)
      message.error(t("watchlists:sources.importError", "Failed to import OPML"))
    } finally {
      setImporting(false)
    }
  }

  const uploadProps = {
    accept: ".opml,.xml",
    multiple: false,
    showUploadList: false,
    beforeUpload: async (file: RcFile | { originFileObj?: RcFile }) => {
      const normalizedFile = toFileFromUploadInput(file)
      if (!normalizedFile) {
        message.error(
          t("watchlists:sources.importPreviewError", "Failed to preview OPML file")
        )
        return false
      }
      await handlePreflight(normalizedFile)
      return false
    }
  }

  const preflightFolderByUrl = useMemo(() => {
    const map = new Map<string, string>()
    preflight?.items?.forEach((item) => {
      if (item.url && item.folder) {
        map.set(item.url.trim(), item.folder)
      }
    })
    return map
  }, [preflight?.items])

  const errorItems = (result?.items || []).filter((item) => item.status === "error")
  const failedItems = useMemo<ImportFailureItem[]>(
    () =>
      errorItems.map((item) => ({
        name: item.name,
        url: item.url,
        folder: preflightFolderByUrl.get(String(item.url || "").trim()) ?? null,
        status: item.status,
        error: item.error,
        reasonCode: inferImportFailureReasonCode(item.error)
      })),
    [errorItems, preflightFolderByUrl]
  )
  const retryableFailedItems = useMemo(
    () => failedItems.filter((item) => isRetryableFailure(item.reasonCode)),
    [failedItems]
  )

  const handleRetryFailedOnly = async () => {
    if (!isCurrentAccount()) return
    if (!selectedFile || retryableFailedItems.length === 0) {
      message.warning(
        t(
          "watchlists:sources.importRetryFailedNone",
          "No retryable failed feeds."
        )
      )
      return
    }

    setRetryingFailedOnly(true)
    try {
      const retryOpml = buildOpmlFromFailureItems(retryableFailedItems)
      const retryFile = new File(
        [retryOpml],
        `watchlists_failed_retry_${Date.now()}.opml`,
        { type: "text/xml" }
      )
      const retryResult = await importOpml(retryFile, {
        feedCount: retryableFailedItems.length,
        active,
        tags: selectedTags,
        group_id: selectedGroupId ?? undefined,
        watchlist_id: watchlistId ?? undefined
      })
      const retryFolderNames = Array.from(
        new Set(
          retryableFailedItems
            .map((item) => item.folder?.trim())
            .filter((folder): folder is string => Boolean(folder))
        )
      )
      await assignFolderGroupsForResponse(
        retryResult.items,
        retryFolderNames,
        preflightFolderByUrl
      )
      const retriedUrlSet = new Set(retryableFailedItems.map((item) => item.url))
      setResult((previous) => {
        if (!previous?.items?.length) return retryResult
        const retained = previous.items.filter(
          (item) => !(item.status === "error" && retriedUrlSet.has(item.url))
        )
        const nextItems = Array.isArray(retryResult.items) ? retryResult.items : []
        return {
          ...previous,
          items: [...retained, ...nextItems]
        }
      })
      onImported()
      message.success(
        t(
          "watchlists:sources.importRetryFailedSuccess",
          "Retried {{count}} failed feeds.",
          {
            count: retryableFailedItems.length
          }
        )
      )
    } catch (err) {
      console.error("Retry failed-only import failed:", err)
      message.error(
        t(
          "watchlists:sources.importRetryFailedError",
          "Failed to retry failed feeds."
        )
      )
    } finally {
      setRetryingFailedOnly(false)
    }
  }

  const handleExportFailedCsv = () => {
    if (failedItems.length === 0) return
    const rows = [
      ["name", "url", "status", "reason_code", "error"].join(","),
      ...failedItems.map((item) => {
        const name = String(item.name || "")
        const url = String(item.url || "")
        const status = String(item.status || "")
        const reasonCode = String(item.reasonCode || "")
        const error = String(item.error || "")
        const escaped = [name, url, status, reasonCode, error].map((value) => {
          if (/[",\n]/.test(value)) return `"${value.replace(/"/g, "\"\"")}"`
          return value
        })
        return escaped.join(",")
      })
    ]
    downloadText(rows.join("\n"), `watchlists_import_failed_${Date.now()}.csv`, "text/csv;charset=utf-8")
  }

  const handleExportFailedJson = () => {
    if (failedItems.length === 0) return
    downloadText(
      JSON.stringify(failedItems, null, 2),
      `watchlists_import_failed_${Date.now()}.json`,
      "application/json;charset=utf-8"
    )
  }

  const renderPreflightStatus = (status: OpmlPreflightStatus) => (
    <Badge variant={tagColorToBadgeVariant(PREVIEW_STATUS_COLOR[status])} size="sm">
      {t(
        `watchlists:sources.importPreviewStatus.${status}`,
        status.replace(/_/g, " ")
      )}
    </Badge>
  )

  const renderPreflightPreview = () => {
    if (!preflight || preflight.items.length === 0) return null
    const items = preflight.items.slice(0, PREVIEW_ROW_LIMIT)
    const isTruncated = preflight.items.length > PREVIEW_ROW_LIMIT
    const truncationBanner = isTruncated ? (
      <div
        className="mb-2 rounded-md border border-border bg-surface2 px-3 py-1.5 text-xs text-text-muted"
        data-testid="opml-preflight-truncation-notice"
      >
        {t(
          "watchlists:sources.importPreviewTruncated",
          "Showing {{shown}} of {{total}} feeds in preview. All {{ready}} ready feeds will still be imported.",
          {
            shown: PREVIEW_ROW_LIMIT,
            total: preflight.items.length,
            ready: preflight.ready
          }
        )}
      </div>
    ) : null

    if (isConstrained) {
      return (
        <div>
          {truncationBanner}
          <div
            className="space-y-2"
            data-testid="opml-preflight-constrained-list"
          >
            {items.map((item, idx) => (
              <div
                key={`${item.url}-${idx}`}
                className="rounded-md border border-border bg-surface p-3"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium">
                      {item.name || item.url || "-"}
                    </div>
                    <div className="break-all text-xs text-text-muted">
                      {item.url || "-"}
                    </div>
                  </div>
                  <div className="shrink-0">
                    {renderPreflightStatus(item.status)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )
    }

    return (
      <div>
        {truncationBanner}
        <Table<OpmlPreflightItem>
        dataSource={items}
        rowKey={(item, idx) => `${item.url}-${idx}`}
        aria-label={t("watchlists:sources.importPreviewTableAria", "OPML preflight feeds table")}
        pagination={false}
        size="small"
        scroll={{ x: "max-content" }}
        columns={[
          {
            title: t("watchlists:sources.columns.name", "Name"),
            dataIndex: "name",
            key: "name",
            render: (name: string, record) => name || record.url || "-"
          },
          ...(preflight.folderCount > 0
            ? [
                {
                  title: "Folder",
                  dataIndex: "folder",
                  key: "folder",
                  width: 140,
                  render: (folder: string | null | undefined) => folder || "-"
                }
              ]
            : []),
          {
            title: t("watchlists:sources.columns.url", "URL"),
            dataIndex: "url",
            key: "url",
            ellipsis: true,
            render: (url: string) => url || "-"
          },
          {
            title: t("watchlists:sources.importPreviewStatusTitle", "Preflight Status"),
            dataIndex: "status",
            key: "status",
            width: 180,
            render: (status: OpmlPreflightStatus) => renderPreflightStatus(status)
          }
        ]}
        />
      </div>
    )
  }

  const renderFailedItems = () => {
    if (failedItems.length === 0) return null

    return (
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-sm text-text-muted">
            {t(
              "watchlists:sources.importFailedCount",
              "{{count}} failed feeds ready for recovery actions.",
              {
                count: failedItems.length
              }
            )}
          </div>
          <Space wrap>
            <Button
              onClick={handleRetryFailedOnly}
              disabled={retryableFailedItems.length === 0}
              loading={retryingFailedOnly}
            >
              {t("watchlists:sources.importRetryFailed", "Retry failed only")}
            </Button>
            <Button onClick={handleExportFailedCsv}>
              {t("watchlists:sources.importExportFailedCsv", "Export failed CSV")}
            </Button>
            <Button onClick={handleExportFailedJson}>
              {t("watchlists:sources.importExportFailedJson", "Export failed JSON")}
            </Button>
          </Space>
        </div>
        {isConstrained ? (
          <div
            className="space-y-2"
            data-testid="opml-failed-constrained-list"
          >
            {failedItems.map((item, idx) => (
              <div
                key={`${item.url}-${idx}`}
                className="rounded-md border border-border bg-surface p-3"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium">
                      {item.name || item.url}
                    </div>
                    <div className="break-all text-xs text-text-muted">
                      {item.url}
                    </div>
                    {item.error ? (
                      <div className="mt-1 text-xs text-danger">
                        {item.error}
                      </div>
                    ) : null}
                  </div>
                  <Badge variant={isRetryableFailure(item.reasonCode) ? "warning" : "secondary"} size="sm">
                    {item.reasonCode}
                  </Badge>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <Table
            dataSource={failedItems}
            rowKey={(item, idx) => `${item.url}-${idx}`}
            aria-label={t("watchlists:sources.importFailedTableAria", "Failed OPML imports table")}
            pagination={false}
            size="small"
            scroll={{ x: "max-content" }}
            columns={[
              {
                title: t("watchlists:sources.columns.name", "Name"),
                dataIndex: "name",
                key: "name",
                render: (name: string | null, record) => name || record.url
              },
              {
                title: t("watchlists:sources.columns.url", "URL"),
                dataIndex: "url",
                key: "url",
                ellipsis: true
              },
              {
                title: t("watchlists:sources.columns.status", "Status"),
                dataIndex: "status",
                key: "status"
              },
              {
                title: t("watchlists:sources.importReasonCode", "Reason code"),
                dataIndex: "reasonCode",
                key: "reasonCode",
                render: (reasonCode: ImportFailureReasonCode) => (
                  <Badge variant={isRetryableFailure(reasonCode) ? "warning" : "secondary"} size="sm">
                    {reasonCode}
                  </Badge>
                )
              },
              {
                title: t("watchlists:sources.columns.error", "Error"),
                dataIndex: "error",
                key: "error",
                ellipsis: true
              }
            ]}
          />
        )}
      </div>
    )
  }

  return (
    <Modal
      rootClassName="watchlists-portal"
      title={t("watchlists:sources.importTitle", "Import OPML")}
      open={open}
      onCancel={onClose}
      footer={(
        <Space
          wrap
          className={isConstrained ? "w-full justify-end" : undefined}
          data-testid="sources-bulk-import-footer"
        >
          <Button onClick={onClose}>
            {t("common:close", "Close")}
          </Button>
          <Button
            type="primary"
            onClick={handleCommitImport}
            loading={importing}
            disabled={!canCommitImport}
          >
            {t(
              "watchlists:sources.importConfirm",
              "Import {{count}} feeds",
              {
                count: preflight?.ready ?? 0
              }
            )}
          </Button>
        </Space>
      )}
      data-testid="sources-bulk-import-modal"
      width={modalChrome.width}
      style={modalChrome.style}
      styles={modalChrome.styles}
    >
      <div className="space-y-4">
        <Upload.Dragger {...uploadProps} disabled={importing}>
          <div className="flex flex-col items-center justify-center gap-2 py-6 text-text-muted">
            <UploadCloud className="h-6 w-6" />
            <div className="text-sm font-medium">
              {t("watchlists:sources.importDrop", "Drop OPML file here or click to upload")}
            </div>
            <div className="flex items-center gap-1 text-xs">
              <span>{t("watchlists:sources.importHint", "Supports standard OPML exports")}</span>
              <WatchlistsHelpTooltip topic="opml" />
            </div>
            {selectedFile && (
              <div className="text-xs text-text-subtle">
                {t("watchlists:sources.importSelectedFile", "Selected: {{file}}", {
                  file: selectedFile.name
                })}
              </div>
            )}
          </div>
        </Upload.Dragger>

        <div className="grid gap-3 md:grid-cols-3">
          <div>
            <div className="text-xs font-medium text-text-muted mb-1">
              {t("watchlists:sources.importGroup", "Assign Group")}
            </div>
            <Select
              aria-label={t("watchlists:sources.importGroup", "Assign Group")}
              value={selectedGroupId ?? undefined}
              onChange={(value) => setSelectedGroupId(value ?? null)}
              allowClear
              placeholder={t("watchlists:sources.importGroupPlaceholder", "None")}
              options={groups.map((group) => ({
                label: group.name,
                value: group.id
              }))}
              className="w-full"
            />
          </div>
          <div>
            <div className="text-xs font-medium text-text-muted mb-1">
              {t("watchlists:sources.importTags", "Apply Tags")}
            </div>
            <Select
              mode="multiple"
              aria-label={t("watchlists:sources.importTags", "Apply Tags")}
              value={selectedTags}
              onChange={setSelectedTags}
              placeholder={t("watchlists:sources.importTagsPlaceholder", "Select tags")}
              options={tags.map((tag) => ({ label: tag.name, value: tag.name }))}
              className="w-full"
            />
          </div>
          <div>
            <div className="text-xs font-medium text-text-muted mb-1">
              {t("watchlists:sources.importActive", "Set Active")}
            </div>
            <Switch
              aria-label={t("watchlists:sources.importActive", "Set Active")}
              checked={active}
              onChange={setActive}
            />
          </div>
        </div>

        {existingUrlsLoading && (
          <Alert
            variant="info"
            title={t(
              "watchlists:sources.importPreviewLoadingExisting",
              "Loading existing feeds for duplicate checks..."
            )}
          />
        )}

        {preflight && (
          <Alert
            variant={preflight.parseError ? "error" : preflight.ready > 0 ? "info" : "warning"}
            title={t("watchlists:sources.importPreviewSummaryTitle", "Preflight Summary")}
          >
            <div className="space-y-1">
              <div>
                {preflight.parseError
                  ? t(
                      "watchlists:sources.importPreviewParseError",
                      "Could not parse this OPML file. Verify it contains outline nodes with xmlUrl attributes."
                    )
                  : t(
                      "watchlists:sources.importPreviewSummary",
                      "{{ready}} ready, {{duplicateExisting}} existing duplicates, {{duplicateFile}} file duplicates, {{invalidUrl}} invalid URLs, {{missingUrl}} missing URLs.",
                      {
                        ready: preflight.ready,
                        duplicateExisting: preflight.duplicateExisting,
                        duplicateFile: preflight.duplicateFile,
                        invalidUrl: preflight.invalidUrl,
                        missingUrl: preflight.missingUrl
                      }
                    )}
              </div>
              {!preflight.parseError && preflight.folderCount > 0 && (
                <div className="text-xs" data-testid="opml-preflight-folder-count">
                  {`${preflight.folderCount} ${preflight.folderCount === 1 ? "folder" : "folders"} detected (${preflight.folders.slice(0, 5).join(", ")}${preflight.folders.length > 5 ? ", ..." : ""}).`}
                </div>
              )}
            </div>
          </Alert>
        )}

        {preflight && !preflight.parseError && preflight.folderCount > 0 && (
          <div className="flex items-center justify-between gap-3 rounded-md border border-border bg-surface px-3 py-2">
            <div>
              <div className="text-sm font-medium">Create Watchlist groups from OPML folders</div>
              <div className="text-xs text-text-muted">
                Create missing groups matching OPML folder names and assign imported feeds automatically.
              </div>
            </div>
            <Switch
              checked={createGroupsFromFolders}
              onChange={setCreateGroupsFromFolders}
              aria-label="Create Watchlist groups from OPML folders"
              data-testid="opml-create-folder-groups-switch"
            />
          </div>
        )}

        {renderPreflightPreview()}

        {summary && (
          <Alert
            variant={summary.errors > 0 ? "warning" : "success"}
            title={t("watchlists:sources.importSummary", "Import Summary")}
          >
            {t(
              "watchlists:sources.importSummaryDesc",
              "{{created}} created, {{skipped}} skipped, {{errors}} errors",
              summary
            )}
          </Alert>
        )}

        {renderFailedItems()}
      </div>
    </Modal>
  )
}
