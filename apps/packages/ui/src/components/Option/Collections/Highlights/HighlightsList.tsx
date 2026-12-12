import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Empty,
  Input,
  Pagination,
  Segmented,
  Select,
  Spin,
  Switch,
  message,
  Card,
  Modal
} from "antd"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Search, RefreshCw, ExternalLink, Layers, BookOpen } from "lucide-react"
import { useTranslation } from "react-i18next"
import { HighlightCard } from "@/components/Option/Collections/Highlights/HighlightCard"
import { Alert } from "@/components/ui/primitives/Alert"
import { useCollectionsStore } from "@/store/collections"
import { useTldwApiClient } from "@/hooks/useTldwApiClient"
import type { Highlight, HighlightColor } from "@/types/collections"
import { useDebounce } from "@/hooks/useDebounce"
import { useChatDraftOwner } from "@/hooks/useChatDraftOwner"
import { readHttpStatus } from "@/services/notification-lifecycle"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { loadLegacyHighlights } from "./legacy-highlights"

const HighlightEditor = React.lazy(() =>
  import("@/components/Option/Collections/Highlights/HighlightEditor").then((m) => ({
    default: m.HighlightEditor
  }))
)

// theme-exempt: user highlight colors
const COLOR_OPTIONS: { value: HighlightColor | "all"; label: string; color?: string }[] = [
  { value: "all", label: "All Colors" },
  { value: "yellow", label: "Yellow", color: "#fef08a" },
  { value: "green", label: "Green", color: "#bbf7d0" },
  { value: "blue", label: "Blue", color: "#bfdbfe" },
  { value: "pink", label: "Pink", color: "#fbcfe8" },
  { value: "purple", label: "Purple", color: "#ddd6fe" }
]

export const HighlightsList: React.FC = () => {
  const { t } = useTranslation(["collections", "common"])
  const closeEditor = useCollectionsStore((s) => s.closeHighlightEditor)
  const authority = useChatDraftOwner(closeEditor)
  if (!authority.requestScope || !authority.serverScopeKey) {
    if (authority.verificationState !== "error") return <Spin size="large" />
    return (
      <Empty description={t("collections:highlights.accountUnavailable", "Could not verify the account for this collection.")}>
        <Button onClick={authority.retryVerification}>{t("common:retry", "Retry")}</Button>
      </Empty>
    )
  }
  return (
    <OwnedHighlights
      key={authority.serverScopeKey}
      ownerKey={authority.serverScopeKey}
      scope={authority.requestScope}
      isCurrent={authority.isCurrent}
    />
  )
}

type OwnedHighlightsProps = {
  ownerKey: string
  scope: ServicePromptRequestScope
  isCurrent: () => boolean
}

function OwnedHighlights({ ownerKey, scope, isCurrent }: OwnedHighlightsProps) {
  const { t } = useTranslation(["collections", "common"])
  const api = useTldwApiClient()

  const queryClient = useQueryClient()

  // Store state
  const highlightsPage = useCollectionsStore((s) => s.highlightsPage)
  const highlightsPageSize = useCollectionsStore((s) => s.highlightsPageSize)
  const highlightsSearch = useCollectionsStore((s) => s.highlightsSearch)
  const highlightsGroupByItem = useCollectionsStore((s) => s.highlightsGroupByItem)
  const filterColor = useCollectionsStore((s) => s.filterColor)
  const highlightEditorOpen = useCollectionsStore((s) => s.highlightEditorOpen)

  // Store actions
  const setHighlightsPage = useCollectionsStore((s) => s.setHighlightsPage)
  const setHighlightsSearch = useCollectionsStore((s) => s.setHighlightsSearch)
  const setHighlightsGroupByItem = useCollectionsStore((s) => s.setHighlightsGroupByItem)
  const setFilterColor = useCollectionsStore((s) => s.setFilterColor)
  const openItemDetail = useCollectionsStore((s) => s.openItemDetail)
  const openHighlightEditor = useCollectionsStore((s) => s.openHighlightEditor)

  const [deleteModalOpen, setDeleteModalOpen] = useState(false)
  const [deleteTargetId, setDeleteTargetId] = useState<string | null>(null)
  const [sourceFilter, setSourceFilter] = useState<"reading" | "documents">("reading")
  const [docPage, setDocPage] = useState(1)

  const queryPrefix = useMemo(() => ["collections-highlights", ownerKey] as const, [ownerKey])
  const q = highlightsSearch.trim()
  const settledSearch = useDebounce(q, 300)
  const color = filterColor === "all" ? undefined : filterColor
  const [useLegacy, setUseLegacy] = useState(false)
  const pageQuery = useQuery({
    queryKey: [...queryPrefix, "page", highlightsPage, highlightsPageSize, q, color],
    queryFn: ({ signal }) => api.listHighlightsPage(
      { page: highlightsPage, size: highlightsPageSize, q, color }, { signal, requestScope: scope }
    ),
    enabled: sourceFilter === "reading" && !useLegacy && q === settledSearch,
    retry: false,
    staleTime: 30_000
  })

  // Cross-document PDF & EPUB annotations (ADR-146 Decision 5B)
  const docAnnotationsQuery = useQuery({
    queryKey: [...queryPrefix, "documents", docPage, highlightsPageSize, settledSearch, color],
    queryFn: ({ signal }) =>
      typeof (api as any).listAllAnnotations === "function"
        ? (api as any).listAllAnnotations(
            {
              q: settledSearch || undefined,
              color:
                color && ["yellow", "green", "blue", "pink"].includes(color)
                  ? (color as "yellow" | "green" | "blue" | "pink")
                  : undefined,
              limit: highlightsPageSize,
              offset: (docPage - 1) * highlightsPageSize
            },
            { signal, requestScope: scope }
          )
        : Promise.resolve({ annotations: [], total_count: 0 }),
    enabled: sourceFilter === "documents",
    retry: false,
    staleTime: 30_000
  })

  const docAnnotationItems = useMemo(
    () =>
      docAnnotationsQuery.data?.annotations ??
      docAnnotationsQuery.data?.items ??
      [],
    [docAnnotationsQuery.data]
  )
  const docAnnotationTotal =
    docAnnotationsQuery.data?.total_count ??
    docAnnotationsQuery.data?.total ??
    docAnnotationItems.length

  useEffect(() => {
    setDocPage(1)
  }, [settledSearch, color, sourceFilter])
  const status = readHttpStatus(pageQuery.error)
  const legacy = useLegacy || status === 404 || status === 405
  useEffect(() => {
    if (legacy) setUseLegacy(true)
  }, [legacy])

  type LegacyRows = Awaited<ReturnType<typeof loadLegacyHighlights>>
  const retryFrom = useRef<LegacyRows | undefined>(undefined)
  const legacyQuery = useQuery({
    queryKey: [...queryPrefix, "legacy"],
    queryFn: ({ signal }) => {
      const previous = retryFrom.current
      retryFrom.current = undefined
      return loadLegacyHighlights(api, { signal, requestScope: scope }, previous)
    },
    enabled: legacy,
    retry: false,
    staleTime: 30_000
  })
  const retryMissing = () => {
    retryFrom.current = legacyQuery.data
    void legacyQuery.refetch()
  }
  const legacyFiltered = useMemo(() => {
    const search = q.toLowerCase()
    return (legacyQuery.data ?? []).flatMap(({ highlights }) => (highlights ?? []).filter(row =>
      (!color || row.color === color) && (!search || `${row.quote} ${row.note || ""}`.toLowerCase().includes(search))
    ))
  }, [legacyQuery.data, q, color])
  const partial = legacy && legacyQuery.data?.some(result => result.highlights === null)
  const result = legacy ? legacyQuery : pageQuery
  const highlightsTotal = legacy ? legacyFiltered.length : pageQuery.data?.total ?? 0
  const effectivePage = Math.min(highlightsPage, Math.max(1, Math.ceil(highlightsTotal / highlightsPageSize)))
  const correcting = result.isSuccess && effectivePage !== highlightsPage
  useEffect(() => {
    if (correcting) setHighlightsPage(effectivePage)
  }, [correcting, effectivePage, setHighlightsPage])

  const highlights = useMemo(() => {
    if (!legacy) return pageQuery.data?.items ?? []
    const start = (effectivePage - 1) * highlightsPageSize
    return legacyFiltered.slice(start, start + highlightsPageSize)
  }, [legacy, pageQuery.data, effectivePage, highlightsPageSize, legacyFiltered])
  const highlightsError = result.error ? result.error.message : null
  const highlightsFetching = result.isFetching
  const highlightsLoading = result.isPending || correcting

  const deleteHighlightMutation = useMutation({
    mutationFn: (id: string) => api.deleteHighlight(id, { requestScope: scope })
  })
  const handleRefresh = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: queryPrefix })
  }, [queryClient, queryPrefix])

  const handleSearchChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      setHighlightsSearch(e.target.value)
    },
    [setHighlightsSearch]
  )

  const handlePageChange = useCallback(
    (page: number) => {
      setHighlightsPage(page)
    },
    [setHighlightsPage]
  )

  const handleDeleteClick = useCallback((id: string) => {
    setDeleteTargetId(id)
    setDeleteModalOpen(true)
  }, [])

  const handleDeleteConfirm = useCallback(async () => {
    if (!deleteTargetId) return
    try {
      await deleteHighlightMutation.mutateAsync(deleteTargetId)
      if (!isCurrent()) return
      await queryClient.invalidateQueries({ queryKey: queryPrefix })
      if (!isCurrent()) return
      message.success(t("collections:highlights.deleted", "Highlight deleted"))
      setDeleteModalOpen(false)
      setDeleteTargetId(null)
    } catch (error: unknown) {
      if (!isCurrent()) return
      const err = error instanceof Error ? error : new Error(String(error))
      console.error("Failed to delete highlight", err)
      message.error(err.message || "Failed to delete highlight")
    }
  }, [deleteHighlightMutation, deleteTargetId, isCurrent, queryClient, queryPrefix, t])

  // Group highlights by item if enabled
  const groupedHighlights = useMemo(() => {
    if (!highlightsGroupByItem) return null
    const groups: Record<string, Highlight[]> = {}
    highlights.forEach((h) => {
      const key = h.item_id
      if (!groups[key]) groups[key] = []
      groups[key].push(h)
    })
    return groups
  }, [highlights, highlightsGroupByItem])

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2">
          <Button
            icon={<RefreshCw className="h-4 w-4" />}
            onClick={handleRefresh}
            loading={highlightsFetching}
          >
            {t("common:refresh", "Refresh")}
          </Button>
        </div>

        <div className="flex flex-1 items-center gap-2 sm:max-w-md">
          <Input
            placeholder={t("collections:highlights.searchPlaceholder", "Search highlights...")}
            prefix={<Search className="h-4 w-4 text-text-subtle" />}
            value={highlightsSearch}
            onChange={handleSearchChange}
            allowClear
          />
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-3">
        <Segmented
          size="small"
          value={sourceFilter}
          onChange={(val) => setSourceFilter(val as "reading" | "documents")}
          options={[
            {
              value: "reading",
              label: t("collections:highlights.sourceReading", "Reading List")
            },
            {
              value: "documents",
              label: t("collections:highlights.sourceDocuments", "PDF & EPUB")
            }
          ]}
        />

        <Select
          value={filterColor}
          onChange={setFilterColor}
          options={COLOR_OPTIONS.map((opt) => ({
            ...opt,
            label: (
              <span className="flex items-center gap-2">
                {opt.color && (
                  <span
                    className="h-3 w-3 rounded"
                    style={{ backgroundColor: opt.color }}
                  />
                )}
                {t(`collections:colors.${opt.value}`, opt.label)}
              </span>
            )
          }))}
          className="w-36"
          size="small"
        />

        {sourceFilter === "reading" && (
          <div className="ml-auto flex items-center gap-2">
            <Layers className="h-4 w-4 text-text-muted" />
            <span className="text-sm text-text-muted">
              {t("collections:highlights.groupByItem", "Group by article")}
            </span>
            <Switch
              checked={highlightsGroupByItem}
              onChange={setHighlightsGroupByItem}
              size="small"
            />
          </div>
        )}
      </div>

      {sourceFilter === "documents" ? (
        docAnnotationsQuery.isPending ? (
          <div className="flex items-center justify-center py-12">
            <Spin size="large" />
          </div>
        ) : docAnnotationsQuery.error ? (
          <Empty
            description={
              docAnnotationsQuery.error instanceof Error
                ? docAnnotationsQuery.error.message
                : t("collections:highlights.loadDocumentsError", "Failed to load document annotations")
            }
            image={Empty.PRESENTED_IMAGE_SIMPLE}
          >
            <Button onClick={handleRefresh}>{t("common:retry", "Retry")}</Button>
          </Empty>
        ) : docAnnotationItems.length === 0 ? (
          <Empty
            description={
              highlightsSearch || filterColor !== "all"
                ? t("collections:highlights.noResults", "No highlights match your filters")
                : t("collections:highlights.emptyDocuments", "No PDF or EPUB highlights yet")
            }
            image={Empty.PRESENTED_IMAGE_SIMPLE}
          >
            <a
              href="/document-workspace"
              className="text-sm text-primary hover:underline"
            >
              {t("collections:highlights.openDocumentWorkspace", "Open Document Workspace")}
            </a>
          </Empty>
        ) : (
          <>
            <div className="space-y-3" data-testid="document-annotations-highlights-list">
              {docAnnotationItems.map((item: any) => {
                const locLabel = item.chapter_title
                  ? item.chapter_title
                  : typeof item.location === "number" || /^\d+$/.test(String(item.location))
                    ? `${t("common:page", "Page")} ${item.location}`
                    : item.percentage != null
                      ? `${Math.round(item.percentage)}%`
                      : ""
                return (
                  <Card key={item.id} size="small" className="border-border bg-surface">
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-2 text-xs text-text-muted">
                        <BookOpen className="h-3.5 w-3.5 shrink-0 text-primary" />
                        <span className="truncate font-medium text-text">
                          {item.media_title || `Document #${item.media_id}`}
                        </span>
                        {locLabel && <span className="shrink-0">· {locLabel}</span>}
                      </div>
                      <a
                        href={`/document-workspace?open=${encodeURIComponent(String(item.media_id))}`}
                        className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-primary hover:underline"
                      >
                        <ExternalLink className="h-3 w-3" />
                        {t("collections:highlights.openInReader", "Open in Reader")}
                      </a>
                    </div>
                    {item.text && (
                      <blockquote className="border-l-2 border-primary/50 pl-3 text-sm text-text">
                        "{item.text}"
                      </blockquote>
                    )}
                    {item.note && (
                      <p className="mt-2 text-xs text-text-muted">{item.note}</p>
                    )}
                  </Card>
                )
              })}
            </div>
            {docAnnotationTotal > highlightsPageSize && (
              <div className="flex justify-center pt-4">
                <Pagination
                  current={docPage}
                  pageSize={highlightsPageSize}
                  total={docAnnotationTotal}
                  onChange={setDocPage}
                  showSizeChanger={false}
                />
              </div>
            )}
          </>
        )
      ) : (
        <>
          {partial && (
            <Alert
              variant="warning"
              title={t("collections:highlights.partialLoad", "Some articles could not load their highlights.")}
              action={{
                label: t("common:retry", "Retry"),
                onClick: retryMissing,
                loading: highlightsFetching,
                variant: "outline"
              }}
            />
          )}

          {/* Highlights List */}
          {highlightsLoading && highlights.length === 0 ? (
            <div className="flex items-center justify-center py-12">
              <Spin size="large" />
            </div>
          ) : highlightsError ? (
            <Empty description={highlightsError} image={Empty.PRESENTED_IMAGE_SIMPLE}>
              <Button onClick={handleRefresh}>{t("common:retry", "Retry")}</Button>
            </Empty>
          ) : partial && highlights.length === 0 ? null : highlights.length === 0 ? (
            <Empty
              description={
                highlightsSearch || filterColor !== "all"
                  ? t("collections:highlights.noResults", "No highlights match your filters")
                  : t("collections:highlights.empty", "No highlights yet")
              }
              image={Empty.PRESENTED_IMAGE_SIMPLE}
            >
              <p className="text-sm text-text-muted">
                {t(
                  "collections:highlights.emptyHint",
                  "Highlights you create while reading will appear here."
                )}
              </p>
            </Empty>
          ) : highlightsGroupByItem && groupedHighlights ? (
            <div className="space-y-6">
              {Object.entries(groupedHighlights).map(([itemId, itemHighlights]) => (
                <Card
                  key={itemId}
                  title={
                    <div className="flex items-center justify-between">
                      <span className="font-medium">
                        {itemHighlights[0]?.item_title || "Untitled"}
                      </span>
                      <Button
                        type="link"
                        size="small"
                        icon={<ExternalLink className="h-3 w-3" />}
                        onClick={() => openItemDetail(itemId)}
                      >
                        {t("collections:highlights.viewArticle", "View Article")}
                      </Button>
                    </div>
                  }
                  size="small"
                >
                  <div className="space-y-3">
                    {itemHighlights.map((highlight) => (
                      <HighlightCard
                        key={highlight.id}
                        highlight={highlight}
                        onDelete={handleDeleteClick}
                        onEdit={openHighlightEditor}
                        compact
                      />
                    ))}
                  </div>
                </Card>
              ))}
            </div>
          ) : (
            <div className="space-y-3">
              {highlights.map((highlight) => (
                <HighlightCard
                  key={highlight.id}
                  highlight={highlight}
                  onDelete={handleDeleteClick}
                  onEdit={openHighlightEditor}
                  onViewArticle={() => openItemDetail(highlight.item_id)}
                />
              ))}
            </div>
          )}

          {/* Pagination */}
          {highlightsTotal > highlightsPageSize && (
            <div className="flex justify-center pt-4">
              <Pagination
                current={effectivePage}
                pageSize={highlightsPageSize}
                total={highlightsTotal}
                onChange={handlePageChange}
                showSizeChanger={false}
              />
            </div>
          )}
        </>
      )}

      {/* Delete Confirmation Modal */}
      <Modal
        title={t("collections:highlights.deleteConfirm.title", "Delete Highlight")}
        open={deleteModalOpen}
        onCancel={() => setDeleteModalOpen(false)}
        onOk={handleDeleteConfirm}
        okText={t("common:delete", "Delete")}
        okButtonProps={{ danger: true, loading: deleteHighlightMutation.isPending }}
        cancelText={t("common:cancel", "Cancel")}
      >
        <p>
          {t(
            "collections:highlights.deleteConfirm.message",
            "Are you sure you want to delete this highlight?"
          )}
        </p>
      </Modal>

      {highlightEditorOpen && (
        <Suspense fallback={null}>
          <HighlightEditor onSuccess={handleRefresh} />
        </Suspense>
      )}
    </div>
  )
}
