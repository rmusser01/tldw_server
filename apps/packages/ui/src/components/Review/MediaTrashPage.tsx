import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useLocation, useNavigate } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Loader2, RefreshCw, Trash2, Undo2 } from 'lucide-react'
import FeatureEmptyState from '@/components/Common/FeatureEmptyState'
import { useDebounce } from '@/hooks/useDebounce'
import { useServerOnline } from '@/hooks/useServerOnline'
import { useServerCapabilities } from '@/hooks/useServerCapabilities'
import { useDemoMode } from '@/context/demo-mode'
import { useConnectionActions, useConnectionUxState } from '@/hooks/useConnectionState'
import { useAntdMessage } from '@/hooks/useAntdMessage'
import { useConfirmDanger } from '@/components/Common/confirm-danger'
import { Pagination } from '@/components/Media/Pagination'
import { bgRequest } from '@/services/background-proxy'
import { toAllowedPath } from '@/services/tldw/path-utils'

const BULK_ACTION_BATCH_SIZE = 10
const BULK_ACTION_DELAY_MS = 100
const PAGE_SIZE = 20

type TrashItem = {
  id: number
  title?: string
  type?: string
  url?: string
  trash_date?: string | null
  deleted_at?: string | null
  trashDate?: string | null
}

type TrashResponse = {
  items: TrashItem[]
  retention_days?: number | null
  retention_policy?: {
    days?: number | null
    label?: string | null
  } | null
  pagination?: {
    page?: number
    results_per_page?: number
    total_pages?: number
    total_items?: number
  }
}

const executeBatchedRequests = async <T,>(
  ids: number[],
  makeRequest: (id: number) => Promise<T>,
  signal?: AbortSignal
): Promise<{ successCount: number; failedCount: number }> => {
  const results: PromiseSettledResult<T>[] = []
  for (let i = 0; i < ids.length; i += BULK_ACTION_BATCH_SIZE) {
    if (signal?.aborted) break
    const chunk = ids.slice(i, i + BULK_ACTION_BATCH_SIZE).map(makeRequest)
    results.push(...(await Promise.allSettled(chunk)))
    if (i + BULK_ACTION_BATCH_SIZE < ids.length) {
      if (signal?.aborted) break
      await new Promise((resolve) => setTimeout(resolve, BULK_ACTION_DELAY_MS))
    }
  }
  const successCount = results.filter((result) => result.status === 'fulfilled').length
  return { successCount, failedCount: ids.length - successCount }
}

const isAbortError = (err: unknown) =>
  err instanceof Error && err.message.toLowerCase().includes('abort')

const formatTrashDate = (value?: string | null): string | null => {
  if (!value) return null
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return null
  return parsed.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit'
  })
}

const resolveTrashDate = (item: TrashItem): string | null =>
  item.deleted_at || item.trash_date || item.trashDate || null

const TrashPageContent: React.FC = () => {
  const { t } = useTranslation(['review', 'common'])
  const navigate = useNavigate()
  const location = useLocation()
  const message = useAntdMessage()
  const confirmDanger = useConfirmDanger()
  const handoffContext = useMemo(() => {
    const params = new URLSearchParams(location.search)
    const fromParam = (params.get('from') || '').trim()
    const rawIds = (params.get('ids') || '').trim()
    const ids = rawIds
      ? rawIds
          .split(',')
          .map((token) => Number(token.trim()))
          .filter((id) => Number.isSafeInteger(id) && id > 0)
      : []
    const backPath = fromParam === 'media-multi' ? '/media?view=compare' : '/media'
    const backLabel =
      fromParam === 'media-multi'
        ? t('review:trashPage.backToMultiReview', { defaultValue: 'Back to Compare & Review' })
        : t('review:trashPage.backToMedia', { defaultValue: 'Back to Media Library' })
    return { from: fromParam, ids: Array.from(new Set(ids)), backPath, backLabel }
  }, [location.search, t])
  const handoffIdSet = useMemo(() => new Set(handoffContext.ids), [handoffContext.ids])
  const hasAppliedHandoffSelection = useRef(false)
  const [page, setPage] = useState(1)
  const [searchQuery, setSearchQuery] = useState('')
  const requestedSearch = searchQuery.trim()
  const search = useDebounce(requestedSearch, 300)
  const isSearchPending = search !== requestedSearch
  const queryClient = useQueryClient()
  const refreshAfterMutation = useCallback(
    () => queryClient.resetQueries({ queryKey: ['media-trash'] }),
    [queryClient]
  )
  const [actionId, setActionId] = useState<number | null>(null)
  const [actionType, setActionType] = useState<'restore' | 'delete' | null>(null)
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set())
  const [bulkAction, setBulkAction] = useState<'restore' | 'delete' | 'empty' | null>(null)
  const selectAllRef = useRef<HTMLInputElement | null>(null)
  const bulkActionAbortRef = useRef<AbortController | null>(null)

  const resultRevision = useRef(0)

  const { data: trash, isLoading, isFetching, isError, refetch } = useQuery({
    queryKey: ['media-trash', page, PAGE_SIZE, search],
    queryFn: ({ signal }) => {
      const query = new URLSearchParams({ page: String(page), results_per_page: String(PAGE_SIZE) })
      if (search) query.set('search', search)
      return bgRequest<TrashResponse>({ path: toAllowedPath(`/api/v1/media/trash?${query}`), abortSignal: signal })
    },
    enabled: !isSearchPending,
    staleTime: 20_000
  })

  const data = isSearchPending ? undefined : trash
  const displayItems = useMemo(() => data?.items ?? [], [data])
  const hasData = Boolean(data)
  const pagination = hasData ? data?.pagination : undefined
  const totalItems = hasData ? Number(pagination?.total_items ?? displayItems.length) : 0
  const totalPages = hasData
    ? Number(pagination?.total_pages ?? (displayItems.length > 0 ? 1 : 0))
    : 0
  const visibleSelectedIds = useMemo(
    () => displayItems.filter((item) => selectedIds.has(item.id)).map((item) => item.id),
    [displayItems, selectedIds]
  )
  const selectedCount = visibleSelectedIds.length
  const allVisibleSelected = displayItems.length > 0 && selectedCount === displayItems.length
  const someVisibleSelected = selectedCount > 0 && !allVisibleSelected
  const isBulkBusy = bulkAction !== null
  const isAnyActionBusy = isBulkBusy || actionId !== null
  const canEmptyTrash = hasData && !isError && !isFetching && !search && totalItems > 0
  const showLoadingState = (isSearchPending || isLoading || isFetching) && !hasData
  const retentionDays = useMemo(() => {
    const fromRoot = data?.retention_days
    if (typeof fromRoot === 'number' && Number.isFinite(fromRoot)) return fromRoot
    const fromPolicy = data?.retention_policy?.days
    if (typeof fromPolicy === 'number' && Number.isFinite(fromPolicy)) return fromPolicy
    return null
  }, [data?.retention_days, data?.retention_policy?.days])
  const retentionLabel = useMemo(() => {
    const label = data?.retention_policy?.label
    if (typeof label === 'string' && label.trim().length > 0) return label.trim()
    if (retentionDays != null) {
      return t('review:trashPage.retentionConfigured', {
        defaultValue: 'Auto-purge after {{days}} days in trash.',
        days: retentionDays
      })
    }
    return t('review:trashPage.retentionUnknown', {
      defaultValue: 'Auto-purge policy is not configured or not reported by this server.'
    })
  }, [data?.retention_policy?.label, retentionDays, t])

  useEffect(() => {
    return () => {
      bulkActionAbortRef.current?.abort()
    }
  }, [page, requestedSearch])

  useEffect(() => {
    // A confirmation belongs to the result that opened it, including across an A → B → A change.
    return () => { resultRevision.current += 1 }
  }, [page, requestedSearch, data, isError])

  useEffect(() => {
    const lastPage = Math.max(1, totalPages)
    if (hasData && page > lastPage) setPage(lastPage)
  }, [hasData, page, totalPages])

  useEffect(() => {
    if (selectAllRef.current) {
      selectAllRef.current.indeterminate = someVisibleSelected
    }
  }, [someVisibleSelected])

  // Pre-select recently trashed items passed via ?ids= once visible
  useEffect(() => {
    if (hasAppliedHandoffSelection.current || handoffIdSet.size === 0 || displayItems.length === 0) {
      return
    }
    const matching = displayItems.filter((item) => handoffIdSet.has(item.id)).map((item) => item.id)
    if (matching.length > 0) {
      hasAppliedHandoffSelection.current = true
      setSelectedIds(new Set(matching))
    }
  }, [displayItems, handoffIdSet])

  // Keep bulk actions scoped to the currently visible results.
  useEffect(() => {
    setSelectedIds((prev) => {
      if (prev.size === 0) return prev
      const next = new Set<number>()
      displayItems.forEach((item) => {
        if (prev.has(item.id)) next.add(item.id)
      })
      return next
    })
  }, [displayItems])

  const toggleSelected = useCallback((id: number) => {
    setSelectedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) {
        next.delete(id)
      } else {
        next.add(id)
      }
      return next
    })
  }, [])

  const toggleSelectAllVisible = useCallback(() => {
    setSelectedIds((prev) => {
      const next = new Set(prev)
      if (displayItems.length === 0) return next
      if (displayItems.every((item) => next.has(item.id))) {
        displayItems.forEach((item) => next.delete(item.id))
      } else {
        displayItems.forEach((item) => next.add(item.id))
      }
      return next
    })
  }, [displayItems])

  const restoreItem = useCallback(async (item: TrashItem) => {
    if (item.id == null) return
    setActionId(item.id)
    setActionType('restore')
    try {
      await bgRequest({
        path: toAllowedPath(`/api/v1/media/${item.id}/restore`),
        method: 'POST'
      })
      message.success(
        t('review:trashPage.restoreSuccess', {
          defaultValue: 'Item restored'
        })
      )
      await refreshAfterMutation()
    } catch (err) {
      console.error('Failed to restore trashed item:', err)
      message.error(
        t('review:trashPage.restoreFailed', {
          defaultValue: 'Failed to restore item'
        })
      )
    } finally {
      setActionId(null)
      setActionType(null)
    }
  }, [message, refreshAfterMutation, t])

  const deleteItem = useCallback(async (item: TrashItem) => {
    if (item.id == null) return
    const revision = resultRevision.current
    const ok = await confirmDanger({
      title: t('common:confirmTitle', { defaultValue: 'Please confirm' }),
      content: t('review:trashPage.deletePermanentConfirm', {
        defaultValue: 'Permanently delete this item? This cannot be undone.'
      }),
      okText: t('common:delete', { defaultValue: 'Delete' }),
      cancelText: t('common:cancel', { defaultValue: 'Cancel' })
    })
    if (!ok || resultRevision.current !== revision) return

    setActionId(item.id)
    setActionType('delete')
    try {
      await bgRequest({
        path: toAllowedPath(`/api/v1/media/${item.id}/permanent`),
        method: 'DELETE'
      })
      message.success(
        t('review:trashPage.deletePermanentSuccess', {
          defaultValue: 'Item permanently deleted'
        })
      )
      await refreshAfterMutation()
    } catch (err) {
      console.error('Failed to permanently delete trashed item:', err)
      message.error(
        t('review:trashPage.deletePermanentFailed', {
          defaultValue: 'Failed to delete item'
        })
      )
    } finally {
      setActionId(null)
      setActionType(null)
    }
  }, [confirmDanger, message, refreshAfterMutation, t])

  const finishBulkAction = useCallback(async (controller: AbortController) => {
    // Even an interrupted batch can have completed individual writes.
    try {
      await refreshAfterMutation()
    } finally {
      if (bulkActionAbortRef.current === controller) {
        bulkActionAbortRef.current = null
        setSelectedIds(new Set())
        setBulkAction(null)
      }
    }
  }, [refreshAfterMutation])

  const handleBulkRestore = useCallback(async () => {
    const ids = visibleSelectedIds
    if (ids.length === 0) return
    bulkActionAbortRef.current?.abort()
    const controller = new AbortController()
    bulkActionAbortRef.current = controller
    setBulkAction('restore')
    try {
      const { successCount, failedCount } = await executeBatchedRequests(
        ids,
        (id) =>
          bgRequest({
            path: toAllowedPath(`/api/v1/media/${id}/restore`),
            method: 'POST',
            abortSignal: controller.signal
          }),
        controller.signal
      )
      if (controller.signal.aborted) return
      if (successCount > 0) {
        message.success(
          t('review:trashPage.restoreSelectedSuccess', {
            defaultValue: 'Restored {{count}} items',
            count: successCount
          })
        )
      }
      if (failedCount > 0) {
        message.error(
          t('review:trashPage.restoreSelectedPartial', {
            defaultValue: 'Failed to restore {{count}} items',
            count: failedCount
          })
        )
      }
    } catch (err) {
      if (isAbortError(err)) return
      console.error('Failed to restore selected items:', err)
      message.error(
        t('review:trashPage.restoreSelectedFailed', {
          defaultValue: 'Failed to restore selected items'
        })
      )
    } finally {
      await finishBulkAction(controller)
    }
  }, [message, finishBulkAction, visibleSelectedIds, t])

  const handleBulkDelete = useCallback(async () => {
    const ids = visibleSelectedIds
    if (ids.length === 0) return
    const revision = resultRevision.current
    const ok = await confirmDanger({
      title: t('common:confirmTitle', { defaultValue: 'Please confirm' }),
      content: t('review:trashPage.deleteSelectedConfirm', {
        defaultValue: 'Permanently delete {{count}} items? This cannot be undone.',
        count: ids.length
      }),
      okText: t('common:delete', { defaultValue: 'Delete' }),
      cancelText: t('common:cancel', { defaultValue: 'Cancel' })
    })
    if (!ok || resultRevision.current !== revision) return
    bulkActionAbortRef.current?.abort()
    const controller = new AbortController()
    bulkActionAbortRef.current = controller
    setBulkAction('delete')
    try {
      const { successCount, failedCount } = await executeBatchedRequests(
        ids,
        (id) =>
          bgRequest({
            path: toAllowedPath(`/api/v1/media/${id}/permanent`),
            method: 'DELETE',
            abortSignal: controller.signal
          }),
        controller.signal
      )
      if (controller.signal.aborted) return
      if (successCount > 0) {
        message.success(
          t('review:trashPage.deleteSelectedSuccess', {
            defaultValue: 'Deleted {{count}} items',
            count: successCount
          })
        )
      }
      if (failedCount > 0) {
        message.error(
          t('review:trashPage.deleteSelectedPartial', {
            defaultValue: 'Failed to delete {{count}} items',
            count: failedCount
          })
        )
      }
    } catch (err) {
      if (isAbortError(err)) return
      console.error('Failed to delete selected items:', err)
      message.error(
        t('review:trashPage.deleteSelectedFailed', {
          defaultValue: 'Failed to delete selected items'
        })
      )
    } finally {
      await finishBulkAction(controller)
    }
  }, [confirmDanger, message, finishBulkAction, visibleSelectedIds, t])

  const handleEmptyTrash = useCallback(async () => {
    if (!canEmptyTrash) return
    const revision = resultRevision.current
    const ok = await confirmDanger({
      title: t('common:confirmTitle', { defaultValue: 'Please confirm' }),
      content: t('review:trashPage.emptyTrashConfirm', {
        defaultValue:
          'Permanently delete all items in trash? This cannot be undone.'
      }),
      okText: t('common:delete', { defaultValue: 'Delete' }),
      cancelText: t('common:cancel', { defaultValue: 'Cancel' })
    })
    if (!ok || resultRevision.current !== revision) return
    bulkActionAbortRef.current?.abort()
    const controller = new AbortController()
    bulkActionAbortRef.current = controller
    setBulkAction('empty')
    try {
      const response = await bgRequest<{
        deleted_count?: number
        failed_count?: number
      }>({
        path: toAllowedPath('/api/v1/media/trash/empty'),
        method: 'POST',
        abortSignal: controller.signal
      })
      if (controller.signal.aborted) return
      const deletedCount = Number(response?.deleted_count || 0)
      const failedCount = Number(response?.failed_count || 0)
      if (deletedCount > 0) {
        message.success(
          t('review:trashPage.emptyTrashSuccess', {
            defaultValue: 'Deleted {{count}} items',
            count: deletedCount
          })
        )
      }
      if (failedCount > 0) {
        message.error(
          t('review:trashPage.emptyTrashPartial', {
            defaultValue: '{{count}} items could not be deleted',
            count: failedCount
          })
        )
      }
      if (deletedCount === 0 && failedCount === 0) {
        message.info(
          t('review:trashPage.emptyTrashNone', {
            defaultValue: 'Trash already empty'
          })
        )
      }
    } catch (err) {
      if (isAbortError(err)) return
      console.error('Failed to empty trash:', err)
      message.error(
        t('review:trashPage.emptyTrashFailed', {
          defaultValue: 'Failed to empty trash'
        })
      )
    } finally {
      await finishBulkAction(controller)
    }
  }, [canEmptyTrash, confirmDanger, message, finishBulkAction, t])

  return (
    <div className="flex flex-1 flex-col px-6 pb-8 pt-6">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => navigate(handoffContext.backPath)}
          className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2"
          data-testid="trash-back-button"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          {handoffContext.backLabel}
        </button>
        {handoffContext.ids.length > 0 ? (
          <span
            className="rounded-full bg-primary/10 px-2.5 py-1 text-xs font-medium text-primaryStrong"
            data-testid="trash-handoff-summary"
          >
            {t('review:trashPage.recentlyTrashedCount', {
              defaultValue: 'Showing {{count}} recently trashed item(s)',
              count: handoffContext.ids.length
            })}
          </span>
        ) : null}
      </div>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold text-text">
            {t('review:trashPage.title', { defaultValue: 'Trash' })}
          </h1>
          <p className="text-xs text-text-muted">
            {t('review:trashPage.subtitle', {
              defaultValue:
                'Items moved to trash stay here until you restore or permanently delete them.'
            })}
          </p>
          <p
            className="mt-1 text-xs text-text-muted"
            data-testid="trash-retention-policy"
          >
            {retentionLabel}
          </p>
          <div className="mt-3 flex max-w-sm items-center gap-2">
            <input
              type="search"
              value={searchQuery}
              onChange={(event) => {
                setSearchQuery(event.target.value)
                setPage(1)
              }}
              placeholder={t('review:trashPage.searchPlaceholder', {
                defaultValue: 'Search trash by title, type, or ID'
              })}
              aria-label={t('review:trashPage.searchLabel', {
                defaultValue: 'Search trash'
              })}
              className="w-full rounded-md border border-border bg-surface px-3 py-1.5 text-xs text-text placeholder:text-text-muted focus:border-primary focus:outline-none"
            />
            {searchQuery.trim().length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setSearchQuery('')
                  setPage(1)
                }}
                className="rounded-md border border-border px-2 py-1.5 text-xs text-text-muted hover:bg-surface2 hover:text-text"
              >
                {t('common:clear', { defaultValue: 'Clear' })}
              </button>
            )}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => refetch()}
            className="inline-flex items-center gap-2 rounded-md border border-border px-3 py-1.5 text-xs text-text-muted hover:bg-surface2 hover:text-text disabled:opacity-60"
            disabled={isSearchPending || isFetching || isAnyActionBusy}
          >
            {isFetching ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            {t('review:trashPage.refresh', { defaultValue: 'Refresh' })}
          </button>
          <button
            type="button"
            onClick={handleEmptyTrash}
            className="inline-flex items-center gap-2 rounded-md border border-danger/40 px-3 py-1.5 text-xs text-danger hover:bg-danger/10 disabled:opacity-60"
            disabled={!canEmptyTrash || isAnyActionBusy}
          >
            {bulkAction === 'empty' ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Trash2 className="h-3.5 w-3.5" />
            )}
            {t('review:trashPage.emptyTrash', { defaultValue: 'Empty trash' })}
          </button>
        </div>
      </div>

      {hasData && !isError && displayItems.length > 0 && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-surface px-3 py-2 text-xs text-text-muted">
          <label className="inline-flex items-center gap-2">
            <input
              ref={selectAllRef}
              type="checkbox"
              className="h-4 w-4 rounded border-border text-primary focus:ring-primary"
              checked={allVisibleSelected}
              onChange={toggleSelectAllVisible}
              disabled={isAnyActionBusy}
              aria-label={t('review:trashPage.selectAllVisible', {
                defaultValue: 'Select all visible'
              })}
            />
            <span>{t('review:trashPage.selectAllVisible', { defaultValue: 'Select all visible' })}</span>
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <span>
              {t('review:trashPage.selectedCount', {
                defaultValue: '{{count}} selected',
                count: selectedCount
              })}
            </span>
            <button
              type="button"
              onClick={handleBulkRestore}
              disabled={selectedCount === 0 || isAnyActionBusy}
              className="inline-flex items-center gap-2 rounded-md border border-border px-3 py-1.5 text-xs text-text hover:bg-surface2 disabled:opacity-60"
            >
              {bulkAction === 'restore' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Undo2 className="h-3.5 w-3.5" />
              )}
              {t('review:trashPage.restoreSelected', { defaultValue: 'Restore selected' })}
            </button>
            <button
              type="button"
              onClick={handleBulkDelete}
              disabled={selectedCount === 0 || isAnyActionBusy}
              className="inline-flex items-center gap-2 rounded-md border border-danger/40 px-3 py-1.5 text-xs text-danger hover:bg-danger/10 disabled:opacity-60"
            >
              {bulkAction === 'delete' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Trash2 className="h-3.5 w-3.5" />
              )}
              {t('review:trashPage.deleteSelected', { defaultValue: 'Delete selected' })}
            </button>
          </div>
        </div>
      )}

      <div className="mt-6 flex-1">
        {showLoadingState ? (
          <div className="flex h-full items-center justify-center text-text-muted">
            <Loader2 className="h-5 w-5 animate-spin" />
          </div>
        ) : isError ? (
          <FeatureEmptyState
            title={t('review:trashPage.errorTitle', {
              defaultValue: 'Unable to load trash'
            })}
            description={t('review:trashPage.errorDescription', {
              defaultValue:
                'We could not load trash items. Check your connection and try again.'
            })}
            examples={[]}
            primaryActionLabel={t('common:retry', { defaultValue: 'Retry' })}
            onPrimaryAction={refetch}
            primaryDisabled={isFetching}
          />
        ) : displayItems.length === 0 && !search ? (
          <FeatureEmptyState
            title={t('review:trashPage.emptyTitle', {
              defaultValue: 'Trash is empty'
            })}
            description={t('review:trashPage.emptyDescription', {
              defaultValue:
                'Deleted media items show up here until you restore them or delete them permanently.'
            })}
            examples={[]}
          />
        ) : displayItems.length === 0 ? (
          <FeatureEmptyState
            title={t('review:trashPage.searchEmptyTitle', {
              defaultValue: 'No matching trash items'
            })}
            description={t('review:trashPage.searchEmptyDescription', {
              defaultValue: 'Try a broader search or clear the current filter.'
            })}
            examples={[]}
            primaryActionLabel={t('common:clear', { defaultValue: 'Clear' })}
            onPrimaryAction={() => {
              setSearchQuery('')
              setPage(1)
            }}
          />
        ) : (
          <div className="space-y-3">
            {displayItems.map((item) => {
              const isRestoring = actionId === item.id && actionType === 'restore'
              const isDeleting = actionId === item.id && actionType === 'delete'
              const isChecked = selectedIds.has(item.id)
              const isBusy = isAnyActionBusy
              const trashedAt = formatTrashDate(resolveTrashDate(item))
              const isHandoffItem = handoffIdSet.has(item.id)
              return (
                <div
                  key={item.id}
                  data-handoff-highlight={isHandoffItem ? 'true' : undefined}
                  className={`flex flex-wrap items-center justify-between gap-4 rounded-lg border px-4 py-3 ${
                    isHandoffItem
                      ? 'border-primary/50 bg-primary/5'
                      : 'border-border bg-surface'
                  }`}
                >
                  <div className="flex min-w-0 flex-1 items-start gap-3">
                    <input
                      type="checkbox"
                      className="mt-1 h-4 w-4 rounded border-border text-primary focus:ring-primary"
                      checked={isChecked}
                      onChange={() => toggleSelected(item.id)}
                      disabled={isBusy}
                      aria-label={t('review:trashPage.selectItem', {
                        defaultValue: 'Select item {{id}}',
                        id: item.id
                      })}
                    />
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium text-text">
                        {item.title || `Media ${item.id}`}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-text-muted">
                        <span className="rounded-full bg-surface2 px-2 py-0.5">
                          {item.type || t('review:mediaPage.notAvailable', { defaultValue: 'N/A' })}
                        </span>
                        <span>#{item.id}</span>
                        <span data-testid={`trash-item-deleted-at-${item.id}`}>
                          {trashedAt
                            ? t('review:trashPage.deletedAt', {
                                defaultValue: 'Deleted: {{date}}',
                                date: trashedAt
                              })
                            : t('review:trashPage.deletedAtUnavailable', {
                                defaultValue: 'Deleted date unavailable'
                              })}
                        </span>
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => restoreItem(item)}
                      disabled={isBusy}
                      className="inline-flex items-center gap-2 rounded-md border border-border px-3 py-1.5 text-xs text-text hover:bg-surface2 disabled:opacity-60"
                    >
                      {isRestoring ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Undo2 className="h-3.5 w-3.5" />
                      )}
                      {isRestoring
                        ? t('review:trashPage.restoring', { defaultValue: 'Restoring...' })
                        : t('review:trashPage.restore', { defaultValue: 'Restore' })}
                    </button>
                    <button
                      type="button"
                      onClick={() => deleteItem(item)}
                      disabled={isBusy}
                      className="inline-flex items-center gap-2 rounded-md border border-danger/40 px-3 py-1.5 text-xs text-danger hover:bg-danger/10 disabled:opacity-60"
                    >
                      {isDeleting ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5" />
                      )}
                      {isDeleting
                        ? t('review:trashPage.deleting', { defaultValue: 'Deleting...' })
                        : t('review:trashPage.deletePermanent', { defaultValue: 'Delete permanently' })}
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {hasData && !isError && (
        <div className="mt-6">
          <Pagination
            currentPage={page}
            totalPages={totalPages}
            onPageChange={setPage}
            totalItems={totalItems}
            itemsPerPage={PAGE_SIZE}
            currentItemsCount={displayItems.length}
          />
        </div>
      )}
    </div>
  )
}

const MediaTrashPage: React.FC = () => {
  const { t } = useTranslation(['review', 'common', 'settings'])
  const navigate = useNavigate()
  const isOnline = useServerOnline()
  const { capabilities, loading: capsLoading } = useServerCapabilities()
  const { demoEnabled } = useDemoMode()
  const { uxState } = useConnectionUxState()
  const { checkOnce } = useConnectionActions()

  const mediaUnsupported = !capsLoading && capabilities && !capabilities.hasMedia

  if (!isOnline && uxState !== 'testing') {
    if (uxState === 'error_auth' || uxState === 'configuring_auth') {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.authTitle', {
              defaultValue: 'Add your credentials to use Media'
            })}
            description={t('review:mediaEmpty.authDescription', {
              defaultValue:
                'Your server is reachable, but Media needs valid credentials before it can load.'
            })}
            examples={[]}
            primaryActionLabel={t('settings:tldw.openSettings', {
              defaultValue: 'Open Settings'
            })}
            onPrimaryAction={() => navigate('/settings/tldw')}
          />
        </div>
      )
    }

    if (uxState === 'unconfigured' || uxState === 'configuring_url') {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.setupTitle', {
              defaultValue: 'Finish setup to use Media'
            })}
            description={t('review:mediaEmpty.setupDescription', {
              defaultValue:
                'Finish the tldw server setup flow, then return here to manage trashed media.'
            })}
            examples={[]}
            primaryActionLabel={t('settings:tldw.finishSetup', {
              defaultValue: 'Finish Setup'
            })}
            onPrimaryAction={() => navigate('/')}
          />
        </div>
      )
    }

    if (uxState === 'error_unreachable') {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.unreachableTitle', {
              defaultValue: "Can't reach your tldw server right now"
            })}
            description={t('review:mediaEmpty.unreachableDescription', {
              defaultValue:
                'Your server settings are saved, but Media cannot reach the tldw server right now.'
            })}
            examples={[]}
            primaryActionLabel={t('option:buttonRetry', {
              defaultValue: 'Retry connection'
            })}
            onPrimaryAction={() => {
              void checkOnce()
            }}
            secondaryActionLabel={t('settings:healthSummary.diagnostics', {
              defaultValue: 'Health & diagnostics'
            })}
            onSecondaryAction={() => navigate('/settings/health')}
          />
        </div>
      )
    }

    if (demoEnabled) {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.apiOfflineTitle', {
              defaultValue: 'Media API not available offline'
            })}
            description={t('review:mediaEmpty.offlineDescription', {
              defaultValue:
                'This feature requires connection to the tldw server. Please check your server connection.'
            })}
            examples={[]}
          />
        </div>
      )
    }

    return (
      <div className="flex h-full items-center justify-center">
        <FeatureEmptyState
          title={t('review:mediaEmpty.serverOfflineTitle', {
            defaultValue: 'Server offline'
          })}
          description={t('review:mediaEmpty.offlineDescription', {
            defaultValue: 'Please check your server connection.'
          })}
          examples={[]}
        />
      </div>
    )
  }

  if (capsLoading) {
    return (
      <div className="flex h-full items-center justify-center text-text-muted">
        <Loader2 className="h-5 w-5 animate-spin" />
      </div>
    )
  }

  if (mediaUnsupported) {
    return (
      <FeatureEmptyState
        title={
          <span className="inline-flex items-center gap-2">
            <span className="rounded-full bg-warn/10 px-2 py-0.5 text-[11px] font-medium text-warn">
              {t('review:mediaEmpty.featureUnavailableBadge', {
                defaultValue: 'Feature unavailable'
              })}
            </span>
            <span>
              {t('review:mediaEmpty.offlineTitle', {
                defaultValue: 'Media API not available on this server'
              })}
            </span>
          </span>
        }
        description={t('review:mediaEmpty.offlineDescription', {
          defaultValue:
            'This workspace depends on Media Review support in your tldw server. You can continue using chat, notes, and other tools while you upgrade to a version that includes Media.'
        })}
        examples={[
          t('review:mediaEmpty.offlineExample1', {
            defaultValue:
              'Open Diagnostics to confirm your server version and available APIs.'
          }),
          t('review:mediaEmpty.offlineExample2', {
            defaultValue: 'After upgrading, reload the extension and return to Media.'
          }),
          t('review:mediaEmpty.offlineTechnicalDetails', {
            defaultValue:
              'Technical details: this tldw server does not advertise the Media endpoints (for example, /api/v1/media and /api/v1/media/search).'
          })
        ]}
        primaryActionLabel={t('settings:healthSummary.diagnostics', {
          defaultValue: 'Open Diagnostics'
        })}
        onPrimaryAction={() => navigate('/settings/health')}
      />
    )
  }

  return <TrashPageContent />
}

export default MediaTrashPage
