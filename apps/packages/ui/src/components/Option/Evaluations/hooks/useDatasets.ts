/**
 * useDatasets hook
 * Handles dataset CRUD operations and queries
 */

import { useMemo } from "react"
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import {
  createDataset,
  deleteDataset,
  getDataset,
  listDatasets,
  type DatasetListResponse,
  type DatasetResponse,
  type DatasetSample
} from "@/services/evaluations"
import { useEvaluationsStore } from "@/store/evaluations"

// Helper to ensure API responses are ok
const ensureOk = <T,>(resp: any): T => {
  if (!resp?.ok) {
    const err = new Error(resp?.error || `HTTP ${resp?.status}`)
    ;(err as any).resp = resp
    throw err
  }
  return resp as T
}

export function useDatasetsList(params?: { limit?: number; offset?: number }) {
  return useQuery({
    queryKey: ["evaluations", "datasets", params || { limit: 50, offset: 0 }],
    queryFn: () => listDatasets(params || { limit: 50, offset: 0 })
  })
}

export function useWizardDatasetOptions(enabled: boolean) {
  const pageSize = 50
  const pages = useInfiniteQuery({
    queryKey: ["evaluations", "datasets", "wizard-options"],
    enabled,
    initialPageParam: 0,
    queryFn: async ({ pageParam }) => {
      const response = await listDatasets({ limit: pageSize, offset: pageParam })
      return ensureOk<{ data: DatasetListResponse }>(response).data
    },
    getNextPageParam: (page, _pages, offset) => {
      const next = offset + pageSize
      return page.data.length && (page.has_more ?? next < (page.total ?? 0)) ? next : undefined
    }
  })
  const datasets = useMemo(() => {
    // A live offset catalog can repeat a row after an insertion between requests.
    const byId = new Map<string, DatasetResponse>()
    for (const page of pages.data?.pages ?? []) {
      for (const dataset of page.data) byId.set(dataset.id, dataset)
    }
    return Array.from(byId.values())
  }, [pages.data])
  return {
    datasets,
    loading: pages.isLoading,
    pageAction: pages.hasNextPage || pages.isError
      ? {
          failed: pages.isError,
          loading: pages.isFetching,
          onClick: () => {
            if (pages.isError && !pages.isFetchNextPageError) void pages.refetch()
            else void pages.fetchNextPage({ cancelRefetch: false })
          }
        }
      : undefined
  }
}

export function useDatasetDetail(
  datasetId: string | null,
  params?: { include_samples?: boolean; limit?: number; offset?: number }
) {
  return useQuery({
    queryKey: ["evaluations", "dataset", datasetId, params],
    queryFn: () =>
      getDataset(datasetId as string, params || { include_samples: true }),
    enabled: !!datasetId
  })
}

export function useCreateDataset() {
  const { t } = useTranslation(["evaluations", "common"])
  const queryClient = useQueryClient()
  const notification = useAntdNotification()
  const { closeCreateDataset, setInlineDatasetEnabled } = useEvaluationsStore(
    (s) => ({
      closeCreateDataset: s.closeCreateDataset,
      setInlineDatasetEnabled: s.setInlineDatasetEnabled
    })
  )

  return useMutation({
    mutationFn: async (payload: {
      name: string
      description?: string
      samples: DatasetSample[]
      metadata?: Record<string, any>
    }) => ensureOk<{ data: DatasetResponse }>(await createDataset(payload)),
    onSuccess: (resp) => {
      void queryClient.invalidateQueries({
        queryKey: ["evaluations", "datasets"]
      })
      const createdId = resp?.data?.id
      // If created from the create eval modal, attach the dataset
      if (createdId) {
        setInlineDatasetEnabled(false)
      }
      notification.success({
        message: t("evaluations:datasetCreateSuccessTitle", {
          defaultValue: "Dataset created"
        }),
        description: t("evaluations:datasetCreateSuccessDescription", {
          defaultValue: "Your dataset is ready to use in evaluations."
        })
      })
    },
    onError: (error: any) => {
      const retryAfter = error?.resp?.retryAfterMs
      notification.error({
        message: t("evaluations:datasetCreateErrorTitle", {
          defaultValue: "Failed to create dataset"
        }),
        description:
          error?.message ||
          t("evaluations:datasetCreateErrorDescription", {
            defaultValue:
              "The server rejected this dataset. Check the fields and try again."
          }) +
            (retryAfter
              ? ` — retry after ${Math.ceil(Number(retryAfter) / 1000)}s`
              : "")
      })
    }
  })
}

export function useDeleteDataset() {
  const { t } = useTranslation(["evaluations", "common"])
  const queryClient = useQueryClient()
  const notification = useAntdNotification()

  return useMutation({
    mutationFn: async (datasetId: string) =>
      ensureOk(await deleteDataset(datasetId)),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: ["evaluations", "datasets"]
      })
      notification.success({
        message: t("evaluations:datasetDeleteSuccessTitle", {
          defaultValue: "Dataset deleted"
        })
      })
    },
    onError: () => {
      notification.error({
        message: t("evaluations:datasetDeleteErrorTitle", {
          defaultValue: "Failed to delete dataset"
        })
      })
    }
  })
}

export function useLoadDatasetSamples() {
  const { t } = useTranslation(["evaluations", "common"])
  const notification = useAntdNotification()
  const {
    setViewingDataset,
    setDatasetSamples,
    setDatasetSamplesPage,
    setDatasetSamplesTotal
  } = useEvaluationsStore((s) => ({
    setViewingDataset: s.setViewingDataset,
    setDatasetSamples: s.setDatasetSamples,
    setDatasetSamplesPage: s.setDatasetSamplesPage,
    setDatasetSamplesTotal: s.setDatasetSamplesTotal
  }))

  return useMutation({
    mutationFn: async (args: {
      datasetId: string
      page?: number
      pageSize?: number
    }) => {
      const page = Math.max(1, Number(args.page || 1))
      const pageSize = Math.max(1, Number(args.pageSize || 20))
      return ensureOk<{ data: DatasetResponse }>(
        await getDataset(args.datasetId, {
          include_samples: true,
          limit: pageSize,
          offset: (page - 1) * pageSize
        })
      )
    },
    onSuccess: (resp, variables) => {
      const data = resp?.data || null
      setViewingDataset(data)
      setDatasetSamples(data?.samples || [])
      setDatasetSamplesPage(Math.max(1, Number(variables.page || 1)))
      setDatasetSamplesTotal(
        typeof data?.sample_count === "number" ? data.sample_count : null
      )
    },
    onError: (error: any) => {
      notification.error({
        message: t("evaluations:datasetLoadErrorTitle", {
          defaultValue: "Failed to load dataset"
        }),
        description: error?.message
      })
    }
  })
}

export function useCloseDatasetViewer() {
  const { setViewingDataset, setDatasetSamples, setDatasetSamplesTotal } =
    useEvaluationsStore((s) => ({
      setViewingDataset: s.setViewingDataset,
      setDatasetSamples: s.setDatasetSamples,
      setDatasetSamplesTotal: s.setDatasetSamplesTotal
    }))

  return () => {
    setViewingDataset(null)
    setDatasetSamples([])
    setDatasetSamplesTotal(null)
  }
}

// Parse JSON samples from text input
export function parseSamplesJson(
  text: string
): { samples: DatasetSample[] | null; error: string | null } {
  if (!text.trim()) {
    return { samples: null, error: null }
  }
  try {
    const parsed = JSON.parse(text)
    if (Array.isArray(parsed)) {
      return { samples: parsed, error: null }
    }
    return { samples: null, error: "Samples must be an array" }
  } catch (e: any) {
    return { samples: null, error: e?.message || "Invalid JSON" }
  }
}
