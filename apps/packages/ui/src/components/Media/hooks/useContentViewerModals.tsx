import React, { useState, useEffect, useMemo, useCallback, useRef } from 'react'
import { message } from 'antd'
import { bgRequest } from '@/services/background-proxy'
import {
  mediaFilePath,
  mediaFileTokenPath,
  resolveMediaServerUrl,
  watchlistSourcePath
} from '@/services/tldw/media-paths'
import { downloadBlob } from '@/utils/download-blob'
import type { MediaResultItem } from '../types'

type MediaExportFormat = 'json' | 'markdown' | 'text' | 'bibtex'
export type MediaAnnotationColor = 'yellow' | 'green' | 'blue' | 'pink'
type ReingestSchedulePreset = 'hourly' | 'daily' | 'weekly'
type DocumentIntelligenceTab =
  | 'outline'
  | 'insights'
  | 'references'
  | 'figures'
  | 'annotations'

interface MediaAnnotationEntry {
  id: string
  media_id: number
  location: string
  text: string
  color: MediaAnnotationColor
  note?: string
  annotation_type: 'highlight' | 'page_note'
  created_at?: string
  updated_at?: string
}

interface DocumentIntelligencePanelState<T = any> {
  loading: boolean
  error: string | null
  data: T[]
  loaded: boolean
}

type DocumentIntelligencePanelsState = Record<
  DocumentIntelligenceTab,
  DocumentIntelligencePanelState
>

export const DOCUMENT_INTELLIGENCE_TABS: Array<{
  key: DocumentIntelligenceTab
  label: string
}> = [
  { key: 'outline', label: 'Outline' },
  { key: 'insights', label: 'Insights' },
  { key: 'references', label: 'References' },
  { key: 'figures', label: 'Figures' },
  { key: 'annotations', label: 'Annotations' }
]

export const ANNOTATION_COLOR_OPTIONS: Array<{
  value: MediaAnnotationColor
  label: string
}> = [
  { value: 'yellow', label: 'Yellow' },
  { value: 'green', label: 'Green' },
  { value: 'blue', label: 'Blue' },
  { value: 'pink', label: 'Pink' }
]

const REINGEST_CRON_BY_PRESET: Record<ReingestSchedulePreset, string> = {
  hourly: '0 * * * *',
  daily: '0 9 * * *',
  weekly: '0 9 * * MON'
}

const createDefaultDocumentIntelligencePanels =
  (): DocumentIntelligencePanelsState => ({
    outline: { loading: false, error: null, data: [], loaded: false },
    insights: { loading: false, error: null, data: [], loaded: false },
    references: { loading: false, error: null, data: [], loaded: false },
    figures: { loading: false, error: null, data: [], loaded: false },
    annotations: { loading: false, error: null, data: [], loaded: false }
  })

const getErrorStatusCode = (error: unknown): number | null => {
  if (!error || typeof error !== 'object') return null
  const candidate = (error as any).status ?? (error as any).statusCode
  return typeof candidate === 'number' && Number.isFinite(candidate)
    ? candidate
    : null
}

const firstNonEmptyString = (...vals: any[]): string => {
  for (const v of vals) {
    if (typeof v === 'string' && v.trim().length > 0) return v
  }
  return ''
}

const toExportFileStem = (selectedMedia: MediaResultItem): string => {
  const fromTitle = String(selectedMedia.title || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/(^-|-$)/g, '')
  const safeTitle = fromTitle.length > 0 ? fromTitle : `media-${selectedMedia.id}`
  return `${safeTitle}-${selectedMedia.id}`
}

const sanitizeBibtexValue = (value: string): string =>
  value
    .replace(/\\/g, '\\\\')
    .replace(/[{}]/g, '')
    .replace(/\s+/g, ' ')
    .trim()

const toCitationFieldString = (value: unknown): string => {
  if (value == null) return ''
  if (typeof value === 'string') return value.trim()
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  if (Array.isArray(value)) {
    return value
      .flatMap((entry) => {
        if (typeof entry === 'string') return [entry.trim()]
        if (entry && typeof entry === 'object' && 'name' in entry) {
          const name = (entry as { name?: unknown }).name
          return typeof name === 'string' ? [name.trim()] : []
        }
        return []
      })
      .filter(Boolean)
      .join(' and ')
  }
  return ''
}

const toCitationKey = (
  selectedMedia: MediaResultItem,
  safeMetadata: Record<string, unknown>
): string => {
  const doi = toCitationFieldString(safeMetadata.doi)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
  if (doi.length > 0) return doi

  const titleSlug = String(selectedMedia.title || '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
  if (titleSlug.length > 0) {
    const year = toCitationFieldString(
      safeMetadata.year ?? safeMetadata.publication_year ?? safeMetadata.published_year
    )
      .replace(/[^\d]/g, '')
      .slice(0, 4)
    return `${titleSlug}${year ? `_${year}` : ''}`
  }

  return `media_${String(selectedMedia.id).replace(/[^a-z0-9]+/gi, '_')}`
}

const buildBibtexExport = (
  selectedMedia: MediaResultItem,
  exportPayload: {
    title: string
    source: string
    exported_at: string
  },
  safeMetadata: Record<string, unknown>
): string => {
  const entryType = 'article'
  const entryKey = toCitationKey(selectedMedia, safeMetadata)
  const yearField = toCitationFieldString(
    safeMetadata.year ??
      safeMetadata.publication_year ??
      safeMetadata.published_year ??
      safeMetadata.published_at
  )
    .replace(/[^\d]/g, '')
    .slice(0, 4)
  const rawFieldTuples: Array<[string, string]> = [
    ['title', exportPayload.title || `Media ${selectedMedia.id}`],
    ['author', toCitationFieldString(safeMetadata.authors ?? safeMetadata.author)],
    ['journal', toCitationFieldString(safeMetadata.journal)],
    ['year', yearField],
    ['doi', toCitationFieldString(safeMetadata.doi)],
    ['url', toCitationFieldString(safeMetadata.url) || exportPayload.source],
    ['pmid', toCitationFieldString(safeMetadata.pmid)],
    ['eprint', toCitationFieldString(safeMetadata.arxiv_id ?? safeMetadata.arxiv)]
  ]
  const fieldTuples = rawFieldTuples.filter(([, value]) => value.trim().length > 0)

  const body = fieldTuples
    .map(([field, value], index) => {
      const suffix = index === fieldTuples.length - 1 ? '' : ','
      return `  ${field} = {${sanitizeBibtexValue(value)}}${suffix}`
    })
    .join('\n')

  return [`@${entryType}{${entryKey},`, body, '}'].join('\n')
}

export interface UseContentViewerModalsDeps {
  selectedMedia: MediaResultItem | null
  content: string
  mediaDetail: any
  selectedMediaId: string | null
  isNote: boolean
  editingKeywords: string[]
  selectedAnalysis: { type: string; text: string } | null
  collapsedSections: Record<string, boolean>
  setCollapsedSections: (updater: (prev: Record<string, boolean>) => Record<string, boolean>) => void
  contentBodyRef: React.RefObject<HTMLDivElement | null>
  onRefreshMedia?: () => void
  t: (key: string, opts?: Record<string, any>) => string
}

export function useContentViewerModals(deps: UseContentViewerModalsDeps) {
  const {
    selectedMedia,
    content,
    mediaDetail,
    selectedMediaId,
    isNote,
    editingKeywords,
    selectedAnalysis,
    collapsedSections,
    setCollapsedSections,
    contentBodyRef,
    onRefreshMedia,
    t
  } = deps

  const [analysisModalOpen, setAnalysisModalOpen] = useState(false)
  const [diffModalOpen, setDiffModalOpen] = useState(false)
  const [diffLeftText, setDiffLeftText] = useState('')
  const [diffRightText, setDiffRightText] = useState('')
  const [diffLeftLabel, setDiffLeftLabel] = useState('')
  const [diffRightLabel, setDiffRightLabel] = useState('')
  const [diffMetadataSummary, setDiffMetadataSummary] = useState<{
    left: string[]
    right: string[]
    changed: string[]
  } | null>(null)
  const [exportModalOpen, setExportModalOpen] = useState(false)
  const [exportFormat, setExportFormat] = useState<MediaExportFormat>('json')
  const [scheduleRefreshModalOpen, setScheduleRefreshModalOpen] = useState(false)
  const [scheduleRefreshPreset, setScheduleRefreshPreset] =
    useState<ReingestSchedulePreset>('daily')
  const [scheduleRefreshSubmitting, setScheduleRefreshSubmitting] = useState(false)
  const [metadataDetailsExpanded, setMetadataDetailsExpanded] = useState(false)
  const [contentExpanded, setContentExpanded] = useState(true)

  // Document intelligence state
  const [activeIntelligenceTab, setActiveIntelligenceTab] =
    useState<DocumentIntelligenceTab>('outline')
  const [documentIntelligencePanels, setDocumentIntelligencePanels] =
    useState<DocumentIntelligencePanelsState>(() =>
      createDefaultDocumentIntelligencePanels()
    )
  const [loadedDocumentIntelligenceMediaId, setLoadedDocumentIntelligenceMediaId] =
    useState<string | null>(null)

  // Annotation state
  const [annotationSelectionText, setAnnotationSelectionText] = useState('')
  const [annotationSelectionLocation, setAnnotationSelectionLocation] = useState('')
  const [annotationManualText, setAnnotationManualText] = useState('')
  const [annotationDraftNote, setAnnotationDraftNote] = useState('')
  const [annotationDraftColor, setAnnotationDraftColor] =
    useState<MediaAnnotationColor>('yellow')
  const [annotationCreating, setAnnotationCreating] = useState(false)
  const [annotationUpdatingId, setAnnotationUpdatingId] = useState<string | null>(null)
  const [editingAnnotationId, setEditingAnnotationId] = useState<string | null>(null)
  const [editingAnnotationNote, setEditingAnnotationNote] = useState('')
  const [editingAnnotationColor, setEditingAnnotationColor] =
    useState<MediaAnnotationColor>('yellow')
  const [confirmDeleteAnnotationId, setConfirmDeleteAnnotationId] = useState<string | null>(null)
  const [annotationDeletingId, setAnnotationDeletingId] = useState<string | null>(null)
  const [annotationSyncing, setAnnotationSyncing] = useState(false)
  const [referencesEnriched, setReferencesEnriched] = useState(false)

  // Embedded media state
  const [embeddedMediaUrl, setEmbeddedMediaUrl] = useState<string | null>(null)
  const [embeddedMediaLoading, setEmbeddedMediaLoading] = useState(false)
  const [embeddedMediaError, setEmbeddedMediaError] = useState<string | null>(null)
  const embeddedMediaObjectUrlRef = useRef<string | null>(null)

  const intelligenceSectionCollapsed = collapsedSections.intelligence ?? true

  // Reset metadata details on media change
  useEffect(() => {
    setMetadataDetailsExpanded(false)
  }, [selectedMedia?.id])

  // Reset document intelligence on media change
  useEffect(() => {
    setActiveIntelligenceTab('outline')
    setDocumentIntelligencePanels(createDefaultDocumentIntelligencePanels())
    setLoadedDocumentIntelligenceMediaId(null)
    setAnnotationSelectionText('')
    setAnnotationSelectionLocation('')
    setAnnotationManualText('')
    setAnnotationDraftNote('')
    setAnnotationDraftColor('yellow')
    setEditingAnnotationId(null)
    setEditingAnnotationNote('')
    setEditingAnnotationColor('yellow')
    setConfirmDeleteAnnotationId(null)
    setReferencesEnriched(false)
  }, [selectedMediaId, selectedMedia?.kind])

  const sourceUrlForScheduling = useMemo(() => {
    const candidate = firstNonEmptyString(
      selectedMedia?.raw?.url,
      mediaDetail?.url,
      mediaDetail?.source_url,
      mediaDetail?.sourceUrl
    )
    if (!candidate) return ''
    try {
      const parsed = new URL(candidate)
      if (!['http:', 'https:'].includes(parsed.protocol)) return ''
      return candidate
    } catch {
      return ''
    }
  }, [
    mediaDetail?.sourceUrl,
    mediaDetail?.source_url,
    mediaDetail?.url,
    selectedMedia?.raw?.url
  ])

  const canScheduleSourceRefresh = !isNote && sourceUrlForScheduling.length > 0

  const activeDocumentIntelligencePanel =
    documentIntelligencePanels[activeIntelligenceTab]

  const annotationPanelEntries = useMemo(
    () =>
      Array.isArray(documentIntelligencePanels.annotations.data)
        ? (documentIntelligencePanels.annotations.data as MediaAnnotationEntry[])
        : [],
    [documentIntelligencePanels.annotations.data]
  )

  const setAnnotationPanelEntries = useCallback(
    (
      updater:
        | MediaAnnotationEntry[]
        | ((prev: MediaAnnotationEntry[]) => MediaAnnotationEntry[])
    ) => {
      setDocumentIntelligencePanels((prev) => {
        const previousRows = Array.isArray(prev.annotations.data)
          ? (prev.annotations.data as MediaAnnotationEntry[])
          : []
        const nextRows =
          typeof updater === 'function'
            ? (updater as (prev: MediaAnnotationEntry[]) => MediaAnnotationEntry[])(previousRows)
            : updater
        return {
          ...prev,
          annotations: {
            loading: false,
            error: null,
            data: nextRows,
            loaded: true
          }
        }
      })
    },
    []
  )

  const clearAnnotationDraft = useCallback(() => {
    setAnnotationSelectionText('')
    setAnnotationSelectionLocation('')
    setAnnotationManualText('')
    setAnnotationDraftNote('')
    setAnnotationDraftColor('yellow')
  }, [])

  const activeMediaIdRef = useRef<string | null>(selectedMediaId)
  activeMediaIdRef.current = selectedMediaId

  // Fetch a single document intelligence tab lazily on demand (never auto-fires POST /insights)
  const fetchDocumentIntelligenceTab = useCallback(
    async (
      tab: DocumentIntelligenceTab,
      options?: { enrichReferences?: boolean }
    ) => {
      if (!selectedMediaId || isNote) return
      const requestMediaId = selectedMediaId
      const isCurrentMedia = () => activeMediaIdRef.current === requestMediaId
      const encodedMediaId = encodeURIComponent(requestMediaId)

      setDocumentIntelligencePanels((prev) => ({
        ...prev,
        [tab]: {
          ...prev[tab],
          loading: true,
          error: null
        }
      }))

      const handleTabError = (error: unknown) => {
        if (!isCurrentMedia()) return
        const statusCode = getErrorStatusCode(error)
        if (statusCode === 404 || statusCode === 410) {
          setDocumentIntelligencePanels((prev) => ({
            ...prev,
            [tab]: { loading: false, error: null, data: [], loaded: true }
          }))
          return
        }
        const detail =
          (error as { message?: string })?.message?.trim() ||
          t('review:mediaPage.intelligenceLoadError', {
            defaultValue: 'Unable to load this panel. Try again.'
          })
        setDocumentIntelligencePanels((prev) => ({
          ...prev,
          [tab]: {
            loading: false,
            error:
              statusCode === 422
                ? detail
                : t('review:mediaPage.intelligenceLoadError', {
                    defaultValue: 'Unable to load this panel. Try again.'
                  }),
            data: [],
            loaded: true
          }
        }))
      }

      try {
        if (tab === 'outline') {
          const response = await bgRequest<any>({
            path: `/api/v1/media/${encodedMediaId}/outline` as any,
            method: 'GET' as any
          })
          if (!isCurrentMedia()) return
          setDocumentIntelligencePanels((prev) => ({
            ...prev,
            outline: {
              loading: false,
              error: null,
              data: Array.isArray(response?.entries) ? response.entries : [],
              loaded: true
            }
          }))
        } else if (tab === 'insights') {
          const response = await bgRequest<any>({
            path: `/api/v1/media/${encodedMediaId}/insights` as any,
            method: 'POST' as any,
            body: {}
          })
          if (!isCurrentMedia()) return
          setDocumentIntelligencePanels((prev) => ({
            ...prev,
            insights: {
              loading: false,
              error: null,
              data: Array.isArray(response?.insights) ? response.insights : [],
              loaded: true
            }
          }))
        } else if (tab === 'references') {
          const shouldEnrich = Boolean(options?.enrichReferences)
          const response = await bgRequest<any>({
            path: `/api/v1/media/${encodedMediaId}/references?enrich=${shouldEnrich ? 'true' : 'false'}&limit=25` as any,
            method: 'GET' as any
          })
          if (!isCurrentMedia()) return
          if (shouldEnrich) {
            setReferencesEnriched(true)
          }
          setDocumentIntelligencePanels((prev) => ({
            ...prev,
            references: {
              loading: false,
              error: null,
              data: Array.isArray(response?.references) ? response.references : [],
              loaded: true
            }
          }))
        } else if (tab === 'figures') {
          const response = await bgRequest<any>({
            path: `/api/v1/media/${encodedMediaId}/figures?min_size=50` as any,
            method: 'GET' as any
          })
          if (!isCurrentMedia()) return
          setDocumentIntelligencePanels((prev) => ({
            ...prev,
            figures: {
              loading: false,
              error: null,
              data: Array.isArray(response?.figures) ? response.figures : [],
              loaded: true
            }
          }))
        } else if (tab === 'annotations') {
          const response = await bgRequest<any>({
            path: `/api/v1/media/${encodedMediaId}/annotations` as any,
            method: 'GET' as any
          })
          if (!isCurrentMedia()) return
          setDocumentIntelligencePanels((prev) => ({
            ...prev,
            annotations: {
              loading: false,
              error: null,
              data: Array.isArray(response?.annotations) ? response.annotations : [],
              loaded: true
            }
          }))
        }
        if (isCurrentMedia()) {
          setLoadedDocumentIntelligenceMediaId(requestMediaId)
        }
      } catch (error) {
        handleTabError(error)
      }
    },
    [isNote, selectedMediaId, t]
  )

  const fetchDocumentIntelligence = useCallback(async () => {
    await fetchDocumentIntelligenceTab(activeIntelligenceTab, {
      enrichReferences: activeIntelligenceTab === 'references' ? referencesEnriched : false
    })
  }, [activeIntelligenceTab, fetchDocumentIntelligenceTab, referencesEnriched])

  const generateDocumentInsights = useCallback(async () => {
    await fetchDocumentIntelligenceTab('insights')
  }, [fetchDocumentIntelligenceTab])

  const enrichDocumentReferences = useCallback(async () => {
    await fetchDocumentIntelligenceTab('references', { enrichReferences: true })
  }, [fetchDocumentIntelligenceTab])

  const fetchDocumentIntelligenceTabRef = useRef(fetchDocumentIntelligenceTab)
  useEffect(() => {
    fetchDocumentIntelligenceTabRef.current = fetchDocumentIntelligenceTab
  }, [fetchDocumentIntelligenceTab])

  // Auto-fetch ONLY the active read-only tab when section is expanded (never auto-POST /insights)
  useEffect(() => {
    if (intelligenceSectionCollapsed) return
    if (!selectedMediaId || isNote) return
    if (activeIntelligenceTab === 'insights') return
    const panel = documentIntelligencePanels[activeIntelligenceTab]
    if (panel?.loaded || panel?.loading) return
    void fetchDocumentIntelligenceTabRef.current(activeIntelligenceTab)
  }, [
    activeIntelligenceTab,
    documentIntelligencePanels,
    intelligenceSectionCollapsed,
    isNote,
    selectedMediaId
  ])

  // Annotation handlers
  const captureAnnotationSelection = useCallback((selectionText: string, location?: string) => {
    const selectedText = selectionText.trim()
    if (!selectedMediaId || isNote || !selectedText) return

    setAnnotationSelectionText(selectedText.slice(0, 4000))
    setAnnotationSelectionLocation(location || `selection:${Date.now()}`)
    setActiveIntelligenceTab('annotations')
    if (collapsedSections.intelligence ?? true) {
      void setCollapsedSections((prev) => ({
        ...prev,
        intelligence: false
      }))
    }
  }, [collapsedSections.intelligence, isNote, selectedMediaId, setCollapsedSections])

  const handleCaptureAnnotationSelection = useCallback(() => {
    if (!selectedMediaId || isNote) return
    if (typeof window === 'undefined' || typeof window.getSelection !== 'function') {
      return
    }

    const contentNode = contentBodyRef.current
    const selection = window.getSelection()
    if (!contentNode || !selection || selection.rangeCount === 0 || selection.isCollapsed) {
      return
    }

    const range = selection.getRangeAt(0)
    const anchorNode = range.commonAncestorContainer
    if (!contentNode.contains(anchorNode)) {
      return
    }

    const selectedText = selection.toString().trim()
    if (!selectedText) return

    captureAnnotationSelection(selectedText)
  }, [captureAnnotationSelection, contentBodyRef, isNote, selectedMediaId])

  const handleCreateAnnotation = useCallback(async () => {
    if (!selectedMediaId || isNote) return

    const highlightText =
      annotationSelectionText.trim() || annotationManualText.trim()
    const noteText = annotationDraftNote.trim()
    if (!highlightText && !noteText) {
      message.warning(
        t('review:mediaPage.annotationCreateEmpty', {
          defaultValue: 'Select text or enter annotation text first.'
        })
      )
      return
    }

    const annotationType = highlightText ? 'highlight' : 'page_note'
    const annotationLocation =
      annotationSelectionLocation || `manual:${Date.now()}`

    setAnnotationCreating(true)
    try {
      const created = await bgRequest<MediaAnnotationEntry>({
        path: `/api/v1/media/${encodeURIComponent(selectedMediaId)}/annotations` as any,
        method: 'POST' as any,
        headers: { 'Content-Type': 'application/json' },
        body: {
          location: annotationLocation,
          text: highlightText || noteText,
          color: annotationDraftColor,
          note: noteText || undefined,
          annotation_type: annotationType
        }
      })
      setAnnotationPanelEntries((prev) => [...prev, created])
      setLoadedDocumentIntelligenceMediaId(selectedMediaId)
      clearAnnotationDraft()
      message.success(
        t('review:mediaPage.annotationSaved', {
          defaultValue: 'Annotation saved.'
        })
      )
    } catch (error) {
      console.error('Failed to create annotation:', error)
      message.error(
        t('review:mediaPage.annotationSaveFailed', {
          defaultValue: 'Unable to save annotation.'
        })
      )
    } finally {
      setAnnotationCreating(false)
    }
  }, [
    annotationDraftColor,
    annotationDraftNote,
    annotationManualText,
    annotationSelectionLocation,
    annotationSelectionText,
    clearAnnotationDraft,
    isNote,
    selectedMediaId,
    setAnnotationPanelEntries,
    t
  ])

  const startEditAnnotation = useCallback((annotation: MediaAnnotationEntry) => {
    setEditingAnnotationId(annotation.id)
    setEditingAnnotationNote(annotation.note || '')
    setEditingAnnotationColor(annotation.color || 'yellow')
    setConfirmDeleteAnnotationId(null)
  }, [])

  const cancelEditAnnotation = useCallback(() => {
    setEditingAnnotationId(null)
    setEditingAnnotationNote('')
    setEditingAnnotationColor('yellow')
  }, [])

  const handleUpdateAnnotationNote = useCallback(
    async (
      annotation: MediaAnnotationEntry,
      overrides?: { note?: string; color?: MediaAnnotationColor }
    ) => {
      if (!selectedMediaId || isNote) return
      const nextNote = overrides?.note ?? editingAnnotationNote
      const nextColor = overrides?.color ?? editingAnnotationColor

      setAnnotationUpdatingId(annotation.id)
      try {
        const updated = await bgRequest<MediaAnnotationEntry>({
          path: `/api/v1/media/${encodeURIComponent(selectedMediaId)}/annotations/${encodeURIComponent(annotation.id)}` as any,
          method: 'PUT' as any,
          headers: { 'Content-Type': 'application/json' },
          body: { note: nextNote, color: nextColor }
        })
        setAnnotationPanelEntries((prev) =>
          prev.map((entry) => (entry.id === annotation.id ? updated : entry))
        )
        setEditingAnnotationId((current) =>
          current === annotation.id ? null : current
        )
      } catch (error) {
        console.error('Failed to update annotation:', error)
        message.error(
          t('review:mediaPage.annotationUpdateFailed', {
            defaultValue: 'Unable to update annotation.'
          })
        )
      } finally {
        setAnnotationUpdatingId(null)
      }
    },
    [
      editingAnnotationColor,
      editingAnnotationNote,
      isNote,
      selectedMediaId,
      setAnnotationPanelEntries,
      t
    ]
  )

  const handleDeleteAnnotation = useCallback(
    async (annotationId: string) => {
      if (!selectedMediaId || isNote) return

      setAnnotationDeletingId(annotationId)
      try {
        await bgRequest({
          path: `/api/v1/media/${encodeURIComponent(selectedMediaId)}/annotations/${encodeURIComponent(annotationId)}` as any,
          method: 'DELETE' as any
        })
        setAnnotationPanelEntries((prev) =>
          prev.filter((entry) => entry.id !== annotationId)
        )
        setConfirmDeleteAnnotationId((current) =>
          current === annotationId ? null : current
        )
      } catch (error) {
        console.error('Failed to delete annotation:', error)
        message.error(
          t('review:mediaPage.annotationDeleteFailed', {
            defaultValue: 'Unable to delete annotation.'
          })
        )
      } finally {
        setAnnotationDeletingId(null)
      }
    },
    [isNote, selectedMediaId, setAnnotationPanelEntries, t]
  )

  const handleSyncAnnotations = useCallback(async () => {
    if (!selectedMediaId || isNote) return

    setAnnotationSyncing(true)
    try {
      await bgRequest({
        path: `/api/v1/media/${encodeURIComponent(selectedMediaId)}/annotations/sync` as any,
        method: 'POST' as any,
        headers: { 'Content-Type': 'application/json' },
        body: {
          annotations: annotationPanelEntries.map((entry) => ({
            location: entry.location,
            text: entry.text,
            color: entry.color,
            note: entry.note,
            annotation_type: entry.annotation_type
          })),
          client_ids: annotationPanelEntries.map((entry) => entry.id)
        }
      })
      message.success(
        t('review:mediaPage.annotationSyncSuccess', {
          defaultValue: 'Annotations synced.'
        })
      )
    } catch (error) {
      console.error('Failed to sync annotations:', error)
      message.error(
        t('review:mediaPage.annotationSyncFailed', {
          defaultValue: 'Unable to sync annotations.'
        })
      )
    } finally {
      setAnnotationSyncing(false)
    }
  }, [annotationPanelEntries, isNote, selectedMediaId, t])

  // Export
  const handleExportMedia = useCallback(() => {
    if (isNote || !selectedMedia) return
    setExportModalOpen(true)
  }, [isNote, selectedMedia])

  const confirmExportMedia = useCallback(() => {
    if (isNote || !selectedMedia) return

    const citationSafeMetadata =
      mediaDetail?.safe_metadata &&
      typeof mediaDetail.safe_metadata === 'object' &&
      !Array.isArray(mediaDetail.safe_metadata)
        ? (mediaDetail.safe_metadata as Record<string, unknown>)
        : selectedMedia?.raw?.safe_metadata &&
            typeof selectedMedia.raw.safe_metadata === 'object' &&
            !Array.isArray(selectedMedia.raw.safe_metadata)
          ? (selectedMedia.raw.safe_metadata as Record<string, unknown>)
          : {}

    const exportPayload = {
      id: selectedMedia.id,
      title: selectedMedia.title || '',
      type: selectedMedia.meta?.type || '',
      source: selectedMedia.meta?.source || '',
      keywords: editingKeywords,
      content,
      analysis: selectedAnalysis?.text || '',
      exported_at: new Date().toISOString()
    }

    let output = ''
    let extension = 'txt'
    let mimeType = 'text/plain;charset=utf-8'

    if (exportFormat === 'json') {
      output = JSON.stringify(exportPayload, null, 2)
      extension = 'json'
      mimeType = 'application/json;charset=utf-8'
    } else if (exportFormat === 'bibtex') {
      output = buildBibtexExport(selectedMedia, exportPayload, citationSafeMetadata)
      extension = 'bib'
      mimeType = 'application/x-bibtex;charset=utf-8'
    } else if (exportFormat === 'markdown') {
      output = [
        `# ${exportPayload.title || `Media ${exportPayload.id}`}`,
        '',
        `- ID: ${exportPayload.id}`,
        `- Type: ${exportPayload.type || 'N/A'}`,
        `- Source: ${exportPayload.source || 'N/A'}`,
        `- Keywords: ${
          Array.isArray(exportPayload.keywords) && exportPayload.keywords.length > 0
            ? exportPayload.keywords.join(', ')
            : 'None'
        }`,
        `- Exported At: ${exportPayload.exported_at}`,
        '',
        '## Content',
        '',
        exportPayload.content || '',
        '',
        '## Analysis',
        '',
        exportPayload.analysis || ''
      ].join('\n')
      extension = 'md'
      mimeType = 'text/markdown;charset=utf-8'
    } else {
      output = [
        `Title: ${exportPayload.title || `Media ${exportPayload.id}`}`,
        `ID: ${exportPayload.id}`,
        `Type: ${exportPayload.type || 'N/A'}`,
        `Source: ${exportPayload.source || 'N/A'}`,
        `Keywords: ${
          Array.isArray(exportPayload.keywords) && exportPayload.keywords.length > 0
            ? exportPayload.keywords.join(', ')
            : 'None'
        }`,
        `Exported At: ${exportPayload.exported_at}`,
        '',
        'Content:',
        exportPayload.content || '',
        '',
        'Analysis:',
        exportPayload.analysis || ''
      ].join('\n')
      extension = 'txt'
      mimeType = 'text/plain;charset=utf-8'
    }

    try {
      const blob = new Blob([output], { type: mimeType })
      downloadBlob(blob, `${toExportFileStem(selectedMedia)}.${extension}`)
      message.success(
        t('review:mediaPage.exportSuccess', {
          defaultValue: 'Export ready.'
        })
      )
      setExportModalOpen(false)
    } catch (error) {
      console.error('Failed to export media:', error)
      message.error(
        t('review:mediaPage.exportFailed', {
          defaultValue: 'Unable to export this item.'
        })
      )
    }
  }, [content, editingKeywords, exportFormat, isNote, mediaDetail, selectedAnalysis, selectedMedia, t])

  // Reprocess
  const handleReprocessMedia = useCallback(async () => {
    if (isNote || !selectedMediaId) return

    try {
      await bgRequest({
        path: `/api/v1/media/${selectedMediaId}/reprocess` as any,
        method: 'POST' as any,
        headers: { 'Content-Type': 'application/json' },
        body: {
          perform_chunking: true,
          generate_embeddings: true,
          force_regenerate_embeddings: true
        }
      })
      message.success(
        t('review:mediaPage.reprocessQueued', {
          defaultValue: 'Reprocessing started.'
        })
      )
      if (onRefreshMedia) {
        onRefreshMedia()
      }
    } catch (error) {
      console.error('Failed to start reprocess:', error)
      message.error(
        t('review:mediaPage.reprocessFailed', {
          defaultValue:
            'Unable to start reprocessing. Please try again.'
        })
      )
    }
  }, [isNote, onRefreshMedia, selectedMediaId, t])

  // Schedule source refresh
  const handleScheduleSourceRefresh = useCallback(async () => {
    if (!selectedMedia || selectedMedia.kind === 'note' || !sourceUrlForScheduling) return
    const sourceName =
      selectedMedia.title?.trim() ||
      t('review:mediaPage.untitled', { defaultValue: 'Untitled' })
    const scheduleExpr = REINGEST_CRON_BY_PRESET[scheduleRefreshPreset]
    const timezone = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'

    setScheduleRefreshSubmitting(true)
    let createdSourceId: number | null = null
    try {
      const createdSource = await bgRequest<{ id?: number | string }>({
        path: '/api/v1/watchlists/sources' as any,
        method: 'POST' as any,
        body: {
          name: sourceName,
          url: sourceUrlForScheduling,
          source_type: 'site',
          active: true,
          tags: ['media-refresh']
        }
      })
      const sourceId = Number(createdSource?.id)
      if (!Number.isFinite(sourceId) || sourceId <= 0) {
        throw new Error('Invalid watchlist source id')
      }
      createdSourceId = sourceId

      await bgRequest({
        path: '/api/v1/watchlists/jobs' as any,
        method: 'POST' as any,
        body: {
          name: `Refresh: ${sourceName}`,
          description: `Scheduled source refresh for media ${selectedMedia.id}`,
          scope: { sources: [sourceId] },
          schedule_expr: scheduleExpr,
          timezone,
          active: true,
          output_prefs: {
            ingest: {
              persist_to_media_db: true
            }
          }
        }
      })
      message.success(
        t('review:mediaPage.scheduleRefreshSuccess', {
          defaultValue: 'Scheduled source refresh monitor. Manage it in Watchlists.'
        })
      )
      setScheduleRefreshModalOpen(false)
    } catch (error) {
      if (createdSourceId != null) {
        void bgRequest({
          path: watchlistSourcePath(createdSourceId),
          method: 'DELETE'
        }).catch(() => undefined)
      }
      console.error('Failed to schedule source refresh:', error)
      message.error(
        t('review:mediaPage.scheduleRefreshFailed', {
          defaultValue: 'Unable to schedule source refresh.'
        })
      )
    } finally {
      setScheduleRefreshSubmitting(false)
    }
  }, [scheduleRefreshPreset, selectedMedia, sourceUrlForScheduling, t])

  // Embedded media
  const mediaType = String(
    selectedMedia?.meta?.type || mediaDetail?.type || mediaDetail?.media_type || ''
  )
    .toLowerCase()
    .trim()
  const isPlayableMediaType = mediaType === 'audio' || mediaType === 'video'
  const hasOriginalFile = Boolean(
    mediaDetail?.has_original_file ??
      mediaDetail?.hasOriginalFile ??
      selectedMedia?.raw?.has_original_file ??
      selectedMedia?.raw?.hasOriginalFile
  )
  const shouldShowEmbeddedPlayer =
    selectedMedia?.kind === 'media' && isPlayableMediaType && hasOriginalFile

  const resolveMediaMimeType = useCallback((mType: string, mDetail: any): string => {
    const candidates = [
      mDetail?.file_mime_type,
      mDetail?.mime_type,
      mDetail?.metadata?.mime_type,
      mDetail?.metadata?.content_type
    ]
    for (const candidate of candidates) {
      if (typeof candidate === 'string' && candidate.trim().length > 0) {
        return candidate.trim()
      }
    }
    if (mType === 'video') return 'video/mp4'
    if (mType === 'audio') return 'audio/mpeg'
    return 'application/octet-stream'
  }, [])

  const embeddedMediaMimeType = useMemo(
    () => resolveMediaMimeType(mediaType, mediaDetail),
    [mediaDetail, mediaType, resolveMediaMimeType]
  )

  const mediaPlayerRef = useRef<HTMLMediaElement | null>(null)
  const releaseMediaPlayer = useCallback((player: HTMLMediaElement | null) => {
    if (!player?.hasAttribute('src')) return
    player.pause()
    player.removeAttribute('src')
    player.load()
  }, [])
  const setMediaPlayerRef = useCallback((player: HTMLMediaElement | null) => {
    if (mediaPlayerRef.current !== player) releaseMediaPlayer(mediaPlayerRef.current)
    mediaPlayerRef.current = player
  }, [releaseMediaPlayer])

  const tRef = useRef(t)
  tRef.current = t

  // Embedded media: prefer Range-capable stream token URL when >64 MiB; otherwise 64 MiB Blob preview
  const [embeddedMediaTooLarge, setEmbeddedMediaTooLarge] = useState(false)
  const [embeddedMediaStreamUrl, setEmbeddedMediaStreamUrl] = useState<string | null>(null)
  const streamTokenRefreshTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const streamTokenAbortRef = useRef<AbortController | null>(null)
  const streamTokenErrorRetriesRef = useRef(0)
  const streamTokenRefreshingRef = useRef(false)
  const pendingPlaybackRestoreRef = useRef<{ time: number; shouldPlay: boolean } | null>(null)

  const clearStreamTokenRefreshTimer = useCallback(() => {
    if (streamTokenRefreshTimerRef.current !== null) {
      clearTimeout(streamTokenRefreshTimerRef.current)
      streamTokenRefreshTimerRef.current = null
    }
  }, [])

  const mintAndApplyStreamToken = useCallback(
    async (
      mediaId: string | number,
      signal: AbortSignal,
      options?: { preservePlayback?: boolean }
    ): Promise<boolean> => {
      try {
        const tokenResp = await bgRequest<{
          stream_url?: string
          url?: string
          token?: string
          expires_in?: number
        }>({
          path: mediaFileTokenPath(mediaId),
          method: 'POST',
          abortSignal: signal
        })
        if (signal.aborted) return true
        const rawStreamUrl = tokenResp?.stream_url || tokenResp?.url
        if (typeof rawStreamUrl === 'string' && rawStreamUrl.trim().length > 0) {
          const resolvedUrl = await resolveMediaServerUrl(rawStreamUrl)
          if (signal.aborted) return true

          if (options?.preservePlayback) {
            const player = mediaPlayerRef.current
            if (player) {
              const currentTime = Number.isFinite(player.currentTime) ? player.currentTime : 0
              const shouldPlay = !player.paused && !player.ended
              if (currentTime > 0 || shouldPlay) {
                pendingPlaybackRestoreRef.current = { time: currentTime, shouldPlay }
              }
            }
          }

          setEmbeddedMediaStreamUrl(resolvedUrl)
          setEmbeddedMediaUrl(resolvedUrl)

          // Proactively refresh before token expiry so long sessions never hit 401 on seek
          clearStreamTokenRefreshTimer()
          const rawTtl = Number(tokenResp?.expires_in)
          const ttlSeconds = Number.isFinite(rawTtl) && rawTtl > 0 ? rawTtl : 300
          const refreshLeadSeconds =
            ttlSeconds > 60 ? Math.min(ttlSeconds * 0.8, ttlSeconds - 30) : ttlSeconds * 0.8
          const refreshDelayMs = Math.max(1000, Math.floor(refreshLeadSeconds * 1000))
          streamTokenRefreshTimerRef.current = setTimeout(() => {
            streamTokenRefreshTimerRef.current = null
            if (signal.aborted) return
            void mintAndApplyStreamToken(mediaId, signal, { preservePlayback: true })
          }, refreshDelayMs)

          return true
        }
      } catch {
        // Stream token unavailable on server
      }
      return false
    },
    [clearStreamTokenRefreshTimer]
  )

  const handleEmbeddedMediaLoadedMetadata = useCallback(() => {
    const pending = pendingPlaybackRestoreRef.current
    const player = mediaPlayerRef.current
    if (!pending || !player) return
    pendingPlaybackRestoreRef.current = null
    try {
      if (pending.time > 0 && Number.isFinite(pending.time)) {
        player.currentTime = pending.time
      }
      if (pending.shouldPlay && typeof player.play === 'function') {
        void player.play()?.catch?.(() => {})
      }
    } catch {
      // Ignore browser autoplay/seek restrictions
    }
  }, [])

  const handleEmbeddedMediaError = useCallback(() => {
    if (!selectedMediaId || !embeddedMediaStreamUrl) return
    if (embeddedMediaUrl?.startsWith('blob:')) return
    if (streamTokenRefreshingRef.current || streamTokenErrorRetriesRef.current >= 2) return
    const controller = streamTokenAbortRef.current
    if (!controller || controller.signal.aborted) return
    streamTokenErrorRetriesRef.current += 1
    streamTokenRefreshingRef.current = true
    void mintAndApplyStreamToken(selectedMediaId, controller.signal, {
      preservePlayback: true
    }).finally(() => {
      streamTokenRefreshingRef.current = false
    })
  }, [embeddedMediaStreamUrl, embeddedMediaUrl, mintAndApplyStreamToken, selectedMediaId])

  useEffect(() => {
    const revokeObjectUrl = () => {
      if (
        embeddedMediaObjectUrlRef.current &&
        typeof URL !== 'undefined' &&
        typeof URL.revokeObjectURL === 'function'
      ) {
        URL.revokeObjectURL(embeddedMediaObjectUrlRef.current)
        embeddedMediaObjectUrlRef.current = null
      }
    }

    clearStreamTokenRefreshTimer()
    streamTokenAbortRef.current?.abort()
    streamTokenAbortRef.current = null
    streamTokenErrorRetriesRef.current = 0
    streamTokenRefreshingRef.current = false
    pendingPlaybackRestoreRef.current = null
    releaseMediaPlayer(mediaPlayerRef.current)
    setEmbeddedMediaError(null)
    setEmbeddedMediaTooLarge(false)
    setEmbeddedMediaStreamUrl(null)
    setEmbeddedMediaLoading(false)
    setEmbeddedMediaUrl(null)
    revokeObjectUrl()

    if (!shouldShowEmbeddedPlayer || !selectedMediaId) {
      return () => {
        clearStreamTokenRefreshTimer()
        revokeObjectUrl()
      }
    }

    const controller = new AbortController()
    streamTokenAbortRef.current = controller
    setEmbeddedMediaLoading(true)

    ;(async () => {
      const MAX_BLOB_PREVIEW_BYTES = 64 * 1024 * 1024
      const knownFileSize = Number(
        mediaDetail?.file_size ??
          mediaDetail?.metadata?.file_size ??
          selectedMedia?.raw?.file_size ??
          0
      )
      const tryStreamToken = () => mintAndApplyStreamToken(selectedMediaId, controller.signal)

      try {
        // When known size exceeds the 64 MiB in-memory Blob budget, stream directly via Range token
        if (Number.isFinite(knownFileSize) && knownFileSize > MAX_BLOB_PREVIEW_BYTES) {
          if (await tryStreamToken()) return
        }

        const fileBuffer = await bgRequest<ArrayBuffer>({
          path: `/api/v1/media/${selectedMediaId}/file` as any,
          method: 'GET' as any,
          responseType: 'arrayBuffer',
          abortSignal: controller.signal,
          maxResponseBytes: MAX_BLOB_PREVIEW_BYTES
        })
        if (controller.signal.aborted) return

        const asArrayBuffer =
          fileBuffer instanceof ArrayBuffer
            ? fileBuffer
            : fileBuffer && (fileBuffer as any).buffer instanceof ArrayBuffer
              ? (fileBuffer as any).buffer
              : null
        if (!asArrayBuffer) {
          throw new Error('No media file bytes returned')
        }
        if (typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
          throw new Error('Object URLs are unavailable in this environment')
        }

        const blob = new Blob([asArrayBuffer], { type: embeddedMediaMimeType })
        const objectUrl = URL.createObjectURL(blob)
        embeddedMediaObjectUrlRef.current = objectUrl
        setEmbeddedMediaUrl(objectUrl)
      } catch (error) {
        if (controller.signal.aborted) return
        const tooLarge = (error as { code?: string })?.code === 'RESPONSE_TOO_LARGE'
        if (tooLarge && (await tryStreamToken())) {
          return
        }
        if (controller.signal.aborted) return
        console.debug('Failed to load embedded media file', error)
        setEmbeddedMediaTooLarge(tooLarge)
        setEmbeddedMediaError(
          tooLarge
            ? tRef.current('review:mediaPage.embeddedMediaTooLarge', {
                defaultValue: 'This file exceeds the 64 MiB embedded preview limit.'
              })
            : tRef.current('review:mediaPage.embeddedMediaLoadFailed', {
                defaultValue: 'Unable to load media preview.'
              })
        )
      } finally {
        if (!controller.signal.aborted) {
          setEmbeddedMediaLoading(false)
        }
      }
    })()

    return () => {
      clearStreamTokenRefreshTimer()
      controller.abort()
      if (streamTokenAbortRef.current === controller) {
        streamTokenAbortRef.current = null
      }
      pendingPlaybackRestoreRef.current = null
      releaseMediaPlayer(mediaPlayerRef.current)
      revokeObjectUrl()
    }
  }, [
    clearStreamTokenRefreshTimer,
    embeddedMediaMimeType,
    mintAndApplyStreamToken,
    releaseMediaPlayer,
    selectedMediaId,
    shouldShowEmbeddedPlayer
  ])

  const handleDownloadOriginalFile = useCallback(async () => {
    if (!selectedMediaId || isNote) return
    const fallbackFilename =
      (typeof mediaDetail?.original_filename === 'string' && mediaDetail.original_filename.trim()) ||
      (typeof selectedMedia?.title === 'string' && selectedMedia.title.trim()) ||
      `media-${selectedMediaId}`
    try {
      const fileBuffer = await bgRequest<ArrayBuffer>({
        path: mediaFilePath(selectedMediaId),
        method: 'GET',
        responseType: 'arrayBuffer'
      })
      const asArrayBuffer =
        fileBuffer instanceof ArrayBuffer
          ? fileBuffer
          : fileBuffer && (fileBuffer as any).buffer instanceof ArrayBuffer
            ? (fileBuffer as any).buffer
            : null
      if (asArrayBuffer) {
        const blob = new Blob([asArrayBuffer], {
          type: embeddedMediaMimeType || 'application/octet-stream'
        })
        downloadBlob(blob, fallbackFilename)
        return
      }
    } catch (error) {
      const tooLarge = (error as { code?: string })?.code === 'RESPONSE_TOO_LARGE'
      if (!tooLarge) {
        // Fall through to mint a fresh signed stream URL
      }
    }
    try {
      const tokenResp = await bgRequest<{ stream_url?: string; url?: string }>({
        path: mediaFileTokenPath(selectedMediaId),
        method: 'POST'
      })
      const rawStreamUrl = tokenResp?.stream_url || tokenResp?.url
      if (rawStreamUrl && typeof window !== 'undefined') {
        const resolvedUrl = await resolveMediaServerUrl(rawStreamUrl)
        window.open(resolvedUrl, '_blank', 'noopener,noreferrer')
        return
      }
    } catch {
      // No download transport succeeded
    }
    message.error(
      tRef.current('review:mediaPage.originalFileDownloadFailed', {
        defaultValue: 'Could not download original file.'
      })
    )
  }, [embeddedMediaMimeType, isNote, mediaDetail?.original_filename, selectedMedia?.title, selectedMediaId])

  // Show diff handler
  const handleShowDiff = useCallback(
    (left: string, right: string, leftLabel: string, rightLabel: string, metadataDiff?: { left: string[]; right: string[]; changed: string[] }) => {
      setDiffLeftText(left)
      setDiffRightText(right)
      setDiffLeftLabel(leftLabel)
      setDiffRightLabel(rightLabel)
      setDiffMetadataSummary(metadataDiff || null)
      setDiffModalOpen(true)
    },
    []
  )

  const closeDiffModal = useCallback(() => {
    setDiffModalOpen(false)
    setDiffMetadataSummary(null)
  }, [])

  return {
    // Analysis modal
    analysisModalOpen,
    setAnalysisModalOpen,
    // Diff modal
    diffModalOpen,
    diffLeftText,
    diffRightText,
    diffLeftLabel,
    diffRightLabel,
    diffMetadataSummary,
    handleShowDiff,
    closeDiffModal,
    // Export modal
    exportModalOpen,
    setExportModalOpen,
    exportFormat,
    setExportFormat,
    handleExportMedia,
    confirmExportMedia,
    // Schedule refresh modal
    scheduleRefreshModalOpen,
    setScheduleRefreshModalOpen,
    scheduleRefreshPreset,
    setScheduleRefreshPreset,
    scheduleRefreshSubmitting,
    handleScheduleSourceRefresh,
    sourceUrlForScheduling,
    canScheduleSourceRefresh,
    // Metadata
    metadataDetailsExpanded,
    setMetadataDetailsExpanded,
    contentExpanded,
    setContentExpanded,
    // Document intelligence
    activeIntelligenceTab,
    setActiveIntelligenceTab,
    documentIntelligencePanels,
    intelligenceSectionCollapsed,
    activeDocumentIntelligencePanel,
    fetchDocumentIntelligence,
    generateDocumentInsights,
    enrichDocumentReferences,
    referencesEnriched,
    // Annotations
    annotationSelectionText,
    annotationManualText,
    setAnnotationManualText,
    annotationDraftNote,
    setAnnotationDraftNote,
    annotationDraftColor,
    setAnnotationDraftColor,
    annotationCreating,
    annotationUpdatingId,
    editingAnnotationId,
    editingAnnotationNote,
    setEditingAnnotationNote,
    editingAnnotationColor,
    setEditingAnnotationColor,
    startEditAnnotation,
    cancelEditAnnotation,
    confirmDeleteAnnotationId,
    setConfirmDeleteAnnotationId,
    annotationDeletingId,
    annotationSyncing,
    annotationPanelEntries,
    captureAnnotationSelection,
    handleCaptureAnnotationSelection,
    handleCreateAnnotation,
    handleUpdateAnnotationNote,
    handleDeleteAnnotation,
    handleSyncAnnotations,
    clearAnnotationDraft,
    // Reprocess
    handleReprocessMedia,
    // Embedded media
    mediaType,
    isPlayableMediaType,
    shouldShowEmbeddedPlayer,
    embeddedMediaUrl,
    embeddedMediaLoading,
    embeddedMediaError,
    embeddedMediaTooLarge,
    embeddedMediaMimeType,
    handleDownloadOriginalFile,
    handleEmbeddedMediaError,
    handleEmbeddedMediaLoadedMetadata,
    mediaPlayerRef,
    setMediaPlayerRef,
    // Developer tools
    REINGEST_CRON_BY_PRESET: REINGEST_CRON_BY_PRESET as Record<string, string>
  }
}
