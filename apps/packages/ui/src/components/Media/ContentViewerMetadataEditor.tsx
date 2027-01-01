import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Button, Input, message } from 'antd'
import { Check, Cpu, MessageSquare, Pencil, RefreshCw, X } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui/primitives/Badge'
import { tldwClient } from '@/services/tldw/TldwApiClient'
import { fetchLinkedDocumentChats } from '@/services/tldw/media-paths'
import type { MediaResultItem } from './types'

const buildSafeDoiHref = (rawDoi: string): string | null => {
  const cleaned = rawDoi
    .trim()
    .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, '')
    .replace(/^doi:/i, '')
    .trim()
  if (!cleaned) return null
  const segments = cleaned.split('/').filter((segment) => segment.length > 0)
  if (segments.length === 0 || segments.some((segment) => segment === '.' || segment === '..')) {
    return null
  }
  return `https://doi.org/${segments.map((segment) => encodeURIComponent(segment)).join('/')}`
}

interface ContentViewerMetadataEditorProps {
  selectedMedia: MediaResultItem
  /** The fetched GET /media/{id} body; list rows carry no author or safe_metadata. */
  mediaDetail?: any
  mediaId: number
  mediaUuid?: string | null
  active: boolean
  onRefreshMedia?: () => void
  onNavigate?: (path: string) => void
}

interface EmbeddingStatusState {
  has_embeddings: boolean
  embedding_count?: number | null
  embedding_model?: string | null
  last_generated?: string | null
}

interface LinkedChatItem {
  id: string
  title: string | null
  last_modified: string
}

const extractSafeMetaString = (raw: any, key: string): string => {
  const safeMeta = raw?.safe_metadata || raw?.metadata || {}
  const val = safeMeta?.[key] ?? raw?.[key]
  return typeof val === 'string' || typeof val === 'number' ? String(val) : ''
}

export const ContentViewerMetadataEditor: React.FC<ContentViewerMetadataEditorProps> = ({
  selectedMedia,
  mediaDetail,
  mediaId,
  mediaUuid,
  active,
  onRefreshMedia,
  onNavigate
}) => {
  const { t } = useTranslation(['review', 'common'])
  const navigateTo = useCallback(
    (path: string) => {
      if (onNavigate) {
        onNavigate(path)
        return
      }
      if (typeof window !== 'undefined') {
        window.location.assign(path)
      }
    },
    [onNavigate]
  )

  const [editing, setEditing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [title, setTitle] = useState(selectedMedia.title || '')
  const [author, setAuthor] = useState(selectedMedia.meta?.author || '')
  const [doi, setDoi] = useState('')
  const [journal, setJournal] = useState('')
  const [year, setYear] = useState('')
  const [license, setLicense] = useState('')

  const [embeddingStatus, setEmbeddingStatus] = useState<EmbeddingStatusState | null>(null)
  const [embeddingLoading, setEmbeddingLoading] = useState(false)
  const [embeddingTriggering, setEmbeddingTriggering] = useState(false)

  const [linkedChats, setLinkedChats] = useState<LinkedChatItem[]>([])
  const [chatsLoading, setChatsLoading] = useState(false)
  const activeMediaIdRef = useRef(mediaId)
  const loadSeqRef = useRef(0)
  const loadAbortRef = useRef<AbortController | null>(null)
  const chatsAbortRef = useRef<AbortController | null>(null)
  // What the auto-load effects already asked for. Refs, not state: clearing
  // state on an item switch re-ran the effects and requested everything twice.
  const statusRequestedForRef = useRef<number | null>(null)
  const chatsRequestedForRef = useRef<string | null>(null)
  activeMediaIdRef.current = mediaId

  const initialFields = useMemo(() => {
    const row = selectedMedia.raw || {}
    // Right after an item switch the page still holds the previous item's detail.
    const detailId = mediaDetail?.media_id ?? mediaDetail?.id
    const detail = detailId == null || Number(detailId) === mediaId ? mediaDetail : null
    // The fetched detail is authoritative for keys it returns (so a cleared
    // value stays cleared); list rows and older servers fall back to the row.
    const hasDetailAuthor = detail != null && 'author' in detail
    const raw = detail != null && 'safe_metadata' in detail ? detail : row
    return {
      title: selectedMedia.title || '',
      author: hasDetailAuthor
        ? String(detail.author || '')
        : selectedMedia.meta?.author || String(row?.author || ''),
      doi: extractSafeMetaString(raw, 'doi'),
      journal: extractSafeMetaString(raw, 'journal') || extractSafeMetaString(raw, 'venue'),
      year: extractSafeMetaString(raw, 'year') || extractSafeMetaString(raw, 'publication_year'),
      license: extractSafeMetaString(raw, 'license')
    }
  }, [mediaDetail, mediaId, selectedMedia])

  const editingRef = useRef(editing)
  editingRef.current = editing
  const appliedFieldsRef = useRef({ mediaId, fields: initialFields })
  useEffect(() => {
    const applied = appliedFieldsRef.current
    appliedFieldsRef.current = { mediaId, fields: initialFields }
    // A detail that arrives (or refreshes) mid-edit fills only the fields the
    // user has not changed; saving then sends just the typed changes.
    const keepEdits = editingRef.current && applied.mediaId === mediaId
    const next = (key: keyof typeof initialFields) => (current: string) =>
      keepEdits && current !== applied.fields[key] ? current : initialFields[key]
    setTitle(next('title'))
    setAuthor(next('author'))
    setDoi(next('doi'))
    setJournal(next('journal'))
    setYear(next('year'))
    setLicense(next('license'))
    if (!keepEdits) setEditing(false)
  }, [initialFields, mediaId])

  useEffect(() => {
    loadSeqRef.current += 1
    loadAbortRef.current?.abort()
    loadAbortRef.current = null
    setEmbeddingStatus(null)
    setEmbeddingLoading(false)
    setEmbeddingTriggering(false)
    statusRequestedForRef.current = null
    chatsAbortRef.current?.abort()
    chatsAbortRef.current = null
    setLinkedChats([])
    setChatsLoading(false)
    chatsRequestedForRef.current = null
    return () => {
      loadAbortRef.current?.abort()
      loadAbortRef.current = null
      chatsAbortRef.current?.abort()
      chatsAbortRef.current = null
    }
  }, [mediaId])

  // Status depends on the media id only and linked chats on its uuid, which
  // usually arrives later with the detail. Loading them together re-requested
  // the status whenever the uuid arrived (2026-12-11 review F13), and skipped
  // the chats when the status had already finished.
  const loadStatus = useCallback(async () => {
    const requestMediaId = mediaId
    const requestSeq = ++loadSeqRef.current
    loadAbortRef.current?.abort()
    const controller = new AbortController()
    loadAbortRef.current = controller
    const isCurrent = () =>
      !controller.signal.aborted &&
      activeMediaIdRef.current === requestMediaId &&
      loadSeqRef.current === requestSeq

    setEmbeddingLoading(true)
    try {
      const status = await tldwClient.getMediaEmbeddingsStatus(requestMediaId, {
        signal: controller.signal
      })
      if (!isCurrent()) return
      setEmbeddingStatus(status)
    } catch {
      if (!isCurrent()) return
      setEmbeddingStatus(null)
    } finally {
      if (isCurrent()) {
        setEmbeddingLoading(false)
      }
    }
  }, [mediaId])

  const loadLinkedChats = useCallback(async () => {
    const requestMediaId = mediaId
    const requestUuid = mediaUuid
    if (!requestUuid) return
    chatsAbortRef.current?.abort()
    const controller = new AbortController()
    chatsAbortRef.current = controller
    const isCurrent = () =>
      !controller.signal.aborted && activeMediaIdRef.current === requestMediaId

    setChatsLoading(true)
    try {
      const items = await fetchLinkedDocumentChats(requestMediaId, requestUuid, {
        limit: 10,
        offset: 0,
        signal: controller.signal
      })
      if (!isCurrent()) return
      setLinkedChats(items)
    } catch {
      if (!isCurrent()) return
      setLinkedChats([])
    } finally {
      if (isCurrent()) {
        setChatsLoading(false)
      }
    }
  }, [mediaId, mediaUuid])

  const loadStatusAndChats = useCallback(
    () => Promise.all([loadStatus(), loadLinkedChats()]),
    [loadStatus, loadLinkedChats]
  )

  useEffect(() => {
    if (!active || statusRequestedForRef.current === mediaId) return
    statusRequestedForRef.current = mediaId
    void loadStatus()
  }, [active, loadStatus, mediaId])

  useEffect(() => {
    if (!active || !mediaUuid || chatsRequestedForRef.current === mediaUuid) return
    chatsRequestedForRef.current = mediaUuid
    void loadLinkedChats()
  }, [active, loadLinkedChats, mediaUuid])

  const handleSaveMetadata = async () => {
    const requestMediaId = mediaId
    const trimmedTitle = title.trim()
    const trimmedAuthor = author.trim()

    if (!trimmedTitle) {
      message.warning(
        t('review:mediaPage.titleRequired', 'Title cannot be empty.')
      )
      return
    }

    const mediaPatch: Record<string, unknown> = {}
    if (trimmedTitle !== initialFields.title) {
      mediaPatch.title = trimmedTitle
    }
    if (trimmedAuthor !== initialFields.author) {
      mediaPatch.author = trimmedAuthor
    }

    const safePatch: Record<string, unknown> = {}
    if (doi.trim() !== initialFields.doi) safePatch.doi = doi.trim()
    if (journal.trim() !== initialFields.journal) safePatch.journal = journal.trim()
    if (year.trim() !== initialFields.year) safePatch.year = year.trim()
    if (license.trim() !== initialFields.license) safePatch.license = license.trim()

    const hasMediaPatch = Object.keys(mediaPatch).length > 0
    const hasSafePatch = Object.keys(safePatch).length > 0
    if (!hasMediaPatch && !hasSafePatch) {
      setEditing(false)
      return
    }

    setSaving(true)
    try {
      if (hasMediaPatch) {
        await tldwClient.updateMediaItem(requestMediaId, mediaPatch)
      }

      if (hasSafePatch) {
        await tldwClient.patchMediaMetadata(requestMediaId, {
          safe_metadata: safePatch,
          merge: true
        })
      }

      if (activeMediaIdRef.current !== requestMediaId) return
      message.success(t('review:mediaPage.metadataSaved', 'Metadata updated'))
      setEditing(false)
      onRefreshMedia?.()
    } catch (err: any) {
      if (activeMediaIdRef.current !== requestMediaId) return
      message.error(
        err?.message || t('review:mediaPage.metadataSaveError', 'Failed to update metadata')
      )
    } finally {
      if (activeMediaIdRef.current === requestMediaId) {
        setSaving(false)
      }
    }
  }

  const handleGenerateEmbeddings = async (forceRegenerate: boolean) => {
    const requestMediaId = mediaId
    setEmbeddingTriggering(true)
    try {
      await tldwClient.generateMediaEmbeddings(requestMediaId, {
        force_regenerate: forceRegenerate
      })
      if (activeMediaIdRef.current !== requestMediaId) return
      message.success(
        t('review:mediaPage.embeddingsQueued', 'Embedding generation started for this item.')
      )
      await loadStatusAndChats()
    } catch (err: any) {
      if (activeMediaIdRef.current !== requestMediaId) return
      message.error(
        err?.message ||
          t('review:mediaPage.embeddingsFailed', 'Failed to generate embeddings.')
      )
    } finally {
      if (activeMediaIdRef.current === requestMediaId) {
        setEmbeddingTriggering(false)
      }
    }
  }

  const safeDoiHref = useMemo(() => (doi ? buildSafeDoiHref(doi) : null), [doi])

  return (
    <div className="space-y-3" data-testid="media-inspector-metadata-editor">
      {/* Embeddings Readiness Card */}
      <div className="rounded-md border border-border bg-surface2/50 p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-text">
            <Cpu className="h-3.5 w-3.5 text-text-muted" />
            {t('review:mediaPage.embeddingsReadiness', 'Semantic index')}
          </span>
          {embeddingLoading ? (
            <span className="text-[11px] text-text-muted">
              {t('common:loading.title', 'Loading...')}
            </span>
          ) : embeddingStatus?.has_embeddings ? (
            <Badge variant="success" size="sm" pill={false}>
              {t('review:mediaPage.embeddingsIndexed', 'Indexed ({{count}})', {
                count: embeddingStatus.embedding_count ?? 1
              })}
            </Badge>
          ) : (
            <Badge variant="secondary" size="sm" pill={false}>
              {t('review:mediaPage.embeddingsNotIndexed', 'Not indexed')}
            </Badge>
          )}
        </div>
        {embeddingStatus?.embedding_model && (
          <div className="text-[11px] text-text-muted truncate" title={embeddingStatus.embedding_model}>
            {t('review:mediaPage.embeddingModel', 'Model')}: {embeddingStatus.embedding_model}
          </div>
        )}
        <div className="flex items-center gap-1.5">
          <Button
            size="small"
            loading={embeddingTriggering}
            onClick={() => void handleGenerateEmbeddings(Boolean(embeddingStatus?.has_embeddings))}
            data-testid="media-embed-action-button"
          >
            {embeddingStatus?.has_embeddings
              ? t('review:mediaPage.reembedItem', 'Re-embed')
              : t('review:mediaPage.embedItem', 'Generate embeddings')}
          </Button>
          <Button
            size="small"
            type="text"
            icon={<RefreshCw className="h-3 w-3" />}
            onClick={() => void loadStatusAndChats()}
            aria-label={t('review:mediaPage.refreshStatus', 'Refresh status')}
          />
        </div>
      </div>

      {/* Inline Bibliographic & Core Metadata Editor */}
      <div className="rounded-md border border-border bg-surface p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-text">
            {t('review:mediaPage.bibliographicMetadata', 'Bibliographic & item metadata')}
          </span>
          {!editing ? (
            <Button
              size="small"
              type="text"
              icon={<Pencil className="h-3 w-3" />}
              onClick={() => setEditing(true)}
              data-testid="media-edit-metadata-button"
            >
              {t('common:edit', 'Edit')}
            </Button>
          ) : (
            <div className="flex items-center gap-1">
              <Button
                size="small"
                type="primary"
                icon={<Check className="h-3 w-3" />}
                loading={saving}
                onClick={() => void handleSaveMetadata()}
                data-testid="media-save-metadata-button"
              >
                {t('common:save', 'Save')}
              </Button>
              <Button
                size="small"
                icon={<X className="h-3 w-3" />}
                aria-label={t('common:cancel', 'Cancel')}
                title={t('common:cancel', 'Cancel')}
                onClick={() => {
                  setTitle(initialFields.title)
                  setAuthor(initialFields.author)
                  setDoi(initialFields.doi)
                  setJournal(initialFields.journal)
                  setYear(initialFields.year)
                  setLicense(initialFields.license)
                  setEditing(false)
                }}
              />
            </div>
          )}
        </div>

        {editing ? (
          <div className="space-y-2">
            <div>
              <label htmlFor={`meta-title-${mediaId}`} className="block text-[11px] text-text-muted mb-0.5">
                {t('review:mediaPage.metaTitle', 'Title')}
              </label>
              <Input
                id={`meta-title-${mediaId}`}
                size="small"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
              />
            </div>
            <div>
              <label htmlFor={`meta-author-${mediaId}`} className="block text-[11px] text-text-muted mb-0.5">
                {t('review:mediaPage.metaAuthor', 'Author')}
              </label>
              <Input
                id={`meta-author-${mediaId}`}
                size="small"
                value={author}
                onChange={(e) => setAuthor(e.target.value)}
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor={`meta-doi-${mediaId}`} className="block text-[11px] text-text-muted mb-0.5">
                  DOI
                </label>
                <Input
                  id={`meta-doi-${mediaId}`}
                  size="small"
                  value={doi}
                  onChange={(e) => setDoi(e.target.value)}
                  placeholder="10.xxxx/..."
                />
              </div>
              <div>
                <label htmlFor={`meta-year-${mediaId}`} className="block text-[11px] text-text-muted mb-0.5">
                  {t('review:mediaPage.metaYear', 'Year')}
                </label>
                <Input
                  id={`meta-year-${mediaId}`}
                  size="small"
                  value={year}
                  onChange={(e) => setYear(e.target.value)}
                  placeholder="2026"
                />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor={`meta-journal-${mediaId}`} className="block text-[11px] text-text-muted mb-0.5">
                  {t('review:mediaPage.metaJournal', 'Journal / Venue')}
                </label>
                <Input
                  id={`meta-journal-${mediaId}`}
                  size="small"
                  value={journal}
                  onChange={(e) => setJournal(e.target.value)}
                />
              </div>
              <div>
                <label htmlFor={`meta-license-${mediaId}`} className="block text-[11px] text-text-muted mb-0.5">
                  {t('review:mediaPage.metaLicense', 'License')}
                </label>
                <Input
                  id={`meta-license-${mediaId}`}
                  size="small"
                  value={license}
                  onChange={(e) => setLicense(e.target.value)}
                  placeholder="CC-BY-4.0"
                />
              </div>
            </div>
          </div>
        ) : (
          <dl className="grid grid-cols-2 gap-x-2 gap-y-1 text-xs m-0">
            <div>
              <dt className="text-[10px] text-text-muted">{t('review:mediaPage.metaAuthor', 'Author')}</dt>
              <dd className="m-0 text-text truncate">{author || '—'}</dd>
            </div>
            <div>
              <dt className="text-[10px] text-text-muted">{t('review:mediaPage.metaYear', 'Year')}</dt>
              <dd className="m-0 text-text truncate">{year || '—'}</dd>
            </div>
            <div>
              <dt className="text-[10px] text-text-muted">DOI</dt>
              <dd className="m-0 text-text truncate">
                {doi && safeDoiHref ? (
                  <a
                    href={safeDoiHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary hover:underline"
                  >
                    {doi}
                  </a>
                ) : (
                  doi || '—'
                )}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] text-text-muted">{t('review:mediaPage.metaJournal', 'Journal')}</dt>
              <dd className="m-0 text-text truncate">{journal || '—'}</dd>
            </div>
          </dl>
        )}
      </div>

      {/* Linked Document Chats */}
      {mediaUuid && (
        <div className="rounded-md border border-border bg-surface p-2.5 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-text">
              <MessageSquare className="h-3.5 w-3.5 text-text-muted" />
              {t('review:mediaPage.linkedChats', 'Linked document chats')}
            </span>
            <span className="text-[11px] text-text-muted">{linkedChats.length}</span>
          </div>
          {chatsLoading ? (
            <div className="text-[11px] text-text-muted">{t('common:loading.title', 'Loading...')}</div>
          ) : linkedChats.length === 0 ? (
            <div className="text-[11px] text-text-muted">
              {t('review:mediaPage.noLinkedChats', 'No chats linked to this document yet.')}
            </div>
          ) : (
            <ul className="space-y-1">
              {linkedChats.map((chat) => (
                <li key={chat.id}>
                  <button
                    type="button"
                    onClick={() => navigateTo(`/chat?conversation_id=${encodeURIComponent(chat.id)}`)}
                    className="w-full text-left rounded px-1.5 py-1 text-xs text-primary hover:bg-surface2 truncate"
                  >
                    {chat.title || chat.id}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}
