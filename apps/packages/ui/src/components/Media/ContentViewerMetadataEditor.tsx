import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { Button, Input, Tag, message } from 'antd'
import { Check, Cpu, MessageSquare, Pencil, RefreshCw, X } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { tldwClient } from '@/services/tldw/TldwApiClient'
import { bgRequest } from '@/services/background-proxy'
import type { MediaResultItem } from './types'

interface ContentViewerMetadataEditorProps {
  selectedMedia: MediaResultItem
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
  const [loadedStatusFor, setLoadedStatusFor] = useState<number | null>(null)

  const [linkedChats, setLinkedChats] = useState<LinkedChatItem[]>([])
  const [chatsLoading, setChatsLoading] = useState(false)

  const initialFields = useMemo(() => {
    const raw = selectedMedia.raw || {}
    return {
      title: selectedMedia.title || '',
      author: selectedMedia.meta?.author || String(raw?.author || ''),
      doi: extractSafeMetaString(raw, 'doi'),
      journal: extractSafeMetaString(raw, 'journal') || extractSafeMetaString(raw, 'venue'),
      year: extractSafeMetaString(raw, 'year') || extractSafeMetaString(raw, 'publication_year'),
      license: extractSafeMetaString(raw, 'license')
    }
  }, [selectedMedia])

  useEffect(() => {
    setTitle(initialFields.title)
    setAuthor(initialFields.author)
    setDoi(initialFields.doi)
    setJournal(initialFields.journal)
    setYear(initialFields.year)
    setLicense(initialFields.license)
    setEditing(false)
  }, [initialFields, mediaId])

  useEffect(() => {
    setEmbeddingStatus(null)
    setLoadedStatusFor(null)
    setLinkedChats([])
  }, [mediaId])

  const loadStatusAndChats = useCallback(async () => {
    setEmbeddingLoading(true)
    try {
      const status = await tldwClient.getMediaEmbeddingsStatus(mediaId)
      setEmbeddingStatus(status)
    } catch {
      setEmbeddingStatus(null)
    } finally {
      setEmbeddingLoading(false)
      setLoadedStatusFor(mediaId)
    }

    if (mediaUuid) {
      setChatsLoading(true)
      try {
        const page = await bgRequest<{ items?: LinkedChatItem[] }>({
          path: `/api/v1/media/${encodeURIComponent(String(mediaId))}/chat-conversations?media_uuid=${encodeURIComponent(mediaUuid)}&limit=10&offset=0` as any,
          method: 'GET'
        })
        setLinkedChats(Array.isArray(page?.items) ? page.items : [])
      } catch {
        setLinkedChats([])
      } finally {
        setChatsLoading(false)
      }
    }
  }, [mediaId, mediaUuid])

  useEffect(() => {
    if (!active || loadedStatusFor === mediaId) return
    void loadStatusAndChats()
  }, [active, loadStatusAndChats, loadedStatusFor, mediaId])

  const handleSaveMetadata = async () => {
    setSaving(true)
    try {
      const trimmedTitle = title.trim()
      const trimmedAuthor = author.trim()
      if (
        trimmedTitle !== initialFields.title ||
        trimmedAuthor !== initialFields.author
      ) {
        await tldwClient.updateMediaItem(mediaId, {
          ...(trimmedTitle ? { title: trimmedTitle } : {}),
          ...(trimmedAuthor !== initialFields.author ? { author: trimmedAuthor } : {})
        })
      }

      const safePatch: Record<string, unknown> = {}
      if (doi.trim() !== initialFields.doi) safePatch.doi = doi.trim()
      if (journal.trim() !== initialFields.journal) safePatch.journal = journal.trim()
      if (year.trim() !== initialFields.year) safePatch.year = year.trim()
      if (license.trim() !== initialFields.license) safePatch.license = license.trim()

      if (Object.keys(safePatch).length > 0) {
        await tldwClient.patchMediaMetadata(mediaId, {
          safe_metadata: safePatch,
          merge: true
        })
      }

      message.success(t('review:mediaPage.metadataSaved', 'Metadata updated'))
      setEditing(false)
      onRefreshMedia?.()
    } catch (err: any) {
      message.error(
        err?.message || t('review:mediaPage.metadataSaveError', 'Failed to update metadata')
      )
    } finally {
      setSaving(false)
    }
  }

  const handleGenerateEmbeddings = async (forceRegenerate: boolean) => {
    setEmbeddingTriggering(true)
    try {
      await tldwClient.generateMediaEmbeddings(mediaId, {
        force_regenerate: forceRegenerate
      })
      message.success(
        t('review:mediaPage.embeddingsQueued', 'Embedding generation started for this item.')
      )
      await loadStatusAndChats()
    } catch (err: any) {
      message.error(
        err?.message ||
          t('review:mediaPage.embeddingsFailed', 'Failed to generate embeddings.')
      )
    } finally {
      setEmbeddingTriggering(false)
    }
  }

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
            <Tag color="success" className="m-0 text-[10px]">
              {t('review:mediaPage.embeddingsIndexed', 'Indexed ({{count}})', {
                count: embeddingStatus.embedding_count ?? 1
              })}
            </Tag>
          ) : (
            <Tag color="default" className="m-0 text-[10px]">
              {t('review:mediaPage.embeddingsNotIndexed', 'Not indexed')}
            </Tag>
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
                {doi ? (
                  <a
                    href={`https://doi.org/${encodeURIComponent(doi)}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary hover:underline"
                  >
                    {doi}
                  </a>
                ) : (
                  '—'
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
