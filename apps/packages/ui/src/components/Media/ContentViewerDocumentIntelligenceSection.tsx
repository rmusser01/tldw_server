import React from 'react'
import { ChevronDown, ChevronUp, ExternalLink, Sparkles } from 'lucide-react'
import {
  ANNOTATION_COLOR_OPTIONS,
  DOCUMENT_INTELLIGENCE_TABS,
  type MediaAnnotationColor
} from './hooks/useContentViewerModals'

type DocumentIntelligenceTab =
  | 'outline'
  | 'insights'
  | 'references'
  | 'figures'
  | 'annotations'

type IntelligencePanelState = {
  loading: boolean
  error: string | null
  data: any[]
  loaded?: boolean
}

type DocumentIntelligenceModals = {
  intelligenceSectionCollapsed: boolean
  activeIntelligenceTab: DocumentIntelligenceTab
  setActiveIntelligenceTab: (tab: DocumentIntelligenceTab) => void
  activeDocumentIntelligencePanel: IntelligencePanelState | null | undefined
  fetchDocumentIntelligence: () => Promise<void>
  generateDocumentInsights?: () => Promise<void>
  enrichDocumentReferences?: () => Promise<void>
  referencesEnriched?: boolean
  annotationSelectionText: string
  annotationManualText: string
  setAnnotationManualText: (value: string) => void
  annotationDraftNote: string
  setAnnotationDraftNote: (value: string) => void
  annotationDraftColor: MediaAnnotationColor
  setAnnotationDraftColor: React.Dispatch<React.SetStateAction<MediaAnnotationColor>>
  handleCreateAnnotation: () => Promise<void>
  annotationCreating: boolean
  handleSyncAnnotations: () => Promise<void>
  annotationSyncing: boolean
  clearAnnotationDraft: () => void
  annotationUpdatingId: string | null
  editingAnnotationId?: string | null
  editingAnnotationNote?: string
  setEditingAnnotationNote?: (value: string) => void
  editingAnnotationColor?: MediaAnnotationColor
  setEditingAnnotationColor?: React.Dispatch<React.SetStateAction<MediaAnnotationColor>>
  startEditAnnotation?: (entry: any) => void
  cancelEditAnnotation?: () => void
  confirmDeleteAnnotationId?: string | null
  setConfirmDeleteAnnotationId?: (id: string | null) => void
  handleUpdateAnnotationNote: (
    entry: any,
    overrides?: { note?: string; color?: MediaAnnotationColor }
  ) => Promise<void>
  annotationDeletingId: string | null
  handleDeleteAnnotation: (annotationId: string) => Promise<void>
}

interface ContentViewerDocumentIntelligenceSectionProps {
  modals: DocumentIntelligenceModals
  onToggleCollapsed: () => void
  embedded?: boolean
  t: (key: string, opts?: Record<string, any>) => string
}

const resolveReferenceHref = (entry: any): string | null => {
  const rawUrl = typeof entry?.url === 'string' ? entry.url.trim() : ''
  if (rawUrl) {
    try {
      const parsed = new URL(rawUrl)
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.toString()
      }
    } catch {
      // ignore invalid url
    }
  }
  const rawDoi = typeof entry?.doi === 'string' ? entry.doi.trim() : ''
  if (rawDoi) {
    const cleaned = rawDoi.replace(/^https?:\/\/(dx\.)?doi\.org\//i, '').replace(/^doi:/i, '').trim()
    if (cleaned) {
      const segments = cleaned.split('/').filter((segment) => segment.length > 0)
      if (segments.length > 0 && !segments.some((segment) => segment === '.' || segment === '..')) {
        return `https://doi.org/${segments.map((segment) => encodeURIComponent(segment)).join('/')}`
      }
    }
  }
  return null
}

export function ContentViewerDocumentIntelligenceSection({
  modals,
  onToggleCollapsed,
  embedded = false,
  t
}: ContentViewerDocumentIntelligenceSectionProps) {
  const renderDocumentIntelligencePanel = () => {
    if (!modals.activeDocumentIntelligencePanel) {
      return null
    }

    if (modals.activeDocumentIntelligencePanel.loading) {
      return (
        <div
          className="text-xs text-text-muted"
          role="status"
          data-testid="media-intelligence-loading"
        >
          {t('review:mediaPage.intelligenceLoading', {
            defaultValue: 'Loading intelligence data...'
          })}
        </div>
      )
    }

    if (modals.activeDocumentIntelligencePanel.error) {
      return (
        <div className="space-y-2" role="alert" data-testid="media-intelligence-error">
          <p className="text-xs text-danger">{modals.activeDocumentIntelligencePanel.error}</p>
          <button
            type="button"
            onClick={() => {
              void modals.fetchDocumentIntelligence()
            }}
            className="min-h-[36px] rounded border border-border bg-surface2 px-2.5 py-1 text-xs text-text hover:bg-surface"
            data-testid="media-intelligence-retry"
          >
            {t('common:retry', { defaultValue: 'Retry' })}
          </button>
        </div>
      )
    }

    if (modals.activeIntelligenceTab === 'insights') {
      const hasInsights =
        Array.isArray(modals.activeDocumentIntelligencePanel.data) &&
        modals.activeDocumentIntelligencePanel.data.length > 0
      const hasRunInsights = Boolean(modals.activeDocumentIntelligencePanel.loaded)

      if (!hasRunInsights && !hasInsights) {
        return (
          <div className="space-y-2" data-testid="media-intelligence-insights-prompt">
            <p className="text-xs text-text-muted">
              {t('review:mediaPage.insightsOnDemandHint', {
                defaultValue:
                  'Generate structured AI insights for this document on demand.'
              })}
            </p>
            <button
              type="button"
              onClick={() => {
                void (modals.generateDocumentInsights
                  ? modals.generateDocumentInsights()
                  : modals.fetchDocumentIntelligence())
              }}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primaryStrong"
              data-testid="media-intelligence-generate-insights"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {t('review:mediaPage.generateInsights', {
                defaultValue: 'Generate insights'
              })}
            </button>
          </div>
        )
      }

      if (!hasInsights) {
        return (
          <div className="space-y-2">
            <div
              className="text-xs text-text-muted"
              data-testid="media-intelligence-empty"
            >
              {t('review:mediaPage.intelligenceEmpty.insights', {
                defaultValue: 'No insights available for this item.'
              })}
            </div>
            <button
              type="button"
              onClick={() => {
                void (modals.generateDocumentInsights
                  ? modals.generateDocumentInsights()
                  : modals.fetchDocumentIntelligence())
              }}
              className="inline-flex min-h-[32px] items-center gap-1 rounded border border-border bg-surface2 px-2.5 py-1 text-xs text-text hover:bg-surface"
              data-testid="media-intelligence-generate-insights"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {t('review:mediaPage.regenerateInsights', {
                defaultValue: 'Regenerate insights'
              })}
            </button>
          </div>
        )
      }

      return (
        <div className="space-y-2">
          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => {
                void (modals.generateDocumentInsights
                  ? modals.generateDocumentInsights()
                  : modals.fetchDocumentIntelligence())
              }}
              className="inline-flex min-h-[30px] items-center gap-1 rounded border border-border bg-surface2 px-2 py-1 text-[11px] text-text hover:bg-surface"
              data-testid="media-intelligence-generate-insights"
            >
              <Sparkles className="h-3 w-3" />
              {t('review:mediaPage.regenerateInsights', {
                defaultValue: 'Regenerate'
              })}
            </button>
          </div>
          <ul className="space-y-2 text-xs" data-testid="media-intelligence-insights-list">
            {modals.activeDocumentIntelligencePanel.data.map((entry: any, index: number) => (
              <li
                key={`${entry?.category || 'insight'}-${index}`}
                className="rounded bg-surface2 px-2 py-1.5"
                data-testid="media-intelligence-insight-item"
              >
                <p className="font-medium text-text">{entry?.title || `Insight ${index + 1}`}</p>
                <p className="mt-1 whitespace-pre-wrap text-text-muted">
                  {entry?.content || ''}
                </p>
              </li>
            ))}
          </ul>
        </div>
      )
    }

    if (
      modals.activeIntelligenceTab !== 'annotations' &&
      (!Array.isArray(modals.activeDocumentIntelligencePanel.data) ||
        modals.activeDocumentIntelligencePanel.data.length === 0)
    ) {
      return (
        <div
          className="text-xs text-text-muted"
          data-testid="media-intelligence-empty"
        >
          {t(`review:mediaPage.intelligenceEmpty.${modals.activeIntelligenceTab}`, {
            defaultValue: `No ${modals.activeIntelligenceTab} available for this item.`
          })}
        </div>
      )
    }

    if (modals.activeIntelligenceTab === 'outline') {
      return (
        <ul className="space-y-1 text-xs" data-testid="media-intelligence-outline-list">
          {modals.activeDocumentIntelligencePanel.data.map((entry: any, index: number) => (
            <li
              key={`${entry?.title || 'entry'}-${entry?.page || index}-${index}`}
              className="flex items-start justify-between gap-2 rounded bg-surface2 px-2 py-1 text-text"
              data-testid="media-intelligence-outline-item"
            >
              <span className="truncate">{entry?.title || `Section ${index + 1}`}</span>
              <span className="shrink-0 tabular-nums text-text-muted">
                {entry?.page ?? '\u2014'}
              </span>
            </li>
          ))}
        </ul>
      )
    }

    if (modals.activeIntelligenceTab === 'references') {
      return (
        <div className="space-y-2">
          {modals.enrichDocumentReferences && !modals.referencesEnriched ? (
            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => {
                  void modals.enrichDocumentReferences?.()
                }}
                className="rounded border border-border bg-surface2 px-2 py-1 text-[11px] text-text hover:bg-surface"
                data-testid="media-intelligence-enrich-references"
              >
                {t('review:mediaPage.enrichReferences', {
                  defaultValue: 'Enrich citations'
                })}
              </button>
            </div>
          ) : null}
          <ul className="space-y-1 text-xs" data-testid="media-intelligence-references-list">
            {modals.activeDocumentIntelligencePanel.data.map((entry: any, index: number) => {
              const label =
                entry?.title ||
                entry?.raw_text ||
                t('review:mediaPage.referenceLabel', {
                  defaultValue: `Reference ${index + 1}`
                })
              const href = resolveReferenceHref(entry)
              return (
                <li
                  key={`${entry?.doi || entry?.url || 'reference'}-${index}`}
                  className="flex items-start justify-between gap-2 rounded bg-surface2 px-2 py-1 text-text"
                  data-testid="media-intelligence-reference-item"
                >
                  <span className="min-w-0 break-words">{label}</span>
                  {href ? (
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex shrink-0 items-center gap-0.5 text-[11px] text-primary hover:underline"
                      aria-label={t('review:mediaPage.openReference', {
                        defaultValue: 'Open reference link'
                      })}
                    >
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  ) : null}
                </li>
              )
            })}
          </ul>
        </div>
      )
    }

    if (modals.activeIntelligenceTab === 'figures') {
      return (
        <ul className="space-y-2 text-xs" data-testid="media-intelligence-figures-list">
          {modals.activeDocumentIntelligencePanel.data.map((entry: any, index: number) => (
            <li
              key={`${entry?.id || 'figure'}-${index}`}
              className="rounded border border-border bg-surface2 p-2 text-text"
              data-testid="media-intelligence-figure-item"
            >
              {entry?.data_url ? (
                <div className="mb-1.5 flex max-h-40 items-center justify-center overflow-hidden rounded bg-surface p-1">
                  <img
                    src={entry.data_url}
                    alt={entry?.caption || `Figure ${index + 1}`}
                    loading="lazy"
                    className="max-h-36 w-auto max-w-full object-contain"
                  />
                </div>
              ) : null}
              <p className="text-xs text-text">
                {entry?.caption || `Figure ${index + 1}`} (p.{entry?.page ?? '\u2014'})
              </p>
            </li>
          ))}
        </ul>
      )
    }

    const annotationEntries = Array.isArray(modals.activeDocumentIntelligencePanel.data)
      ? modals.activeDocumentIntelligencePanel.data
      : []

    return (
      <div className="space-y-2 text-xs" data-testid="media-intelligence-annotations-panel">
        <div className="space-y-2 rounded border border-border bg-surface2 p-2">
          <p className="text-[11px] text-text-muted">
            {modals.annotationSelectionText
              ? t('review:mediaPage.annotationSelectionCaptured', {
                  defaultValue: 'Selection captured. Add details and save.'
                })
              : t('review:mediaPage.annotationManualHint', {
                  defaultValue: 'Create an annotation from selected text or enter text manually.'
                })}
          </p>
          {modals.annotationSelectionText ? (
            <p
              className="max-h-20 overflow-y-auto rounded border border-border bg-surface px-2 py-1 text-text"
              data-testid="media-annotation-selection-preview"
            >
              {modals.annotationSelectionText}
            </p>
          ) : null}
          <label className="sr-only" htmlFor="media-annotation-manual-text">
            {t('review:mediaPage.annotationTextPlaceholder', {
              defaultValue: 'Annotation text'
            })}
          </label>
          <textarea
            id="media-annotation-manual-text"
            value={modals.annotationManualText}
            onChange={(event) => modals.setAnnotationManualText(event.target.value)}
            placeholder={t('review:mediaPage.annotationTextPlaceholder', {
              defaultValue: 'Annotation text'
            })}
            className="min-h-[56px] w-full rounded border border-border bg-surface px-2 py-1 text-xs text-text"
            data-testid="media-annotation-manual-text"
          />
          <label className="sr-only" htmlFor="media-annotation-note-input">
            {t('review:mediaPage.annotationNotePlaceholder', {
              defaultValue: 'Optional note'
            })}
          </label>
          <input
            id="media-annotation-note-input"
            value={modals.annotationDraftNote}
            onChange={(event) => modals.setAnnotationDraftNote(event.target.value)}
            placeholder={t('review:mediaPage.annotationNotePlaceholder', {
              defaultValue: 'Optional note'
            })}
            className="h-8 w-full rounded border border-border bg-surface px-2 text-xs text-text"
            data-testid="media-annotation-note-input"
          />
          <div className="flex flex-wrap items-center gap-2">
            <label className="sr-only" htmlFor="media-annotation-color">
              {t('review:mediaPage.annotationColorLabel', {
                defaultValue: 'Highlight color'
              })}
            </label>
            <select
              id="media-annotation-color"
              value={modals.annotationDraftColor}
              onChange={(event) =>
                modals.setAnnotationDraftColor(
                  event.target.value as MediaAnnotationColor
                )
              }
              className="h-8 rounded border border-border bg-surface px-2 text-xs text-text"
              data-testid="media-annotation-color"
            >
              {ANNOTATION_COLOR_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => {
                void modals.handleCreateAnnotation()
              }}
              disabled={modals.annotationCreating}
              className="inline-flex h-8 items-center rounded border border-border px-2 text-xs text-text hover:bg-surface disabled:cursor-not-allowed disabled:opacity-60"
              data-testid="media-annotation-create"
            >
              {modals.annotationCreating
                ? t('review:mediaPage.annotationSaving', {
                    defaultValue: 'Saving...'
                  })
                : t('review:mediaPage.annotationSave', {
                    defaultValue: 'Save annotation'
                  })}
            </button>
            <button
              type="button"
              onClick={() => {
                void modals.handleSyncAnnotations()
              }}
              disabled={modals.annotationSyncing || annotationEntries.length === 0}
              className="inline-flex h-8 items-center rounded border border-border px-2 text-xs text-text hover:bg-surface disabled:cursor-not-allowed disabled:opacity-60"
              data-testid="media-annotation-sync"
            >
              {modals.annotationSyncing
                ? t('review:mediaPage.annotationSyncing', {
                    defaultValue: 'Syncing...'
                  })
                : t('review:mediaPage.annotationSync', {
                    defaultValue: 'Sync now'
                  })}
            </button>
            <button
              type="button"
              onClick={modals.clearAnnotationDraft}
              className="inline-flex h-8 items-center rounded border border-border px-2 text-xs text-text hover:bg-surface"
              data-testid="media-annotation-clear-draft"
            >
              {t('common:clear', { defaultValue: 'Clear' })}
            </button>
          </div>
        </div>

        {annotationEntries.length > 0 ? (
          <ul className="space-y-1.5 text-xs" data-testid="media-intelligence-annotations-list">
            {annotationEntries.map((entry: any, index: number) => {
              const isEditing = modals.editingAnnotationId === entry.id
              const isConfirmingDelete = modals.confirmDeleteAnnotationId === entry.id
              return (
                <li
                  key={`${entry?.id || 'annotation'}-${index}`}
                  className="rounded bg-surface2 px-2 py-1.5 text-text"
                  data-testid="media-intelligence-annotation-item"
                >
                  <p>{entry?.text || entry?.note || `Annotation ${index + 1}`}</p>
                  {isEditing ? (
                    <div className="mt-2 space-y-1.5 rounded border border-border bg-surface p-2">
                      <label className="sr-only" htmlFor={`annotation-edit-note-${entry.id}`}>
                        {t('review:mediaPage.annotationEditPrompt', {
                          defaultValue: 'Update annotation note'
                        })}
                      </label>
                      <input
                        id={`annotation-edit-note-${entry.id}`}
                        type="text"
                        value={modals.editingAnnotationNote ?? ''}
                        onChange={(event) =>
                          modals.setEditingAnnotationNote?.(event.target.value)
                        }
                        placeholder={t('review:mediaPage.annotationEditPrompt', {
                          defaultValue: 'Update annotation note'
                        })}
                        className="h-8 w-full rounded border border-border bg-surface2 px-2 text-xs text-text"
                        data-testid={`media-annotation-edit-input-${entry.id}`}
                      />
                      <div className="flex flex-wrap items-center gap-1.5">
                        <label className="sr-only" htmlFor={`annotation-edit-color-${entry.id}`}>
                          {t('review:mediaPage.annotationColorLabel', {
                            defaultValue: 'Highlight color'
                          })}
                        </label>
                        <select
                          id={`annotation-edit-color-${entry.id}`}
                          value={modals.editingAnnotationColor ?? entry.color ?? 'yellow'}
                          onChange={(event) =>
                            modals.setEditingAnnotationColor?.(
                              event.target.value as MediaAnnotationColor
                            )
                          }
                          className="h-7 rounded border border-border bg-surface2 px-1.5 text-[11px] text-text"
                          data-testid={`media-annotation-edit-color-${entry.id}`}
                        >
                          {ANNOTATION_COLOR_OPTIONS.map((option) => (
                            <option key={option.value} value={option.value}>
                              {option.label}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          onClick={() => {
                            void modals.handleUpdateAnnotationNote(entry)
                          }}
                          disabled={modals.annotationUpdatingId === entry.id}
                          className="rounded bg-primary px-2 py-1 text-[11px] font-medium text-primary-foreground hover:bg-primaryStrong disabled:opacity-60"
                          data-testid={`media-annotation-edit-save-${entry.id}`}
                        >
                          {modals.annotationUpdatingId === entry.id
                            ? t('review:mediaPage.annotationUpdating', {
                                defaultValue: 'Updating...'
                              })
                            : t('common:save', { defaultValue: 'Save' })}
                        </button>
                        <button
                          type="button"
                          onClick={() => modals.cancelEditAnnotation?.()}
                          className="rounded border border-border px-2 py-1 text-[11px] text-text hover:bg-surface2"
                          data-testid={`media-annotation-edit-cancel-${entry.id}`}
                        >
                          {t('common:cancel', { defaultValue: 'Cancel' })}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <>
                      {entry?.note ? (
                        <p className="mt-1 text-[11px] text-text-muted">{entry.note}</p>
                      ) : null}
                      <div className="mt-1 flex flex-wrap items-center gap-2">
                        <span className="rounded bg-surface px-1.5 py-0.5 text-[10px] uppercase text-text-muted">
                          {entry.color || 'yellow'}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            if (modals.startEditAnnotation) {
                              modals.startEditAnnotation(entry)
                            } else {
                              void modals.handleUpdateAnnotationNote(entry)
                            }
                          }}
                          disabled={modals.annotationUpdatingId === entry.id}
                          className="rounded border border-border px-2 py-0.5 text-[11px] text-text hover:bg-surface disabled:cursor-not-allowed disabled:opacity-60"
                          data-testid={`media-annotation-edit-${entry.id}`}
                        >
                          {modals.annotationUpdatingId === entry.id
                            ? t('review:mediaPage.annotationUpdating', {
                                defaultValue: 'Updating...'
                              })
                            : t('common:edit', { defaultValue: 'Edit' })}
                        </button>
                        {isConfirmingDelete ? (
                          <span className="inline-flex items-center gap-1" role="alert">
                            <button
                              type="button"
                              onClick={() => {
                                void modals.handleDeleteAnnotation(entry.id)
                              }}
                              disabled={modals.annotationDeletingId === entry.id}
                              className="rounded bg-danger px-2 py-0.5 text-[11px] font-medium text-white hover:opacity-90 disabled:opacity-60"
                              data-testid={`media-annotation-delete-confirm-${entry.id}`}
                            >
                              {modals.annotationDeletingId === entry.id
                                ? t('review:mediaPage.annotationDeleting', {
                                    defaultValue: 'Deleting...'
                                  })
                                : t('common:confirmDelete', { defaultValue: 'Confirm delete' })}
                            </button>
                            <button
                              type="button"
                              onClick={() => modals.setConfirmDeleteAnnotationId?.(null)}
                              className="rounded border border-border px-2 py-0.5 text-[11px] text-text hover:bg-surface"
                              data-testid={`media-annotation-delete-cancel-${entry.id}`}
                            >
                              {t('common:cancel', { defaultValue: 'Cancel' })}
                            </button>
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => {
                              if (modals.setConfirmDeleteAnnotationId) {
                                modals.setConfirmDeleteAnnotationId(entry.id)
                              } else {
                                void modals.handleDeleteAnnotation(entry.id)
                              }
                            }}
                            disabled={modals.annotationDeletingId === entry.id}
                            className="rounded border border-danger/50 px-2 py-0.5 text-[11px] text-danger hover:bg-danger/10 disabled:cursor-not-allowed disabled:opacity-60"
                            data-testid={`media-annotation-delete-${entry.id}`}
                          >
                            {modals.annotationDeletingId === entry.id
                              ? t('review:mediaPage.annotationDeleting', {
                                  defaultValue: 'Deleting...'
                                })
                              : t('common:delete', { defaultValue: 'Delete' })}
                          </button>
                        )}
                      </div>
                    </>
                  )}
                </li>
              )
            })}
          </ul>
        ) : null}
      </div>
    )
  }

  const panelBody = (
    <div
      className={embedded ? 'space-y-2' : 'space-y-2 p-3 bg-surface'}
      data-testid="media-intelligence-panel"
    >
      <div
        className="flex flex-wrap gap-1"
        role="tablist"
        aria-label={t('review:mediaPage.documentIntelligence', {
          defaultValue: 'Document Intelligence'
        })}
      >
        {DOCUMENT_INTELLIGENCE_TABS.map((tab) => {
          const isActive = tab.key === modals.activeIntelligenceTab
          return (
            <button
              key={tab.key}
              type="button"
              role="tab"
              aria-selected={isActive}
              aria-controls={`media-intelligence-tabpanel-${tab.key}`}
              id={`media-intelligence-tab-${tab.key}`}
              onClick={() => modals.setActiveIntelligenceTab(tab.key)}
              className={`min-h-[32px] rounded border px-2 py-1 text-xs transition-colors ${
                isActive
                  ? 'border-primary bg-primary text-primary-foreground font-medium'
                  : 'border-border bg-surface2 text-text hover:bg-surface'
              }`}
              data-testid={`media-intelligence-tab-${tab.key}`}
            >
              {t(`review:mediaPage.documentIntelligenceTab.${tab.key}`, {
                defaultValue: tab.label
              })}
            </button>
          )
        })}
      </div>
      <div
        role="tabpanel"
        id={`media-intelligence-tabpanel-${modals.activeIntelligenceTab}`}
        aria-labelledby={`media-intelligence-tab-${modals.activeIntelligenceTab}`}
        data-testid="media-intelligence-content"
      >
        {renderDocumentIntelligencePanel()}
      </div>
    </div>
  )

  if (embedded) {
    return (
      <div data-testid="media-intelligence-section">
        {panelBody}
      </div>
    )
  }

  return (
    <div
      className="bg-surface border border-border rounded-lg mb-2 overflow-hidden"
      data-testid="media-intelligence-section"
    >
      <button
        type="button"
        onClick={onToggleCollapsed}
        aria-expanded={!modals.intelligenceSectionCollapsed}
        aria-controls="media-intelligence-panel"
        className="w-full flex items-center justify-between px-3 py-2 bg-surface2 hover:bg-surface transition-colors"
        title={t('review:mediaPage.documentIntelligence', {
          defaultValue: 'Document Intelligence'
        })}
        data-testid="media-intelligence-toggle"
      >
        <span className="text-sm font-medium text-text">
          {t('review:mediaPage.documentIntelligence', {
            defaultValue: 'Document Intelligence'
          })}
        </span>
        {modals.intelligenceSectionCollapsed ? (
          <ChevronDown className="w-4 h-4 text-text-subtle" />
        ) : (
          <ChevronUp className="w-4 h-4 text-text-subtle" />
        )}
      </button>
      {!modals.intelligenceSectionCollapsed ? panelBody : null}
    </div>
  )
}
