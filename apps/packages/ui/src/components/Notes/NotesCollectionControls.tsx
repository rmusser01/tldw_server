import React from 'react'
import { Button, Input, Select, Spin, Typography } from 'antd'
import { useTranslation } from 'react-i18next'
import type { MoodboardSummary } from './notes-manager-types'

export interface NotesCollectionControlsProps {
  moodboards: MoodboardSummary[]
  selectedMoodboardId: number | null
  selectedMoodboard: MoodboardSummary | null
  isMoodboardsFetching: boolean
  moodboardListError: string | null
  retryMoodboards: () => void
  /** The note open in the editor, or null when nothing saved is open. */
  openNoteId: string | number | null
  /** True when the open note already shows in this collection. */
  openNoteInCollection: boolean
  /** Available tag options for Smart Rules editor (ADR-142 Decision #1). */
  availableKeywords?: string[]
  setSelectedMoodboardId: (id: number | null) => void
  setPage: React.Dispatch<React.SetStateAction<number>>
  createMoodboard: () => Promise<void>
  renameMoodboard: () => Promise<void>
  deleteMoodboard: () => Promise<void>
  addNoteToMoodboard: (noteId: string | number) => Promise<void>
  removeNoteFromMoodboard?: (noteId: string | number) => Promise<void>
  updateMoodboardRules?: (updates: {
    description?: string | null
    smartRule?: Record<string, unknown> | null
  }) => Promise<boolean>
}

/**
 * Collection picker, manual add/remove, and Smart Rule editor shown at the top
 * of the Collection view (NL-13, ADR-040, ADR-142).
 */
const NotesCollectionControls: React.FC<NotesCollectionControlsProps> = ({
  moodboards,
  selectedMoodboardId,
  selectedMoodboard,
  isMoodboardsFetching,
  moodboardListError,
  retryMoodboards,
  openNoteId,
  openNoteInCollection,
  availableKeywords = [],
  setSelectedMoodboardId,
  setPage,
  createMoodboard,
  renameMoodboard,
  deleteMoodboard,
  addNoteToMoodboard,
  removeNoteFromMoodboard,
  updateMoodboardRules
}) => {
  const { t } = useTranslation(['option', 'common'])
  const addReasonId = React.useId()
  const showPicker = moodboards.length > 0 || (!isMoodboardsFetching && !moodboardListError)
  const [rulesOpen, setRulesOpen] = React.useState(false)
  const [savingRules, setSavingRules] = React.useState(false)
  const existingRule = (selectedMoodboard?.smart_rule ?? null) as {
    query?: string
    keyword_tokens?: string[]
  } | null
  const [ruleDescription, setRuleDescription] = React.useState('')
  const [ruleQuery, setRuleQuery] = React.useState('')
  const [ruleKeywords, setRuleKeywords] = React.useState<string[]>([])

  React.useEffect(() => {
    setRuleDescription(String(selectedMoodboard?.description || ''))
    setRuleQuery(String(existingRule?.query || ''))
    setRuleKeywords(
      Array.isArray(existingRule?.keyword_tokens)
        ? existingRule.keyword_tokens.map((tag) => String(tag)).filter(Boolean)
        : []
    )
    setRulesOpen(false)
  }, [selectedMoodboard?.id, selectedMoodboard?.version])

  const addDisabledReason =
    openNoteId == null
      ? t('option:notesSearch.moodboardAddOpenNoteNeedsNote', {
          defaultValue: 'Open a note first'
        })
      : openNoteInCollection
        ? t('option:notesSearch.moodboardAddOpenNoteAlreadyIn', {
            defaultValue: 'The open note is already in this collection'
          })
        : null

  const handleSaveRules = async () => {
    if (!updateMoodboardRules) return
    setSavingRules(true)
    try {
      const trimmedQuery = ruleQuery.trim()
      const cleanTags = ruleKeywords.map((tag) => tag.trim()).filter(Boolean)
      const smartRule =
        trimmedQuery || cleanTags.length > 0
          ? {
              ...(trimmedQuery ? { query: trimmedQuery } : {}),
              ...(cleanTags.length > 0 ? { keyword_tokens: cleanTags } : {})
            }
          : null
      const saved = await updateMoodboardRules({
        description: ruleDescription.trim() || null,
        smartRule
      })
      if (saved) setRulesOpen(false)
    } finally {
      setSavingRules(false)
    }
  }

  return (
    <div
      className="mb-3 space-y-2 rounded border border-border bg-surface2 p-2"
      data-testid="notes-moodboard-controls"
    >
      <div className="flex items-center justify-between">
        <Typography.Text className="text-[11px] uppercase tracking-[0.04em] font-semibold text-text-muted">
          {t('option:notesSearch.moodboardLabel', {
            defaultValue: 'Collection'
          })}
        </Typography.Text>
        {isMoodboardsFetching && <Spin size="small" />}
      </div>
      {moodboardListError && (
        <div className="rounded-md border border-error/30 bg-error/5 p-2 text-sm text-text" role="alert" data-testid="notes-collection-list-error">
          <p>{moodboardListError}</p>
          <Button
            size="small"
            className="mt-2"
            loading={isMoodboardsFetching}
            aria-label={t('option:notesSearch.retryCollections', { defaultValue: 'Retry loading collections' })}
            onClick={retryMoodboards}
          >
            {t('common:retry', { defaultValue: 'Retry' })}
          </Button>
        </div>
      )}
      {showPicker && (
        <Select
          className="w-full"
          size="small"
          aria-label={t('option:notesSearch.moodboardSelectAriaLabel', {
            defaultValue: 'Collection'
          })}
          value={selectedMoodboardId == null ? undefined : selectedMoodboardId}
          onChange={(value) => {
            if (value == null) {
              setSelectedMoodboardId(null)
              setPage(1)
              return
            }
            const parsed = Number(value)
            if (!Number.isFinite(parsed)) return
            setSelectedMoodboardId(Math.floor(parsed))
            setPage(1)
          }}
          placeholder={t('option:notesSearch.moodboardEmptyOption', {
            defaultValue: 'No collections yet'
          })}
          options={moodboards.map((board) => ({
            value: board.id,
            label: board.name
          }))}
          data-testid="notes-moodboard-select"
        />
      )}
      <div className="grid grid-cols-3 gap-2">
        <Button
          size="small"
          onClick={() => {
            void createMoodboard()
          }}
          aria-label={t('option:notesSearch.moodboardCreateAction', {
            defaultValue: 'New collection'
          })}
          data-testid="notes-moodboard-create"
        >
          {t('option:notesSearch.moodboardCreate', {
            defaultValue: 'New'
          })}
        </Button>
        <Button
          size="small"
          onClick={() => {
            void renameMoodboard()
          }}
          disabled={selectedMoodboard == null}
          data-testid="notes-moodboard-rename"
        >
          {t('option:notesSearch.moodboardRename', {
            defaultValue: 'Rename'
          })}
        </Button>
        <Button
          size="small"
          danger
          onClick={() => {
            void deleteMoodboard()
          }}
          disabled={selectedMoodboard == null}
          data-testid="notes-moodboard-delete"
        >
          {t('option:notesSearch.moodboardDelete', {
            defaultValue: 'Delete'
          })}
        </Button>
      </div>
      {selectedMoodboard != null && (
        <div className="space-y-2">
          <div className="flex flex-wrap gap-2">
            <Button
              size="small"
              className="flex-1"
              onClick={() => {
                if (openNoteId == null) return
                void addNoteToMoodboard(openNoteId)
              }}
              disabled={addDisabledReason != null}
              aria-describedby={addDisabledReason != null ? addReasonId : undefined}
              data-testid="notes-moodboard-add-open-note"
            >
              {t('option:notesSearch.moodboardAddOpenNote', {
                defaultValue: 'Add open note'
              })}
            </Button>
            {openNoteId != null && openNoteInCollection && removeNoteFromMoodboard ? (
              <Button
                size="small"
                onClick={() => {
                  void removeNoteFromMoodboard(openNoteId)
                }}
                data-testid="notes-moodboard-remove-open-note"
              >
                {t('option:notesSearch.moodboardRemoveOpenNote', {
                  defaultValue: 'Remove open note'
                })}
              </Button>
            ) : null}
          </div>
          {addDisabledReason != null && (
            <Typography.Text
              id={addReasonId}
              type="secondary"
              className="block text-[11px] text-text-muted"
              data-testid="notes-moodboard-add-open-note-reason"
            >
              {addDisabledReason}
            </Typography.Text>
          )}
          {updateMoodboardRules ? (
            <div>
              <Button
                size="small"
                type="link"
                className="!h-auto !px-0 text-xs"
                aria-expanded={rulesOpen}
                onClick={() => setRulesOpen((open) => !open)}
                data-testid="notes-moodboard-smart-rules-toggle"
              >
                {rulesOpen
                  ? t('option:notesSearch.moodboardHideSmartRules', {
                      defaultValue: 'Hide automatic matching'
                    })
                  : t('option:notesSearch.moodboardEditSmartRules', {
                      defaultValue: 'Match notes automatically'
                    })}
              </Button>
              {rulesOpen ? (
                <div
                  className="mt-2 space-y-2 rounded border border-border bg-surface p-2"
                  data-testid="notes-moodboard-smart-rules-form"
                >
                  <Input
                    size="small"
                    value={ruleDescription}
                    onChange={(event) => setRuleDescription(event.target.value)}
                    placeholder={t('option:notesSearch.moodboardDescriptionPlaceholder', {
                      defaultValue: 'Description (optional)'
                    })}
                    aria-label={t('option:notesSearch.moodboardDescriptionLabel', {
                      defaultValue: 'Collection description'
                    })}
                  />
                  <Input
                    size="small"
                    value={ruleQuery}
                    onChange={(event) => setRuleQuery(event.target.value)}
                    placeholder={t('option:notesSearch.moodboardRuleQueryPlaceholder', {
                      defaultValue: 'Auto-match text query'
                    })}
                    aria-label={t('option:notesSearch.moodboardRuleQueryLabel', {
                      defaultValue: 'Match notes containing'
                    })}
                  />
                  <Select
                    mode="tags"
                    size="small"
                    className="w-full"
                    value={ruleKeywords}
                    onChange={(values) => setRuleKeywords(values as string[])}
                    placeholder={t('option:notesSearch.moodboardRuleTagsPlaceholder', {
                      defaultValue: 'Auto-match tags'
                    })}
                    aria-label={t('option:notesSearch.moodboardRuleTagsLabel', {
                      defaultValue: 'Match notes tagged'
                    })}
                    options={availableKeywords.map((tag) => ({ label: tag, value: tag }))}
                  />
                  <div className="flex items-center gap-2">
                    <Button
                      size="small"
                      type="primary"
                      loading={savingRules}
                      onClick={() => {
                        void handleSaveRules()
                      }}
                      data-testid="notes-moodboard-smart-rules-save"
                    >
                      {t('common:save', { defaultValue: 'Save' })}
                    </Button>
                    <Button
                      size="small"
                      onClick={() => setRulesOpen(false)}
                      disabled={savingRules}
                    >
                      {t('common:cancel', { defaultValue: 'Cancel' })}
                    </Button>
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      )}
      {selectedMoodboard?.description ? (
        <Typography.Text type="secondary" className="block text-[11px] text-text-muted">
          {String(selectedMoodboard.description)}
        </Typography.Text>
      ) : null}
    </div>
  )
}

export default NotesCollectionControls
