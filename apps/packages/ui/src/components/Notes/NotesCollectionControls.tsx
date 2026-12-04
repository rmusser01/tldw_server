import React from 'react'
import { Button, Select, Spin, Typography } from 'antd'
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
  setSelectedMoodboardId: (id: number | null) => void
  setPage: React.Dispatch<React.SetStateAction<number>>
  createMoodboard: () => Promise<void>
  renameMoodboard: () => Promise<void>
  deleteMoodboard: () => Promise<void>
  addNoteToMoodboard: (noteId: string | number) => Promise<void>
}

/**
 * Collection picker and actions shown at the top of the Collection view
 * (NL-13). They used to sit in the collapsed Organize section, so the
 * Collection view said "Create or select a collection" with no way to do
 * either. "Add open note" is the only way to put a note in a collection
 * from the Notes page.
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
  setSelectedMoodboardId,
  setPage,
  createMoodboard,
  renameMoodboard,
  deleteMoodboard,
  addNoteToMoodboard
}) => {
  const { t } = useTranslation(['option', 'common'])
  const addReasonId = React.useId()
  const showPicker = moodboards.length > 0 || (!isMoodboardsFetching && !moodboardListError)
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

  return (
    <div
      className="mb-3 space-y-2 rounded border border-border bg-surface2 p-2"
      data-testid="notes-moodboard-controls"
    >
      <div className="flex items-center justify-between">
        <Typography.Text className="text-[11px] uppercase tracking-[0.08em] text-text-muted">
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
        <div>
          <Button
            size="small"
            block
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
          {/* Shown, not hover-only, so everyone learns why it is disabled. */}
          {addDisabledReason != null && (
            <Typography.Text
              id={addReasonId}
              type="secondary"
              className="mt-1 block text-[11px] text-text-muted"
              data-testid="notes-moodboard-add-open-note-reason"
            >
              {addDisabledReason}
            </Typography.Text>
          )}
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
