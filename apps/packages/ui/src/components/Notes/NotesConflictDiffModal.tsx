import React from 'react'
import { Button, Modal, Spin } from 'antd'
import { useTranslation } from 'react-i18next'
import { fetchNoteDetailSummary, type NoteDetailSummary } from '@/services/notes-workspace'
import { formatServerRequestErrorToast } from '@/utils/server-error-message'
import { computeDiffSync } from '@/components/Media/line-diff'

export interface NotesConflictDiffModalProps {
  open: boolean
  noteId: string | number | null
  localTitle: string
  localContent: string
  busy?: boolean
  onClose: () => void
  onKeepMine: (comparedVersion: number) => void
  onTakeTheirs: () => void
  /** The Notes Dock reads the server copy under its own account scope. */
  loadServerNote?: (noteId: string | number) => Promise<NoteDetailSummary>
}

type DiffLine = {
  localNumber: number | null
  remoteNumber: number | null
  local: string | null
  remote: string | null
  kind: 'same' | 'changed' | 'local-only' | 'remote-only'
}

// Rows follow a real line diff, so one inserted line does not flag every line after it (R2-SAF-03).
// Each run of removed lines is paired with the added run beside it.
const buildSideBySideLines = (localText: string, remoteText: string): DiffLine[] => {
  const rows: DiffLine[] = []
  let localNumber = 0
  let remoteNumber = 0
  let removed: string[] = []
  let added: string[] = []
  const flush = () => {
    for (let i = 0; i < Math.max(removed.length, added.length); i += 1) {
      const local = i < removed.length ? removed[i] : null
      const remote = i < added.length ? added[i] : null
      rows.push({
        localNumber: local != null ? ++localNumber : null,
        remoteNumber: remote != null ? ++remoteNumber : null,
        local,
        remote,
        kind: local != null && remote != null ? 'changed' : local != null ? 'local-only' : 'remote-only'
      })
    }
    removed = []
    added = []
  }
  for (const line of computeDiffSync(localText, remoteText)) {
    if (line.type === 'del') removed.push(line.text)
    else if (line.type === 'add') added.push(line.text)
    else {
      flush()
      rows.push({ localNumber: ++localNumber, remoteNumber: ++remoteNumber, local: line.text, remote: line.text, kind: 'same' })
    }
  }
  flush()
  return rows
}

export const NotesConflictDiffModal: React.FC<NotesConflictDiffModalProps> = ({
  open,
  noteId,
  localTitle,
  localContent,
  busy = false,
  onClose,
  onKeepMine,
  onTakeTheirs,
  loadServerNote = fetchNoteDetailSummary,
}) => {
  const { t } = useTranslation(['option', 'common'])
  const loadServerNoteRef = React.useRef(loadServerNote)
  React.useEffect(() => {
    loadServerNoteRef.current = loadServerNote
  }, [loadServerNote])
  const [loading, setLoading] = React.useState(false)
  const [error, setError] = React.useState<{ cause: unknown } | null>(null)
  const [comparison, setRemoteNote] = React.useState<{
    noteId: string | number
    title: string
    content: string
    version?: number | null
    last_modified?: string | null
  } | null>(null)

  React.useEffect(() => {
    if (!open || noteId == null) return
    let active = true
    setLoading(true)
    setError(null)
    setRemoteNote(null)
    void Promise.resolve(loadServerNoteRef.current(noteId))
      .then((res) => {
        if (!active) return
        setRemoteNote({
          noteId,
          title: String(res?.title || ''),
          content: String(res?.content || ''),
          version: typeof res?.version === 'number' ? res.version : null,
          last_modified: res?.last_modified || null,
        })
      })
      .catch((cause: unknown) => {
        if (active) setError({ cause })
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [open, noteId])

  const remoteNote = open && comparison?.noteId === noteId ? comparison : null
  const version = remoteNote?.version
  const comparedVersion = typeof version === 'number' && Number.isSafeInteger(version) && version > 0 ? version : null
  const diffLines = React.useMemo(
    () => buildSideBySideLines(localContent, remoteNote?.content ?? ''),
    [localContent, remoteNote?.content]
  )
  const changedCount = React.useMemo(
    () => diffLines.filter((row) => row.kind !== 'same').length,
    [diffLines]
  )
  const titleDiffers = remoteNote != null && localTitle.trim() !== remoteNote.title.trim()

  return (
    <Modal
      open={open}
      onCancel={onClose}
      width={860}
      destroyOnHidden
      title={t('option:notesSearch.conflictDiffTitle', {
        defaultValue: 'Compare conflicting versions',
      })}
      footer={[
        <Button key="close" onClick={onClose}>
          {t('common:close', { defaultValue: 'Close' })}
        </Button>,
        <Button
          key="take-theirs"
          onClick={() => {
            onClose()
            onTakeTheirs()
          }}
          // Choose only after the comparison is on screen; the conflict banner keeps both choices (R2-SAF-03).
          disabled={busy || remoteNote == null}
          data-testid="notes-conflict-diff-take-theirs"
        >
          {t('option:notesSearch.useTheirVersion', { defaultValue: 'Use their version' })}
        </Button>,
        <Button
          key="keep-mine"
          danger
          type="primary"
          onClick={() => {
            if (comparedVersion == null) return
            onClose()
            onKeepMine(comparedVersion)
          }}
          loading={busy}
          disabled={comparedVersion == null}
          data-testid="notes-conflict-diff-keep-mine"
        >
          {t('option:notesSearch.keepMyVersion', { defaultValue: 'Keep my version' })}
        </Button>,
      ]}
    >
      <div className="space-y-3" data-testid="notes-conflict-diff-modal">
        {loading ? (
          <div className="flex items-center gap-2 py-8 text-sm text-text-muted">
            <Spin size="small" />
            <span>
              {t('option:notesSearch.conflictDiffLoading', {
                defaultValue: 'Loading server version...',
              })}
            </span>
          </div>
        ) : error ? (
          <div role="alert" className="rounded border border-danger/40 bg-danger/10 px-3 py-2 text-caption text-danger">
            {formatServerRequestErrorToast(
              error.cause,
              t('option:notesSearch.requestErrors.compareNote', {
                defaultValue: 'Could not load the server version for comparison.',
              }),
              t
            )}
          </div>
        ) : remoteNote ? (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2 text-caption text-text-muted">
              <span>
                {t('option:notesSearch.conflictDiffSummary', {
                  defaultValue: '{{count}} differing line(s) between your draft and the server copy.',
                  count: changedCount,
                })}
              </span>
              {remoteNote.version != null && (
                <span>
                  {t('option:notesSearch.conflictDiffServerVersion', {
                    defaultValue: 'Server version v{{version}}',
                    version: remoteNote.version,
                  })}
                </span>
              )}
            </div>

            {titleDiffers && (
              <div className="grid grid-cols-1 gap-2 rounded border border-warn/40 bg-warn/10 p-2 text-caption md:grid-cols-2">
                <div>
                  <strong className="block text-label uppercase tracking-wider text-text-muted">
                    {t('option:notesSearch.conflictYourTitle', { defaultValue: 'Your title' })}
                  </strong>
                  <div className="mt-0.5 break-words font-medium text-text">{localTitle || '(Untitled)'}</div>
                </div>
                <div>
                  <strong className="block text-label uppercase tracking-wider text-text-muted">
                    {t('option:notesSearch.conflictServerTitle', { defaultValue: 'Server title' })}
                  </strong>
                  <div className="mt-0.5 break-words font-medium text-text">{remoteNote.title || '(Untitled)'}</div>
                </div>
              </div>
            )}

            <div className="max-h-[420px] overflow-auto rounded border border-border">
              <div className="grid grid-cols-2 break-words border-b border-border bg-surface2 text-label font-semibold uppercase tracking-wider text-text-muted">
                <div className="border-r border-border px-3 py-1.5">
                  {t('option:notesSearch.conflictYourVersion', { defaultValue: 'Your version (local)' })}
                </div>
                <div className="px-3 py-1.5">
                  {t('option:notesSearch.conflictServerVersion', { defaultValue: 'Server version (latest)' })}
                </div>
              </div>
              <div className="divide-y divide-border/50 font-mono text-caption">
                {diffLines.map((row, index) => (
                  <div
                    key={index}
                    className={`grid grid-cols-2 ${
                      row.kind === 'same'
                        ? 'bg-surface text-text-muted'
                        : row.kind === 'changed'
                          ? 'bg-warn/10 text-text'
                          : row.kind === 'local-only'
                            ? 'bg-primary/10 text-text'
                            : 'bg-danger/10 text-text'
                    }`}
                  >
                    <div className="whitespace-pre-wrap break-words border-r border-border/60 px-2 py-1">
                      <span className="mr-2 select-none text-caption text-text-subtle">
                        {row.localNumber ?? ''}
                      </span>
                      {row.local ?? ''}
                    </div>
                    <div className="whitespace-pre-wrap break-words px-2 py-1">
                      <span className="mr-2 select-none text-caption text-text-subtle">
                        {row.remoteNumber ?? ''}
                      </span>
                      {row.remote ?? ''}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        ) : null}
      </div>
    </Modal>
  )
}

export default NotesConflictDiffModal
