import React from 'react'
import { Button, Segmented } from 'antd'
import { useTranslation } from 'react-i18next'
import { buildNotePath } from '@/routes/hooks/useNotesRouteAddress'
import {
  askNotes,
  formatAskInsert,
  type NotesAskErrorCode,
  type NotesAskScope,
  type NotesAskSource
} from '@/services/notes-ask'

// Lazy like NotesEditorPane's preview, so /notes does not load the Markdown renderer up front.
const LazyMarkdownPreview = React.lazy(() =>
  import('@/components/Common/MarkdownPreview').then((module) => ({
    default: module.MarkdownPreview,
  }))
)

// 44 px below sm, like NotesResumeBlock's targets.
const ASK_TOUCH_TARGET_CLASS = 'min-h-[44px] sm:min-h-0'

export interface NotesAskPanelProps {
  noteId: string
  isOnline: boolean
  /** The note has edits Ask cannot see yet: it reads the saved copy. */
  isDirty?: boolean
  onInsert: (markdown: string) => void
  onOpenInChat: () => void
  /** Opens a cited note in /notes (through the page's unsaved-changes guard). */
  onOpenNote?: (noteId: string) => void
}

type Answer = { question: string; answer: string; sources: NotesAskSource[] }

export const NotesAskPanel: React.FC<NotesAskPanelProps> = ({
  noteId,
  isOnline,
  isDirty = false,
  onInsert,
  onOpenInChat,
  onOpenNote
}) => {
  const { t } = useTranslation(['option'])
  const [scopeKind, setScopeKind] = React.useState<NotesAskScope['kind']>('note')
  const [question, setQuestion] = React.useState('')
  const [loading, setLoading] = React.useState(false)
  const [result, setResult] = React.useState<Answer | null>(null)
  const [error, setError] = React.useState<unknown>(null)
  const controllerRef = React.useRef<AbortController | null>(null)

  // Switching notes or closing the tab drops the request and anything it brings back.
  React.useEffect(() => {
    return () => {
      controllerRef.current?.abort()
      controllerRef.current = null
      setLoading(false)
      setResult(null)
      setError(null)
      setQuestion('')
    }
  }, [noteId])

  const ask = async () => {
    const trimmed = question.trim()
    if (!trimmed || !isOnline) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setLoading(true)
    setError(null)
    try {
      const scope: NotesAskScope = scopeKind === 'note' ? { kind: 'note', noteId } : { kind: 'all' }
      const next = await askNotes(trimmed, scope, { signal: controller.signal })
      if (controller.signal.aborted) return
      setResult({ question: trimmed, ...next })
    } catch (caught) {
      if (controller.signal.aborted || (caught as { name?: string })?.name === 'AbortError') return
      setResult(null)
      setError(caught ?? new Error('Unknown error'))
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
        setLoading(false)
      }
    }
  }

  const errorCopy: Record<NotesAskErrorCode, string> = {
    no_answer: t('option:notesSearch.askNoAnswer', { defaultValue: 'No answer came back.' }),
    owner_check_failed: t('option:notesSearch.askOwnerCheckFailed', {
      defaultValue: 'Your account could not be confirmed.'
    })
  }
  const errorCode = (error as { code?: NotesAskErrorCode } | null)?.code
  const errorMessage = errorCode && errorCopy[errorCode]
    ? errorCopy[errorCode]
    : error instanceof Error ? error.message : String(error)

  return (
    <section className="space-y-2" data-testid="notes-ask-panel">
      {/* Radios: the arrow keys move the choice (#59). */}
      <Segmented
        size="small"
        aria-label={t('option:notesSearch.askScopeAria', { defaultValue: 'Ask about' })}
        value={scopeKind}
        onChange={(value) => setScopeKind(value as NotesAskScope['kind'])}
        classNames={{ item: `flex items-center justify-center ${ASK_TOUCH_TARGET_CLASS}` }}
        options={[
          { value: 'note', label: t('option:notesSearch.askScopeNote', { defaultValue: 'This note' }) },
          { value: 'all', label: t('option:notesSearch.askScopeAll', { defaultValue: 'All notes' }) }
        ]}
      />
      <label className="block text-xs font-medium text-text-muted" htmlFor="notes-ask-question">
        {t('option:notesSearch.askQuestionLabel', { defaultValue: 'Ask about your notes' })}
      </label>
      <textarea
        id="notes-ask-question"
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        rows={3}
        className="w-full rounded-md border border-border bg-surface p-2 text-sm"
      />
      {isDirty && scopeKind === 'note' && (
        <p className="text-xs text-text-muted">
          {t('option:notesSearch.askUnsavedHint', {
            defaultValue: "Your latest edits aren't saved yet, so Ask won't see them."
          })}
        </p>
      )}
      {!isOnline && (
        <p className="text-xs text-text-muted">
          {t('option:notesSearch.askOffline', { defaultValue: 'Asking needs a connection.' })}
        </p>
      )}
      <Button
        size="small"
        type="primary"
        className={ASK_TOUCH_TARGET_CLASS}
        disabled={!isOnline || question.trim().length === 0}
        onClick={() => void ask()}
      >
        {loading
          ? t('option:notesSearch.askAsking', { defaultValue: 'Asking…' })
          : t('option:notesSearch.askButton', { defaultValue: 'Ask' })}
      </Button>
      {error != null && (
        <div role="alert" className="text-xs text-danger">
          {t('option:notesSearch.askFailed', {
            defaultValue: "Couldn't get an answer: {{message}}",
            message: errorMessage
          })}{' '}
          <Button size="small" type="link" className={ASK_TOUCH_TARGET_CLASS} onClick={() => void ask()}>
            {t('option:notesSearch.askRetry', { defaultValue: 'Retry' })}
          </Button>
        </div>
      )}
      {/* The live region is mounted before the answer arrives, so screen readers
          announce it. The boundary sits outside it: the plain-text stand-in shown
          while the preview chunk loads is not announced, only the answer is. */}
      <React.Suspense
        fallback={result ? <div className="whitespace-pre-wrap text-sm">{result.answer}</div> : null}
      >
        <div aria-live="polite" data-testid="notes-ask-live">
          {result && (
            <div className="space-y-2" data-testid="notes-ask-answer">
              <LazyMarkdownPreview content={result.answer} size="sm" />
              {result.sources.length > 0 && (
                <ul className="space-y-1 text-xs">
                  {result.sources.map((source) => (
                    <li key={source.index}>
                      [{source.index}]{' '}
                      {source.noteId ? (
                        <a
                          href={buildNotePath(source.noteId)}
                          className={`inline-flex items-center ${ASK_TOUCH_TARGET_CLASS}`}
                          onClick={(event) => {
                            const plain =
                              event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey
                            if (!plain || !onOpenNote) return
                            event.preventDefault()
                            onOpenNote(source.noteId as string)
                          }}
                        >
                          {source.title || t('option:notesSearch.askUntitledSource', { defaultValue: 'Untitled' })}
                        </a>
                      ) : (
                        <span>
                          {source.title || t('option:notesSearch.askUntitledSource', { defaultValue: 'Untitled' })}
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              )}
              <div className="flex flex-wrap gap-2">
                <Button
                  size="small"
                  className={ASK_TOUCH_TARGET_CLASS}
                  onClick={() => onInsert(formatAskInsert(result.question, result.answer, result.sources, noteId))}
                >
                  {t('option:notesSearch.askInsert', { defaultValue: 'Insert answer' })}
                </Button>
              </div>
            </div>
          )}
        </div>
      </React.Suspense>
      <Button size="small" type="text" className={ASK_TOUCH_TARGET_CLASS} onClick={onOpenInChat}>
        {t('option:notesSearch.askOpenInChat', { defaultValue: 'Open in Chat' })}
      </Button>
    </section>
  )
}

export default NotesAskPanel
