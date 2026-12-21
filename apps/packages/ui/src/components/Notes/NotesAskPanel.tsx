import React from 'react'
import { Button } from 'antd'
import { useTranslation } from 'react-i18next'
import { MarkdownPreview } from '@/components/Common/MarkdownPreview'
import { buildNotePath } from '@/routes/hooks/useNotesRouteAddress'
import {
  askNotes,
  formatAskInsert,
  type NotesAskScope,
  type NotesAskSource
} from '@/services/notes-ask'

export interface NotesAskPanelProps {
  noteId: string
  isOnline: boolean
  onInsert: (markdown: string) => void
  onOpenInChat: () => void
  /** Opens a cited note in /notes (through the page's unsaved-changes guard). */
  onOpenNote?: (noteId: string) => void
}

type Answer = { question: string; answer: string; sources: NotesAskSource[] }

export const NotesAskPanel: React.FC<NotesAskPanelProps> = ({
  noteId,
  isOnline,
  onInsert,
  onOpenInChat,
  onOpenNote
}) => {
  const { t } = useTranslation(['option'])
  const [scopeKind, setScopeKind] = React.useState<NotesAskScope['kind']>('note')
  const [question, setQuestion] = React.useState('')
  const [loading, setLoading] = React.useState(false)
  const [result, setResult] = React.useState<Answer | null>(null)
  const [error, setError] = React.useState<string | null>(null)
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
      setError(caught instanceof Error ? caught.message : String(caught))
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
        setLoading(false)
      }
    }
  }

  const scopeButton = (kind: NotesAskScope['kind'], label: string) => (
    <button
      type="button"
      role="radio"
      aria-checked={scopeKind === kind}
      onClick={() => setScopeKind(kind)}
      className={`rounded-md px-2 py-1 text-xs font-medium ${
        scopeKind === kind ? 'bg-primary text-primary-foreground' : 'bg-surface2 text-text-muted hover:text-text'
      }`}
    >
      {label}
    </button>
  )

  return (
    <section className="space-y-2" data-testid="notes-ask-panel">
      <div
        role="radiogroup"
        aria-label={t('option:notesSearch.askScopeAria', { defaultValue: 'Ask about' })}
        className="flex gap-1"
      >
        {scopeButton('note', t('option:notesSearch.askScopeNote', { defaultValue: 'This note' }))}
        {scopeButton('all', t('option:notesSearch.askScopeAll', { defaultValue: 'All notes' }))}
      </div>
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
      {!isOnline && (
        <p className="text-xs text-text-muted">
          {t('option:notesSearch.askOffline', { defaultValue: 'Asking needs a connection.' })}
        </p>
      )}
      <Button
        size="small"
        type="primary"
        disabled={!isOnline || question.trim().length === 0}
        onClick={() => void ask()}
      >
        {loading
          ? t('option:notesSearch.askAsking', { defaultValue: 'Asking…' })
          : t('option:notesSearch.askButton', { defaultValue: 'Ask' })}
      </Button>
      {error && (
        <div role="alert" className="text-xs text-danger">
          {t('option:notesSearch.askFailed', {
            defaultValue: "Couldn't get an answer: {{message}}",
            message: error
          })}{' '}
          <Button size="small" type="link" onClick={() => void ask()}>
            {t('option:notesSearch.askRetry', { defaultValue: 'Retry' })}
          </Button>
        </div>
      )}
      {result && (
        <div className="space-y-2" data-testid="notes-ask-answer">
          <MarkdownPreview content={result.answer} size="sm" />
          {result.sources.length > 0 && (
            <ul className="space-y-1 text-xs">
              {result.sources.map((source) => (
                <li key={source.index}>
                  [{source.index}]{' '}
                  {source.noteId ? (
                    <a
                      href={buildNotePath(source.noteId)}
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
              onClick={() => onInsert(formatAskInsert(result.question, result.answer, result.sources, noteId))}
            >
              {t('option:notesSearch.askInsert', { defaultValue: 'Insert answer' })}
            </Button>
          </div>
        </div>
      )}
      <Button size="small" type="text" onClick={onOpenInChat}>
        {t('option:notesSearch.askOpenInChat', { defaultValue: 'Open in Chat' })}
      </Button>
    </section>
  )
}

export default NotesAskPanel
