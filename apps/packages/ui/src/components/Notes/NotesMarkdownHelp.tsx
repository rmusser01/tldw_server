import React from 'react'
import { Popover } from 'antd'
import { useTranslation } from 'react-i18next'

export function NotesMarkdownHelp({ hint }: { hint: string }) {
  const { t } = useTranslation('option')
  const [open, setOpen] = React.useState(false)
  const button = React.useRef<HTMLButtonElement>(null)
  const panel = React.useRef<HTMLDivElement | null>(null)
  const id = React.useId()
  const title = t('notesSearch.markdownHelp.title', { defaultValue: 'Markdown and LaTeX examples' })
  const item = t('notesSearch.markdownHelp.item', { defaultValue: 'Item' })
  const examples = [
    [t('notesSearch.markdownHelp.heading', { defaultValue: 'Headings' }), '# H1\n## H2\n### H3'],
    [t('notesSearch.markdownHelp.bullet', { defaultValue: 'Bullet' }), '- ' + item],
    [t('notesSearch.markdownHelp.numbered', { defaultValue: 'Numbered list' }), '1. ' + item],
    [t('notesSearch.markdownHelp.checklist', { defaultValue: 'Checklist' }), '- [ ] ' + t('notesSearch.markdownHelp.task', { defaultValue: 'Task' })],
    [t('notesSearch.markdownHelp.noteLink', { defaultValue: 'Note link' }), '[[' + t('notesSearch.markdownHelp.noteTitle', { defaultValue: 'Note title' }) + ']]'],
    [t('notesSearch.markdownHelp.code', { defaultValue: 'Inline code' }), '`x = 2`'],
    [t('notesSearch.markdownHelp.math', { defaultValue: 'Inline math' }), '$x^2$']
  ]

  // Ant Design mounts a new panel after this component's effects have run, so
  // focus it as it mounts. It can stay hidden until its opening animation ends.
  const setPanel = React.useCallback((node: HTMLDivElement | null) => {
    panel.current = node
    node?.focus({ preventScroll: true })
  }, [])
  // A panel that is still closing is already mounted.
  React.useEffect(() => {
    if (open) panel.current?.focus({ preventScroll: true })
  }, [open])

  return (
    <Popover
      trigger="click"
      placement="top"
      open={open}
      onOpenChange={setOpen}
      afterOpenChange={visible => {
        const active = document.activeElement
        // Safari leaves the focus on the page when a button is clicked.
        if (visible && (active === button.current || active === document.body)) {
          panel.current?.focus({ preventScroll: true })
        }
      }}
      destroyOnHidden
      content={
        <div
          ref={setPanel}
          id={id}
          role="dialog"
          aria-label={title}
          tabIndex={-1}
          className="max-h-[60dvh] w-80 max-w-[calc(100vw-4rem)] overflow-y-auto rounded p-2 text-sm text-text [overflow-wrap:anywhere] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus"
          onBlur={event => {
            if (event.relatedTarget !== button.current) setOpen(false)
          }}
          onKeyDown={event => {
            if (event.key !== 'Escape' || event.nativeEvent.isComposing) return
            event.preventDefault()
            event.stopPropagation()
            setOpen(false)
            button.current?.focus()
          }}
        >
          <strong>{title}</strong>
          <dl className="mb-0 mt-2 grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-x-3 gap-y-2">
            {examples.map(([label, syntax]) => (
              <React.Fragment key={syntax}>
                <dt className="text-text-muted">{label}</dt>
                <dd className="m-0"><code className="whitespace-pre-wrap font-mono">{syntax}</code></dd>
              </React.Fragment>
            ))}
          </dl>
        </div>
      }
    >
      <button
        type="button"
        ref={button}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        aria-label={hint + ' — ' + title}
        className="min-h-7 rounded-lg text-left text-xs text-primary underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-focus"
      >
        {hint}
      </button>
    </Popover>
  )
}
