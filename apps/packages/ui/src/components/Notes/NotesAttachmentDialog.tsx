import { Button, Modal } from 'antd'
import { useTranslation } from 'react-i18next'
import type { NotesAttachmentLink } from '@/services/notes-attachments'

type NotesAttachmentDialogProps = {
  links: NotesAttachmentLink[]
  loading: boolean
  error: string | null
  hasMore: boolean
  retry: () => void
  loadMore: () => void
  insert: (link: NotesAttachmentLink) => void
  close: () => void
}

export function NotesAttachmentDialog({
  links, loading, error, hasMore, retry, loadMore, insert, close
}: NotesAttachmentDialogProps) {
  const { t } = useTranslation(['option', 'common'])
  return (
    <Modal
      open
      title={t('option:notesSearch.insertUploadedAttachment', { defaultValue: 'Insert uploaded attachment' })}
      onCancel={close}
      footer={null}
    >
      {links.length > 0 && (
        <ul className="max-h-80 list-none space-y-1 overflow-y-auto p-0">
          {links.map(link => (
            <li key={link.url}>
              <Button block className="justify-start" onClick={() => insert(link)}>
                {link.name}
              </Button>
            </li>
          ))}
        </ul>
      )}
      {error ? (
        <div role="alert" className="space-y-2">
          <p>{error}</p>
          <Button onClick={retry} loading={loading}>
            {t('common:retry', { defaultValue: 'Retry' })}
          </Button>
        </div>
      ) : loading && links.length === 0 ? (
        <p role="status">{t('option:notesSearch.attachmentListLoading', { defaultValue: 'Loading uploaded attachments…' })}</p>
      ) : links.length === 0 ? (
        <p>{t('option:notesSearch.attachmentListEmpty', { defaultValue: 'No uploaded attachments.' })}</p>
      ) : null}
      {hasMore && !error && (
        <Button onClick={loadMore} loading={loading}>
          {t('option:notesSearch.attachmentListMore', { defaultValue: 'Load more files' })}
        </Button>
      )}
    </Modal>
  )
}
