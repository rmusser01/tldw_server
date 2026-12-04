import { bgRequest, bgUpload, type BgRequestInit } from './background-proxy'
import { getStructuredApiErrorDetail } from './tldw/api-error'

type ScopedAttachmentRequest = Pick<Required<BgRequestInit>, 'servicePromptConfig' | 'headers' | 'abortSignal'>

export type NotesAttachmentLink = {
  name: string
  url: string
  contentType: string | null
}

type AttachmentRecord = {
  file_name?: unknown
  original_file_name?: unknown
  content_type?: unknown
  note_id?: unknown
}

const attachmentPath = (noteId: string) => `/api/v1/notes/${encodeURIComponent(noteId)}/attachments` as const

const attachmentLink = (noteId: string, record: AttachmentRecord, file?: File): NotesAttachmentLink => {
  const fileName = record?.file_name
  if (typeof fileName !== 'string' || !fileName.trim() || /[/\\]/.test(fileName) ||
      fileName === '.' || fileName === '..' ||
      (record.note_id != null && String(record.note_id) !== noteId)) {
    throw new Error('Incomplete attachment response.')
  }
  const name = typeof record.original_file_name === 'string' && record.original_file_name.trim()
    ? record.original_file_name
    : file?.name || fileName
  // Match the server's encoded download path, including Markdown delimiters.
  const encodedFileName = encodeURIComponent(fileName).replace(/[!'()*]/g, char =>
    `%${char.charCodeAt(0).toString(16).toUpperCase()}`
  )
  return {
    name,
    url: `${attachmentPath(noteId)}/${encodedFileName}`,
    contentType: typeof record.content_type === 'string' ? record.content_type : file?.type || null
  }
}

export async function uploadNoteAttachment(
  noteId: string, file: File, options: ScopedAttachmentRequest
): Promise<NotesAttachmentLink> {
  const record = await bgUpload<AttachmentRecord>({
    ...options,
    path: attachmentPath(noteId),
    method: 'POST',
    directFile: file,
    fileFieldName: 'file'
  })
  return attachmentLink(noteId, record, file)
}

export async function listNoteAttachmentLinks(
  noteId: string, cursor: string | null, options: ScopedAttachmentRequest
) {
  const path = attachmentPath(noteId)
  if (!cursor) {
    try {
      const result = await bgRequest<{ attachments: AttachmentRecord[]; note_id: string }>({
        ...options, path, method: 'GET'
      })
      if (!Array.isArray(result?.attachments) || String(result.note_id) !== noteId) {
        throw new Error('Incomplete attachment list.')
      }
      return { links: result.attachments.map(record => attachmentLink(noteId, record)), nextCursor: null }
    } catch (error) {
      const details = error && typeof error === 'object' && 'details' in error ? error.details : error
      if (getStructuredApiErrorDetail(details)?.error_code !== 'notes_attachment_list_requires_pagination') {
        throw error
      }
    }
  }
  const query = cursor ? `?cursor=${encodeURIComponent(cursor)}` : ''
  const page = await bgRequest<{ items: AttachmentRecord[]; next_cursor: string | null }>({
    ...options, path: `${path}/canonical${query}`, method: 'GET'
  })
  if (!Array.isArray(page?.items)) throw new Error('Incomplete attachment page.')
  return { links: page.items.map(record => attachmentLink(noteId, record)), nextCursor: page.next_cursor }
}
