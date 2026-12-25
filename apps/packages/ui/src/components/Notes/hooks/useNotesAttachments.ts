import React from 'react'
import { useInfiniteQuery } from '@tanstack/react-query'
import type { MessageInstance } from 'antd/es/message/interface'
import { createServicePromptScopeChangedError, isRequestConfigScopeChangedError } from '@/services/tldw/service-prompt-scope-error'
import { describeNotesAttachmentUploadFailures, formatServerRequestErrorToast } from '@/utils/server-error-message'
import { listNoteAttachmentLinks, uploadNoteAttachment, type NotesAttachmentLink } from '@/services/notes-attachments'
import { markdownToWysiwygHtml, toAttachmentMarkdown } from '../notes-manager-utils'
import type { NotesOwnedRequestOptions, useNotesEditorState } from './useNotesEditorState'

type AttachmentEditor = Pick<ReturnType<typeof useNotesEditorState>,
  'title' | 'selectedId' | 'editorInputMode' | 'attachmentInputRef' | 'contentTextareaRef' |
  'captureNoteMutation' | 'readContent' | 'setContentDirty' | 'replaceWysiwygHtml' |
  'setWysiwygSessionDirty' | 'setEditorCursorIndex' | 'resizeEditorTextarea'
>

type AttachmentTarget = {
  noteId: string
  title: string
  selection: ReturnType<AttachmentEditor['captureNoteMutation']>
  cursor: { element: HTMLTextAreaElement; content: string; end: number } | null
}

type AttachmentMutation = {
  isCurrent: () => boolean
  requestOptions: () => Promise<NotesOwnedRequestOptions>
  release: () => void
}

type AttachmentDependencies = {
  editor: AttachmentEditor
  authorityScope: string | null
  editorDisabled: boolean
  refuseNewNoteAttachment: () => boolean
  insertDraftAttachments: (files: File[], source: 'picker') => Promise<void>
  beginNoteMutation: () => AttachmentMutation
  message: MessageInstance
  t: (key: string, options: Record<string, unknown>) => string
}

type AttachmentPage = Awaited<ReturnType<typeof listNoteAttachmentLinks>>

export function useNotesAttachments({
  editor, authorityScope, editorDisabled, beginNoteMutation, message, t,
  refuseNewNoteAttachment, insertDraftAttachments
}: AttachmentDependencies) {
  const instanceId = React.useId()
  const currentRef = React.useRef({ editor, editorDisabled })
  currentRef.current = { editor, editorDisabled }
  const pickerTarget = React.useRef<AttachmentTarget | { draft: AttachmentTarget['selection'] } | null>(null)
  const browserId = React.useRef(0)
  const [browser, setBrowser] = React.useState<{ id: number; target: AttachmentTarget } | null>(null)
  const activeBrowser = browser && !editorDisabled && browser.target.selection.scope === authorityScope &&
    browser.target.noteId === String(editor.selectedId) ? browser : null
  const closeBrowser = React.useCallback(() => setBrowser(null), [])

  React.useEffect(() => {
    if (browser && (!activeBrowser || !browser.target.selection.isSelectionCurrent())) closeBrowser()
  }, [activeBrowser, browser, closeBrowser])

  const captureTarget = React.useCallback((): AttachmentTarget | null => {
    const { editor: current, editorDisabled: disabled } = currentRef.current
    if (disabled || current.selectedId == null) return null
    const textarea = current.editorInputMode === 'markdown' ? current.contentTextareaRef.current : null
    return {
      noteId: String(current.selectedId),
      title: current.title.trim(),
      selection: current.captureNoteMutation(),
      cursor: textarea ? {
        element: textarea,
        content: current.readContent(),
        end: textarea.selectionEnd
      } : null
    }
  }, [])

  const isTargetCurrent = React.useCallback((target: AttachmentTarget) => {
    const { editor: current, editorDisabled: disabled } = currentRef.current
    return !disabled && String(current.selectedId) === target.noteId && target.selection.isSelectionCurrent()
  }, [])

  const insertLinks = React.useCallback((target: AttachmentTarget, links: readonly NotesAttachmentLink[]) => {
    if (!isTargetCurrent(target)) return false
    const { editor: current } = currentRef.current
    const markdown = links.map(link => toAttachmentMarkdown(link.name, link.url, link.contentType)).join('\n')
    const content = current.readContent()
    const textarea = current.contentTextareaRef.current
    const cursor = current.editorInputMode === 'markdown' && target.cursor && target.cursor.element === textarea &&
      target.cursor.content === content && target.selection.isEditorCurrent() ? target.cursor : null
    const next = cursor
      ? `${content.slice(0, cursor.end)}${markdown}${content.slice(cursor.end)}`
      : `${content}${content.length && !content.endsWith('\n') ? '\n' : ''}${markdown}`
    current.setContentDirty(next)
    if (current.editorInputMode === 'wysiwyg') {
      current.replaceWysiwygHtml(markdownToWysiwygHtml(next))
      current.setWysiwygSessionDirty(true)
    } else if (cursor && document.activeElement === cursor.element) {
      const caret = cursor.end + markdown.length
      window.requestAnimationFrame(() => {
        const latest = currentRef.current.editor
        if (!isTargetCurrent(target) || latest.readContent() !== next ||
            latest.contentTextareaRef.current !== cursor.element || document.activeElement !== cursor.element) return
        cursor.element.setSelectionRange(caret, caret)
        latest.setEditorCursorIndex(caret)
        latest.resizeEditorTextarea()
      })
    }
    return true
  }, [isTargetCurrent])

  const openAttachmentPicker = React.useCallback(() => {
    const { editor: current, editorDisabled: disabled } = currentRef.current
    if (disabled) return
    pickerTarget.current = captureTarget()
    if (!pickerTarget.current) {
      if (refuseNewNoteAttachment()) return
      pickerTarget.current = { draft: current.captureNoteMutation() }
    }
    current.attachmentInputRef.current?.click()
  }, [captureTarget, refuseNewNoteAttachment])

  const uploadFiles = React.useCallback(async (target: AttachmentTarget, files: readonly File[]) => {
    const operation = beginNoteMutation()
    try {
      let options: NotesOwnedRequestOptions
      try {
        options = await operation.requestOptions()
      } catch (error) {
        if (isTargetCurrent(target)) {
          message.error(formatServerRequestErrorToast(error, t('option:notesSearch.attachmentUploadStartFailed', {
            defaultValue: 'Could not start the attachment upload.'
          }), t))
        }
        return
      }
      if (!isTargetCurrent(target)) return
      const uploaded: NotesAttachmentLink[] = []
      const failures: unknown[] = []
      for (const file of files) {
        if (!operation.isCurrent()) return
        try {
          uploaded.push(await uploadNoteAttachment(target.noteId, file, options))
        } catch (error) {
          if (isRequestConfigScopeChangedError(error)) {
            if (operation.isCurrent()) message.error(describeNotesAttachmentUploadFailures([error], t))
            return
          }
          failures.push(error)
        }
      }
      if (!operation.isCurrent()) return
      const failure = describeNotesAttachmentUploadFailures(failures, t)
      if (!uploaded.length) {
        message.error(failure)
        return
      }
      const count = uploaded.length
      const inserted = insertLinks(target, uploaded)
      const confirmation = inserted
        ? t('option:notesSearch.attachmentUploadComplete', {
            count, defaultValue: count === 1 ? 'Uploaded one attachment.' : 'Uploaded {{count}} attachments.'
          })
        : t('option:notesSearch.attachmentUploadStored', {
            count,
            title: target.title || t('common:untitled', { defaultValue: 'Untitled' }),
            defaultValue: count === 1
              ? 'Uploaded one attachment to "{{title}}". Open that note and choose Insert uploaded attachment to add its link.'
              : 'Uploaded {{count}} attachments to "{{title}}". Open that note and choose Insert uploaded attachment to add their links.'
          })
      if (!inserted || failure) message.warning(failure ? `${confirmation} ${failure}` : confirmation)
      else message.success(confirmation)
    } finally {
      operation.release()
    }
  }, [beginNoteMutation, insertLinks, isTargetCurrent, message, t])

  const handleAttachmentInputChange = React.useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
    const input = event.currentTarget
    const files = Array.from(input.files ?? [])
    const target = pickerTarget.current
    pickerTarget.current = null
    input.value = ''
    if (!target || !files.length) return
    if ('draft' in target) {
      const { editor, editorDisabled } = currentRef.current
      if (!editorDisabled && editor.selectedId == null && target.draft.isSelectionCurrent()) {
        void insertDraftAttachments(files, 'picker')
      }
    } else if (isTargetCurrent(target)) {
      void uploadFiles(target, files)
    }
  }, [insertDraftAttachments, isTargetCurrent, uploadFiles])

  const openUploadedAttachments = React.useCallback(() => {
    const target = captureTarget()
    if (target) setBrowser({ id: ++browserId.current, target })
  }, [captureTarget])

  const attachments = useInfiniteQuery({
    queryKey: ['notes-uploaded-attachments', instanceId, activeBrowser?.id],
    enabled: Boolean(activeBrowser),
    initialPageParam: null as string | null,
    getNextPageParam: (page: AttachmentPage) => page.nextCursor ?? undefined,
    retry: false,
    queryFn: async ({ pageParam, signal }): Promise<AttachmentPage> => {
      if (!activeBrowser?.target.selection.isSelectionCurrent()) throw createServicePromptScopeChangedError()
      const operation = beginNoteMutation()
      signal.addEventListener('abort', operation.release, { once: true })
      try {
        signal.throwIfAborted()
        const options = await operation.requestOptions()
        if (!operation.isCurrent() || !activeBrowser.target.selection.isSelectionCurrent()) {
          throw createServicePromptScopeChangedError()
        }
        const page = await listNoteAttachmentLinks(activeBrowser.target.noteId, pageParam, options)
        if (!operation.isCurrent() || !activeBrowser.target.selection.isSelectionCurrent()) {
          throw createServicePromptScopeChangedError()
        }
        return page
      } finally {
        signal.removeEventListener('abort', operation.release)
        operation.release()
      }
    }
  })

  return {
    openAttachmentPicker, handleAttachmentInputChange, openUploadedAttachments,
    attachmentDialog: activeBrowser ? {
      links: attachments.data?.pages.flatMap(page => page.links) ?? [],
      loading: attachments.isFetching,
      error: attachments.isError
        ? formatServerRequestErrorToast(attachments.error, t('option:notesSearch.attachmentListFailed', {
            defaultValue: 'Could not load uploaded attachments.'
          }), t)
        : null,
      hasMore: attachments.hasNextPage,
      retry: () => {
        if (attachments.isFetchNextPageError) void attachments.fetchNextPage()
        else void attachments.refetch()
      },
      loadMore: () => { void attachments.fetchNextPage() },
      insert: (link: NotesAttachmentLink) => {
        if (insertLinks(activeBrowser.target, [link])) closeBrowser()
      },
      close: closeBrowser
    } : null
  }
}
