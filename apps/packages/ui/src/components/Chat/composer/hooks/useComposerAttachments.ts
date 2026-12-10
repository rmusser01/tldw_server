import React from "react"
import { toBase64 } from "~/libs/to-base64"
import {
  inferImageAttachmentMimeType,
  normalizeAttachmentMimeType,
  normalizeImageDataUrlMime
} from "@/utils/image-utils"
import { otherUnsupportedTypes } from "@/components/Option/Knowledge/utils/unsupported-types"

/**
 * Shared attachment handler consumed by both composer surfaces.
 *
 * Playground (images + documents, no toasts, RAG-mode guard) and Sidepanel
 * (images only, toast feedback, no RAG guard) diverged on their inline
 * implementations. This primitive unifies the decision tree:
 *
 *   1. If it's an image or a missing/generic MIME with a known image
 *      extension:
 *        a. if `ragBlocksImages` + chatMode === "rag" → `onImageBlockedInRagMode`.
 *        b. otherwise read to base64, call `setImageField`, `onImageAccepted`.
 *        c. if read fails → `onImageReadError`.
 *   2. If the normalized file type is in the unsupported list → `onUnsupportedType`.
 *   3. If it's another non-image:
 *        a. surfaces that accept documents pass `onDocumentUpload`.
 *        b. image-only surfaces (Sidepanel) pass `onNonImageRejected` instead.
 *
 * Every branch is a callback so surfaces decide whether to toast, log, or
 * ignore. Keeping the decision tree central guarantees both surfaces stay
 * in sync if (when) we add new attachment types.
 */

export interface UseComposerAttachmentsOptions {
  /** Current chat mode — used with `ragBlocksImages`. */
  chatMode: string

  /** Called with base64 data after an image is successfully read. */
  setImageField: (base64: string) => void
  /** Optional multi-image append callback (Horizon 2.4 / M01). */
  onAddImage?: (attachment: { dataUrl: string; file: File; mimeType: string }) => void
  /** Freeze the current owner/image revision before asynchronous file reads. */
  captureImageOwnership: () => () => boolean

  /**
   * Called for non-image files. Omit for image-only surfaces (Sidepanel);
   * those use `onNonImageRejected` instead. Return false if the file was declined.
   */
  onDocumentUpload?: (file: File) => Promise<void | boolean>

  /**
   * If true and `chatMode === "rag"`, image attachments are blocked and
   * `onImageBlockedInRagMode` fires. Default false.
   */
  ragBlocksImages?: boolean
  onImageBlockedInRagMode?: () => void

  /** Fired once an image is successfully base64-encoded. Useful for toasts. */
  onImageAccepted?: (file: File) => void

  /** Fired when the file's MIME type is in the unsupported-types list. */
  onUnsupportedType?: (file: File) => void

  /**
   * Fired when a non-image file is handed to an image-only surface.
   * Only called when `onDocumentUpload` is NOT set.
   */
  onNonImageRejected?: (file: File) => void

  /** Fired if base64 conversion throws. */
  onImageReadError?: (error: unknown) => void
}

export type ChatDropResult = {
  attached: string[]
  extraImages: string[]
  rejected: string[]
  overLimit: string[]
}

type DropOptions = {
  hasImage?: () => boolean
  captureOwner?: () => () => boolean
  onComplete?: (result: ChatDropResult | null) => void
}

const DROP_LIMIT = 5
const alwaysCurrent = () => true

export interface UseComposerAttachmentsResult {
  /** Ref for the hidden <input type="file" accept="image/*"> trigger. */
  inputRef: React.RefObject<HTMLInputElement | null>
  /** Ref for the hidden <input type="file"> document trigger. */
  fileInputRef: React.RefObject<HTMLInputElement | null>
  /** Onchange handler for `<input type="file">`. Routes through `onInputChange`. */
  onFileInputChange: (
    e: React.ChangeEvent<HTMLInputElement>
  ) => Promise<void>
  /**
   * Polymorphic entry — accepts either a DOM event or a File directly.
   * Drop-targets and paste handlers pass the File object.
   */
  onInputChange: (
    e: React.ChangeEvent<HTMLInputElement> | File
  ) => Promise<void>
  /** Clicks the image input ref. */
  handleImageUpload: () => void
  /** Clicks the file input ref. */
  handleDocumentUpload: () => void
  /** Processes each drop once and stays true until the form can be submitted. */
  useDroppedFiles: (droppedFiles: File[], options?: DropOptions) => boolean
}

function useFileDropBatch(
  files: File[],
  options: DropOptions | undefined,
  processFile: (file: File, isCurrent: () => boolean) => Promise<boolean>,
  chatMode: string,
  ragBlocksImages: boolean
) {
  const active = React.useRef<File[] | null>(null)
  const batch = React.useRef<{
    files: File[]
    ownsDraft: () => boolean
    done: Promise<ChatDropResult | null>
  } | null>(null)
  const [finished, setFinished] = React.useState<File[] | null>(null)
  const handlers = React.useRef({ options, processFile, chatMode, ragBlocksImages })
  React.useLayoutEffect(() => {
    handlers.current = { options, processFile, chatMode, ragBlocksImages }
    const pending = batch.current
    if (pending && active.current === pending.files && !pending.ownsDraft()) {
      active.current = null
      setFinished(pending.files)
      options?.onComplete?.(null)
    }
  }, [options, processFile, chatMode, ragBlocksImages])

  React.useEffect(() => {
    if (!files.length) {
      batch.current = null
      setFinished(null)
      return
    }
    active.current = files
    const current = handlers.current
    const drop = current.options
    const ownerIsCurrent = drop?.captureOwner?.() ?? alwaysCurrent
    const ownsDraft = () => ownerIsCurrent() && handlers.current.chatMode === current.chatMode
    const isCurrent = () => active.current === files && ownsDraft()
    const imagesAllowed = !current.ragBlocksImages || current.chatMode !== "rag"
    const processDrop = async (): Promise<ChatDropResult | null> => {
      const result: ChatDropResult = {
        attached: [], extraImages: [], rejected: [],
        overLimit: files.slice(DROP_LIMIT).map(file => file.name)
      }
      let attachedImage = false
      for (const file of files.slice(0, DROP_LIMIT)) {
        if (!isCurrent()) return null
        const image = Boolean(inferImageAttachmentMimeType(file))
        if (image && imagesAllowed && (attachedImage || drop?.hasImage?.())) {
          result.extraImages.push(file.name)
          continue
        }
        try {
          if (await current.processFile(file, isCurrent)) {
            result.attached.push(file.name)
            if (image) attachedImage = true
          } else {
            result.rejected.push(file.name)
          }
        } catch {
          result.rejected.push(file.name)
        }
      }
      return isCurrent() ? result : null
    }

    // A StrictMode effect replay subscribes to the same drop without reading it twice.
    if (batch.current?.files !== files) batch.current = { files, ownsDraft, done: processDrop() }
    let subscribed = true
    void batch.current.done.then(result => {
      if (!subscribed || active.current !== files) return
      const report = isCurrent() ? result : null
      active.current = null
      setFinished(files)
      drop?.onComplete?.(report)
    })
    return () => {
      subscribed = false
      active.current = null
    }
  }, [files])

  return files.length > 0 && finished !== files
}

export function useComposerAttachments(
  options: UseComposerAttachmentsOptions
): UseComposerAttachmentsResult {
  const {
    chatMode,
    setImageField,
    onAddImage,
    captureImageOwnership,
    onDocumentUpload,
    ragBlocksImages = false,
    onImageBlockedInRagMode,
    onImageAccepted,
    onUnsupportedType,
    onNonImageRejected,
    onImageReadError,
  } = options

  const inputRef = React.useRef<HTMLInputElement>(null)
  const fileInputRef = React.useRef<HTMLInputElement>(null)
  const imageReadRevision = React.useRef(0)

  const processFile = React.useCallback(
    async (file: File, batchCurrent = alwaysCurrent): Promise<boolean> => {
      const fileType = normalizeAttachmentMimeType(file.type)
      const imageMimeType = inferImageAttachmentMimeType(file)

      if (!imageMimeType && otherUnsupportedTypes.includes(fileType)) {
        onUnsupportedType?.(file)
        return false
      }

      if (imageMimeType) {
        if (ragBlocksImages && chatMode === "rag") {
          onImageBlockedInRagMode?.()
          return false
        }
        const isMultiImageMode = Boolean(onAddImage)
        const readRevision = ++imageReadRevision.current
        const isCurrent = captureImageOwnership()
        if (!isCurrent() || !batchCurrent()) return false
        try {
          const base64 = await toBase64(file)
          if ((!isMultiImageMode && readRevision !== imageReadRevision.current) || !isCurrent() || !batchCurrent()) return false
          const normalizedImage = normalizeImageDataUrlMime(base64, imageMimeType)
          const preview = new Image()
          preview.src = normalizedImage
          await preview.decode()
          if ((!isMultiImageMode && readRevision !== imageReadRevision.current) || !isCurrent() || !batchCurrent()) return false
          if (onAddImage) {
            onAddImage({ dataUrl: normalizedImage, file, mimeType: imageMimeType })
          } else {
            setImageField(normalizedImage)
          }
          onImageAccepted?.(file)
          return true
        } catch (error) {
          if ((isMultiImageMode || readRevision === imageReadRevision.current) && isCurrent() && batchCurrent()) {
            onImageReadError?.(error)
          }
        }
        return false
      }

      // Non-image file
      if (onDocumentUpload) {
        return (await onDocumentUpload(file)) !== false
      }
      onNonImageRejected?.(file)
      return false
    },
    [
      chatMode,
      captureImageOwnership,
      onAddImage,
      onDocumentUpload,
      onImageAccepted,
      onImageBlockedInRagMode,
      onImageReadError,
      onNonImageRejected,
      onUnsupportedType,
      ragBlocksImages,
      setImageField,
    ]
  )

  const onFileInputChange = React.useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      try {
        if (e.target.files && e.target.files.length > 0) {
          const files = Array.from(e.target.files)
          for (const file of files) {
            await processFile(file)
          }
        }
      } finally {
        e.target.value = ""
      }
    },
    [processFile]
  )

  const onInputChange = React.useCallback(
    async (e: React.ChangeEvent<HTMLInputElement> | File) => {
      if (e instanceof File) {
        await processFile(e)
        return
      }
      if (e.target.files) {
        await onFileInputChange(e)
      }
    },
    [onFileInputChange, processFile]
  )

  const handleImageUpload = React.useCallback(() => {
    inputRef.current?.click()
  }, [])

  const handleDocumentUpload = React.useCallback(() => {
    fileInputRef.current?.click()
  }, [])

  const useDroppedFiles = (files: File[], options?: DropOptions) =>
    useFileDropBatch(files, options, processFile, chatMode, ragBlocksImages)

  return {
    inputRef,
    fileInputRef,
    onFileInputChange,
    onInputChange,
    handleImageUpload,
    handleDocumentUpload,
    useDroppedFiles,
  }
}
