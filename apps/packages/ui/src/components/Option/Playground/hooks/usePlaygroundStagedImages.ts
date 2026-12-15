import React from "react"
import {
  appendStagedImage,
  createStagedImageAttachment,
  removeStagedImageById,
  type StagedImageAttachment,
} from "@/components/Chat/composer/staged-images"

export function usePlaygroundStagedImages(
  formImage: string,
  setFieldValue: (field: "image" | "imageFilename", value: string) => void
) {
  const [stagedImages, setStagedImages] = React.useState<StagedImageAttachment[]>([])

  const handleAddStagedImage = React.useCallback(
    (attachment: { dataUrl: string; file: File; mimeType: string }) => {
      const nextItem = createStagedImageAttachment(attachment.dataUrl, {
        filename: attachment.file.name,
        mimeType: attachment.mimeType,
      })
      setStagedImages((prev) => {
        const next = appendStagedImage(prev, nextItem)
        setFieldValue("image", next[0]?.dataUrl || "")
        setFieldValue("imageFilename", next[0]?.filename || "")
        return next
      })
    },
    [setFieldValue]
  )

  const handleRemoveStagedImageById = React.useCallback(
    (id: string) => {
      setStagedImages((prev) => {
        const next = removeStagedImageById(prev, id)
        setFieldValue("image", next[0]?.dataUrl || "")
        setFieldValue("imageFilename", next[0]?.filename || "")
        return next
      })
    },
    [setFieldValue]
  )

  const clearStagedImages = React.useCallback(() => {
    setStagedImages([])
    setFieldValue("image", "")
    setFieldValue("imageFilename", "")
  }, [setFieldValue])

  React.useEffect(() => {
    if (!formImage && stagedImages.length > 0) {
      setStagedImages([])
    }
  }, [formImage, stagedImages.length])

  return {
    stagedImages,
    handleAddStagedImage,
    handleRemoveStagedImageById,
    clearStagedImages,
  }
}
