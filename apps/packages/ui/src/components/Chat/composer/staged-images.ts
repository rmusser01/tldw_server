export const MAX_STAGED_IMAGES = 8

export interface StagedImageAttachment {
  id: string
  dataUrl: string
  filename?: string
  mimeType?: string
}

let stagedImageCounter = 0

export const createStagedImageAttachment = (
  dataUrl: string,
  options?: { filename?: string; mimeType?: string }
): StagedImageAttachment => ({
  id: `img-${Date.now().toString(36)}-${++stagedImageCounter}`,
  dataUrl,
  filename: options?.filename,
  mimeType: options?.mimeType
})

export const appendStagedImage = (
  current: StagedImageAttachment[],
  next: StagedImageAttachment,
  maxImages = MAX_STAGED_IMAGES
): StagedImageAttachment[] => {
  if (!next.dataUrl || current.length >= maxImages) {
    return current
  }
  return [...current, next]
}

export const removeStagedImageById = (
  current: StagedImageAttachment[],
  id: string
): StagedImageAttachment[] => current.filter((item) => item.id !== id)

export const stagedImagesFromDataUrls = (
  urls: string[],
  maxImages = MAX_STAGED_IMAGES
): StagedImageAttachment[] =>
  urls
    .filter((url): url is string => typeof url === "string" && url.trim().length > 0)
    .slice(0, maxImages)
    .map((dataUrl) => createStagedImageAttachment(dataUrl))

export const getEffectiveStagedImages = (
  stagedImages: StagedImageAttachment[],
  legacyScalarImage?: string | null
): StagedImageAttachment[] => {
  if (stagedImages.length > 0) return stagedImages
  if (typeof legacyScalarImage === "string" && legacyScalarImage.trim().length > 0) {
    return [{ id: "legacy-scalar-image", dataUrl: legacyScalarImage }]
  }
  return []
}
