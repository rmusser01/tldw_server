/**
 * Helpers for pasting clipboard images into the notes editor.
 */

const GENERIC_CLIPBOARD_IMAGE_NAME = /^image\.(png|jpe?g|gif|webp|bmp)$/i

const EXTENSION_BY_MIME: Record<string, string> = {
  "image/jpeg": "jpg",
  "image/png": "png",
  "image/gif": "gif",
  "image/webp": "webp",
  "image/bmp": "bmp"
}

/**
 * The clipboard's image files, but only for a real image paste. Excel, Sheets,
 * Word and Slides put a PNG rendering next to the copied text; when there is
 * text, the user meant the text.
 */
export const getPastedImageFiles = (data: DataTransfer | null): File[] => {
  if (!data) return []
  const images = Array.from(data.files || []).filter((file) => file.type.startsWith("image/"))
  if (images.length === 0) return []
  return data.getData("text/plain").trim() ? [] : images
}

const pad = (value: number) => String(value).padStart(2, "0")

/**
 * Clipboard screenshots all arrive as `image.png`; give them a readable,
 * timestamped name. Hyphens only: WYSIWYG mode reads `_x_` as italics.
 */
export const screenshotFileName = (file: File, now: Date, index: number): string => {
  if (file.name && !GENERIC_CLIPBOARD_IMAGE_NAME.test(file.name)) return file.name
  const stamp =
    `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-` +
    `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`
  const suffix = index > 0 ? `-${index + 1}` : ""
  return `screenshot-${stamp}${suffix}.${EXTENSION_BY_MIME[file.type] || "png"}`
}

/** Plain text, not link syntax, so it survives a WYSIWYG round-trip. */
export const makeUploadPlaceholder = (): string =>
  `[Uploading image… #${Math.random().toString(36).slice(2, 8).padEnd(6, "0")}]`

/**
 * Swap `placeholder` for `replacement` in the latest content; null when the
 * placeholder is gone (user deleted it or switched notes). An empty
 * replacement also takes one adjacent newline so no blank line is left.
 */
export const replacePlaceholder = (
  content: string,
  placeholder: string,
  replacement: string
): string | null => {
  if (!content.includes(placeholder)) return null
  if (!replacement) {
    for (const target of [`${placeholder}\n`, `\n${placeholder}`]) {
      if (content.includes(target)) return content.replace(target, "")
    }
  }
  return content.replace(placeholder, () => replacement)
}
