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

/**
 * The same swap in the rich editor's own HTML, leaving everything else as it
 * is. Null when the placeholder is not there in one piece.
 */
export const replacePlaceholderInHtml = (
  html: string,
  placeholder: string,
  replacementHtml: string
): string | null => {
  if (!html.includes(placeholder)) return null
  const paragraph = `<p>${placeholder}</p>`
  if (!replacementHtml && html.includes(paragraph)) return html.replace(paragraph, "")
  return html.replace(placeholder, () => replacementHtml)
}

/**
 * Where a caret at `caret` in `before` belongs in `after`, when `after` is
 * `before` with one contiguous region replaced. A caret before the region
 * stays put, one inside it goes to the end of the new text, and one after it
 * shifts by the length change. Setting a textarea's value from script, or
 * re-rendering the rich editor, otherwise moves the caret.
 */
export const remapCaretAfterEdit = (before: string, after: string, caret: number): number => {
  const max = Math.min(before.length, after.length)
  let prefix = 0
  while (prefix < max && before[prefix] === after[prefix]) prefix += 1
  let suffix = 0
  while (
    suffix < max - prefix &&
    before[before.length - 1 - suffix] === after[after.length - 1 - suffix]
  ) {
    suffix += 1
  }
  if (caret <= prefix) return caret
  if (caret >= before.length - suffix) return caret + (after.length - before.length)
  return after.length - suffix
}

/**
 * A title for an untitled draft, from its first line of text. Follows the
 * server's own rule (note_title.py), which cannot be used while the upload
 * placeholder is in the text. Empty when the text has nothing to offer.
 */
export const draftTitleFromText = (text: string): string => {
  for (const raw of text.replace(/```[\s\S]*?```/g, "").split("\n")) {
    const line = raw
      .trim()
      .replace(/^(?:#+|>+|[-*+]|\d+\.)\s*/, "")
      .replace(/!?\[([^\]]*)\]\([^)]+\)/g, "$1")
      .replace(/`/g, "")
      .replace(/\s+/g, " ")
      .trim()
    if (!line) continue
    const sentence = /^.*?[.!?](?=\s)/.exec(line)?.[0] ?? line
    return sentence.slice(0, 250).replace(/[ .:;,\-—…]+$/, "")
  }
  return ""
}
