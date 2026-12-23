import type { Document } from "@/types/document"

const sanitizeDocAttribute = (value: unknown): string =>
  String(value)
    .replace(/['"<>\r\n]+/g, "")
    .trim()

/**
 * Format documents for inclusion in a prompt.
 * Deduplicates by content and wraps each in XML-style tags.
 */
export const formatDocs = (docs: Document[]) => {
  return docs
    .filter(
      (doc, i, self) =>
        self.findIndex((d) => d.pageContent === doc.pageContent) === i
    )
    .map((doc, i) => {
      const meta = (doc.metadata ?? {}) as Record<string, unknown>
      const attrs: string[] = [`id='${i}'`]
      const sourceId = meta.source_id ?? meta.media_id ?? meta.note_id
      if (sourceId != null) {
        const cleaned = sanitizeDocAttribute(sourceId)
        if (cleaned) attrs.push(`source_id='${cleaned}'`)
      }
      if (meta.chunk_id != null) {
        const cleaned = sanitizeDocAttribute(meta.chunk_id)
        if (cleaned) attrs.push(`chunk_id='${cleaned}'`)
      }
      const revision = meta.revision_id ?? meta.version
      if (revision != null) {
        const cleaned = sanitizeDocAttribute(revision)
        if (cleaned) attrs.push(`revision='${cleaned}'`)
      }
      return `<doc ${attrs.join(" ")}>${doc.pageContent}</doc>`
    })
    .join("\n")
}
