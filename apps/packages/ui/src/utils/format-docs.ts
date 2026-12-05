import type { Document } from "@/types/document"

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
      if (sourceId != null && String(sourceId).trim()) {
        attrs.push(`source_id='${String(sourceId).replace(/'/g, "")}'`)
      }
      if (meta.chunk_id != null && String(meta.chunk_id).trim()) {
        attrs.push(`chunk_id='${String(meta.chunk_id).replace(/'/g, "")}'`)
      }
      const revision = meta.revision_id ?? meta.version
      if (revision != null && String(revision).trim()) {
        attrs.push(`revision='${String(revision).replace(/'/g, "")}'`)
      }
      return `<doc ${attrs.join(" ")}>${doc.pageContent}</doc>`
    })
    .join("\n")
}
