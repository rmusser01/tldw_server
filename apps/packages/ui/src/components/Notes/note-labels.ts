type NoteSummary = { id: string | number; title?: string | null }

export const untitledNoteLabel = (t: (key: string, options: { defaultValue: string }) => string) =>
  t('option:notesSearch.graphPreviewUntitled', { defaultValue: 'Untitled note' })

/** Keep display names separate from saved titles and stable when rows are pinned or reordered. */
export function noteLabelsById(notes: readonly NoteSummary[], untitled: string) {
  const labels = new Map<string, string>()
  const groups = new Map<string, string[]>()
  for (const note of notes) {
    const id = String(note.id)
    if (labels.has(id)) continue
    const title = note.title?.trim() || untitled
    labels.set(id, title)
    const group = groups.get(title)
    if (group) group.push(id)
    else groups.set(title, [id])
  }
  for (const [title, ids] of groups) {
    if (ids.length === 1) continue
    let position = 1
    for (const id of ids.sort((a, b) => a.localeCompare(b))) {
      // Reserve actual titles so a note named "Meeting (1)" keeps its own label.
      while (groups.has(`${title} (${position})`)) position++
      labels.set(id, `${title} (${position++})`)
    }
  }
  return labels
}
