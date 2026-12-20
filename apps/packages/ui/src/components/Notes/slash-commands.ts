export type SlashCommand = { id: string; label: string; insert: string; caretBack?: number }

/** Markdown blocks the "/" menu inserts. Labels are default English; the hook translates them. */
export const SLASH_COMMANDS: SlashCommand[] = [
  { id: 'h1', label: 'Heading 1', insert: '# ' },
  { id: 'h2', label: 'Heading 2', insert: '## ' },
  { id: 'h3', label: 'Heading 3', insert: '### ' },
  { id: 'bullet', label: 'Bulleted list', insert: '- ' },
  { id: 'numbered', label: 'Numbered list', insert: '1. ' },
  { id: 'todo', label: 'Checklist', insert: '- [ ] ' },
  { id: 'quote', label: 'Quote', insert: '> ' },
  { id: 'code', label: 'Code block', insert: '```\n\n```', caretBack: 4 },
  { id: 'divider', label: 'Divider', insert: '---\n' },
  { id: 'link', label: 'Link to note', insert: '[[' }
]

/** The "/query" before the caret, when the "/" starts its line. */
export const getActiveSlashQuery = (
  content: string,
  cursor: number
): { start: number; end: number; query: string } | null => {
  const lineStart = content.lastIndexOf('\n', cursor - 1) + 1
  const match = /^([ \t]*)\/([a-z0-9]{0,20})$/i.exec(content.slice(lineStart, cursor))
  if (!match) return null
  return { start: lineStart + match[1].length, end: cursor, query: match[2] }
}

export const filterSlashCommands = (
  query: string,
  commands: SlashCommand[] = SLASH_COMMANDS
): SlashCommand[] => {
  const q = query.toLowerCase()
  return commands.filter(
    (c) => c.id.startsWith(q) || c.label.toLowerCase().split(/\s+/).some((word) => word.startsWith(q))
  )
}

export const applySlashCommand = (
  content: string,
  active: { start: number; end: number },
  command: SlashCommand
): { content: string; cursor: number } => ({
  content: content.slice(0, active.start) + command.insert + content.slice(active.end),
  cursor: active.start + command.insert.length - (command.caretBack ?? 0)
})
