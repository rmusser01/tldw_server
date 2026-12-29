// Numeric character references, not backslashes: the preview's LaTeX
// preprocessor reads "\[ … \]" as display math (see wikilinks.ts).
const escapeCitationText = (value: string): string =>
  value
    .replace(/\s+/g, " ")
    .trim()
    .replace(/[\\[\]*_]/g, (char) => `&#${char.charCodeAt(0)};`)

/** A note body that quotes a document passage and links back to where it came from. */
export const buildExcerptMarkdown = (input: {
  text: string
  docTitle: string
  locLabel: string
  href: string
}): string => {
  const quote = input.text
    .split(/\r?\n/)
    .map((line) => `> ${line}`)
    .join("\n")
  const title = escapeCitationText(input.docTitle)
  const location = escapeCitationText(input.locLabel)
  return `${quote}\n\n— [*${title}* (${location})](${input.href})`
}
