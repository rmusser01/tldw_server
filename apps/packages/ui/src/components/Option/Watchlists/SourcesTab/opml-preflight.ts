export type OpmlPreflightStatus =
  | "ready"
  | "duplicate_existing"
  | "duplicate_file"
  | "missing_url"
  | "invalid_url"

export interface OpmlPreflightItem {
  name: string
  url: string
  status: OpmlPreflightStatus
  folder?: string | null
}

export interface OpmlPreflightSummary {
  items: OpmlPreflightItem[]
  folders: string[]
  folderCount: number
  total: number
  ready: number
  duplicateExisting: number
  duplicateFile: number
  missingUrl: number
  invalidUrl: number
  parseError: boolean
}

interface BuildOpmlPreflightOptions {
  existingUrls?: Iterable<string>
}

interface ParsedOutlineEntry {
  name: string
  url: string
  folder: string | null
}

const OUTLINE_TOKEN_REGEX = /<\/outline\s*>|<outline\b([^>]*?)(\/?)>/gi
const ATTRIBUTE_REGEX = /([a-zA-Z_:][\w:.-]*)\s*=\s*(['"])(.*?)\2/g

const asNormalizedKey = (value: string): string => {
  try {
    const parsed = new URL(value.trim())
    parsed.hash = ""
    return parsed.toString()
  } catch {
    return ""
  }
}

const parseOutlineAttributes = (rawAttributes: string): Record<string, string> => {
  const attrs: Record<string, string> = {}
  let match: RegExpExecArray | null = null
  ATTRIBUTE_REGEX.lastIndex = 0
  while ((match = ATTRIBUTE_REGEX.exec(rawAttributes)) !== null) {
    const key = String(match[1] || "").toLowerCase()
    const value = String(match[3] || "").trim()
    attrs[key] = value
  }
  return attrs
}

const getElementAttrCaseInsensitive = (element: Element, name: string): string => {
  const lower = name.toLowerCase()
  for (let i = 0; i < element.attributes.length; i += 1) {
    const attr = element.attributes[i]
    if (attr && attr.name.toLowerCase() === lower) {
      return attr.value.trim()
    }
  }
  return ""
}

const getChildOutlines = (parent: Element): Element[] => {
  const children: Element[] = []
  for (let i = 0; i < parent.children.length; i += 1) {
    const child = parent.children[i]
    if (child && child.tagName.toLowerCase() === "outline") {
      children.push(child)
    }
  }
  return children
}

const sanitizeBareAmpersands = (rawXml: string): string =>
  rawXml.replace(/&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)/g, "&amp;")

const tryParseWithDomParser = (
  rawOpml: string
): { entries: ParsedOutlineEntry[]; folders: string[]; foundOutline: boolean } | null => {
  if (typeof DOMParser === "undefined") return null

  const parseAttempt = (xmlText: string): Document | null => {
    try {
      const parser = new DOMParser()
      const doc = parser.parseFromString(xmlText, "text/xml")
      if (doc.getElementsByTagName("parsererror").length > 0) return null
      return doc
    } catch {
      return null
    }
  }

  const doc = parseAttempt(rawOpml) ?? parseAttempt(sanitizeBareAmpersands(rawOpml))
  if (!doc) return null

  const body = doc.getElementsByTagName("body")[0] ?? doc.documentElement
  if (!body) return null

  const entries: ParsedOutlineEntry[] = []
  const folderSet = new Set<string>()
  let foundOutline = false

  const walk = (container: Element, currentFolder: string | null) => {
    const outlines = getChildOutlines(container)
    for (const outline of outlines) {
      foundOutline = true
      const rawUrl = getElementAttrCaseInsensitive(outline, "xmlUrl")
      const label =
        getElementAttrCaseInsensitive(outline, "title") ||
        getElementAttrCaseInsensitive(outline, "text") ||
        rawUrl ||
        "Untitled"
      const childOutlines = getChildOutlines(outline)

      if (!rawUrl && childOutlines.length > 0) {
        const folderName =
          getElementAttrCaseInsensitive(outline, "title") ||
          getElementAttrCaseInsensitive(outline, "text") ||
          ""
        if (folderName) folderSet.add(folderName)
        walk(outline, folderName || currentFolder)
        continue
      }

      entries.push({
        name: label,
        url: rawUrl,
        folder: currentFolder
      })

      if (childOutlines.length > 0) {
        walk(outline, currentFolder)
      }
    }
  }

  walk(body, null)

  return {
    entries,
    folders: Array.from(folderSet),
    foundOutline
  }
}

const parseWithFallbackScanner = (
  rawOpml: string
): { entries: ParsedOutlineEntry[]; folders: string[]; foundOutline: boolean } => {
  type PendingNode = {
    name: string
    url: string
    folder: string | null
    hasChildOutline: boolean
  }

  const entries: ParsedOutlineEntry[] = []
  const folderSet = new Set<string>()
  const stack: PendingNode[] = []
  let foundOutline = false

  const activeFolder = (): string | null => {
    for (let i = stack.length - 1; i >= 0; i -= 1) {
      if (!stack[i].url && stack[i].name) return stack[i].name
    }
    return null
  }

  OUTLINE_TOKEN_REGEX.lastIndex = 0
  let match: RegExpExecArray | null = null
  while ((match = OUTLINE_TOKEN_REGEX.exec(rawOpml)) !== null) {
    const token = match[0]
    if (token.startsWith("</")) {
      const closed = stack.pop()
      if (closed) {
        if (!closed.url && closed.hasChildOutline) {
          if (closed.name) folderSet.add(closed.name)
        } else {
          entries.push({
            name: closed.name || closed.url || "Untitled",
            url: closed.url,
            folder: closed.folder
          })
        }
      }
      continue
    }

    foundOutline = true
    if (stack.length > 0) {
      stack[stack.length - 1].hasChildOutline = true
    }

    const attrs = parseOutlineAttributes(String(match[1] || ""))
    const isSelfClosing = match[2] === "/"
    const rawUrl = String(attrs.xmlurl || "").trim()
    const rawName = String(attrs.title || attrs.text || "").trim()
    const folder = activeFolder()

    if (isSelfClosing) {
      entries.push({
        name: rawName || rawUrl || "Untitled",
        url: rawUrl,
        folder
      })
    } else {
      stack.push({
        name: rawName,
        url: rawUrl,
        folder,
        hasChildOutline: false
      })
    }
  }

  while (stack.length > 0) {
    const unclosed = stack.pop()!
    if (!unclosed.url && unclosed.hasChildOutline) {
      if (unclosed.name) folderSet.add(unclosed.name)
    } else {
      entries.push({
        name: unclosed.name || unclosed.url || "Untitled",
        url: unclosed.url,
        folder: unclosed.folder
      })
    }
  }

  return {
    entries,
    folders: Array.from(folderSet),
    foundOutline
  }
}

export const buildOpmlPreflightSummary = (
  rawOpml: string,
  options: BuildOpmlPreflightOptions = {}
): OpmlPreflightSummary => {
  const existingSet = new Set<string>()
  for (const existingUrl of options.existingUrls || []) {
    const normalized = asNormalizedKey(existingUrl)
    if (normalized) existingSet.add(normalized)
  }

  const parsed = tryParseWithDomParser(rawOpml) ?? parseWithFallbackScanner(rawOpml)
  const items: OpmlPreflightItem[] = []
  const seenInFile = new Set<string>()
  let parseError = false

  for (const entry of parsed.entries) {
    const rawUrl = entry.url.trim()
    const label = entry.name || rawUrl || "Untitled"

    if (!rawUrl) {
      items.push({ name: label, url: "", status: "missing_url", folder: entry.folder })
      continue
    }

    const normalized = asNormalizedKey(rawUrl)
    if (!normalized) {
      items.push({ name: label, url: rawUrl, status: "invalid_url", folder: entry.folder })
      continue
    }

    if (existingSet.has(normalized)) {
      items.push({ name: label, url: rawUrl, status: "duplicate_existing", folder: entry.folder })
      continue
    }

    if (seenInFile.has(normalized)) {
      items.push({ name: label, url: rawUrl, status: "duplicate_file", folder: entry.folder })
      continue
    }

    seenInFile.add(normalized)
    items.push({ name: label, url: rawUrl, status: "ready", folder: entry.folder })
  }

  if (!parsed.foundOutline && rawOpml.trim().length > 0) {
    parseError = true
  }

  const ready = items.filter((item) => item.status === "ready").length
  const duplicateExisting = items.filter((item) => item.status === "duplicate_existing").length
  const duplicateFile = items.filter((item) => item.status === "duplicate_file").length
  const missingUrl = items.filter((item) => item.status === "missing_url").length
  const invalidUrl = items.filter((item) => item.status === "invalid_url").length

  return {
    items,
    folders: parsed.folders,
    folderCount: parsed.folders.length,
    total: items.length,
    ready,
    duplicateExisting,
    duplicateFile,
    missingUrl,
    invalidUrl,
    parseError
  }
}
