import {
  COMPOSER_SCHEMA_VERSION,
  createEmptyComposerAst,
  DEFAULT_BLOCK_SOURCE,
  type ComposerAst,
  type ComposerNode,
  type ComposerNodeType
} from "./composer-types"

const UNSUPPORTED_JINJA_TOKENS = [
  "{% macro",
  "{% include",
  "{% extends",
  "{% import",
  "{% from",
  "{% block",
  "{% call"
]

const VALID_NODE_TYPES = new Set<ComposerNodeType>([
  "HeaderBlock",
  "IntroSummaryBlock",
  "ItemLoopBlock",
  "GroupSectionBlock",
  "CtaFooterBlock",
  "FinalFlowCheckBlock",
  "RawCodeBlock"
])

const BLOCK_MARKER_REGEX =
  /\{#\s*tldw:block\s+(\{[\s\S]*?\})\s*#\}([\s\S]*?)\{#\s*tldw:endblock\s*#\}/g

const DISABLED_WRAPPER_REGEX = /^\s*\{%\s*if\s+false\s*%\}\r?\n?([\s\S]*?)\r?\n?\{%\s*endif\s*%\}\s*$/

const ITEM_LOOP_PATTERN = /{%\s*for\s+item\s+in\s+items\s*%}[\s\S]*?{%\s*endfor\s*%}/m

const looksLikeHeaderBlock = (source: string): boolean => {
  const trimmed = source.trim()
  return (
    (trimmed.startsWith("#") || trimmed.startsWith("<header") || trimmed.startsWith("<h1")) &&
    trimmed.includes("{{ title }}")
  )
}

const deterministicTypeKey = (type: ComposerNodeType): string =>
  type
    .replace(/Block$/, "")
    .replace(/([a-z0-9])([A-Z])/g, "$1-$2")
    .toLowerCase()

const createDeterministicNode = (
  type: ComposerNodeType,
  source: string,
  counters: Record<string, number>
): ComposerNode => {
  const key = deterministicTypeKey(type)
  counters[key] = (counters[key] || 0) + 1
  return {
    id: `${key}-${counters[key]}`,
    type,
    source: source.trim(),
    enabled: true
  }
}

const rawCodeNode = (source: string, counters: Record<string, number>): ComposerNode =>
  createDeterministicNode("RawCodeBlock", source, counters)

const headerOrRawNode = (source: string, counters: Record<string, number>): ComposerNode =>
  looksLikeHeaderBlock(source)
    ? createDeterministicNode("HeaderBlock", source, counters)
    : rawCodeNode(source, counters)

const parseMarkedBlocks = (
  content: string,
  counters: Record<string, number>
): ComposerNode[] | null => {
  BLOCK_MARKER_REGEX.lastIndex = 0
  const matches = Array.from(content.matchAll(BLOCK_MARKER_REGEX))
  if (matches.length === 0) return null

  const nodes: ComposerNode[] = []
  let cursor = 0

  for (const match of matches) {
    const matchIndex = match.index ?? 0
    const before = content.slice(cursor, matchIndex).trim()
    if (before) {
      nodes.push(rawCodeNode(before, counters))
    }

    const rawMeta = match[1]
    const rawBody = match[2] ?? ""
    let parsedMeta: Record<string, unknown> | null = null
    try {
      const candidate = JSON.parse(rawMeta)
      if (candidate && typeof candidate === "object" && !Array.isArray(candidate)) {
        parsedMeta = candidate as Record<string, unknown>
      }
    } catch {
      parsedMeta = null
    }

    const parsedType =
      typeof parsedMeta?.type === "string" &&
      VALID_NODE_TYPES.has(parsedMeta.type as ComposerNodeType)
        ? (parsedMeta.type as ComposerNodeType)
        : "RawCodeBlock"

    const enabled = parsedMeta?.enabled !== false
    let body = rawBody.replace(/^\r?\n/, "").replace(/\r?\n$/, "")
    if (!enabled) {
      const unwrapped = DISABLED_WRAPPER_REGEX.exec(body)
      if (unwrapped) {
        body = unwrapped[1]
      }
    }

    const key = deterministicTypeKey(parsedType)
    counters[key] = (counters[key] || 0) + 1
    const id =
      typeof parsedMeta?.id === "string" && parsedMeta.id.trim().length > 0
        ? parsedMeta.id.trim()
        : `${key}-${counters[key]}`

    const config =
      parsedMeta?.config &&
      typeof parsedMeta.config === "object" &&
      !Array.isArray(parsedMeta.config)
        ? (parsedMeta.config as Record<string, unknown>)
        : undefined

    const node: ComposerNode = {
      id,
      type: parsedType,
      source: body.trim(),
      enabled
    }
    if (config && Object.keys(config).length > 0) {
      node.config = config
    }

    nodes.push(node)
    cursor = matchIndex + match[0].length
  }

  const trailing = content.slice(cursor).trim()
  if (trailing) {
    nodes.push(rawCodeNode(trailing, counters))
  }

  return nodes
}

export const parseTemplateToComposerAst = (content: string): ComposerAst => {
  const normalized = String(content || "").trim()
  const idCounters: Record<string, number> = {}
  if (!normalized) {
    return createEmptyComposerAst()
  }

  const markedNodes = parseMarkedBlocks(normalized, idCounters)
  if (markedNodes) {
    return {
      schema_version: COMPOSER_SCHEMA_VERSION,
      nodes: markedNodes
    }
  }

  if (UNSUPPORTED_JINJA_TOKENS.some((token) => normalized.includes(token))) {
    return {
      schema_version: COMPOSER_SCHEMA_VERSION,
      nodes: [rawCodeNode(normalized, idCounters)]
    }
  }

  const loopMatch = ITEM_LOOP_PATTERN.exec(normalized)
  if (!loopMatch) {
    return {
      schema_version: COMPOSER_SCHEMA_VERSION,
      nodes: [headerOrRawNode(normalized, idCounters)]
    }
  }

  const prefix = normalized.slice(0, loopMatch.index).trim()
  const loopSourceRaw = loopMatch[0]
  const loopSource = loopSourceRaw.trim()
  const suffix = normalized.slice(loopMatch.index + loopSourceRaw.length).trim()
  const nodes: ComposerNode[] = []

  if (prefix) {
    nodes.push(headerOrRawNode(prefix, idCounters))
  }
  nodes.push(createDeterministicNode("ItemLoopBlock", loopSource, idCounters))
  if (suffix) {
    nodes.push(headerOrRawNode(suffix, idCounters))
  }

  return {
    schema_version: COMPOSER_SCHEMA_VERSION,
    nodes
  }
}

const serializeNodeMarker = (node: ComposerNode): string => {
  const meta: Record<string, unknown> = {
    id: node.id,
    type: node.type,
    enabled: node.enabled !== false
  }
  if (node.config && Object.keys(node.config).length > 0) {
    meta.config = node.config
  }
  // Escape `#}` inside JSON strings if ever present so Jinja comment stays well-formed
  const safeJson = JSON.stringify(meta).replace(/#\}/g, "#\\u007d")
  return `{# tldw:block ${safeJson} #}`
}

export const compileComposerAstToTemplate = (ast: ComposerAst): string => {
  const nodes = Array.isArray(ast?.nodes) ? ast.nodes : []
  const parts: string[] = []

  for (const node of nodes) {
    if (!node) continue
    const rawSource = String(node.source || "").trim()
    const source = rawSource || DEFAULT_BLOCK_SOURCE[node.type] || ""
    const enabled = node.enabled !== false
    const header = serializeNodeMarker(node)
    const body = enabled
      ? source
      : source
        ? `{% if false %}\n${source}\n{% endif %}`
        : ""
    parts.push(
      body ? `${header}\n${body}\n{# tldw:endblock #}` : `${header}\n{# tldw:endblock #}`
    )
  }

  return parts.join("\n\n").trim()
}

const hashString = (value: string): string => {
  let hash = 2166136261
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(16)
}

export const computeComposerSyncHash = (content: string, ast: ComposerAst): string =>
  hashString(`${content}\n::\n${JSON.stringify(ast)}`)
