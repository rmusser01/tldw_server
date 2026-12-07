export type ComposerNodeType =
  | "HeaderBlock"
  | "IntroSummaryBlock"
  | "ItemLoopBlock"
  | "GroupSectionBlock"
  | "CtaFooterBlock"
  | "FinalFlowCheckBlock"
  | "RawCodeBlock"

export interface ComposerNode {
  id: string
  type: ComposerNodeType
  source: string
  enabled?: boolean
  config?: Record<string, unknown>
}

export interface ComposerAst {
  schema_version: string
  nodes: ComposerNode[]
}

export interface ComposerBlockDefinition {
  type: ComposerNodeType
  label: string
}

export const COMPOSER_SCHEMA_VERSION = "1.0.0"

export const CORE_BLOCK_DEFINITIONS: ComposerBlockDefinition[] = [
  { type: "HeaderBlock", label: "Header" },
  { type: "IntroSummaryBlock", label: "Intro Summary" },
  { type: "ItemLoopBlock", label: "Item Loop" },
  { type: "GroupSectionBlock", label: "Group Section" },
  { type: "CtaFooterBlock", label: "CTA Footer" },
  { type: "FinalFlowCheckBlock", label: "Final Flow Check" }
]

export const COMPOSER_BLOCK_LABELS: Record<ComposerNodeType, string> = {
  HeaderBlock: "Header",
  IntroSummaryBlock: "Intro Summary",
  ItemLoopBlock: "Item Loop",
  GroupSectionBlock: "Group Section",
  CtaFooterBlock: "CTA Footer",
  FinalFlowCheckBlock: "Final Flow Check",
  RawCodeBlock: "Raw Code"
}

export const getComposerBlockLabel = (type: ComposerNodeType): string =>
  COMPOSER_BLOCK_LABELS[type] ?? type

export const DEFAULT_BLOCK_SOURCE: Record<ComposerNodeType, string> = {
  HeaderBlock: "# {{ title }}",
  IntroSummaryBlock: "{% if has_briefing_summary %}\n{{ briefing_summary }}\n{% endif %}",
  ItemLoopBlock:
    "{% for item in items %}\n## {{ item.title }}\n{{ item.summary or item.llm_summary or '' }}\n{% endfor %}",
  GroupSectionBlock:
    "{% for group in groups %}\n## {{ group.name }}\n{% for item in group.items %}\n- {{ item.title }}\n{% endfor %}\n{% endfor %}",
  CtaFooterBlock: "For feedback or requests, reply to this newsletter.",
  FinalFlowCheckBlock: "{# final flow-check placeholder #}",
  RawCodeBlock: ""
}

export const DEFAULT_HTML_BLOCK_SOURCE: Record<ComposerNodeType, string> = {
  HeaderBlock: "<header>\n  <h1>{{ title }}</h1>\n  <p>Generated: {{ generated_at }}</p>\n</header>",
  IntroSummaryBlock:
    "{% if has_briefing_summary %}\n<section class=\"intro\">\n  <p>{{ briefing_summary }}</p>\n</section>\n{% endif %}",
  ItemLoopBlock:
    "{% for item in items %}\n<article class=\"item\">\n  <h2><a href=\"{{ item.url }}\">{{ item.title }}</a></h2>\n  <p>{{ item.summary or item.llm_summary or '' }}</p>\n</article>\n{% endfor %}",
  GroupSectionBlock:
    "{% for group in groups %}\n<section class=\"group\">\n  <h2>{{ group.name }}</h2>\n  <ul>\n  {% for item in group.items %}\n    <li><a href=\"{{ item.url }}\">{{ item.title }}</a></li>\n  {% endfor %}\n  </ul>\n</section>\n{% endfor %}",
  CtaFooterBlock: "<footer>\n  <p>For feedback or requests, reply to this briefing.</p>\n</footer>",
  FinalFlowCheckBlock: "{# final flow-check placeholder #}",
  RawCodeBlock: ""
}

export const getDefaultBlockSource = (
  type: ComposerNodeType,
  format: "md" | "html" = "md"
): string => (format === "html" ? DEFAULT_HTML_BLOCK_SOURCE[type] : DEFAULT_BLOCK_SOURCE[type])

const normalizeIdPrefix = (prefix: string): string => {
  const cleaned = String(prefix || "block")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
  return cleaned || "block"
}

let fallbackNodeSeed = 0

const createRandomNodeSuffix = (): string => {
  const cryptoApi = globalThis.crypto
  if (cryptoApi && typeof cryptoApi.randomUUID === "function") {
    return cryptoApi.randomUUID().replace(/-/g, "").slice(0, 12)
  }
  fallbackNodeSeed += 1
  return `${Date.now().toString(36)}${fallbackNodeSeed.toString(36)}`
}

export const createComposerNodeId = (prefix = "block", existingIds?: Iterable<string>): string => {
  const normalizedPrefix = normalizeIdPrefix(prefix)
  const existing = new Set(existingIds ?? [])
  let candidate = `${normalizedPrefix}-${createRandomNodeSuffix()}`
  while (existing.has(candidate)) {
    candidate = `${normalizedPrefix}-${createRandomNodeSuffix()}`
  }
  return candidate
}

export const createComposerNode = (
  type: ComposerNodeType,
  source?: string,
  existingIds?: Iterable<string>,
  format: "md" | "html" = "md"
): ComposerNode => ({
  id: createComposerNodeId(type.replace(/Block$/, "").toLowerCase(), existingIds),
  type,
  source: typeof source === "string" ? source : getDefaultBlockSource(type, format),
  enabled: true
})

export const createEmptyComposerAst = (): ComposerAst => ({
  schema_version: COMPOSER_SCHEMA_VERSION,
  nodes: []
})

export const isPromptCapableBlock = (type: ComposerNodeType): boolean =>
  type !== "HeaderBlock" && type !== "RawCodeBlock" && type !== "FinalFlowCheckBlock"
