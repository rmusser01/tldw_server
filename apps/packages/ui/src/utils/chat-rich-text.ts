import DOMPurify from "dompurify"
import { Marked } from "marked"
import markedKatexExtension from "./marked/katex"

import type { ChatRichTextMode } from "@/types/chat-settings"

export const CHAT_RICH_TEXT_MODE_VALUES: readonly ChatRichTextMode[] = [
  "safe_markdown",
  "st_compat"
] as const

const stCompatMarked = new Marked({
  gfm: true,
  breaks: true
})
stCompatMarked.use(markedKatexExtension({ throwOnError: false }))

const FORBID_TAGS = [
  "script",
  "style",
  "iframe",
  "object",
  "embed",
  "link",
  "meta",
  "base",
  "form",
  "input",
  "button",
  "textarea",
  "select"
]

const FORBID_ATTR = ["style", "srcset"]
const ALLOWED_PROTOCOLS = new Set(["http", "https", "mailto", "tel", "blob"])
const DATA_IMAGE_RE = /^data:image\/(png|jpeg|jpg|gif|webp|svg\+xml);base64,[a-z0-9+/=\s]+$/i
const BLOCK_SPOILER_RE = /\[spoiler\]([\s\S]*?)\[\/spoiler\]/gi
const INLINE_SPOILER_RE = /\|\|([^|\n][\s\S]*?)\|\|/g

let hooksInstalled = false

const normalizeProtocol = (value: string): string | null => {
  const protocolMatch = value.match(/^([a-zA-Z][a-zA-Z0-9+.-]*):/)
  if (!protocolMatch) return null
  return String(protocolMatch[1] || "").toLowerCase()
}

const isExternalUrl = (value: string): boolean =>
  /^https?:\/\//i.test(value) || /^\/\/[^/]/.test(value)

const isAllowedUrlValue = (value: string, attrName: string): boolean => {
  const trimmed = String(value || "").trim()
  if (!trimmed) return true
  if (trimmed.startsWith("#")) return true
  if (/^(\/|\.\.?\/)/.test(trimmed)) return true
  if (trimmed.startsWith("//")) return false

  const protocol = normalizeProtocol(trimmed)
  if (!protocol) return false

  if (protocol === "data") {
    return attrName === "src" && DATA_IMAGE_RE.test(trimmed)
  }

  return ALLOWED_PROTOCOLS.has(protocol)
}

const installDomPurifyHooks = () => {
  if (hooksInstalled) return

  DOMPurify.addHook("uponSanitizeAttribute", (_node, data) => {
    const attrName = String(data.attrName || "").toLowerCase()
    if (!attrName) return

    if (attrName.startsWith("on")) {
      data.keepAttr = false
      return
    }

    if (attrName === "style" || attrName === "srcset") {
      data.keepAttr = false
      return
    }

    if ((attrName === "href" || attrName === "src") && !isAllowedUrlValue(String(data.attrValue || ""), attrName)) {
      data.keepAttr = false
      return
    }
  })

  hooksInstalled = true
}

const applySpoilerTransforms = (input: string): string => {
  const withBlockSpoilers = input.replace(
    BLOCK_SPOILER_RE,
    (_match, content: string) =>
      `<details class="st-spoiler"><summary>Spoiler</summary>\n${content}\n</details>`
  )

  return withBlockSpoilers.replace(
    INLINE_SPOILER_RE,
    (_match, content: string) => `<span class="st-inline-spoiler">${content}</span>`
  )
}

export const preprocessStCompatMarkdown = (markdown: string): string => {
  const text = String(markdown || "").replace(/\r\n?/g, "\n")
  if (!/\|\||\[spoiler\]/i.test(text)) return text

  // Marked strips quote prefixes and list indentation from nested code tokens.
  // Tag potential spoiler delimiters in a lexer-only copy so we can mask their
  // original positions even when a token's raw text is no longer contiguous.
  const delimiters = /\|\||\[\/?spoiler\]/gi
  const tagged = text.replaceAll("\uE000", "\uE001").replace(
    delimiters,
    (delimiter, offset: number) => `${delimiter}\uE000${offset}\uE000`
  )
  const protectedOffsets = new Set<number>()
  stCompatMarked.walkTokens(stCompatMarked.lexer(tagged), token => {
    if (token.type !== "code" && token.type !== "codespan") return
    for (const match of token.raw.matchAll(/\uE000(\d+)\uE000/g)) protectedOffsets.add(Number(match[1]))
  })

  const literals: string[] = []
  // Escape user-supplied placeholders alongside the protected delimiters.
  const masked = text.replace(/\uE000|\|\||\[\/?spoiler\]/gi, (delimiter, offset: number) => {
    if (delimiter !== "\uE000" && !protectedOffsets.has(offset)) return delimiter
    literals.push(delimiter)
    return "\uE000"
  })
  let index = 0
  return applySpoilerTransforms(masked).replaceAll("\uE000", () => literals[index++])
}

export const normalizeChatRichTextMode = (
  value: unknown,
  fallback: ChatRichTextMode = "safe_markdown"
): ChatRichTextMode => {
  if (value === "safe_markdown" || value === "st_compat") {
    return value
  }
  return fallback
}

export const sanitizeChatRichHtml = (html: string): string => {
  installDomPurifyHooks()
  return DOMPurify.sanitize(String(html || ""), {
    FORBID_TAGS,
    FORBID_ATTR,
    ALLOW_UNKNOWN_PROTOCOLS: false,
    KEEP_CONTENT: true
  })
}

// Each turn has an h2. Keep the authored hierarchy without skipping levels
// when a reply starts at ## or jumps from, for example, # to ####.
export const createChatHeadingOutline = () => {
  const ranks: number[] = []
  return (rank: number) => {
    while (ranks.length && ranks[ranks.length - 1] >= rank) ranks.pop()
    ranks.push(rank)
    return Math.min(6, 2 + ranks.length)
  }
}

export const prepareChatRichHtmlForDisplay = (
  html: string,
  allowExternalImages: boolean,
  nestHeadings = false,
  headingOffset = 0
): string => {
  const raw = String(html || "")
  if (typeof DOMParser === "undefined") return raw

  const doc = new DOMParser().parseFromString(raw, "text/html")

  for (const link of Array.from(doc.querySelectorAll("a"))) {
    const href = String(link.getAttribute("href") || "").trim()
    if (!href) continue
    if (isExternalUrl(href)) {
      link.setAttribute("target", "_blank")
      link.setAttribute("rel", "noopener noreferrer")
    }
  }

  for (const img of Array.from(doc.querySelectorAll("img"))) {
    const src = String(img.getAttribute("src") || "").trim()
    if (!src) {
      img.remove()
      continue
    }

    if (!allowExternalImages && isExternalUrl(src)) {
      const alt = String(img.getAttribute("alt") || "").trim()
      const wrapper = doc.createElement("span")
      wrapper.className = "st-external-image-blocked"
      wrapper.textContent = alt ? `Image: ${alt} (external image blocked)` : "External image blocked"

      const spacer = doc.createTextNode(" ")
      const openLink = doc.createElement("a")
      openLink.setAttribute("href", src)
      openLink.setAttribute("target", "_blank")
      openLink.setAttribute("rel", "noopener noreferrer")
      openLink.textContent = "Open"

      wrapper.appendChild(spacer)
      wrapper.appendChild(openLink)
      img.replaceWith(wrapper)
      continue
    }

    img.setAttribute("loading", "lazy")
    img.setAttribute("referrerpolicy", "no-referrer")
    img.classList.add("rounded-md", "border", "border-border")
  }

  if (nestHeadings || headingOffset) {
    const nextHeading = nestHeadings ? createChatHeadingOutline() : undefined
    for (const heading of doc.querySelectorAll('h1,h2,h3,h4,h5,h6,[role="heading" i]')) {
      const tag = heading.localName
      const native = /^h[1-6]$/.test(tag)
      const level = native ? Number(tag[1]) : Number(heading.getAttribute("aria-level"))
      // ARIA headings default to level two when the author omits a valid level.
      const rank = Number.isInteger(level) && level > 0 ? level : 2
      const nestedRank = nextHeading?.(rank) ?? rank
      const displayRank = Math.min(6, nestedRank + headingOffset)
      if (!native) {
        heading.setAttribute("aria-level", String(displayRank))
        continue
      }

      heading.removeAttribute("aria-level")
      if (displayRank === rank) continue
      const nested = doc.createElement(`h${displayRank}`)
      for (const { name, value } of heading.attributes) {
        nested.setAttribute(name, value)
      }
      if (nestedRank !== rank) nested.dataset.chatMarkdownHeading = tag
      nested.append(...heading.childNodes)
      heading.replaceWith(nested)
    }
  }

  return doc.body.innerHTML
}

export const renderStCompatMarkdownToHtml = (
  markdown: string,
  allowExternalImages: boolean,
  nestHeadings = false,
  headingOffset = 0
): string => {
  const preprocessed = preprocessStCompatMarkdown(String(markdown || ""))
  const rawRendered = stCompatMarked.parse(preprocessed)
  const renderedHtml =
    typeof rawRendered === "string" ? rawRendered : String(preprocessed)
  const safeHtml = sanitizeChatRichHtml(renderedHtml)
  return prepareChatRichHtmlForDisplay(safeHtml, allowExternalImages, nestHeadings, headingOffset)
}
