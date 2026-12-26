import "katex/dist/katex.min.css"

import remarkGfm from "remark-gfm"
import remarkMath from "remark-math"
import ReactMarkdown, {
  type Components,
  type ExtraProps
} from "react-markdown"
import rehypeKatex from "rehype-katex"
import { Highlight, type PrismTheme } from "prism-react-renderer"

import "property-information"
import React from "react"
import { createPortal } from "react-dom"
import { CodeBlock } from "./CodeBlock"
import { CODE_BLOCK_GROUP_CLASS, CodeBlockToolbar } from "./CodeBlockToolbar"
import { TableBlock } from "./TableBlock"
import { ManagedMarkdownImage } from "./ManagedMarkdownImage"
import {
  acquireNoteAttachmentObjectUrl,
  parseNoteAttachmentPath,
  releaseNoteAttachmentObjectUrl
} from "@/services/note-attachment-images"
import { MermaidDiagramBlock } from "./MermaidDiagramBlock"
import { preprocessLaTeX } from "@/utils/latex"
import { useStorage } from "@plasmohq/storage/hook"
import { highlightText } from "@/utils/text-highlight"
import {
  DEFAULT_CHAT_SETTINGS,
  type ChatRichTextMode
} from "@/types/chat-settings"
import { normalizeLanguage, resolveTheme, safeLanguage } from "@/utils/code-theme"
import {
  createChatHeadingOutline,
  normalizeChatRichTextMode,
  renderStCompatMarkdownToHtml
} from "@/utils/chat-rich-text"
import {
  normalizeChatRichTextColor,
  normalizeChatRichTextFont,
  resolveChatRichTextStyleCssVars
} from "@/utils/chat-rich-text-style"

const RICH_TEXT_ELEMENT_STYLE_CLASS =
  "[&_em]:[color:var(--rt-italic-color)] [&_em]:[font-family:var(--rt-italic-font)] [&_strong]:[color:var(--rt-bold-color)] [&_strong]:[font-family:var(--rt-bold-font)] [&_blockquote]:[color:var(--rt-quote-text-color)] [&_blockquote]:[font-family:var(--rt-quote-font)] [&_blockquote]:[border-left-color:var(--rt-quote-border-color)] [&_blockquote]:[background-color:var(--rt-quote-bg-color)] [&_blockquote]:border-l-4 [&_blockquote]:rounded-md [&_blockquote]:px-3 [&_blockquote]:py-2"

/**
 * Inline code reads as code: a monospace pill. `not-prose` opts it out of
 * Tailwind Typography's `.prose code` styles, which add literal backticks
 * before and after the text and make it bold.
 */
const INLINE_CODE_CLASSES =
  "not-prose rounded bg-surface2 px-1 py-0.5 font-mono text-[0.9em] font-normal"

const MANAGED_ASSET_MARKER = "flashcard-asset://"
// react-markdown 10 does not memoize: it rebuilds its unified processor and
// re-parses the message on every render, whatever these identities are. The
// `Markdown` export is wrapped in React.memo so unchanged messages skip that.
const REMARK_PLUGINS = [remarkGfm, remarkMath]
type MarkdownParent = Pick<NonNullable<ExtraProps["node"]>, "children">

// Compute the outline in document order before React renders any headings.
const rehypeChatHeadings = () => (tree: MarkdownParent) => {
  const nextHeading = createChatHeadingOutline()
  const visit = (parent: MarkdownParent) => {
    for (const child of parent.children) {
      if (child.type !== "element") continue
      if (/^h[1-6]$/.test(child.tagName)) {
        const original = child.tagName
        child.tagName = `h${nextHeading(Number(original[1]))}`
        if (original !== child.tagName) {
          child.properties["data-chat-markdown-heading"] = original
        }
      }
      visit(child)
    }
  }
  visit(tree)
}

const REHYPE_PLUGINS = [rehypeKatex]
const CHAT_REHYPE_PLUGINS = [rehypeChatHeadings, rehypeKatex]
const SAFE_URL_PROTOCOL = /^(https?:|mailto:|tel:|blob:)/i
const DATA_IMAGE_URL_PROTOCOL = /^data:image\//i
const FENCE_START = /^(\s*)(`{3,}|~{3,})([^\n]*)$/
const FENCE_CLOSE = /^\s*(`{3,}|~{3,})\s*$/
const INDENTED_CODE_LINE = /^(?: {4}|\t)\s*\S/

// Reasoning renders Markdown through a nested component with no heading prop.
const MarkdownHeadingOffsetContext = React.createContext(0)
export const MarkdownHeadingScope = ({
  value,
  children
}: {
  value: number
  children: React.ReactNode
}) => (
  <MarkdownHeadingOffsetContext.Provider value={value}>
    {children}
  </MarkdownHeadingOffsetContext.Provider>
)

type ClosedMermaidFenceSource = {
  blockIndex: number
  closingLine: number
  openingLine: number
  source: string
}

const isManagedAssetReference = (url: string): boolean =>
  String(url || "").startsWith(MANAGED_ASSET_MARKER)

const parseManagedAssetReference = (url: string): string | null => {
  if (!isManagedAssetReference(url)) return null
  const assetUuid = String(url || "").slice(MANAGED_ASSET_MARKER.length).trim()
  return assetUuid || null
}

const transformMarkdownUrl = (url: string): string => {
  const normalizedUrl = String(url || "").trim()
  if (!normalizedUrl) return ""
  if (isManagedAssetReference(normalizedUrl)) return normalizedUrl
  if (DATA_IMAGE_URL_PROTOCOL.test(normalizedUrl)) return normalizedUrl
  if (
    normalizedUrl.startsWith("#") ||
    normalizedUrl.startsWith("/") ||
    normalizedUrl.startsWith("./") ||
    normalizedUrl.startsWith("../")
  ) {
    return normalizedUrl
  }
  if (SAFE_URL_PROTOCOL.test(normalizedUrl)) return normalizedUrl
  if (!/^[a-z][a-z0-9+.-]*:/i.test(normalizedUrl)) return normalizedUrl
  return ""
}

const getFenceLanguage = (infoString: string): string =>
  infoString.trim().split(/\s+/)[0]?.toLowerCase() || ""

const isIndentedCodeLine = (line: string): boolean =>
  INDENTED_CODE_LINE.test(line)

const findIndentedCodeBlockEnd = (lines: string[], startIndex: number): number => {
  let endIndex = startIndex

  for (let index = startIndex + 1; index < lines.length; index += 1) {
    const line = lines[index]
    if (line.trim() === "" || isIndentedCodeLine(line)) {
      endIndex = index
      continue
    }
    break
  }

  return endIndex
}

const collectClosedMermaidFenceSources = (
  markdown: string
): ClosedMermaidFenceSource[] => {
  const lines = markdown.replace(/\r\n?/g, "\n").split("\n")
  const sources: ClosedMermaidFenceSource[] = []
  let codeBlockIndex = 0

  for (let index = 0; index < lines.length; index += 1) {
    const startMatch = FENCE_START.exec(lines[index])
    if (!startMatch) {
      if (isIndentedCodeLine(lines[index])) {
        codeBlockIndex += 1
        index = findIndentedCodeBlockEnd(lines, index)
      }
      continue
    }

    const openingFence = startMatch[2]
    const fenceMarker = openingFence[0]
    const fenceLength = openingFence.length
    const language = getFenceLanguage(startMatch[3] || "")
    const sourceStartIndex = index + 1

    for (let closeIndex = sourceStartIndex; closeIndex < lines.length; closeIndex += 1) {
      const closeMatch = FENCE_CLOSE.exec(lines[closeIndex])
      const closingFence = closeMatch?.[1]
      if (
        !closingFence ||
        closingFence[0] !== fenceMarker ||
        closingFence.length < fenceLength
      ) {
        continue
      }

      if (language === "mermaid") {
        sources.push({
          blockIndex: codeBlockIndex,
          closingLine: closeIndex + 1,
          openingLine: index + 1,
          source: lines
            .slice(sourceStartIndex, closeIndex)
            .join("\n")
            .replace(/\n$/, "")
        })
      }
      codeBlockIndex += 1
      index = closeIndex
      break
    }
  }

  return sources
}

export type MarkdownVariant = "message" | "document" | "compact"

type CompatibilityBlock = { host: HTMLDivElement; source: HTMLTableElement | HTMLPreElement }

function collectCompatibilityBlocks(root: HTMLDivElement, previous: CompatibilityBlock[]): CompatibilityBlock[] {
  for (const code of root.querySelectorAll("code")) {
    if (!code.closest("pre")) code.classList.add(...INLINE_CODE_CLASSES.split(" "))
  }
  const blocks: CompatibilityBlock[] = []
  for (const source of root.querySelectorAll<HTMLTableElement | HTMLPreElement>("table, pre")) {
    if (source.parentElement?.closest("table, pre")) continue
    if (source instanceof HTMLPreElement) {
      // Keep authored HTML with additional elements or formatting intact.
      const code = source.firstElementChild
      if (source.childNodes.length !== 1 || code?.localName !== "code" || code.childElementCount) continue
    }
    // A block keeps its host while it is written, so focus survives, and an unchanged one
    // also keeps its source, so its copy and layout state survive streaming.
    const earlier = previous[blocks.length]
    const block = earlier?.source.isEqualNode(source)
      ? earlier
      : { host: earlier?.host ?? root.ownerDocument.createElement("div"), source }
    source.replaceWith(block.host)
    blocks.push(block)
  }
  return blocks
}

function CompatibilityMarkdown({
  html, enableTableArtifactActions, className, style
}: {
  html: string
  enableTableArtifactActions: boolean
  className: string
  style: React.CSSProperties
}) {
  const markup = React.useMemo(() => ({ __html: html }), [html])
  const [blocks, setBlocks] = React.useState<CompatibilityBlock[]>([])
  // Restore the sanitized nodes when React detaches and replays the ref.
  const mounted = React.useRef<CompatibilityBlock[]>([])
  const focused = React.useRef<HTMLElement | null>(null)
  const attach = React.useCallback((root: HTMLDivElement | null) => {
    if (!root) {
      // A control loses focus while its block is out of the page.
      const active = document.activeElement
      focused.current = active instanceof HTMLElement && mounted.current.some(({ host }) => host.contains(active))
        ? active : null
      mounted.current.forEach(({ host, source }) => host.replaceWith(source))
      return
    }
    const next = /<(?:code|table)\b/.test(markup.__html) ? collectCompatibilityBlocks(root, mounted.current) : []
    mounted.current = next
    if (focused.current?.isConnected) focused.current.focus({ preventScroll: true })
    focused.current = null
    setBlocks(previous => previous.length || next.length ? next : previous)
  }, [markup])

  let blockIndex = 0
  return (
    <>
      <div
        ref={attach}
        className={className}
        style={style}
        role="region"
        aria-label="Message content"
        dangerouslySetInnerHTML={markup}
      />
      {blocks.map(({ source, host }) => {
        if (source instanceof HTMLTableElement) {
          return createPortal(
            <TableBlock sourceTable={source} enableArtifactAction={enableTableArtifactActions} />,
            host
          )
        }
        const code = source.firstElementChild!
        const rawLanguage = /(?:^|\s)language-(\S+)/.exec(code.className)?.[1] ?? ""
        const value = (code.textContent ?? "").replace(/\n$/, "")
        return createPortal(
          <MarkdownCodeBlock rawLanguage={rawLanguage} value={value} blockIndex={blockIndex++} />,
          host
        )
      })}
    </>
  )
}

function MarkdownContent({
  variant = "message",
  message,
  className = "prose break-words dark:prose-invert prose-p:leading-relaxed prose-pre:p-0 dark:prose-dark",
  searchQuery,
  codeBlockVariant = variant === "compact" ? "compact" : "default",
  allowExternalImages,
  richTextModeOverride,
  headingAnchorIds,
  headingOffset,
  nestHeadings = false,
  enableCodeArtifactActions = true,
  enableTableArtifactActions = true,
  enableMermaidDiagrams = false,
  enableMermaidArtifactActions = false,
  artifactContextId,
}: {
  variant?: MarkdownVariant
  message: string
  className?: string
  searchQuery?: string
  codeBlockVariant?: CodeBlockVariant
  allowExternalImages?: boolean
  richTextModeOverride?: ChatRichTextMode
  headingAnchorIds?: string[]
  headingOffset?: number
  nestHeadings?: boolean
  enableCodeArtifactActions?: boolean
  enableTableArtifactActions?: boolean
  enableMermaidDiagrams?: boolean
  enableMermaidArtifactActions?: boolean
  artifactContextId?: string
}) {
  const inheritedHeadingOffset = React.useContext(MarkdownHeadingOffsetContext)
  const resolvedHeadingOffset = Math.max(
    0,
    Math.min(5, Math.trunc(headingOffset ?? inheritedHeadingOffset) || 0)
  )
  const [checkWideMode] = useStorage("checkWideMode", false)
  const [codeTheme] = useStorage("codeTheme", "auto")
  const [allowExternalImagesSetting] = useStorage(
    "allowExternalImages",
    DEFAULT_CHAT_SETTINGS.allowExternalImages
  )
  const [chatRichTextModeRaw] = useStorage(
    "chatRichTextMode",
    DEFAULT_CHAT_SETTINGS.chatRichTextMode
  )
  const [chatRichItalicColorRaw] = useStorage(
    "chatRichItalicColor",
    DEFAULT_CHAT_SETTINGS.chatRichItalicColor
  )
  const [chatRichItalicFontRaw] = useStorage(
    "chatRichItalicFont",
    DEFAULT_CHAT_SETTINGS.chatRichItalicFont
  )
  const [chatRichBoldColorRaw] = useStorage(
    "chatRichBoldColor",
    DEFAULT_CHAT_SETTINGS.chatRichBoldColor
  )
  const [chatRichBoldFontRaw] = useStorage(
    "chatRichBoldFont",
    DEFAULT_CHAT_SETTINGS.chatRichBoldFont
  )
  const [chatRichQuoteTextColorRaw] = useStorage(
    "chatRichQuoteTextColor",
    DEFAULT_CHAT_SETTINGS.chatRichQuoteTextColor
  )
  const [chatRichQuoteFontRaw] = useStorage(
    "chatRichQuoteFont",
    DEFAULT_CHAT_SETTINGS.chatRichQuoteFont
  )
  const [chatRichQuoteBorderColorRaw] = useStorage(
    "chatRichQuoteBorderColor",
    DEFAULT_CHAT_SETTINGS.chatRichQuoteBorderColor
  )
  const [chatRichQuoteBackgroundColorRaw] = useStorage(
    "chatRichQuoteBackgroundColor",
    DEFAULT_CHAT_SETTINGS.chatRichQuoteBackgroundColor
  )
  const blockIndexRef = React.useRef(0)
  const footnotePrefix = "md-" + React.useId() + "-"
  const headingIndexRef = React.useRef(0)
  // Reset index each render pass to assign sequential indices to code blocks.
  blockIndexRef.current = 0
  headingIndexRef.current = 0
  const resolvedClassName = React.useMemo(() => {
    if (!checkWideMode) return className
    return `${className} max-w-none`
  }, [checkWideMode, className])
  const resolvedAllowExternalImages =
    typeof allowExternalImages === "boolean"
      ? allowExternalImages
      : allowExternalImagesSetting
  const richTextMode = React.useMemo(
    () =>
      normalizeChatRichTextMode(
        richTextModeOverride ?? (variant === "document" ? "safe_markdown" : chatRichTextModeRaw),
        DEFAULT_CHAT_SETTINGS.chatRichTextMode
      ),
    [chatRichTextModeRaw, richTextModeOverride, variant]
  )
  const richTextStyleVars = React.useMemo(
    () =>
      resolveChatRichTextStyleCssVars({
        chatRichItalicColor: normalizeChatRichTextColor(
          chatRichItalicColorRaw,
          DEFAULT_CHAT_SETTINGS.chatRichItalicColor
        ),
        chatRichItalicFont: normalizeChatRichTextFont(
          chatRichItalicFontRaw,
          DEFAULT_CHAT_SETTINGS.chatRichItalicFont
        ),
        chatRichBoldColor: normalizeChatRichTextColor(
          chatRichBoldColorRaw,
          DEFAULT_CHAT_SETTINGS.chatRichBoldColor
        ),
        chatRichBoldFont: normalizeChatRichTextFont(
          chatRichBoldFontRaw,
          DEFAULT_CHAT_SETTINGS.chatRichBoldFont
        ),
        chatRichQuoteTextColor: normalizeChatRichTextColor(
          chatRichQuoteTextColorRaw,
          DEFAULT_CHAT_SETTINGS.chatRichQuoteTextColor
        ),
        chatRichQuoteFont: normalizeChatRichTextFont(
          chatRichQuoteFontRaw,
          DEFAULT_CHAT_SETTINGS.chatRichQuoteFont
        ),
        chatRichQuoteBorderColor: normalizeChatRichTextColor(
          chatRichQuoteBorderColorRaw,
          DEFAULT_CHAT_SETTINGS.chatRichQuoteBorderColor
        ),
        chatRichQuoteBackgroundColor: normalizeChatRichTextColor(
          chatRichQuoteBackgroundColorRaw,
          DEFAULT_CHAT_SETTINGS.chatRichQuoteBackgroundColor
        )
      }),
    [
      chatRichBoldColorRaw,
      chatRichBoldFontRaw,
      chatRichItalicColorRaw,
      chatRichItalicFontRaw,
      chatRichQuoteBackgroundColorRaw,
      chatRichQuoteBorderColorRaw,
      chatRichQuoteFontRaw,
      chatRichQuoteTextColorRaw
    ]
  )
  const processedMessage = React.useMemo(() => preprocessLaTeX(message), [message])
  const stCompatHtml = React.useMemo(() => {
    if (richTextMode !== "st_compat") return ""
    return renderStCompatMarkdownToHtml(
      processedMessage,
      resolvedAllowExternalImages,
      nestHeadings,
      resolvedHeadingOffset
    )
  }, [
    nestHeadings,
    processedMessage,
    resolvedAllowExternalImages,
    resolvedHeadingOffset,
    richTextMode
  ])
  const hasManagedAssetImages = React.useMemo(
    () => processedMessage.includes(MANAGED_ASSET_MARKER),
    [processedMessage]
  )
  const closedMermaidFenceSources = React.useMemo(
    () =>
      enableMermaidDiagrams
        ? collectClosedMermaidFenceSources(processedMessage)
        : [],
    [enableMermaidDiagrams, processedMessage]
  )
  const shouldUseComponentMermaid = closedMermaidFenceSources.length > 0
  const autoCodeTheme = React.useSyncExternalStore(
    subscribeToPageTheme,
    readAutoCodeTheme,
    readAutoCodeTheme
  )
  const renderContext = React.useMemo<MarkdownRenderContextValue>(
    () => ({
      allowExternalImages: resolvedAllowExternalImages,
      artifactContextId,
      autoCodeTheme,
      blockIndexRef,
      closedMermaidFenceSources,
      codeBlockVariant,
      codeTheme,
      enableCodeArtifactActions,
      enableTableArtifactActions,
      enableMermaidArtifactActions,
      enableMermaidDiagrams,
      footnotePrefix,
      headingAnchorIds,
      headingIndexRef,
      headingOffset: resolvedHeadingOffset,
      searchQuery
    }),
    [
      artifactContextId,
      autoCodeTheme,
      closedMermaidFenceSources,
      codeBlockVariant,
      codeTheme,
      enableCodeArtifactActions,
      enableTableArtifactActions,
      enableMermaidArtifactActions,
      enableMermaidDiagrams,
      footnotePrefix,
      headingAnchorIds,
      resolvedAllowExternalImages,
      resolvedHeadingOffset,
      searchQuery
    ]
  )

  if (
    richTextMode === "st_compat" &&
    !hasManagedAssetImages &&
    !shouldUseComponentMermaid
  ) {
    return (
      <MarkdownRenderContext.Provider value={renderContext}>
        <CompatibilityMarkdown
          html={stCompatHtml}
          enableTableArtifactActions={enableTableArtifactActions}
          className={`${resolvedClassName} ${RICH_TEXT_ELEMENT_STYLE_CLASS} [&_.st-inline-spoiler]:rounded-sm [&_.st-inline-spoiler]:bg-surface2 [&_.st-inline-spoiler]:px-1 [&_.st-inline-spoiler]:py-0.5 [&_.st-inline-spoiler]:font-medium [&_.st-spoiler]:my-2 [&_.st-spoiler]:rounded-md [&_.st-spoiler]:border [&_.st-spoiler]:border-border [&_.st-spoiler]:bg-surface2/70 [&_.st-spoiler]:px-3 [&_.st-spoiler]:py-2 [&_.st-spoiler_>summary]:cursor-pointer [&_.st-spoiler_>summary]:font-medium [&_.st-external-image-blocked]:inline-flex [&_.st-external-image-blocked]:items-center [&_.st-external-image-blocked]:gap-2 [&_.st-external-image-blocked]:rounded-md [&_.st-external-image-blocked]:border [&_.st-external-image-blocked]:border-border [&_.st-external-image-blocked]:bg-surface2 [&_.st-external-image-blocked]:px-2 [&_.st-external-image-blocked]:py-1 [&_.st-external-image-blocked]:max-w-full [&_.st-external-image-blocked]:[overflow-wrap:anywhere] [&_.st-external-image-blocked]:text-caption [&_.st-external-image-blocked]:text-text-muted`}
          style={richTextStyleVars as React.CSSProperties}
        />
      </MarkdownRenderContext.Provider>
    )
  }

  return (
    <div
      className={`${resolvedClassName} ${RICH_TEXT_ELEMENT_STYLE_CLASS}`}
      style={richTextStyleVars as React.CSSProperties}
    >
      <MarkdownRenderContext.Provider value={renderContext}>
        <ReactMarkdown
          remarkPlugins={REMARK_PLUGINS}
          remarkRehypeOptions={{ clobberPrefix: footnotePrefix }}
          rehypePlugins={nestHeadings ? CHAT_REHYPE_PLUGINS : REHYPE_PLUGINS}
          urlTransform={transformMarkdownUrl}
          components={MARKDOWN_COMPONENTS}
        >
          {processedMessage}
        </ReactMarkdown>
      </MarkdownRenderContext.Provider>
    </div>
  )
}

type CodeBlockVariant = "default" | "plain" | "compact" | "github"

type MarkdownRenderContextValue = {
  allowExternalImages: boolean
  artifactContextId?: string
  /**
   * The page theme's code colours. Changing it re-renders every code block,
   * including CodeBlock, which resolves its own theme from the page.
   */
  autoCodeTheme: PrismTheme
  blockIndexRef: React.MutableRefObject<number>
  closedMermaidFenceSources: ClosedMermaidFenceSource[]
  codeBlockVariant: CodeBlockVariant
  codeTheme: string
  enableCodeArtifactActions: boolean
  enableTableArtifactActions: boolean
  enableMermaidArtifactActions: boolean
  enableMermaidDiagrams: boolean
  headingAnchorIds?: string[]
  footnotePrefix: string
  headingIndexRef: React.MutableRefObject<number>
  headingOffset: number
  searchQuery?: string
}

const MarkdownRenderContext =
  React.createContext<MarkdownRenderContextValue | null>(null)

const useMarkdownRenderContext = (): MarkdownRenderContextValue => {
  const value = React.useContext(MarkdownRenderContext)
  if (!value) {
    throw new Error(
      "Markdown tag components must render inside <Markdown>, which provides their context."
    )
  }
  return value
}

// resolveTheme("auto") reads the <html> theme class and the OS colour scheme.
// Markdown is memoized, so it subscribes to both: otherwise a theme switch
// leaves existing code blocks in the old colours until their message changes.
// ponytail: one observer per Markdown instance; share a module-level one if
// very long chats make that measurable.
const subscribeToPageTheme = (onChange: () => void) => {
  if (typeof document === "undefined") return () => {}
  const observer =
    typeof MutationObserver === "undefined"
      ? null
      : new MutationObserver(onChange)
  observer?.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["class"]
  })
  const colorScheme =
    typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-color-scheme: dark)")
      : null
  colorScheme?.addEventListener?.("change", onChange)
  return () => {
    observer?.disconnect()
    colorScheme?.removeEventListener?.("change", onChange)
  }
}

// Returns one of two module constants, so the snapshot is stable.
const readAutoCodeTheme = () => resolveTheme("auto")

const renderHighlightedChildren = (
  children: React.ReactNode,
  searchQuery: string | undefined
): React.ReactNode => {
  if (!searchQuery) return children
  return React.Children.map(children, (child) => {
    if (typeof child === "string") {
      return highlightText(child, searchQuery)
    }
    if (React.isValidElement(child) && child.props?.children) {
      const nextChildren = renderHighlightedChildren(
        child.props.children,
        searchQuery
      )
      if (nextChildren === child.props.children) return child
      return React.cloneElement(child, { ...child.props }, nextChildren)
    }
    return child
  })
}

const createHeading = (level: number) =>
  function MarkdownHeading({
    node: _node,
    children,
    ...props
  }: React.ComponentProps<"h1"> & ExtraProps) {
    const { footnotePrefix, headingAnchorIds, headingIndexRef, headingOffset, searchQuery } =
      useMarkdownRenderContext()
    const Tag = `h${Math.min(6, level + headingOffset)}` as
      "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
    // GFM prefixes references and definitions but uses one fixed label ID.
    if (props.id === "footnote-label") {
      return <Tag {...props} id={footnotePrefix + props.id}>{children}</Tag>
    }
    const anchorId = headingAnchorIds?.[headingIndexRef.current]
    headingIndexRef.current += 1
    const anchorProps = anchorId
      ? { "data-section-anchor": anchorId, id: anchorId }
      : {}
    return (
      <Tag {...props} {...anchorProps}>
        {renderHighlightedChildren(children, searchQuery)}
      </Tag>
    )
  }

function MarkdownCodeBlock({ rawLanguage, value, blockIndex }: {
  rawLanguage: string
  value: string
  blockIndex: number
}) {
  const { autoCodeTheme, codeBlockVariant, codeTheme, enableCodeArtifactActions } = useMarkdownRenderContext()
  const normalizedLanguage = normalizeLanguage(rawLanguage)
  if (codeBlockVariant === "plain") {
    return (
      <pre className="not-prose my-2 overflow-x-auto whitespace-pre rounded-lg border border-border bg-surface2/70 px-3 py-2 font-mono text-xs leading-relaxed text-text">
        <code className="[font:inherit]">{value}</code>
      </pre>
    )
  }
  if (codeBlockVariant === "compact" || codeBlockVariant === "github") {
    const isGithub = codeBlockVariant === "github"
    const frameClass = isGithub ? "rounded-md border-border/80" : "rounded-lg border-border"
    const paddingClass = isGithub ? "px-4 py-3" : "px-3 py-2"
    const theme = isGithub || codeTheme === "auto"
      ? autoCodeTheme
      : resolveTheme(codeTheme || "dracula")
    return (
      <div
        data-code-block
        className={`not-prose my-2 border bg-surface2/70 ${frameClass} ${CODE_BLOCK_GROUP_CLASS}`}>
        <CodeBlockToolbar language={normalizedLanguage} value={value} />
        <div className={`overflow-x-auto ${paddingClass}`}>
          <Highlight
            code={value}
            language={safeLanguage(normalizedLanguage)}
            theme={theme}
          >
            {({
              className: highlightClassName,
              style,
              tokens,
              getLineProps,
              getTokenProps
            }) => (
              <pre
                className={`${highlightClassName} m-0 text-xs font-mono leading-relaxed`}
                style={{
                  ...style,
                  backgroundColor: "transparent",
                  fontFamily: "var(--font-mono)"
                }}
              >
                <code className="[font:inherit]">
                  {tokens.map((line, lineIndex) => (
                    <span key={lineIndex} {...getLineProps({ line })}>
                      {line.map((token, tokenIndex) =>
                        token.empty ? null : <span key={tokenIndex} {...getTokenProps({ token })} />
                      )}
                      {lineIndex + 1 < tokens.length && "\n"}
                    </span>
                  ))}
                </code>
              </pre>
            )}
          </Highlight>
        </div>
      </div>
    )
  }
  return (
    <CodeBlock
      language={rawLanguage}
      value={value}
      blockIndex={blockIndex}
      enableArtifactAction={enableCodeArtifactActions}
    />
  )
}

// Tag components live at module level so their identity never changes.
// react-markdown uses them as element types; new functions on every render
// made React unmount and remount the whole message (TASK-15622). Values that
// change per instance or per message reach them through MarkdownRenderContext.
const MARKDOWN_COMPONENTS: Components = {
  pre: function MarkdownPre({ children, ...props }) {
    const {
      artifactContextId,
      blockIndexRef,
      closedMermaidFenceSources,
      enableMermaidArtifactActions,
      enableMermaidDiagrams
    } = useMarkdownRenderContext()
    const childArray = React.Children.toArray(children)
    const codeChild = childArray.find((child) => {
      if (!React.isValidElement(child)) return false
      const element = child as React.ReactElement
      const className = element.props?.className as string | undefined
      const nodeTag = element.props?.node?.tagName
      return Boolean(className || nodeTag === "code")
    }) as React.ReactElement | undefined

    if (!codeChild) {
      return <pre {...props}>{children}</pre>
    }

    const codeClassName = codeChild.props?.className as string | undefined
    const match = /language-([^\s]+)/.exec(codeClassName || "")
    const blockIndex = blockIndexRef.current++
    const value = String(codeChild.props?.children ?? "")
      .replace(/\r\n?/g, "\n")
      .replace(/\n$/, "")
    const rawLanguage = match ? match[1] : ""
    const normalizedLanguage = normalizeLanguage(rawLanguage)
    const nodePosition = codeChild.props?.node?.position
    const startLine = Number(nodePosition?.start?.line)
    const endLine = Number(nodePosition?.end?.line)
    const hasNodeLinePosition =
      Number.isFinite(startLine) && Number.isFinite(endLine)
    const closedMermaidFenceIndex = closedMermaidFenceSources.findIndex(
      (fence) => {
        if (fence.source !== value) return false
        if (hasNodeLinePosition) {
          return (
            fence.openingLine === startLine &&
            fence.closingLine === endLine
          )
        }
        return fence.blockIndex === blockIndex
      }
    )
    const matchedMermaidFence =
      closedMermaidFenceIndex === -1
        ? undefined
        : closedMermaidFenceSources[closedMermaidFenceIndex]

    if (
      enableMermaidDiagrams &&
      rawLanguage.trim().toLowerCase() === "mermaid" &&
      normalizedLanguage === "mermaid" &&
      matchedMermaidFence
    ) {
      return (
        <MermaidDiagramBlock
          artifactContextId={artifactContextId}
          blockIndex={matchedMermaidFence.blockIndex}
          enableArtifactAction={enableMermaidArtifactActions}
          source={value}
        />
      )
    }

    return <MarkdownCodeBlock rawLanguage={rawLanguage} value={value} blockIndex={blockIndex} />
  },
  code({ className, children, ...props }) {
    // Inline code (fenced blocks are handled by `pre` above).
    const mergedClassName = className
      ? `${className} ${INLINE_CODE_CLASSES}`
      : INLINE_CODE_CLASSES
    return (
      <code className={mergedClassName} {...props}>
        {children}
      </code>
    )
  },
  a: function MarkdownLink({ node, ...props }) {
    const { footnotePrefix } = useMarkdownRenderContext()
    const isRef = node?.properties.dataFootnoteRef != null
    if (isRef || node?.properties.dataFootnoteBackref != null) {
      return (
        <a
          {...props}
          className="text-primary hover:underline"
          aria-describedby={isRef ? footnotePrefix + "footnote-label" : undefined}
          onClick={event => {
            event.preventDefault()
            const link = event.currentTarget
            link.ownerDocument.getElementById(link.hash.slice(1))?.focus()
          }}
        />
      )
    }
    return (
      <a target="_blank" rel="noopener noreferrer" className="text-primary text-sm hover:underline" {...props}>
        {props.children}
      </a>
    )
  },
  img: function MarkdownImage({ src, alt }) {
    const { allowExternalImages } = useMarkdownRenderContext()
    const resolvedSrc = typeof src === "string" ? src : ""
    const managedAssetUuid = parseManagedAssetReference(resolvedSrc)
    const isExternal = /^https?:\/\//i.test(resolvedSrc) || /^\/\/[^/]/.test(resolvedSrc)
    const isAllowed = !isExternal || allowExternalImages
    if (!resolvedSrc) return null
    if (managedAssetUuid) {
      return <ManagedMarkdownImage assetKey={managedAssetUuid} alt={alt || ""} />
    }
    const noteAttachmentPath = parseNoteAttachmentPath(resolvedSrc)
    if (noteAttachmentPath) {
      return (
        <ManagedMarkdownImage
          assetKey={noteAttachmentPath}
          alt={alt || ""}
          acquire={acquireNoteAttachmentObjectUrl}
          release={releaseNoteAttachmentObjectUrl}
        />
      )
    }
    if (!isAllowed) {
      return (
        <span className="inline-flex max-w-full flex-wrap items-center gap-2 rounded-lg border border-border bg-surface2 px-2 py-1 text-caption [overflow-wrap:anywhere] text-text-muted">
          <span>{alt ? `Image: ${alt}` : "External image blocked"}</span>
          <a href={resolvedSrc} target="_blank" rel="noopener noreferrer" className="text-primary hover:underline">
            Open
          </a>
        </span>
      )
    }
    return <img src={resolvedSrc} alt={alt || ""} loading="lazy" referrerPolicy="no-referrer" className="my-2 max-w-full rounded-md border border-border" />
  },
  table: function MarkdownTable({ children }) {
    const { enableTableArtifactActions } = useMarkdownRenderContext()
    // TableBlock renders the <table> itself (AX-10).
    return <TableBlock enableArtifactAction={enableTableArtifactActions}>{children}</TableBlock>
  },
  p: function MarkdownParagraph({ children, className, ...props }) {
    const { codeBlockVariant, searchQuery } =
      useMarkdownRenderContext()
    const paragraphClass =
      codeBlockVariant === "plain" ||
      codeBlockVariant === "compact" ||
      codeBlockVariant === "github"
        ? "mb-2 last:mb-0 whitespace-pre-wrap"
        : "mb-2 last:mb-0"
    const content = renderHighlightedChildren(children, searchQuery)
    const mergedClassName = [paragraphClass, className].filter(Boolean).join(" ")
    return (
      <p className={mergedClassName} {...props}>
        {content}
      </p>
    )
  },
  li: function MarkdownListItem({ node: _node, children, ...props }) {
    const { footnotePrefix, searchQuery } = useMarkdownRenderContext()
    const isFootnote = props.id?.startsWith(footnotePrefix + "fn-")
    return (
      <li {...props} tabIndex={isFootnote ? -1 : props.tabIndex}>
        {renderHighlightedChildren(children, searchQuery)}
      </li>
    )
  },
  td: function MarkdownTableCell({ children, ...props }) {
    const { searchQuery } = useMarkdownRenderContext()
    return <td {...props}>{renderHighlightedChildren(children, searchQuery)}</td>
  },
  th: function MarkdownTableHeader({ children, ...props }) {
    const { searchQuery } = useMarkdownRenderContext()
    return <th {...props}>{renderHighlightedChildren(children, searchQuery)}</th>
  },
  h1: createHeading(1),
  h2: createHeading(2),
  h3: createHeading(3),
  h4: createHeading(4),
  h5: createHeading(5),
  h6: createHeading(6),
}

// Chat rows re-render on every health and research poll; memo keeps an
// unchanged message from being re-parsed. Callers pass strings, booleans and
// memoized arrays only.
export const Markdown = React.memo(MarkdownContent)

export default Markdown
