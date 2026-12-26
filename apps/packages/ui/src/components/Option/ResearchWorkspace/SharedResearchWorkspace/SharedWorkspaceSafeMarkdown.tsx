import React from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import { useTableReflow } from "@/components/Common/useTableReflow"

type SharedWorkspaceSafeMarkdownProps = {
  compact?: boolean
  inChat?: boolean
  content: string
}

export const safeLinkHref = (href: string | undefined): string | undefined => {
  if (!href) return undefined
  try {
    const url = new URL(href)
    return url.protocol === "https:" ||
      url.protocol === "http:" ||
      url.protocol === "mailto:"
      ? href
      : undefined
  } catch {
    return undefined
  }
}

function SharedTable({ children, compact }: React.PropsWithChildren<{ compact: boolean }>) {
  const table = React.useRef<HTMLTableElement>(null)
  const label = useTableReflow(table, children)
  return (
    <div
      role={compact ? undefined : "region"}
      aria-label={compact ? undefined : label}
      tabIndex={compact ? undefined : 0}
      className="markdown-table-scroll-region my-2 max-w-full overflow-x-auto [contain-intrinsic-inline-size:32rem] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus"
    >
      <table ref={table} role="table" className="markdown-table w-full border-collapse text-left text-caption">
        {children}
      </table>
    </div>
  )
}

// Inline Markdown renderers would otherwise remount a focused link on unrelated chat updates.
export const SharedWorkspaceSafeMarkdown = React.memo(function SharedWorkspaceSafeMarkdown({
  compact = false,
  inChat = false,
  content
}: SharedWorkspaceSafeMarkdownProps) {
  const heading = (level: number, children: React.ReactNode) => {
    const depth = inChat ? Math.min(6, level + 3) : Math.max(3, level)
    const Tag = compact ? "strong" : (`h${depth}` as "h3" | "h4" | "h5" | "h6")
    const style = level <= 2
      ? "mb-2 mt-3 text-base"
      : level === 3
        ? "mb-1.5 mt-3 text-body"
        : "mb-1.5 mt-2 text-body"
    return <Tag className={`block font-semibold ${style}`}>{children}</Tag>
  }

  return (
    <div
      className={
        compact
          ? "min-w-0 [overflow-wrap:anywhere] text-caption leading-5 text-text-muted"
          : "min-w-0 [overflow-wrap:anywhere] text-body leading-6 text-text"
      }
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        skipHtml
        components={{
          a: ({ children, href }) => {
            const safeHref = compact ? undefined : safeLinkHref(href)
            return safeHref ? (
              <a
                href={safeHref}
                target="_blank"
                rel="noopener noreferrer"
                className="text-primary underline underline-offset-2 outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {children}
              </a>
            ) : (
              <>{children}</>
            )
          },
          blockquote: ({ children }) => (
            <blockquote className="my-2 border-l border-border pl-3 text-text-muted">
              {children}
            </blockquote>
          ),
          code: ({ children }) => (
            <code className="[overflow-wrap:anywhere] font-mono">{children}</code>
          ),
          h1: ({ children }) => heading(1, children),
          h2: ({ children }) => heading(2, children),
          h3: ({ children }) => heading(3, children),
          h4: ({ children }) => heading(4, children),
          h5: ({ children }) => heading(5, children),
          h6: ({ children }) => heading(6, children),
          img: () => null,
          li: ({ children }) => <li className="my-0.5">{children}</li>,
          ol: ({ children }) => (
            <ol className="my-2 list-decimal space-y-0.5 pl-5">{children}</ol>
          ),
          p: ({ children }) => (
            <p className="my-1.5 first:mt-0 last:mb-0">{children}</p>
          ),
          pre: ({ children }) => (
            <pre className="my-2 max-w-full whitespace-pre-wrap rounded-lg border border-border bg-surface2 p-3 font-mono text-caption leading-5">
              {children}
            </pre>
          ),
          table: ({ children }) => (
            <SharedTable compact={compact}>{children}</SharedTable>
          ),
          td: ({ children }) => (
            <td className="border border-border px-2 py-1 align-top">{children}</td>
          ),
          th: ({ children }) => (
            <th className="border border-border bg-surface2 px-2 py-1 font-semibold">
              {children}
            </th>
          ),
          ul: ({ children }) => (
            <ul className="my-2 list-disc space-y-0.5 pl-5">{children}</ul>
          )
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
})
