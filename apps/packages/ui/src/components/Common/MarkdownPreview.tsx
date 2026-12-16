import React from "react"
import { MarkdownErrorBoundary } from "@/components/Common/MarkdownErrorBoundary"
import type { MarkdownVariant } from "@/components/Common/Markdown"

const Markdown = React.lazy(() => import("@/components/Common/Markdown"))

export interface MarkdownPreviewProps {
  content: string
  searchQuery?: string
  className?: string
  size?: "xs" | "sm" | "base"
  variant?: MarkdownVariant
  headingOffset?: number
  nestHeadings?: boolean
  allowExternalImages?: boolean
}

export const MarkdownPreview: React.FC<MarkdownPreviewProps> = ({
  content,
  searchQuery,
  className = "",
  size = "sm",
  variant,
  headingOffset,
  nestHeadings,
  allowExternalImages
}) => {
  const sizeClass = size === "xs" ? "prose-xs" : size === "sm" ? "prose-sm" : ""

  return (
    <MarkdownErrorBoundary fallbackText={content}>
      <React.Suspense
        fallback={<div className="whitespace-pre-wrap">{content}</div>}>
        <Markdown
          message={content}
          searchQuery={searchQuery}
          variant={variant}
          headingOffset={headingOffset}
          nestHeadings={nestHeadings}
          allowExternalImages={allowExternalImages}
          enableCodeArtifactActions={false}
          enableTableArtifactActions={false}
          className={`prose ${sizeClass} break-words dark:prose-invert max-w-none prose-p:leading-relaxed prose-pre:p-0 dark:prose-dark [&_.task-list-item]:list-none [&_.task-list-item]:pl-0 ${className}`}
        />
      </React.Suspense>
    </MarkdownErrorBoundary>
  )
}

export default MarkdownPreview
