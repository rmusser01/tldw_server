import React from "react"

type WorkspaceFrameProps = React.ComponentPropsWithoutRef<"div"> & {
  skipLinks: {
    targetId: string
    label: string
    onClick: React.MouseEventHandler<HTMLAnchorElement>
  }[]
}

// Keep skip links ahead of the page's panels in tab order. Each workspace
// owns revealing its target, including any collapsed or overlaid panels.
export function WorkspaceFrame({
  skipLinks,
  className = "",
  children,
  ...props
}: WorkspaceFrameProps) {
  return (
    <div
      {...props}
      className={`relative flex h-full min-h-0 w-full min-w-0 flex-1 ${className}`}
    >
      {skipLinks.map(({ targetId, label, onClick }) => (
        <a
          key={targetId}
          href={`#${targetId}`}
          onClick={onClick}
          className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded-md focus:border focus:border-border focus:bg-surface focus:px-3 focus:py-2 focus:text-sm focus:text-text focus:shadow"
        >
          {label}
        </a>
      ))}
      {children}
    </div>
  )
}
