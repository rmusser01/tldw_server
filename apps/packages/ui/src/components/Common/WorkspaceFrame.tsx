import React from "react"

type WorkspaceSkipLinkProps = {
  targetId: string
  label: string
  onClick?: React.MouseEventHandler<HTMLAnchorElement>
}

export function WorkspaceSkipLink({ targetId, label, onClick }: WorkspaceSkipLinkProps) {
  return (
    <a
      href={"#" + targetId}
      onClick={event => {
        onClick?.(event)
        // A collapsed target may need to mount before its owner can focus it.
        if (event.defaultPrevented) return
        event.preventDefault()
        document.getElementById(targetId)?.focus()
      }}
      className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded-lg focus:border focus:border-border focus:bg-surface focus:px-3 focus:py-2 focus:text-body focus:text-text focus:shadow"
    >
      {label}
    </a>
  )
}

type WorkspaceFrameProps = React.ComponentPropsWithoutRef<"div"> & {
  skipLinks: WorkspaceSkipLinkProps[]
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
      {skipLinks.map(link => <WorkspaceSkipLink key={link.targetId} {...link} />)}
      {children}
    </div>
  )
}
