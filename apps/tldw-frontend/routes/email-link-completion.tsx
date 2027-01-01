import React from "react"
import { useRouter } from "next/router"

type EmailLinkCompletionProps = {
  href: string
  label: string
  children: string
  submittedToken: string
  beforeNavigate?: () => void
}

export function EmailLinkCompletion({
  href, label, children, submittedToken, beforeNavigate
}: EmailLinkCompletionProps) {
  const router = useRouter()
  const status = React.useRef<HTMLParagraphElement>(null)
  const handled = React.useRef(false)
  // The router can report a replacement before the form processes its new revision.
  const replaced = "token" in router.query && router.query.token !== submittedToken

  React.useEffect(() => {
    if (handled.current) return
    handled.current = true
    if (replaced) return
    status.current?.focus()
    beforeNavigate?.()
    void (async () => {
      try {
        await router.replace(href)
      } catch {
        // The direct link stays available if the client transition fails.
      }
    })()
  }, [beforeNavigate, href, replaced, router])

  return replaced ? null : (
    <div className="mt-4 space-y-3">
      <p ref={status} tabIndex={-1} role="status" className="text-sm text-text">
        {children}
      </p>
      <p className="text-sm">
        <a className="underline hover:text-text" href={`${router.basePath ?? ""}${href}`}>
          {label}
        </a>
      </p>
    </div>
  )
}
