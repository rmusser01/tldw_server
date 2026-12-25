import React from "react"
import { Link, useInRouterContext } from "react-router-dom"

export interface SafeFlashcardLinkProps
  extends React.AnchorHTMLAttributes<HTMLAnchorElement> {
  to: string
}

/**
 * Uses React Router `<Link>` for in-app SPA navigation when mounted inside a Router,
 * and falls back gracefully to a plain `<a>` when rendered in isolated unit tests.
 */
export const SafeFlashcardLink: React.FC<SafeFlashcardLinkProps> = ({
  to,
  children,
  ...rest
}) => {
  const inRouter = useInRouterContext()
  if (inRouter) {
    return (
      <Link to={to} {...rest}>
        {children}
      </Link>
    )
  }
  return (
    <a href={to} {...rest}>
      {children}
    </a>
  )
}
