import React from "react"
import { Link, useInRouterContext } from "react-router-dom"

export type SafeRouterLinkProps = Omit<
  React.AnchorHTMLAttributes<HTMLAnchorElement>,
  "href"
> & {
  to: string
  replace?: boolean
  state?: unknown
}

/**
 * Renders a React Router `<Link>` when inside a Router context (normal app runtime
 * and routed tests) and falls back to a standard `<a href>` when mounted standalone
 * in isolated unit tests without a Router wrapper.
 */
export const SafeRouterLink = React.forwardRef<
  HTMLAnchorElement,
  SafeRouterLinkProps
>(function SafeRouterLink(
  { to, children, replace, state, ...anchorProps },
  ref
) {
  const inRouter = useInRouterContext()
  if (inRouter) {
    const RouterLink = Link as React.ComponentType<
      SafeRouterLinkProps & {
        ref?: React.Ref<HTMLAnchorElement>
        children?: React.ReactNode
      }
    >
    return (
      <RouterLink
        ref={ref}
        to={to}
        replace={replace}
        state={state}
        {...anchorProps}
      >
        {children}
      </RouterLink>
    )
  }
  return (
    <a ref={ref} href={to} {...anchorProps}>
      {children}
    </a>
  )
})
