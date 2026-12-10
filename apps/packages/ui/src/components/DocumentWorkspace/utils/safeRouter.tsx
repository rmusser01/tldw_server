import React, { useCallback, useContext } from "react"
import * as RouterDom from "react-router-dom"

type RouterLinkProps = React.ComponentProps<typeof RouterDom.Link>
export type SafeLinkProps = Omit<RouterLinkProps, "to"> & { to: string }

const NavigationContext = (
  RouterDom as unknown as {
    UNSAFE_NavigationContext?: React.Context<{
      navigator?: { push: (to: string) => void }
    } | null>
  }
).UNSAFE_NavigationContext

const useInRouterContextFn = (
  RouterDom as unknown as {
    useInRouterContext?: () => boolean
  }
).useInRouterContext

const useInRouterContextSafe: () => boolean = useInRouterContextFn ?? (() => true)

const DummyContext = React.createContext<null>(null)

/**
 * Router-safe navigate hook that works in:
 * - Next.js WebUI (via extension/shims/react-router-dom.tsx)
 * - React Router <Router> (extension & router-wrapped tests)
 * - Standalone unit tests rendered without <Router>
 */
export function useSafeNavigate(): (to: string) => void {
  // Deterministic at module-load time: real react-router-dom exports UNSAFE_NavigationContext;
  // the Next.js shim does not and provides a hook backed by Next's useRouter().
  if (NavigationContext) {
    // eslint-disable-next-line react-hooks/rules-of-hooks
    const navContext = useContext(NavigationContext)
    // eslint-disable-next-line react-hooks/rules-of-hooks
    return useCallback(
      (to: string) => {
        if (navContext?.navigator) {
          navContext.navigator.push(to)
        } else if (typeof window !== "undefined") {
          window.location.assign(to)
        }
      },
      [navContext]
    )
  }

  // Next.js shim path
  // eslint-disable-next-line react-hooks/rules-of-hooks
  const shimNavigate = RouterDom.useNavigate()
  // eslint-disable-next-line react-hooks/rules-of-hooks
  useContext(DummyContext)
  // eslint-disable-next-line react-hooks/rules-of-hooks
  return useCallback(
    (to: string) => {
      shimNavigate(to)
    },
    [shimNavigate]
  )
}

/**
 * Router-safe Link that renders react-router-dom <Link> when mounted inside
 * a Router (or Next.js shim), or a standard <a> anchor in standalone unit tests.
 */
export const SafeLink: React.FC<SafeLinkProps> = ({ to, children, ...rest }) => {
  const inRouter = useInRouterContextSafe()
  if (inRouter) {
    const RouterLink = RouterDom.Link
    return (
      <RouterLink to={to} {...rest}>
        {children}
      </RouterLink>
    )
  }
  const {
    replace: _replace,
    state: _state,
    relative: _relative,
    preventScrollReset: _psr,
    ...anchorProps
  } = rest as Record<string, unknown>
  return (
    <a
      href={to}
      {...(anchorProps as React.AnchorHTMLAttributes<HTMLAnchorElement>)}
    >
      {children}
    </a>
  )
}
