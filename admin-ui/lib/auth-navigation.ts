export const DEFAULT_POST_LOGIN_REDIRECT = '/';

// Never contacted: only gives relative values something to resolve against.
const PLACEHOLDER_ORIGIN = 'http://redirect-check.invalid';

const containsControlCharacters = (value: string): boolean => /[\r\n\t]/.test(value);

export const sanitizeRedirectPath = (
  candidate: string | null | undefined,
  fallback: string = DEFAULT_POST_LOGIN_REDIRECT
): string => {
  if (!candidate) return fallback;
  const trimmed = candidate.trim();
  if (!trimmed) return fallback;
  if (!trimmed.startsWith('/')) return fallback;
  if (containsControlCharacters(trimmed)) return fallback;
  try {
    // Resolve it as a browser would (a backslash counts as a slash), then return
    // only the path that was checked. A path starting with "//" would leave the site.
    const url = new URL(trimmed, PLACEHOLDER_ORIGIN);
    if (url.origin !== PLACEHOLDER_ORIGIN || url.pathname.startsWith('//')) return fallback;
    return `${url.pathname}${url.search}${url.hash}`;
  } catch {
    return fallback;
  }
};

export const getRedirectTargetFromSearch = (
  search: string,
  fallback: string = DEFAULT_POST_LOGIN_REDIRECT
): string => {
  const params = new URLSearchParams(search);
  return sanitizeRedirectPath(params.get('redirectTo'), fallback);
};

export type RouteUnauthenticatedState = 'redirect_to_login' | 'session_unavailable';

export const resolveUnauthenticatedRouteState = (
  authError: boolean
): RouteUnauthenticatedState => (authError ? 'redirect_to_login' : 'session_unavailable');
