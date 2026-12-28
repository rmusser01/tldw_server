import { NextRequest, NextResponse } from 'next/server';
import { buildApiUrlForRequest } from '@/lib/api-config';
import { generateRequestId } from '@/lib/correlation-id';

const AUTH_COOKIE_NAMES = ['access_token', 'x_api_key', 'x-api-key'] as const;

type AuthTokenKind = 'jwt' | 'apiKey';
// 'unavailable' means nobody gave a verdict: never let the request in, never call it signed out.
type AuthVerdict = 'valid' | 'rejected' | 'unavailable';

const AUTH_CACHE_TTL_MS = 30_000;
const AUTH_NEGATIVE_CACHE_TTL_MS = 5_000;
const MAX_CACHE_SIZE = 500;
const MAX_TOKEN_LENGTH = 4096;
const MAX_AUTH_HEADER_LENGTH = 8192;
const MAX_COOKIE_VALUE_LENGTH = 4096;
// Best-effort cache: per-instance and non-persistent. Revoked tokens may remain accepted
// until AUTH_CACHE_TTL_MS expires (about 30s) for this process.
const authCache = new Map<string, { ok: boolean; expiresAt: number }>();

const hashToken = async (token: string): Promise<string> => {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) {
    throw new Error('crypto.subtle unavailable');
  }
  const digest = await subtle.digest('SHA-256', new TextEncoder().encode(token));
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
};

const buildAuthCacheKey = async (
  kind: AuthTokenKind,
  token: string
): Promise<string | null> => {
  if (token.length > MAX_TOKEN_LENGTH) {
    return null;
  }
  try {
    const hashedToken = await hashToken(token);
    return `${kind}:${hashedToken}`;
  } catch {
    return null;
  }
};

const pruneExpiredCacheEntries = (): void => {
  const now = Date.now();
  for (const [key, entry] of authCache) {
    if (entry.expiresAt <= now) {
      authCache.delete(key);
    }
  }
};

const touchAuthCacheEntry = (
  cacheKey: string,
  entry: { ok: boolean; expiresAt: number }
): void => {
  if (authCache.has(cacheKey)) {
    authCache.delete(cacheKey);
  }
  authCache.set(cacheKey, entry);
};

const enforceCacheSizeLimit = (): void => {
  while (authCache.size > MAX_CACHE_SIZE) {
    const leastRecentlyUsedKey = authCache.keys().next().value;
    if (leastRecentlyUsedKey === undefined) return;
    authCache.delete(leastRecentlyUsedKey);
  }
};

const getCachedAuth = (cacheKey: string): boolean | null => {
  pruneExpiredCacheEntries();
  const cached = authCache.get(cacheKey);
  if (!cached) return null;
  if (cached.expiresAt <= Date.now()) {
    authCache.delete(cacheKey);
    return null;
  }
  touchAuthCacheEntry(cacheKey, cached);
  return cached.ok;
};

const setCachedAuth = (cacheKey: string, ok: boolean, ttlMs: number): void => {
  if (ttlMs <= 0) return;
  pruneExpiredCacheEntries();
  touchAuthCacheEntry(cacheKey, { ok, expiresAt: Date.now() + ttlMs });
  enforceCacheSizeLimit();
};

/**
 * Invalidate all auth cache entries for a given raw token.
 * Called by the logout route to prevent revoked tokens from being accepted
 * for the remainder of the cache TTL.
 */
export const invalidateAuthCache = async (rawToken: string): Promise<void> => {
  const normalized = rawToken.replace(/^Bearer\s+/i, '').trim();
  if (!normalized || normalized.length > MAX_TOKEN_LENGTH) return;

  for (const kind of ['jwt', 'apiKey'] as AuthTokenKind[]) {
    const cacheKey = await buildAuthCacheKey(kind, normalized);
    if (cacheKey) {
      authCache.delete(cacheKey);
    }
  }
};

const safeDecodeCookieValue = (value: string): string => {
  if (!value || value.length > MAX_COOKIE_VALUE_LENGTH) {
    return '';
  }
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
};

const normalizeToken = (value: string): string => {
  if (!value || value.length > MAX_TOKEN_LENGTH + 7) return '';
  const trimmed = value.trim();
  if (!trimmed) return '';
  const normalized = trimmed.replace(/^Bearer\s+/i, '').trim();
  if (!normalized || normalized.length > MAX_TOKEN_LENGTH) return '';
  return normalized;
};

const BEARER_TOKEN_PATTERN = /^Bearer\s+(\S+)$/i;
const API_KEY_PATTERN = /^[A-Za-z0-9._-]+$/;

const parseBearerHeader = (authorization: string): string | null => {
  if (!authorization || authorization.length > MAX_AUTH_HEADER_LENGTH) return null;
  const match = authorization.trim().match(BEARER_TOKEN_PATTERN);
  if (!match) return null;
  const token = match[1];
  if (token.length > MAX_TOKEN_LENGTH) return null;
  return token;
};

const isValidApiKeyFormat = (apiKey: string): boolean =>
  apiKey.length <= MAX_TOKEN_LENGTH && API_KEY_PATTERN.test(apiKey);

const base64UrlToUint8Array = (input: string): Uint8Array<ArrayBuffer> => {
  const padded = input.replace(/-/g, '+').replace(/_/g, '/');
  const padding = '='.repeat((4 - (padded.length % 4)) % 4);
  const base64 = `${padded}${padding}`;
  if (typeof atob !== 'function') {
    throw new Error('atob unavailable');
  }
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
};

const base64UrlToJson = <T>(input: string): T | null => {
  try {
    const bytes = base64UrlToUint8Array(input);
    const json = new TextDecoder().decode(bytes);
    return JSON.parse(json) as T;
  } catch {
    return null;
  }
};

const verifyJwtLocally = async (
  token: string
): Promise<{ ok: boolean; expMs?: number } | null> => {
  const secret = process.env.JWT_SECRET_KEY;
  const secondarySecret = process.env.JWT_SECONDARY_SECRET;
  const algorithm = (process.env.JWT_ALGORITHM || 'HS256').toUpperCase();
  const hashByAlg: Record<string, string> = {
    HS256: 'SHA-256',
    HS384: 'SHA-384',
    HS512: 'SHA-512',
  };
  const hash = hashByAlg[algorithm];
  const subtle = globalThis.crypto?.subtle;

  if (!secret || !hash || !subtle || typeof atob !== 'function') return null;

  const parts = token.split('.');
  if (parts.length !== 3) return { ok: false };

  const [headerSegment, payloadSegment, signatureSegment] = parts;
  const header = base64UrlToJson<{ alg?: string }>(headerSegment);
  if (!header) return { ok: false };
  if (typeof header.alg !== 'string' || header.alg.toUpperCase() !== algorithm) {
    return { ok: false };
  }

  const data = new TextEncoder().encode(`${headerSegment}.${payloadSegment}`);
  let signature: Uint8Array<ArrayBuffer>;
  try {
    signature = base64UrlToUint8Array(signatureSegment);
  } catch {
    return { ok: false };
  }
  const secrets = [secret, secondarySecret].filter((value): value is string => !!value);
  let signatureValid = false;

  for (const candidate of secrets) {
    const key = await subtle.importKey(
      'raw',
      new TextEncoder().encode(candidate),
      { name: 'HMAC', hash: { name: hash } },
      false,
      ['verify']
    );
    if (await subtle.verify('HMAC', key, signature, data)) {
      signatureValid = true;
      break;
    }
  }

  if (!signatureValid) return { ok: false };

  const payload = base64UrlToJson<{ exp?: number; nbf?: number }>(payloadSegment);
  if (!payload) return { ok: false };

  const nowSec = Math.floor(Date.now() / 1000);
  if (typeof payload.exp === 'number' && nowSec >= payload.exp) return { ok: false };
  if (typeof payload.nbf === 'number' && nowSec < payload.nbf) return { ok: false };
  if (typeof payload.exp !== 'number') return null;

  return { ok: true, expMs: payload.exp * 1000 };
};

const verifyTokenWithApi = async (
  token: string,
  kind: AuthTokenKind,
  request: NextRequest,
): Promise<AuthVerdict> => {
  const headers = new Headers();
  if (kind === 'apiKey') {
    headers.set('X-API-KEY', token);
  } else {
    headers.set('Authorization', `Bearer ${token}`);
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 2000);

  try {
    const response = await fetch(buildApiUrlForRequest(request, '/users/me'), {
      method: 'GET',
      headers,
      cache: 'no-store',
      signal: controller.signal,
    });
    if (response.ok) return 'valid';
    return response.status === 401 || response.status === 403 ? 'rejected' : 'unavailable';
  } catch {
    return 'unavailable';
  } finally {
    clearTimeout(timeoutId);
  }
};

const verifyAuthToken = async (
  token: string,
  kind: AuthTokenKind,
  request: NextRequest,
): Promise<AuthVerdict> => {
  const cacheKey = await buildAuthCacheKey(kind, token);
  const cached = cacheKey ? getCachedAuth(cacheKey) : null;
  if (cached !== null) return cached ? 'valid' : 'rejected';

  let verdict: AuthVerdict;
  let ttlMs = AUTH_CACHE_TTL_MS;

  if (kind === 'jwt') {
    const localResult = await verifyJwtLocally(token);
    if (localResult) {
      verdict = localResult.ok ? 'valid' : 'rejected';
      if (localResult.ok && typeof localResult.expMs === 'number') {
        ttlMs = Math.min(
          AUTH_CACHE_TTL_MS,
          Math.max(0, localResult.expMs - Date.now() - 1000)
        );
      }
    } else {
      verdict = await verifyTokenWithApi(token, kind, request);
    }
  } else {
    verdict = await verifyTokenWithApi(token, kind, request);
  }

  if (cacheKey && verdict !== 'unavailable') {
    const ok = verdict === 'valid';
    setCachedAuth(cacheKey, ok, ok ? ttlMs : AUTH_NEGATIVE_CACHE_TTL_MS);
  }
  return verdict;
};

const validateBearerToken = async (
  token: string,
  request: NextRequest,
): Promise<AuthVerdict> => verifyAuthToken(token, 'jwt', request);

const validateApiKey = async (
  apiKey: string,
  request: NextRequest,
): Promise<AuthVerdict> => {
  const normalized = apiKey.trim();
  if (!normalized || !isValidApiKeyFormat(normalized)) return 'rejected';
  return verifyAuthToken(normalized, 'apiKey', request);
};

const checkAuthCookies = async (request: NextRequest): Promise<AuthVerdict> => {
  let result: AuthVerdict = 'rejected';
  for (const name of AUTH_COOKIE_NAMES) {
    const cookie = request.cookies.get(name);
    const rawValue = cookie?.value ? safeDecodeCookieValue(cookie.value) : '';
    const token = normalizeToken(rawValue);
    if (!token) continue;

    // Cookie name convention: access_token stores JWTs; x_api_key/x-api-key store API keys.
    const kind: AuthTokenKind = name === 'access_token' ? 'jwt' : 'apiKey';
    if (kind === 'apiKey' && !isValidApiKeyFormat(token)) {
      continue;
    }
    const verdict = await verifyAuthToken(token, kind, request);
    if (verdict === 'valid') return verdict;
    if (verdict === 'unavailable') result = verdict;
  }
  return result;
};

const checkAuthHeaders = async (request: NextRequest): Promise<AuthVerdict> => {
  let result: AuthVerdict = 'rejected';
  const authorization = request.headers.get('authorization');
  if (authorization) {
    const token = parseBearerHeader(authorization);
    if (token) {
      const verdict = await validateBearerToken(token, request);
      if (verdict === 'valid') return verdict;
      if (verdict === 'unavailable') result = verdict;
    }
  }
  const apiKey = request.headers.get('x-api-key');
  if (apiKey) {
    const verdict = await validateApiKey(apiKey, request);
    if (verdict === 'valid') return verdict;
    if (verdict === 'unavailable') result = verdict;
  }
  return result;
};

const checkAuthSession = async (request: NextRequest): Promise<AuthVerdict> => {
  const cookieVerdict = await checkAuthCookies(request);
  if (cookieVerdict === 'valid') return cookieVerdict;
  const headerVerdict = await checkAuthHeaders(request);
  return headerVerdict === 'rejected' ? cookieVerdict : headerVerdict;
};

/**
 * Self-contained page, served at the requested address so that Retry is a plain reload.
 * Not a rewrite: Next.js proxies a rewrite back to itself when addressed as 127.0.0.1.
 */
const sessionUnavailableResponse = (loginHref: string): NextResponse =>
  new NextResponse(
    `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Session check unavailable | tldw Admin Panel</title>
<style>
:root { color-scheme: light dark; }
body { margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center; font-family: system-ui, sans-serif; }
main { max-width: 28rem; margin: 1rem; padding: 1.5rem; border: 1px solid GrayText; border-radius: 0.5rem; }
h1 { margin: 0; font-size: 1.125rem; }
a { display: inline-block; margin-right: 0.5rem; padding: 0.5rem 1rem; border: 1px solid GrayText; border-radius: 0.375rem; color: inherit; text-decoration: none; }
</style>
</head>
<body>
<main>
<h1>Unable to verify your session right now.</h1>
<p>Check your connection and try again.</p>
<a href="">Retry</a><a href="${loginHref.replaceAll('&', '&amp;').replaceAll('"', '&quot;')}">Sign in again</a>
</main>
</body>
</html>`,
    {
      status: 503,
      headers: { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' },
    }
  );

export async function middleware(request: NextRequest) {
  const requestId = request.headers.get('x-request-id') || generateRequestId();

  const verdict = await checkAuthSession(request);
  if (verdict === 'valid') {
    const response = NextResponse.next();
    response.headers.set('x-request-id', requestId);
    return response;
  }

  const loginUrl = request.nextUrl.clone();
  loginUrl.pathname = '/login';
  loginUrl.searchParams.set(
    'redirectTo',
    `${request.nextUrl.pathname}${request.nextUrl.search}`
  );
  const response = verdict === 'unavailable'
    ? sessionUnavailableResponse(`${loginUrl.pathname}${loginUrl.search}`)
    : NextResponse.redirect(loginUrl);
  response.headers.set('x-request-id', requestId);
  return response;
}

export const config = {
  matcher: ['/((?!login(?:/|$)|api(?:/|$)|_next|.*\\..*).*)'],
};
