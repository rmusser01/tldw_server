/* @vitest-environment node */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { NextRequest } from 'next/server';

const buildApiUrlForRequest = vi.fn((_req: unknown, path: string) => `https://example.test${path}`);
const setJwtSessionCookies = vi.fn();
const checkRateLimit = vi.fn(() => ({ allowed: true, retryAfterSeconds: 0 }));
const extractClientIp = vi.fn(() => '127.0.0.1');

vi.mock('@/lib/api-config', () => ({
  buildApiUrlForRequest,
}));

vi.mock('@/lib/server-auth', () => ({
  setJwtSessionCookies,
}));

vi.mock('@/lib/rate-limiter', () => ({
  checkRateLimit,
  extractClientIp,
}));

describe('POST /api/auth/login', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.clearAllMocks();
    vi.useRealTimers();
  });

  it('keeps the backend CSRF challenge available for browser verification', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(Response.json(
      { mfa_required: true, expires_in: 180, session_token: 'fixture' },
      { status: 202, headers: { 'X-CSRF-Token': 'challenge' } },
    )));
    const { POST } = await import('./route');
    const response = await POST(new NextRequest('http://localhost/api/auth/login', { method: 'POST' }));
    expect(response.cookies.get('admin_mfa_csrf')).toMatchObject({
      value: 'challenge', sameSite: 'strict', maxAge: 180,
    });
    expect(setJwtSessionCookies).not.toHaveBeenCalled();
  });

  it('returns 504 when the upstream login request times out', async () => {
    vi.useFakeTimers();
    vi.stubGlobal('fetch', vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
      if (!init?.signal) {
        return Promise.reject(new Error('missing signal'));
      }

      return new Promise((_resolve, reject) => {
        const abort = () => reject(new DOMException('The operation was aborted.', 'AbortError'));
        if (init.signal?.aborted) {
          abort();
          return;
        }
        init.signal?.addEventListener('abort', abort, { once: true });
      });
    }));

    const { POST } = await import('./route');
    const responsePromise = POST(new NextRequest('http://localhost/api/auth/login', {
      method: 'POST',
      body: 'username=alice&password=secret',
      headers: {
        'Content-Type': 'application/x-www-form-urlencoded',
      },
    }));

    await vi.advanceTimersByTimeAsync(10_000);

    const response = await responsePromise;
    expect(response.status).toBe(504);
    await expect(response.json()).resolves.toEqual({
      detail: 'Login request timed out',
    });
    expect(setJwtSessionCookies).not.toHaveBeenCalled();
  });

  it('skips shared rate limiting when client IP cannot be resolved', async () => {
    extractClientIp.mockReturnValue('unknown');
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      access_token: 'access-token',
      refresh_token: 'refresh-token',
      token_type: 'bearer',
      expires_in: 3600,
    }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })));

    const { POST } = await import('./route');
    const response = await POST(new NextRequest('http://localhost/api/auth/login', {
      method: 'POST',
      body: 'username=alice&password=secret',
      headers: {
        'Content-Type': 'application/x-www-form-urlencoded',
      },
    }));

    expect(response.status).toBe(200);
    expect(checkRateLimit).not.toHaveBeenCalled();
    expect(setJwtSessionCookies).toHaveBeenCalledTimes(1);
  });
});
