import { NextRequest } from 'next/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const requestWithApiKey = (): NextRequest =>
  new NextRequest('http://localhost/providers?tab=org', {
    headers: { cookie: 'x_api_key=session-check-test-key' },
  });

const requestWithJwt = (): NextRequest =>
  new NextRequest('http://localhost/providers?tab=org', {
    headers: { cookie: 'access_token=header.payload.signature' },
  });

const expectSessionUnavailable = async (response: Response): Promise<Document> => {
  expect(response.headers.get('location')).toBeNull();
  // x-middleware-next would let the protected page render for an unverified session.
  expect(response.headers.get('x-middleware-next')).toBeNull();
  // A rewrite loops back to this server when it is addressed as 127.0.0.1.
  expect(response.headers.get('x-middleware-rewrite')).toBeNull();
  expect(response.headers.get('x-request-id')).toBeTruthy();
  expect(response.headers.get('cache-control')).toBe('no-store');
  expect(response.headers.get('content-type')).toBe('text/html; charset=utf-8');
  expect(response.status).toBe(503);
  const page = new DOMParser().parseFromString(await response.text(), 'text/html');
  expect(page.body.textContent).toContain('Unable to verify your session right now.');
  return page;
};

const expectLoginRedirect = (response: Response): void => {
  expect(response.headers.get('location')).toBe(
    'http://localhost/login?tab=org&redirectTo=%2Fproviders%3Ftab%3Dorg'
  );
};

describe('middleware when the backend session check gives no verdict', () => {
  beforeEach(() => {
    vi.resetModules();
    // Without a local secret, JWT sessions also need the backend check.
    vi.stubEnv('JWT_SECRET_KEY', '');
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it('shows the retryable page when the backend answers too slowly', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const fetchMock = vi.fn(
      (_url: string, init: RequestInit) =>
        new Promise<Response>((resolve, reject) => {
          init.signal?.addEventListener('abort', () =>
            reject(new DOMException('Aborted', 'AbortError'))
          );
          setTimeout(() => resolve(new Response('{}', { status: 200 })), 60_000);
        })
    );
    vi.stubGlobal('fetch', fetchMock);
    const { middleware } = await import('../middleware');

    const pending = middleware(requestWithApiKey());
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    await vi.advanceTimersByTimeAsync(2_000);

    await expectSessionUnavailable(await pending);
  });

  it.each([
    ['API key', requestWithApiKey],
    ['JWT', requestWithJwt],
  ])('shows the retryable page for a %s session when the backend is unreachable', async (_kind, buildRequest) => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('fetch failed'))));
    const { middleware } = await import('../middleware');

    await expectSessionUnavailable(await middleware(buildRequest()));
  });

  it.each([404, 429, 500, 503])('does not treat a %i answer as a rejected session', async (status) => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{}', { status })));
    const { middleware } = await import('../middleware');

    await expectSessionUnavailable(await middleware(requestWithApiKey()));
  });

  it('checks again on the next request instead of caching the missing verdict', async () => {
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(new TypeError('fetch failed'))
      .mockResolvedValueOnce(new Response('{}', { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const { middleware } = await import('../middleware');

    await expectSessionUnavailable(await middleware(requestWithApiKey()));
    const retried = await middleware(requestWithApiKey());

    expect(retried.headers.get('x-middleware-next')).toBe('1');
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it.each([401, 403])('signs out on a %i answer and remembers the rejection', async (status) => {
    const fetchMock = vi.fn(async () => new Response('{}', { status }));
    vi.stubGlobal('fetch', fetchMock);
    const { middleware } = await import('../middleware');

    expectLoginRedirect(await middleware(requestWithApiKey()));
    expectLoginRedirect(await middleware(requestWithApiKey()));

    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('accepts a verified credential even when another one could not be checked', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init: RequestInit) => {
        if (new Headers(init.headers).has('X-API-KEY')) return new Response('{}', { status: 200 });
        throw new TypeError('fetch failed');
      })
    );
    const { middleware } = await import('../middleware');

    const response = await middleware(
      new NextRequest('http://localhost/providers', {
        headers: { cookie: 'access_token=header.payload.signature; x_api_key=session-check-test-key' },
      })
    );

    expect(response.headers.get('x-middleware-next')).toBe('1');
  });

  it('keeps the retryable page when one credential is rejected and another is unchecked', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init: RequestInit) => {
        if (new Headers(init.headers).has('X-API-KEY')) return new Response('{}', { status: 401 });
        throw new TypeError('fetch failed');
      })
    );
    const { middleware } = await import('../middleware');

    await expectSessionUnavailable(
      await middleware(
        new NextRequest('http://localhost/providers', {
          headers: { cookie: 'access_token=header.payload.signature; x_api_key=session-check-test-key' },
        })
      )
    );
  });

  it.each([
    ['bearer token', { authorization: 'Bearer header.payload.signature' }],
    ['API key', { 'x-api-key': 'session-check-test-key' }],
  ])('shows the retryable page when a %s header cannot be checked', async (_kind, headers) => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('fetch failed'))));
    const { middleware } = await import('../middleware');

    await expectSessionUnavailable(
      await middleware(new NextRequest('http://localhost/providers', { headers }))
    );
  });

  it('keeps the retryable page when the cookie is rejected and a header is unchecked', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init: RequestInit) => {
        if (new Headers(init.headers).has('X-API-KEY')) return new Response('{}', { status: 401 });
        throw new TypeError('fetch failed');
      })
    );
    const { middleware } = await import('../middleware');

    await expectSessionUnavailable(
      await middleware(
        new NextRequest('http://localhost/providers', {
          headers: {
            cookie: 'x_api_key=session-check-test-key',
            authorization: 'Bearer header.payload.signature',
          },
        })
      )
    );
  });

  it('offers a reload of the same address and a way back after signing in', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('fetch failed'))));
    const { middleware } = await import('../middleware');

    const page = await expectSessionUnavailable(await middleware(requestWithApiKey()));

    const links = Array.from(page.querySelectorAll('a'), (link) => [
      link.textContent,
      link.getAttribute('href'),
    ]);
    expect(links).toEqual([
      ['Retry', ''],
      ['Sign in again', '/login?tab=org&redirectTo=%2Fproviders%3Ftab%3Dorg'],
    ]);
  });

  it('does not let the requested address inject markup', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('fetch failed'))));
    const { middleware } = await import('../middleware');

    const request = new NextRequest(
      `http://localhost/x"'><script>1</script>?q="'><script>2</script>&amp;lt;`,
      { headers: { cookie: 'x_api_key=session-check-test-key' } }
    );

    const page = await expectSessionUnavailable(await middleware(request));

    expect(page.querySelectorAll('script')).toHaveLength(0);
    expect(page.querySelectorAll('a')).toHaveLength(2);
    const signIn = new URL(page.querySelectorAll('a')[1].getAttribute('href') ?? '', request.url);
    expect(signIn.pathname).toBe('/login');
    expect(signIn.searchParams.get('redirectTo')).toBe(
      `${request.nextUrl.pathname}${request.nextUrl.search}`
    );
  });
});
