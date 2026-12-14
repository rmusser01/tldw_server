/* @vitest-environment node */
import { NextRequest } from 'next/server';
import { afterEach, expect, it, vi } from 'vitest';
import { POST } from '../[...path]/route';
import { api } from '@/lib/api-client';

afterEach(() => vi.unstubAllGlobals());

it.each([
  ['cancelJobs', '/api/v1/jobs/batch/cancel'],
  ['requeueQuarantinedJobs', '/api/v1/jobs/batch/requeue_quarantined'],
] as const)('forwards the confirmed %s for exactly one job through the proxy', async (method, path) => {
  const upstream: Request[] = [];
  vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
    if (url.startsWith('/api/proxy/')) return POST(new NextRequest(`http://localhost${url}`, init));
    upstream.push(new Request(url, init));
    return Response.json({ affected: 1 });
  });
  const target = { domain: 'exports', job_id: 101, dry_run: false };
  expect(await api[method](target)).toEqual({ affected: 1 });
  expect(upstream).toHaveLength(1);
  expect(new URL(upstream[0].url).pathname).toBe(path);
  expect(upstream[0].headers.get('X-Confirm')).toBe('true');
  expect(await upstream[0].json()).toEqual(target);
});
