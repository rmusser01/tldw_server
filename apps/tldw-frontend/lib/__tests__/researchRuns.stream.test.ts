import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { subscribeResearchRunEvents } from '@web/lib/api/researchRuns';

vi.mock('@web/lib/api', () => ({
  apiClient: {},
  getApiBaseUrl: () => 'http://localhost/api/v1',
  buildAuthHeaders: () => ({}),
}));

const frame = (event: string, id?: number) =>
  `${id === undefined ? '' : `id: ${id}\n`}event: ${event}\ndata: {}\n\n`;

function openStream() {
  let writer!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start(controller) { writer = controller; } });
  return {
    response: new Response(body),
    send: (data: string) => writer.enqueue(new TextEncoder().encode(data)),
    disconnect: () => writer.error(new Error('Connection reset')),
  };
}

describe('Research event stream recovery', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

  it('reconnects from delivered event 32 after a partial response and replays only later rows', async () => {
    const first = openStream();
    const offsets: Array<[number, string | null]> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit) => {
      const after = Number(new URL(url).searchParams.get('after_id'));
      offsets.push([after, new Headers(init.headers).get('Last-Event-ID')]);
      if (offsets.length === 1) return first.response;
      const remaining = [31, 32, 33].filter((id) => id > after);
      return new Response(remaining.map((id) => frame(id === 33 ? 'terminal' : 'progress', id)).join(''));
    }));
    const delivered: number[] = [];
    const onError = vi.fn();
    const stop = subscribeResearchRunEvents({
      sessionId: 'test/run', afterId: 30, reconnectDelayMs: 250, onError,
      onEvent: ({ id }) => { if (id !== undefined) delivered.push(id); },
    });
    try {
      first.send(frame('progress', 31) + frame('checkpoint', 32));
      first.send(frame('snapshot') + frame('progress', 29));
      await vi.advanceTimersByTimeAsync(0);
      expect(delivered).toEqual([31, 32, 29]);
      first.disconnect();
      await vi.advanceTimersByTimeAsync(249);
      expect(offsets).toEqual([[30, '30']]);
      await vi.advanceTimersByTimeAsync(1);
      expect(offsets).toEqual([[30, '30'], [32, '32']]);
      expect(delivered).toEqual([31, 32, 29, 33]);
      expect(onError).toHaveBeenCalledTimes(1);
    } finally { stop(); }
  });

  it('finishes after delivering a terminal frame even if the connection subsequently breaks', async () => {
    const stream = openStream();
    const fetch = vi.fn().mockResolvedValue(stream.response);
    vi.stubGlobal('fetch', fetch);
    const onEvent = vi.fn();
    const onError = vi.fn();
    const stop = subscribeResearchRunEvents({ sessionId: 'finished', onEvent, onError });
    try {
      stream.send(frame('terminal', 51));
      await vi.advanceTimersByTimeAsync(0);
      stream.disconnect();
      await vi.advanceTimersByTimeAsync(10000);
      expect(onEvent).toHaveBeenCalledTimes(1);
      expect(onError).not.toHaveBeenCalled();
      expect(fetch).toHaveBeenCalledTimes(1);
    } finally { stop(); }
  });

  it('releases a scheduled reconnect immediately on unsubscribe', async () => {
    const fetch = vi.fn().mockRejectedValue(new Error('Network unavailable'));
    vi.stubGlobal('fetch', fetch);
    const stop = subscribeResearchRunEvents({ sessionId: 'leaving', onEvent: vi.fn() });
    await vi.advanceTimersByTimeAsync(0);
    expect(vi.getTimerCount()).toBe(1);
    stop();
    expect(vi.getTimerCount()).toBe(0);
    await vi.advanceTimersByTimeAsync(10000);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
