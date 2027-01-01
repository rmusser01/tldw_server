/* @vitest-environment jsdom */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { downloadExportFile, getFilenameFromDisposition, triggerBlobDownload } from './export-download';
import { exportData } from './export';

const { buildProxyUrl, buildAuthHeaders } = vi.hoisted(() => ({
  buildProxyUrl: vi.fn((endpoint: string) => `/api/proxy${endpoint}`),
  buildAuthHeaders: vi.fn(() => ({
    'X-API-KEY': 'test-key',
  })),
}));

vi.mock('@/lib/http', () => ({
  buildAuthHeaders,
  buildProxyUrl,
}));

describe('export-download', () => {
  const fetchMock = vi.fn<typeof fetch>();
  const createObjectURLMock = vi.fn<(blob: Blob) => string>(() => 'blob:download');
  const revokeObjectURLMock = vi.fn();

  beforeEach(() => {
    createObjectURLMock.mockClear();
    revokeObjectURLMock.mockClear();
    vi.stubGlobal('fetch', fetchMock);
    Object.defineProperty(window.URL, 'createObjectURL', {
      configurable: true,
      value: createObjectURLMock,
    });
    Object.defineProperty(window.URL, 'revokeObjectURL', {
      configurable: true,
      value: revokeObjectURLMock,
    });
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('parses filename and filename* content-disposition values', () => {
    expect(getFilenameFromDisposition('attachment; filename="users.csv"')).toBe('users.csv');
    expect(getFilenameFromDisposition("attachment; filename*=UTF-8''usage%20report.csv")).toBe('usage report.csv');
    expect(getFilenameFromDisposition(null)).toBeNull();
  });

  it('releases the anchor and its object URL even if the browser refuses the click', () => {
    vi.mocked(HTMLAnchorElement.prototype.click).mockImplementationOnce(() => { throw new Error('Click failed'); });
    const blob = new Blob(['fixture']);
    expect(() => triggerBlobDownload(blob, 'fixture.txt')).toThrow('Click failed');
    expect(document.querySelector('a[download="fixture.txt"]')).toBeNull();
    expect(revokeObjectURLMock).toHaveBeenCalledWith('blob:download');
  });

  it.each(['csv', 'json'] as const)('hands off the original %s content once', async (format) => {
    const data = [{ name: 'One, "two"' }];
    const append = vi.spyOn(document.body, 'appendChild');
    exportData({ data, filename: 'fixture', format });
    const anchor = append.mock.calls[0][0] as HTMLAnchorElement;
    expect(anchor.download).toMatch(new RegExp(`^fixture-\\d{4}-\\d{2}-\\d{2}\\.${format}$`));
    expect(anchor.isConnected).toBe(false);
    expect(HTMLAnchorElement.prototype.click).toHaveBeenCalledTimes(1);
    expect(revokeObjectURLMock).toHaveBeenCalledExactlyOnceWith('blob:download');
    const reader = new FileReader();
    const content = new Promise((resolve) => { reader.onload = () => resolve(reader.result); });
    reader.readAsText(createObjectURLMock.mock.calls[0][0]);
    expect(await content).toBe(format === 'csv' ? 'name\n"One, ""two"""' : JSON.stringify(data, null, 2));
  });

  it('downloads using filename from content-disposition header', async () => {
    fetchMock.mockResolvedValue(new Response('csv-data', {
      status: 200,
      headers: {
        'content-disposition': "attachment; filename*=UTF-8''usage%20report.csv",
      },
    }));
    const appendSpy = vi.spyOn(document.body, 'appendChild');
    await downloadExportFile({
      endpoint: '/admin/usage/daily/export.csv',
      params: { start: '2026-02-01', end: '2026-02-15' },
      fallbackFilename: 'fallback.csv',
    });

    expect(buildProxyUrl).toHaveBeenCalledWith('/admin/usage/daily/export.csv?start=2026-02-01&end=2026-02-15');
    expect(buildAuthHeaders).toHaveBeenCalledWith();
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/proxy/admin/usage/daily/export.csv?start=2026-02-01&end=2026-02-15',
      expect.objectContaining({
        credentials: 'include',
        headers: { 'X-API-KEY': 'test-key' },
      }),
    );
    expect(HTMLAnchorElement.prototype.click).toHaveBeenCalledTimes(1);
    const anchor = appendSpy.mock.calls[0]?.[0] as HTMLAnchorElement;
    expect(anchor.download).toBe('usage report.csv');
    expect(createObjectURLMock).toHaveBeenCalledTimes(1);
    expect(revokeObjectURLMock).toHaveBeenCalledWith('blob:download');
  });

  it('falls back to provided filename when content-disposition is missing', async () => {
    fetchMock.mockResolvedValue(new Response('csv-data', { status: 200 }));
    const appendSpy = vi.spyOn(document.body, 'appendChild');

    await downloadExportFile({
      endpoint: '/admin/users/export',
      params: {},
      fallbackFilename: 'users.csv',
    });

    const anchor = appendSpy.mock.calls[0]?.[0] as HTMLAnchorElement;
    expect(anchor.download).toBe('users.csv');
  });

  it('throws timeout error when fetch aborts by timeout', async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation((_url: string | URL | Request, init?: RequestInit) => {
      return new Promise((_resolve, reject) => {
        const signal = init?.signal;
        if (signal) {
          signal.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'));
          }, { once: true });
        }
      });
    });

    const downloadPromise = downloadExportFile({
      endpoint: '/admin/audit-log/export',
      params: {},
      fallbackFilename: 'audit.csv',
      timeoutMs: 10,
    });

    const assertion = expect(downloadPromise).rejects.toThrow('Download aborted: timeout');
    await vi.advanceTimersByTimeAsync(10);
    await assertion;
  });

  it('throws response body text when the server responds with an error', async () => {
    fetchMock.mockResolvedValue(new Response('service unavailable', { status: 503 }));

    await expect(downloadExportFile({
      endpoint: '/admin/usage/top/export.csv',
      params: {},
      fallbackFilename: 'usage_top.csv',
    })).rejects.toThrow('service unavailable');
  });
});
