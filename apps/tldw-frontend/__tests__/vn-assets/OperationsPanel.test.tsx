import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import OperationsPanel from '@web/components/vn-assets/OperationsPanel';
import { ApiError } from '@web/lib/api';

vi.hoisted(() => { vi.stubEnv("NEXT_PUBLIC_API_URL", "http://127.0.0.1:8000"); });
const get = vi.hoisted(() => vi.fn());
vi.mock('@web/lib/api', async (original) => ({
  ...await original<typeof import('@web/lib/api')>(),
  apiClient: { get },
}));

const empty = { registered_bytes: 0, file_count: 0 };
const used = { registered_bytes: 700, file_count: 2 };
const snapshot = {
  ...used,
  local_workers_enabled: false,
  queues: [{ queue: 'generation', health: 'unknown', diagnostic: 'no_heartbeat', queued: 1, active: 3, failed: 4 }],
  by_review_status: { draft: empty, approved: used, rejected: empty, hidden: empty },
  cleanup_history: [{ audit_id: 6, pack_id: 11, updated_at: '2026-11-28', status: 'partial_failure',
    files_deleted: 5, reclaimed_bytes: 152, blocked_count: 1 }],
};
const captureCurrent = () => ({ scope: { server: 'https://example.org', principal: '1' }, epoch: 0 });

function setup() {
  const isCurrent = vi.fn(() => true);
  render(<OperationsPanel captureCurrent={captureCurrent} isCurrent={isCurrent} />);
  const user = userEvent.setup();
  return { user, isCurrent, toggle: screen.getByRole('button', { name: /operator/i }) };
}

afterEach(() => {
  cleanup();
  get.mockReset();
});

describe('VN asset operations', () => {
  it('loads only on demand and separates global queue health from local workers and owner storage', async () => {
    get.mockResolvedValueOnce(snapshot);
    const { user, toggle } = setup();
    expect(get).not.toHaveBeenCalled();
    await user.click(toggle);
    expect(get).toHaveBeenCalledWith('/vn/vn-assets/operations', expect.objectContaining({ signal: expect.anything() }));
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(await screen.findByText(/local workers.*disabled/i)).toBeInTheDocument();
    expect(screen.getByRole('row', { name: /generation unknown 1 3 4 no heartbeat/i })).toBeInTheDocument();
    expect(screen.getByRole('row', { name: /approved 2 700/i })).toBeInTheDocument();
    expect(screen.getByRole('row', { name: /6 11 2026-11-28 partial failure 5 152 1/i })).toBeInTheDocument();
    await user.click(toggle);
    expect(screen.queryByText('generation')).toBeNull();
  });

  it.each([[403, /administrator/i], [500, /could not load/i]] as const)(
    'clears old results and hides server details after HTTP %i', async (status, message) => {
      get.mockResolvedValueOnce(snapshot).mockRejectedValueOnce(new ApiError('private path', { status }));
      const { user, toggle } = setup();
      await user.click(toggle);
      await user.click(await screen.findByRole('button', { name: /reload/i }));
      expect(await screen.findByRole('alert')).toHaveTextContent(message);
      expect(screen.queryByText('generation')).toBeNull();
      expect(screen.queryByText(/private path/)).toBeNull();
    });

  it('ignores results from a previous account', async () => {
    let finish!: (data: typeof snapshot) => void;
    get.mockReturnValueOnce(new Promise<typeof snapshot>((resolve) => { finish = resolve; }));
    const { user, toggle, isCurrent } = setup();
    await user.click(toggle);
    isCurrent.mockReturnValue(false);
    await act(async () => finish(snapshot));
    expect(screen.queryByText('generation')).toBeNull();
  });
});
