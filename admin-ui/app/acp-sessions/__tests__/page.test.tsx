/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import ACPSessionsPage from '../page';
import { api } from '@/lib/api-client';

const confirmMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());

vi.mock('next/navigation', async () => {
  const React = await import('react');
  const router = {
    replace: (url: string) => {
      window.history.replaceState(null, '', url);
      window.dispatchEvent(new Event('popstate'));
    },
  };
  const subscribe = (notify: () => void) => {
    window.addEventListener('popstate', notify);
    return () => window.removeEventListener('popstate', notify);
  };
  return {
    useRouter: () => router,
    usePathname: () => '/acp-sessions',
    useSearchParams: () => {
      const query = React.useSyncExternalStore(subscribe, () => window.location.search);
      return React.useMemo(() => new URLSearchParams(query), [query]);
    },
  };
});

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/ResponsiveLayout', () => ({
  ResponsiveLayout: ({ children }: { children: ReactNode }) => (
    <div data-testid="layout">{children}</div>
  ),
}));

vi.mock('@/components/ui/confirm-dialog', () => ({
  useConfirm: () => confirmMock,
}));

vi.mock('@/components/ui/toast', () => ({
  useToast: () => ({
    success: toastSuccessMock,
    error: toastErrorMock,
  }),
}));

vi.mock('@/lib/api-client', () => ({
  ApiError: class extends Error {
    status: number;

    constructor(status: number, message?: string) {
      super(message);
      this.status = status;
    }
  },
  api: {
    getACPSessions: vi.fn(),
    closeACPSession: vi.fn(),
    getUsersPage: vi.fn(),
    getUser: vi.fn(),
    setSessionBudget: vi.fn(),
  },
}));

type ApiMock = {
  getACPSessions: ReturnType<typeof vi.fn>;
  closeACPSession: ReturnType<typeof vi.fn>;
  getUsersPage: ReturnType<typeof vi.fn>;
  getUser: ReturnType<typeof vi.fn>;
  setSessionBudget: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const deferred = <T,>() => {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
};

beforeEach(() => {
  window.history.replaceState(null, '', '/acp-sessions');
  apiMock.getUser.mockRejectedValue(new Error('Owner unavailable'));
  apiMock.getACPSessions.mockResolvedValue({
    sessions: [],
    total: 0,
  });
  apiMock.closeACPSession.mockResolvedValue({});
  apiMock.getUsersPage.mockResolvedValue({ items: [] });
  apiMock.setSessionBudget.mockResolvedValue({});
  confirmMock.mockResolvedValue(true);
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('ACPSessionsPage filters', () => {
  it('does not refetch while typing filters until apply is clicked', async () => {
    const user = userEvent.setup();
    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(apiMock.getACPSessions).toHaveBeenCalledTimes(1);
    });

    await user.type(screen.getByPlaceholderText('Agent type...'), 'assistant');
    await user.type(screen.getByPlaceholderText('User ID...'), '42');

    expect(apiMock.getACPSessions).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole('button', { name: 'Apply' }));

    await waitFor(() => {
      expect(apiMock.getACPSessions).toHaveBeenCalledTimes(2);
    });
    expect(apiMock.getACPSessions).toHaveBeenLastCalledWith({
      agent_type: 'assistant',
      user_id: '42',
      limit: '20',
      offset: '0',
    });
  });

  it('resolves distinct visible owners even when their directory entries are past 200', async () => {
    apiMock.getACPSessions.mockResolvedValue({ sessions: [
      makeSession({ session_id: 'a', user_id: 201 }), makeSession({ session_id: 'b', user_id: 201 }),
      makeSession({ session_id: 'c', user_id: 202 }),
    ], total: 3 });
    const directory = Array.from({ length: 201 }, (_, index) => ({ id: index + 1, username: `User-${index + 1}` }));
    apiMock.getUser.mockImplementation(async (id: string) => {
      const owner = directory[Number(id) - 1];
      if (!owner) throw new Error('Missing');
      return owner;
    });
    render(<ACPSessionsPage />);
    expect(await screen.findAllByText('User-201')).toHaveLength(2);
    expect(screen.getByText(/202.*unavailable/i)).toBeInTheDocument();
    expect(apiMock.getUser.mock.calls.flat().sort()).toEqual(['201', '202']);
    expect(apiMock.getUsersPage).not.toHaveBeenCalled();
  });

  it('pages through filtered sessions, restores the URL and identifies the export scope', async () => {
    const rows = Array.from({ length: 101 }, (_, index) => makeSession({
      session_id: `s-${index}`, name: `Session-${index}`,
    }));
    apiMock.getACPSessions.mockImplementation(async (params: Record<string, string>) => {
      const start = Number(params.offset || 0);
      const size = Number(params.limit || 100);
      return { sessions: rows.slice(start, start + size), total: rows.length };
    });
    const user = userEvent.setup();
    const view = render(<ACPSessionsPage />);
    await screen.findByText('Session-0');
    await user.click(screen.getByRole('button', { name: 'Go to page 6' }));
    expect(await screen.findByText('Session-100')).toBeInTheDocument();
    expect(screen.queryByText('Session-0')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /export current page/i })).toBeInTheDocument();
    view.unmount();
    render(<ACPSessionsPage />);
    await screen.findByText('Session-100');
    await user.type(screen.getByPlaceholderText('User ID...'), '9');
    await user.click(screen.getByRole('button', { name: 'Apply' }));
    await screen.findByText('Session-0');
    expect(apiMock.getACPSessions.mock.calls.map(([p]) => [p.offset, p.user_id])).toEqual([
      ['0', undefined], ['100', undefined], ['100', undefined], ['0', '9'],
    ]);
  });

  it('ignores slower stale responses from older session loads', async () => {
    const initialRequest = deferred<{ sessions: ReturnType<typeof makeSession>[]; total: number }>();
    const filteredRequest = deferred<{ sessions: ReturnType<typeof makeSession>[]; total: number }>();
    apiMock.getACPSessions
      .mockReturnValueOnce(initialRequest.promise)
      .mockReturnValueOnce(filteredRequest.promise);

    const user = userEvent.setup();
    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(apiMock.getACPSessions).toHaveBeenCalledTimes(1);
    });

    await user.type(screen.getByPlaceholderText('Agent type...'), 'assistant');
    await user.click(screen.getByRole('button', { name: 'Apply' }));

    await waitFor(() => {
      expect(apiMock.getACPSessions).toHaveBeenCalledTimes(2);
    });

    filteredRequest.resolve({
      sessions: [makeSession({ session_id: 'sess-fresh', name: 'Fresh Session', agent_type: 'assistant' })],
      total: 1,
    });

    await screen.findByText('Fresh Session');

    initialRequest.resolve({
      sessions: [makeSession({ session_id: 'sess-stale', name: 'Stale Session' })],
      total: 1,
    });

    await waitFor(() => {
      expect(screen.getByText('Fresh Session')).toBeInTheDocument();
      expect(screen.queryByText('Stale Session')).not.toBeInTheDocument();
    });
  });
});

// ---------------------------------------------------------------------------
// Helpers for extended tests
// ---------------------------------------------------------------------------

const makeSession = (overrides: Record<string, unknown> = {}) => ({
  session_id: 'sess-aaaa-bbbb-cccc-dddddddddddd',
  user_id: 1,
  agent_type: 'codex',
  name: 'Test Session',
  status: 'active',
  created_at: '2026-03-20T10:00:00Z',
  last_activity_at: '2026-03-27T12:00:00Z',
  message_count: 15,
  usage: { prompt_tokens: 5000, completion_tokens: 3000, total_tokens: 8000 },
  tags: [],
  has_websocket: false,
  model: 'claude-opus-4-6',
  estimated_cost_usd: 0.42,
  token_budget: null,
  auto_terminate_at_budget: false,
  budget_exhausted: false,
  budget_remaining: null,
  ...overrides,
});

describe('ACPSessionsPage - budget progress bar', () => {
  it('renders budget progress bar when token_budget is set', async () => {
    apiMock.getACPSessions.mockResolvedValue({
      sessions: [
        makeSession({
          token_budget: 100000,
          usage: { prompt_tokens: 30000, completion_tokens: 10000, total_tokens: 40000 },
          auto_terminate_at_budget: true,
        }),
      ],
      total: 1,
    });

    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(screen.getByTestId('budget-progress')).toBeInTheDocument();
    });

    const progressBar = screen.getByRole('progressbar');
    expect(progressBar).toBeInTheDocument();
    expect(progressBar.getAttribute('aria-valuenow')).toBe('40');
    expect(screen.getByText('40%')).toBeInTheDocument();
    // Auto-terminate indicator
    expect(screen.getByText('(auto)')).toBeInTheDocument();
  });

  it('renders exhausted badge when budget is used up', async () => {
    apiMock.getACPSessions.mockResolvedValue({
      sessions: [
        makeSession({
          token_budget: 10000,
          usage: { prompt_tokens: 7000, completion_tokens: 5000, total_tokens: 12000 },
          budget_exhausted: true,
        }),
      ],
      total: 1,
    });

    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(screen.getByTestId('budget-exhausted')).toBeInTheDocument();
    });
    expect(screen.getByText('Exhausted')).toBeInTheDocument();
  });
});

describe('ACPSessionsPage - Set Budget dialog', () => {
  it('opens Set Budget dialog when budget button is clicked', async () => {
    const user = userEvent.setup();
    apiMock.getACPSessions.mockResolvedValue({
      sessions: [makeSession()],
      total: 1,
    });

    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(screen.getByText('Test Session')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Set budget' }));

    await waitFor(() => {
      expect(screen.getByText('Set Token Budget')).toBeInTheDocument();
    });

    expect(screen.getByTestId('budget-input')).toBeInTheDocument();
    expect(screen.getByTestId('budget-auto-terminate')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /set budget/i })).toBeInTheDocument();
  });
});

describe('ACPSessionsPage - auto-refresh indicator', () => {
  it('shows auto-refresh toggle and last updated label', async () => {
    apiMock.getACPSessions.mockResolvedValue({
      sessions: [makeSession()],
      total: 1,
    });

    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(screen.getByText('Test Session')).toBeInTheDocument();
    });

    // Auto-refresh toggle should be present
    const toggleBtn = screen.getByTestId('auto-refresh-toggle');
    expect(toggleBtn).toBeInTheDocument();
    expect(toggleBtn.getAttribute('aria-label')).toBe('Pause auto-refresh');

    // Last updated label should appear after data loads
    expect(screen.getByTestId('last-updated-label')).toBeInTheDocument();
  });

  it('toggles auto-refresh label on click', async () => {
    const user = userEvent.setup();
    apiMock.getACPSessions.mockResolvedValue({
      sessions: [makeSession()],
      total: 1,
    });

    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(screen.getByText('Test Session')).toBeInTheDocument();
    });

    const toggleBtn = screen.getByTestId('auto-refresh-toggle');
    expect(toggleBtn.getAttribute('aria-label')).toBe('Pause auto-refresh');

    await user.click(toggleBtn);

    expect(toggleBtn.getAttribute('aria-label')).toBe('Resume auto-refresh');
  });
});

describe('ACPSessionsPage - cost column', () => {
  it('renders estimated cost for sessions', async () => {
    apiMock.getACPSessions.mockResolvedValue({
      sessions: [
        makeSession({ estimated_cost_usd: 1.75, model: 'claude-opus-4-6' }),
      ],
      total: 1,
    });

    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(screen.getByText('$1.75')).toBeInTheDocument();
    });

    // Model name should be shown
    expect(screen.getByText('claude-opus-4-6')).toBeInTheDocument();
  });

  it('renders em-dash for null cost', async () => {
    apiMock.getACPSessions.mockResolvedValue({
      sessions: [
        makeSession({ estimated_cost_usd: null, model: null }),
      ],
      total: 1,
    });

    render(<ACPSessionsPage />);

    await waitFor(() => {
      expect(screen.getByText('Test Session')).toBeInTheDocument();
    });

    // The cost cell should contain an em-dash character
    const costCells = screen.getAllByText('\u2014');
    expect(costCells.length).toBeGreaterThan(0);
  });
});
