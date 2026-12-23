/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import JobsPage from '../page';
import { api } from '@/lib/api-client';

const confirmMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());
const toastInfoMock = vi.hoisted(() => vi.fn());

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
    info: toastInfoMock,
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
    getJobsThroughput: vi.fn(),
    getJobsStats: vi.fn(),
    getJobs: vi.fn(),
    getJobsStale: vi.fn(),
    getJobSlaPolicies: vi.fn(),
    getJobSlaBreaches: vi.fn(),
    getMonitoringMetrics: vi.fn(),
    getMetricsText: vi.fn(),
    getJobDetail: vi.fn(),
    getJobAttachments: vi.fn(),
    createJobSlaPolicy: vi.fn(),
    deleteJobSlaPolicy: vi.fn(),
    cancelJobs: vi.fn(),
    retryJobsNow: vi.fn(),
    requeueQuarantinedJobs: vi.fn(),
  },
}));

type ApiMock = {
  getJobsThroughput: ReturnType<typeof vi.fn>;
  getJobsStats: ReturnType<typeof vi.fn>;
  getJobs: ReturnType<typeof vi.fn>;
  getJobsStale: ReturnType<typeof vi.fn>;
  getJobSlaPolicies: ReturnType<typeof vi.fn>;
  getJobSlaBreaches: ReturnType<typeof vi.fn>;
  getMonitoringMetrics: ReturnType<typeof vi.fn>;
  getMetricsText: ReturnType<typeof vi.fn>;
  getJobDetail: ReturnType<typeof vi.fn>;
  getJobAttachments: ReturnType<typeof vi.fn>;
  createJobSlaPolicy: ReturnType<typeof vi.fn>;
  deleteJobSlaPolicy: ReturnType<typeof vi.fn>;
  cancelJobs: ReturnType<typeof vi.fn>;
  retryJobsNow: ReturnType<typeof vi.fn>;
  requeueQuarantinedJobs: ReturnType<typeof vi.fn>;
};

const apiMock = api as unknown as ApiMock;

const jobsResponse = [
  {
    id: 101,
    uuid: 'job-101',
    domain: 'exports',
    queue: 'default',
    job_type: 'root-task',
    status: 'processing',
    retry_count: 0,
    max_retries: 3,
    created_at: '2026-02-17T12:00:00Z',
    started_at: '2026-02-17T12:01:00Z',
  },
  {
    id: 102,
    uuid: 'job-102',
    domain: 'exports',
    queue: 'default',
    job_type: 'child-task',
    status: 'queued',
    retry_count: 0,
    max_retries: 3,
    created_at: '2026-02-17T12:02:00Z',
    parent_id: 101,
  },
];

beforeEach(() => {
  confirmMock.mockResolvedValue(true);
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();

  apiMock.getJobsThroughput.mockResolvedValue({ completed: 0, average_processing_seconds: null });
  apiMock.getJobsStats.mockResolvedValue([
    { domain: 'exports', queue: 'default', job_type: 'root-task', queued: 1, scheduled: 0, processing: 1, quarantined: 0 },
  ]);
  apiMock.getJobs.mockResolvedValue(jobsResponse);
  apiMock.getJobsStale.mockResolvedValue([]);
  apiMock.getJobSlaPolicies.mockResolvedValue([]);
  apiMock.getJobSlaBreaches.mockResolvedValue([]);
  apiMock.getMonitoringMetrics.mockResolvedValue([
    { timestamp: '2026-02-17T11:00:00Z', queue_depth: 4 },
    { timestamp: '2026-02-17T12:00:00Z', queue_depth: 7 },
    { timestamp: '2026-02-17T13:00:00Z', queue_depth: 3 },
  ]);
  apiMock.getMetricsText.mockResolvedValue('jobs_queue_depth 3');
  apiMock.getJobAttachments.mockResolvedValue([]);
  apiMock.getJobDetail.mockImplementation(async (jobId: string | number) => {
    if (Number(jobId) === 101) {
      return {
        ...jobsResponse[0],
        payload: { child_job_ids: [102] },
        result: null,
      };
    }
    return {
      ...jobsResponse[1],
      payload: { parent_id: 101 },
      result: null,
    };
  });
  apiMock.createJobSlaPolicy.mockResolvedValue({});
  apiMock.deleteJobSlaPolicy.mockResolvedValue({});
  apiMock.cancelJobs.mockResolvedValue({});
  apiMock.retryJobsNow.mockResolvedValue({});
  apiMock.requeueQuarantinedJobs.mockResolvedValue({});
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe('JobsPage', () => {
  it.each([
    ['Cancel job', 'queued', 'cancelJobs', 'Job cancelled'],
    ['Retry job', 'failed', 'retryJobsNow', 'Job retried'],
    ['Requeue job', 'quarantined', 'requeueQuarantinedJobs', 'Job requeued'],
  ] as const)('reports only an actual change for %s', async (action, status, method, successTitle) => {
    const user = userEvent.setup();
    apiMock.getJobs.mockResolvedValue([{ ...jobsResponse[0], status }]);
    const mutation = apiMock[method];
    mutation.mockResolvedValueOnce({ affected: 1 }).mockResolvedValueOnce({ affected: 0 });
    confirmMock.mockResolvedValueOnce(false);
    render(<JobsPage />);
    const trigger = () => screen.findByRole('button', { name: action });
    await user.click(await trigger());
    expect(mutation).not.toHaveBeenCalled();
    await user.click(await trigger());
    expect(mutation).toHaveBeenCalledWith(expect.objectContaining({ domain: 'exports', job_id: 101, dry_run: false }));
    expect(toastSuccessMock).toHaveBeenCalledWith(successTitle, expect.stringContaining('101'));
    const priorLoads = apiMock.getJobs.mock.calls.length;
    await user.click(await trigger());
    expect(toastSuccessMock).toHaveBeenCalledTimes(1);
    expect(toastInfoMock).toHaveBeenCalledWith('No change', expect.stringContaining('101'));
    expect(apiMock.getJobs.mock.calls.length).toBeGreaterThan(priorLoads);
  });

  it('shows the full-day throughput regardless of recent-list status or page size', async () => {
    apiMock.getJobsThroughput.mockResolvedValue({ completed: 150, average_processing_seconds: null });
    const user = userEvent.setup();
    render(<JobsPage />);
    await waitFor(() => expect(screen.getByTestId('queue-throughput-completed').textContent).toBe('150'));
    await user.selectOptions(screen.getByLabelText('Status'), 'queued');
    await user.clear(screen.getByLabelText('Limit'));
    await user.type(screen.getByLabelText('Limit'), '10');
    await user.click(screen.getByRole('button', { name: 'Apply filters' }));
    expect(screen.getByTestId('queue-throughput-jobs-per-hour').textContent).toBe('6.25');
    expect(screen.getByTestId('queue-throughput-avg-processing').textContent).toBe('Unavailable');
    expect(apiMock.getJobsThroughput).toHaveBeenCalledTimes(1);
  });

  it('distinguishes a failed throughput read, no duration samples and measured zero', async () => {
    apiMock.getJobsThroughput.mockRejectedValueOnce(new Error('aggregate offline'))
      .mockResolvedValueOnce({ completed: 0, average_processing_seconds: 0 });
    render(<JobsPage />);
    await screen.findByText('Queue throughput unavailable.');
    expect(screen.getByTestId('queue-throughput-completed').textContent).toBe('Unavailable');
    await userEvent.setup().click(screen.getByRole('button', { name: 'Retry queue throughput' }));
    await waitFor(() => expect(screen.getByTestId('queue-throughput-completed').textContent).toBe('0'));
    expect(screen.getByTestId('queue-throughput-avg-processing').textContent).toContain('0');
  });

  it('retries a failed panel without hiding known jobs or claiming an empty result', async () => {
    apiMock.getJobsStale.mockRejectedValueOnce(new Error('stale source offline'));
    const user = userEvent.setup();
    render(<JobsPage />);
    await screen.findByText('Stale jobs unavailable.');
    expect(screen.queryByText('No stale jobs detected.')).toBeNull();
    expect(await screen.findByText('Jobs table with 2 rows.')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Retry stale jobs' }));
    expect(await screen.findByText('No stale jobs detected.')).toBeInTheDocument();
    expect(apiMock.getJobs).toHaveBeenCalledTimes(1);
  });

  it('keeps draft filters local and ignores an older refresh and an older applied result', async () => {
    const user = userEvent.setup();
    render(<JobsPage />);
    await screen.findByText('Jobs table with 2 rows.');
    let oldRefresh!: (rows: unknown[]) => void;
    let oldFilter!: (error: Error) => void;
    apiMock.getJobs.mockImplementationOnce(() => new Promise(resolve => { oldRefresh = resolve; }))
      .mockImplementationOnce(() => new Promise((_resolve, reject) => { oldFilter = reject; }))
      .mockResolvedValueOnce([]);
    await user.click(screen.getByRole('button', { name: 'Refresh', exact: true }));
    const input = screen.getByLabelText('Queue', { exact: true });
    const policyCalls = apiMock.getJobSlaPolicies.mock.calls.length;
    const historyCalls = apiMock.getMonitoringMetrics.mock.calls.length;
    await user.type(input, 'alpha');
    expect(apiMock.getJobs).toHaveBeenCalledTimes(2);
    expect(apiMock.getJobSlaPolicies).toHaveBeenCalledTimes(policyCalls);
    expect(apiMock.getMonitoringMetrics).toHaveBeenCalledTimes(historyCalls);
    await user.click(screen.getByRole('button', { name: 'Apply filters' }));
    await waitFor(() => expect(apiMock.getJobs).toHaveBeenCalledTimes(3));
    expect(apiMock.getJobs).toHaveBeenLastCalledWith(expect.objectContaining({ queue: 'alpha' }), expect.any(AbortSignal));
    const alphaSignal = apiMock.getJobs.mock.calls.at(-1)?.[1];
    await user.clear(input);
    await user.type(input, 'beta');
    await user.click(screen.getByRole('button', { name: 'Apply filters' }));
    await screen.findByText('No jobs found.');
    expect(alphaSignal?.aborted).toBe(true);
    await act(async () => { oldRefresh(jobsResponse); oldFilter(new Error('obsolete failure')); });
    expect(screen.getByText('No jobs found.')).toBeInTheDocument();
    expect(screen.queryByText('Recent jobs unavailable.')).toBeNull();
    apiMock.getJobs.mockRejectedValueOnce(new Error('current failure'));
    await user.click(screen.getByRole('button', { name: 'Refresh', exact: true }));
    expect(await screen.findByText('Recent jobs unavailable.')).toBeInTheDocument();
    expect(screen.queryByText('No jobs found.')).toBeNull();
  });

  it('renders queue depth chart and queue throughput metrics', async () => {
    render(<JobsPage />);

    expect(await screen.findByTestId('queue-depth-chart')).toBeInTheDocument();
    const liveRegion = screen.getByTestId('jobs-queue-stats-live-region');
    expect(liveRegion.getAttribute('aria-live')).toBe('polite');
    expect(liveRegion.getAttribute('role')).toBe('status');
    expect(screen.getByText('Queue stats table with 1 rows.')).toBeInTheDocument();
    expect(screen.getByTestId('queue-depth-current').textContent).toContain('3');
    expect(screen.getByTestId('queue-depth-peak').textContent).toContain('7');
    expect(screen.getByTestId('queue-throughput-completed').textContent).toContain('0');
  });

  it('does not fabricate queue depth history from a single metrics text snapshot', async () => {
    apiMock.getMonitoringMetrics.mockResolvedValue([]);
    apiMock.getMetricsText.mockResolvedValue('jobs_queue_depth 91');

    render(<JobsPage />);

    expect(await screen.findByText('No queue depth samples in the last 24 hours.')).toBeInTheDocument();
    expect(screen.queryByTestId('queue-depth-chart')).not.toBeInTheDocument();
    expect(screen.queryByTestId('queue-depth-current')).not.toBeInTheDocument();
    expect(screen.queryByTestId('queue-depth-peak')).not.toBeInTheDocument();
  });

  it.each([[404, 'Queue history is unsupported by this server.'], [503, 'Queue depth history could not be loaded.']])('distinguishes a history response with status %d', async (status, message) => {
    apiMock.getMonitoringMetrics.mockRejectedValue(Object.assign(new Error('History unavailable'), { status }));
    render(<JobsPage />);
    expect(await screen.findByText(String(message))).toBeInTheDocument();
    expect(screen.queryByTestId('queue-depth-current')).not.toBeInTheDocument();
  });

  it('keeps missing queue depth out of the chart while preserving a measured zero', async () => {
    apiMock.getMonitoringMetrics.mockResolvedValue({ items: [{ timestamp: '2026-02-17T11:00:00Z', cpu: 35 }, { timestamp: '2026-02-17T12:00:00Z', queue_depth: 0 }] });
    render(<JobsPage />);
    expect((await screen.findByTestId('queue-depth-current')).textContent).toBe('0');
    expect(screen.getByTestId('queue-depth-chart').children).toHaveLength(1);
  });

  it('renders dependency rows for related parent/child jobs', async () => {
    render(<JobsPage />);

    await screen.findByText('Job Dependencies');
    expect(await screen.findByTestId('job-dependency-row-101-102')).toBeInTheDocument();
    expect(screen.getByText('Child references parent')).toBeInTheDocument();
  });

  it('shows related jobs in detail modal when a job has dependencies', async () => {
    const user = userEvent.setup();
    render(<JobsPage />);

    const viewButtons = await screen.findAllByRole('button', { name: /view/i });
    await user.click(viewButtons[0]);

    await waitFor(() => {
      expect(apiMock.getJobDetail).toHaveBeenCalledWith(101, { domain: 'exports', job_uuid: 'job-101' }, expect.any(AbortSignal));
    });

    const relatedJobsSection = await screen.findByTestId('job-related-jobs');
    expect(within(relatedJobsSection).getByText('Related Jobs')).toBeInTheDocument();
    expect(within(relatedJobsSection).getByRole('button', { name: /Job 102/i })).toBeInTheDocument();
  });

  it('shows SLA breach badges on breaching jobs', async () => {
    apiMock.getJobSlaBreaches.mockResolvedValue([
      {
        job_id: 101,
        domain: 'exports',
        queue: 'default',
        job_type: 'root-task',
        status: 'processing',
        breach_kinds: ['duration'],
        processing_seconds: 7200,
        max_processing_seconds: 3600,
      },
    ]);

    render(<JobsPage />);

    const breachBadge = await screen.findByTestId('sla-breach-badge-101');
    expect(breachBadge).toBeInTheDocument();
    expect(breachBadge.textContent).toBe('SLA');
  });

  it('shows breach count in the SLA Policies card header', async () => {
    apiMock.getJobSlaBreaches.mockResolvedValue([
      {
        job_id: 101,
        domain: 'exports',
        queue: 'default',
        job_type: 'root-task',
        status: 'processing',
        breach_kinds: ['duration'],
      },
      {
        job_id: 102,
        domain: 'exports',
        queue: 'default',
        job_type: 'child-task',
        status: 'queued',
        breach_kinds: ['queue_latency'],
      },
    ]);

    render(<JobsPage />);

    const breachCount = await screen.findByTestId('sla-breach-count');
    expect(breachCount).toBeInTheDocument();
    expect(breachCount.textContent).toBe('2 breaches');
  });

  it('does not show breach badges when there are no breaches', async () => {
    apiMock.getJobSlaBreaches.mockResolvedValue([]);

    render(<JobsPage />);

    await screen.findByText('SLA Policies');
    expect(screen.queryByTestId('sla-breach-count')).not.toBeInTheDocument();
    expect(screen.queryByTestId('sla-breach-badge-101')).not.toBeInTheDocument();
  });

  it('renders SLA policies with delete button', async () => {
    apiMock.getJobSlaPolicies.mockResolvedValue([
      {
        domain: 'exports',
        queue: 'default',
        job_type: 'export',
        max_queue_latency_seconds: 300,
        max_duration_seconds: 3600,
        enabled: true,
      },
    ]);

    render(<JobsPage />);

    await screen.findByText('export');
    expect(screen.getByRole('button', { name: /delete policy/i })).toBeInTheDocument();
  });

  it('prefers job-specific SLA policies over the generic fallback', async () => {
    apiMock.getJobs.mockResolvedValue([
      {
        id: 201,
        uuid: 'job-201',
        domain: 'exports',
        queue: 'default',
        job_type: 'root-task',
        status: 'completed',
        retry_count: 0,
        max_retries: 3,
        created_at: '2026-02-17T12:00:00Z',
        started_at: '2026-02-17T12:01:00Z',
        completed_at: '2026-02-17T12:04:00Z',
      },
    ]);
    apiMock.getJobSlaPolicies.mockResolvedValue([
      { id: 1, enabled: true, job_type: null, max_processing_time_seconds: 60 },
      { id: 2, enabled: true, job_type: 'root-task', max_processing_time_seconds: 600 },
    ]);

    render(<JobsPage />);

    expect(await screen.findByText('Jobs')).toBeInTheDocument();
    await waitFor(() => {
      expect(apiMock.getJobs).toHaveBeenCalled();
      expect(apiMock.getJobSlaPolicies).toHaveBeenCalled();
      expect(screen.queryByText('SLA')).not.toBeInTheDocument();
    });
  });

  it('creates a policy using only the server-supported identity and thresholds', async () => {
    const user = userEvent.setup();
    render(<JobsPage />);

    await screen.findByText('SLA Policies');
    await user.click(screen.getByRole('button', { name: 'New Policy' }));

    expect(screen.queryByLabelText('Policy Name')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Create Policy' }));

    await waitFor(() => {
      expect(toastErrorMock).toHaveBeenCalledWith('Job type required', 'Please enter a backend job type');
    });
    expect(apiMock.createJobSlaPolicy).not.toHaveBeenCalled();

    await user.type(screen.getByLabelText('Job Type'), 'export_job');
    await user.click(screen.getByRole('button', { name: 'Create Policy' }));

    await waitFor(() => {
      expect(apiMock.createJobSlaPolicy).toHaveBeenCalledWith({
        domain: 'default', queue: 'default', job_type: 'export_job', enabled: true,
        max_queue_latency_seconds: 300, max_duration_seconds: 3600,
      });
    });
  });
  it('renders the real attachment metadata scoped to the selected job', async () => {
    const user = userEvent.setup();
    apiMock.getJobAttachments.mockResolvedValue([
      { id: 12, kind: 'log', content_text: 'finished fixture phase', url: null, created_at: '2026-02-17T12:03:00Z' },
      { id: 13, kind: 'artifact', content_text: null, url: 'https://fixture.invalid/file', created_at: '2026-02-17T12:03:00Z' },
    ]);
    render(<JobsPage />);
    await user.click((await screen.findAllByRole('button', { name: /^view$/i }))[0]);
    expect(await screen.findByText('finished fixture phase')).toBeInTheDocument();
    expect(screen.getByText('https://fixture.invalid/file')).toBeInTheDocument();
    expect(apiMock.getJobAttachments).toHaveBeenCalledWith(101, { domain: 'exports', job_uuid: 'job-101' }, expect.any(AbortSignal));
  });

  it.each([true, false])('distinguishes unavailable attachments from an empty job (outage=%s)', async outage => {
    if (outage) apiMock.getJobAttachments.mockRejectedValue(Object.assign(new Error('Not found'), { status: 404 }));
    const user = userEvent.setup();
    render(<JobsPage />);
    await user.click((await screen.findAllByRole('button', { name: /^view$/i }))[0]);
    expect(await screen.findByText(outage ? /attachments unavailable/i : /no attachments for this job/i)).toBeInTheDocument();
  });

  it('disables SLA creation when policies are unavailable and reports unavailable breaches independently', async () => {
    apiMock.getJobSlaPolicies.mockRejectedValue(Object.assign(new Error('Not found'), { status: 404 }));
    apiMock.getJobSlaBreaches.mockRejectedValue(new Error('Unavailable'));
    render(<JobsPage />);
    expect(await screen.findByText('SLA policies unavailable.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'New Policy' })).toBeDisabled();
    expect(screen.getByText(/SLA breaches unavailable/i)).toBeInTheDocument();
  });

  it('ignores late attachment results for a job that was closed', async () => {
    let finishOld: (rows: unknown[]) => void = () => {};
    apiMock.getJobAttachments.mockImplementationOnce(() => new Promise(resolve => { finishOld = resolve; }));
    apiMock.getJobAttachments.mockResolvedValueOnce([{ id: 2, kind: 'log', content_text: 'current job attachment' }]);
    const user = userEvent.setup();
    render(<JobsPage />);
    await user.click((await screen.findAllByRole('button', { name: /^view$/i }))[0]);
    await screen.findByText('Loading attachments...');
    await user.keyboard('{Escape}');
    await user.click((await screen.findAllByRole('button', { name: /^view$/i }))[1]);
    await screen.findByText('current job attachment');
    finishOld([{ id: 1, kind: 'log', content_text: 'obsolete job' }]);
    await waitFor(() => expect(screen.getByText('current job attachment')).toBeInTheDocument());
    expect(screen.queryByText('obsolete job')).not.toBeInTheDocument();
  });

});
