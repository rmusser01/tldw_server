/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import IncidentsPage from '../page';
import { api } from '@/lib/api-client';
import { ApiError, WebhookContractError } from '@/lib/http';
import { usePagedResource } from '@/lib/use-paged-resource';
import type { IncidentItem } from '@/types/incidents';

const confirmMock = vi.hoisted(() => vi.fn());
const toastSuccessMock = vi.hoisted(() => vi.fn());
const toastErrorMock = vi.hoisted(() => vi.fn());
const reloadMock = vi.hoisted(() => vi.fn());

vi.mock('@/components/PermissionGuard', () => ({
  PermissionGuard: ({ children }: { children: ReactNode }) => <>{children}</>,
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

vi.mock('@/lib/use-url-state', () => ({
  useUrlPagination: () => ({
    page: 1,
    pageSize: 20,
    setPage: vi.fn(),
    setPageSize: vi.fn(),
    resetPagination: vi.fn(),
  }),
}));

vi.mock('@/lib/use-paged-resource', () => ({
  usePagedResource: vi.fn(),
}));

vi.mock('@/lib/api-client', () => ({
  api: {
    getUsers: vi.fn(),
    createIncident: vi.fn(),
    updateIncident: vi.fn(),
    addIncidentEvent: vi.fn(),
    deleteIncident: vi.fn(),
    notifyIncidentStakeholders: vi.fn(),
    notifyIncidentWebhooks: vi.fn(),
    getIncidentSlaMetrics: vi.fn(),
  },
}));

const apiMock = vi.mocked(api);
const usePagedResourceMock = vi.mocked(usePagedResource);

const WEBHOOK_INCIDENT: IncidentItem = {
  id: 'inc-webhook',
  version: 7,
  title: 'API gateway timeout',
  status: 'investigating',
  severity: 'high',
  summary: 'Gateway returning 504s',
  tags: ['gateway'],
  created_at: '2026-03-27T08:00:00Z',
  updated_at: '2026-03-27T08:05:00Z',
  resolved_at: null,
  assigned_to_user_id: null,
  assigned_to_label: null,
  root_cause: null,
  impact: null,
  action_items: [],
  timeline: [],
};

const showWebhookIncident = () => {
  usePagedResourceMock.mockReturnValue({
    items: [WEBHOOK_INCIDENT],
    total: 1,
    loading: false,
    error: '',
    reload: reloadMock,
  });
};

beforeEach(() => {
  window.localStorage.clear();
  confirmMock.mockResolvedValue(true);
  toastSuccessMock.mockClear();
  toastErrorMock.mockClear();
  reloadMock.mockResolvedValue(undefined);

  apiMock.getUsers.mockResolvedValue([
    { id: 1, email: 'alice@example.com', username: 'alice' },
    { id: 2, email: 'bob@example.com', username: 'bob' },
  ]);
  apiMock.createIncident.mockResolvedValue({});
  apiMock.updateIncident.mockResolvedValue({});
  apiMock.addIncidentEvent.mockResolvedValue({});
  apiMock.deleteIncident.mockResolvedValue({});
  apiMock.notifyIncidentStakeholders.mockResolvedValue({
    incident_id: '',
    command_id: `sha256:${'1'.repeat(64)}`,
    replayed: false,
    notifications: [],
  });
  apiMock.notifyIncidentWebhooks.mockResolvedValue({
    incident_id: 'inc-3',
    event_id: '22222222-2222-4222-8222-222222222222',
    event_type: 'incident.notify',
    command_id: `sha256:${'3'.repeat(64)}`,
    accepted: true,
    replayed: false,
  });
  apiMock.getIncidentSlaMetrics.mockResolvedValue({
    total_incidents: 0,
    resolved_count: 0,
    acknowledged_count: 0,
    avg_mtta_minutes: null,
    avg_mttr_minutes: null,
    p95_mtta_minutes: null,
    p95_mttr_minutes: null,
  });
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
  window.localStorage.clear();
});

describe('IncidentsPage Stage 3 workflows', () => {
  it('updates incident assignment through the backend incident patch route', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-1',
        version: 1,
        title: 'Queue latency spike',
        status: 'resolved',
        severity: 'high',
        summary: 'Elevated queue latency',
        tags: ['queue'],
        created_at: '2026-02-17T10:00:00Z',
        updated_at: '2026-02-17T10:00:00Z',
        resolved_at: '2026-02-17T10:00:00Z',
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });
    apiMock.updateIncident.mockResolvedValue({
      id: 'inc-1',
      version: 1,
      title: 'Queue latency spike',
      status: 'resolved',
      severity: 'high',
      summary: 'Elevated queue latency',
      tags: ['queue'],
      created_at: '2026-02-17T10:00:00Z',
      updated_at: '2026-02-17T10:05:00Z',
      resolved_at: '2026-02-17T10:00:00Z',
      assigned_to_user_id: 2,
      assigned_to_label: 'bob@example.com',
      root_cause: null,
      impact: null,
      action_items: [],
      timeline: [],
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await waitFor(() => {
      expect(apiMock.getUsers).toHaveBeenCalledWith({ limit: '100', admin_capable: 'true' });
    });

    const assigneeSelect = await screen.findByTestId('incident-assigned-to-inc-1');
    await user.selectOptions(assigneeSelect, '2');

    await waitFor(() => {
      expect(apiMock.updateIncident).toHaveBeenCalledWith('inc-1', {
        assigned_to_user_id: 2,
        update_message: 'Assigned to bob',
      });
    });
    expect(apiMock.addIncidentEvent).not.toHaveBeenCalled();
    expect(reloadMock).toHaveBeenCalled();
  });

  it('preserves unsaved post-mortem draft when assignment changes', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-1',
        version: 1,
        title: 'Queue latency spike',
        status: 'resolved',
        severity: 'high',
        summary: 'Elevated queue latency',
        tags: ['queue'],
        created_at: '2026-02-17T10:00:00Z',
        updated_at: '2026-02-17T10:00:00Z',
        resolved_at: '2026-02-17T10:00:00Z',
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });
    apiMock.updateIncident.mockResolvedValue({
      id: 'inc-1',
      version: 1,
      title: 'Queue latency spike',
      status: 'resolved',
      severity: 'high',
      summary: 'Elevated queue latency',
      tags: ['queue'],
      created_at: '2026-02-17T10:00:00Z',
      updated_at: '2026-02-17T10:05:00Z',
      resolved_at: '2026-02-17T10:00:00Z',
      assigned_to_user_id: 2,
      assigned_to_label: 'bob@example.com',
      root_cause: null,
      impact: null,
      action_items: [],
      timeline: [],
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByText('Post-mortem'));
    const rootCause = await screen.findByTestId('incident-root-cause-inc-1');
    const impact = screen.getByTestId('incident-impact-inc-1');

    await user.type(rootCause, 'Keep this draft root cause');
    await user.type(impact, 'Keep this draft impact');
    await user.click(screen.getByRole('button', { name: 'Add Action Item' }));
    const actionItemInput = screen.getByPlaceholderText('Describe follow-up action');
    await user.type(actionItemInput, 'Keep this draft action item');

    const assigneeSelect = screen.getByTestId('incident-assigned-to-inc-1');
    await user.selectOptions(assigneeSelect, '2');

    await waitFor(() => {
      expect(apiMock.updateIncident).toHaveBeenCalledWith('inc-1', {
        assigned_to_user_id: 2,
        update_message: 'Assigned to bob',
      });
    });

    expect((rootCause as HTMLTextAreaElement).value).toBe('Keep this draft root cause');
    expect((impact as HTMLTextAreaElement).value).toBe('Keep this draft impact');
    expect((actionItemInput as HTMLInputElement).value).toBe('Keep this draft action item');
  });

  it('preserves unsaved post-mortem draft when assignment update fails', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-1',
        version: 1,
        title: 'Queue latency spike',
        status: 'resolved',
        severity: 'high',
        summary: 'Elevated queue latency',
        tags: ['queue'],
        created_at: '2026-02-17T10:00:00Z',
        updated_at: '2026-02-17T10:00:00Z',
        resolved_at: '2026-02-17T10:00:00Z',
        assigned_to_user_id: 1,
        assigned_to_label: 'alice@example.com',
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });
    apiMock.updateIncident.mockRejectedValue(new Error('Failed to update assignment'));

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByText('Post-mortem'));
    const rootCause = await screen.findByTestId('incident-root-cause-inc-1');
    const impact = screen.getByTestId('incident-impact-inc-1');

    await user.type(rootCause, 'Retain this root cause draft');
    await user.type(impact, 'Retain this impact draft');
    await user.click(screen.getByRole('button', { name: 'Add Action Item' }));
    const actionItemInput = screen.getByPlaceholderText('Describe follow-up action');
    await user.type(actionItemInput, 'Retain this action item draft');

    const assigneeSelect = screen.getByTestId('incident-assigned-to-inc-1');
    await user.selectOptions(assigneeSelect, '2');

    await waitFor(() => {
      expect(toastErrorMock).toHaveBeenCalledWith('Failed to update assignment');
    });

    expect((assigneeSelect as HTMLSelectElement).value).toBe('1');
    expect((rootCause as HTMLTextAreaElement).value).toBe('Retain this root cause draft');
    expect((impact as HTMLTextAreaElement).value).toBe('Retain this impact draft');
    expect((actionItemInput as HTMLInputElement).value).toBe('Retain this action item draft');
  });

  it('renders backend workflow fields and assignee labels from the incident payload', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-2',
        version: 1,
        title: 'Database outage',
        status: 'resolved',
        severity: 'critical',
        summary: 'Primary DB unavailable for 4 minutes',
        tags: ['database'],
        created_at: '2026-02-17T08:00:00Z',
        updated_at: '2026-02-17T09:00:00Z',
        resolved_at: '2026-02-17T09:00:00Z',
        assigned_to_user_id: 77,
        assigned_to_label: 'oncall-admin@example.com',
        root_cause: 'Connection pool exhaustion under failover.',
        impact: 'Writes failed for 4 minutes in one region.',
        action_items: [
          { id: 'ai_keep', text: 'Add failover pool saturation alert.', done: false },
        ],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByText('Post-mortem'));
    const rootCause = await screen.findByTestId('incident-root-cause-inc-2');
    const impact = screen.getByTestId('incident-impact-inc-2');
    const assigneeSelect = screen.getByTestId('incident-assigned-to-inc-2');
    const actionItemInput = screen.getByDisplayValue('Add failover pool saturation alert.');

    expect((assigneeSelect as HTMLSelectElement).value).toBe('77');
    expect(screen.getByRole('option', { name: 'oncall-admin@example.com' })).toBeInTheDocument();
    expect((rootCause as HTMLTextAreaElement).value).toBe('Connection pool exhaustion under failover.');
    expect((impact as HTMLTextAreaElement).value).toBe('Writes failed for 4 minutes in one region.');
    expect(actionItemInput).toBeInTheDocument();
  });

  it('saves structured post-mortem fields through the backend incident patch route', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-2',
        version: 1,
        title: 'Database outage',
        status: 'resolved',
        severity: 'critical',
        summary: 'Primary DB unavailable for 4 minutes',
        tags: ['database'],
        created_at: '2026-02-17T08:00:00Z',
        updated_at: '2026-02-17T09:00:00Z',
        resolved_at: '2026-02-17T09:00:00Z',
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });
    apiMock.updateIncident.mockResolvedValue({
      id: 'inc-2',
      version: 1,
      title: 'Database outage',
      status: 'resolved',
      severity: 'critical',
      summary: 'Primary DB unavailable for 4 minutes',
      tags: ['database'],
      created_at: '2026-02-17T08:00:00Z',
      updated_at: '2026-02-17T09:05:00Z',
      resolved_at: '2026-02-17T09:00:00Z',
      assigned_to_user_id: null,
      assigned_to_label: null,
      root_cause: 'Connection pool exhaustion under failover.',
      impact: 'Writes failed for 4 minutes in one region.',
      action_items: [
        { id: 'ai_keep', text: 'Add failover pool saturation alert.', done: false },
      ],
      timeline: [],
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByText('Post-mortem'));
    const rootCause = await screen.findByTestId('incident-root-cause-inc-2');
    const impact = screen.getByTestId('incident-impact-inc-2');

    await user.type(rootCause, 'Connection pool exhaustion under failover.');
    await user.type(impact, 'Writes failed for 4 minutes in one region.');
    await user.click(screen.getByRole('button', { name: 'Add Action Item' }));
    const actionItemInput = screen.getByPlaceholderText('Describe follow-up action');
    await user.type(actionItemInput, 'Add failover pool saturation alert.');

    await user.click(screen.getByTestId('incident-save-postmortem-inc-2'));

    await waitFor(() => {
      expect(apiMock.updateIncident).toHaveBeenCalledWith(
        'inc-2',
        expect.objectContaining({
          root_cause: 'Connection pool exhaustion under failover.',
          impact: 'Writes failed for 4 minutes in one region.',
          action_items: [
            expect.objectContaining({
              text: 'Add failover pool saturation alert.',
              done: false,
            }),
          ],
          update_message: expect.stringContaining('Post-mortem updated'),
        }),
      );
    });
    expect(apiMock.addIncidentEvent).not.toHaveBeenCalled();
    expect(window.localStorage.getItem('admin.incidents.workflow.v1')).toBeNull();
  });

  it('opens notify dialog, sends notification, and displays delivery results', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-3',
        version: 1,
        title: 'API gateway timeout',
        status: 'investigating',
        severity: 'high',
        summary: 'Gateway returning 504s',
        tags: ['gateway'],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T08:00:00Z',
        resolved_at: null,
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });
    apiMock.notifyIncidentStakeholders.mockResolvedValue({
      incident_id: 'inc-3',
      command_id: `sha256:${'1'.repeat(64)}`,
      replayed: false,
      notifications: [
        { email: 'alice@example.com', status: 'sent' },
        { email: 'bob@example.com', status: 'failed', error: 'Delivery failed' },
        { email: 'carol@example.com', status: 'failed', error: 'Delivery failed' },
      ],
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    // Click the notify button
    const notifyBtn = await screen.findByTestId('incident-notify-inc-3');
    await user.click(notifyBtn);

    // Dialog should be open
    expect(screen.getByTestId('notify-dialog-overlay')).toBeInTheDocument();

    // Fill in recipients and message
    const recipientsInput = screen.getByTestId('notify-recipients-input');
    const messageInput = screen.getByTestId('notify-message-input');
    await user.type(recipientsInput, 'alice@example.com, bob@example.com, carol@example.com');
    await user.type(messageInput, 'Please investigate urgently');

    // Send
    await user.click(screen.getByTestId('notify-send-button'));

    await waitFor(() => {
      expect(apiMock.notifyIncidentStakeholders).toHaveBeenCalledWith(
        'inc-3',
        {
          recipients: ['alice@example.com', 'bob@example.com', 'carol@example.com'],
          message: 'Please investigate urgently',
        },
        expect.stringMatching(/^[0-9a-f]{32}$/),
      );
    });

    // Delivery results should display
    await waitFor(() => {
      expect(screen.getByTestId('notify-results')).toBeInTheDocument();
    });
    expect(screen.getByText('alice@example.com')).toBeInTheDocument();
    expect(screen.getByText('bob@example.com')).toBeInTheDocument();
    expect(toastErrorMock).toHaveBeenCalledWith('Stakeholder delivery: 1 sent, 2 failed');
    apiMock.notifyIncidentStakeholders.mockResolvedValueOnce({
      notifications: [
        { email: 'bob@example.com', status: 'failed' },
        { email: 'carol@example.com', status: 'failed' },
      ],
    });
    await user.click(screen.getByRole('button', { name: 'Retry failed recipients' }));
    const [original, retry] = apiMock.notifyIncidentStakeholders.mock.calls;
    expect(retry?.[1]).toEqual({ recipients: ['bob@example.com', 'carol@example.com'], message: 'Please investigate urgently' });
    expect(retry?.[2]).not.toBe(original?.[2]);
    expect(toastErrorMock).toHaveBeenCalledWith('Stakeholder delivery: 0 sent, 2 failed');
    expect(toastSuccessMock).not.toHaveBeenCalled();
    expect(reloadMock).toHaveBeenCalled();
  });

  it('retries an ambiguous stakeholder notification with the same command key', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-3',
        version: 1,
        title: 'API gateway timeout',
        status: 'investigating',
        severity: 'high',
        summary: 'Gateway returning 504s',
        tags: ['gateway'],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T08:00:00Z',
        resolved_at: null,
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });
    apiMock.notifyIncidentStakeholders
      .mockRejectedValueOnce(new ApiError(503, 'Service unavailable'))
      .mockResolvedValueOnce({
        incident_id: 'inc-3',
        command_id: `sha256:${'1'.repeat(64)}`,
        replayed: true,
        notifications: [{ email: 'alice@example.com', status: 'sent' }],
      });
    const user = userEvent.setup();
    render(<IncidentsPage />);
    await user.click(await screen.findByTestId('incident-notify-inc-3'));
    await user.type(screen.getByTestId('notify-recipients-input'), 'alice@example.com');
    await user.click(screen.getByTestId('notify-send-button'));

    const retry = await screen.findByRole('button', { name: /retry same command/i });
    expect(screen.getByText(/result is unknown/i)).toBeInTheDocument();
    await user.click(retry);
    await screen.findByTestId('notify-results');

    expect(apiMock.notifyIncidentStakeholders).toHaveBeenCalledTimes(2);
    expect(apiMock.notifyIncidentStakeholders.mock.calls[0]?.[2]).toBe(
      apiMock.notifyIncidentStakeholders.mock.calls[1]?.[2],
    );
  });

  it('previews and confirms an idempotent webhook receiver narrative', async () => {
    showWebhookIncident();

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    const preview = within(dialog).getByTestId('incident-webhook-preview');
    expect(within(preview).getByText('incident.notify')).toBeInTheDocument();
    expect(within(preview).getByText('inc-webhook')).toBeInTheDocument();
    expect(within(preview).getByText('investigating')).toBeInTheDocument();
    expect(within(preview).getByText('high')).toBeInTheDocument();
    expect(within(preview).getByText('resource_version')).toBeInTheDocument();
    expect(within(preview).getByText('7')).toBeInTheDocument();
    expect(within(preview).getByText('2026-03-27T08:05:00Z')).toBeInTheDocument();
    expect(within(preview).queryByText('API gateway timeout')).not.toBeInTheDocument();
    expect(within(preview).queryByText('Gateway returning 504s')).not.toBeInTheDocument();

    await user.type(
      within(dialog).getByLabelText(/receiver narrative/i),
      '  Customer imports are delayed; no data loss is known.  ',
    );
    expect(within(preview).getByText('"Customer imports are delayed; no data loss is known."'))
      .toBeInTheDocument();
    expect(within(dialog).getByLabelText(/receiver narrative/i).getAttribute('maxlength'))
      .toBe('4096');
    const send = within(dialog).getByRole('button', { name: /send webhook notification/i });
    expect(send).toBeDisabled();
    await user.click(within(dialog).getByLabelText(/i reviewed this narrative/i));
    await user.click(send);

    await waitFor(() => expect(apiMock.notifyIncidentWebhooks).toHaveBeenCalledWith(
      'inc-webhook',
      {
        narrative: 'Customer imports are delayed; no data loss is known.',
        expected_resource_version: 7,
      },
      expect.stringMatching(/^[0-9a-f]{32}$/),
    ));
    expect(await within(dialog).findByText(/command accepted/i)).toBeInTheDocument();
  });

  it('cancels the webhook preview without creating a command', async () => {
    showWebhookIncident();
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    await user.click(within(dialog).getByRole('button', { name: /cancel/i }));

    expect(screen.queryByRole('dialog', { name: /notify webhook receivers/i }))
      .not.toBeInTheDocument();
    expect(apiMock.notifyIncidentWebhooks).not.toHaveBeenCalled();
  });

  it('retries an ambiguous webhook command with the same memory-only key', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentWebhooks
      .mockRejectedValueOnce(new TypeError('fetch failed'))
      .mockResolvedValueOnce({
        incident_id: WEBHOOK_INCIDENT.id,
        event_id: '22222222-2222-4222-8222-222222222222',
        event_type: 'incident.notify',
        command_id: `sha256:${'3'.repeat(64)}`,
        accepted: true,
        replayed: true,
      });
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    await user.click(within(dialog).getByLabelText(/i reviewed this narrative/i));
    await user.click(within(dialog).getByRole('button', { name: /send webhook notification/i }));

    const retry = await within(dialog).findByRole('button', { name: /retry same command/i });
    expect(within(dialog).getByRole('button', { name: /cancel/i })).toBeDisabled();
    const beforeUnload = new Event('beforeunload', { cancelable: true });
    window.dispatchEvent(beforeUnload);
    expect(beforeUnload.defaultPrevented).toBe(true);
    await user.click(retry);

    await waitFor(() => expect(apiMock.notifyIncidentWebhooks).toHaveBeenCalledTimes(2));
    expect(apiMock.notifyIncidentWebhooks.mock.calls[0]?.[2]).toBe(
      apiMock.notifyIncidentWebhooks.mock.calls[1]?.[2],
    );
    expect(await within(dialog).findByText(/original idempotent submission/i)).toBeInTheDocument();
  });

  it('blocks same-tab SPA navigation while a webhook command is ambiguous', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentWebhooks.mockRejectedValueOnce(new TypeError('fetch failed'));
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    await user.click(within(dialog).getByLabelText(/i reviewed this narrative/i));
    await user.click(within(dialog).getByRole('button', { name: /send webhook notification/i }));
    await within(dialog).findByRole('button', { name: /retry same command/i });
    const link = document.createElement('a');
    link.href = '/webhooks';
    document.body.append(link);

    const allowed = link.dispatchEvent(new MouseEvent('click', {
      bubbles: true,
      cancelable: true,
    }));

    expect(allowed).toBe(false);
    link.remove();
  });

  it('retries an ambiguous HTTP 500 with the same memory-only key', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentWebhooks
      .mockRejectedValueOnce(new ApiError(500, 'Internal server error'))
      .mockResolvedValueOnce({
        incident_id: WEBHOOK_INCIDENT.id,
        event_id: '22222222-2222-4222-8222-222222222222',
        event_type: 'incident.notify',
        command_id: `sha256:${'3'.repeat(64)}`,
        accepted: true,
        replayed: true,
      });
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    await user.click(within(dialog).getByLabelText(/i reviewed this narrative/i));
    await user.click(within(dialog).getByRole('button', { name: /send webhook notification/i }));
    await user.click(await within(dialog).findByRole('button', { name: /retry same command/i }));

    await waitFor(() => expect(apiMock.notifyIncidentWebhooks).toHaveBeenCalledTimes(2));
    expect(apiMock.notifyIncidentWebhooks.mock.calls[0]?.[2]).toBe(
      apiMock.notifyIncidentWebhooks.mock.calls[1]?.[2],
    );
  });

  it('retries a malformed accepted response without allowing the command payload to change', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentWebhooks
      .mockRejectedValueOnce(new WebhookContractError(202, 'Invalid accepted response'))
      .mockResolvedValueOnce({
        incident_id: WEBHOOK_INCIDENT.id,
        event_id: '22222222-2222-4222-8222-222222222222',
        event_type: 'incident.notify',
        command_id: `sha256:${'3'.repeat(64)}`,
        accepted: true,
        replayed: true,
      });
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    const narrative = within(dialog).getByLabelText(/receiver narrative/i);
    const reviewed = within(dialog).getByLabelText(/i reviewed this narrative/i);
    await user.type(narrative, 'Original receiver narrative');
    await user.click(reviewed);
    await user.click(within(dialog).getByRole('button', { name: /send webhook notification/i }));

    const retry = await within(dialog).findByRole('button', { name: /retry same command/i });
    expect(narrative).toBeDisabled();
    expect(reviewed).toBeDisabled();
    expect(within(dialog).getByTestId('incident-webhook-preview').textContent)
      .toContain('Original receiver narrative');
    await user.click(retry);

    await waitFor(() => expect(apiMock.notifyIncidentWebhooks).toHaveBeenCalledTimes(2));
    expect(apiMock.notifyIncidentWebhooks.mock.calls[0]?.[1]).toEqual(
      apiMock.notifyIncidentWebhooks.mock.calls[1]?.[1],
    );
    expect(apiMock.notifyIncidentWebhooks.mock.calls[0]?.[2]).toBe(
      apiMock.notifyIncidentWebhooks.mock.calls[1]?.[2],
    );
  });

  it('clears ambiguous command state and rendered narrative synchronously on pagehide', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentWebhooks.mockRejectedValue(new TypeError('fetch failed'));
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    await user.type(within(dialog).getByLabelText(/receiver narrative/i), 'Private operator note');
    await user.click(within(dialog).getByLabelText(/i reviewed this narrative/i));
    await user.click(within(dialog).getByRole('button', { name: /send webhook notification/i }));
    await within(dialog).findByRole('button', { name: /retry same command/i });

    const key = apiMock.notifyIncidentWebhooks.mock.calls[0]?.[2];
    expect(key).toMatch(/^[0-9a-f]{32}$/);
    expect(JSON.stringify({ ...window.localStorage })).not.toContain(key);
    expect(JSON.stringify({ ...window.sessionStorage })).not.toContain(key);
    expect(window.location.href).not.toContain(key ?? '');

    await act(async () => {
      window.dispatchEvent(new Event('pagehide'));
    });

    expect(screen.queryByRole('dialog', { name: /notify webhook receivers/i }))
      .not.toBeInTheDocument();
    expect(screen.queryByText('Private operator note')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /retry same command/i })).not.toBeInTheDocument();
  });

  it('surfaces a same-key conflict without offering an ambiguous retry', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentWebhooks.mockRejectedValue(
      new ApiError(409, 'Idempotency key conflicts with another command'),
    );
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    await user.click(within(dialog).getByLabelText(/i reviewed this narrative/i));
    await user.click(within(dialog).getByRole('button', { name: /send webhook notification/i }));

    await waitFor(() => expect(toastErrorMock).toHaveBeenCalledWith(
      'Idempotency key conflicts with another command',
    ));
    expect(within(dialog).queryByRole('button', { name: /retry same command/i }))
      .not.toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: /cancel/i })).not.toBeDisabled();
  });

  it('requires explicit confirmation to abandon an ambiguous webhook retry and unlocks closing', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentWebhooks.mockRejectedValue(new TypeError('fetch failed'));
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-webhook-notify-inc-webhook'));
    const dialog = screen.getByRole('dialog', { name: /notify webhook receivers/i });
    await user.click(within(dialog).getByLabelText(/i reviewed this narrative/i));
    await user.click(within(dialog).getByRole('button', { name: /send webhook notification/i }));
    await within(dialog).findByRole('button', { name: /retry same command/i });

    expect(within(dialog).getByRole('button', { name: /cancel/i })).toBeDisabled();
    await user.click(within(dialog).getByRole('button', { name: /^abandon retry$/i }));
    expect(within(dialog).getByText(/prior submission's outcome may remain unknown/i))
      .toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: /cancel/i })).toBeDisabled();

    await user.click(within(dialog).getByRole('button', { name: /keep retry/i }));
    expect(within(dialog).queryByRole('button', { name: /confirm abandon retry/i }))
      .not.toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: /cancel/i })).toBeDisabled();

    await user.click(within(dialog).getByRole('button', { name: /^abandon retry$/i }));
    await user.click(within(dialog).getByRole('button', { name: /confirm abandon retry/i }));

    expect(within(dialog).queryByRole('button', { name: /retry same command/i }))
      .not.toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: /cancel/i })).not.toBeDisabled();
    await user.click(within(dialog).getByRole('button', { name: /cancel/i }));
    expect(screen.queryByRole('dialog', { name: /notify webhook receivers/i }))
      .not.toBeInTheDocument();
  });

  it('requires explicit confirmation to abandon an ambiguous stakeholder retry and unlocks closing', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentStakeholders.mockRejectedValue(new TypeError('fetch failed'));
    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-notify-inc-webhook'));
    const dialog = screen.getByTestId('notify-dialog-overlay');
    await user.type(within(dialog).getByTestId('notify-recipients-input'), 'ops@example.com');
    await user.click(within(dialog).getByTestId('notify-send-button'));
    await within(dialog).findByRole('button', { name: /retry same command/i });

    expect(within(dialog).getByRole('button', { name: /cancel/i })).toBeDisabled();
    await user.click(within(dialog).getByRole('button', { name: /^abandon retry$/i }));
    expect(within(dialog).getByText(/prior submission's outcome may remain unknown/i))
      .toBeInTheDocument();
    await user.click(within(dialog).getByRole('button', { name: /confirm abandon retry/i }));

    expect(within(dialog).queryByRole('button', { name: /retry same command/i }))
      .not.toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: /cancel/i })).not.toBeDisabled();
    await user.click(within(dialog).getByRole('button', { name: /cancel/i }));
    expect(screen.queryByTestId('notify-dialog-overlay')).not.toBeInTheDocument();
  });

  it('renders SLA metric cards with avg MTTA, avg MTTR, P95, and resolved count', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-sla',
        version: 1,
        title: 'SLA test incident',
        status: 'resolved',
        severity: 'medium',
        summary: 'Testing SLA metrics',
        tags: [],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T09:00:00Z',
        resolved_at: '2026-03-27T09:00:00Z',
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });
    apiMock.getIncidentSlaMetrics.mockResolvedValue({
      total_incidents: 10,
      resolved_count: 7,
      acknowledged_count: 9,
      avg_mtta_minutes: 5,
      avg_mttr_minutes: 45,
      p95_mtta_minutes: 12,
      p95_mttr_minutes: 120,
    });

    render(<IncidentsPage />);

    // SLA cards render the formatted values
    expect(await screen.findByText('Avg. Time to Acknowledge')).toBeInTheDocument();
    expect(screen.getByText('Avg. Time to Resolve')).toBeInTheDocument();
    expect(screen.getByText('P95 Resolution Time')).toBeInTheDocument();

    // Verify computed values
    expect(screen.getByText('5m')).toBeInTheDocument();       // avg MTTA
    expect(screen.getByText('45m')).toBeInTheDocument();      // avg MTTR
    expect(screen.getByText('2h')).toBeInTheDocument();       // P95 MTTR = 120m = 2h
    expect(screen.getByText('7 / 10')).toBeInTheDocument();   // resolved / total
  });

  it('renders runbook URL link when incident has runbook_url set', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-rb',
        version: 1,
        title: 'Runbook test',
        status: 'investigating',
        severity: 'high',
        summary: 'Testing runbook link',
        tags: ['infra'],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T08:00:00Z',
        resolved_at: null,
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
        runbook_url: 'https://wiki.example.com/runbooks/infra-outage',
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    render(<IncidentsPage />);

    const runbookLink = await screen.findByRole('link', { name: 'Runbook' });
    expect(runbookLink).toBeInTheDocument();
    expect(runbookLink.getAttribute('href')).toBe('https://wiki.example.com/runbooks/infra-outage');
    expect(runbookLink.getAttribute('target')).toBe('_blank');
    expect(runbookLink.getAttribute('rel')).toBe('noopener noreferrer');
  });

  it('does not render runbook link when runbook_url is not set', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-no-rb',
        version: 1,
        title: 'No runbook test',
        status: 'open',
        severity: 'low',
        summary: 'No runbook here',
        tags: [],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T08:00:00Z',
        resolved_at: null,
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    render(<IncidentsPage />);

    await screen.findByText('No runbook test');
    expect(screen.queryByRole('link', { name: 'Runbook' })).not.toBeInTheDocument();
  });

  it('rejects unsafe runbook URLs before create and does not render unsafe links', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-unsafe',
        version: 1,
        title: 'Unsafe runbook test',
        status: 'open',
        severity: 'medium',
        summary: 'Unsafe runbook should not render',
        tags: [],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T08:00:00Z',
        resolved_at: null,
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
        runbook_url: 'javascript:alert(1)',
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await screen.findByText('Unsafe runbook test');
    expect(screen.queryAllByRole('link')).toHaveLength(0);

    await user.click(screen.getByRole('button', { name: 'Create Incident' }));
    const dialog = screen.getByRole('dialog', { name: /create incident/i });
    await user.type(within(dialog).getByLabelText('Title'), 'Queue outage');
    await user.type(within(dialog).getByLabelText('Runbook URL (optional)'), 'javascript:alert(1)');
    await user.click(within(dialog).getByRole('button', { name: 'Create Incident' }));

    await waitFor(() => {
      expect(toastErrorMock).toHaveBeenCalledWith('Runbook URL must start with http:// or https://');
    });
    expect(apiMock.createIncident).not.toHaveBeenCalled();
  });

  it('notify button opens dialog overlay', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-notify',
        version: 1,
        title: 'Notify dialog test',
        status: 'investigating',
        severity: 'medium',
        summary: 'Testing notify dialog open',
        tags: [],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T08:00:00Z',
        resolved_at: null,
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    // Dialog should not be open initially
    expect(screen.queryByTestId('notify-dialog-overlay')).not.toBeInTheDocument();

    // Click the notify button
    const notifyBtn = await screen.findByTestId('incident-notify-inc-notify');
    await user.click(notifyBtn);

    // Dialog should now be visible with recipients and message inputs
    expect(screen.getByTestId('notify-dialog-overlay')).toBeInTheDocument();
    expect(screen.getByTestId('notify-recipients-input')).toBeInTheDocument();
    expect(screen.getByTestId('notify-message-input')).toBeInTheDocument();
    expect(screen.getByTestId('notify-send-button')).toBeInTheDocument();
    expect(screen.getByText('Notify Stakeholders')).toBeInTheDocument();
  });

  it('shows a pending Saving… indicator on the updating incident card while status update is in-flight and clears once settled', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [
        {
          id: 'inc-pending',
          version: 1,
          title: 'API latency spike',
          status: 'open',
          severity: 'high',
          summary: 'Elevated p99 latency',
          tags: ['api'],
          created_at: '2026-03-27T08:00:00Z',
          updated_at: '2026-03-27T08:00:00Z',
          resolved_at: null,
          assigned_to_user_id: null,
          assigned_to_label: null,
          root_cause: null,
          impact: null,
          action_items: [],
          timeline: [],
        },
        {
          id: 'inc-other',
          version: 1,
          title: 'Disk pressure alert',
          status: 'investigating',
          severity: 'medium',
          summary: 'High disk usage on worker-3',
          tags: ['disk'],
          created_at: '2026-03-27T08:10:00Z',
          updated_at: '2026-03-27T08:10:00Z',
          resolved_at: null,
          assigned_to_user_id: null,
          assigned_to_label: null,
          root_cause: null,
          impact: null,
          action_items: [],
          timeline: [],
        },
      ],
      total: 2,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    let resolveUpdate: (value: unknown) => void;
    apiMock.updateIncident.mockImplementation(
      () => new Promise((resolve) => {
        resolveUpdate = resolve;
      }),
    );

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await screen.findByText('API latency spike');
    const statusSelect = document.getElementById('status-inc-pending') as HTMLSelectElement;
    expect(statusSelect).toBeInTheDocument();

    await user.selectOptions(statusSelect, 'mitigating');

    expect(apiMock.updateIncident).toHaveBeenCalledWith('inc-pending', {
      status: 'mitigating',
      update_message: 'Status changed to mitigating',
    });

    const pendingIndicator = await screen.findByText('Saving…');
    expect(pendingIndicator).toBeInTheDocument();
    expect(pendingIndicator.closest('.rounded-lg, .border')?.textContent).toContain('API latency spike');
    expect(screen.getAllByText('Saving…')).toHaveLength(1);

    await act(async () => {
      resolveUpdate!({});
    });

    await waitFor(() => {
      expect(screen.queryByText('Saving…')).not.toBeInTheDocument();
    });
    expect(reloadMock).toHaveBeenCalled();
  });

  it('distinguishes unknown delivery outcomes from failed deliveries inside notify-results', async () => {
    showWebhookIncident();
    apiMock.notifyIncidentStakeholders.mockResolvedValue({
      incident_id: WEBHOOK_INCIDENT.id,
      command_id: `sha256:${'2'.repeat(64)}`,
      replayed: false,
      notifications: [
        { email: 'sent@example.com', status: 'sent', error: null },
        { email: 'unknown@example.com', status: 'unknown', error: null },
        { email: 'failed@example.com', status: 'failed', error: 'SMTP 550' },
      ],
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    await user.click(await screen.findByTestId('incident-notify-inc-webhook'));
    await user.type(
      screen.getByTestId('notify-recipients-input'),
      'sent@example.com, unknown@example.com, failed@example.com',
    );
    await user.click(screen.getByTestId('notify-send-button'));

    const results = await screen.findByTestId('notify-results');
    expect(within(results).getByText('Sent')).toBeInTheDocument();

    const uncertainOutcome = results.querySelector('[data-delivery-outcome="uncertain"]');
    expect(uncertainOutcome).toBeInTheDocument();
    expect(uncertainOutcome?.textContent).toContain('Unknown (verify before resending)');
    expect(uncertainOutcome?.innerHTML).toContain('text-uncertain');
    expect(uncertainOutcome?.innerHTML).not.toContain('destructive');
    expect(uncertainOutcome?.innerHTML).not.toContain('text-red-');

    const failedOutcome = results.querySelector('[data-delivery-outcome="failed"]');
    expect(failedOutcome).toBeInTheDocument();
    expect(failedOutcome?.textContent).toContain('Failed');
    expect(failedOutcome?.innerHTML).toContain('text-red-');
  });

  it('keeps Create Incident in a dialog, retains draft on close/reopen, and closes on create', async () => {
    showWebhookIncident();
    const user = userEvent.setup();
    render(<IncidentsPage />);

    expect(await screen.findByText('API gateway timeout')).toBeInTheDocument();
    expect(screen.queryByRole('dialog', { name: /create incident/i })).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Title')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Summary')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Runbook URL (optional)')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Create Incident' }));
    const dialog = screen.getByRole('dialog', { name: /create incident/i });
    expect(within(dialog).getByLabelText('Title')).toBeInTheDocument();
    expect(within(dialog).getByLabelText('Status')).toBeInTheDocument();
    expect(within(dialog).getByLabelText('Severity')).toBeInTheDocument();
    expect(within(dialog).getByLabelText('Summary')).toBeInTheDocument();
    expect(within(dialog).getByLabelText('Tags')).toBeInTheDocument();
    expect(within(dialog).getByLabelText('Runbook URL (optional)')).toBeInTheDocument();

    await user.type(within(dialog).getByLabelText('Title'), 'Cache cluster failover');
    await user.selectOptions(within(dialog).getByLabelText('Severity'), 'critical');
    await user.type(within(dialog).getByLabelText('Summary'), 'Redis primary stepped down');
    await user.type(within(dialog).getByLabelText('Tags'), 'cache, redis');
    await user.type(
      within(dialog).getByLabelText('Runbook URL (optional)'),
      'https://wiki.example.com/runbooks/redis',
    );

    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog', { name: /create incident/i })).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Create Incident' }));
    const reopenedDialog = screen.getByRole('dialog', { name: /create incident/i });
    expect((within(reopenedDialog).getByLabelText('Title') as HTMLInputElement).value)
      .toBe('Cache cluster failover');
    expect((within(reopenedDialog).getByLabelText('Severity') as HTMLSelectElement).value)
      .toBe('critical');
    expect((within(reopenedDialog).getByLabelText('Summary') as HTMLInputElement).value)
      .toBe('Redis primary stepped down');

    await user.click(within(reopenedDialog).getByRole('button', { name: 'Create Incident' }));

    await waitFor(() => {
      expect(apiMock.createIncident).toHaveBeenCalledWith({
        title: 'Cache cluster failover',
        status: 'open',
        severity: 'critical',
        summary: 'Redis primary stepped down',
        tags: ['cache', 'redis'],
        runbook_url: 'https://wiki.example.com/runbooks/redis',
      });
    });
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /create incident/i })).not.toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Create Incident' }));
    const freshDialog = screen.getByRole('dialog', { name: /create incident/i });
    expect((within(freshDialog).getByLabelText('Title') as HTMLInputElement).value).toBe('');
    expect((within(freshDialog).getByLabelText('Summary') as HTMLInputElement).value).toBe('');
  });

  it('collapses resolved incident post-mortems behind a Post-mortem disclosure toggle by default', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-resolved',
        version: 1,
        title: 'Worker backlog',
        status: 'resolved',
        severity: 'medium',
        summary: 'Workers recovered after restart',
        tags: ['workers'],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T09:00:00Z',
        resolved_at: '2026-03-27T09:00:00Z',
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: 'Deadlock in worker pool',
        impact: 'Delayed jobs for 8 minutes',
        action_items: [],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    const postmortem = await screen.findByTestId('incident-postmortem-inc-resolved');
    expect(postmortem.tagName).toBe('DETAILS');
    expect((postmortem as HTMLDetailsElement).open).toBe(false);

    const toggle = within(postmortem).getByText('Post-mortem');
    expect(toggle.tagName).toBe('SUMMARY');

    await user.click(toggle);
    expect((postmortem as HTMLDetailsElement).open).toBe(true);
    expect((within(postmortem).getByTestId('incident-root-cause-inc-resolved') as HTMLTextAreaElement).value)
      .toBe('Deadlock in worker pool');
  });

  it('renders a single canonical runbook link per incident card', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-rb-single',
        version: 1,
        title: 'Single runbook test',
        status: 'investigating',
        severity: 'high',
        summary: 'Ensure runbook is not duplicated',
        tags: ['infra'],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T08:05:00Z',
        resolved_at: null,
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: null,
        impact: null,
        action_items: [],
        timeline: [],
        runbook_url: 'https://wiki.example.com/runbooks/single',
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    render(<IncidentsPage />);

    await screen.findByText('Single runbook test');
    const links = screen.getAllByRole('link');
    expect(links).toHaveLength(1);
    expect(screen.getByRole('link', { name: 'Runbook' })).toBe(links[0]);
    expect(links[0].getAttribute('href')).toBe('https://wiki.example.com/runbooks/single');
    expect(links[0].getAttribute('target')).toBe('_blank');
    expect(links[0].getAttribute('rel')).toBe('noopener noreferrer');
  });

  it('uses descriptive action-item checkbox labels, confirms before deletion, and labels inline updates', async () => {
    usePagedResourceMock.mockReturnValue({
      items: [{
        id: 'inc-a11y',
        version: 1,
        title: 'Search cluster degradation',
        status: 'resolved',
        severity: 'high',
        summary: 'Search replicas fell behind',
        tags: ['search'],
        created_at: '2026-03-27T08:00:00Z',
        updated_at: '2026-03-27T09:00:00Z',
        resolved_at: '2026-03-27T09:00:00Z',
        assigned_to_user_id: null,
        assigned_to_label: null,
        root_cause: 'Replica lag',
        impact: 'Stale search results',
        action_items: [
          { id: 'ai_opaque_99', text: 'Add replica lag alert', done: false },
        ],
        timeline: [],
      }],
      total: 1,
      loading: false,
      error: '',
      reload: reloadMock,
    });

    const user = userEvent.setup();
    render(<IncidentsPage />);

    const updateInput = await screen.findByLabelText('Add incident update');
    expect(updateInput).toBeInTheDocument();

    await user.click(screen.getByText('Post-mortem'));
    const checkbox = screen.getByRole('checkbox');
    const ariaLabel = checkbox.getAttribute('aria-label') ?? '';
    expect(ariaLabel).toContain('Add replica lag alert');
    expect(ariaLabel).not.toContain('ai_opaque_99');

    confirmMock.mockResolvedValueOnce(false);
    await user.click(screen.getByRole('button', { name: 'Remove' }));
    expect(confirmMock).toHaveBeenCalledTimes(1);
    expect(screen.getByDisplayValue('Add replica lag alert')).toBeInTheDocument();

    confirmMock.mockResolvedValueOnce(true);
    await user.click(screen.getByRole('button', { name: 'Remove' }));
    expect(confirmMock).toHaveBeenCalledTimes(2);
    await waitFor(() => {
      expect(screen.queryByDisplayValue('Add replica lag alert')).not.toBeInTheDocument();
    });
  });
});
