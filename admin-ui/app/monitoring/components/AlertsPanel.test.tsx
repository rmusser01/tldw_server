/* @vitest-environment jsdom */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import AlertsPanel from './AlertsPanel';
import type { SystemAlert } from '../types';

const baseAlert: SystemAlert = {
  id: 'alert-1',
  severity: 'warning',
  message: 'CPU above threshold',
  source: 'system',
  timestamp: '2026-02-17T12:00:00.000Z',
  acknowledged: false,
};

afterEach(() => {
  cleanup();
});

describe('AlertsPanel', () => {
  it('renders assignment dropdown and emits selection changes', async () => {
    const user = userEvent.setup();
    const onAssign = vi.fn();

    render(
      <AlertsPanel
        alerts={[baseAlert]}
        history={[]}
        showSnoozed={false}
        assignableUsers={[
          { id: '1', label: 'alice@example.com' },
          { id: '2', label: 'bob@example.com' },
        ]}
        loading={false}
        onToggleShowSnoozed={vi.fn()}
        onAcknowledge={vi.fn()}
        onDismiss={vi.fn()}
        onAssign={onAssign}
        onSnooze={vi.fn()}
        onEscalate={vi.fn()}
        localActionsEnabled
      />
    );

    const assigneeSelect = screen.getByTestId('alert-assignee-select-alert-1');
    await user.selectOptions(assigneeSelect, '2');

    expect(onAssign).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'alert-1' }),
      '2'
    );
  });

  it('renders alert history timeline entries', async () => {
    const user = userEvent.setup();

    render(
      <AlertsPanel
        alerts={[]}
        history={[
          {
            id: 'history-1',
            alertId: 'alert-1',
            timestamp: '2026-02-17T12:05:00.000Z',
            action: 'assigned',
            details: 'Assigned to alice@example.com',
          },
          {
            id: 'history-2',
            alertId: 'alert-1',
            timestamp: '2026-02-17T12:10:00.000Z',
            action: 'snoozed',
            details: 'Snoozed for 1h',
          },
        ]}
        showSnoozed={false}
        assignableUsers={[]}
        loading={false}
        onToggleShowSnoozed={vi.fn()}
        onAcknowledge={vi.fn()}
        onDismiss={vi.fn()}
        onAssign={vi.fn()}
        onSnooze={vi.fn()}
        onEscalate={vi.fn()}
        localActionsEnabled
      />
    );

    await user.click(screen.getByText('Alert History (2)'));

    expect(screen.getAllByTestId('alert-history-timeline').length).toBeGreaterThan(0);
    expect(screen.getByText('Assigned')).toBeTruthy();
    expect(screen.getByText('Assigned to alice@example.com')).toBeTruthy();
    expect(screen.getByText('Snoozed')).toBeTruthy();
    expect(screen.getByText('Snoozed for 1h')).toBeTruthy();
  });

  it('disables local-only alert action controls in safe mode', () => {
    render(
      <AlertsPanel
        alerts={[baseAlert]}
        history={[]}
        showSnoozed={false}
        assignableUsers={[
          { id: '1', label: 'alice@example.com' },
        ]}
        loading={false}
        onToggleShowSnoozed={vi.fn()}
        onAcknowledge={vi.fn()}
        onDismiss={vi.fn()}
        onAssign={vi.fn()}
        onSnooze={vi.fn()}
        onEscalate={vi.fn()}
        localActionsEnabled={false}
      />
    );

    expect(screen.getByTestId('alert-assignee-select-alert-1')).toBeDisabled();
    expect(screen.getByTestId('alert-snooze-duration-alert-1')).toBeDisabled();
    expect(screen.getByTestId('alert-snooze-button-alert-1')).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Escalate' })).toBeDisabled();
  });

  it('wraps long alert messages, labels the snooze duration select, and omits the dead common-patterns CTA', () => {
    const longMessage =
      'Worker queue saturated due to downstream embedding timeouts across multiple retries';

    render(
      <AlertsPanel
        alerts={[{ ...baseAlert, message: longMessage }]}
        history={[]}
        showSnoozed={false}
        assignableUsers={[]}
        loading={false}
        onToggleShowSnoozed={vi.fn()}
        onAcknowledge={vi.fn()}
        onDismiss={vi.fn()}
        onAssign={vi.fn()}
        onSnooze={vi.fn()}
        onEscalate={vi.fn()}
        localActionsEnabled
      />
    );

    const messageEl = screen.getByText(longMessage);
    expect(messageEl.className).not.toContain('truncate');
    expect(messageEl.className).toContain('break-words');

    expect(screen.getByLabelText('Snooze duration').getAttribute('data-testid')).toBe(
      'alert-snooze-duration-alert-1'
    );
    expect(
      screen.queryByRole('button', { name: 'Create Alert Rule for common patterns' })
    ).toBeNull();
  });

  it('never claims system is healthy and distinguishes unavailable vs timestamped empty states', () => {
    const commonProps = {
      alerts: [],
      history: [],
      showSnoozed: false,
      assignableUsers: [],
      loading: false,
      onToggleShowSnoozed: vi.fn(),
      onAcknowledge: vi.fn(),
      onDismiss: vi.fn(),
      onAssign: vi.fn(),
      onSnooze: vi.fn(),
      onEscalate: vi.fn(),
      localActionsEnabled: true,
    };

    const { rerender } = render(<AlertsPanel {...commonProps} readError="503 Service Unavailable" />);
    expect(screen.getByText('Alert status unavailable — refresh to retry.')).toBeInTheDocument();
    expect(screen.queryByText(/system is healthy/i)).toBeNull();

    rerender(<AlertsPanel {...commonProps} lastCheckedAt="2026-02-17T12:00:00.000Z" />);
    expect(screen.getByText(/No active alerts reported at/i)).toBeInTheDocument();
    expect(screen.queryByText(/system is healthy/i)).toBeNull();

    rerender(<AlertsPanel {...commonProps} />);
    expect(screen.getByText('No active alerts reported.')).toBeInTheDocument();
    expect(screen.queryByText(/system is healthy/i)).toBeNull();
  });

  it('renders labeled Acknowledge and destructive Dismiss buttons visually separated', () => {
    render(
      <AlertsPanel
        alerts={[baseAlert]}
        history={[]}
        showSnoozed={false}
        assignableUsers={[]}
        loading={false}
        onToggleShowSnoozed={vi.fn()}
        onAcknowledge={vi.fn()}
        onDismiss={vi.fn()}
        onAssign={vi.fn()}
        onSnooze={vi.fn()}
        onEscalate={vi.fn()}
        localActionsEnabled
      />
    );

    const ackButton = screen.getByRole('button', { name: 'Acknowledge' });
    const dismissButton = screen.getByRole('button', { name: 'Dismiss' });

    expect(ackButton.textContent).toContain('Acknowledge');
    expect(dismissButton.textContent).toContain('Dismiss');
    expect(dismissButton.className).toContain('bg-destructive');
    expect(dismissButton.parentElement?.className).toContain('border-l');
  });

  it('renders WCAG AA high-contrast light and dark classes on warning severity badges', () => {
    render(
      <AlertsPanel
        alerts={[baseAlert]}
        history={[]}
        showSnoozed={false}
        assignableUsers={[]}
        loading={false}
        onToggleShowSnoozed={vi.fn()}
        onAcknowledge={vi.fn()}
        onDismiss={vi.fn()}
        onAssign={vi.fn()}
        onSnooze={vi.fn()}
        onEscalate={vi.fn()}
        localActionsEnabled
      />
    );

    const warningBadge = screen.getByText('Warning');
    expect(warningBadge.className).not.toContain('bg-yellow-500');
    expect(warningBadge.className).toContain('bg-warning-surface');
    expect(warningBadge.className).toContain('text-warning');
    expect(warningBadge.className).toContain('border-warning-border');
  });

  it('disables Escalate with an explanatory label when alert severity is already critical', () => {
    const onEscalate = vi.fn();
    render(
      <AlertsPanel
        alerts={[{ ...baseAlert, id: 'alert-crit', severity: 'critical' }]}
        history={[]}
        showSnoozed={false}
        assignableUsers={[]}
        loading={false}
        onToggleShowSnoozed={vi.fn()}
        onAcknowledge={vi.fn()}
        onDismiss={vi.fn()}
        onAssign={vi.fn()}
        onSnooze={vi.fn()}
        onEscalate={onEscalate}
        localActionsEnabled
      />
    );

    const escalateBtn = screen.getByRole('button', { name: 'Already at critical severity' });
    expect(escalateBtn).toBeDisabled();
    expect(escalateBtn.getAttribute('title')).toBe('Already at critical severity');
  });
});
