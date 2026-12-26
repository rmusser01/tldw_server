/* @vitest-environment jsdom */
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { UserBulkActions } from './UserBulkActions';

const noop = () => {};

afterEach(() => {
  cleanup();
});

describe('UserBulkActions', () => {
  it('renders nothing when no users are selected', () => {
    const { container } = render(
      <UserBulkActions
        selectedCount={0}
        bulkRole="user"
        bulkRoleOptions={['user', 'admin']}
        bulkBusy={false}
        bulkAction={null}
        onBulkRoleChange={noop}
        onAssignRole={noop}
        onActivate={noop}
        onDeactivate={noop}
        onRequireMfa={noop}
        onClearMfa={noop}
        onDelete={noop}
        onClearSelection={noop}
      />
    );

    expect(container.firstChild).toBeNull();
  });

  it('delegates role selection and bulk action clicks', async () => {
    const user = userEvent.setup();
    const onBulkRoleChange = vi.fn();
    const onAssignRole = vi.fn();
    const onActivate = vi.fn();
    const onClearSelection = vi.fn();

    render(
      <UserBulkActions
        selectedCount={2}
        bulkRole="user"
        bulkRoleOptions={['user', 'admin']}
        bulkBusy={false}
        bulkAction={null}
        onBulkRoleChange={onBulkRoleChange}
        onAssignRole={onAssignRole}
        onActivate={onActivate}
        onDeactivate={noop}
        onRequireMfa={noop}
        onClearMfa={noop}
        onDelete={noop}
        onClearSelection={onClearSelection}
      />
    );

    await user.selectOptions(screen.getByLabelText('Bulk role selection'), 'admin');
    expect(onBulkRoleChange).toHaveBeenCalledWith('admin');

    await user.click(screen.getByRole('button', { name: 'Assign Role' }));
    expect(onAssignRole).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole('button', { name: 'Activate' }));
    expect(onActivate).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole('button', { name: 'Clear selection' }));
    expect(onClearSelection).toHaveBeenCalledTimes(1);
  });

  it('visually isolates destructive actions in a distinct separated group from routine actions', () => {
    render(
      <UserBulkActions
        selectedCount={3}
        bulkRole="user"
        bulkRoleOptions={['user', 'admin']}
        bulkBusy={false}
        bulkAction={null}
        onBulkRoleChange={noop}
        onAssignRole={noop}
        onActivate={noop}
        onDeactivate={noop}
        onRequireMfa={noop}
        onClearMfa={noop}
        onDelete={noop}
        onClearSelection={noop}
      />
    );

    const routineGroup = screen.getByRole('group', { name: 'Routine bulk actions' });
    const destructiveGroup = screen.getByRole('group', { name: 'Destructive bulk actions' });

    expect(within(routineGroup).getByRole('button', { name: 'Assign Role' })).toBeInTheDocument();
    expect(within(routineGroup).getByRole('button', { name: 'Activate' })).toBeInTheDocument();
    expect(within(routineGroup).getByRole('button', { name: 'Require MFA' })).toBeInTheDocument();
    expect(within(routineGroup).queryByRole('button', { name: 'Clear MFA' })).toBeNull();
    expect(within(routineGroup).queryByRole('button', { name: 'Delete' })).toBeNull();

    expect(destructiveGroup.className).toContain('border-l');
    expect(within(destructiveGroup).getByRole('button', { name: 'Deactivate' })).toBeInTheDocument();
    const clearMfaButton = within(destructiveGroup).getByRole('button', { name: 'Clear MFA' });
    expect(clearMfaButton).toBeInTheDocument();
    expect(clearMfaButton.className).toContain('text-red-700');
    expect(clearMfaButton.className).toContain('dark:text-red-300');
    expect(clearMfaButton.className).not.toContain('text-destructive');
    const deleteButton = within(destructiveGroup).getByRole('button', { name: 'Delete' });
    expect(deleteButton).toBeInTheDocument();
    expect(deleteButton.className).toContain('bg-destructive');
  });
});
