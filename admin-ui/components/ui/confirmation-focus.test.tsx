/* @vitest-environment jsdom */
import { useState } from 'react';
import { cleanup, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it, vi } from 'vitest';
import { renderWithConfirmations } from '@/test-utils/render-with-confirmations';
import { useConfirm } from './confirm-dialog';
import { usePrivilegedActionDialog } from './privileged-action-dialog';

function Rows({ privileged, removed }: { privileged: boolean; removed: () => void }) {
  const confirm = useConfirm();
  const privilegedPrompt = usePrivilegedActionDialog();
  const [rows, setRows] = useState(['Alpha', 'Beta']);
  return <section aria-label="Fixture accounts"><table><tbody>{rows.map(name => (
    <tr key={name}><td><button onClick={async () => {
      const options = { title: 'Remove account', message: name, confirmText: 'Remove' };
      const yes = privileged ? await privilegedPrompt({ ...options, confirmationOnly: true }) : await confirm(options);
      if (yes) {
        await new Promise(resolve => setTimeout(resolve, 25));
        removed();
        setRows(current => current.filter(row => row !== name));
      }
    }}>Remove {name}</button></td></tr>
  ))}</tbody></table></section>;
}

afterEach(cleanup);
it.each([false, true])('restores row focus across keyboard cancellation and removal (privileged %s)', async privileged => {
  const keyboard = userEvent.setup();
  const removed = vi.fn();
  renderWithConfirmations(<Rows privileged={privileged} removed={removed} />);
  const alpha = screen.getByRole('button', { name: 'Remove Alpha' });
  alpha.focus();
  for (const cancel of ['escape', 'button']) {
    await keyboard.keyboard('{Enter}');
    const dialog = screen.getByRole('dialog');
    await keyboard.tab();
    expect(dialog.contains(document.activeElement)).toBe(true);
    if (cancel === 'escape') await keyboard.keyboard('{Escape}');
    else await keyboard.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(document.activeElement).toBe(alpha));
    expect(removed).not.toHaveBeenCalled();
  }
  await keyboard.keyboard('{Enter}');
  await keyboard.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Remove' }));
  await waitFor(() => expect(removed).toHaveBeenCalledTimes(1));
  await waitFor(() => expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Remove Beta' })));
});
