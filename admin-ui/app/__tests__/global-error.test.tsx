/* @vitest-environment jsdom */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import GlobalError from '../global-error';

describe('GlobalError', () => {
  it('renders a working retry control and a dark color scheme for the control and icon', () => {
    const retry = vi.fn();
    render(
      <GlobalError
        error={new Error('Boom')}
        reset={retry}
      />
    );

    const retryButton = screen.getByRole('button', { name: 'Try Again' });
    fireEvent.click(retryButton);
    expect(retry).toHaveBeenCalledOnce();
    const css = Array.from(document.querySelectorAll('style'), style => style.textContent).join('\n');
    const dark = css.split('@media(prefers-color-scheme:dark)')[1] ?? '';
    expect(retryButton.classList.contains('ge-btn-primary')).toBe(true);
    expect(document.querySelector('.ge-icon svg')).not.toBeNull();
    expect(dark).toContain('.ge-btn-primary');
    expect(dark).toContain('.ge-icon');
  });
});
