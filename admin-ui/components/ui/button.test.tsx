/* @vitest-environment jsdom */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { Button } from './button';

describe('Button', () => {
  it('disables and shows loading UI when loading is true', () => {
    const { container } = render(
      <Button loading loadingText="Saving...">
        Save
      </Button>
    );

    const button = screen.getByRole('button');
    expect(button).toBeDisabled();
    expect(button.getAttribute('aria-busy')).toBe('true');
    expect(button.getAttribute('data-loading')).toBe('true');
    expect(screen.getByText('Saving...')).toBeInTheDocument();
    expect(container.querySelector('.animate-spin')).toBeInTheDocument();
  });

  it('uses quiet operational styling without bouncy scale or heavy drop shadows', () => {
    const { rerender } = render(<Button>Save</Button>);

    const primaryButton = screen.getByRole('button', { name: 'Save' });
    expect(primaryButton.className).toContain('transition-colors');
    expect(primaryButton.className).toContain('shadow-xs');
    expect(primaryButton.className).not.toContain('active:scale-95');
    expect(primaryButton.className).not.toContain('shadow-md');
    expect(primaryButton.className).not.toContain('hover:shadow-lg');

    rerender(<Button variant="destructive">Delete</Button>);
    const destructiveButton = screen.getByRole('button', { name: 'Delete' });
    expect(destructiveButton.className).toContain('shadow-xs');
    expect(destructiveButton.className).not.toContain('shadow-md');
    expect(destructiveButton.className).not.toContain('hover:shadow-lg');
  });
});
