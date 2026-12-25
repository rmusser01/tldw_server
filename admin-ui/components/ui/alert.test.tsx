/* @vitest-environment jsdom */
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { Alert, AlertDescription } from './alert';

afterEach(() => {
  cleanup();
});

describe('Alert', () => {
  it('renders WCAG AA semantic success token classes for variant="success"', () => {
    render(
      <Alert variant="success">
        <AlertDescription>Configuration saved</AlertDescription>
      </Alert>
    );

    const alert = screen.getByRole('alert');
    expect(alert.className).toContain('border-success-border');
    expect(alert.className).toContain('bg-success-surface');
    expect(alert.className).toContain('text-success');
    expect(alert.className).toContain('[&>svg]:text-success');
    expect(alert.className).not.toContain('bg-green-50');
    expect(alert.className).not.toContain('text-green-800');
  });
});
