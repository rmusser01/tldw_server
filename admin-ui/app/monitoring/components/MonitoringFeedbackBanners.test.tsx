/* @vitest-environment jsdom */
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import MonitoringFeedbackBanners from './MonitoringFeedbackBanners';

describe('MonitoringFeedbackBanners', () => {
  afterEach(() => {
    cleanup();
  });

  it('renders error, success, and active alert banners when present', () => {
    render(
      <MonitoringFeedbackBanners
        error="Failed to load monitoring data"
        success="Watchlist created"
        activeAlertsCount={2}
      />
    );

    expect(screen.getByText('Failed to load monitoring data')).toBeInTheDocument();
    expect(screen.getByText('Watchlist created')).toBeInTheDocument();
    expect(screen.getByText('2 active alerts require attention')).toBeInTheDocument();
    expect(
      screen.getByTestId('monitoring-alert-count-live').textContent
    ).toContain('2 active alerts currently require attention.');
  });

  it('keeps the live region while omitting optional banners', () => {
    render(
      <MonitoringFeedbackBanners
        error=""
        success=""
        activeAlertsCount={0}
      />
    );

    expect(
      screen.getByTestId('monitoring-alert-count-live').textContent
    ).toContain('0 active alerts currently require attention.');
    expect(screen.queryByText('Failed to load monitoring data')).not.toBeInTheDocument();
    expect(screen.queryByText('Watchlist created')).not.toBeInTheDocument();
    expect(screen.queryByText(/require attention$/)).not.toBeInTheDocument();
  });

  it('applies dark-mode surface, border, and text contrast classes to feedback banners', () => {
    render(
      <MonitoringFeedbackBanners
        error="Metrics request failed"
        success="Watchlist created"
        activeAlertsCount={1}
      />
    );

    const successText = screen.getByText('Watchlist created');
    const successAlert = successText.closest('[role="alert"]');
    expect(successAlert?.className).toContain('dark:bg-emerald-950/60');
    expect(successAlert?.className).toContain('dark:border-emerald-800');
    expect(successText.className).toContain('text-emerald-900');
    expect(successText.className).toContain('dark:text-emerald-200');

    const errorAlert = screen.getByText('Metrics request failed').closest('[role="alert"]');
    expect(errorAlert?.className).toContain('dark:bg-red-950/60');
    expect(errorAlert?.className).toContain('dark:text-red-200');
  });
});
