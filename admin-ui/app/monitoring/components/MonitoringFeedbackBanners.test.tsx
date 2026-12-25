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

  it('applies WCAG AA light/dark contrast classes and semantic success tokens to feedback banners', () => {
    render(
      <MonitoringFeedbackBanners
        error="Metrics request failed"
        success="Watchlist created"
        activeAlertsCount={1}
      />
    );

    const successText = screen.getByText('Watchlist created');
    const successAlert = successText.closest('[role="alert"]');
    expect(successAlert?.className).toContain('bg-success-surface');
    expect(successAlert?.className).toContain('border-success-border');
    expect(successAlert?.className).toContain('text-success');
    expect(successText.className).toContain('text-success');

    const errorAlert = screen.getByText('Metrics request failed').closest('[role="alert"]');
    expect(errorAlert?.className).toContain('border-red-200');
    expect(errorAlert?.className).toContain('bg-red-50');
    expect(errorAlert?.className).toContain('text-red-900');
    expect(errorAlert?.className).toContain('[&>svg]:text-red-700');
    expect(errorAlert?.className).toContain('dark:bg-red-950/60');
    expect(errorAlert?.className).toContain('dark:text-red-200');

    const activeAlertsBanner = screen.getByText('1 active alert require attention').closest('[role="alert"]');
    expect(activeAlertsBanner?.className).toContain('border-red-200');
    expect(activeAlertsBanner?.className).toContain('bg-red-50');
    expect(activeAlertsBanner?.className).toContain('text-red-900');
    expect(activeAlertsBanner?.className).toContain('[&>svg]:text-red-700');
    expect(activeAlertsBanner?.className).toContain('dark:bg-red-950/60');
    expect(activeAlertsBanner?.className).toContain('dark:text-red-200');
  });
});
