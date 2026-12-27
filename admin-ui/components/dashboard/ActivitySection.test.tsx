/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { ActivitySection } from './ActivitySection';
import type { DashboardSystemHealth } from '@/lib/dashboard-health';

vi.mock('next/link', () => ({
  default: ({ href, children, ...props }: { href: string; children: ReactNode }) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}));

vi.mock('recharts', () => {
  const MockContainer = ({ children }: { children?: ReactNode }) => <div>{children}</div>;
  return {
    ResponsiveContainer: MockContainer,
    AreaChart: MockContainer,
    Area: ({ dataKey, stroke, fill }: { dataKey?: string; stroke?: string; fill?: string }) => (
      <div data-testid={`chart-area-${dataKey}`} data-stroke={stroke} data-fill={fill} />
    ),
    Line: ({ dataKey, stroke }: { dataKey?: string; stroke?: string }) => (
      <div data-testid={`chart-line-${dataKey}`} data-stroke={stroke} />
    ),
    CartesianGrid: () => <div />,
    XAxis: () => <div />,
    YAxis: () => <div />,
    Tooltip: () => <div />,
  };
});

afterEach(() => {
  cleanup();
});

const activityData = [
  { name: 'Mon', requests: 1200, users: 120 },
  { name: 'Tue', requests: 1400, users: 136 },
];

describe('ActivitySection', () => {
  it('renders the expanded 8-subsystem health grid with timestamps', () => {
    const systemHealth: DashboardSystemHealth = {
      api: { status: 'healthy', checkedAt: '2026-02-17T10:00:00.000Z' },
      database: { status: 'healthy', checkedAt: '2026-02-17T10:00:01.000Z' },
      llm: { status: 'degraded', checkedAt: '2026-02-17T10:00:02.000Z' },
      rag: { status: 'healthy', checkedAt: '2026-02-17T10:00:03.000Z' },
      tts: { status: 'down', checkedAt: '2026-02-17T10:00:04.000Z' },
      stt: { status: 'healthy', checkedAt: '2026-02-17T10:00:05.000Z' },
      embeddings: { status: 'degraded', checkedAt: '2026-02-17T10:00:06.000Z' },
      cache: {
        status: 'healthy',
        checkedAt: '2026-02-17T10:00:07.000Z',
        cacheHitRatePct: 84.3,
      },
      jobQueue: {
        status: 'healthy',
        checkedAt: '2026-02-17T10:00:08.000Z',
      },
    };

    render(
      <ActivitySection
        activityChartData={activityData}
        systemHealth={systemHealth}
        activityRange="7d"
        onActivityRangeChange={vi.fn()}
      />
    );

    expect(screen.getByText('API Server')).toBeInTheDocument();
    expect(screen.getByText('Database')).toBeInTheDocument();
    expect(screen.getByText('LLM Services')).toBeInTheDocument();
    expect(screen.getByText('RAG Service')).toBeInTheDocument();
    expect(screen.getByText('TTS Service')).toBeInTheDocument();
    expect(screen.getByText('STT Service')).toBeInTheDocument();
    expect(screen.getByText('Embeddings')).toBeInTheDocument();
    expect(screen.getByText('RAG Cache')).toBeInTheDocument();
    expect(screen.getByText('Job Queue')).toBeInTheDocument();
    expect(screen.getByText('Cache hit rate: 84.3%')).toBeInTheDocument();
    expect(screen.getAllByText(/Last checked:/).length).toBe(9);
  });

  it('keeps independent activity warnings and health rows visible', () => {
    const systemHealth: DashboardSystemHealth = {
      api: { status: 'healthy', checkedAt: '2026-02-17T10:00:00.000Z' },
      database: { status: 'healthy', checkedAt: '2026-02-17T10:00:01.000Z' },
      llm: { status: 'down', checkedAt: '2026-02-17T10:05:00.000Z' },
      rag: { status: 'down', checkedAt: '2026-02-17T10:05:00.000Z' },
      tts: { status: 'down', checkedAt: '2026-02-17T10:05:00.000Z' },
      stt: { status: 'down', checkedAt: '2026-02-17T10:05:00.000Z' },
      embeddings: { status: 'down', checkedAt: '2026-02-17T10:05:00.000Z' },
      cache: { status: 'down', checkedAt: '2026-02-17T10:05:00.000Z' },
      jobQueue: { status: 'down', checkedAt: '2026-02-17T10:05:00.000Z', errorMessage: '5 quarantined job(s)' },
    };

    render(
      <ActivitySection
        activityChartData={activityData}
        systemHealth={systemHealth}
        activityRange="7d"
        warnings={['request_metrics_partial', 'user_metrics_unavailable']}
        onActivityRangeChange={vi.fn()}
      />
    );

    expect(screen.getByText(/only this worker.s retained request history/i)).toBeInTheDocument();
    expect(screen.getByText(/active user counts are unavailable/i)).toBeInTheDocument();
    expect(screen.getAllByText('Down').length).toBeGreaterThanOrEqual(7);
    expect(screen.getByText('5 quarantined job(s)')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'View Details' })).toBeInTheDocument();
  });

  it('calls range change handler when selecting a different activity range', () => {
    const onActivityRangeChange = vi.fn();
    const systemHealth: DashboardSystemHealth = {
      api: { status: 'healthy', checkedAt: '2026-02-17T10:00:00.000Z' },
      database: { status: 'healthy', checkedAt: '2026-02-17T10:00:01.000Z' },
      llm: { status: 'healthy', checkedAt: '2026-02-17T10:00:02.000Z' },
      rag: { status: 'healthy', checkedAt: '2026-02-17T10:00:03.000Z' },
      tts: { status: 'healthy', checkedAt: '2026-02-17T10:00:04.000Z' },
      stt: { status: 'healthy', checkedAt: '2026-02-17T10:00:05.000Z' },
      embeddings: { status: 'healthy', checkedAt: '2026-02-17T10:00:06.000Z' },
      cache: { status: 'healthy', checkedAt: '2026-02-17T10:00:07.000Z' },
      jobQueue: { status: 'healthy', checkedAt: '2026-02-17T10:00:08.000Z' },
    };

    render(
      <ActivitySection
        activityChartData={activityData}
        systemHealth={systemHealth}
        activityRange="7d"
        onActivityRangeChange={onActivityRangeChange}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: '24h' }));
    expect(onActivityRangeChange).toHaveBeenCalledWith('24h');
  });

  it('renders subsystem error messages without truncation so full diagnostics wrap cleanly', () => {
    const longError = 'Upstream connection timed out after 30000ms while checking replica health endpoint';
    const systemHealth: DashboardSystemHealth = {
      api: { status: 'healthy', checkedAt: '2026-02-17T10:00:00.000Z' },
      database: { status: 'degraded', checkedAt: '2026-02-17T10:00:01.000Z', errorMessage: longError },
      llm: { status: 'healthy', checkedAt: '2026-02-17T10:00:02.000Z' },
      rag: { status: 'healthy', checkedAt: '2026-02-17T10:00:03.000Z' },
      tts: { status: 'healthy', checkedAt: '2026-02-17T10:00:04.000Z' },
      stt: { status: 'healthy', checkedAt: '2026-02-17T10:00:05.000Z' },
      embeddings: { status: 'healthy', checkedAt: '2026-02-17T10:00:06.000Z' },
      cache: { status: 'healthy', checkedAt: '2026-02-17T10:00:07.000Z' },
      jobQueue: { status: 'healthy', checkedAt: '2026-02-17T10:00:08.000Z' },
    };

    render(
      <ActivitySection
        activityChartData={activityData}
        systemHealth={systemHealth}
        activityRange="7d"
        onActivityRangeChange={vi.fn()}
      />
    );

    const errorEl = screen.getByText(longError);
    expect(errorEl).toBeInTheDocument();
    expect(errorEl.className).toContain('break-words');
    expect(errorEl.className).not.toContain('truncate');
    expect(errorEl.className).not.toContain('max-w-[250px]');
  });

  it('uses CSS custom property chart tokens instead of hardcoded hex strokes', () => {
    const systemHealth: DashboardSystemHealth = {
      api: { status: 'healthy', checkedAt: '2026-02-17T10:00:00.000Z' },
      database: { status: 'healthy', checkedAt: '2026-02-17T10:00:01.000Z' },
      llm: { status: 'healthy', checkedAt: '2026-02-17T10:00:02.000Z' },
      rag: { status: 'healthy', checkedAt: '2026-02-17T10:00:03.000Z' },
      tts: { status: 'healthy', checkedAt: '2026-02-17T10:00:04.000Z' },
      stt: { status: 'healthy', checkedAt: '2026-02-17T10:00:05.000Z' },
      embeddings: { status: 'healthy', checkedAt: '2026-02-17T10:00:06.000Z' },
      cache: { status: 'healthy', checkedAt: '2026-02-17T10:00:07.000Z' },
      jobQueue: { status: 'healthy', checkedAt: '2026-02-17T10:00:08.000Z' },
    };

    render(
      <ActivitySection
        activityChartData={[
          { name: 'Mon', requests: 1200, users: 120, errorRate: 1.2, latencyP95: 250, costUsd: 12.5 },
          { name: 'Tue', requests: 1400, users: 136, errorRate: 0.8, latencyP95: 210, costUsd: 15.0 },
        ]}
        systemHealth={systemHealth}
        activityRange="7d"
        onActivityRangeChange={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: /Error Rate/i }));
    fireEvent.click(screen.getByRole('button', { name: /Latency p95/i }));
    fireEvent.click(screen.getByRole('button', { name: /Cost/i }));

    const requestsArea = screen.getByTestId('chart-area-requests');
    const usersArea = screen.getByTestId('chart-area-users');
    const errorLine = screen.getByTestId('chart-line-errorRate');
    const latencyLine = screen.getByTestId('chart-line-latencyP95');
    const costLine = screen.getByTestId('chart-line-costUsd');

    expect(requestsArea.dataset.stroke).toBe('hsl(var(--chart-1))');
    expect(requestsArea.dataset.fill).toBe('hsl(var(--chart-1))');
    expect(usersArea.dataset.stroke).toBe('hsl(var(--chart-2))');
    expect(usersArea.dataset.fill).toBe('hsl(var(--chart-2))');
    expect(errorLine.dataset.stroke).toBe('hsl(var(--chart-5, 0 84.2% 60.2%))');
    expect(latencyLine.dataset.stroke).toBe('hsl(var(--chart-3, 25 90% 42%))');
    expect(costLine.dataset.stroke).toBe('hsl(var(--chart-4, 280 65% 60%))');

    for (const el of [requestsArea, usersArea, errorLine, latencyLine, costLine]) {
      expect(el.dataset.stroke).toMatch(/^hsl\(var\(--chart-/);
      expect(el.dataset.stroke).not.toContain('#');
      expect(el.dataset.fill ?? '').not.toContain('#');
    }
  });

  it('uses semantic WCAG AA status token classes on healthy, degraded, and unknown subsystem badges', () => {
    const systemHealth: DashboardSystemHealth = {
      api: { status: 'healthy', checkedAt: '2026-02-17T10:00:00.000Z' },
      database: { status: 'degraded', checkedAt: '2026-02-17T10:00:01.000Z' },
      llm: { status: 'down', checkedAt: '2026-02-17T10:00:02.000Z' },
      rag: { status: 'unknown', checkedAt: '2026-02-17T10:00:03.000Z' },
      tts: { status: 'healthy', checkedAt: '2026-02-17T10:00:04.000Z' },
      stt: { status: 'healthy', checkedAt: '2026-02-17T10:00:05.000Z' },
      embeddings: { status: 'healthy', checkedAt: '2026-02-17T10:00:06.000Z' },
      cache: { status: 'healthy', checkedAt: '2026-02-17T10:00:07.000Z' },
      jobQueue: { status: 'healthy', checkedAt: '2026-02-17T10:00:08.000Z' },
    };

    render(
      <ActivitySection
        activityChartData={[
          { name: 'Mon', requests: 1200, users: 120, costUsd: 12.5 },
          { name: 'Tue', requests: 1400, users: 136, costUsd: 15.0 },
        ]}
        systemHealth={systemHealth}
        activityRange="7d"
        onActivityRangeChange={vi.fn()}
      />
    );

    const healthyBadges = screen.getAllByText('Healthy');
    for (const badge of healthyBadges) {
      expect(badge.className).not.toContain('bg-green-500');
      expect(badge.className).toContain('bg-success-surface');
      expect(badge.className).toContain('text-success');
      expect(badge.className).toContain('border-success-border');
    }

    const degradedBadge = screen.getByText('Degraded');
    expect(degradedBadge.className).not.toContain('bg-yellow-500');
    expect(degradedBadge.className).toContain('bg-warning-surface');
    expect(degradedBadge.className).toContain('text-warning');
    expect(degradedBadge.className).toContain('border-warning-border');

    const unknownBadge = screen.getByText('Unknown');
    expect(unknownBadge.className).toContain('bg-uncertain-surface');
    expect(unknownBadge.className).toContain('text-uncertain');
    expect(unknownBadge.className).toContain('border-uncertain-border');

    const costButton = screen.getByRole('button', { name: /Cost/i });
    const costIconBefore = costButton.querySelector('svg');
    expect(costIconBefore?.getAttribute('class')).toContain('text-emerald-700');
    expect(costIconBefore?.getAttribute('class')).toContain('dark:text-emerald-400');

    fireEvent.click(costButton);
    expect(costButton.getAttribute('aria-pressed')).toBe('true');
    const costIconAfter = costButton.querySelector('svg');
    expect(costIconAfter?.getAttribute('class')).not.toContain('text-emerald-700');
    expect(costIconAfter?.getAttribute('class')).not.toContain('dark:text-emerald-400');
  });
});
