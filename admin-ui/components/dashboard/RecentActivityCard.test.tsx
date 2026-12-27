/* @vitest-environment jsdom */
import type { ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { RecentActivityCard, getResourceTypeLabel } from './RecentActivityCard';
import type { AuditLog } from '@/types';

vi.mock('next/link', () => ({
  default: ({ href, children, ...props }: { href: string; children: ReactNode }) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}));

afterEach(() => {
  cleanup();
});

const formatTimeAgo = () => '1m ago';

describe('getResourceTypeLabel', () => {
  it('normalizes resource identifiers into readable badge labels', () => {
    expect(getResourceTypeLabel('api_keys:123')).toBe('api keys');
    expect(getResourceTypeLabel('resource-governor')).toBe('resource governor');
    expect(getResourceTypeLabel(undefined)).toBe('system');
  });
});

describe('RecentActivityCard', () => {
  it('renders username and resource badge with expandable details', () => {
    const logs: AuditLog[] = [
      {
        id: '1',
        timestamp: '2026-02-17T10:00:00.000Z',
        user_id: 12,
        username: 'alice',
        action: 'login_failed',
        resource: 'auth:session',
        details: { reason: 'invalid_password' },
      },
    ];

    render(
      <RecentActivityCard
        loading={false}
        recentActivity={logs}
        formatTimeAgo={formatTimeAgo}
      />
    );

    expect(screen.getByText('login_failed')).toBeInTheDocument();
    expect(screen.getByText('auth')).toBeInTheDocument();
    expect(screen.getByText('alice')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Details' }));
    expect(
      screen.getByText((value) => value.includes('"reason": "invalid_password"'))
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Hide' })).toBeInTheDocument();
  });

  it('falls back to user id when username is not available', () => {
    const logs: AuditLog[] = [
      {
        id: '2',
        timestamp: '2026-02-17T11:00:00.000Z',
        user_id: 42,
        action: 'key_created',
        resource: 'api_keys:42',
      },
    ];

    render(
      <RecentActivityCard
        loading={false}
        recentActivity={logs}
        formatTimeAgo={formatTimeAgo}
      />
    );

    expect(screen.getByText('api keys')).toBeInTheDocument();
    expect(screen.getByText('User 42')).toBeInTheDocument();
  });

  it('includes dark-mode and high-contrast classes on severity filter badges and icon containers', () => {
    const logs: AuditLog[] = [
      {
        id: '1',
        timestamp: '2026-02-17T10:00:00.000Z',
        user_id: 1,
        username: 'alice',
        action: 'login_failed',
        resource: 'auth:session',
      },
      {
        id: '2',
        timestamp: '2026-02-17T10:01:00.000Z',
        user_id: 2,
        username: 'bob',
        action: 'key_revoked',
        resource: 'api_keys:2',
      },
      {
        id: '3',
        timestamp: '2026-02-17T10:02:00.000Z',
        user_id: 3,
        username: 'carol',
        action: 'key_created',
        resource: 'api_keys:3',
      },
    ];

    const { container } = render(
      <RecentActivityCard
        loading={false}
        recentActivity={logs}
        formatTimeAgo={formatTimeAgo}
      />
    );

    const criticalBtn = screen.getByRole('button', { name: /Critical/i });
    const warningBtn = screen.getByRole('button', { name: /Warning/i });
    const infoBtn = screen.getByRole('button', { name: /Info/i });

    expect(criticalBtn.innerHTML).toContain('dark:bg-red-950');
    expect(criticalBtn.innerHTML).toContain('dark:text-red-200');
    expect(warningBtn.innerHTML).toContain('bg-amber-100');
    expect(warningBtn.innerHTML).toContain('text-amber-900');
    expect(warningBtn.innerHTML).toContain('dark:bg-amber-950');
    expect(warningBtn.innerHTML).toContain('dark:text-amber-200');
    expect(infoBtn.innerHTML).toContain('dark:bg-blue-950');
    expect(infoBtn.innerHTML).toContain('dark:text-blue-200');

    const iconContainers = container.querySelectorAll('.rounded-full.p-2');
    expect(iconContainers.length).toBe(3);
    expect(iconContainers[0].className).toContain('dark:bg-red-950/70');
    expect(iconContainers[1].className).toContain('dark:bg-amber-950/70');
    expect(iconContainers[2].className).toContain('dark:bg-blue-950/70');
  });
});
