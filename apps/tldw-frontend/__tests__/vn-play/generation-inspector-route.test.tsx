import { render, screen } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import GenerationRoute from '@web/pages/vn-play/sessions/[sessionId]/generations';

const router = vi.hoisted(() => ({
  isReady: false, query: {} as { sessionId?: string | string[] }, push: vi.fn(),
}));
vi.mock('next/router', () => ({ useRouter: () => router }));
vi.mock('next/dynamic', () => ({
  default: () => ({ initialSessionId }: { initialSessionId?: number }) => (
    <div>Generation workspace for {initialSessionId ?? 'default'}</div>
  ),
}));

beforeEach(() => {
  router.isReady = false;
  router.query = {};
  router.push.mockReset();
});

it('waits for the router before mounting the requested inspector', () => {
  const { rerender } = render(<GenerationRoute />);
  expect(screen.queryByText(/Generation workspace/)).not.toBeInTheDocument();
  router.isReady = true;
  router.query = { sessionId: '0002' };
  rerender(<GenerationRoute />);
  expect(screen.getByText('Generation workspace for 2')).toBeVisible();
});

it.each([
  { id: undefined }, { id: 'abc' }, { id: '0' }, { id: '-1' },
  { id: '1.5' }, { id: '1e3' }, { id: '9007199254740993' }, { id: ['1', '2'] },
])('offers the session directory for an invalid ID ($id)', ({ id }) => {
  router.isReady = true;
  router.query = { sessionId: id };
  render(<GenerationRoute />);
  expect(screen.queryByText(/Generation workspace/)).not.toBeInTheDocument();
  expect(screen.getByText('Invalid session ID.')).toBeVisible();
  expect(screen.getByRole('link', { name: 'Back to sessions' })).toHaveAttribute('href', '/vn-play');
});
