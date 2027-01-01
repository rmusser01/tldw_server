import React from 'react';
import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import ResearchersPage from '@web/pages/for/researchers';

vi.mock('next/head', () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

vi.mock('next/link', () => ({
  default: ({
    href,
    children,
    ...rest
  }: {
    href: string;
    children: React.ReactNode;
  }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

describe('ResearchersPage CTA routing', () => {
  it('opens the published install guide and documentation from both sets of actions', () => {
    render(<ResearchersPage />);
    const docs = 'https://www.tldwproject.com/server/docs/';
    const setup = docs + 'Getting_Started/';

    expect(screen.getByRole('link', { name: 'Start Self-Hosting Free' })).toHaveAttribute(
      'href',
      setup
    );
    expect(screen.getByRole('link', { name: 'View Documentation' })).toHaveAttribute(
      'href',
      docs
    );
    expect(screen.getByRole('link', { name: 'Download Free' })).toHaveAttribute(
      'href',
      setup
    );
    expect(screen.getByRole('link', { name: 'Read the Docs' })).toHaveAttribute(
      'href',
      docs
    );
  });
});
