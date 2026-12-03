import React from 'react';
import { renderToString } from 'react-dom/server';
import { render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { LandingLayout } from '@web/components/landing/LandingLayout';
import JournalistsPage from '@web/pages/for/journalists';
import ResearchersPage from '@web/pages/for/researchers';
import OsintPage from '@web/pages/for/osint';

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

describe('LandingLayout research handoff', () => {
  it('renders the audience title as a single text node in the initial HTML', () => {
    const html = renderToString(
      <LandingLayout title="Researchers" description="Research workspace" segment="researchers">
        <div>Landing body</div>
      </LandingLayout>
    );
    expect(html).toContain('<title>Researchers | tldw</title>');
  });

  it('routes all Researchers navigation links to the deep research console', () => {
    render(
      <LandingLayout
        title="Researchers"
        description="Research workspace"
        segment="researchers"
      >
        <div>Landing body</div>
      </LandingLayout>
    );

    const researcherLinks = screen.getAllByRole('link', { name: 'Researchers' });

    expect(researcherLinks).toHaveLength(2);
    expect(researcherLinks.map((link) => link.getAttribute('href'))).toEqual([
      '/research',
      '/research',
    ]);
  });
});

const docs = 'https://www.tldwproject.com/server/docs/';
const install = docs + 'Getting_Started/';
const repo = 'https://github.com/rmusser01/tldw_server';

describe.each([
  { audience: 'researchers', Page: ResearchersPage, secondary: docs },
  { audience: 'journalists', Page: JournalistsPage, secondary: docs },
  { audience: 'OSINT', Page: OsintPage, secondary: repo },
])('$audience landing page', ({ Page, secondary }) => {
  it('connects both sets of primary and secondary actions to published content', () => {
    render(<Page />);
    const links = within(screen.getByRole('main')).getAllByRole('link');
    expect(links.map((link) => link.getAttribute('href'))).toEqual([
      install, secondary, install, secondary,
    ]);
  });

  it('offers working header, footer and in-page navigation', () => {
    render(<Page />);
    const header = within(screen.getByRole('navigation'));
    const footer = within(screen.getByRole('contentinfo'));
    const hrefs = (links: HTMLElement[]) => links.map((link) => link.getAttribute('href'));
    expect(hrefs(header.getAllByRole('link'))).toEqual([
      '/', '/for/journalists', '/research', '/for/osint', repo, '/login',
    ]);
    expect(hrefs(footer.getAllByRole('link'))).toEqual([
      '#features', docs, '/for/journalists', '/research', '/for/osint', repo,
      install, repo + '/blob/main/CONTRIBUTING.md',
    ]);
    const fragment = footer.getByRole('link', { name: 'Features' }).getAttribute('href');
    expect(document.querySelector(fragment + ' h2')).toBeVisible();
  });
});
