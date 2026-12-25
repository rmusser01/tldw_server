import { describe, expect, it } from 'vitest';
import {
  buildBreadcrumbs,
  findActiveNavigationHref,
  getPageTitleForPath,
  matchesNavigationQuery,
  navigation,
  navigationSections,
  type NavigationItem,
} from './navigation';

describe('navigation information architecture', () => {
  it('exposes one searchable Registration Codes and Webhooks destination', () => {
    for (const [href, keyword] of [['/users/registration', 'codes'], ['/webhooks', 'hooks']]) {
      const items = navigation.filter(item => item.href === href);
      expect(items).toHaveLength(1);
      expect(matchesNavigationQuery(items[0], '', keyword)).toBe(true);
    }
  });

  it('disambiguates colliding Security Posture, Registration Codes, and Org Invitations labels while keeping search keywords', () => {
    const security = navigation.find((item) => item.href === '/security');
    const registration = navigation.find((item) => item.href === '/users/registration');
    const invitations = navigation.find((item) => item.href === '/invitations');

    expect(security?.name).toBe('Security Posture');
    expect(registration?.name).toBe('Registration Codes');
    expect(invitations?.name).toBe('Org Invitations');

    expect(matchesNavigationQuery(security as NavigationItem, 'Security & Compliance', 'security')).toBe(true);
    expect(matchesNavigationQuery(registration as NavigationItem, 'Identity & Access', 'registration')).toBe(true);
    expect(matchesNavigationQuery(invitations as NavigationItem, 'Identity & Access', 'invitations')).toBe(true);
  });
  it('keeps sections in the intended order', () => {
    expect(navigationSections.map((section) => section.title)).toEqual([
      'Overview',
      'Identity & Access',
      'AI & Models',
      'Operations',
      'Security & Compliance',
      'Cost & Usage',
      'Integrations',
      'Advanced',
    ]);
  });

  it('includes key admin destinations in operations, cost/usage, and security groups', () => {
    const operations = navigationSections.find((section) => section.title === 'Operations');
    const costUsage = navigationSections.find((section) => section.title === 'Cost & Usage');
    const securityCompliance = navigationSections.find((section) => section.title === 'Security & Compliance');
    const advanced = navigationSections.find((section) => section.title === 'Advanced');

    expect(operations?.items.map((item) => item.href)).toContain('/monitoring');
    expect(operations?.items.map((item) => item.href)).toContain('/dependencies');
    expect(operations?.items.map((item) => item.href)).toContain('/incidents');
    expect(costUsage?.items.map((item) => item.href)).toContain('/budgets');
    expect(securityCompliance?.items.map((item) => item.href)).toContain('/resource-governor');
    expect(securityCompliance?.items.map((item) => item.href)).toContain('/security');
    expect(advanced?.items.map((item) => item.href)).toContain('/config');

    const integrations = navigationSections.find((section) => section.title === 'Integrations');
    expect(integrations?.items.map((item) => item.href)).toContain('/webhooks');
  });
});

describe('matchesNavigationQuery', () => {
  const usersItem = navigation.find((item) => item.href === '/users') as NavigationItem;
  const providersItem = navigation.find((item) => item.href === '/providers') as NavigationItem;

  it('matches by item name', () => {
    expect(matchesNavigationQuery(usersItem, 'Identity & Access', 'users')).toBe(true);
  });

  it('matches by section name', () => {
    expect(matchesNavigationQuery(usersItem, 'Identity & Access', 'identity')).toBe(true);
  });

  it('matches by keyword metadata', () => {
    expect(matchesNavigationQuery(providersItem, 'AI & Models', 'models')).toBe(true);
  });

  it('returns false when query does not match', () => {
    expect(matchesNavigationQuery(usersItem, 'Identity & Access', 'billing')).toBe(false);
  });
});

describe('buildBreadcrumbs', () => {
  it('links only to existing application pages for every nested route', async () => {
    const { readdirSync } = await import('node:fs');
    const routes = readdirSync('app', { recursive: true, encoding: 'utf8' })
      .filter((file) => /(^|\/)page\.tsx$/.test(file))
      .map((file) => '/' + file.replace(/(^|\/)page\.tsx$/, '').replace(/\[[^\]]+\]/g, '42'));
    expect(routes).toContain('/billing/analytics');
    for (const route of routes.filter((path) => path.split('/').length > 2)) {
      const crumbs = buildBreadcrumbs(route);
      expect(crumbs.at(-1)?.current).toBe(true);
      for (const crumb of crumbs) {
        if (crumb.href) expect(routes, route).toContain(crumb.href);
      }
    }
  });
  it('builds nested breadcrumbs for static nested routes', () => {
    expect(buildBreadcrumbs('/roles/matrix')).toEqual([
      { label: 'Dashboard', href: '/', current: false },
      { label: 'Roles & Permissions', href: '/roles', current: false },
      { label: 'Permission Matrix', current: true },
    ]);
  });

  it('builds breadcrumbs for dynamic user detail routes', () => {
    expect(buildBreadcrumbs('/users/123')).toEqual([
      { label: 'Dashboard', href: '/', current: false },
      { label: 'Users', href: '/users', current: false },
      { label: 'User 123', current: true },
    ]);
  });
});

describe('findActiveNavigationHref', () => {
  it('selects the longest exact or segment-prefix match so /users/registration never highlights /users', () => {
    expect(findActiveNavigationHref('/users/registration', navigation)).toBe('/users/registration');
    expect(findActiveNavigationHref('/users/registration/', navigation)).toBe('/users/registration');
    expect(findActiveNavigationHref('/users/registration?tab=codes', navigation)).toBe('/users/registration');
    expect(findActiveNavigationHref('/users/123', navigation)).toBe('/users');
    expect(findActiveNavigationHref('/', navigation)).toBe('/');
  });

  it('enforces segment boundaries and avoids matching root for unknown paths', () => {
    expect(findActiveNavigationHref('/users-extra', navigation)).toBeNull();
    expect(findActiveNavigationHref('/unknown-page', navigation)).toBeNull();
  });
});

describe('getPageTitleForPath', () => {
  it('returns standardized tldw Admin title format for route', () => {
    expect(getPageTitleForPath('/users')).toBe('Users | tldw Admin');
    expect(getPageTitleForPath('/users/123')).toBe('User 123 | tldw Admin');
  });
});
