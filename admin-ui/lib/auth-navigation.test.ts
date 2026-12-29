import { describe, expect, it } from 'vitest';
import {
  DEFAULT_POST_LOGIN_REDIRECT,
  getRedirectTargetFromSearch,
  resolveUnauthenticatedRouteState,
  sanitizeRedirectPath,
} from './auth-navigation';

describe('sanitizeRedirectPath', () => {
  it('returns fallback for missing values', () => {
    expect(sanitizeRedirectPath(undefined)).toBe(DEFAULT_POST_LOGIN_REDIRECT);
    expect(sanitizeRedirectPath(null)).toBe(DEFAULT_POST_LOGIN_REDIRECT);
    expect(sanitizeRedirectPath('')).toBe(DEFAULT_POST_LOGIN_REDIRECT);
  });

  it('accepts internal absolute paths', () => {
    expect(sanitizeRedirectPath('/users')).toBe('/users');
    expect(sanitizeRedirectPath('/users/42?tab=keys')).toBe('/users/42?tab=keys');
  });

  it('rejects external and malformed redirect values', () => {
    expect(sanitizeRedirectPath('https://example.com')).toBe(DEFAULT_POST_LOGIN_REDIRECT);
    expect(sanitizeRedirectPath('//example.com')).toBe(DEFAULT_POST_LOGIN_REDIRECT);
    expect(sanitizeRedirectPath('javascript:alert(1)')).toBe(DEFAULT_POST_LOGIN_REDIRECT);
  });

  it.each([
    '/\\evil.example',
    '/\\/evil.example',
    '/\\\\evil.example/path',
    '/\t/evil.example',
    '/./\\evil.example',
    '/.//evil.example',
    '/users/..//evil.example',
    '/%2e%2e//evil.example',
    '/\\[not-a-host',
  ])('rejects %j, which can resolve to another site', (candidate) => {
    expect(sanitizeRedirectPath(candidate)).toBe(DEFAULT_POST_LOGIN_REDIRECT);
  });

  it.each([
    '/',
    '/users/42?tab=keys#sessions',
    '/audit?next=//example.com&url=https://example.com',
    '/users?search=corp\\admin',
    '/users?search=a%20b%5Cc',
  ])('keeps the ordinary admin path %j unchanged', (candidate) => {
    expect(sanitizeRedirectPath(candidate)).toBe(candidate);
  });

  it('returns only the checked path when the value names the placeholder host', () => {
    expect(sanitizeRedirectPath('/\\redirect-check.invalid/users')).toBe('/users');
    expect(sanitizeRedirectPath('/\\redirect-check.invalid//evil.example')).toBe(DEFAULT_POST_LOGIN_REDIRECT);
  });
});

describe('getRedirectTargetFromSearch', () => {
  it('extracts redirectTo from query string', () => {
    expect(getRedirectTargetFromSearch('?redirectTo=%2Fjobs%3Fstatus%3Dqueued')).toBe('/jobs?status=queued');
  });

  it('falls back when an encoded backslash would leave the site', () => {
    expect(getRedirectTargetFromSearch('?redirectTo=/%5Cevil.example')).toBe(DEFAULT_POST_LOGIN_REDIRECT);
  });

  it('falls back when redirectTo is not safe', () => {
    expect(getRedirectTargetFromSearch('?redirectTo=https%3A%2F%2Fevil.example')).toBe(
      DEFAULT_POST_LOGIN_REDIRECT
    );
  });
});

describe('resolveUnauthenticatedRouteState', () => {
  it('returns redirect state for auth failures', () => {
    expect(resolveUnauthenticatedRouteState(true)).toBe('redirect_to_login');
  });

  it('returns session-unavailable state for non-auth failures', () => {
    expect(resolveUnauthenticatedRouteState(false)).toBe('session_unavailable');
  });
});
