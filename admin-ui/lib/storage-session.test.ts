/* @vitest-environment jsdom */
import { afterEach, expect, it, vi } from 'vitest';
import { logout } from './auth';
import { getScopedItem, setScopedItem } from './scoped-storage';

const marker = (value: string) => { document.cookie = `admin_session=${value}; path=/`; };
afterEach(() => { document.cookie = 'admin_session=; path=/; max-age=0'; localStorage.clear(); vi.unstubAllGlobals(); });

it('isolates replaced sessions with a shared prefix and leaves the device theme alone', () => {
  marker('12345678-0000-4000-8000-000000000001');
  setScopedItem('admin_users_saved_views', 'A payroll review');
  setScopedItem('selectedOrgId', '42');
  localStorage.setItem('theme', 'dark');
  expect(getScopedItem('selectedOrgId')).toBe('42');
  marker('12345678-0000-4000-8000-000000000002');
  expect(getScopedItem('admin_users_saved_views')).toBeNull();
  expect(getScopedItem('selectedOrgId')).toBeNull();
  expect(localStorage.getItem('theme')).toBe('dark');
});

it('clears the logged-out namespace after the server expires its cookie', async () => {
  marker('12345678-0000-4000-8000-000000000001');
  setScopedItem('selectedOrgId', '42');
  vi.stubGlobal('fetch', vi.fn(async () => {
    document.cookie = 'admin_session=; path=/; max-age=0';
    return new Response('{}');
  }));
  await logout();
  expect(Object.values(localStorage)).not.toContain('42');
  expect(getScopedItem('selectedOrgId')).toBeNull();
});
