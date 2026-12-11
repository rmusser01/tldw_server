/* @vitest-environment jsdom */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';

// We need to control document.cookie to simulate different sessions.
// The module reads document.cookie at call time, so we can change it between calls.

let scopedStorage: typeof import('../scoped-storage');

describe('scoped-storage', () => {
  const originalCookie = Object.getOwnPropertyDescriptor(document, 'cookie');
  let cookieJar: string;

  beforeEach(() => {
    localStorage.clear();
    cookieJar = 'admin_session=11111111-0000-4000-8000-000000000001';
    // Mock document.cookie getter to return our controlled value
    Object.defineProperty(document, 'cookie', {
      get: () => cookieJar,
      set: () => {},
      configurable: true,
    });
    vi.resetModules();
  });

  afterEach(() => {
    // Restore original cookie descriptor
    if (originalCookie) {
      Object.defineProperty(document, 'cookie', originalCookie);
    }
    localStorage.clear();
  });

  async function loadModule() {
    scopedStorage = await import('../scoped-storage');
    return scopedStorage;
  }

  it('getScopedItem returns null for missing keys', async () => {
    const { getScopedItem } = await loadModule();
    expect(getScopedItem('nonexistent')).toBeNull();
  });

  it('setScopedItem + getScopedItem round-trips correctly', async () => {
    const { getScopedItem, setScopedItem } = await loadModule();
    setScopedItem('testKey', 'hello world');
    expect(getScopedItem('testKey')).toBe('hello world');
  });

  it('scopes keys per session cookie value', async () => {
    const { getScopedItem, setScopedItem } = await loadModule();

    // Write with session abc12345xyz
    setScopedItem('orgId', '42');
    expect(getScopedItem('orgId')).toBe('42');

    // Switch to a different session
    cookieJar = 'admin_session=22222222-0000-4000-8000-000000000002';
    expect(getScopedItem('orgId')).toBeNull();

    // Write with the new session
    setScopedItem('orgId', '99');
    expect(getScopedItem('orgId')).toBe('99');

    // Switch back to original session -- old value still there
    cookieJar = 'admin_session=11111111-0000-4000-8000-000000000001';
    expect(getScopedItem('orgId')).toBe('42');
  });

  it('clearScopedStorage removes all keys for current session only', async () => {
    const { getScopedItem, setScopedItem, clearScopedStorage } = await loadModule();

    // Write keys under session A
    setScopedItem('key1', 'a');
    setScopedItem('key2', 'b');

    // Write keys under session B
    cookieJar = 'admin_session=22222222-0000-4000-8000-000000000002';
    setScopedItem('key1', 'x');

    // Clear session B
    clearScopedStorage();
    expect(getScopedItem('key1')).toBeNull();

    // Session A keys should be untouched
    cookieJar = 'admin_session=11111111-0000-4000-8000-000000000001';
    expect(getScopedItem('key1')).toBe('a');
    expect(getScopedItem('key2')).toBe('b');
  });

  it('ignores a legacy view with no verifiable owner', async () => {
    const { getScopedItem } = await loadModule();

    // Place a legacy (unscoped) key directly in localStorage
    localStorage.setItem('admin_org_saved_views', '["view1"]');

    expect(getScopedItem('admin_org_saved_views')).toBeNull();
  });

  it('does not migrate when scoped key already exists', async () => {
    const { getScopedItem, setScopedItem } = await loadModule();

    // Pre-populate both scoped and legacy keys
    setScopedItem('myKey', 'scoped-value');
    localStorage.setItem('myKey', 'legacy-value');

    // Should return the scoped value, not the legacy one
    expect(getScopedItem('myKey')).toBe('scoped-value');

    // Legacy key should remain (not touched because scoped key was found)
    expect(localStorage.getItem('myKey')).toBe('legacy-value');
  });

  it('removeScopedItem removes only the scoped key', async () => {
    const { getScopedItem, setScopedItem, removeScopedItem } = await loadModule();
    setScopedItem('toRemove', 'value');
    expect(getScopedItem('toRemove')).toBe('value');

    removeScopedItem('toRemove');
    expect(getScopedItem('toRemove')).toBeNull();
  });

  it.each(['', 'admin_session=1'])('ignores shared storage for an absent or legacy marker %s', async (marker) => {
    cookieJar = marker;
    const { getScopedItem, setScopedItem } = await loadModule();

    setScopedItem('noSession', 'val');
    expect(getScopedItem('noSession')).toBeNull();
    expect(localStorage.length).toBe(0);
  });
});
