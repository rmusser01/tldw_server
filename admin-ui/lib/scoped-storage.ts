/** Preferences belong to one login. The public namespace grants no API access. */
export function getStorageNamespace(): string | null {
  if (typeof document === 'undefined') return null;
  const marker = document.cookie.match(/(?:^|;\s*)admin_session=([\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12})(?:;|$)/i)?.[1];
  return marker ? `tldw_admin_v2_${marker}_` : null;
}

function scopedKey(key: string): string | null {
  const namespace = getStorageNamespace();
  return namespace && namespace + key;
}

export function getScopedItem(key: string): string | null {
  const scoped = scopedKey(key);
  return scoped && typeof localStorage !== 'undefined' ? localStorage.getItem(scoped) : null;
}

export function setScopedItem(key: string, value: string): void {
  const scoped = scopedKey(key);
  if (scoped && typeof localStorage !== 'undefined') localStorage.setItem(scoped, value);
}

export function removeScopedItem(key: string): void {
  const scoped = scopedKey(key);
  if (scoped && typeof localStorage !== 'undefined') localStorage.removeItem(scoped);
}

export function clearScopedStorage(namespace = getStorageNamespace()): void {
  if (!namespace || typeof localStorage === 'undefined') return;
  for (let i = localStorage.length - 1; i >= 0; i--) {
    const key = localStorage.key(i);
    if (key?.startsWith(namespace)) localStorage.removeItem(key);
  }
}

export { scopedKey as _scopedKeyForTesting };
