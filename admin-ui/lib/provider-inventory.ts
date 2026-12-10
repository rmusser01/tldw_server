import type { LLMProvider } from '@/types';

/** Normalize provider discovery while preserving the server's readiness and override fields. */
export function providerInventory(payload: unknown): LLMProvider[] | null {
  if (!payload || typeof payload !== 'object') return null;
  const envelope = payload as Record<string, unknown>;
  if (envelope.error) return null;
  const raw = 'providers' in envelope ? envelope.providers : payload;
  if (!raw || typeof raw !== 'object') return null;
  const entries = Array.isArray(raw) ? raw.map(value => [undefined, value] as const) : Object.entries(raw);
  return entries.flatMap(([hint, value]) => {
    if (!value || typeof value !== 'object') return [];
    const row = value as Partial<LLMProvider> & { readiness_reason_code?: string };
    const name = row.name ?? hint;
    if (typeof name !== 'string' || !name) return [];
    return [{ ...row, name, enabled: row.enabled !== false && row.readiness_reason_code !== 'provider_disabled' }];
  });
}

export function isConfiguredProvider(provider: LLMProvider): boolean {
  return provider.enabled && provider.is_configured !== false;
}
