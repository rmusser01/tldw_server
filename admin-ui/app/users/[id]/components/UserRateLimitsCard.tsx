'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Clock } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { useConfirm } from '@/components/ui/confirm-dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { api } from '@/lib/api-client';
import { useResourceState } from '@/lib/use-resource-state';

const resource = 'api.default';

export function UserRateLimitsCard({ userId, canManage }: { userId: string; canManage: boolean }) {
  const load = useCallback(async () => {
    const limits = await api.getUserRateLimits(userId);
    return limits.find((row) => row.resource === resource) ?? null;
  }, [userId]);
  const { value, loading, error, reload } = useResourceState({ load, initialValue: null });
  const [perMinute, setPerMinute] = useState('');
  const [burst, setBurst] = useState('');
  const [saving, setSaving] = useState(false);
  const [writeError, setWriteError] = useState('');
  const [saved, setSaved] = useState(false);
  const pending = useRef(false);
  const mounted = useRef(true);
  const confirm = useConfirm();

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    setPerMinute(value?.limit_per_min?.toString() ?? '');
    setBurst(value?.burst?.toString() ?? '');
  }, [value, loading, error]);

  const disabled = !canManage || loading || Boolean(error) || saving;
  const hasLimit = value?.limit_per_min != null || value?.burst != null;

  async function save(clear: boolean) {
    if (disabled || pending.current) return;
    pending.current = true;
    setSaving(true);
    setWriteError('');
    setSaved(false);
    try {
      if (clear && !(await confirm({
        title: 'Clear default API limits',
        message: 'This user will inherit role or default limits for api.default.',
        confirmText: 'Clear',
        variant: 'warning',
      }))) return;
      if (!mounted.current) return;
      const minuteValue = !clear && perMinute.trim() ? Number(perMinute) : null;
      const burstValue = !clear && burst.trim() ? Number(burst) : null;
      if ([minuteValue, burstValue].some((number) => number !== null && (!Number.isSafeInteger(number) || number < 1))) {
        setWriteError('Enter positive whole numbers for the rate and burst.');
        return;
      }
      await api.setUserRateLimits(userId, { resource, limit_per_min: minuteValue, burst: burstValue });
      if (mounted.current) {
        await reload();
        setSaved(true);
      }
    } catch (cause) {
      if (mounted.current) setWriteError(cause instanceof Error ? cause.message : 'Failed to save rate limits.');
    } finally {
      pending.current = false;
      if (mounted.current) setSaving(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><Clock className="h-5 w-5" />Rate Limits</CardTitle>
        <CardDescription>Default API limits for this user ({resource})</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {error ? (
          <div role="alert">Rate limits unavailable. {error} <Button variant="outline" onClick={reload}>Retry rate limits</Button></div>
        ) : loading ? <p>Loading rate limits…</p> : !hasLimit && <p>Inherits the role or default limits.</p>}
        <div className="grid gap-4 sm:grid-cols-2">
          <div><Label htmlFor="user-rate-minute">Requests per minute</Label>
            <Input id="user-rate-minute" type="number" min="1" step="1" value={error ? '' : perMinute} disabled={disabled}
              onChange={(event) => { setSaved(false); setPerMinute(event.target.value); }} /></div>
          <div><Label htmlFor="user-rate-burst">Burst</Label>
            <Input id="user-rate-burst" type="number" min="1" step="1" value={error ? '' : burst} disabled={disabled}
              onChange={(event) => { setSaved(false); setBurst(event.target.value); }} /></div>
        </div>
        {writeError && <p role="alert">{writeError}</p>}
        {saved && !error && !loading && <p role="status">Rate limits saved.</p>}
        <div className="flex gap-2">
          <Button onClick={() => void save(false)} disabled={disabled || (!perMinute && !burst)}>Save Limits</Button>
          {hasLimit && <Button variant="outline" onClick={() => void save(true)} disabled={disabled}>Clear</Button>}
        </div>
      </CardContent>
    </Card>
  );
}
