'use client';

import { useState } from 'react';
import { PermissionGuard } from '@/components/PermissionGuard';
import { ResponsiveLayout } from '@/components/ResponsiveLayout';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Bug, Gauge, Key, Search } from 'lucide-react';
import { api } from '@/lib/api-client';
import { isSingleUserMode } from '@/lib/auth';
import { formatDateTime } from '@/lib/format';

const parsePositiveUserId = (rawValue: string): number | null => {
  const trimmed = rawValue.trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null;
};

export default function DebugPage() {
  const allowedRoles = isSingleUserMode()
    ? ['admin', 'super_admin', 'owner']
    : ['super_admin', 'owner'];
  return (
    <PermissionGuard variant="route" requireAuth role={allowedRoles}>
      <ResponsiveLayout>
        <div className="p-4 lg:p-8">
          <div className="mb-8">
            <h1 className="text-3xl font-bold flex items-center gap-2">
              <Bug className="h-8 w-8" />
              Debug Tools
            </h1>
            <p className="text-muted-foreground">
              Admin-only diagnostic tools for troubleshooting authentication and billing issues
            </p>
          </div>

          <Alert className="mb-6 border-yellow-200 bg-yellow-50">
            <AlertDescription className="text-yellow-800">
              These tools are for debugging purposes only. Be careful with sensitive information.
            </AlertDescription>
          </Alert>

          <div className="grid gap-6 lg:grid-cols-2">
            <Card>
              <CardHeader><CardTitle>Key record and budget</CardTitle>
                <CardDescription>Inspect a user’s key metadata, spending limits and measured usage.</CardDescription></CardHeader>
              <CardContent><KeyTargetTool /></CardContent>
            </Card>
            {/* User Lookup Tool */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Search className="h-5 w-5" />
                  Lookup by User ID
                </CardTitle>
                <CardDescription>Retrieve user details by numeric ID instead of raw API key</CardDescription>
              </CardHeader>
              <CardContent>
                <UserLookupTool />
              </CardContent>
            </Card>
            {/* Permission Resolver */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Key className="h-5 w-5" />
                  Permission Resolver
                </CardTitle>
                <CardDescription>Resolve effective permissions for a user by ID</CardDescription>
              </CardHeader>
              <CardContent>
                <PermissionResolverTool />
              </CardContent>
            </Card>

            {/* Token Decoder */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Search className="h-5 w-5" />
                  Token Decoder
                </CardTitle>
                <CardDescription>Inspect decoded claims and signature verification status</CardDescription>
              </CardHeader>
              <CardContent>
                <TokenDecoderTool />
              </CardContent>
            </Card>

            {/* Rate Limit Simulator */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Gauge className="h-5 w-5" />
                  Rate Limit Simulator
                </CardTitle>
                <CardDescription>Check what rate limits apply for a given user and endpoint</CardDescription>
              </CardHeader>
              <CardContent>
                <RateLimitSimTool />
              </CardContent>
            </Card>
          </div>
        </div>
      </ResponsiveLayout>
    </PermissionGuard>
  );
}

function KeyTargetTool() {
  const [userId, setUserId] = useState('');
  const [keyId, setKeyId] = useState('');
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.debugGetKeyTarget>> | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const lookup = async () => {
    const user = parsePositiveUserId(userId);
    const key = parsePositiveUserId(keyId);
    setResult(null);
    if (user === null || key === null) { setError('Enter positive user and key record IDs'); return; }
    setError('');
    setLoading(true);
    try { setResult(await api.debugGetKeyTarget(user, key)); }
    catch (err) { setError(err instanceof Error ? err.message : 'Key lookup failed'); }
    finally { setLoading(false); }
  };

  return <form aria-label="Key record and budget" className="space-y-3" onSubmit={event => { event.preventDefault(); void lookup(); }}>
    <Label htmlFor="key-owner-id">Key owner user ID</Label>
    <Input id="key-owner-id" inputMode="numeric" disabled={loading} value={userId}
      onChange={event => { setUserId(event.target.value); setResult(null); setError(''); }} />
    <Label htmlFor="key-record-id">Key record ID</Label>
    <Input id="key-record-id" inputMode="numeric" disabled={loading} value={keyId}
      onChange={event => { setKeyId(event.target.value); setResult(null); setError(''); }} />
    <Button type="submit" disabled={loading} loading={loading}>Look up key</Button>
    {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
    {result && <div className="space-y-2 text-sm">
      <p>{result.name || `Key ${result.api_key_id}`}</p>
      <p>User {result.user_id} · Key {result.api_key_id} · {result.over_budget ? 'Over budget' : 'Within budget'}</p>
      <dl>{(['day', 'month'] as const).map(period => {
        const used = result[period];
        const tokens = result.limits[`llm_budget_${period}_tokens`];
        const cost = result.limits[`llm_budget_${period}_usd`];
        return <div key={period}><dt className="font-medium">{period === 'day' ? 'Today (UTC)' : 'Rolling 30 days'}</dt>
          <dd>{used.tokens} / {tokens ?? 'unlimited'} tokens</dd>
          <dd>${used.usd.toLocaleString(undefined, { maximumFractionDigits: 6 })} / {cost == null ? 'unlimited' : `$${cost}`}</dd></div>;
      })}</dl>
    </div>}
  </form>;
}

function PermissionResolverTool() {
  const [userId, setUserId] = useState('');
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.debugResolvePermissions>> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const resolve = async () => {
    const target = parsePositiveUserId(userId);
    setResult(null);
    if (target === null) { setError('Enter a valid positive user ID'); return; }
    setLoading(true);
    setError('');
    try {
      const response = await api.debugResolvePermissions(target);
      if (response.error) setError(response.error);
      else setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Permission resolution failed');
    } finally { setLoading(false); }
  };

  return (
    <form aria-label="Permission resolver" className="space-y-4" onSubmit={event => { event.preventDefault(); void resolve(); }}>
      <Label htmlFor="perm-user-id">Permission subject user ID</Label>
      <Input id="perm-user-id" inputMode="numeric" disabled={loading} value={userId}
        onChange={event => { setUserId(event.target.value); setResult(null); setError(''); }} />
      <Button type="submit" disabled={loading} loading={loading}>Resolve permissions</Button>
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
      {result && <dl className="space-y-1 text-sm">
        <dt>User ID</dt><dd>{result.user_id}</dd>
        <dt>Roles</dt><dd>{result.roles.join(', ') || 'None'}</dd>
        <dt>Effective permissions</dt><dd>{result.effective_permissions.join(', ') || 'None'}</dd>
      </dl>}
    </form>
  );
}

function TokenDecoderTool() {
  const [token, setToken] = useState('');
  const [result, setResult] = useState<Awaited<ReturnType<typeof api.debugValidateToken>> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const decode = async () => {
    const target = token.trim();
    setResult(null);
    if (!target) { setError('Paste a JWT token'); return; }
    setToken('');
    setLoading(true);
    setError('');
    try {
      const response = await api.debugValidateToken(target);
      if (!response.decoded) setError(response.error || 'Unable to decode token');
      else setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Token decoding failed');
    } finally { setLoading(false); }
  };

  return (
    <form aria-label="Token decoder" className="space-y-4" onSubmit={event => { event.preventDefault(); void decode(); }}>
      <Label htmlFor="debug-token">JWT Token</Label>
      <Input id="debug-token" type="password" autoComplete="off" disabled={loading} value={token}
        onChange={event => { setToken(event.target.value); setError(''); setResult(null); }} />
      <Button type="submit" disabled={loading} loading={loading}>Decode token</Button>
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
      {result && <div className="space-y-1 text-sm">
        <p>{result.signature_verified ? 'Decoded · signature verified' : 'Decoded · signature unverified'}</p>
        <dl>{result.subject && <><dt>Subject</dt><dd>{result.subject}</dd></>}
          {result.issuer && <><dt>Issuer</dt><dd>{result.issuer}</dd></>}
          {result.expires_at && <><dt>Expires</dt><dd>{formatDateTime(result.expires_at)}</dd></>}</dl>
      </div>}
    </form>
  );
}

function UserLookupTool() {
  const [userId, setUserId] = useState('');
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleLookup = async () => {
    const parsedUserId = parsePositiveUserId(userId);
    if (parsedUserId === null) { setError('Enter a valid positive user ID'); return; }
    setLoading(true);
    setError('');
    setResult(null);
    try {
      const user = await api.getUser(String(parsedUserId));
      setResult(user as unknown as Record<string, unknown>);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'User not found');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex gap-2">
        <div className="flex-1">
          <Label htmlFor="debug-user-id">User ID</Label>
          <Input id="debug-user-id" placeholder="e.g., 42" value={userId}
            onChange={(e) => setUserId(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleLookup()} />
        </div>
        <Button onClick={handleLookup} disabled={loading} className="self-end" loading={loading}>
          Lookup
        </Button>
      </div>
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
      {result && (
        <pre className="bg-muted p-3 rounded text-xs overflow-auto max-h-64">
          {JSON.stringify(result, null, 2)}
        </pre>
      )}
    </div>
  );
}

type RateLimitSimResult = {
  would_allow?: boolean;
  limit_source?: string;
  effective_limit_per_min?: number | null;
  effective_burst?: number | null;
};

function RateLimitSimTool() {
  const [userId, setUserId] = useState('');
  const [endpoint, setEndpoint] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Record<string, unknown> | null>(null);

  const handleSimulate = async () => {
    const uid = parsePositiveUserId(userId);
    if (uid === null) { setError('Enter a valid positive user ID'); return; }
    if (!endpoint.trim()) { setError('Enter an endpoint path'); return; }
    setLoading(true); setError(''); setResult(null);
    try {
      const res = await api.debugSimulateRateLimit({ user_id: uid, endpoint: endpoint.trim() });
      setResult(res as unknown as Record<string, unknown>);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Simulation failed');
    } finally {
      setLoading(false);
    }
  };
  const typedResult = result as RateLimitSimResult | null;

  return (
    <div className="space-y-3">
      <div className="flex gap-3 items-end">
        <div className="flex-1">
          <Label htmlFor="rl-user-id">User ID</Label>
          <Input id="rl-user-id" placeholder="e.g., 42" value={userId}
            onChange={(e) => setUserId(e.target.value)} />
        </div>
        <div className="flex-[2]">
          <Label htmlFor="rl-endpoint">Endpoint</Label>
          <Input id="rl-endpoint" placeholder="e.g., /api/v1/chat/completions" value={endpoint}
            onChange={(e) => setEndpoint(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSimulate()} />
        </div>
        <Button onClick={handleSimulate} disabled={loading} className="self-end" loading={loading}>
          Simulate
        </Button>
      </div>
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
      {typedResult && (
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <Badge variant={typedResult.would_allow ? 'default' : 'destructive'}>
              {typedResult.would_allow ? 'Allowed' : 'Blocked'}
            </Badge>
            <span className="text-sm text-muted-foreground">
              Source: {typedResult.limit_source || 'none'}
            </span>
            {typedResult.effective_limit_per_min != null && (
              <span className="text-sm">
                {typedResult.effective_limit_per_min}/min
                {typedResult.effective_burst != null && (
                  <> (burst: {typedResult.effective_burst})</>
                )}
              </span>
            )}
          </div>
          <pre className="bg-muted p-3 rounded text-xs overflow-auto max-h-48">
            {JSON.stringify(result, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}
