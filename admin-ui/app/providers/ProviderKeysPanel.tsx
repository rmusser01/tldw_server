'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { UserPicker } from '@/components/users/UserPicker';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select } from '@/components/ui/select';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { useConfirm } from '@/components/ui/confirm-dialog';
import { usePrivilegedActionDialog } from '@/components/ui/privileged-action-dialog';
import { api } from '@/lib/api-client';
import { isSingleUserMode } from '@/lib/auth';
import { formatDateTime } from '@/lib/format';
import type { Organization, ProviderSecret, User } from '@/types';

type Kind = 'user' | 'org';

export function ProviderKeysPanel({ kind }: { kind: Kind }) {
  const [user, setUser] = useState<User | null>(null);
  const [organizations, setOrganizations] = useState<Organization[]>([]);
  const [orgId, setOrgId] = useState('');
  const [directoryError, setDirectoryError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (kind !== 'org') return;
    let current = true;
    api.getOrganizations().then(rows => {
      if (current) { setDirectoryError(false); setOrganizations(rows); }
    })
      .catch(() => { if (current) { setOrganizations([]); setOrgId(''); setDirectoryError(true); } });
    return () => { current = false; };
  }, [kind, attempt]);
  const subject = kind === 'user' ? user : organizations.find(org => String(org.id) === orgId);
  const name = kind === 'user' ? user?.username : organizations.find(org => String(org.id) === orgId)?.name;

  return <Card>
    <CardHeader><CardTitle>{kind === 'user' ? 'Personal provider keys' : 'Organization provider keys'}</CardTitle></CardHeader>
    <CardContent className="space-y-4">
      {kind === 'user'
        ? <UserPicker value={user} onSelect={setUser} onClear={() => setUser(null)} />
        : directoryError
          ? <div role="alert">Organization directory unavailable. <Button variant="outline" onClick={() => setAttempt(n => n + 1)}>Retry</Button></div>
          : <div><Label htmlFor="provider-org">Organization</Label>
            <Select id="provider-org" value={orgId} onChange={event => setOrgId(event.target.value)}>
              <option value="">Select an organization</option>
              {organizations.map(org => <option key={org.id} value={org.id}>{org.name}</option>)}
            </Select>
          </div>}
      {subject && <SubjectProviderKeys key={`${kind}:${subject.id}`} kind={kind} id={subject.id} name={name || String(subject.id)} />}
    </CardContent>
  </Card>;
}

function SubjectProviderKeys({ kind, id, name }: { kind: Kind; id: number; name: string }) {
  const confirm = useConfirm();
  const privileged = usePrivilegedActionDialog();
  const mounted = useRef(false);
  const locked = useRef(false);
  const [rows, setRows] = useState<ProviderSecret[]>();
  const [readFailed, setReadFailed] = useState(false);
  const [issue, setIssue] = useState('');
  const [adding, setAdding] = useState(false);
  const [provider, setProvider] = useState('');
  const [credential, setCredential] = useState('');
  const [busy, setBusy] = useState(false);
  const load = useCallback(async () => {
    setRows(undefined);
    setReadFailed(false);
    try {
      const result = kind === 'org' ? await api.getPlatformOrgByokKeys(id) : await api.getUserByokKeys(String(id));
      if (mounted.current) setRows(result);
    } catch {
      if (mounted.current) setReadFailed(true);
    }
  }, [kind, id]);
  useEffect(() => {
    mounted.current = true;
    void load();
    return () => { mounted.current = false; };
  }, [load]);
  const subject = `${name} (#${id})`;

  async function add() {
    if (kind !== 'org' || !rows || !provider.trim() || !credential.trim() || locked.current) return;
    locked.current = true;
    setBusy(true);
    setIssue('');
    try {
      await api.createSharedProviderKey({ scope_type: 'org', scope_id: id, provider: provider.trim().toLowerCase(), api_key: credential.trim() });
      if (!mounted.current) return;
      setCredential(''); setProvider(''); setAdding(false);
      await load();
    } catch {
      if (mounted.current) setIssue(`Could not save the provider key for ${subject}.`);
    } finally {
      locked.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  async function revoke(providerName: string) {
    if (!rows || locked.current) return;
    locked.current = true;
    setBusy(true);
    setIssue('');
    const options = { title: 'Revoke provider key', message: `Revoke ${providerName} for ${subject}?`, confirmText: 'Revoke' };
    try {
      if (kind === 'org') {
        const requirePassword = !isSingleUserMode();
        const approved = await privileged({ ...options, requirePassword });
        if (!approved || !mounted.current) return;
        await api.deleteSharedProviderKey('org', id, providerName, {
          reason: approved.reason, ...(requirePassword ? { admin_password: approved.adminPassword } : {}),
        });
      } else {
        if (!await confirm({ ...options, variant: 'danger' }) || !mounted.current) return;
        await api.deleteUserByokKey(String(id), providerName);
      }
      if (mounted.current) await load();
    } catch {
      if (mounted.current) setIssue(`Could not revoke ${providerName} for ${subject}.`);
    } finally {
      locked.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  if (readFailed) return <div role="alert">Provider keys unavailable for {subject}. <Button variant="outline" onClick={load}>Retry</Button></div>;
  if (!rows) return <p>Loading provider keys for {subject}…</p>;
  return <div className="space-y-3">
    <p>Keys for {subject}</p>
    {issue && <p role="alert">{issue}</p>}
    {kind === 'org' && (adding
      ? <form className="space-y-2" onSubmit={event => { event.preventDefault(); void add(); }}>
        <Label htmlFor="shared-provider-name">Provider name</Label>
        <Input id="shared-provider-name" list="shared-providers" value={provider} onChange={event => setProvider(event.target.value)} required />
        <datalist id="shared-providers">{['openai','anthropic','google','cohere','groq','mistral','deepseek','openrouter'].map(value => <option key={value} value={value} />)}</datalist>
        <Label htmlFor="shared-provider-key">Provider API key</Label>
        <Input id="shared-provider-key" type="password" autoComplete="off" value={credential} onChange={event => setCredential(event.target.value)} required />
        <Button type="submit" disabled={busy || !provider.trim() || !credential.trim()}>Save key</Button>
        <Button type="button" variant="outline" disabled={busy} onClick={() => { setCredential(''); setProvider(''); setAdding(false); }}>Cancel</Button>
      </form>
      : <Button onClick={() => setAdding(true)} disabled={busy}>Add key</Button>)}
    {rows.length === 0 ? <p>{kind === 'org' ? 'No shared provider keys.' : 'No personal provider keys.'}</p> :
      <Table><TableHeader><TableRow><TableHead>Provider</TableHead><TableHead>Key hint</TableHead><TableHead>Last used</TableHead><TableHead>Actions</TableHead></TableRow></TableHeader>
        <TableBody>{rows.map(row => <TableRow key={row.provider}><TableCell>{row.provider}</TableCell><TableCell>{row.key_hint || '—'}</TableCell>
          <TableCell>{formatDateTime(row.last_used_at, { fallback: '—' })}</TableCell><TableCell>
            <Button variant="outline" size="sm" disabled={busy} aria-label={`Revoke ${row.provider}`} onClick={() => revoke(row.provider)}>Revoke</Button>
          </TableCell></TableRow>)}</TableBody>
      </Table>}
  </div>;
}
