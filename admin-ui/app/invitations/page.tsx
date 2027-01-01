'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Mail, RefreshCw, Trash2, RotateCw } from 'lucide-react';
import { PermissionGuard } from '@/components/PermissionGuard';
import { ResponsiveLayout } from '@/components/ResponsiveLayout';
import { AccessibleIconButton } from '@/components/ui/accessible-icon-button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Select } from '@/components/ui/select';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { EmptyState } from '@/components/ui/empty-state';
import { Pagination } from '@/components/ui/pagination';
import { CardSkeleton } from '@/components/ui/skeleton';
import { useConfirm } from '@/components/ui/confirm-dialog';
import { useResourceState } from '@/lib/use-resource-state';
import { api } from '@/lib/api-client';
import type { Organization, OrganizationInvite } from '@/types';

const loadDirectory = () => api.getOrganizations();
const pageSize = 50;

function inviteStatus(invite: OrganizationInvite) {
  if (!invite.is_active) return 'Revoked';
  if (invite.expires_at && Date.parse(invite.expires_at) <= Date.now()) return 'Expired';
  if (invite.uses_count >= invite.max_uses) return 'Exhausted';
  return 'Active';
}

function InvitationRows({ org, page, onPageChange }: { org: Organization; page: number; onPageChange: (page: number) => void }) {
  const orgId = String(org.id);
  const load = useCallback(async () => {
    const result = await api.getOrgInvites(orgId, {
      include_expired: 'true', include_inactive: 'true', limit: String(pageSize), offset: String((page - 1) * pageSize),
    });
    if (!Array.isArray(result.items) || !Number.isSafeInteger(result.total) || result.total < 0
      || result.items.some((item) => item.org_id !== org.id)) {
      throw new Error('Invalid invitation list for the selected organization.');
    }
    return result;
  }, [org.id, orgId, page]);
  const { value, loading, error, reload } = useResourceState({ load, initialValue: { items: [], total: 0 } });
  const [writeError, setWriteError] = useState('');
  const [issuedCode, setIssuedCode] = useState('');
  const [busy, setBusy] = useState(false);
  const pending = useRef(false);
  const mounted = useRef(true);
  const confirm = useConfirm();
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  async function change(invite: OrganizationInvite, reissue: boolean) {
    if (pending.current || org.id !== invite.org_id || (!reissue && inviteStatus(invite) !== 'Active')) return;
    pending.current = true;
    setBusy(true);
    setWriteError('');
    const duration = invite.created_at && invite.expires_at
      ? Math.round((Date.parse(invite.expires_at) - Date.parse(invite.created_at)) / 86_400_000) : NaN;
    const days = Number.isFinite(duration) ? Math.min(365, Math.max(1, duration)) : 7;
    try {
      const approved = await confirm(reissue ? {
        title: 'Issue another invite code',
        message: `Create a new code for ${org.name} (${org.id}), ${invite.team_id ? 'team ' + invite.team_id : 'organization-wide'}, role ${invite.role_to_grant}, up to ${invite.max_uses} uses, valid for ${days} days from now. Email domain: ${invite.allowed_email_domain || 'any'}. The existing code keeps its current status.`,
        confirmText: 'Issue code',
      } : {
        title: 'Revoke Invite', message: `Revoke invitation ${invite.id} for ${org.name} (${org.id})?`, confirmText: 'Revoke', variant: 'danger',
      });
      if (!approved || !mounted.current) return;
      if (reissue) {
        const result = await api.createOrgInvite(orgId, {
          role_to_grant: invite.role_to_grant, team_id: invite.team_id, max_uses: invite.max_uses,
          expiry_days: days, description: invite.description, allowed_email_domain: invite.allowed_email_domain,
        });
        if (mounted.current) setIssuedCode(result.code);
      } else {
        await api.revokeOrgInvite(orgId, String(invite.id));
      }
      if (mounted.current) await reload();
    } catch (cause) {
      if (mounted.current) setWriteError(cause instanceof Error ? cause.message : 'Invitation update failed.');
    } finally {
      pending.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Invitations for {org.name}</CardTitle>
        {!loading && !error && <CardDescription>{value.total} {value.total === 1 ? 'invitation' : 'invitations'}</CardDescription>}
      </CardHeader>
      <CardContent>
        {issuedCode && <div className="mb-4"><label>New invite code <input readOnly value={issuedCode} /></label>
          <Button variant="ghost" onClick={() => setIssuedCode('')}>Dismiss code</Button></div>}
        {writeError && <p role="alert">{writeError}</p>}
        {error ? <div role="alert">{error} <Button onClick={reload}>Retry invitations</Button></div>
          : loading ? <CardSkeleton /> : value.total === 0 ? (
            <EmptyState icon={Mail} title="No Invitations" description={`No invitations for ${org.name}.`} />
          ) : (
            <>
              <Table>
                <TableHeader><TableRow>
                  <TableHead>Code</TableHead><TableHead>Role</TableHead><TableHead>Status</TableHead>
                  <TableHead>Uses</TableHead><TableHead>Expires</TableHead><TableHead>Created</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow></TableHeader>
                <TableBody>{value.items.map((invite) => {
                  const status = inviteStatus(invite);
                  return (
                    <TableRow key={invite.id}>
                      <TableCell><details><summary>Invite {invite.id}</summary><code>{invite.code}</code></details></TableCell>
                      <TableCell>{invite.role_to_grant}</TableCell>
                      <TableCell><Badge variant={status === 'Active' ? 'default' : 'secondary'}>{status}</Badge></TableCell>
                      <TableCell>{invite.uses_count} / {invite.max_uses}</TableCell>
                      <TableCell>{invite.expires_at ? new Date(invite.expires_at).toLocaleDateString() : 'No expiry'}</TableCell>
                      <TableCell>{invite.created_at ? new Date(invite.created_at).toLocaleDateString() : 'Unknown'}</TableCell>
                      <TableCell><div className="flex justify-end gap-1">
                        <AccessibleIconButton icon={RotateCw} label="Reissue invite" variant="ghost" size="sm"
                          disabled={busy} onClick={() => void change(invite, true)} />
                        {status === 'Active' && <AccessibleIconButton icon={Trash2} label="Revoke invite" variant="ghost" size="sm"
                          disabled={busy} onClick={() => void change(invite, false)} />}
                      </div></TableCell>
                    </TableRow>
                  );
                })}</TableBody>
              </Table>
              <Pagination currentPage={page} totalPages={Math.ceil(value.total / pageSize)} totalItems={value.total}
                pageSize={pageSize} onPageChange={onPageChange} />
            </>
          )}
      </CardContent>
    </Card>
  );
}

function OrganizationInvitations({ org }: { org: Organization }) {
  const [page, setPage] = useState(1);
  return <InvitationRows key={page} org={org} page={page} onPageChange={setPage} />;
}

export default function InvitationsPage() {
  return <PermissionGuard variant="route" requireAuth role="admin"><InvitationsContent /></PermissionGuard>;
}

function InvitationsContent() {
  const [requestedOrgId, setRequestedOrgId] = useState('');
  const [version, setVersion] = useState(0);
  const { value: organizations, loading, error, reload } = useResourceState<Organization[]>({
    load: loadDirectory, initialValue: [], defaultError: 'Failed to load organizations',
  });
  const selectedOrg = organizations.find((org) => String(org.id) === requestedOrgId) ?? organizations[0];
  return (
      <ResponsiveLayout>
        <div className="p-4 lg:p-8 space-y-6">
          <div className="flex items-center justify-between">
            <div><h1 className="text-3xl font-bold flex items-center gap-2"><Mail className="h-7 w-7" />Organization Invitations</h1>
              <p className="text-muted-foreground">Manage invite codes across organizations</p></div>
            <AccessibleIconButton icon={RefreshCw} label="Refresh" variant="outline"
              onClick={() => selectedOrg ? setVersion((current) => current + 1) : void reload()} />
          </div>
          {loading ? <CardSkeleton /> : error ? <div role="alert">{error} <Button onClick={reload}>Retry organizations</Button></div>
            : !selectedOrg ? <EmptyState icon={Mail} title="No organizations available" description="Invitations require an organization." />
            : <>
              <Card><CardHeader><CardTitle>Select Organization</CardTitle></CardHeader><CardContent>
                <Select value={String(selectedOrg.id)} aria-label="Organization" onChange={(event) => setRequestedOrgId(event.target.value)}
                  className="max-w-md">
                  {organizations.map((org) => <option key={org.id} value={String(org.id)}>{org.name} ({org.slug})</option>)}
                </Select>
              </CardContent></Card>
              <OrganizationInvitations key={`${selectedOrg.id}-${version}`} org={selectedOrg} />
            </>}
        </div>
      </ResponsiveLayout>
  );
}
