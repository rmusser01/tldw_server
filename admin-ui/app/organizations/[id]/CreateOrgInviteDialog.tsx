'use client';

import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Mail } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select } from '@/components/ui/select';
import { api } from '@/lib/api-client';
import type { OrganizationInviteCreate, Team } from '@/types';

type Props = { orgId: string; orgName: string; teams: Team[] };

export function CreateOrgInviteDialog(props: Props) {
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild><Button variant="outline" size="sm"><Mail className="mr-2 h-4 w-4" />Invite</Button></DialogTrigger>
      {open && <InviteForm {...props} close={() => setOpen(false)} />}
    </Dialog>
  );
}

function InviteForm({ orgId, orgName, teams, close }: Props & { close: () => void }) {
  const [role, setRole] = useState<OrganizationInviteCreate['role_to_grant']>('member');
  const [team, setTeam] = useState('');
  const [domain, setDomain] = useState('');
  const [uses, setUses] = useState('1');
  const [days, setDays] = useState('7');
  const [code, setCode] = useState('');
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const pending = useRef(false);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  async function create(event: FormEvent) {
    event.preventDefault();
    if (pending.current || code) return;
    pending.current = true;
    setSaving(true);
    setError('');
    try {
      const result = await api.createOrgInvite(orgId, {
        role_to_grant: role, allowed_email_domain: domain.trim() || null,
        team_id: team ? Number(team) : null, max_uses: Number(uses), expiry_days: Number(days),
      });
      if (result.org_id !== Number(orgId) || !result.code) throw new Error('The server did not return an invite code for this organization.');
      if (mounted.current) setCode(result.code);
    } catch (cause) {
      if (mounted.current) setError(cause instanceof Error ? cause.message : 'Failed to create invite code.');
    } finally {
      pending.current = false;
      if (mounted.current) setSaving(false);
    }
  }

  return (
    <DialogContent>
      <DialogHeader><DialogTitle>Invite to {orgName}</DialogTitle>
        <DialogDescription>Create a code to share with the recipient.</DialogDescription></DialogHeader>
      {code ? <div className="space-y-3">
        <Label htmlFor="org-invite-code">Invite code</Label><Input id="org-invite-code" readOnly value={code} />
        <Button onClick={close}>Close</Button>
      </div> : <form onSubmit={create} className="space-y-3">
        <div><Label htmlFor="org-invite-role">Invitation role</Label>
          <Select id="org-invite-role" value={role} onChange={(event) => setRole(event.target.value as typeof role)}>
            <option value="member">Member</option><option value="lead">Lead</option><option value="admin">Admin</option>
          </Select></div>
        <div><Label htmlFor="org-invite-team">Team</Label>
          <Select id="org-invite-team" value={team} onChange={(event) => setTeam(event.target.value)}>
            <option value="">Organization-wide</option>
            {teams.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}
          </Select></div>
        <div><Label htmlFor="org-invite-domain">Allowed email domain</Label>
          <Input id="org-invite-domain" value={domain} placeholder="Any domain" pattern="@?[A-Za-z0-9.\-]+" onChange={(event) => setDomain(event.target.value)} /></div>
        <div className="grid grid-cols-2 gap-3">
          <div><Label htmlFor="org-invite-uses">Maximum uses</Label><Input id="org-invite-uses" required type="number" min={1} max={1000}
            value={uses} onChange={(event) => setUses(event.target.value)} /></div>
          <div><Label htmlFor="org-invite-days">Valid for days</Label><Input id="org-invite-days" required type="number" min={1} max={365}
            value={days} onChange={(event) => setDays(event.target.value)} /></div>
        </div>
        {error && <p role="alert">{error}</p>}
        <DialogFooter><Button type="button" variant="outline" onClick={close}>Cancel</Button>
          <Button type="submit" disabled={saving}>Create invite code</Button></DialogFooter>
      </form>}
    </DialogContent>
  );
}
