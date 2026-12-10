'use client';

import { useEffect, useRef, useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Select } from '@/components/ui/select';
import { useOrgContext } from '@/components/OrgContextSwitcher';
import { buildProxyUrl, requestJson } from '@/lib/http';
import { Download } from 'lucide-react';
import { Field } from '@/components/data-ops/Field';

const EXPORT_FORMATS = [
  { value: 'csv', label: 'CSV' },
  { value: 'json', label: 'JSON' },
];

function exportQuery(filters: Record<string, string>) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value.trim()) query.set(key, value.trim());
  }
  return query.toString();
}

type ExportSliceProps = {
  endpoint: string;
  query: string;
  format: string;
  scopeLoading: boolean;
  previewLabel: string;
  downloadLabel: string;
};

function ExportSlice({ endpoint, query, format, scopeLoading, previewLabel, downloadLabel }: ExportSliceProps) {
  const [total, setTotal] = useState<number | null>(null);
  const [offset, setOffset] = useState(0);
  const [limit, setLimit] = useState(1000);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);

  function path(fileFormat: string, size: number, start: number) {
    const params = new URLSearchParams(query);
    params.set('format', fileFormat);
    params.set('limit', String(size));
    params.set('offset', String(start));
    return `${endpoint}?${params}`;
  }

  async function preview() {
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setLoading(true);
    setError('');
    setTotal(null);
    setOffset(0);
    try {
      const response = await requestJson<{ total: number }>(path('json', 1, 0), { signal: controller.signal });
      if (!Number.isSafeInteger(response.total) || response.total < 0) throw new Error('Invalid export count');
      if (!controller.signal.aborted) setTotal(response.total);
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : 'Export preview failed');
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  const selected = total === null ? 0 : Math.min(limit, total - offset);
  const remaining = total === null ? 0 : total - offset - selected;
  return (
    <div className="space-y-2">
      <Button onClick={preview} disabled={loading || scopeLoading} loading={loading} loadingText="Counting rows…">{previewLabel}</Button>
      {loading && <Button variant="outline" onClick={() => { active.current?.abort(); setLoading(false); }}>Cancel preview</Button>}
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      {total === 0 && <p role="status">No matching rows.</p>}
      {total !== null && total > 0 && (
        <>
          <label className="block text-sm">Rows per file
            <Select value={limit} onChange={event => { setLimit(Number(event.target.value)); setOffset(0); }}>
              {[100, 500, 1000].map(size => <option key={size} value={size}>{size.toLocaleString('en-US')}</option>)}
            </Select>
          </label>
          <p role="status" className="text-sm">
            Rows {(offset + 1).toLocaleString('en-US')}–{(offset + selected).toLocaleString('en-US')} of {total.toLocaleString('en-US')} at preview.
            {' '}{selected.toLocaleString('en-US')} selected, {remaining.toLocaleString('en-US')} remaining after this slice.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <Button variant="outline" disabled={offset === 0} onClick={() => setOffset(offset - limit)}>Previous slice</Button>
            <Button variant="outline" disabled={remaining === 0} onClick={() => setOffset(offset + limit)}>Next slice</Button>
            <a className="text-primary underline underline-offset-4" href={buildProxyUrl(path(format, selected, offset))}
              target="_blank" rel="noopener">
              {downloadLabel}
            </a>
          </div>
        </>
      )}
    </div>
  );
}

type ExportsSectionProps = {
  refreshSignal: number;
};

export function ExportsSection({ refreshSignal }: ExportsSectionProps) {
  return <ExportForms key={refreshSignal} />;
}

function ExportForms() {
  const { selectedOrg, organizations, isOrgScoped, loading } = useOrgContext();
  const scopeLoading = loading || (isOrgScoped && organizations.length > 0 && !selectedOrg);

  const [auditStart, setAuditStart] = useState('');
  const [auditEnd, setAuditEnd] = useState('');
  const [auditAction, setAuditAction] = useState('');
  const [auditUserId, setAuditUserId] = useState('');
  const [auditResource, setAuditResource] = useState('');
  const [auditFormat, setAuditFormat] = useState('csv');

  const [userSearch, setUserSearch] = useState('');
  const [userRole, setUserRole] = useState('');
  const [userStatus, setUserStatus] = useState('');
  const [userFormat, setUserFormat] = useState('csv');

  const orgId = selectedOrg ? String(selectedOrg.id) : '';
  const auditQuery = exportQuery({ start: auditStart, end: auditEnd, action: auditAction, user_id: auditUserId, resource: auditResource, org_id: orgId });
  const userQuery = exportQuery({ search: userSearch, role: userRole, is_active: userStatus, org_id: orgId });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Download className="h-5 w-5" />
          Exports
        </CardTitle>
        <CardDescription>Server-side exports for audit logs and users.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-3 rounded-lg border p-4">
            <div>
              <h4 className="font-semibold">Audit Log Export</h4>
              <p className="text-sm text-muted-foreground">Filter and download audit events.</p>
            </div>
            <div className="grid gap-2 md:grid-cols-2">
              <Field id="audit-start" label="Start (YYYY-MM-DD)">
                <Input
                  id="audit-start"
                  type="date"
                  value={auditStart}
                  onChange={(e) => setAuditStart(e.target.value)}
                />
              </Field>
              <Field id="audit-end" label="End (YYYY-MM-DD)">
                <Input
                  id="audit-end"
                  type="date"
                  value={auditEnd}
                  onChange={(e) => setAuditEnd(e.target.value)}
                />
              </Field>
              <Field id="audit-action" label="Action">
                <Input id="audit-action" value={auditAction} onChange={(e) => setAuditAction(e.target.value)} />
              </Field>
              <Field id="audit-user" label="User ID">
                <Input id="audit-user" value={auditUserId} onChange={(e) => setAuditUserId(e.target.value)} />
              </Field>
              <Field id="audit-resource" label="Resource">
                <Input id="audit-resource" value={auditResource} onChange={(e) => setAuditResource(e.target.value)} />
              </Field>
              <Field id="audit-format" label="Format">
                <Select
                  id="audit-format"
                  value={auditFormat}
                  onChange={(event) => setAuditFormat(event.target.value)}
                >
                  {EXPORT_FORMATS.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </Select>
              </Field>
            </div>
            <ExportSlice key={`${auditQuery}:${auditFormat}`} endpoint="/admin/audit-log/export"
              query={auditQuery} scopeLoading={scopeLoading} format={auditFormat} previewLabel="Preview audit log export" downloadLabel="Download audit logs" />
          </div>

          <div className="space-y-3 rounded-lg border p-4">
            <div>
              <h4 className="font-semibold">User Export</h4>
              <p className="text-sm text-muted-foreground">Download user list snapshots.</p>
            </div>
            <div className="grid gap-2 md:grid-cols-2">
              <Field id="users-search" label="Search">
                <Input id="users-search" value={userSearch} onChange={(e) => setUserSearch(e.target.value)} />
              </Field>
              <Field id="users-role" label="Role">
                <Input id="users-role" value={userRole} onChange={(e) => setUserRole(e.target.value)} />
              </Field>
              <Field id="users-active" label="Active">
                <Select
                  id="users-active"
                  value={userStatus}
                  onChange={(event) => setUserStatus(event.target.value)}
                >
                  <option value="">All</option>
                  <option value="true">Active</option>
                  <option value="false">Inactive</option>
                </Select>
              </Field>
              <Field id="users-format" label="Format">
                <Select
                  id="users-format"
                  value={userFormat}
                  onChange={(event) => setUserFormat(event.target.value)}
                >
                  {EXPORT_FORMATS.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </Select>
              </Field>
            </div>
            <ExportSlice key={`${userQuery}:${userFormat}`} endpoint="/admin/users/export"
              query={userQuery} scopeLoading={scopeLoading} format={userFormat} previewLabel="Preview user export" downloadLabel="Download users" />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
