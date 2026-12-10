'use client';

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Link from 'next/link';
import { PermissionGuard } from '@/components/PermissionGuard';
import { ResponsiveLayout } from '@/components/ResponsiveLayout';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { EmptyState } from '@/components/ui/empty-state';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Pagination } from '@/components/ui/pagination';
import { Select } from '@/components/ui/select';
import { CardSkeleton, TableSkeleton } from '@/components/ui/skeleton';
import { useOrgContext } from '@/components/OrgContextSwitcher';
import { useConfirm } from '@/components/ui/confirm-dialog';
import { useToast } from '@/components/ui/toast';
import { UnifiedApiKeysTable } from '@/components/api-keys/UnifiedApiKeysTable';
import {
  inventoryRows,
  type ApiKeyInventoryPage,
  type ApiKeyUsageLike,
  type HygieneFilter,
  type UnifiedApiKeyStatus,
} from '@/lib/api-keys-hub';
import { api } from '@/lib/api-client';
import { useUrlPagination, useUrlState } from '@/lib/use-url-state';
import type { User } from '@/types';
import { UserPicker } from '@/components/users/UserPicker';
import { AlertTriangle, Copy, FileText, Key, Plus, RotateCw, Search, ShieldOff } from 'lucide-react';
import { ExportMenu } from '@/components/ui/export-menu';
import { exportUnifiedApiKeys, ExportFormat } from '@/lib/export';

function ApiKeysPageContent() {
  const { selectedOrg } = useOrgContext();
  return <PermissionGuard variant="route" requireAuth role="admin"><ScopedKeyInventory key={selectedOrg?.id ?? 'all'} orgId={selectedOrg?.id} /></PermissionGuard>;
}

function ScopedKeyInventory({ orgId }: { orgId?: number }) {
  const confirm = useConfirm();
  const { success: toastSuccess, error: toastError } = useToast();

  const [directory, setDirectory] = useState<ApiKeyInventoryPage>();
  const [usage, setUsage] = useState<Record<string, ApiKeyUsageLike>>();
  const [filterOwner, setFilterOwner] = useState<User | null>(null);
  const request = useRef(0);
  const mounted = useRef(false);
  const actionLock = useRef(false);
  const [replacements, setReplacements] = useState<{ owner: string; value: string }[]>([]);
  const [mutationIssues, setMutationIssues] = useState<string[]>([]);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [usageAvailable, setUsageAvailable] = useState<boolean>();
  const [selectedRowIds, setSelectedRowIds] = useState<Set<string>>(new Set());
  const [bulkAction, setBulkAction] = useState<'rotate' | 'revoke' | null>(null);

  // Create Key dialog state
  const [createDialogOpen, setCreateDialogOpen] = useState(false);
  const [createOwner, setCreateOwner] = useState<User | null>(null);
  const createUserId = createOwner ? String(createOwner.id) : '';
  const [createKeyName, setCreateKeyName] = useState('');
  const [createKeyScope, setCreateKeyScope] = useState('read');
  const [createKeyExpiresDays, setCreateKeyExpiresDays] = useState('90');
  const createPending = useRef(false);
  const [creatingKey, setCreatingKey] = useState(false);
  const [issuedKey, setIssuedKey] = useState<{ owner: string; value: string } | null>(null);

  const [searchQuery, setSearchQuery] = useUrlState<string>('q', { defaultValue: '' });
  const [ownerFilter, setOwnerFilter] = useUrlState<string>('owner', { defaultValue: '' });
  const [statusFilter, setStatusFilter] = useUrlState<string>('status', { defaultValue: 'all' });
  const [createdBefore, setCreatedBefore] = useUrlState<string>('created_before', { defaultValue: '' });
  const [hygieneFilter, setHygieneFilter] = useState<HygieneFilter>('none');

  const {
    page: currentPage,
    pageSize,
    setPage: setCurrentPage,
    setPageSize,
    resetPagination,
  } = useUrlPagination();

  const normalizedStatusFilter = ['active', 'revoked', 'expired', 'suspended', 'rotated', 'unknown'].includes(statusFilter ?? '') ? statusFilter as UnifiedApiKeyStatus : 'all';
  const loadUnifiedApiKeys = useCallback(async () => {
    const version = ++request.current;
    setLoading(true);
    setError('');
    const query: Record<string, string> = { page: String(currentPage), limit: String(pageSize) };
    if (orgId) query.org_id = String(orgId);
    if (ownerFilter) query.owner_id = ownerFilter;
    if (searchQuery) query.q = searchQuery;
    if (normalizedStatusFilter !== 'all') query.status = normalizedStatusFilter;
    if (createdBefore) query.created_before = createdBefore;
    if (hygieneFilter !== 'none') query.hygiene = hygieneFilter;
    try {
      const result = await api.getApiKeyInventory(query);
      if (!Array.isArray(result?.items) || !Number.isInteger(result.total) || !result.summary) throw new Error('Incomplete key inventory');
      if (version !== request.current) return;
      setDirectory(result);
      const visible = new Set(result.items.map(row => `${row.owner_user_id}:${row.id}`));
      setSelectedRowIds(previous => new Set([...previous].filter(key => visible.has(key))));
    } catch (error) {
      if (version !== request.current) return;
      setDirectory(undefined);
      setSelectedRowIds(new Set());
      setError(error instanceof Error ? error.message : 'Failed to load key inventory');
    } finally {
      if (version === request.current) setLoading(false);
    }
  }, [orgId, ownerFilter, searchQuery, currentPage, pageSize, normalizedStatusFilter, createdBefore, hygieneFilter]);
  useEffect(() => {
    void loadUnifiedApiKeys();
    return () => { request.current += 1; };
  }, [loadUnifiedApiKeys]);
  useEffect(() => {
    let current = true;
    api.getTopApiKeyUsage(100).then(result => {
      if (!Array.isArray(result?.items)) throw new Error('Incomplete usage ranking');
      if (current) {
        setUsage(Object.fromEntries(result.items.map(item => [String(item.key_id), item])));
        setUsageAvailable(true);
      }
    }).catch(() => { if (current) setUsageAvailable(false); });
    return () => { current = false; };
  }, []);

  const rows = useMemo(() => inventoryRows(directory?.items ?? [], usage), [directory, usage]);
  const summary = directory?.summary;
  const hygieneScore = summary ? (summary.active ? Math.max(0, Math.round(100 * (1 -
    (summary.needs_rotation + summary.expiring_soon + summary.inactive) / summary.active))) : 100) : null;
  const keysExpiringIn7Days = summary?.expiring_week ?? 0;

  const rowById = useMemo(() => {
    return new Map(rows.map((row) => [`${row.ownerUserId}:${row.keyId}`, row]));
  }, [rows]);

  const totalItems = directory?.total ?? 0;
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));

  const updateFilter = (setter: (value: string | undefined) => void, value: string) => {
    setter(value || undefined);
    resetPagination();
  };

  const clearFilters = () => {
    setSearchQuery(undefined);
    setOwnerFilter(undefined);
    setFilterOwner(null);
    setStatusFilter(undefined);
    setCreatedBefore(undefined);
    setHygieneFilter('none');
    resetPagination();
  };

  const toggleHygieneFilter = (filter: HygieneFilter) => {
    setHygieneFilter((prev) => (prev === filter ? 'none' : filter));
    resetPagination();
  };

  const hasActiveFilters = Boolean(searchQuery || ownerFilter || statusFilter !== 'all' || createdBefore || hygieneFilter !== 'none');
  const selectedRows = [...selectedRowIds]
    .map((rowId) => rowById.get(rowId))
    .filter((row): row is NonNullable<typeof row> => Boolean(row));

  const handleToggleRowSelection = (rowId: string, checked: boolean) => {
    setSelectedRowIds((previous) => {
      const next = new Set(previous);
      if (checked) {
        next.add(rowId);
      } else {
        next.delete(rowId);
      }
      return next;
    });
  };

  const handleToggleAllSelection = (rowIds: string[], checked: boolean) => {
    setSelectedRowIds((previous) => {
      const next = new Set(previous);
      rowIds.forEach((rowId) => {
        if (checked) {
          next.add(rowId);
        } else {
          next.delete(rowId);
        }
      });
      return next;
    });
  };

  const clearSelection = () => {
    setSelectedRowIds(new Set());
  };

  const rotatable = selectedRows.filter(row => row.status === 'active');
  const revocable = selectedRows.filter(row => row.status === 'active' || row.status === 'suspended');

  async function mutateSelected(action: 'rotate' | 'revoke') {
    const targets = action === 'rotate' ? rotatable : revocable;
    if (loading || actionLock.current || !targets.length) return;
    actionLock.current = true;
    setBulkAction(action);
    const verb = action === 'rotate' ? 'Rotate' : 'Revoke';
    const ownerLabel = (row: typeof targets[number]) => `${row.ownerUsername} (#${row.ownerUserId}), key #${row.keyId}`;
    try {
      const approved = await confirm({
        title: `${verb} selected keys`,
        message: `${verb} ${targets.map(ownerLabel).join(', ')}? Existing keys will stop working immediately.`,
        confirmText: verb, variant: action === 'rotate' ? 'warning' : 'danger', icon: action === 'rotate' ? 'rotate' : 'warning',
      });
      if (!approved || !mounted.current) return;
      const results = await Promise.allSettled(targets.map(async row => {
        if (action === 'rotate') return (await api.rotateApiKey(String(row.ownerUserId), row.keyId)).key;
        await api.revokeApiKey(String(row.ownerUserId), row.keyId);
      }));
      if (!mounted.current) return;
      const failures = new Set<string>();
      const issues: string[] = [];
      const handoff: typeof replacements = [];
      results.forEach((result, index) => {
        const row = targets[index];
        const owner = ownerLabel(row);
        if (result.status === 'rejected') {
          failures.add(`${row.ownerUserId}:${row.keyId}`);
          issues.push(`${owner}: ${result.reason instanceof Error ? result.reason.message : 'Request failed'}`);
        } else if (action === 'rotate') {
          if (result.value) handoff.push({ owner, value: result.value });
          else issues.push(`${owner}: Rotated, but no replacement value was returned.`);
        }
      });
      setReplacements(previous => [...previous, ...handoff]);
      setMutationIssues(issues);
      setSelectedRowIds(failures);
      const succeeded = targets.length - failures.size;
      if (succeeded) toastSuccess(action === 'rotate' ? 'Bulk rotation complete' : 'Bulk revocation complete',
        `${succeeded} key(s) ${action === 'rotate' ? 'rotated' : 'revoked'} successfully.`);
      await loadUnifiedApiKeys();
    } finally {
      actionLock.current = false;
      if (mounted.current) setBulkAction(null);
    }
  }

  const handleOpenCreateDialog = () => {
    if (createPending.current || issuedKey) return;
    setCreateOwner(null);
    setCreateKeyName('');
    setCreateKeyScope('read');
    setCreateKeyExpiresDays('90');
    setCreateDialogOpen(true);
  };

  const handleCreateKey = async () => {
    if (createPending.current || issuedKey || !createOwner || !createKeyName.trim()) return;
    const owner = `${createOwner.username} (#${createUserId})`;
    createPending.current = true;
    try {
      setCreatingKey(true);
      const result = await api.createApiKey(createUserId, {
        name: createKeyName.trim(),
        scope: createKeyScope,
        expires_in_days: parseInt(createKeyExpiresDays) || 90,
      });
      if (!mounted.current) return;
      setIssuedKey({ owner, value: result.key || '' });
      if (result.key) toastSuccess('API key created', `Key created for ${owner}.`);
      void loadUnifiedApiKeys();
    } catch (err: unknown) {
      if (!mounted.current) return;
      const message = err instanceof Error && err.message ? err.message : 'Failed to create API key';
      toastError('Create key failed', message);
    } finally {
      createPending.current = false;
      if (mounted.current) setCreatingKey(false);
    }
  };

  const copyToClipboard = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      toastSuccess('Copied', 'API key copied to clipboard.');
    } catch {
      toastError('Copy failed', 'Could not copy to clipboard.');
    }
  };

  return (
      <ResponsiveLayout>
        <div className="p-4 lg:p-8">
          <div className="mb-8 flex items-center justify-between">
            <div>
              <h1 className="text-3xl font-bold">API Keys</h1>
              <p className="text-muted-foreground">Unified API key inventory across all users</p>
            </div>
            <div className="flex items-center gap-2">
              <Button onClick={handleOpenCreateDialog}>
                <Plus className="mr-2 h-4 w-4" />
                Create Key
              </Button>
              <ExportMenu label="Export current page"
                onExport={(format: ExportFormat) => exportUnifiedApiKeys(rows, format)}
                disabled={loading || rows.length === 0}
              />
            </div>
          </div>

          {keysExpiringIn7Days > 0 && (
            <Alert className="mb-6 border-yellow-300 bg-yellow-50">
              <AlertTriangle className="h-4 w-4 text-yellow-600" />
              <AlertDescription className="ml-2 flex items-center justify-between">
                <span className="text-yellow-800">
                  {keysExpiringIn7Days} key{keysExpiringIn7Days !== 1 ? 's' : ''} expire{keysExpiringIn7Days === 1 ? 's' : ''} within 7 days.
                </span>
                <Button
                  variant="link"
                  size="sm"
                  className="text-yellow-800 underline p-0 h-auto"
                  onClick={() => toggleHygieneFilter('expiring-soon')}
                >
                  View expiring keys
                </Button>
              </AlertDescription>
            </Alert>
          )}

          {mutationIssues.length > 0 && <Alert variant="destructive" className="mb-4"><AlertDescription>
            {mutationIssues.map(issue => <p key={issue}>{issue}</p>)}
          </AlertDescription></Alert>}
          {replacements.map(item => (
            <Alert className="mb-4" key={item.owner}><AlertDescription>
              <p>Replacement for {item.owner}. Save it before dismissing.</p>
              <code className="break-all">{item.value}</code>
              <Button variant="outline" size="sm" aria-label={`Copy replacement for ${item.owner}`} onClick={() => copyToClipboard(item.value)}>Copy</Button>
              <Button variant="outline" size="sm" aria-label={`Dismiss replacement for ${item.owner}`}
                onClick={() => setReplacements(previous => previous.filter(result => result !== item))}>Dismiss</Button>
            </AlertDescription></Alert>
          ))}
          {error && (
            <Alert variant="destructive" className="mb-6">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          <Card className="mb-6">
            <CardContent className="pt-6">
              <div className="flex items-start gap-4">
                <Key className="mt-1 h-8 w-8 text-primary" />
                <div>
                  <h3 className="font-semibold">Unified Key Management</h3>
                  <p className="mt-1 text-sm text-muted-foreground">
                    {usageAvailable === undefined ? 'Loading usage attribution…' : usageAvailable ? 'Token consumption and estimated cost are available for the top 100 ranked keys.' : 'Usage attribution unavailable.'}
                  </p>
                </div>
              </div>
            </CardContent>
          </Card>

          <div className="mb-6 grid gap-4 md:grid-cols-4">
            <Card
              className={`cursor-pointer transition-colors hover:border-primary ${hygieneFilter === 'needs-rotation' ? 'border-primary ring-1 ring-primary' : ''}`}
              onClick={() => toggleHygieneFilter('needs-rotation')}
            >
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Keys Needing Rotation</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-2xl font-bold">{summary?.needs_rotation ?? '—'}</p>
                <p className="text-xs text-muted-foreground">&gt;180 days old</p>
              </CardContent>
            </Card>
            <Card
              className={`cursor-pointer transition-colors hover:border-primary ${hygieneFilter === 'expiring-soon' ? 'border-primary ring-1 ring-primary' : ''}`}
              onClick={() => toggleHygieneFilter('expiring-soon')}
            >
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Expiring Soon</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-2xl font-bold">{summary?.expiring_soon ?? '—'}</p>
                <p className="text-xs text-muted-foreground">Within 30 days</p>
              </CardContent>
            </Card>
            <Card
              className={`cursor-pointer transition-colors hover:border-primary ${hygieneFilter === 'inactive' ? 'border-primary ring-1 ring-primary' : ''}`}
              onClick={() => toggleHygieneFilter('inactive')}
            >
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Inactive Keys</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-2xl font-bold">{summary?.inactive ?? '—'}</p>
                <p className="text-xs text-muted-foreground">No use in 30+ days</p>
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Hygiene Score</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-2xl font-bold">{hygieneScore == null ? '—' : hygieneScore + '%'}</p>
                <p className="text-xs text-muted-foreground">Higher is healthier</p>
              </CardContent>
            </Card>
          </div>

          <div className="mb-6 flex items-center gap-2 text-sm">
            <FileText className="h-4 w-4 text-muted-foreground" />
            <Link
              href="/audit?resource=api_key"
              className="text-primary hover:underline"
            >
              View key activity in audit log
            </Link>
          </div>

          <Card className="mb-6">
            <CardHeader>
              <CardTitle>Filters</CardTitle>
              <CardDescription>Search by key prefix or owner username, then narrow by owner, status, and age.</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid gap-3 md:grid-cols-5">
                <div className="relative md:col-span-2">
                  <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
                  <Input
                    placeholder="Search key prefix, key ID, or owner"
                    value={searchQuery || ''}
                    onChange={(event) => updateFilter(setSearchQuery, event.target.value)}
                    className="pl-10"
                  />
                </div>

                <UserPicker label="Filter by owner" orgId={orgId} value={filterOwner}
                  helperText={ownerFilter ? `Owner ID ${ownerFilter}` : undefined}
                  onSelect={owner => { setFilterOwner(owner); updateFilter(setOwnerFilter, String(owner.id)); }}
                  onClear={() => { setFilterOwner(null); updateFilter(setOwnerFilter, ''); }} />

                <Select
                  value={normalizedStatusFilter}
                  onChange={(event) => updateFilter(setStatusFilter, event.target.value)}
                >
                  <option value="all">All statuses</option>
                  <option value="active">Active</option>
                  <option value="revoked">Revoked</option>
                  <option value="expired">Expired</option>
                  <option value="suspended">Suspended</option>
                  <option value="rotated">Rotated</option>
                  <option value="unknown">Unknown</option>
                </Select>

                <div className="flex items-center gap-2">
                  <Input
                    type="date"
                    value={createdBefore || ''}
                    onChange={(event) => updateFilter(setCreatedBefore, event.target.value)}
                  />
                  <Button variant="outline" onClick={clearFilters} disabled={!hasActiveFilters}>
                    Clear
                  </Button>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle>All API Keys</CardTitle>
                  <CardDescription>
                    {totalItems} key{totalItems !== 1 ? 's' : ''} matched
                  </CardDescription>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Button variant="outline" onClick={clearSelection} disabled={selectedRowIds.size === 0}>
                    Clear Selection
                  </Button>
                  <Button
                    onClick={() => mutateSelected('rotate')}
                    disabled={loading || !rotatable.length || Boolean(bulkAction)}
                    loading={bulkAction === 'rotate'}
                    loadingText="Rotating..."
                  >
                    <RotateCw className="mr-2 h-4 w-4" />
                    Rotate Selected ({rotatable.length})
                  </Button>
                  <Button
                    variant="destructive"
                    onClick={() => mutateSelected('revoke')}
                    disabled={loading || !revocable.length || Boolean(bulkAction)}
                    loading={bulkAction === 'revoke'}
                    loadingText="Revoking..."
                  >
                    <ShieldOff className="mr-2 h-4 w-4" />
                    Revoke Selected ({revocable.length})
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent>
              {loading ? (
                <div className="py-4">
                  <TableSkeleton rows={8} columns={9} />
                </div>
              ) : error ? <Button variant="outline" onClick={loadUnifiedApiKeys}>Retry inventory</Button> : totalItems === 0 ? (
                <EmptyState
                  icon={Key}
                  title="No API keys match the current filters."
                  description={
                    hasActiveFilters
                      ? 'Try clearing filters to view all keys.'
                      : 'No keys are currently available for the selected scope.'
                  }
                  actions={[
                    hasActiveFilters
                      ? {
                          label: 'Clear filters',
                          onClick: clearFilters,
                        }
                      : {
                          label: 'Refresh inventory',
                          onClick: () => {
                            void loadUnifiedApiKeys();
                          },
                        },
                  ]}
                />
              ) : (
                <>
                  <UnifiedApiKeysTable
                    usageAvailable={usageAvailable}
                    rows={rows}
                    selectedRowIds={selectedRowIds}
                    onToggleRowSelection={handleToggleRowSelection}
                    onToggleAllSelection={handleToggleAllSelection}
                  />
                  {totalItems > 0 && (
                    <Pagination
                      currentPage={currentPage}
                      totalPages={totalPages}
                      totalItems={totalItems}
                      pageSize={pageSize}
                      onPageChange={setCurrentPage}
                      onPageSizeChange={(size) => {
                        setPageSize(size);
                        resetPagination();
                      }}
                    />
                  )}
                </>
              )}
            </CardContent>
          </Card>

          {/* Create Key Dialog */}
          <Dialog open={createDialogOpen} onOpenChange={(open) => {
            if (!open && (createPending.current || issuedKey)) return;
            setCreateDialogOpen(open);
          }}>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>Create API Key</DialogTitle>
                <DialogDescription>Select a user and configure the new API key.</DialogDescription>
              </DialogHeader>
              {issuedKey ? (
                <div className="space-y-4 py-4">
                  <Alert className="border-yellow-300 bg-yellow-50">
                    <AlertDescription>
                      <p className="mb-2 font-semibold text-yellow-800">
                        {issuedKey.value
                          ? `Save the API key for ${issuedKey.owner} now. It will only be shown once.`
                          : `Key created for ${issuedKey.owner}. The server returned no key value.`}
                      </p>
                      {issuedKey.value && <div className="flex items-center gap-2">
                        <code className="flex-1 rounded bg-yellow-100 p-2 font-mono text-sm break-all">
                          {issuedKey.value}
                        </code>
                        <Button variant="outline" size="sm" aria-label="Copy API key" onClick={() => copyToClipboard(issuedKey.value)}>
                          <Copy className="h-4 w-4" />
                        </Button>
                      </div>}
                    </AlertDescription>
                  </Alert>
                  <div className="flex justify-end">
                    <Button onClick={async () => {
                      const confirmed = !issuedKey.value || await confirm({
                        title: 'Dismiss API key',
                        message: 'Have you saved this API key? It will not be shown again.',
                        confirmText: 'Yes, I saved it',
                        variant: 'warning',
                      });
                      if (confirmed) {
                        setIssuedKey(null);
                        setCreateDialogOpen(false);
                      }
                    }}>Done</Button>
                  </div>
                </div>
              ) : (
                <fieldset className="space-y-4 py-4" disabled={creatingKey}>
                  <div className="space-y-2">
                    <UserPicker label="User" orgId={orgId} value={createOwner} onSelect={setCreateOwner} onClear={() => setCreateOwner(null)} />
                  </div>
                  <div className="space-y-2">
                    <Label htmlFor="create-key-name">Key Name</Label>
                    <Input
                      id="create-key-name"
                      placeholder="e.g., Production API"
                      value={createKeyName}
                      onChange={(e) => setCreateKeyName(e.target.value)}
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label htmlFor="create-key-scope">Scope</Label>
                      <Select
                        id="create-key-scope"
                        value={createKeyScope}
                        onChange={(e) => setCreateKeyScope(e.target.value)}
                      >
                        <option value="read">Read Only</option>
                        <option value="write">Read & Write</option>
                        <option value="admin">Admin</option>
                      </Select>
                    </div>
                    <div className="space-y-2">
                      <Label htmlFor="create-key-expires">Expires In (days)</Label>
                      <Input
                        id="create-key-expires"
                        type="number"
                        min="1"
                        max="365"
                        value={createKeyExpiresDays}
                        onChange={(e) => setCreateKeyExpiresDays(e.target.value)}
                      />
                    </div>
                  </div>
                  <div className="flex justify-end gap-2">
                    <Button variant="outline" onClick={() => setCreateDialogOpen(false)}>Cancel</Button>
                    <Button
                      onClick={handleCreateKey}
                      disabled={!createUserId || !createKeyName.trim() || creatingKey}
                      loading={creatingKey}
                      loadingText="Creating..."
                    >
                      Create Key
                    </Button>
                  </div>
                </fieldset>
              )}
            </DialogContent>
          </Dialog>

          {/* Recent Key Activity */}
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Recent Key Activity</CardTitle>
              <CardDescription>Latest API key create, rotate, and revoke events from audit log</CardDescription>
            </CardHeader>
            <CardContent>
              <KeyActivitySection />
            </CardContent>
          </Card>
        </div>
      </ResponsiveLayout>
  );
}

function KeyActivitySection() {
  const [logs, setLogs] = useState<Array<{ id: number; timestamp: string; user_id: number; action: string; resource: string; details?: string }>>([]);
  const [loadingLogs, setLoadingLogs] = useState(true);

  useEffect(() => {
    let cancelled = false;

    api.getAuditLogs({ resource: 'api_key', limit: '10' })
      .then((data) => {
        if (cancelled) return;
        const items = Array.isArray(data) ? data : (data as { items?: unknown[] })?.items ?? [];
        setLogs(items as typeof logs);
      })
      .catch(() => {
        if (!cancelled) {
          setLogs([]);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingLogs(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  if (loadingLogs) return <CardSkeleton />;
  if (logs.length === 0) return <p className="text-sm text-muted-foreground">No recent key activity.</p>;

  return (
    <div className="space-y-2 max-h-48 overflow-y-auto">
      {logs.map((log) => (
        <div key={log.id} className="flex items-center justify-between p-2 rounded bg-muted/30 text-sm">
          <div>
            <span className="font-medium">{log.action}</span>
            <span className="text-muted-foreground ml-2">by User {log.user_id}</span>
          </div>
          <span className="text-xs text-muted-foreground">
            {new Date(log.timestamp).toLocaleString()}
          </span>
        </div>
      ))}
    </div>
  );
}

export default function ApiKeysPage() {
  return (
    <Suspense
      fallback={
        <PermissionGuard variant="route" requireAuth role="admin">
          <ResponsiveLayout>
            <div className="p-4 lg:p-8">
              <div className="mb-8">
                <div className="mb-2 h-8 w-32 animate-pulse rounded bg-muted" />
                <div className="h-4 w-64 animate-pulse rounded bg-muted" />
              </div>
              <div className="h-96 animate-pulse rounded bg-muted" />
            </div>
          </ResponsiveLayout>
        </PermissionGuard>
      }
    >
      <ApiKeysPageContent />
    </Suspense>
  );
}
