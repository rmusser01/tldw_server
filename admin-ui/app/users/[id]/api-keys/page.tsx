'use client';

import { useEffect, useRef, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { PermissionGuard } from '@/components/PermissionGuard';
import { ResponsiveLayout } from '@/components/ResponsiveLayout';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { useConfirm } from '@/components/ui/confirm-dialog';
import { ArrowLeft, Plus, Copy, KeyRound, ShieldCheck, Trash2, X } from 'lucide-react';
import { AccessibleIconButton } from '@/components/ui/accessible-icon-button';
import { ToggleBadgeGroup } from '@/components/ui/toggle-badge-group';
import { api } from '@/lib/api-client';
import { ApiKeyCreateForm, ApiKeyFormData } from '@/components/users/ApiKeyCreateForm';
import { ApiKeysTable } from '@/components/users/ApiKeysTable';
import { useUserApiKeys } from '@/lib/use-user-api-keys';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Badge } from '@/components/ui/badge';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { formatDateTime } from '@/lib/format';
import { PageHeaderSkeleton, TableSkeleton } from '@/components/ui/skeleton';
import { logger } from '@/lib/logger';

type VirtualApiKey = {
  id: string | number;
  name?: string | null;
  scope?: string | string[];
  scopes?: string[];
  created_at?: string;
  last_used_at?: string;
  last_used?: string;
  expires_at?: string;
};

type KeyReceipt = { id: number; owner: string; label: string; value: string; missing: string };

const VIRTUAL_KEY_ENDPOINTS = ['chat.completions', 'embeddings'];

const formatDate = (dateStr?: string) => formatDateTime(dateStr, { fallback: '—' });

export default function UserApiKeysPage() {
  const params = useParams();
  const userId = params.id as string;
  return <PermissionGuard variant="route" requireAuth role="admin"><SubjectKeys key={userId} userId={userId} /></PermissionGuard>;
}

function SubjectKeys({ userId }: { userId: string }) {
  const router = useRouter();
  const confirm = useConfirm();

  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [receipts, setReceipts] = useState<KeyReceipt[]>([]);
  const nextReceiptId = useRef(0);
  const [creatingKey, setCreatingKey] = useState(false);
  const successTimerRef = useRef<number | null>(null);
  const isMountedRef = useRef(true);
  const mutation = useRef(false);
  const virtualRequest = useRef(0);
  const [virtualError, setVirtualError] = useState('');

  // Virtual API Keys
  const [virtualKeys, setVirtualKeys] = useState<VirtualApiKey[]>([]);
  const [virtualKeysLoading, setVirtualKeysLoading] = useState(false);
  const [showVirtualKeyForm, setShowVirtualKeyForm] = useState(false);
  const [virtualKeyName, setVirtualKeyName] = useState('');
  const [selectedEndpoints, setSelectedEndpoints] = useState<string[]>([]);
  const [creatingVirtualKey, setCreatingVirtualKey] = useState(false);
  const [deletingVirtualKeyId, setDeletingVirtualKeyId] = useState<string | null>(null);

  const { user, apiKeys, loading, reload } = useUserApiKeys(userId, { onError: setError });

  function recordKey(label: string, value: string | undefined, missing = 'key value') {
    const receipt = { id: ++nextReceiptId.current, owner: `${user?.username || 'User'} (#${userId})`, label, value: value || '', missing };
    setReceipts(previous => [...previous, receipt]);
  }

  const loadVirtualKeys = async () => {
    const version = ++virtualRequest.current;
    try {
      setVirtualError('');
      setVirtualKeysLoading(true);
      const data = await api.getUserVirtualKeys(userId);
      if (!isMountedRef.current || version !== virtualRequest.current) return;
      const result = data as { keys?: VirtualApiKey[]; items?: VirtualApiKey[] };
      setVirtualKeys(
        Array.isArray(result.keys) ? result.keys :
        Array.isArray(result.items) ? result.items :
        Array.isArray(result) ? result as VirtualApiKey[] : []
      );
    } catch (err: unknown) {
      if (!isMountedRef.current || version !== virtualRequest.current) return;
      setVirtualKeys([]);
      setVirtualError(err instanceof Error ? err.message : 'Could not read virtual keys');
    } finally {
      if (isMountedRef.current && version === virtualRequest.current) setVirtualKeysLoading(false);
    }
  };

  const handleDeleteVirtualKey = async (keyId: string, keyName: string) => {
    const confirmed = await confirm({
      title: 'Delete virtual key',
      message: `Delete virtual key "${keyName}"? This action cannot be undone.`,
      confirmText: 'Delete',
      variant: 'danger',
    });
    if (!confirmed || !isMountedRef.current) return;
    try {
      setDeletingVirtualKeyId(keyId);
      await api.deleteUserVirtualKey(userId, keyId);
      setSuccess('Virtual key deleted');
      await loadVirtualKeys();
    } catch (err: unknown) {
      logger.error('Failed to delete virtual key', { component: 'UserApiKeysPage', error: err instanceof Error ? err.message : String(err) });
      setError(err instanceof Error && err.message ? err.message : 'Failed to delete virtual key');
    } finally {
      setDeletingVirtualKeyId(null);
    }
  };

  useEffect(() => {
    loadVirtualKeys();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [userId]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      if (successTimerRef.current !== null) {
        window.clearTimeout(successTimerRef.current);
        successTimerRef.current = null;
      }
    };
  }, []);

  const handleCreate = async (data: ApiKeyFormData) => {
    try {
      setCreatingKey(true);
      setError('');
      setSuccess('');
      const result = await api.createApiKey(userId, {
        name: data.name,
        scope: data.scope,
        expires_in_days: data.expires_days,
      });

      if (!isMountedRef.current) return;
      recordKey(`API key “${data.name}”`, result.key);
      if (result.key) setSuccess('API key created successfully');
      setShowCreateForm(false);
      void reload();
    } catch (err: unknown) {
      logger.error('Failed to create API key', { component: 'UserApiKeysPage', error: err instanceof Error ? err.message : String(err) });
      setError(err instanceof Error && err.message ? err.message : 'Failed to create API key');
    } finally {
      setCreatingKey(false);
    }
  };

  const handleRotate = async (keyId: string) => {
    if (mutation.current || !user) return;
    mutation.current = true;
    try {
      const confirmed = await confirm({
        title: 'Rotate API Key',
        message: `Rotate key #${keyId} for ${user.username} (#${userId})? The old key will stop working immediately.`,
        confirmText: 'Rotate', variant: 'warning', icon: 'rotate',
      });
      if (!confirmed || !isMountedRef.current) return;
      setError('');
      setSuccess('');
      const result = await api.rotateApiKey(userId, keyId);
      if (!isMountedRef.current) return;
      recordKey(`Replacement for key #${keyId}`, result.key, 'replacement value');
      if (result.key) setSuccess('API key rotated successfully');
      void reload();
    } catch (error) {
      if (isMountedRef.current) setError(error instanceof Error ? error.message : 'Failed to rotate API key');
    } finally {
      mutation.current = false;
    }
  };

  const handleRevoke = async (keyId: string, keyName: string) => {
    const confirmed = await confirm({
      title: 'Revoke API Key',
      message: `Are you sure you want to revoke "${keyName || keyId}"? This action cannot be undone.`,
      confirmText: 'Revoke',
      variant: 'danger',
      icon: 'delete',
    });
    if (!confirmed || !isMountedRef.current) return;

    try {
      setError('');
      setSuccess('');
      await api.revokeApiKey(userId, keyId);
      setSuccess('API key revoked successfully');
      void reload();
    } catch (err: unknown) {
      logger.error('Failed to revoke API key', { component: 'UserApiKeysPage', error: err instanceof Error ? err.message : String(err) });
      setError(err instanceof Error && err.message ? err.message : 'Failed to revoke API key');
    }
  };

  const copyToClipboard = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      if (!isMountedRef.current) {
        return;
      }
      setError('');
      setSuccess('Copied to clipboard!');
      if (successTimerRef.current !== null) {
        window.clearTimeout(successTimerRef.current);
      }
      successTimerRef.current = window.setTimeout(() => {
        if (!isMountedRef.current) {
          return;
        }
        setSuccess('');
        successTimerRef.current = null;
      }, 2000);
    } catch (err: unknown) {
      logger.error('Failed to copy to clipboard', { component: 'UserApiKeysPage', error: err instanceof Error ? err.message : String(err) });
      if (!isMountedRef.current) {
        return;
      }
      setError('Failed to copy to clipboard. Please copy manually or check browser permissions.');
    }
  };

  const handleCreateVirtualKey = async () => {
    if (!virtualKeyName.trim()) {
      setError('Key name is required');
      return;
    }
    if (selectedEndpoints.length === 0) {
      setError('Select at least one LLM endpoint');
      return;
    }

    try {
      setCreatingVirtualKey(true);
      setError('');
      setSuccess('');
      const result = await api.createUserVirtualKey(userId, {
        name: virtualKeyName.trim(),
        allowed_endpoints: selectedEndpoints,
      });

      if (!isMountedRef.current) return;
      const keyResult = result as { key?: string; virtual_key?: string };
      const value = keyResult.key || keyResult.virtual_key;
      recordKey(`Virtual API key “${virtualKeyName.trim()}”`, value);
      if (value) setSuccess('Virtual API key created successfully');
      setShowVirtualKeyForm(false);
      setVirtualKeyName('');
      setSelectedEndpoints([]);
      void loadVirtualKeys();
    } catch (err: unknown) {
      logger.error('Failed to create virtual API key', { component: 'UserApiKeysPage', error: err instanceof Error ? err.message : String(err) });
      setError(err instanceof Error && err.message ? err.message : 'Failed to create virtual API key');
    } finally {
      setCreatingVirtualKey(false);
    }
  };

  const keyHandoffs = receipts.map(receipt => {
    const dismiss = () => setReceipts(previous => previous.filter(entry => entry.id !== receipt.id));
    return (
      <Alert key={receipt.id} className="mb-6 border-yellow-200 bg-yellow-50">
        <AlertDescription className="space-y-2">
          <p className="font-semibold text-yellow-800">
            {receipt.value
              ? `Save ${receipt.label} for ${receipt.owner} now. It will only be shown once.`
              : `${receipt.label} for ${receipt.owner}. The server returned no ${receipt.missing}.`}
          </p>
          {receipt.value ? (
            <>
              <div className="flex items-center gap-2">
                <code className="flex-1 rounded bg-yellow-100 p-2 font-mono text-sm break-all">{receipt.value}</code>
                <AccessibleIconButton icon={Copy} label={`Copy ${receipt.label} for ${receipt.owner}`} variant="outline"
                  size="sm" onClick={() => copyToClipboard(receipt.value)} />
              </div>
              <DismissKeyButton onDismiss={dismiss} />
            </>
          ) : <Button variant="ghost" size="sm" onClick={dismiss}>Dismiss</Button>}
        </AlertDescription>
      </Alert>
    );
  });

  if (loading || !user) {
    return (
      <ResponsiveLayout>
        <div className="p-4 lg:p-8">
          {keyHandoffs}
          {loading ? <><PageHeaderSkeleton /><TableSkeleton rows={3} columns={4} /></> : (
            <div role="alert">{error || 'User key inventory unavailable.'} <Button onClick={reload}>Retry</Button></div>
          )}
        </div>
      </ResponsiveLayout>
    );
  }

  return (
      <ResponsiveLayout>
          <div className="p-4 lg:p-8">
            {/* Header */}
            <div className="mb-8 flex items-center justify-between">
              <div className="flex items-center gap-4">
                <AccessibleIconButton
                  icon={ArrowLeft}
                  label="Go back to user details"
                  variant="ghost"
                  onClick={() => router.push(`/users/${userId}`)}
                />
                <div>
                  <h1 className="text-3xl font-bold">API Keys</h1>
                  <p className="text-muted-foreground">
                    Manage API keys for {user?.username || 'user'}
                  </p>
                </div>
              </div>
              <Button onClick={() => setShowCreateForm(!showCreateForm)}>
                <Plus className="mr-2 h-4 w-4" />
                Create API Key
              </Button>
            </div>

            {error && (
              <Alert variant="destructive" className="mb-6">
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}

            {success && (
              <Alert className="mb-6 bg-green-50 border-green-200">
                <AlertDescription className="text-green-800">{success}</AlertDescription>
              </Alert>
            )}

            {keyHandoffs}

            {/* Create Form */}
            {showCreateForm && (
              <ApiKeyCreateForm
                onSubmit={handleCreate}
                onCancel={() => setShowCreateForm(false)}
                isSubmitting={creatingKey}
              />
            )}

            {/* API Keys Table */}
            <Card>
              <CardHeader>
                <CardTitle>API Keys</CardTitle>
                <CardDescription>
                  {apiKeys.length} key{apiKeys.length !== 1 ? 's' : ''} total
                </CardDescription>
              </CardHeader>
              <CardContent>
                <ApiKeysTable
                  apiKeys={apiKeys}
                  onRotate={handleRotate}
                  onRevoke={handleRevoke}
                />
              </CardContent>
            </Card>

            {/* Virtual API Keys */}
            <Card className="mt-6">
              <CardHeader>
                <div className="flex items-center justify-between">
                  <div>
                    <CardTitle className="flex items-center gap-2">
                      <ShieldCheck className="h-5 w-5" />
                      Virtual API Keys
                    </CardTitle>
                    <CardDescription>
                      Scoped keys with limited permissions for specific use cases
                    </CardDescription>
                  </div>
                  <Button
                    variant="outline"
                    onClick={() => setShowVirtualKeyForm(!showVirtualKeyForm)}
                  >
                    <Plus className="mr-2 h-4 w-4" />
                    Create Virtual Key
                  </Button>
                </div>
              </CardHeader>
              <CardContent>
                {/* Create Virtual Key Form */}
                {showVirtualKeyForm && (
                  <div className="mb-6 p-4 border rounded-lg space-y-4">
                    <div className="flex items-center justify-between">
                      <span className="font-medium">Create Virtual API Key</span>
                      <AccessibleIconButton
                        icon={X}
                        label="Close form"
                        variant="ghost"
                        onClick={() => setShowVirtualKeyForm(false)}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label htmlFor="virtual-key-name">Key Name</Label>
                      <Input
                        id="virtual-key-name"
                        placeholder="e.g., Chat-only Access"
                        value={virtualKeyName}
                        onChange={(e) => setVirtualKeyName(e.target.value)}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label>Allowed LLM endpoints</Label>
                      <ToggleBadgeGroup
                        options={VIRTUAL_KEY_ENDPOINTS}
                        selected={selectedEndpoints}
                        onChange={setSelectedEndpoints}
                        label="Allowed LLM endpoints"
                      />
                    </div>
                    <div className="flex gap-2">
                      <Button
                        onClick={handleCreateVirtualKey}
                        disabled={creatingVirtualKey || !virtualKeyName.trim() || selectedEndpoints.length === 0}
                        loading={creatingVirtualKey}
                        loadingText="Creating..."
                      >
                        Create Virtual Key
                      </Button>
                      <Button variant="outline" onClick={() => setShowVirtualKeyForm(false)}>
                        Cancel
                      </Button>
                    </div>
                  </div>
                )}

                {/* Virtual Keys List */}
                {virtualKeysLoading ? (
                  <TableSkeleton rows={3} columns={5} />
                ) : virtualError ? <div role="alert">Virtual keys unavailable. {virtualError} <Button variant="outline" onClick={loadVirtualKeys}>Retry</Button></div> : virtualKeys.length === 0 ? (
                  <div className="text-center text-muted-foreground py-8">
                    <KeyRound className="h-12 w-12 mx-auto mb-2 opacity-50" />
                    <p>No virtual keys created yet.</p>
                    <p className="text-xs">Virtual keys have limited scopes for specific use cases.</p>
                  </div>
                ) : (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Name</TableHead>
                        <TableHead>Key scope</TableHead>
                        <TableHead>Created</TableHead>
                        <TableHead>Last Used</TableHead>
                        <TableHead>Expires</TableHead>
                        <TableHead className="text-right">Actions</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {virtualKeys.map(key => {
                        const keyId = String(key.id);
                        const name = key.name || `Key #${keyId}`;
                        const scopes = typeof key.scope === 'string' ? [key.scope] : key.scope ?? key.scopes ?? [];
                        return (
                          <TableRow key={key.id}>
                            <TableCell className="font-medium">
                              <div className="flex items-center gap-2">
                                <ShieldCheck className="h-4 w-4 text-muted-foreground" />
                                {name}
                              </div>
                            </TableCell>
                            <TableCell>
                              <div className="flex flex-wrap gap-1">
                                {!scopes.length && 'Unavailable'}
                                {scopes.slice(0, 3).map((scope) => (
                                  <Badge key={scope} variant="secondary" className="text-xs">
                                    {scope}
                                  </Badge>
                                ))}
                                {scopes.length > 3 && (
                                  <Badge variant="outline" className="text-xs">
                                    +{scopes.length - 3} more
                                  </Badge>
                                )}
                              </div>
                            </TableCell>
                            <TableCell className="text-sm text-muted-foreground">
                              {formatDate(key.created_at)}
                            </TableCell>
                            <TableCell className="text-sm text-muted-foreground">
                              {formatDate(key.last_used_at ?? key.last_used)}
                            </TableCell>
                            <TableCell className="text-sm text-muted-foreground">
                              {formatDate(key.expires_at)}
                            </TableCell>
                            <TableCell className="text-right">
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => {
                                  void handleDeleteVirtualKey(keyId, name);
                                }}
                                disabled={deletingVirtualKeyId === keyId}
                                loading={deletingVirtualKeyId === keyId}
                                aria-label={`Delete virtual key ${name}`}
                                title="Delete virtual key"
                                className="text-destructive hover:text-destructive"
                              >
                                <Trash2 className="h-4 w-4" />
                              </Button>
                            </TableCell>
                          </TableRow>
                        );
                      })}
                    </TableBody>
                  </Table>
                )}
              </CardContent>
            </Card>
          </div>
      </ResponsiveLayout>
  );
}

function DismissKeyButton({ onDismiss }: { onDismiss: () => void }) {
  const [confirming, setConfirming] = useState(false);

  if (confirming) {
    return (
      <div className="flex items-center gap-2">
        <span className="text-xs text-yellow-800">Have you saved this key?</span>
        <Button variant="destructive" size="sm" onClick={onDismiss}>
          Yes, dismiss
        </Button>
        <Button variant="ghost" size="sm" onClick={() => setConfirming(false)} className="text-yellow-700">
          Cancel
        </Button>
      </div>
    );
  }

  return (
    <Button variant="ghost" size="sm" onClick={() => setConfirming(true)} className="text-yellow-700">
      Dismiss
    </Button>
  );
}
