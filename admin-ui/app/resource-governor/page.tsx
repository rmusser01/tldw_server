'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { PermissionGuard } from '@/components/PermissionGuard';
import { ResponsiveLayout } from '@/components/ResponsiveLayout';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Select } from '@/components/ui/select';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { Badge } from '@/components/ui/badge';
import { useConfirm } from '@/components/ui/confirm-dialog';
import { useToast } from '@/components/ui/toast';
import { api } from '@/lib/api-client';
import { ApiError } from '@/lib/http';
import { formatDateTime } from '@/lib/format';
import { RateLimitEvent, normalizeRateLimitEventsPayload, parseRateLimitEventsFromMetricsText } from '@/lib/rate-limit-events';
import Link from 'next/link';
import { RefreshCw, Trash2, Edit2, Plus, Gauge } from 'lucide-react';

type StoredPolicy = Awaited<ReturnType<typeof api.getResourceGovernorPolicy>>['items'][number];

type ResourcePolicy = StoredPolicy & {
  name: string;
  scope: string;
  scope_id?: string | number;
  resource_type: string;
  priority: number;
  enabled: boolean;
};

const describePolicy = (row: StoredPolicy): ResourcePolicy => ({
  ...row,
  name: typeof row.payload.name === 'string' ? row.payload.name : row.id,
  scope: typeof row.payload.scope === 'string' ? row.payload.scope : '',
  scope_id: typeof row.payload.scope_id === 'string' || typeof row.payload.scope_id === 'number' ? row.payload.scope_id : undefined,
  resource_type: typeof row.payload.resource_type === 'string' ? row.payload.resource_type : '',
  priority: typeof row.payload.priority === 'number' ? row.payload.priority : 0,
  enabled: row.payload.enabled !== false,
});

const configuredLimits = (payload: Record<string, unknown>) => {
  const requests = payload.requests as { rpm?: number } | undefined;
  const tokens = payload.tokens as { per_min?: number } | undefined;
  const parts = [];
  if (typeof requests?.rpm === 'number') parts.push(`${requests.rpm} requests/min`);
  if (typeof tokens?.per_min === 'number') parts.push(`${tokens.per_min} tokens/min`);
  return parts.join(', ');
};

type UsersPageResponse = {
  items?: ScopeUser[];
  total?: number;
  page?: number;
  pages?: number;
  limit?: number;
};

type ScopeUser = {
  id: number;
  username?: string;
  email?: string;
  role?: string;
  roles?: string[];
};

type OrgMembershipItem = {
  org_id?: number | string;
};

type LlmUsageLogItem = {
  user_id?: number | null;
};

type LlmUsageLogResponse = {
  items?: LlmUsageLogItem[];
  total?: number;
  limit?: number;
  page?: number;
};

type PolicyResolutionStep = {
  policy: ResourcePolicy;
  priority: number;
  reason: string;
};

type PolicyResolutionResult = {
  user: ScopeUser;
  resourceType: string;
  steps: PolicyResolutionStep[];
  winner: PolicyResolutionStep | null;
};

type RateLimitEventsSource = 'endpoint' | 'metrics_text' | 'unavailable';

const RESOURCE_TYPES = [
  'llm',
  'embedding',
  'transcription',
  'tts',
  'rag',
  'media_processing',
  'all',
] as const;

const POLICY_SCOPES = ['global', 'org', 'user', 'role'] as const;
const USERS_PAGE_LIMIT = 100;
const USAGE_LOOKBACK_HOURS = 24;

const formatPolicyDate = (value?: string | null) =>
  formatDateTime(value, { fallback: '—' });

const toIsoHoursAgo = (hours: number) => {
  const date = new Date(Date.now() - hours * 60 * 60 * 1000);
  return date.toISOString();
};

const normalizeUsersPageItems = (payload: unknown): ScopeUser[] => {
  if (Array.isArray(payload)) return payload as ScopeUser[];
  if (payload && typeof payload === 'object' && Array.isArray((payload as UsersPageResponse).items)) {
    return (payload as UsersPageResponse).items ?? [];
  }
  return [];
};

const normalizeMembershipItems = (payload: unknown): OrgMembershipItem[] => {
  if (Array.isArray(payload)) return payload as OrgMembershipItem[];
  if (payload && typeof payload === 'object' && Array.isArray((payload as { items?: OrgMembershipItem[] }).items)) {
    return (payload as { items: OrgMembershipItem[] }).items;
  }
  return [];
};

const normalizeLlmUsageItems = (payload: unknown): LlmUsageLogItem[] => {
  if (Array.isArray(payload)) return payload as LlmUsageLogItem[];
  if (payload && typeof payload === 'object' && Array.isArray((payload as LlmUsageLogResponse).items)) {
    return (payload as LlmUsageLogResponse).items ?? [];
  }
  return [];
};

const getPolicyPriority = (policy: ResourcePolicy) =>
  Number.isFinite(policy.priority) ? Number(policy.priority) : 0;

const policyResourceMatches = (policy: ResourcePolicy, resourceType: string) =>
  (policy.resource_type || 'all') === 'all' || policy.resource_type === resourceType;

export default function ResourceGovernorPage() {
  const confirm = useConfirm();
  const { success, error: showError } = useToast();

  // Policies state
  const [snapshotVersion, setSnapshotVersion] = useState<number | null>(null);
  const [policyStore, setPolicyStore] = useState<'db' | 'file' | null>(null);
  const [allPolicies, setAllPolicies] = useState<ResourcePolicy[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Filter state
  const [scopeFilter, setScopeFilter] = useState('');
  const [resourceTypeFilter, setResourceTypeFilter] = useState('');

  // Form state for create/edit
  const [policyId, setPolicyId] = useState('');
  const [policyJson, setPolicyJson] = useState('');
  const [formError, setFormError] = useState('');
  const [showForm, setShowForm] = useState(false);
  const [editingPolicy, setEditingPolicy] = useState<ResourcePolicy | null>(null);
  const [formSaving, setFormSaving] = useState(false);
  const [deletingPolicyId, setDeletingPolicyId] = useState<string | null>(null);
  const [scopeUsers, setScopeUsers] = useState<ScopeUser[]>([]);
  const [orgMembershipsByUserId, setOrgMembershipsByUserId] = useState<Record<string, Set<string>>>({});
  const [requests24hByUserId, setRequests24hByUserId] = useState<Record<string, number>>({});
  const [scopeContextLoading, setScopeContextLoading] = useState(false);
  const [scopeContextError, setScopeContextError] = useState('');
  const [resolutionUserId, setResolutionUserId] = useState('');
  const [userSuggestions] = useState<Array<{ id: number; username: string }>>([]);
  const [resolutionResourceType, setResolutionResourceType] = useState<string>('llm');
  const [resolutionResult, setResolutionResult] = useState<PolicyResolutionResult | null>(null);
  const [resolutionError, setResolutionError] = useState('');
  const [resolutionLoading, setResolutionLoading] = useState(false);
  const [rateLimitEvents, setRateLimitEvents] = useState<RateLimitEvent[]>([]);
  const [rateLimitEventsLoading, setRateLimitEventsLoading] = useState(false);
  const [rateLimitEventsError, setRateLimitEventsError] = useState('');
  const [rateLimitEventsSource, setRateLimitEventsSource] = useState<RateLimitEventsSource>('unavailable');
  const eventsRouteSupported = useRef(true);
  const [rateLimitSummary, setRateLimitSummary] = useState<{
    total_throttle_events: number;
    period: string;
    top_throttled_entities: Array<{ entity: string; rejections: number; last_rejected_at: string | null }>;
    policy_headroom: Array<{ policy_id: string; resource_type: string | null; utilization_pct: number; total_denials: number; total_decisions: number }>;
  } | null>(null);
  const [rateLimitSummaryLoading, setRateLimitSummaryLoading] = useState(false);

  const fetchAllUsers = useCallback(async (): Promise<ScopeUser[]> => {
    const users: ScopeUser[] = [];
    let page = 1;
    let pages = 1;
    while (page <= pages) {
      const payload = await api.getUsersPage({
        page: String(page),
        limit: String(USERS_PAGE_LIMIT),
      });
      const items = normalizeUsersPageItems(payload);
      users.push(...items);

      if (payload && typeof payload === 'object') {
        const pageCount = Number((payload as UsersPageResponse).pages);
        const total = Number((payload as UsersPageResponse).total);
        const limit = Number((payload as UsersPageResponse).limit || USERS_PAGE_LIMIT);
        if (Number.isFinite(pageCount) && pageCount > 0) {
          pages = pageCount;
        } else if (Number.isFinite(total) && total > 0) {
          pages = Math.max(1, Math.ceil(total / Math.max(limit, 1)));
        }
      }

      if (items.length === 0) break;
      page += 1;
    }
    return users;
  }, []);

  const fetchRequests24hByUser = useCallback(async (): Promise<Record<string, number>> => {
    const requestsByUser: Record<string, number> = {};
    const start = toIsoHoursAgo(USAGE_LOOKBACK_HOURS);
    let page = 1;
    let totalPages = 1;
    const limit = 500;

    while (page <= totalPages) {
      const payload = await api.getLlmUsage({
        start,
        end: new Date().toISOString(),
        page: String(page),
        limit: String(limit),
      });
      const items = normalizeLlmUsageItems(payload);
      items.forEach((item) => {
        if (item.user_id == null) return;
        const userKey = String(item.user_id);
        requestsByUser[userKey] = (requestsByUser[userKey] || 0) + 1;
      });

      let resolvedTotalPages = totalPages;
      if (payload && typeof payload === 'object') {
        const total = Number((payload as LlmUsageLogResponse).total);
        const responseLimit = Number((payload as LlmUsageLogResponse).limit || limit);
        if (Number.isFinite(total) && total > 0) {
          resolvedTotalPages = Math.max(1, Math.ceil(total / Math.max(responseLimit, 1)));
        }
      }
      totalPages = resolvedTotalPages;
      if (items.length < limit) break;
      page += 1;
    }

    return requestsByUser;
  }, []);

  const refreshScopeContext = useCallback(async () => {
    try {
      setScopeContextLoading(true);
      setScopeContextError('');

      const users = await fetchAllUsers();
      setScopeUsers(users);

      const membershipsResults = await Promise.allSettled(
        users.map(async (user) => ({
          userId: user.id,
          memberships: normalizeMembershipItems(await api.getUserOrgMemberships(String(user.id))),
        }))
      );
      const membershipsByUser: Record<string, Set<string>> = {};
      membershipsResults.forEach((result) => {
        if (result.status !== 'fulfilled') return;
        const orgSet = new Set<string>();
        result.value.memberships.forEach((membership) => {
          if (membership.org_id != null) {
            orgSet.add(String(membership.org_id));
          }
        });
        membershipsByUser[String(result.value.userId)] = orgSet;
      });
      setOrgMembershipsByUserId(membershipsByUser);

      const requests = await fetchRequests24hByUser();
      setRequests24hByUserId(requests);
    } catch (err: unknown) {
      const message = err instanceof Error && err.message ? err.message : 'Failed to load scope context';
      setScopeContextError(message);
      setScopeUsers([]);
      setOrgMembershipsByUserId({});
      setRequests24hByUserId({});
    } finally {
      setScopeContextLoading(false);
    }
  }, [fetchAllUsers, fetchRequests24hByUser]);

  const loadRateLimitEvents = useCallback(async () => {
    try {
      setRateLimitEventsLoading(true);
      setRateLimitEventsError('');

      if (eventsRouteSupported.current) {
        try {
          const payload = await api.getRateLimitEvents({ hours: String(USAGE_LOOKBACK_HOURS) });
          setRateLimitEvents(normalizeRateLimitEventsPayload(payload));
          setRateLimitEventsSource('endpoint');
          return;
        } catch (error) {
          if (!(error instanceof ApiError) || ![404, 405].includes(error.status)) throw error;
          eventsRouteSupported.current = false;
        }
      }

      const metricsText = await api.getMetricsText();
      const fallbackEvents = parseRateLimitEventsFromMetricsText(metricsText);
      setRateLimitEvents(fallbackEvents);
      setRateLimitEventsSource('metrics_text');
    } catch (err: unknown) {
      const message = err instanceof Error && err.message ? err.message : 'Failed to load rate limit events';
      setRateLimitEvents([]);
      setRateLimitEventsError(message);
      setRateLimitEventsSource('unavailable');
    } finally {
      setRateLimitEventsLoading(false);
    }
  }, []);

  const loadRateLimitSummary = useCallback(async () => {
    try {
      setRateLimitSummaryLoading(true);
      const result = await api.getRateLimitSummary({ hours: String(USAGE_LOOKBACK_HOURS) });
      if (result && typeof result === 'object') {
        const record = result as Record<string, unknown>;
        setRateLimitSummary({
          total_throttle_events: typeof record.total_throttle_events === 'number' ? record.total_throttle_events : 0,
          period: typeof record.period === 'string' ? record.period : '24h',
          top_throttled_entities: Array.isArray(record.top_throttled_entities)
            ? (record.top_throttled_entities as Array<{ entity: string; rejections: number; last_rejected_at: string | null }>)
            : [],
          policy_headroom: Array.isArray(record.policy_headroom)
            ? (record.policy_headroom as Array<{ policy_id: string; resource_type: string | null; utilization_pct: number; total_denials: number; total_decisions: number }>)
            : [],
        });
      }
    } catch {
      // Summary is non-critical; silently ignore failures
      setRateLimitSummary(null);
    } finally {
      setRateLimitSummaryLoading(false);
    }
  }, []);

  const loadPolicies = useCallback(async (signal?: AbortSignal) => {
    try {
      setLoading(true);
      setError('');
      const data = await api.getResourceGovernorPolicy(signal);
      if (signal?.aborted) return;
      setPolicyStore(data.store);
      setSnapshotVersion(data.version);
      setAllPolicies(data.items.map(describePolicy));
      await Promise.all([
        refreshScopeContext(),
        loadRateLimitEvents(),
        loadRateLimitSummary(),
      ]);
    } catch (err: unknown) {
      if (err instanceof Error && err.name === 'AbortError') return;
      const message = err instanceof Error && err.message ? err.message : 'Failed to load policies';
      setError(message);
      setAllPolicies([]);
    } finally {
      setLoading(false);
    }
  }, [loadRateLimitEvents, loadRateLimitSummary, refreshScopeContext]);

  const policies = useMemo(() => {
    let filtered = allPolicies;
    if (scopeFilter) {
      filtered = filtered.filter((policy) => policy.scope === scopeFilter);
    }
    if (resourceTypeFilter) {
      filtered = filtered.filter((policy) => policy.resource_type === resourceTypeFilter);
    }
    return filtered;
  }, [allPolicies, scopeFilter, resourceTypeFilter]);

  const doesPolicyMatchUserScope = useCallback((policy: ResourcePolicy, user: ScopeUser) => {
    const scopeId = policy.scope_id != null ? String(policy.scope_id).trim() : '';
    if (policy.scope === 'global') return true;
    if (!scopeId) return false;
    if (policy.scope === 'user') {
      return String(user.id) === scopeId;
    }
    if (policy.scope === 'org') {
      const orgIds = orgMembershipsByUserId[String(user.id)];
      return orgIds?.has(scopeId) ?? false;
    }
    if (policy.scope === 'role') {
      const normalizedScope = scopeId.toLowerCase();
      const roles = [user.role, ...(user.roles || [])]
        .filter((value): value is string => Boolean(value))
        .map((value) => value.trim().toLowerCase())
        .filter(Boolean);
      return roles.includes(normalizedScope);
    }
    return false;
  }, [orgMembershipsByUserId]);

  const getPolicyMatchReason = useCallback((policy: ResourcePolicy, user: ScopeUser) => {
    const scopeId = policy.scope_id != null ? String(policy.scope_id).trim() : '';
    if (policy.scope === 'global') {
      return 'Global scope matches all users.';
    }
    if (policy.scope === 'user') {
      return `User scope ${scopeId} matches user ${user.id}.`;
    }
    if (policy.scope === 'org') {
      return `Org scope ${scopeId} matches the user organization membership.`;
    }
    if (policy.scope === 'role') {
      return `Role scope ${scopeId} matches one of the user roles.`;
    }
    return 'Scope matched.';
  }, []);

  const getMatchingUsersForPolicy = useCallback((policy: ResourcePolicy): ScopeUser[] => {
    return scopeUsers.filter((user) => doesPolicyMatchUserScope(policy, user));
  }, [doesPolicyMatchUserScope, scopeUsers]);

  const audienceEstimates = useMemo(() => {
    const estimates: Record<string, { users: number; requests: number }> = {};
    for (const policy of allPolicies) {
      if (!POLICY_SCOPES.some(scope => scope === policy.scope)) continue;
      const users = getMatchingUsersForPolicy(policy);
      estimates[policy.id] = {
        users: users.length,
        requests: users.reduce((n, user) => n + (requests24hByUserId[user.id] || 0), 0),
      };
    }
    return estimates;
  }, [allPolicies, getMatchingUsersForPolicy, requests24hByUserId]);

  useEffect(() => {
    const controller = new AbortController();
    void loadPolicies(controller.signal);
    return () => controller.abort();
  }, [loadPolicies]);

  const handleRefresh = useCallback(() => {
    void loadPolicies();
  }, [loadPolicies]);

  const openEditor = (policy: ResourcePolicy | null) => {
    if (policyStore !== 'db') return;
    setEditingPolicy(policy);
    setPolicyId(policy?.id ?? '');
    setPolicyJson(JSON.stringify(policy?.payload ?? { requests: { rpm: 60 }, scopes: ['user'] }, null, 2));
    setFormError('');
    setShowForm(true);
  };

  const handleResolvePolicy = async () => {
    try {
      setResolutionLoading(true);
      setResolutionError('');
      setResolutionResult(null);

      const userIdValue = resolutionUserId.trim();
      if (!userIdValue) {
        setResolutionError('Enter a user ID to resolve policy scope.');
        return;
      }

      const normalizedUserValue = userIdValue.toLowerCase();
      const matchingSuggestion = userSuggestions.find(
        (entry) =>
          String(entry.id) === userIdValue ||
          entry.username?.toLowerCase() === normalizedUserValue
      );
      const resolvedUserId = matchingSuggestion ? String(matchingSuggestion.id) : userIdValue;
      const user = scopeUsers.find(
        (entry) =>
          String(entry.id) === resolvedUserId ||
          entry.username?.toLowerCase() === normalizedUserValue
      );
      if (!user) {
        setResolutionError(`User ${userIdValue} was not found in the current admin scope.`);
        return;
      }

      const matchingSteps = allPolicies
        .filter((policy) => policy.enabled)
        .filter((policy) => policyResourceMatches(policy, resolutionResourceType))
        .filter((policy) => doesPolicyMatchUserScope(policy, user))
        .map((policy) => ({
          policy,
          priority: getPolicyPriority(policy),
          reason: getPolicyMatchReason(policy, user),
        }))
        .sort((a, b) => {
          if (a.priority !== b.priority) return a.priority - b.priority;
          return a.policy.name.localeCompare(b.policy.name);
        });

      const winner = matchingSteps.length > 0
        ? [...matchingSteps].sort((a, b) => b.priority - a.priority)[0]
        : null;

      setResolutionResult({
        user,
        resourceType: resolutionResourceType,
        steps: matchingSteps,
        winner,
      });
    } finally {
      setResolutionLoading(false);
    }
  };

  const handleSavePolicy = async (event: React.FormEvent) => {
    event.preventDefault();
    if (formSaving || policyStore !== 'db') return;
    const id = policyId.trim();
    if (!id || id.includes('/')) {
      setFormError('Enter a policy ID without a slash.');
      return;
    }
    let payload: Record<string, unknown>;
    try {
      payload = JSON.parse(policyJson);
      if (!payload || Array.isArray(payload) || typeof payload !== 'object') throw new Error();
    } catch {
      setFormError('Enter a JSON object for the policy document.');
      return;
    }
    setFormSaving(true);
    setFormError('');
    try {
      const result = await api.updateResourceGovernorPolicy(id, editingPolicy?.version != null
        ? { mode: 'update', version: editingPolicy.version, payload }
        : { mode: 'create', payload });
      if (result.status !== 'ok' || result.policy_id !== id) throw new Error('The server did not confirm this policy.');
      setShowForm(false);
      await loadPolicies();
      success(editingPolicy ? 'Policy updated' : 'Policy created');
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to save policy.');
    } finally {
      setFormSaving(false);
    }
  };

  const handleDeletePolicy = async (policy: ResourcePolicy) => {
    if (policyStore !== 'db' || policy.version == null) return;
    const policyId = String(policy.id);
    if (deletingPolicyId === policyId) return;

    const approval = await confirm({
      title: `Delete policy "${policy.name}"?`,
      message: 'This will remove the resource governance policy. This action cannot be undone.',
      confirmText: 'Delete',
      variant: 'danger',
    });

    if (!approval) return;

    try {
      setDeletingPolicyId(policyId);
      const result = await api.deleteResourceGovernorPolicy(policyId, policy.version);
      if (result.deleted !== 1) throw new Error('The policy was no longer present. Refresh the list.');
      success('Policy deleted');
      await loadPolicies();
    } catch (err: unknown) {
      const message = err instanceof Error && err.message ? err.message : 'Failed to delete policy';
      showError(message);
    } finally {
      setDeletingPolicyId((prev) => (prev === policyId ? null : prev));
    }
  };

  const getScopeDisplay = (policy: ResourcePolicy) => {
    if (policy.scope === 'global') return 'Global';
    if (policy.scope === 'org') return `Org ${policy.scope_id}`;
    if (policy.scope === 'user') return `User ${policy.scope_id}`;
    if (policy.scope === 'role') return `Role ${policy.scope_id}`;
    return policy.scope;
  };

  const resolutionChainSummary = useMemo(() => {
    if (!resolutionResult || resolutionResult.steps.length === 0 || !resolutionResult.winner) return '';
    const chain = resolutionResult.steps
      .map((step) => {
        const scopeLabel = step.policy.scope.charAt(0).toUpperCase() + step.policy.scope.slice(1);
        return `${scopeLabel} policy "${step.policy.name}" (priority ${step.priority})`;
      })
      .join(' → ');
    return `${chain} → Highest declared priority: ${resolutionResult.winner.policy.name}`;
  }, [resolutionResult]);

  const rateLimitEventsSourceLabel = rateLimitEventsSource === 'endpoint'
    ? 'Endpoint data'
    : rateLimitEventsSource === 'metrics_text'
      ? 'Metrics counters'
      : 'Unavailable';

  return (
    <PermissionGuard variant="route" requireAuth role="admin">
      <ResponsiveLayout>
        <div className="flex flex-col gap-6 p-6">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-2xl font-bold flex items-center gap-2">
                <Gauge className="h-6 w-6" />
                Resource Governor
              </h1>
              <p className="text-muted-foreground">
                Manage rate limits and resource quotas for API operations.
              </p>
            </div>
            <div className="flex gap-2">
              <Button variant="outline" onClick={handleRefresh} disabled={loading}>
                <RefreshCw className={`mr-2 h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
                Refresh
              </Button>
              {policyStore === 'db' && <Button onClick={() => openEditor(null)}>
                <Plus className="mr-2 h-4 w-4" />
                New Policy
              </Button>}
            </div>
          </div>

          {error && (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          {scopeContextError && (
            <Alert>
              <AlertDescription>
                Scope context unavailable: {scopeContextError}
              </AlertDescription>
            </Alert>
          )}

          {policyStore === 'file' && <Alert><AlertDescription>The active policy file is read-only.</AlertDescription></Alert>}
          {showForm && policyStore === 'db' && (
            <Card>
              <CardHeader><CardTitle>{editingPolicy ? 'Edit Policy' : 'New Policy'}</CardTitle></CardHeader>
              <CardContent>
                <form onSubmit={handleSavePolicy} className="grid gap-4">
                  <div><Label htmlFor="policy-id">Policy ID</Label>
                    <Input id="policy-id" value={policyId} disabled={!!editingPolicy || formSaving}
                      onChange={event => setPolicyId(event.target.value)} required /></div>
                  <div><Label htmlFor="policy-document">Policy document (JSON)</Label>
                    <textarea id="policy-document" className="w-full rounded-md border p-2 font-mono text-sm"
                      rows={12} value={policyJson} disabled={formSaving} onChange={event => setPolicyJson(event.target.value)} /></div>
                  {formError && <p role="alert" className="text-destructive">{formError}</p>}
                  <div className="flex gap-2">
                    <Button type="submit" disabled={formSaving}>{editingPolicy ? 'Save Policy' : 'Create Policy'}</Button>
                    <Button type="button" variant="outline" disabled={formSaving} onClick={() => setShowForm(false)}>Cancel</Button>
                  </div>
                </form>
              </CardContent>
            </Card>
          )}

          <Card>
            <CardHeader>
              <CardTitle>Policy Audience Lookup</CardTitle>
              <CardDescription>
                Look up optional audience metadata by user and resource. Enforcement follows the configured route and tenant mappings.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4">
              <div className="grid gap-4 md:grid-cols-3">
                <div className="space-y-1">
                  <Label htmlFor="resolution-user-id">User</Label>
                  {scopeUsers.length > 0 ? (
                    <Select
                      id="resolution-user-id"
                      value={resolutionUserId}
                      onChange={(event) => setResolutionUserId(event.target.value)}
                    >
                      <option value="">Select a user...</option>
                      {scopeUsers.map((user) => (
                        <option key={user.id} value={String(user.id)}>
                          {user.username || user.email || `User ${user.id}`} (ID: {user.id})
                        </option>
                      ))}
                    </Select>
                  ) : (
                    <Input
                      id="resolution-user-id"
                      placeholder="e.g., 42"
                      value={resolutionUserId}
                      onChange={(event) => setResolutionUserId(event.target.value)}
                    />
                  )}
                </div>
                <div className="space-y-1">
                  <Label htmlFor="resolution-resource-type">Resource Type</Label>
                  <Select
                    id="resolution-resource-type"
                    value={resolutionResourceType}
                    onChange={(event) => setResolutionResourceType(event.target.value)}
                  >
                    {RESOURCE_TYPES.map((type) => (
                      <option key={type} value={type}>
                        {type.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="flex items-end">
                  <Button
                    type="button"
                    onClick={handleResolvePolicy}
                    loading={resolutionLoading}
                    loadingText="Resolving..."
                    disabled={scopeContextLoading}
                  >
                    Resolve Policy
                  </Button>
                </div>
              </div>

              {scopeContextLoading ? (
                <div className="text-sm text-muted-foreground">Loading scope context...</div>
              ) : null}

              {resolutionError ? (
                <Alert variant="destructive">
                  <AlertDescription>{resolutionError}</AlertDescription>
                </Alert>
              ) : null}

              {resolutionResult && resolutionResult.steps.length > 0 ? (
                <div className="grid gap-3">
                  <Alert>
                    <AlertDescription>{resolutionChainSummary}</AlertDescription>
                  </Alert>
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Policy</TableHead>
                        <TableHead>Scope</TableHead>
                        <TableHead>Priority</TableHead>
                        <TableHead>Reason</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {resolutionResult.steps.map((step, index) => {
                        const isWinner = resolutionResult.winner?.policy === step.policy;
                        return (
                          <TableRow key={`${step.policy.name}-${index}`}>
                            <TableCell className="font-medium">
                              {step.policy.name}
                              {isWinner ? (
                                <Badge variant="default" className="ml-2">Highest declared priority</Badge>
                              ) : null}
                            </TableCell>
                            <TableCell>{getScopeDisplay(step.policy)}</TableCell>
                            <TableCell>{step.priority}</TableCell>
                            <TableCell className="text-sm text-muted-foreground">{step.reason}</TableCell>
                          </TableRow>
                        );
                      })}
                    </TableBody>
                  </Table>
                </div>
              ) : null}

              {resolutionResult && resolutionResult.steps.length === 0 ? (
                <Alert>
                  <AlertDescription>
                    No declared policy audience matched user {resolutionResult.user.id} for resource type {resolutionResult.resourceType}.
                  </AlertDescription>
                </Alert>
              ) : null}
            </CardContent>
          </Card>

          {/* Rate Limit Analytics Summary */}
          {rateLimitSummary && (rateLimitSummary.total_throttle_events > 0 || rateLimitSummary.policy_headroom.length > 0) ? (
            <Card data-testid="rate-limit-analytics-card">
              <CardHeader>
                <CardTitle>Rate Limit Analytics</CardTitle>
                <CardDescription>
                  Throttle summary and policy utilization for the last {rateLimitSummary.period}.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid gap-4 md:grid-cols-3 mb-4">
                  <div className="rounded-lg bg-muted/50 p-4 text-center">
                    <div className="text-2xl font-bold tabular-nums" data-testid="total-throttle-events">
                      {rateLimitSummary.total_throttle_events}
                    </div>
                    <div className="text-sm text-muted-foreground">Total Throttle Events</div>
                  </div>
                  <div className="rounded-lg bg-muted/50 p-4 text-center">
                    <div className="text-2xl font-bold tabular-nums">
                      {rateLimitSummary.top_throttled_entities.length}
                    </div>
                    <div className="text-sm text-muted-foreground">Affected Entities</div>
                  </div>
                  <div className="rounded-lg bg-muted/50 p-4 text-center">
                    <div className="text-2xl font-bold tabular-nums">
                      {rateLimitSummary.policy_headroom.length}
                    </div>
                    <div className="text-sm text-muted-foreground">Active Policies</div>
                  </div>
                </div>

                {rateLimitSummary.top_throttled_entities.length > 0 ? (
                  <div className="mb-4">
                    <h4 className="text-sm font-medium mb-2">Top Throttled Entities</h4>
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Entity</TableHead>
                          <TableHead className="text-right">Rejections</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {rateLimitSummary.top_throttled_entities.slice(0, 5).map((entity, index) => (
                          <TableRow key={`${entity.entity}-${index}`}>
                            <TableCell className="font-medium">{entity.entity}</TableCell>
                            <TableCell className="text-right tabular-nums">{entity.rejections}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : null}

                {rateLimitSummary.policy_headroom.length > 0 ? (
                  <div>
                    <h4 className="text-sm font-medium mb-2">Policy Utilization</h4>
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Policy</TableHead>
                          <TableHead>Resource</TableHead>
                          <TableHead className="text-right">Denials</TableHead>
                          <TableHead className="text-right">Utilization</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {rateLimitSummary.policy_headroom.slice(0, 5).map((policy, index) => (
                          <TableRow key={`${policy.policy_id}-${index}`}>
                            <TableCell className="font-mono text-sm">{policy.policy_id}</TableCell>
                            <TableCell>
                              {policy.resource_type ? (
                                <Badge variant="outline">
                                  {policy.resource_type.replaceAll('_', ' ')}
                                </Badge>
                              ) : '--'}
                            </TableCell>
                            <TableCell className="text-right tabular-nums">{policy.total_denials}</TableCell>
                            <TableCell className="text-right tabular-nums">
                              <Badge variant={policy.utilization_pct > 50 ? 'destructive' : policy.utilization_pct > 20 ? 'secondary' : 'default'}>
                                {policy.utilization_pct.toFixed(1)}%
                              </Badge>
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : null}
              </CardContent>
            </Card>
          ) : rateLimitSummaryLoading ? (
            <Card>
              <CardContent className="py-6">
                <div className="text-sm text-muted-foreground text-center">Loading rate limit analytics...</div>
              </CardContent>
            </Card>
          ) : null}

          <Card>
            <CardHeader>
              <div className="flex items-center justify-between gap-3">
                <div>
                  <CardTitle>{rateLimitEventsSource === 'metrics_text' ? 'Rate Limit Counters' : 'Rate Limit Events'}</CardTitle>
                  <CardDescription>
                    {rateLimitEventsSource === 'metrics_text'
                      ? 'Cumulative rejection counts from the current metrics scrape. Counters reset with the reporting process.'
                      : `Rate-limit rejections by user/role and policy over the last ${USAGE_LOOKBACK_HOURS} hours.`}
                  </CardDescription>
                </div>
                <div className="flex items-center gap-2">
                  {!rateLimitEventsLoading && rateLimitEventsSource === 'endpoint' && rateLimitEvents.length > 0 ? (
                    <Badge variant="destructive" className="text-xs" data-testid="throttle-event-count">
                      {rateLimitEvents.reduce((sum, e) => sum + e.rejections, 0)} rejections
                    </Badge>
                  ) : null}
                  <Badge variant="outline" className="text-xs">
                    {rateLimitEventsSourceLabel}
                  </Badge>
                </div>
              </div>
              {!rateLimitEventsLoading && rateLimitEvents.length > 0 ? (
                <Link
                  href="/audit?action=rate_limit"
                  className="mt-1 inline-block text-xs text-primary hover:underline"
                  data-testid="throttle-audit-link"
                >
                  View in audit log
                </Link>
              ) : null}
            </CardHeader>
            <CardContent className="grid gap-4">
              {rateLimitEventsLoading ? (
                <div className="text-sm text-muted-foreground">Loading rate limit events...</div>
              ) : null}

              {rateLimitEventsError ? (
                <Alert variant="destructive">
                  <AlertDescription>{rateLimitEventsError}</AlertDescription>
                </Alert>
              ) : null}

              {!rateLimitEventsLoading && !rateLimitEventsError && rateLimitEvents.length === 0 ? (
                <div className="text-sm text-muted-foreground">
                  {rateLimitEventsSource === 'metrics_text' ? 'No rejection counters were reported.' : 'No rate limit rejections were found for the current data source.'}
                </div>
              ) : null}

              {!rateLimitEventsLoading && rateLimitEvents.length > 0 ? (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>User/Role</TableHead>
                      <TableHead>Policy</TableHead>
                      <TableHead className="text-right">{rateLimitEventsSource === 'metrics_text' ? 'Cumulative rejections' : 'Rejections (24h)'}</TableHead>
                      {rateLimitEventsSource === 'endpoint' && <TableHead>Last Rejection</TableHead>}
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {rateLimitEvents.map((event, index) => (
                      <TableRow key={`${event.actor}-${event.policy}-${index}`}>
                        <TableCell className="font-medium">{event.actor}</TableCell>
                        <TableCell>
                          <div>{event.policy}</div>
                          {(event.resourceType || event.reason) ? (
                            <div className="text-xs text-muted-foreground">
                              {[event.resourceType, event.reason].filter(Boolean).join(' • ')}
                            </div>
                          ) : null}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">{event.rejections}</TableCell>
                        {rateLimitEventsSource === 'endpoint' && (
                          <TableCell className="text-sm text-muted-foreground">{formatPolicyDate(event.lastRejectedAt)}</TableCell>
                        )}
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              ) : null}
            </CardContent>
          </Card>

          {/* Policies List */}
          <Card>
            <CardHeader>
              <CardTitle>Policies</CardTitle>
              <CardDescription>Active policy identifiers, configured limits and versions.</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4">
              <div className="grid gap-4 md:grid-cols-2">
                <div className="space-y-1">
                  <Label htmlFor="scope-filter">Filter by Scope</Label>
                  <Select
                    id="scope-filter"
                    value={scopeFilter}
                    onChange={(e) => setScopeFilter(e.target.value)}
                  >
                    <option value="">All Scopes</option>
                    {POLICY_SCOPES.map((scope) => (
                      <option key={scope} value={scope}>
                        {scope.charAt(0).toUpperCase() + scope.slice(1)}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="space-y-1">
                  <Label htmlFor="resource-filter">Filter by Resource Type</Label>
                  <Select
                    id="resource-filter"
                    value={resourceTypeFilter}
                    onChange={(e) => setResourceTypeFilter(e.target.value)}
                  >
                    <option value="">All Resources</option>
                    {RESOURCE_TYPES.map((type) => (
                      <option key={type} value={type}>
                        {type.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())}
                      </option>
                    ))}
                  </Select>
                </div>
              </div>

              {loading ? (
                <div className="py-8 text-center text-muted-foreground">Loading policies...</div>
              ) : policies.length === 0 ? (
                <div className="py-8 text-center text-muted-foreground">
                  No policies found.
                </div>
              ) : (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Policy ID</TableHead>
                      <TableHead>Limiter scopes</TableHead>
                      <TableHead>Estimated audience</TableHead>
                      <TableHead>Configuration</TableHead>
                      <TableHead>Version</TableHead>
                      <TableHead>Updated</TableHead>
                      <TableHead></TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {policies.map((policy) => {
                      const rowKey = policy.id;
                      const policyId = policy.id != null ? String(policy.id) : '';
                      const isDeleting = policyId !== '' && deletingPolicyId === policyId;
                      return (
                        <TableRow key={rowKey}>
                          <TableCell><code>{policy.id}</code>{policy.name !== policy.id && <div>{policy.name}</div>}</TableCell>
                          <TableCell>{Array.isArray(policy.payload.scopes) ? policy.payload.scopes.join(', ') : 'Default'}</TableCell>
                          <TableCell>{scopeContextLoading ? '…' : audienceEstimates[policy.id] ? (
                            <><span>{audienceEstimates[policy.id].users}</span> users, {audienceEstimates[policy.id].requests} requests in 24h</>
                          ) : 'Unmeasured'}</TableCell>
                          <TableCell>{configuredLimits(policy.payload)}
                            <details><summary>Policy document</summary><pre className="whitespace-pre-wrap">{JSON.stringify(policy.payload, null, 2)}</pre></details>
                          </TableCell>
                          <TableCell>{policy.version ?? `File snapshot ${snapshotVersion ?? 'unavailable'}`}</TableCell>
                          <TableCell className="text-sm text-muted-foreground">
                            {formatPolicyDate(policy.updated_at)}
                          </TableCell>
                          <TableCell>
                            {policyStore === 'db' && <div className="flex gap-1">
                              <Button
                                variant="ghost"
                                size="icon"
                                onClick={() => openEditor(policy)}
                                title="Edit policy"
                                aria-label={`Edit policy ${policy.name}`}
                              >
                                <Edit2 className="h-4 w-4" />
                              </Button>
                              <Button
                                variant="ghost"
                                size="icon"
                                onClick={() => handleDeletePolicy(policy)}
                                title={isDeleting ? 'Deleting policy' : 'Delete policy'}
                                aria-label={isDeleting ? 'Deleting policy' : 'Delete policy'}
                                disabled={isDeleting}
                                loading={isDeleting}
                              >
                                <Trash2 className="h-4 w-4" />
                              </Button>
                            </div>}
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
    </PermissionGuard>
  );
}
