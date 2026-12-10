'use client';

import { useCallback, useMemo, useState } from 'react';
import { RefreshCw } from 'lucide-react';

import { PermissionGuard, usePermissions } from '@/components/PermissionGuard';
import { useOrgContext } from '@/components/OrgContextSwitcher';
import { useResourceState, type LoadOptions } from '@/lib/use-resource-state';
import { ResponsiveLayout } from '@/components/ResponsiveLayout';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Label } from '@/components/ui/label';
import { Select } from '@/components/ui/select';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { formatLatency } from '@/lib/format';
import {
  getRouterAnalyticsAccess,
  getRouterAnalyticsConversations,
  getRouterAnalyticsLog,
  getRouterAnalyticsMeta,
  getRouterAnalyticsModels,
  getRouterAnalyticsNetwork,
  getRouterAnalyticsProviders,
  getRouterAnalyticsQuota,
  getRouterAnalyticsStatus,
  getRouterAnalyticsStatusBreakdowns,
} from '@/lib/router-analytics-client';
import type {
  RouterAnalyticsAccessResponse,
  RouterAnalyticsBreakdownRow,
  RouterAnalyticsBreakdownsResponse,
  RouterAnalyticsConversationsResponse,
  RouterAnalyticsLogResponse,
  RouterAnalyticsMetaResponse,
  RouterAnalyticsModelsResponse,
  RouterAnalyticsNetworkResponse,
  RouterAnalyticsProvidersResponse,
  RouterAnalyticsQuotaMetric,
  RouterAnalyticsQuotaResponse,
  RouterAnalyticsRange,
  RouterAnalyticsStatusResponse,
} from '@/lib/router-analytics-types';

type UsageTab = 'status' | 'quota' | 'providers' | 'access' | 'network' | 'models' | 'conversations' | 'log';

type UsageTabConfig = {
  value: UsageTab;
  label: string;
  implemented: boolean;
  tier: 'primary' | 'secondary';
};

const TABS: UsageTabConfig[] = [
  { value: 'status', label: 'Status', implemented: true, tier: 'primary' },
  { value: 'quota', label: 'Quota', implemented: true, tier: 'primary' },
  { value: 'models', label: 'Models', implemented: true, tier: 'primary' },
  { value: 'providers', label: 'Providers', implemented: true, tier: 'secondary' },
  { value: 'access', label: 'Access', implemented: true, tier: 'secondary' },
  { value: 'network', label: 'Network', implemented: true, tier: 'secondary' },
  { value: 'conversations', label: 'Conversations', implemented: true, tier: 'secondary' },
  { value: 'log', label: 'Log', implemented: true, tier: 'secondary' },
];

const RANGE_OPTIONS: RouterAnalyticsRange[] = ['realtime', '1h', '8h', '24h', '7d', '30d'];

type TimelineBucket = {
  ts: string;
  requests: number;
  totalTokens: number;
  topModel: string;
};

const formatNumber = (value?: number | null): string => {
  if (value === undefined || value === null || Number.isNaN(value)) return '—';
  return Number(value).toLocaleString();
};

const formatTokensPerSecond = (value?: number | null): string => {
  if (value === undefined || value === null || Number.isNaN(value)) return '—';
  return value.toFixed(2);
};

const formatPercent = (value?: number | null): string => {
  if (value === undefined || value === null || Number.isNaN(value)) return '—';
  return `${value.toFixed(1)}%`;
};

const formatQuotaMetric = (metric?: RouterAnalyticsQuotaMetric | null): string => {
  if (!metric) return '—';
  return `${formatNumber(metric.used)} / ${formatNumber(metric.limit)} (${formatPercent(metric.utilization_pct)})`;
};

const formatBucketTime = (value: string): string => {
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
};

const formatDateTime = (value?: string | null): string => {
  if (!value) return '—';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleString();
};

const renderTokenHeader = (shortLabel: string, fullLabel: string) => (
  <TableHead className="text-right" aria-label={fullLabel}>
    <abbr title={fullLabel}>{shortLabel}</abbr>
  </TableHead>
);

function BreakdownCard({ title, rows, keyLabel }: { title: string; rows: RouterAnalyticsBreakdownRow[]; keyLabel: string }) {
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-lg">{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>{keyLabel}</TableHead>
              <TableHead className="text-right">Requests</TableHead>
              {renderTokenHeader('PP', 'Prompt Tokens')}
              {renderTokenHeader('TG', 'Total Generated Tokens')}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.length === 0 ? (
              <TableRow>
                <TableCell colSpan={4} className="text-center text-muted-foreground">
                  No data
                </TableCell>
              </TableRow>
            ) : (
              rows.map((row) => (
                <TableRow key={`${title}-${row.key}`}>
                  <TableCell className="font-medium">{row.label || row.key}</TableCell>
                  <TableCell className="text-right">{formatNumber(row.requests)}</TableCell>
                  <TableCell className="text-right">{formatNumber(row.prompt_tokens)}</TableCell>
                  <TableCell className="text-right">{formatNumber(row.total_tokens)}</TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}

type PanelData = {
  status?: RouterAnalyticsStatusResponse;
  breakdowns?: RouterAnalyticsBreakdownsResponse;
  quota?: RouterAnalyticsQuotaResponse;
  providers?: RouterAnalyticsProvidersResponse;
  access?: RouterAnalyticsAccessResponse;
  network?: RouterAnalyticsNetworkResponse;
  models?: RouterAnalyticsModelsResponse;
  conversations?: RouterAnalyticsConversationsResponse;
  log?: RouterAnalyticsLogResponse;
};

export default function UsagePage() {
  const { selectedOrg } = useOrgContext();
  const { user } = usePermissions();
  const [activeTab, setActiveTab] = useState<UsageTab>('status');
  return (
    <PermissionGuard role="admin">
      <ResponsiveLayout>
        <ScopedUsage key={`${user?.id}:${selectedOrg?.id ?? 'all'}`} orgId={selectedOrg?.id}
          activeTab={activeTab} setActiveTab={setActiveTab} />
      </ResponsiveLayout>
    </PermissionGuard>
  );
}

function ScopedUsage({ orgId, activeTab, setActiveTab }: {
  orgId?: number; activeTab: UsageTab; setActiveTab: (tab: UsageTab) => void;
}) {
  const [range, setRange] = useState<RouterAnalyticsRange>('8h');
  const [provider, setProvider] = useState('');
  const [model, setModel] = useState('');
  const [tokenFilterValue, setTokenFilterValue] = useState('');

  const selectedTokenId = useMemo<number | undefined>(() => {
    const rawValue = tokenFilterValue && tokenFilterValue !== '__all__' ? tokenFilterValue : '';
    if (!rawValue) return undefined;
    const parsed = Number(rawValue);
    if (!Number.isInteger(parsed) || parsed <= 0) return undefined;
    return parsed;
  }, [tokenFilterValue]);

  const statusQuery = useMemo(
    () => ({
      range,
      orgId,
      provider: provider || undefined,
      model: model || undefined,
      tokenId: selectedTokenId,
    }),
    [orgId, range, provider, model, selectedTokenId]
  );

  const loadMetadata = useCallback((options?: LoadOptions) =>
    getRouterAnalyticsMeta({ orgId, signal: options?.signal }), [orgId]);
  const { value: metaPayload, error: metadataError, reload: reloadMetadata } =
    useResourceState<RouterAnalyticsMetaResponse | null>({ load: loadMetadata, initialValue: null });

  const loadPanel = useCallback(async (options?: LoadOptions): Promise<PanelData> => {
    const query = { ...statusQuery, signal: options?.signal };
    switch (activeTab) {
      case 'status': {
        const [status, breakdowns] = await Promise.all([
          getRouterAnalyticsStatus(query), getRouterAnalyticsStatusBreakdowns(query),
        ]);
        return { status, breakdowns };
      }
      case 'quota': return { quota: await getRouterAnalyticsQuota(query) };
      case 'providers': return { providers: await getRouterAnalyticsProviders(query) };
      case 'access': return { access: await getRouterAnalyticsAccess(query) };
      case 'network': return { network: await getRouterAnalyticsNetwork(query) };
      case 'models': return { models: await getRouterAnalyticsModels(query) };
      case 'conversations': return { conversations: await getRouterAnalyticsConversations(query) };
      case 'log': return { log: await getRouterAnalyticsLog(query) };
    }
  }, [activeTab, statusQuery]);
  const { value: panel, loading, error, reload } = useResourceState<PanelData>({
    load: loadPanel, initialValue: {}, defaultError: 'Failed to load router analytics usage data.',
  });
  const { status: statusPayload, breakdowns: breakdownsPayload, quota: quotaPayload,
    providers: providersPayload, access: accessPayload, network: networkPayload,
    models: modelsPayload, conversations: conversationsPayload, log: logPayload } = panel;

  const timelineBuckets = useMemo<TimelineBucket[]>(() => {
    if (!statusPayload?.series?.length) return [];

    const map = new Map<string, { requests: number; totalTokens: number; models: Map<string, number> }>();

    statusPayload.series.forEach((point) => {
      const ts = point.ts;
      const modelKey = point.model && point.model.trim().length > 0 ? point.model : 'unknown';
      const existing = map.get(ts) ?? { requests: 0, totalTokens: 0, models: new Map<string, number>() };
      existing.requests += Number(point.requests || 0);
      existing.totalTokens += Number(point.total_tokens || 0);
      existing.models.set(modelKey, (existing.models.get(modelKey) || 0) + Number(point.total_tokens || 0));
      map.set(ts, existing);
    });

    return [...map.entries()]
      .sort((a, b) => new Date(a[0]).getTime() - new Date(b[0]).getTime())
      .map(([ts, value]) => {
        let topModel = 'unknown';
        let topValue = -1;
        value.models.forEach((tokenCount, modelName) => {
          if (tokenCount > topValue) {
            topModel = modelName;
            topValue = tokenCount;
          }
        });

        return {
          ts,
          requests: value.requests,
          totalTokens: value.totalTokens,
          topModel,
        };
      });
  }, [statusPayload]);

  const maxTimelineTokens = useMemo(() => {
    if (!timelineBuckets.length) return 0;
    return Math.max(...timelineBuckets.map((bucket) => bucket.totalTokens));
  }, [timelineBuckets]);

  const currentTabLabel = useMemo(() => {
    return TABS.find((tab) => tab.value === activeTab)?.label || 'Tab';
  }, [activeTab]);

  return (
    <div className="space-y-6" data-testid="usage-router-analytics-page">
          <div className="rounded-lg border bg-card p-4">
            <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
              <div>
                <h1 className="text-2xl font-semibold">Usage Stats</h1>
                <p className="text-sm text-muted-foreground">
                  Router analytics overview for status operations.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
                <div className="space-y-1">
                  <Label htmlFor="usage-time-range">Time Range</Label>
                  <Select
                    id="usage-time-range"
                    aria-label="Time Range"
                    value={range}
                    onChange={(event) => setRange(event.target.value as RouterAnalyticsRange)}
                  >
                    {RANGE_OPTIONS.map((option) => (
                      <option key={option} value={option}>
                        {option}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="space-y-1">
                  <Label htmlFor="usage-provider-filter">Provider</Label>
                  <Select
                    id="usage-provider-filter"
                    aria-label="Provider"
                    value={provider || '__all__'}
                    onChange={(event) => setProvider(event.target.value === '__all__' ? '' : event.target.value)}
                  >
                    <option value="__all__">All providers</option>
                    {(metaPayload?.providers || []).map((entry) => (
                      <option key={entry.value} value={entry.value}>
                        {entry.label}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="space-y-1">
                  <Label htmlFor="usage-model-filter">Model</Label>
                  <Select
                    id="usage-model-filter"
                    aria-label="Model"
                    value={model || '__all__'}
                    onChange={(event) => setModel(event.target.value === '__all__' ? '' : event.target.value)}
                  >
                    <option value="__all__">All models</option>
                    {(metaPayload?.models || []).map((entry) => (
                      <option key={entry.value} value={entry.value}>
                        {entry.label}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="space-y-1">
                  <Label htmlFor="usage-token-filter">Token</Label>
                  <Select
                    id="usage-token-filter"
                    aria-label="Token"
                    value={tokenFilterValue || '__all__'}
                    onChange={(event) => setTokenFilterValue(event.target.value === '__all__' ? '' : event.target.value)}
                  >
                    <option value="__all__">All tokens</option>
                    {(metaPayload?.tokens || []).map((entry) => (
                      <option key={entry.value} value={entry.value}>
                        {entry.label}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="flex items-end">
                  <Button
                    type="button"
                    variant="outline"
                    className="w-full"
                    onClick={() => { void reload(); void reloadMetadata(); }}
                  >
                    <RefreshCw className="mr-2 h-4 w-4" />
                    Refresh
                  </Button>
                </div>
              </div>
            </div>
          </div>

          {metadataError && <Alert><AlertDescription>{metadataError}</AlertDescription></Alert>}
          <Tabs value={activeTab} onValueChange={(value) => setActiveTab(value as UsageTab)}>
            <TabsList className="h-auto w-full justify-start overflow-x-auto rounded-md border bg-muted/40 p-1">
              {TABS.map((tab, index) => {
                const prevTab = index > 0 ? TABS[index - 1] : null;
                const showSeparator = prevTab && prevTab.tier === 'primary' && tab.tier === 'secondary';
                return (
                  <span key={tab.value} className="contents">
                    {showSeparator && (
                      <span role="separator" className="mx-1 self-stretch w-px bg-border" aria-hidden="true" />
                    )}
                    <TabsTrigger value={tab.value} className="relative min-w-fit px-3 py-2">
                      {tab.label}
                      {!tab.implemented && (
                        <Badge variant="secondary" className="ml-2 text-[10px]">
                          Soon
                        </Badge>
                      )}
                    </TabsTrigger>
                  </span>
                );
              })}
            </TabsList>

            <TabsContent value="status" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Requests</CardDescription>
                    <CardTitle>{formatNumber(statusPayload?.kpis.requests)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Prompt / Generated</CardDescription>
                    <CardTitle>
                      {formatNumber(statusPayload?.kpis.prompt_tokens)} / {formatNumber(statusPayload?.kpis.generated_tokens)}
                    </CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Avg latency ms</CardDescription>
                    <CardTitle>{formatLatency(statusPayload?.kpis.avg_latency_ms, { fallback: '—', precision: 1 })}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Avg gen tok/s</CardDescription>
                    <CardTitle>{formatTokensPerSecond(statusPayload?.kpis.avg_gen_toks_per_s)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              <Card>
                <CardHeader>
                  <CardTitle>Usage by model (tokens / bucket)</CardTitle>
                  <CardDescription>
                    Providers available: {statusPayload?.providers_available ?? 0} • Online: {statusPayload?.providers_online ?? 0}
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  {loading ? (
                    <p className="text-sm text-muted-foreground">Loading status timeline...</p>
                  ) : timelineBuckets.length === 0 ? (
                    <p className="text-sm text-muted-foreground">No usage data in this window.</p>
                  ) : (
                    <div className="space-y-3">
                      {timelineBuckets.map((bucket) => {
                        const widthPercent = maxTimelineTokens > 0
                          ? Math.max(6, Math.round((bucket.totalTokens / maxTimelineTokens) * 100))
                          : 0;
                        return (
                          <div key={bucket.ts} className="space-y-1">
                            <div className="flex items-center justify-between text-xs text-muted-foreground">
                              <span>{formatBucketTime(bucket.ts)}</span>
                              <span>{bucket.topModel}</span>
                            </div>
                            <div className="h-2 rounded bg-muted">
                              <div className="h-2 rounded bg-blue-500" style={{ width: `${widthPercent}%` }} />
                            </div>
                            <div className="text-xs text-muted-foreground">
                              {formatNumber(bucket.totalTokens)} tokens • {formatNumber(bucket.requests)} requests
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </CardContent>
              </Card>

              <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                <BreakdownCard title="Providers" rows={breakdownsPayload?.providers || []} keyLabel="Provider" />
                <BreakdownCard title="Models" rows={breakdownsPayload?.models || []} keyLabel="Model" />
                <BreakdownCard title="Token Names" rows={breakdownsPayload?.token_names || []} keyLabel="Token Name" />
                <BreakdownCard title="Remote IPs" rows={breakdownsPayload?.remote_ips || []} keyLabel="Remote IP" />
                <BreakdownCard title="User Agents" rows={breakdownsPayload?.user_agents || []} keyLabel="User-Agent" />
              </div>
            </TabsContent>

            <TabsContent value="quota" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Keys tracked</CardDescription>
                    <CardTitle>{formatNumber(quotaPayload?.summary.keys_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Keys over budget</CardDescription>
                    <CardTitle>{formatNumber(quotaPayload?.summary.keys_over_budget)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Budgeted keys</CardDescription>
                    <CardTitle>{formatNumber(quotaPayload?.summary.budgeted_keys)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              <Card>
                <CardHeader>
                  <CardTitle>Quota utilization</CardTitle>
                  <CardDescription>Day and 30-day budget usage for active keys in the selected filter window.</CardDescription>
                </CardHeader>
                <CardContent>
                  {loading ? (
                    <p className="text-sm text-muted-foreground">Loading quota data...</p>
                  ) : (quotaPayload?.items.length || 0) === 0 ? (
                    <p className="text-sm text-muted-foreground">No quota-linked key usage in this window.</p>
                  ) : (
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Token</TableHead>
                          <TableHead className="text-right">Requests</TableHead>
                          <TableHead className="text-right">Tokens</TableHead>
                          <TableHead className="text-right">Cost USD</TableHead>
                          <TableHead className="text-right">Day Tokens</TableHead>
                          <TableHead className="text-right">30d Tokens</TableHead>
                          <TableHead className="text-right">Day USD</TableHead>
                          <TableHead className="text-right">30d USD</TableHead>
                          <TableHead className="text-right">Status</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {(quotaPayload?.items || []).map((row) => (
                          <TableRow key={`quota-${row.key_id}`}>
                            <TableCell className="font-medium">{row.token_name}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.requests)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_cost_usd)}</TableCell>
                            <TableCell className="text-right">{formatQuotaMetric(row.day_tokens)}</TableCell>
                            <TableCell className="text-right">{formatQuotaMetric(row.month_tokens)}</TableCell>
                            <TableCell className="text-right">{formatQuotaMetric(row.day_usd)}</TableCell>
                            <TableCell className="text-right">{formatQuotaMetric(row.month_usd)}</TableCell>
                            <TableCell className="text-right">
                              {row.over_budget ? (
                                <Badge variant="destructive">Exceeded</Badge>
                              ) : (
                                <Badge variant="secondary">OK</Badge>
                              )}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  )}
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="providers" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Total providers</CardDescription>
                    <CardTitle>{formatNumber(providersPayload?.summary.providers_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Providers online</CardDescription>
                    <CardTitle>{formatNumber(providersPayload?.summary.providers_online)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Failover events</CardDescription>
                    <CardTitle>{formatNumber(providersPayload?.summary.failover_events)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              <Card>
                <CardHeader>
                  <CardTitle>Provider health and load</CardTitle>
                  <CardDescription>Request volume, latency, and success rate by provider in the selected window.</CardDescription>
                </CardHeader>
                <CardContent>
                  {loading ? (
                    <p className="text-sm text-muted-foreground">Loading provider analytics...</p>
                  ) : (providersPayload?.items.length || 0) === 0 ? (
                    <p className="text-sm text-muted-foreground">No provider usage in this window.</p>
                  ) : (
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Provider</TableHead>
                          <TableHead className="text-right">Requests</TableHead>
                          {renderTokenHeader('PP', 'Prompt Tokens')}
                          {renderTokenHeader('TG', 'Total Generated Tokens')}
                          <TableHead className="text-right">Cost USD</TableHead>
                          <TableHead className="text-right">Latency ms</TableHead>
                          <TableHead className="text-right">Errors</TableHead>
                          <TableHead className="text-right">Success</TableHead>
                          <TableHead className="text-right">Status</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {(providersPayload?.items || []).map((row) => (
                          <TableRow key={`providers-${row.provider}`}>
                            <TableCell className="font-medium">{row.provider}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.requests)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.prompt_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_cost_usd)}</TableCell>
                            <TableCell className="text-right">{formatLatency(row.avg_latency_ms, { fallback: '—', precision: 1 })}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.errors)}</TableCell>
                            <TableCell className="text-right">{formatPercent(row.success_rate_pct)}</TableCell>
                            <TableCell className="text-right">
                              {row.online ? (
                                <Badge variant="secondary">Online</Badge>
                              ) : (
                                <Badge variant="destructive">Offline</Badge>
                              )}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  )}
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="access" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Token names</CardDescription>
                    <CardTitle>{formatNumber(accessPayload?.summary.token_names_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Remote IPs</CardDescription>
                    <CardTitle>{formatNumber(accessPayload?.summary.remote_ips_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>User agents</CardDescription>
                    <CardTitle>{formatNumber(accessPayload?.summary.user_agents_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Anonymous requests</CardDescription>
                    <CardTitle>{formatNumber(accessPayload?.summary.anonymous_requests)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              {loading ? (
                <Card>
                  <CardContent className="pt-6">
                    <p className="text-sm text-muted-foreground">Loading access analytics...</p>
                  </CardContent>
                </Card>
              ) : (
                <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                  <BreakdownCard title="Token Names (Access)" rows={accessPayload?.token_names || []} keyLabel="Token Name" />
                  <BreakdownCard title="Remote IPs (Access)" rows={accessPayload?.remote_ips || []} keyLabel="Remote IP" />
                  <BreakdownCard title="User Agents (Access)" rows={accessPayload?.user_agents || []} keyLabel="User-Agent" />
                </div>
              )}
            </TabsContent>

            <TabsContent value="network" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Remote IPs</CardDescription>
                    <CardTitle>{formatNumber(networkPayload?.summary.remote_ips_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Endpoints</CardDescription>
                    <CardTitle>{formatNumber(networkPayload?.summary.endpoints_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Operations</CardDescription>
                    <CardTitle>{formatNumber(networkPayload?.summary.operations_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Error requests</CardDescription>
                    <CardTitle>{formatNumber(networkPayload?.summary.error_requests)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              {loading ? (
                <Card>
                  <CardContent className="pt-6">
                    <p className="text-sm text-muted-foreground">Loading network analytics...</p>
                  </CardContent>
                </Card>
              ) : (
                <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                  <BreakdownCard title="Remote IPs (Network)" rows={networkPayload?.remote_ips || []} keyLabel="Remote IP" />
                  <BreakdownCard title="Endpoints (Network)" rows={networkPayload?.endpoints || []} keyLabel="Endpoint" />
                  <BreakdownCard title="Operations (Network)" rows={networkPayload?.operations || []} keyLabel="Operation" />
                </div>
              )}
            </TabsContent>

            <TabsContent value="models" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Total models</CardDescription>
                    <CardTitle>{formatNumber(modelsPayload?.summary.models_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Models online</CardDescription>
                    <CardTitle>{formatNumber(modelsPayload?.summary.models_online)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Providers covered</CardDescription>
                    <CardTitle>{formatNumber(modelsPayload?.summary.providers_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Error requests</CardDescription>
                    <CardTitle>{formatNumber(modelsPayload?.summary.error_requests)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              <Card>
                <CardHeader>
                  <CardTitle>Model health and load</CardTitle>
                  <CardDescription>Request volume and quality metrics by model/provider pair.</CardDescription>
                </CardHeader>
                <CardContent>
                  {loading ? (
                    <p className="text-sm text-muted-foreground">Loading model analytics...</p>
                  ) : (modelsPayload?.items.length || 0) === 0 ? (
                    <p className="text-sm text-muted-foreground">No model usage in this window.</p>
                  ) : (
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Model</TableHead>
                          <TableHead>Provider</TableHead>
                          <TableHead className="text-right">Requests</TableHead>
                          {renderTokenHeader('PP', 'Prompt Tokens')}
                          {renderTokenHeader('TG', 'Total Generated Tokens')}
                          <TableHead className="text-right">Cost USD</TableHead>
                          <TableHead className="text-right">Latency ms</TableHead>
                          <TableHead className="text-right">Errors</TableHead>
                          <TableHead className="text-right">Success</TableHead>
                          <TableHead className="text-right">Status</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {(modelsPayload?.items || []).map((row) => (
                          <TableRow key={`models-${row.provider}-${row.model}`}>
                            <TableCell className="font-medium">{row.model}</TableCell>
                            <TableCell>{row.provider}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.requests)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.prompt_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_cost_usd)}</TableCell>
                            <TableCell className="text-right">{formatLatency(row.avg_latency_ms, { fallback: '—', precision: 1 })}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.errors)}</TableCell>
                            <TableCell className="text-right">{formatPercent(row.success_rate_pct)}</TableCell>
                            <TableCell className="text-right">
                              {row.online ? (
                                <Badge variant="secondary">Online</Badge>
                              ) : (
                                <Badge variant="destructive">Offline</Badge>
                              )}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  )}
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="conversations" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Total conversations</CardDescription>
                    <CardTitle>{formatNumber(conversationsPayload?.summary.conversations_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Active conversations</CardDescription>
                    <CardTitle>{formatNumber(conversationsPayload?.summary.active_conversations)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Avg requests/conversation</CardDescription>
                    <CardTitle>{formatNumber(conversationsPayload?.summary.avg_requests_per_conversation)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Error requests</CardDescription>
                    <CardTitle>{formatNumber(conversationsPayload?.summary.error_requests)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              <Card>
                <CardHeader>
                  <CardTitle>Conversation activity</CardTitle>
                  <CardDescription>Per-conversation request volume and health in the selected filter window.</CardDescription>
                </CardHeader>
                <CardContent>
                  {loading ? (
                    <p className="text-sm text-muted-foreground">Loading conversation analytics...</p>
                  ) : (conversationsPayload?.items.length || 0) === 0 ? (
                    <p className="text-sm text-muted-foreground">No conversation activity in this window.</p>
                  ) : (
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Conversation</TableHead>
                          <TableHead className="text-right">Requests</TableHead>
                          {renderTokenHeader('PP', 'Prompt Tokens')}
                          {renderTokenHeader('TG', 'Total Generated Tokens')}
                          <TableHead className="text-right">Cost USD</TableHead>
                          <TableHead className="text-right">Latency ms</TableHead>
                          <TableHead className="text-right">Errors</TableHead>
                          <TableHead className="text-right">Success</TableHead>
                          <TableHead className="text-right">Last Seen</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {(conversationsPayload?.items || []).map((row) => (
                          <TableRow key={`conversations-${row.conversation_id}`}>
                            <TableCell className="font-medium">{row.conversation_id}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.requests)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.prompt_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_cost_usd)}</TableCell>
                            <TableCell className="text-right">{formatLatency(row.avg_latency_ms, { fallback: '—', precision: 1 })}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.errors)}</TableCell>
                            <TableCell className="text-right">{formatPercent(row.success_rate_pct)}</TableCell>
                            <TableCell className="text-right">{formatDateTime(row.last_seen_at)}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  )}
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="log" className="space-y-4">
              {error && (
                <Alert variant="destructive">
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Requests in window</CardDescription>
                    <CardTitle>{formatNumber(logPayload?.summary.requests_total)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Error requests</CardDescription>
                    <CardTitle>{formatNumber(logPayload?.summary.error_requests)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Estimated requests</CardDescription>
                    <CardTitle>{formatNumber(logPayload?.summary.estimated_requests)}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Distinct request IDs</CardDescription>
                    <CardTitle>{formatNumber(logPayload?.summary.request_ids_total)}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              <Card>
                <CardHeader>
                  <CardTitle>Request log</CardTitle>
                  <CardDescription>Recent router usage entries matching current filters.</CardDescription>
                </CardHeader>
                <CardContent>
                  {loading ? (
                    <p className="text-sm text-muted-foreground">Loading request log...</p>
                  ) : (logPayload?.items.length || 0) === 0 ? (
                    <p className="text-sm text-muted-foreground">No requests in this window.</p>
                  ) : (
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Time</TableHead>
                          <TableHead>Req ID</TableHead>
                          <TableHead>Provider / Model</TableHead>
                          <TableHead className="text-right">Status</TableHead>
                          <TableHead className="text-right">Latency ms</TableHead>
                          <TableHead className="text-right">Tokens</TableHead>
                          <TableHead className="text-right">Cost USD</TableHead>
                          <TableHead className="text-right">Estimated</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {(logPayload?.items || []).map((row) => (
                          <TableRow key={`log-${row.ts}-${row.request_id || 'unknown'}`}>
                            <TableCell>{formatDateTime(row.ts)}</TableCell>
                            <TableCell className="font-mono text-xs">{row.request_id || '—'}</TableCell>
                            <TableCell className="text-sm">
                              <div className="font-medium">{row.provider}</div>
                              <div className="text-muted-foreground">{row.model}</div>
                            </TableCell>
                            <TableCell className="text-right">{row.status ?? '—'}</TableCell>
                            <TableCell className="text-right">{formatLatency(row.latency_ms, { fallback: '—', precision: 1 })}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_tokens)}</TableCell>
                            <TableCell className="text-right">{formatNumber(row.total_cost_usd)}</TableCell>
                            <TableCell className="text-right">
                              {row.estimated ? (
                                <Badge variant="secondary">Yes</Badge>
                              ) : (
                                <Badge variant="outline">No</Badge>
                              )}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  )}
                </CardContent>
              </Card>
            </TabsContent>

            {TABS.filter((tab) => !tab.implemented).map((tab) => (
              <TabsContent key={tab.value} value={tab.value}>
                <Card>
                  <CardHeader>
                    <CardTitle>{tab.label}</CardTitle>
                    <CardDescription>{tab.label} tab is coming soon.</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <p className="text-sm text-muted-foreground">
                      {currentTabLabel} will be delivered as part of the router analytics staged rollout.
                    </p>
                  </CardContent>
                </Card>
              </TabsContent>
            ))}
          </Tabs>
        </div>
  );
}
