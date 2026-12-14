'use client';

import { useCallback, useEffect, useState } from 'react';
import { PermissionGuard } from '@/components/PermissionGuard';
import { ResponsiveLayout } from '@/components/ResponsiveLayout';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { CardSkeleton } from '@/components/ui/skeleton';
import { Brain, DollarSign, Zap, Users, RefreshCw } from 'lucide-react';
import { AccessibleIconButton } from '@/components/ui/accessible-icon-button';
import { api } from '@/lib/api-client';
import { isConfiguredProvider, providerInventory } from '@/lib/provider-inventory';

function formatCompact(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

interface AgentUsage {
  agent_type: string;
  invocation_count: number;
  total_tokens: number;
  estimated_cost_usd: number | null;
}

export default function AIOverviewPage() {
  const [loading, setLoading] = useState(true);
  const [activeSessions, setActiveSessions] = useState<number | null>(null);
  const [providerNames, setProviderNames] = useState<string[] | null>(null);
  const [usage, setUsage] = useState<AgentUsage[] | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      // Fetch data from multiple endpoints in parallel
      const [sessionsResult, agentUsageResult, providersResult] = await Promise.allSettled([
        api.getACPSessions({ status: 'active' }),
        api.getACPAgentUsage(7),
        api.getLLMProviders(),
      ]);

      const sessionData = sessionsResult.status === 'fulfilled' ? sessionsResult.value as { total?: number } : null;
      setActiveSessions(sessionData?.total ?? null);
      setUsage(agentUsageResult.status === 'fulfilled' ? agentUsageResult.value.agents : null);
      const providers = providersResult.status === 'fulfilled' ? providerInventory(providersResult.value) : null;
      setProviderNames(providers ? providers.filter(isConfiguredProvider).map(provider => provider.name) : null);
    } catch (err) {
      console.error('Failed to load AI overview:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const pricedAgents = usage?.filter((agent): agent is AgentUsage & { estimated_cost_usd: number } =>
    agent.estimated_cost_usd != null
  ) ?? [];
  const topAgents = pricedAgents.sort((a, b) => b.estimated_cost_usd - a.estimated_cost_usd || a.agent_type.localeCompare(b.agent_type)).slice(0, 5);
  const incomplete = usage !== null && pricedAgents.length < usage.length;
  const totalCost = usage === null || incomplete ? null : pricedAgents.reduce((sum, agent) => sum + agent.estimated_cost_usd, 0);
  const totalTokens = usage?.reduce((sum, agent) => sum + agent.total_tokens, 0);

  return (
    <PermissionGuard variant="route" requireAuth role={['admin', 'super_admin', 'owner']}>
      <ResponsiveLayout>
        <div className="p-4 lg:p-8 space-y-6">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-3xl font-bold flex items-center gap-2">
                <Brain className="h-7 w-7" />
                AI Operations Overview
              </h1>
              <p className="text-muted-foreground">Cross-cutting view of AI spend, token consumption, and agent activity</p>
            </div>
            <AccessibleIconButton
              icon={RefreshCw}
              label="Refresh"
              variant="outline"
              onClick={() => loadData()}
              className={loading ? 'animate-spin' : ''}
            />
          </div>

          {loading ? (
            <div className="grid gap-4 md:grid-cols-4">
              <CardSkeleton />
              <CardSkeleton />
              <CardSkeleton />
              <CardSkeleton />
            </div>
          ) : (
            <>
              {/* Summary Cards */}
              <div className="grid gap-4 md:grid-cols-4">
                <Card>
                  <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                    <CardTitle className="text-sm font-medium">Total AI Spend (7d)</CardTitle>
                    <DollarSign className="h-4 w-4 text-muted-foreground" />
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">{totalCost === null ? 'Unavailable' : `$${totalCost.toFixed(2)}`}</div>
                    <p className="text-xs text-muted-foreground">{incomplete ? 'Incomplete pricing for one or more agents' : 'Estimated from agent sessions'}</p>
                  </CardContent>
                </Card>
                <Card>
                  <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                    <CardTitle className="text-sm font-medium">Tokens (7d)</CardTitle>
                    <Zap className="h-4 w-4 text-muted-foreground" />
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">{totalTokens === undefined ? 'Unavailable' : formatCompact(totalTokens)}</div>
                    <p className="text-xs text-muted-foreground">Across all agent types</p>
                  </CardContent>
                </Card>
                <Card>
                  <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                    <CardTitle className="text-sm font-medium">Active Sessions</CardTitle>
                    <Users className="h-4 w-4 text-muted-foreground" />
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">{activeSessions ?? 'Unavailable'}</div>
                    <p className="text-xs text-muted-foreground">ACP sessions right now</p>
                  </CardContent>
                </Card>
                <Card>
                  <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                    <CardTitle className="text-sm font-medium">Configured Providers</CardTitle>
                    <Brain className="h-4 w-4 text-muted-foreground" />
                  </CardHeader>
                  <CardContent>
                    <div className="text-2xl font-bold">{providerNames?.length ?? 'Unavailable'}</div>
                    <p className="text-xs text-muted-foreground">LLM providers configured</p>
                  </CardContent>
                </Card>
              </div>

              {/* Top Agents by Cost */}
              <Card>
                <CardHeader>
                  <CardTitle>Top Agents by Cost (7d)</CardTitle>
                  <CardDescription>Agent types with a known cost, ranked by estimated token spend</CardDescription>
                </CardHeader>
                <CardContent>
                  {topAgents.length === 0 ? (
                    <p className="text-sm text-muted-foreground">{usage === null ? 'Agent usage unavailable.' : usage.length ? 'No agents with known pricing.' : 'No agent usage recorded.'}</p>
                  ) : (
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Agent Type</TableHead>
                          <TableHead className="text-right">Invocations</TableHead>
                          <TableHead className="text-right">Tokens</TableHead>
                          <TableHead className="text-right">Est. Cost</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {topAgents.map((agent) => (
                          <TableRow key={agent.agent_type}>
                            <TableCell>
                              <Badge variant="outline">{agent.agent_type}</Badge>
                            </TableCell>
                            <TableCell className="text-right font-mono">{agent.invocation_count}</TableCell>
                            <TableCell className="text-right font-mono">{formatCompact(agent.total_tokens)}</TableCell>
                            <TableCell className="text-right font-mono">${agent.estimated_cost_usd.toFixed(2)}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  )}
                </CardContent>
              </Card>

              {/* Configured Providers */}
              <Card>
                <CardHeader>
                  <CardTitle>Configured Providers</CardTitle>
                  <CardDescription>Configured LLM providers enabled for this account</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="flex flex-wrap gap-2">
                    {providerNames?.map(name => (
                      <Badge key={name} variant="secondary" className="text-sm">{name}</Badge>
                    ))}
                    {providerNames === null && <p>Provider inventory unavailable.</p>}
                    {providerNames?.length === 0 && (
                      <p className="text-sm text-muted-foreground">No providers configured.</p>
                    )}
                  </div>
                </CardContent>
              </Card>
            </>
          )}
        </div>
      </ResponsiveLayout>
    </PermissionGuard>
  );
}
