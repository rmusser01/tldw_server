import { bgRequest } from "@/services/background-proxy"
import { requestScopeFields, type ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { workspaceApiMethods } from "@/services/tldw/domains/workspace-api"
import type { RadarOutcome, RadarSelection } from "@/types/research-radar"

export async function getRadarDestinations(signal: AbortSignal) {
  const { resolveServicePromptScope } = await import("@/services/service-prompts")
  const scope = await resolveServicePromptScope({ signal })
  const { items } = await workspaceApiMethods.listWorkspaces({ signal, requestScope: scope })
  return {
    scope,
    workspaces: items.filter(w => w.workspace_profile === "research" && !w.deleted && !w.archived)
  }
}

export async function importRadarPapers(
  scope: ServicePromptRequestScope,
  workspaceId: string,
  download: boolean,
  selections: RadarSelection[]
) {
  const { outcomes } = await bgRequest<{ outcomes: RadarOutcome[] }>({
    ...requestScopeFields(scope),
    path: "/api/v1/watchlists/academic/handoff",
    method: "POST",
    timeoutMs: 600000,
    body: {
      workspace_id: workspaceId,
      confirm_full_text: download,
      selections: selections.map(({ match_id, observation_id }) => ({ match_id, observation_id }))
    }
  })
  if (outcomes.length !== selections.length || outcomes.some((item, index) =>
    item.match_id !== selections[index].match_id || item.observation_id !== selections[index].observation_id
  )) throw new Error("Unexpected Radar handoff response")
  return outcomes
}

/** Rebuild the path from the confirmed version, never follow an arbitrary response URL. */
export async function getRadarObservation(scope: ServicePromptRequestScope, row: RadarSelection, signal: AbortSignal) {
  const data = await bgRequest<{ id: string; record: { title: string; abstract?: string | null; url?: string | null } }>({
    ...requestScopeFields(scope),
    path: `/api/v1/watchlists/academic/matches/${encodeURIComponent(row.match_id)}/observations/${encodeURIComponent(row.observation_id)}`,
    method: "GET",
    abortSignal: signal
  })
  if (data.id !== row.observation_id) throw new Error("Unexpected Radar observation")
  return data.record
}
