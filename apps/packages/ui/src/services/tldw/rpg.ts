import { bgRequest } from "@/services/background-proxy"
import type { ClientPathRuntimeWithQuery } from "./openapi-guard"
import { tldwClient } from "./TldwApiClient"

export type CustomDefinition = {
  name: string
  version: number
  dice: string
  attributes: string[]
  comparison: "at_least" | "at_most"
}
export type PartyMember = {
  user_id: number
  role: "spectator" | "player"
  actor_ids: string[]
}
export type PartyRoster = {
  owner_id: number
  session_id: number
  version: number
  members: PartyMember[]
}
export type BoardToken = {
  actor_id: string
  label: string
  x: number
  y: number
  hidden: boolean
}
export type SceneBoard = {
  board_id: string
  name: string
  width: number
  height: number
  terrain: string[]
  tokens: BoardToken[]
}
export type Atlas = {
  atlas_id: string
  terrain: string[]
  position: { x: number; y: number }
  cost: number
  marks: Record<
    string,
    { x: number; y: number; label: string; note: string; public?: boolean }
  >
  route: { x: number; y: number }[]
}
export type PartyView = {
  tactical?: boolean
  atlas?: Atlas
  adventure?: { kind: string; line: number; text: string }[]
  board?: SceneBoard | null
  owner_id: number
  session_id: number
  role: "spectator" | "player"
  actor_ids: string[]
  actors: Record<string, { name: string }>
  messages: { actor_id: string; text: string; message_id: string }[]
  last_event_sequence: number
  round: number | null
  current: string | null
}
export type GenerationKind = "narration" | "extraction" | "imagery" | "voice"
export type GenerationConfig = {
  budget_cents: number | null
  extraction_model: string
  image_backend: string
  transcription_model: string
  speech_model: string
  rates: Record<GenerationKind, number>
}
export type GenerationUsage = Partial<
  Record<
    GenerationKind,
    { requests: number; estimated_cents: number; last_model: string }
  >
>
export type RpgCampaign = {
  generation?: { config: GenerationConfig; usage: GenerationUsage } | null
  custom_rules?: CustomDefinition | null
  id: number
  title: string
  description?: string | null
  default_adapter_key: string
  version: number
  status: string
}
export type RpgSessionSummary = {
  id: number
  title: string
  campaign_id: number
  adapter_key: string
  status: string
  version: number
  current_snapshot_version: number
  last_event_sequence: number
  pending_proposal_count: number
}
export type RpgSession = RpgSessionSummary & {
  linked_chat_id: string | number | null
  custom_rules?: CustomDefinition | null
}
export type RpgEvent = {
  event_type: string
  event_payload: Record<string, unknown>
}
export type RpgLogEntry = RpgEvent & {
  sequence_number: number
  source_type: string
}
export type RpgProposal = {
  id: number
  base_event_sequence: number
  proposed_events: RpgEvent[]
  source_type: string
  rationale: string | null
}
export type RpgSnapshot = {
  diagnostics?: {
    continued_from?: { session_id: number; snapshot_version: number }
    branched_from?: {
      session_id: number
      snapshot_version: number
      last_event_sequence: number
      linked_chat_id_at_checkpoint?: string | number | null
      linked_chat_id_at_branch?: string | number | null
    }
  }
  snapshot_version: number
  last_event_sequence: number
  snapshot: Record<string, unknown>
}
export type RpgPage<T> = { items: T[]; total_count: number }
type Rule = {
  text: string
  citation: {
    source_title: string
    source_url: string | null
    snippet_id: string
  }
}
type Check = { check_label: string } & (
  | ({ actor_id: string; attribute: string } & (
      | { dc: number }
      | { ladder_target: number }
    ))
  | { dc: number; modifier: number }
  | { ladder_target: number; skill_bonus: number }
)
export type OracleInput =
  | { kind: "question"; prompt: string; chance: number; chaos: number }
  | { kind: "scene"; chaos: number }
  | { kind: "table"; entries: string[] }
type RecordedRoll = { roll_id?: string; result: Record<string, unknown> }

function read<T>(path: ClientPathRuntimeWithQuery, abortSignal: AbortSignal) {
  return bgRequest<T>({ path, method: "GET", abortSignal })
}

function write<T>(
  path: ClientPathRuntimeWithQuery,
  key: string,
  body: object,
  method: "POST" | "PATCH" = "POST"
) {
  return bgRequest<T>({
    path,
    method,
    headers: { "Content-Type": "application/json", "Idempotency-Key": key },
    body
  })
}

export const rpg = {
  previewAdventure: (sid: number, source: number, signal: AbortSignal) =>
    read<{
      revision: string
      sections: { index: number; kind: string; text: string; line: number }[]
    }>(
      `/api/v1/rpg/sessions/${sid}/adventure/preview?media_id=${source}`,
      signal
    ),
  publishAdventure: (
    key: string,
    session: RpgSession,
    media_id: number,
    revision: string,
    sections: { index: number; visibility: string }[]
  ) =>
    write(`/api/v1/rpg/sessions/${session.id}/adventure`, key, {
      media_id,
      revision,
      sections,
      expected_last_event_sequence: session.last_event_sequence
    }),
  party: (id: number, signal: AbortSignal) =>
    read<PartyRoster>(`/api/v1/rpg/sessions/${id}/party`, signal),
  grant: (
    key: string,
    roster: PartyRoster,
    userId: number,
    role: PartyMember["role"] | "revoke",
    actorIds: string[]
  ) =>
    write<PartyRoster>(`/api/v1/rpg/sessions/${roster.session_id}/party`, key, {
      expected_version: roster.version,
      user_id: userId,
      role,
      actor_ids: actorIds
    }),
  shared: (owner: number, id: number, signal: AbortSignal) =>
    read<PartyView>(`/api/v1/rpg/shared/${owner}/sessions/${id}`, signal),
  move: (key: string, view: PartyView, actorId: string, x: number, y: number) =>
    write(
      `/api/v1/rpg/shared/${view.owner_id}/sessions/${view.session_id}/moves`,
      key,
      {
        board_id: view.board?.board_id,
        actor_id: actorId,
        x,
        y,
        expected_last_event_sequence: view.last_event_sequence
      }
    ),
  action: (key: string, view: PartyView, actorId: string, text: string) =>
    write<{ sequence_number: number }>(
      `/api/v1/rpg/shared/${view.owner_id}/sessions/${view.session_id}/actions`,
      key,
      {
        actor_id: actorId,
        text,
        expected_last_event_sequence: view.last_event_sequence
      }
    ),
  adapters: (signal: AbortSignal) =>
    read<{ adapters: { adapter_key: string; display_name: string }[] }>(
      "/api/v1/rpg/rules/adapters",
      signal
    ),
  campaigns: (offset: number, signal: AbortSignal) =>
    read<RpgPage<RpgCampaign>>(
      `/api/v1/rpg/campaigns?limit=50&offset=${offset}`,
      signal
    ),
  createCampaign: (key: string, title: string, adapter: string) =>
    write<RpgCampaign>("/api/v1/rpg/campaigns", key, {
      title,
      default_adapter_key: adapter
    }),
  updateGeneration: (
    key: string,
    campaign: RpgCampaign,
    change:
      | { generation_config: GenerationConfig }
      | { generation_request: { kind: GenerationKind; model: string } },
    signal?: AbortSignal
  ) =>
    bgRequest<RpgCampaign>({
      path: `/api/v1/rpg/campaigns/${campaign.id}`,
      method: "PATCH",
      headers: { "Content-Type": "application/json", "Idempotency-Key": key },
      body: { ...change, expected_version: campaign.version },
      abortSignal: signal
    }),
  configure: (
    key: string,
    campaign: RpgCampaign,
    config: CustomDefinition | null
  ) =>
    write<RpgCampaign>(
      `/api/v1/rpg/campaigns/${campaign.id}`,
      key,
      { custom_rules: config, expected_version: campaign.version },
      "PATCH"
    ),
  toggleCampaign: (key: string, campaign: RpgCampaign) =>
    write<RpgCampaign>(
      `/api/v1/rpg/campaigns/${campaign.id}`,
      key,
      {
        status: campaign.status === "active" ? "archived" : "active",
        expected_version: campaign.version
      },
      "PATCH"
    ),
  sessions: (campaignId: number, offset: number, signal: AbortSignal) =>
    read<RpgPage<RpgSessionSummary>>(
      `/api/v1/rpg/campaigns/${campaignId}/sessions?limit=50&offset=${offset}`,
      signal
    ),
  createSession: (
    key: string,
    campaign: RpgCampaign,
    title: string,
    source?: RpgSession,
    branchVersion?: number
  ) =>
    write<RpgSessionSummary>(
      `/api/v1/rpg/campaigns/${campaign.id}/sessions`,
      key,
      {
        title,
        adapter_key: source?.adapter_key ?? campaign.default_adapter_key,
        ...(source
          ? {
              [branchVersion === undefined ? "continue_from" : "branch_from"]: {
                session_id: source.id,
                expected_snapshot_version:
                  branchVersion ?? source.current_snapshot_version
              }
            }
          : {})
      }
    ),
  session: (id: number, signal: AbortSignal) =>
    read<RpgSession>(`/api/v1/rpg/sessions/${id}`, signal),
  updateSession: (
    key: string,
    session: RpgSession,
    patch: { status: "active" | "archived" } | { linked_chat_id: string | null }
  ) =>
    write<RpgSession>(
      `/api/v1/rpg/sessions/${session.id}`,
      key,
      { ...patch, expected_version: session.version },
      "PATCH"
    ),
  snapshot: (id: number, version: number, signal: AbortSignal) =>
    read<RpgSnapshot>(
      `/api/v1/rpg/sessions/${id}/snapshot?version=${version}`,
      signal
    ),
  recap: (id: number, start: number, end: number, signal: AbortSignal) =>
    read<{
      source_session_id: number
      start: number
      end: number
      text: string
      base_event_sequence: number
    }>(`/api/v1/rpg/sessions/${id}/recap?start=${start}&end=${end}`, signal),
  events: (id: number, after: number, limit: number, signal: AbortSignal) =>
    read<{ items: RpgLogEntry[] }>(
      `/api/v1/rpg/sessions/${id}/events?after_sequence=${after}&limit=${limit}`,
      signal
    ),
  recordBatch: (key: string, session: RpgSessionSummary, events: RpgEvent[]) =>
    write(`/api/v1/rpg/sessions/${session.id}/events`, key, {
      expected_last_event_sequence: session.last_event_sequence,
      events
    }),
  record: (key: string, session: RpgSession, event: RpgEvent) =>
    write(`/api/v1/rpg/sessions/${session.id}/events`, key, {
      expected_last_event_sequence: session.last_event_sequence,
      events: [event]
    }),
  combat: (key: string, session: RpgSession, intent: Record<string, unknown>) =>
    write<Record<string, unknown>>(
      `/api/v1/rpg/sessions/${session.id}/combat`,
      key,
      { ...intent, expected_last_event_sequence: session.last_event_sequence }
    ),
  roll: (
    key: string,
    session: RpgSession,
    command: Check | { expression: string; oracle?: OracleInput }
  ) =>
    write<RecordedRoll>(
      `/api/v1/rpg/sessions/${session.id}/${"expression" in command ? "rolls" : "checks"}`,
      key,
      {
        ...command,
        expected_last_event_sequence: session.last_event_sequence
      }
    ),
  lookup: (sessionId: number, query: string, abortSignal: AbortSignal) =>
    bgRequest<{ results: Rule[] }>({
      path: `/api/v1/rpg/sessions/${sessionId}/rules/lookup`,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: { query, mode: "lookup" },
      abortSignal
    }),
  propose: (
    key: string,
    session: RpgSession,
    chatId: string,
    messageId: string,
    events: RpgEvent[]
  ) =>
    write(`/api/v1/rpg/sessions/${session.id}/chat/proposals`, key, {
      chat_id: chatId,
      assistant_message_id: messageId,
      expected_last_event_sequence: session.last_event_sequence,
      events
    }),
  proposals: (id: number, offset: number, signal: AbortSignal) =>
    read<RpgPage<RpgProposal>>(
      `/api/v1/rpg/sessions/${id}/proposals?status=pending&limit=20&offset=${offset}`,
      signal
    ),
  review: (
    key: string,
    session: RpgSession,
    id: number,
    action: "apply" | "reject"
  ) =>
    write(
      `/api/v1/rpg/sessions/${session.id}/proposals/${id}/${action}`,
      key,
      action === "apply"
        ? { expected_last_event_sequence: session.last_event_sequence }
        : {}
    ),
  chats: async (offset: number, signal: AbortSignal) => {
    const { chats, total } = await tldwClient.listChatsWithMeta(
      {
        character_scope: "character",
        offset,
        limit: 50,
        include_message_counts: false
      },
      { signal, scope: { type: "global" } }
    )
    return { items: chats, total_count: total }
  }
}
