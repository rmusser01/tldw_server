import { bgRequest } from "@/services/background-proxy"
import type { AllowedPath } from "@/services/tldw/openapi-guard"

export interface PersonalContextSnapshotExcludedCounts {
  user_only: number
  expired: number
  inactive_or_deleted: number
  other_scope: number
  runtime_disabled: number
}

export interface PersonalContextSnapshotItem {
  record_id: string
  scope_id: string
  kind: string
  payload: Record<string, unknown>
  semantic_key?: Record<string, unknown>
  version_id?: string
  updated_at?: string
}

export interface PersonalContextSnapshotResponse {
  state: string
  runtime_enabled: boolean
  runtime_policy_version?: string | null
  manifest_version?: string | null
  snapshot_version?: string | null
  workspace_id?: string | null
  pending_proposal_count: number
  excluded_counts: PersonalContextSnapshotExcludedCounts
  items: PersonalContextSnapshotItem[]
}

export interface PersonalContextProposalItem {
  proposal_id: string
  operation: string
  state?: string
  rationale?: string | null
  target_record_id?: string | null
  proposed_record?: {
    record_id?: string
    kind?: string
    payload?: Record<string, unknown>
  } | null
  created_at?: string
  expires_at?: string
}

export interface PersonalContextProposalListResponse {
  items: PersonalContextProposalItem[]
  next_cursor?: string | null
  total_count?: number
}

export interface PersonalContextRuntimeResponse {
  runtime_enabled: boolean
  runtime_policy_version?: string | null
  manifest_version?: string | null
}

export interface WorkspaceInstructionItem {
  filename: string
  relative_path: string
  sha256: string
  bytes: number
  excerpt: string
  truncated: boolean
}

export interface WorkspaceInstructionsResponse {
  workspace_id: string
  root_id?: string | null
  root_kind?: string | null
  root_path?: string | null
  authority: string
  items: WorkspaceInstructionItem[]
}

export interface PersonalContextReviewPayload {
  action: "accept" | "reject"
  reason_code?: string
  payload?: Record<string, unknown>
}

export const personalContextMethods = {
  async getPersonalContextSnapshot(options?: {
    workspaceId?: string | null
    limit?: number
  }): Promise<PersonalContextSnapshotResponse> {
    const params = new URLSearchParams()
    if (options?.workspaceId) {
      params.set("workspace_id", options.workspaceId)
    }
    if (typeof options?.limit === "number" && Number.isFinite(options.limit)) {
      params.set("limit", String(Math.max(1, Math.min(100, Math.round(options.limit)))))
    }
    const qs = params.toString()
    const path = (`/api/v1/personal-context/snapshot${qs ? `?${qs}` : ""}`) as AllowedPath
    return bgRequest<PersonalContextSnapshotResponse>({
      path,
      method: "GET"
    })
  },

  async listPersonalContextProposals(options?: {
    state?: "pending" | "accepted" | "rejected" | "expired"
    limit?: number
  }): Promise<PersonalContextProposalListResponse> {
    const params = new URLSearchParams()
    params.set("state", options?.state ?? "pending")
    if (typeof options?.limit === "number" && Number.isFinite(options.limit)) {
      params.set("limit", String(Math.max(1, Math.min(100, Math.round(options.limit)))))
    }
    const path = (`/api/v1/personal-context/proposals?${params.toString()}`) as AllowedPath
    return bgRequest<PersonalContextProposalListResponse>({
      path,
      method: "GET"
    })
  },

  async reviewPersonalContextProposal(
    proposalId: string,
    body: PersonalContextReviewPayload
  ): Promise<Record<string, unknown>> {
    const path = (`/api/v1/personal-context/proposals/${encodeURIComponent(proposalId)}/review`) as AllowedPath
    return bgRequest<Record<string, unknown>>({
      path,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body
    })
  },

  async getPersonalContextRuntime(): Promise<PersonalContextRuntimeResponse> {
    return bgRequest<PersonalContextRuntimeResponse>({
      path: "/api/v1/personal-context/runtime" as AllowedPath,
      method: "GET"
    })
  },

  async updatePersonalContextRuntime(
    runtimeEnabled: boolean
  ): Promise<PersonalContextRuntimeResponse> {
    return bgRequest<PersonalContextRuntimeResponse>({
      path: "/api/v1/personal-context/runtime" as AllowedPath,
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: { runtime_enabled: runtimeEnabled }
    })
  },

  async getWorkspaceInstructions(
    workspaceId: string
  ): Promise<WorkspaceInstructionsResponse> {
    const path = (`/api/v1/workspaces/${encodeURIComponent(workspaceId)}/instructions`) as AllowedPath
    return bgRequest<WorkspaceInstructionsResponse>({
      path,
      method: "GET"
    })
  }
}
