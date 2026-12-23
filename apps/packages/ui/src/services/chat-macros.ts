import { apiSend, type ApiSendResponse } from "@/services/api-send"

const CHAT_MACROS_BASE = "/api/v1/chat/macros"

const encodePathPart = (value: string): string => encodeURIComponent(value)

export type ChatMacroSource = "builtin" | "user"
export type ChatMacroValidationStatus = "valid" | "invalid"

export interface ChatMacroSummary {
  name: string
  command: string
  description?: string | null
  enabled: boolean
  source: ChatMacroSource
  immutable: boolean
  digest: string
  builtin_version?: number | null
  schema_version: number
  validation_status?: ChatMacroValidationStatus
  validation_error?: string | null
}

export interface ChatMacroListResponse {
  macros: ChatMacroSummary[]
  count: number
}

export interface ChatMacroStep {
  id: string
  type: "prompt" | "branch_prompt" | "merge" | "post_result"
  label?: string | null
  output?: string | null
  consumes?: string[]
  prompt?: string | null
  branch_strategy?: "auto" | "chat_native" | "acp_fork" | null
}

export interface ChatMacroDefinition {
  schema_version: 1
  name: string
  command: string
  description?: string | null
  enabled: boolean
  args: Record<string, unknown>
  context: Record<string, unknown>
  execution: Record<string, unknown>
  steps: ChatMacroStep[]
  output_profile: string
  permissions: { tool_calls: string[]; skills: string[] }
}

export interface ChatMacroOutputProfile {
  format: "structured_sections" | "single_response"
  sections: string[]
  section_titles: Record<string, string>
  include_branch_outputs: boolean
}

export interface ChatMacroSettings extends Record<string, unknown> {
  disabled_builtins: string[]
  user_macro_enabled: Record<string, boolean>
  retain_scratch_branches?: boolean
  output_profiles: Record<string, ChatMacroOutputProfile>
}

export interface ChatMacroDetail {
  summary: ChatMacroSummary
  definition: ChatMacroDefinition
  raw: string
  supporting_files: Record<string, string>
}

export interface ChatMacroCreateRequest {
  name: string
  raw: string
  supporting_files?: Record<string, string> | null
}

export interface ChatMacroUpdateRequest {
  raw?: string
  supporting_files?: Record<string, string> | null
  enabled?: boolean
}

export interface ChatMacroCloneRequest {
  name: string
  command?: string | null
}

export interface ChatMacroSettingsResponse {
  settings: ChatMacroSettings
}

export interface ChatMacroValidateResponse {
  valid: boolean
  macro?: Record<string, unknown> | null
  error?: string | null
}

export interface ChatMacroRunRequest {
  macro_name: string
  args?: Record<string, unknown>
  mode?: "background"
  surface?: string | null
  conversation_id?: string | null
  workspace_id?: string | null
  acp_session_id?: string | null
  output_profile?: string | null
  context_snapshot?: Record<string, unknown> | null
  model_selection?: Record<string, unknown> | null
}

export interface ChatMacroRunResponse {
  run_id: string
  status: string
  detail_url: string
  job_id?: string | null
}

export interface ChatMacroRunRecord {
  run_id: string
  macro_name: string
  macro_command: string
  macro_source?: string | null
  macro_version?: number | null
  macro_digest?: string | null
  normalized_args?: Record<string, unknown>
  status: string
  surface?: string | null
  conversation_id?: string | null
  workspace_id?: string | null
  acp_session_id?: string | null
  job_id?: string | null
  output_profile?: string | null
  status_message_id?: string | null
  final_message_id?: string | null
  final_output?: string | null
  final_output_format?: string | null
  final_post_status?: string | null
  cancel_requested_at?: string | null
  error_code?: string | null
  error?: string | null
  created_at?: string | null
  started_at?: string | null
  completed_at?: string | null
  updated_at?: string | null
}

export type ChatMacroHistoryStatus = "none" | "saved" | "expired" | "unavailable"
export type ChatMacroRuntimeStatus =
  | "not_created"
  | "creating"
  | "active"
  | "stopping"
  | "stopped"
  | "unknown"
export type ChatMacroLifecycleState =
  | "saved"
  | "active"
  | "expired"
  | "cleanup_pending"
  | "recovery_required"
  | "none"

export interface ChatMacroBranchActiveOperationSummary {
  operation_id: string
  kind: "create" | "prompt" | "reopen" | "stop"
  state: "pending" | "completed" | "recovery_required"
  runtime_state: ChatMacroRuntimeStatus
  generation: number
  updated_at?: string | null
}

export interface ChatMacroBranchSummary {
  branch_id: string
  step_id?: string
  label?: string | null
  output_name?: string | null
  status: string
  attempt_count?: number
  output?: string | null
  retained?: boolean
  error_code?: string | null
  error?: string | null
  created_at?: string | null
  started_at?: string | null
  finished_at?: string | null
  execution_strategy?: string | null
  fallback_reason?: string | null
  retention_intent?: boolean | null
  retention_source?: string | null
  acp_child_session_id?: string | null
  acp_root_session_id?: string | null
  acp_latest_session_id?: string | null
  acp_generation?: number
  acp_history_revision?: number
  acp_history_status?: ChatMacroHistoryStatus
  acp_runtime_status?: ChatMacroRuntimeStatus
  acp_history_expires_at?: string | null
  acp_active_receipt_id?: string | null
  acp_cleanup_receipt_id?: string | null
  lifecycle_state?: ChatMacroLifecycleState
  replay_eligible?: boolean
  permitted_actions?: string[]
  restore_boundary?: "history_only" | null
  active_operation?: ChatMacroBranchActiveOperationSummary | null
}

export interface ChatMacroOpenACPBranchRequest {
  idempotency_key: string
  expected_generation: number
  expected_history_revision: number
}

export interface ChatMacroOpenACPBranchResponse {
  status: "ready" | "pending"
  operation_id: string
  run_id: string
  branch_id: string
  session_id?: string | null
  generation: number
  history_revision: number
  poll_url: string
  restore_boundary: "history_only"
}

export interface ChatMacroRunDetailResponse {
  run: ChatMacroRunRecord
  branches: ChatMacroBranchSummary[]
}

export interface ChatMacroCancelResponse {
  run_id: string
  status: string
  cancel_requested_at?: string | null
}

export const listChatMacros = (): Promise<ApiSendResponse<ChatMacroListResponse>> =>
  apiSend<ChatMacroListResponse>({
    path: CHAT_MACROS_BASE,
    method: "GET"
  })

export const getChatMacro = (
  name: string
): Promise<ApiSendResponse<ChatMacroDetail>> =>
  apiSend<ChatMacroDetail>({
    path: `${CHAT_MACROS_BASE}/${encodePathPart(name)}`,
    method: "GET"
  })

export const createChatMacro = (
  request: ChatMacroCreateRequest
): Promise<ApiSendResponse<ChatMacroDetail>> =>
  apiSend<ChatMacroDetail>({
    path: CHAT_MACROS_BASE,
    method: "POST",
    body: request
  })

export const updateChatMacro = (
  name: string,
  request: ChatMacroUpdateRequest
): Promise<ApiSendResponse<ChatMacroDetail>> =>
  apiSend<ChatMacroDetail>({
    path: `${CHAT_MACROS_BASE}/${encodePathPart(name)}`,
    method: "PUT",
    body: request
  })

export const setChatMacroEnabled = (
  name: string,
  enabled: boolean
): Promise<ApiSendResponse<ChatMacroDetail>> =>
  updateChatMacro(name, { enabled })

export const deleteChatMacro = (name: string): Promise<ApiSendResponse<void>> =>
  apiSend<void>({
    path: `${CHAT_MACROS_BASE}/${encodePathPart(name)}`,
    method: "DELETE"
  })

export const validateChatMacro = (
  raw: string
): Promise<ApiSendResponse<ChatMacroValidateResponse>> =>
  apiSend<ChatMacroValidateResponse>({
    path: `${CHAT_MACROS_BASE}/validate`,
    method: "POST",
    body: { raw }
  })

export const getChatMacroSettings = (): Promise<
  ApiSendResponse<ChatMacroSettingsResponse>
> =>
  apiSend<ChatMacroSettingsResponse>({
    path: `${CHAT_MACROS_BASE}/settings`,
    method: "GET"
  })

export const updateChatMacroSettings = (
  settings: Record<string, unknown>
): Promise<ApiSendResponse<ChatMacroSettingsResponse>> =>
  apiSend<ChatMacroSettingsResponse>({
    path: `${CHAT_MACROS_BASE}/settings`,
    method: "PUT",
    body: { settings }
  })

export const updateChatMacroOutputProfiles = (
  profiles: Record<string, ChatMacroOutputProfile>
): Promise<ApiSendResponse<ChatMacroSettingsResponse>> =>
  apiSend<ChatMacroSettingsResponse>({
    path: `${CHAT_MACROS_BASE}/settings/output-profiles`,
    method: "PUT",
    body: { output_profiles: profiles }
  })

export const cloneChatMacro = (
  name: string,
  request: ChatMacroCloneRequest
): Promise<ApiSendResponse<ChatMacroDetail>> =>
  apiSend<ChatMacroDetail>({
    path: `${CHAT_MACROS_BASE}/${encodePathPart(name)}/clone`,
    method: "POST",
    body: request
  })

export const runChatMacro = (
  request: ChatMacroRunRequest
): Promise<ApiSendResponse<ChatMacroRunResponse>> =>
  apiSend<ChatMacroRunResponse>({
    path: `${CHAT_MACROS_BASE}/run`,
    method: "POST",
    body: request
  })

export const getChatMacroRun = (
  runId: string
): Promise<ApiSendResponse<ChatMacroRunDetailResponse>> =>
  apiSend<ChatMacroRunDetailResponse>({
    path: `${CHAT_MACROS_BASE}/runs/${encodePathPart(runId)}`,
    method: "GET"
  })

export const cancelChatMacroRun = (
  runId: string
): Promise<ApiSendResponse<ChatMacroCancelResponse>> =>
  apiSend<ChatMacroCancelResponse>({
    path: `${CHAT_MACROS_BASE}/runs/${encodePathPart(runId)}/cancel`,
    method: "POST"
  })

export const openChatMacroACPBranch = (
  runId: string,
  branchId: string,
  request: ChatMacroOpenACPBranchRequest
): Promise<ApiSendResponse<ChatMacroOpenACPBranchResponse>> =>
  apiSend<ChatMacroOpenACPBranchResponse>({
    path: `${CHAT_MACROS_BASE}/runs/${encodePathPart(runId)}/branches/${encodePathPart(branchId)}/open-acp`,
    method: "POST",
    body: request
  })

export const extractChatMacroErrorCode = (
  response: Pick<ApiSendResponse<unknown>, "code" | "data"> | null | undefined
): string | null => {
  if (!response) return null
  if (typeof response.code === "string" && response.code.trim().length > 0) {
    return response.code.trim()
  }
  const data = response.data
  if (!data || typeof data !== "object") return null
  const record = data as Record<string, unknown>
  const detail = record.detail
  if (detail && typeof detail === "object") {
    const detailCode = (detail as Record<string, unknown>).code
    if (typeof detailCode === "string" && detailCode.trim().length > 0) {
      return detailCode.trim()
    }
  }
  if (typeof record.error_code === "string" && record.error_code.trim().length > 0) {
    return record.error_code.trim()
  }
  if (typeof record.code === "string" && record.code.trim().length > 0) {
    return record.code.trim()
  }
  return null
}
