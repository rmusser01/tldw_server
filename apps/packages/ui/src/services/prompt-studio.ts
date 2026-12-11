import { type ApiSendResponse, apiSend as sendApiRequest } from "@/services/api-send"
import type { ApiResponseEnvelope } from "@/services/response-envelope"
import type { StructuredPromptDefinition } from "@/services/structured-prompt-transport"
import { appendPathQuery, toAllowedPath } from "@/services/tldw/path-utils"
import type { RecipePersistenceRequestPolicy } from "@/services/tldw/recipe-request-snapshot"
import { tldwClient, type TldwConfig } from "@/services/tldw/TldwApiClient"
import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { deriveScopedUserId } from "@/utils/media-navigation-scope"

export { parseStructuredPromptDefinitionForTransport } from "@/services/structured-prompt-transport"
export type {
  MultiMessagePromptDefinitionV1,
  ParsedStructuredPromptDefinition,
  SingleTextRecipeDefinitionV2,
  StructuredPromptDefinition
} from "@/services/structured-prompt-transport"

// Studio workspaces own their request lifetime; never reuse another workspace's pending GET.
const apiSend: typeof sendApiRequest = (payload, options) =>
  sendApiRequest(payload, { ...options, coalesce: false })

// Prompt Studio client – aligns with tldw_server prompt_studio endpoints.

export type PaginationMeta = {
  page: number
  per_page: number
  total: number
  total_pages?: number
}

export type StandardResponse<T> = ApiResponseEnvelope<T>

type RecipePersistenceOptions = {
  recipePersistence: RecipePersistenceRequestPolicy
}

const missingRecipePolicy = <T>(
  payload: {
    prompt_format?: PromptFormat
    prompt_schema_version?: number | null
    prompt_definition?: StructuredPromptDefinition | null
  },
  options?: RecipePersistenceOptions,
  isUpdate = false
): ApiSendResponse<T> | null => {
  if (
    (payload.prompt_schema_version !== 2 &&
      payload.prompt_definition?.schema_version !== 2 &&
      (!isUpdate ||
        payload.prompt_format === "legacy" ||
        payload.prompt_schema_version === 1)) ||
    options?.recipePersistence.mode === "require"
  )
    return null
  return {
    ok: false,
    status: 412,
    error: "Recipe persistence requires an explicit owner policy",
    recipePersistence: { state: "not_dispatched", actualOwnerId: null }
  }
}

export type ListResponse<T> = StandardResponse<T[]> & {
  metadata?: PaginationMeta
}

export type Project = {
  id: number
  uuid?: string
  name: string
  description?: string | null
  status?: string
  created_at?: string
  updated_at?: string
  prompt_count?: number
  test_case_count?: number
  metadata?: Record<string, any> | null
}

export type ProjectCreatePayload = {
  name: string
  description?: string | null
  status?: string
  metadata?: Record<string, any> | null
}

export type ProjectUpdatePayload = Partial<ProjectCreatePayload>

export type PromptModule = {
  type: string
  enabled?: boolean
  config?: Record<string, any> | null
}

export type FewShotExample = {
  inputs: Record<string, any>
  outputs: Record<string, any>
  explanation?: string | null
}

export type PromptFormat = "legacy" | "structured"

export type Prompt = {
  id: number
  uuid?: string
  project_id: number
  name: string
  system_prompt?: string | null
  user_prompt?: string | null
  prompt_format?: PromptFormat
  prompt_schema_version?: number | null
  prompt_definition?: StructuredPromptDefinition | null
  few_shot_examples?: FewShotExample[] | null
  modules_config?: PromptModule[] | null
  signature_id?: number | null
  version_number: number
  change_description?: string | null
  parent_version_id?: number | null
  created_at?: string
  updated_at?: string
}

export type PromptCreatePayload = {
  project_id: number
  name: string
  system_prompt?: string | null
  user_prompt?: string | null
  prompt_format?: PromptFormat
  prompt_schema_version?: number | null
  prompt_definition?: StructuredPromptDefinition | null
  few_shot_examples?: FewShotExample[] | null
  modules_config?: PromptModule[] | null
  change_description?: string | null
  signature_id?: number | null
  parent_version_id?: number | null
}

export type PromptUpdatePayload = {
  name?: string
  system_prompt?: string | null
  user_prompt?: string | null
  /** Partial updates must identify the target kind; omission can inherit v2. */
  prompt_format: PromptFormat
  prompt_schema_version?: number | null
  prompt_definition?: StructuredPromptDefinition | null
  few_shot_examples?: FewShotExample[] | null
  modules_config?: PromptModule[] | null
  change_description: string
}

export type StructuredPromptPreviewRequest = {
  project_id: number
  signature_id?: number | null
  prompt_format: PromptFormat
  system_prompt?: string | null
  user_prompt?: string | null
  prompt_schema_version?: number | null
  prompt_definition?: StructuredPromptDefinition | null
  few_shot_examples?: FewShotExample[] | null
  modules_config?: PromptModule[] | null
  variables?: Record<string, any>
}

export type StructuredPromptPreviewResponse = {
  prompt_format: PromptFormat
  prompt_schema_version?: number | null
  rendered_text?: string
  assembled_messages: Array<{
    role: string
    content: string
  }>
  legacy_system_prompt: string
  legacy_user_prompt: string
}

export type PromptVersion = {
  id: number
  uuid?: string
  version_number: number
  name: string
  change_description?: string | null
  created_at?: string
  parent_version_id?: number | null
  prompt_format?: PromptFormat
  prompt_schema_version?: number | null
  prompt_definition?: StructuredPromptDefinition | null
  system_prompt?: string | null
  user_prompt?: string | null
}

export type ExecutePromptPayload = {
  prompt_id: number
  inputs?: Record<string, any>
  provider?: string
  model?: string
}

export type ExecutePromptResult = {
  output: string
  tokens_used?: number
  execution_time?: number
}

export type TestCase = {
  id: number
  project_id: number
  name?: string | null
  description?: string | null
  inputs: Record<string, any>
  expected_outputs?: Record<string, any> | null
  tags?: string[] | null
  is_golden?: boolean
  signature_id?: number | null
  created_at?: string
  updated_at?: string
}

export type SavedTestRun = {
  id: number
  project_id: number
  prompt_id: number
  test_case_id: number
  prompt_name?: string | null
  prompt_version_number?: number | null
  prompt_system_prompt?: string | null
  prompt_user_prompt?: string | null
  prompt_definition?: Record<string, unknown> | null
  prompt_format?: string | null
  prompt_schema_version?: number | null
  prompt_deleted?: boolean | null
  model_name: string
  model_params?: { provider?: string; temperature?: number; max_tokens?: number } | null
  inputs?: Record<string, unknown> | null
  outputs?: Record<string, unknown> | null
  expected_outputs?: Record<string, unknown> | null
  scores?: Record<string, unknown> | null
  execution_time_ms?: number | null
  tokens_used?: number | null
  cost_estimate?: number | null
  error_message?: string | null
  created_at?: string | null
}

export type TestRunReadScope = Readonly<{ userId: number; scopeKey: string }>

const readSavedTestRuns = async <T>(
  path: string,
  scope: TestRunReadScope,
  signal: AbortSignal
): Promise<ApiSendResponse<T>> => {
  signal.throwIfAborted()
  const response = await tldwClient.requestWithCurrentConfig<ApiSendResponse<T>>((config: TldwConfig) => {
    signal.throwIfAborted()
    const currentScope = `${buildChatSurfaceScopeKeyFromConfig(config, { userId: scope.userId })}:${config.authSource ?? "manual"}`
    const principalChanged = config.authMode === "multi-user" && config.authSource !== "cookie-session" &&
      deriveScopedUserId(config) !== `user:${scope.userId}`
    if (currentScope !== scope.scopeKey || principalChanged) throw createServicePromptScopeChangedError()
    return { path: toAllowedPath(path), method: "GET", returnResponse: true,
      abortSignal: signal, headers: { "X-TLDW-Expected-User-ID": String(scope.userId) } }
  })
  signal.throwIfAborted()
  return response
}

export async function listTestRuns(
  projectId: number,
  page: number,
  scope: TestRunReadScope,
  signal: AbortSignal
) {
  const query = new URLSearchParams({ project_id: String(projectId), page: String(page), per_page: "20" })
  return await readSavedTestRuns<ListResponse<SavedTestRun>>(
    `/api/v1/prompt-studio/test-cases/runs?${query}`, scope, signal)
}

export async function getTestRun(runId: number, scope: TestRunReadScope, signal: AbortSignal) {
  return await readSavedTestRuns<StandardResponse<SavedTestRun>>(
    `/api/v1/prompt-studio/test-cases/runs/${encodeURIComponent(runId)}`, scope, signal)
}

export type TestCaseCreatePayload = {
  project_id: number
  name?: string | null
  description?: string | null
  inputs: Record<string, any>
  expected_outputs?: Record<string, any> | null
  tags?: string[] | null
  is_golden?: boolean
  signature_id?: number | null
}

export type TestCaseUpdatePayload = Partial<
  Omit<TestCaseCreatePayload, "project_id">
>

export type TestCaseBulkCreatePayload = {
  project_id: number
  signature_id?: number | null
  test_cases: Array<Omit<TestCaseCreatePayload, "project_id">>
}

export type EvaluationConfig = {
  provider?: string
  model_name?: string
  temperature?: number
  max_tokens?: number
  top_p?: number
  frequency_penalty?: number
  presence_penalty?: number
  api_endpoint?: string
  api_key_name?: string
  timeout_seconds?: number
  retry_count?: number
  parallel_requests?: number
}

export type EvaluationCreatePayload = {
  project_id: number
  prompt_id: number
  test_case_ids: number[]
  name?: string | null
  description?: string | null
  config?: EvaluationConfig
  model_configs?: EvaluationConfig[]
  run_async?: boolean
  tags?: string[]
}

export type PromptStudioEvaluation = {
  id: number
  uuid?: string
  project_id: number
  prompt_id: number
  name?: string | null
  description?: string | null
  status: string
  metrics?: Record<string, any>
  aggregate_metrics?: Record<string, any> | null
  config?: Record<string, any>
  model_configs?: Array<Omit<EvaluationConfig, "api_endpoint" | "api_key_name"> & { api_name?: string; model?: string }> | null
  test_case_ids?: number[] | null
  test_run_ids?: number[] | null
  error_message?: string | null
  created_at?: string
  completed_at?: string | null
}

export type EvaluationListResponse = {
  evaluations: PromptStudioEvaluation[]
  total: number
  limit: number
  offset: number
}

export type PromptStudioStatus = {
  queue_depth: number
  processing: number
  leases: Record<string, number>
  by_status?: Record<string, number>
  by_type?: Record<string, number>
  avg_processing_time_seconds?: number
  success_rate?: number
}

export type LlmProviderModelInfo = {
  name?: string
  id?: string
  model_id?: string
  display_name?: string
  deprecated?: boolean
  [key: string]: any
}

export type LlmProviderConfig = {
  name: string
  display_name?: string
  models?: string[]
  models_info?: LlmProviderModelInfo[]
  default_model?: string | null
  [key: string]: any
}

export type LlmProvidersResponse = {
  providers: LlmProviderConfig[]
  default_provider?: string | null
  total_configured?: number
  [key: string]: any
}

const withIdempotency = (
  key?: string | null
): Record<string, string> | undefined => {
  if (!key) return undefined
  return { "Idempotency-Key": key }
}

const buildQuery = (params: Record<string, any>) => {
  const qs = new URLSearchParams()
  Object.entries(params).forEach(([k, v]) => {
    if (v === undefined || v === null) return
    qs.set(k, String(v))
  })
  const query = qs.toString()
  return query ? `?${query}` : ""
}

// Capability probe
export async function hasPromptStudio(): Promise<boolean> {
  try {
    const res = await getPromptStudioStatus()
    const status = (res as any)?.data
    return Boolean((res as any)?.ok && (status?.success ?? true))
  } catch {
    return false
  }
}

// Projects
export async function listProjects(params?: {
  page?: number
  per_page?: number
  include_deleted?: boolean
  search?: string
}, options?: RecipePersistenceOptions) {
  const query = buildQuery({
    page: params?.page ?? 1,
    per_page: params?.per_page ?? 20,
    include_deleted: params?.include_deleted,
    search: params?.search
  })
  return await apiSend<ListResponse<Project>>({
    path: appendPathQuery("/api/v1/prompt-studio/projects", query),
    method: "GET",
    ...options
  })
}

export async function createProject(
  payload: ProjectCreatePayload,
  idempotencyKey?: string | null,
  options?: RecipePersistenceOptions
) {
  return await apiSend<StandardResponse<Project>>({
    path: "/api/v1/prompt-studio/projects/",
    method: "POST",
    body: payload,
    headers: withIdempotency(idempotencyKey),
    ...options
  })
}

export async function getProject(projectId: number, options?: RecipePersistenceOptions) {
  return await apiSend<StandardResponse<Project>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/projects/get/${encodeURIComponent(projectId)}`
    ),
    method: "GET",
    ...options
  })
}

export async function updateProject(
  projectId: number,
  payload: ProjectUpdatePayload
) {
  return await apiSend<StandardResponse<Project>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/projects/${encodeURIComponent(projectId)}`
    ),
    method: "PUT",
    body: payload
  })
}

// Prompts
export async function listPrompts(
  projectId: number,
  params?: { page?: number; per_page?: number; include_deleted?: boolean }
) {
  const query = buildQuery({
    page: params?.page ?? 1,
    per_page: params?.per_page ?? 20,
    include_deleted: params?.include_deleted
  })
  return await apiSend<ListResponse<Prompt>>({
    path: appendPathQuery(
      toAllowedPath(
        `/api/v1/prompt-studio/prompts/list/${encodeURIComponent(projectId)}`
      ),
      query
    ),
    method: "GET"
  })
}

export async function createPrompt(
  payload: PromptCreatePayload,
  idempotencyKeyOrOptions?: string | null | RecipePersistenceOptions,
  requestOptions?: RecipePersistenceOptions
) {
  const idempotencyKey =
    typeof idempotencyKeyOrOptions === "string"
      ? idempotencyKeyOrOptions
      : undefined
  const options =
    typeof idempotencyKeyOrOptions === "object" && idempotencyKeyOrOptions
      ? idempotencyKeyOrOptions
      : requestOptions
  const rejection = missingRecipePolicy<StandardResponse<Prompt>>(
    payload,
    options
  )
  if (rejection) return rejection
  const response = await apiSend<StandardResponse<Prompt>>({
    path: "/api/v1/prompt-studio/prompts/create",
    method: "POST",
    body: payload,
    headers: withIdempotency(idempotencyKey),
    ...options
  })
  return response
}

export async function getPrompt(
  promptId: number,
  options?: RecipePersistenceOptions
) {
  const response = await apiSend<StandardResponse<Prompt>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/prompts/get/${encodeURIComponent(promptId)}`
    ),
    method: "GET",
    ...options
  })
  return response
}

export async function updatePrompt(
  promptId: number,
  payload: PromptUpdatePayload,
  options?: RecipePersistenceOptions
) {
  const rejection = missingRecipePolicy<StandardResponse<Prompt>>(
    payload,
    options,
    true
  )
  if (rejection) return rejection
  const response = await apiSend<StandardResponse<Prompt>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/prompts/update/${encodeURIComponent(promptId)}`
    ),
    method: "PUT",
    body: payload,
    ...options
  })
  return response
}

export async function previewPromptDefinition(
  payload: StructuredPromptPreviewRequest
) {
  const response = await apiSend<StandardResponse<StructuredPromptPreviewResponse>>({
    path: "/api/v1/prompt-studio/prompts/preview",
    method: "POST",
    body: payload
  })
  if (!response.ok || response.data?.success === false) {
    throw new Error(response.error || response.data?.error || "Prompt preview failed")
  }
  return response
}

export async function getPromptHistory(promptId: number) {
  return await apiSend<StandardResponse<PromptVersion[]>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/prompts/history/${encodeURIComponent(promptId)}`
    ),
    method: "GET"
  })
}

export async function revertPrompt(promptId: number, version: number) {
  return await apiSend<StandardResponse<Prompt>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/prompts/revert/${encodeURIComponent(
        promptId
      )}/${encodeURIComponent(version)}`
    ),
    method: "POST"
  })
}

export async function executePrompt(payload: ExecutePromptPayload) {
  return await apiSend<ExecutePromptResult>({
    path: "/api/v1/prompt-studio/prompts/execute",
    method: "POST",
    body: payload
  })
}

export async function deletePrompt(promptId: number, permanent = false) {
  const query = permanent ? "?permanent=true" : ""
  return await apiSend<StandardResponse<{ id: number; deleted: boolean; permanent: boolean }>>({
    path: appendPathQuery(
      toAllowedPath(
        `/api/v1/prompt-studio/prompts/delete/${encodeURIComponent(promptId)}`
      ),
      query
    ),
    method: "DELETE"
  })
}

// Test cases
export async function listTestCases(
  projectId: number,
  params?: {
    page?: number
    per_page?: number
    is_golden?: boolean
    tags?: string
    search?: string
    signature_id?: number
  }
) {
  const query = buildQuery({
    page: params?.page ?? 1,
    per_page: params?.per_page ?? 20,
    is_golden: params?.is_golden,
    tags: params?.tags,
    search: params?.search,
    signature_id: params?.signature_id
  })
  return await apiSend<ListResponse<TestCase>>({
    path: appendPathQuery(
      toAllowedPath(
        `/api/v1/prompt-studio/test-cases/list/${encodeURIComponent(projectId)}`
      ),
      query
    ),
    method: "GET"
  })
}

export async function createTestCase(payload: TestCaseCreatePayload) {
  return await apiSend<StandardResponse<TestCase>>({
    path: "/api/v1/prompt-studio/test-cases/create",
    method: "POST",
    body: payload
  })
}

export async function createBulkTestCases(payload: TestCaseBulkCreatePayload) {
  return await apiSend<StandardResponse<TestCase[]>>({
    path: "/api/v1/prompt-studio/test-cases/bulk",
    method: "POST",
    body: payload
  })
}

export async function getTestCase(testCaseId: number) {
  return await apiSend<StandardResponse<TestCase>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/test-cases/get/${encodeURIComponent(testCaseId)}`
    ),
    method: "GET"
  })
}

export async function updateTestCase(
  testCaseId: number,
  payload: TestCaseUpdatePayload
) {
  return await apiSend<StandardResponse<TestCase>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/test-cases/update/${encodeURIComponent(testCaseId)}`
    ),
    method: "PUT",
    body: payload
  })
}

// Evaluations
export async function createEvaluation(payload: EvaluationCreatePayload) {
  return await apiSend<PromptStudioEvaluation>({
    path: "/api/v1/prompt-studio/evaluations",
    method: "POST",
    body: payload
  })
}

export async function listEvaluations(params: {
  project_id: number
  prompt_id?: number
  limit?: number
  offset?: number
}) {
  const query = buildQuery({
    project_id: params.project_id,
    prompt_id: params.prompt_id,
    limit: params.limit ?? 100,
    offset: params.offset ?? 0
  })
  return await apiSend<EvaluationListResponse>({
    path: appendPathQuery("/api/v1/prompt-studio/evaluations", query),
    method: "GET"
  })
}

export async function getEvaluation(evaluationId: number) {
  return await apiSend<PromptStudioEvaluation>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/evaluations/${encodeURIComponent(evaluationId)}`
    ),
    method: "GET"
  })
}

export async function deleteEvaluation(evaluationId: number) {
  return await apiSend<{ message: string }>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/evaluations/${encodeURIComponent(evaluationId)}`
    ),
    method: "DELETE"
  })
}

// Status
export async function getPromptStudioStatus(params?: {
  warn_seconds?: number
}) {
  const query = buildQuery({ warn_seconds: params?.warn_seconds })
  return await apiSend<StandardResponse<PromptStudioStatus>>({
    path: appendPathQuery("/api/v1/prompt-studio/status", query),
    method: "GET"
  })
}

export async function getLlmProviders(params?: {
  include_deprecated?: boolean
}) {
  const query = buildQuery({
    include_deprecated: params?.include_deprecated
  })
  return await apiSend<LlmProvidersResponse>({
    path: appendPathQuery("/api/v1/llm/providers", query),
    method: "GET"
  })
}

// --- Extended Project Operations ---

export async function archiveProject(projectId: number) {
  return await apiSend<StandardResponse<Project>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/projects/archive/${encodeURIComponent(projectId)}`
    ),
    method: "POST"
  })
}

export async function unarchiveProject(projectId: number) {
  return await apiSend<StandardResponse<Project>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/projects/unarchive/${encodeURIComponent(projectId)}`
    ),
    method: "POST"
  })
}

export async function deleteProject(projectId: number, permanent?: boolean) {
  const query = buildQuery({ permanent })
  return await apiSend<{ message: string }>({
    path: appendPathQuery(
      toAllowedPath(
        `/api/v1/prompt-studio/projects/delete/${encodeURIComponent(projectId)}`
      ),
      query
    ),
    method: "DELETE"
  })
}

export type ProjectStats = {
  prompt_count: number
  test_case_count: number
  evaluation_count: number
  optimization_count?: number
}

export async function getProjectStats(projectId: number) {
  // This uses getProject which already includes counts
  return await getProject(projectId)
}

// --- Extended Test Case Operations ---

export async function deleteTestCase(testCaseId: number, permanent?: boolean) {
  const query = buildQuery({ permanent })
  return await apiSend<{ message: string }>({
    path: appendPathQuery(
      toAllowedPath(
        `/api/v1/prompt-studio/test-cases/delete/${encodeURIComponent(testCaseId)}`
      ),
      query
    ),
    method: "DELETE"
  })
}

export type TestCaseExportFormat = "json" | "csv"

export type ExportTestCasesPayload = {
  format: TestCaseExportFormat
  include_golden_only?: boolean
  tag_filter?: string[]
}

export async function exportTestCases(
  projectId: number,
  payload: ExportTestCasesPayload
) {
  return await apiSend<TestCase[] | string>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/test-cases/export/${encodeURIComponent(projectId)}`
    ),
    method: "POST",
    body: payload
  })
}

export type TestCaseImportPayload = {
  project_id: number
  format: TestCaseExportFormat
  data: string | TestCaseCreatePayload[]
  signature_id?: number | null
}

export async function importTestCases(payload: TestCaseImportPayload) {
  return await apiSend<StandardResponse<TestCase[]>>({
    path: "/api/v1/prompt-studio/test-cases/import",
    method: "POST",
    body: payload
  })
}

export type GenerateTestCasesPayload = {
  project_id: number
  prompt_id?: number
  num_cases?: number
  count?: number
  generation_strategy?: string
  base_on_description?: string
  seed_examples?: Array<{
    inputs: Record<string, any>
    expected_outputs?: Record<string, any>
  }>
  provider?: string
  model?: string
  signature_id?: number | null
}

export async function generateTestCases(payload: GenerateTestCasesPayload) {
  const { count, ...rest } = payload
  return await apiSend<StandardResponse<TestCase[]>>({
    path: "/api/v1/prompt-studio/test-cases/generate",
    method: "POST",
    body: {
      ...rest,
      num_cases: payload.num_cases ?? count ?? 5
    }
  })
}

export type RunTestCasesPayload = {
  prompt_id: number
  test_case_ids: number[]
  provider?: string
  model?: string
}

export type TestRunResult = {
  id?: number
  test_case_id: number
  prompt_id?: number
  inputs?: Record<string, unknown>
  actual?: Record<string, unknown>
  expected?: Record<string, unknown>
  model?: string
  execution_time_ms?: number
  tokens_used?: number
  // Legacy graded responses remain supported; canonical runs are ungraded.
  output?: string
  passed?: boolean | null
  execution_time?: number
  error?: string | null
}

export async function runTestCases(payload: RunTestCasesPayload) {
  return await apiSend<{ results: TestRunResult[] } | StandardResponse<TestRunResult[]>>({
    path: "/api/v1/prompt-studio/test-cases/run",
    method: "POST",
    body: payload
  })
}

// --- Optimization Operations ---

export type OptimizationStrategy =
  | "iterative"
  | "mipro"
  | "bootstrap"
  | "hyperparameter"
  | "genetic"
  | "beam_search"
  | "simulated_annealing"
  | "random_search"
  | "hill_climbing"
  | "mcts"

export type OptimizationStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"

export type OptimizationConfig = {
  strategy: OptimizationStrategy
  max_iterations?: number
  population_size?: number
  beam_width?: number
  temperature?: number
  learning_rate?: number
  early_stopping_rounds?: number
  metric?: string
  minimize?: boolean
  custom_params?: Record<string, any>
}

export type Optimization = {
  id: number
  uuid?: string
  project_id: number
  initial_prompt_id: number
  name?: string | null
  description?: string | null
  status: OptimizationStatus
  optimizer_type: OptimizationStrategy
  optimization_config: Partial<OptimizationConfig> & { model_config?: EvaluationConfig }
  test_case_ids?: number[]
  optimized_prompt_id?: number | null
  initial_metrics?: Record<string, number> | null
  final_metrics?: Record<string, number> | null
  iterations_completed?: number | null
  max_iterations: number
  error_message?: string | null
  cancel_reason?: string | null
  created_at?: string
  started_at?: string | null
  completed_at?: string | null
}

export type OptimizationIteration = {
  id: number
  iteration_number: number
  prompt_variant?: Record<string, unknown> | null
  metrics?: Record<string, unknown> | null
  note?: string | null
  created_at?: string
}

export type OptimizationCreatePayload = {
  project_id: number
  prompt_id: number
  name?: string | null
  description?: string | null
  config: OptimizationConfig
  model_config?: EvaluationConfig
  test_case_ids?: number[]
}

export type OptimizationListResponse = ListResponse<Optimization>

const requireOptimizationResponse = <T extends StandardResponse<unknown>>(
  response: ApiSendResponse<T>
) => {
  if (!response.ok || response.data?.success === false) {
    throw new Error(response.error || response.data?.error || "Optimization request failed")
  }
  return response
}

export async function listOptimizations(params: {
  project_id: number
  status?: OptimizationStatus
  page?: number
  per_page?: number
}) {
  const query = buildQuery({
    page: params.page ?? 1,
    per_page: params.per_page ?? 50,
    status: params.status
  })
  return requireOptimizationResponse(await apiSend<OptimizationListResponse>({
    path: appendPathQuery(toAllowedPath(`/api/v1/prompt-studio/optimizations/list/${encodeURIComponent(params.project_id)}`), query),
    method: "GET"
  }))
}

export async function createOptimization(payload: OptimizationCreatePayload) {
  return await apiSend<StandardResponse<Optimization>>({
    path: "/api/v1/prompt-studio/optimizations",
    method: "POST",
    body: payload
  })
}

export async function getOptimization(optimizationId: number) {
  return requireOptimizationResponse(await apiSend<StandardResponse<Optimization>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/optimizations/get/${encodeURIComponent(optimizationId)}`
    ),
    method: "GET"
  }))
}

export async function cancelOptimization(
  optimizationId: number,
  reason?: string
) {
  return requireOptimizationResponse(await apiSend<StandardResponse<{ message: string }>>({
    path: toAllowedPath(
      `/api/v1/prompt-studio/optimizations/cancel/${encodeURIComponent(optimizationId)}`
    ),
    method: "POST",
    body: reason ?? undefined
  }))
}

export async function getOptimizationIterations(optimizationId: number) {
  return requireOptimizationResponse(await apiSend<StandardResponse<{ iterations: OptimizationIteration[] }>>({
    path: appendPathQuery(toAllowedPath(
      `/api/v1/prompt-studio/optimizations/iterations/${encodeURIComponent(optimizationId)}`
    ), buildQuery({ page: 1, per_page: 50 })),
    method: "GET"
  }))
}

export type OptimizationHistoryPayload = {
  optimization?: Optimization
  job?: Record<string, unknown> | null
  progress?: Record<string, unknown> | null
  timeline?: Array<Record<string, unknown>>
}

export async function getOptimizationHistory(optimizationId: number) {
  return requireOptimizationResponse(
    await apiSend<StandardResponse<OptimizationHistoryPayload>>({
      path: toAllowedPath(
        `/api/v1/prompt-studio/optimizations/history/${encodeURIComponent(optimizationId)}`
      ),
      method: "GET"
    })
  )
}

export type StrategyInfo = {
  name: OptimizationStrategy
  display_name: string
  description: string
  supported_params: string[]
  default_params: Record<string, any>
  requires_test_cases: boolean
  supports_early_stopping: boolean
}

export async function getOptimizationStrategies() {
  return await apiSend<StandardResponse<StrategyInfo[]>>({
    path: "/api/v1/prompt-studio/optimizations/strategies",
    method: "GET"
  })
}

export type CompareStrategiesPayload = {
  project_id: number
  prompt_id: number
  strategies: OptimizationStrategy[]
  test_case_ids: number[]
  iterations_per_strategy?: number
  model_config?: EvaluationConfig
}

export type StrategyComparisonResult = {
  strategy: OptimizationStrategy
  best_score: number
  avg_score: number
  iterations_completed: number
  best_prompt_id?: number
  execution_time_seconds: number
}

export async function compareStrategies(payload: CompareStrategiesPayload) {
  return await apiSend<StandardResponse<StrategyComparisonResult[]>>({
    path: "/api/v1/prompt-studio/optimizations/compare",
    method: "POST",
    body: payload
  })
}
