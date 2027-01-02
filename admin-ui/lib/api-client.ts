'use client';

import {
  ApiError,
  WebhookContractError,
  requestJson,
  requestJsonWithMetadata,
  requestText,
} from './http';
import type { JsonResponse } from './http';
import type { ApiKeyInventoryPage } from './api-keys-hub';
import type { DashboardActivityApiResponse } from './dashboard-activity';
import { normalizeListResponse, normalizePagedResponse } from './normalize';
import type {
  ApiKey,
  ApiKeyMutationResponse,
  ApiKeyUsageSummary,
  ApiKeyUsageTopResponse,
  AuditLog,
  BackupScheduleListResponse,
  BackupScheduleMutationResponse,
  BackupsResponse,
  BillingAnalytics,
  ByokValidationRunCreateRequest,
  ByokValidationRunItem,
  ByokValidationRunListResponse,
  CompliancePosture,
  ComplianceReportSchedule,
  JobSlaPolicy,
  JobSlaBreach,
  JobAttachment,
  DigestPreference,
  EffectivePermissionsResponse,
  EmailDeliveryListResponse,
  FeatureRegistryEntry,
  IncidentItem,
  IncidentNotifyResponse,
  IncidentsResponse,
  IncidentWebhookNotifyRequest,
  IncidentWebhookNotifyResponse,
  Invoice,
  MaintenanceRotationRunCreateRequest,
  MaintenanceRotationRunCreateResponse,
  MaintenanceRotationRunItem,
  MaintenanceRotationRunListResponse,
  OrgMember,
  Organization,
  OrganizationInvite,
  OrganizationInviteCreate,
  OrgMembership,
  OrgUsageSummary,
  Plan,
  ProviderSecret,
  RegistrationCode,
  RetentionPoliciesResponse,
  RetentionPolicyPreviewResponse,
  RolePermissionMatrixPage,
  SecurityAlertStatus,
  SecurityHealthData,
  Subscription,
  HostedBillingCapabilities,
  ByokUsagePage,
  DependencyUptimeStats,
  SystemDependenciesResponse,
  Team,
  TeamMembership,
  User,
  UserWithKeyCount,
  VoiceAnalyticsSummary,
  VoiceCommand,
  VoiceCommandListResponse,
  VoiceCommandUsage,
  VoiceCommandValidationResponse,
  VoiceSession,
  VoiceSessionListResponse,
  WatchlistSettings,
  WebhookCatalog,
  WebhookCreateRequest,
  WebhookDeleteResponse,
  WebhookDelivery,
  WebhookDeliveryAttempt,
  WebhookDeliveryComponent,
  WebhookDeliveryListResponse,
  WebhookDeliveryReason,
  WebhookDeliveryRuntimeReason,
  WebhookListResponse,
  WebhookOffsetPaginationMeta,
  WebhookPatchRequest,
  WebhookRedeliveryRequest,
  WebhookRedeliveryResponse,
  WebhookRegistration,
  WebhookSecretResponse,
  WebhookStatus,
  WebhookTestRequest,
  WebhookTestResponse,
} from '@/types';
export { ApiError };

type QueryParamPrimitive = string | number | boolean;
type QueryParamValue = QueryParamPrimitive | QueryParamPrimitive[] | null | undefined;

type CreatePlanInput = {
  name: string;
  tier: string;
  monthly_price_cents: number;
  included_token_credits: number;
  overage_rate_per_1k_tokens_cents: number;
  stripe_product_id?: string;
  stripe_price_id?: string;
  features?: string[];
  is_default?: boolean;
};

type UpdatePlanInput = Partial<CreatePlanInput>;

type AddTeamMemberInput =
  | { email: string; role?: string }
  | { userId: string | number; role?: string }
  | { user_id: number; role?: string };

function normalizeTeamMemberInput(member: AddTeamMemberInput): Record<string, unknown> {
  if ('email' in member) {
    return { email: member.email, role: member.role };
  }
  if ('user_id' in member) {
    return { user_id: member.user_id, role: member.role };
  }
  if ('userId' in member) {
    const userId = typeof member.userId === 'number'
      ? member.userId
      : Number(member.userId);
    if (!Number.isFinite(userId)) {
      throw new Error('Invalid userId');
    }
    return { user_id: userId, role: member.role };
  }
  throw new Error('Invalid team member payload');
}

function buildQueryString(params?: Record<string, QueryParamValue>): string {
  if (!params) return '';
  const query = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value === null || value === undefined) return;
    if (Array.isArray(value)) {
      value.forEach((entry) => {
        query.append(key, String(entry));
      });
      return;
    }
    query.append(key, String(value));
  });
  return query.toString();
}

const STRONG_WEBHOOK_ETAG = /^"admin-webhook-([1-9][0-9]*)-r([1-9][0-9]*)"$/;
const GENERATED_IDEMPOTENCY_KEY = /^[0-9a-f]{32}$/;
const ISO_TIMESTAMP = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/;
const UUID4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const WEBHOOK_SIGNING_SECRET = /^whsec_[0-9a-f]{64}$/;
const CANONICAL_WEBHOOK_API_VERSION = '2026-07-01';
const CANONICAL_WEBHOOK_EVENT_TYPES = [
  'user.created',
  'user.deleted',
  'incident.created',
  'incident.updated',
  'incident.resolved',
  'incident.notify',
] as const;
const CANONICAL_WEBHOOK_EVENT_TYPE_SET = new Set<string>(CANONICAL_WEBHOOK_EVENT_TYPES);

const DELIVERY_RUNTIME_REASONS = [
  'mode_off',
  'mode_migrate',
  'schema_unready',
  'migration_pending',
  'key_unavailable',
  'key_configuration_mismatch',
  'jobs_unavailable',
  'database_unavailable',
  'worker_unavailable',
  'reconciler_unavailable',
  'retention_unavailable',
  'heartbeat_stale',
] as const satisfies readonly WebhookDeliveryRuntimeReason[];

const DELIVERY_REASONS = [
  'attempt_budget_exhausted',
  'canceled_deleted',
  'canceled_disabled',
  'canceled_secret_rotation',
  'delivery_expired',
  'jobs_identity_conflict',
  'outcome_unknown',
  'superseded_config',
  'test_attempt_interrupted',
  'target_invalid',
  'target_rejected',
  'policy_error',
  'clock_error',
  'transport_error',
  'http_redirect',
  'http_client_error',
  'http_request_timeout',
  'http_rate_limited',
  'http_server_error',
  'http_status_invalid',
  'http_hop_invalid_request',
  'http_hop_dns_resolution_failed',
  'http_hop_dns_timeout',
  'http_hop_dns_address_denied',
  'http_hop_connect_timeout',
  'http_hop_read_timeout',
  'http_hop_write_timeout',
  'http_hop_total_timeout',
  'http_hop_peer_verification_failed',
  'http_hop_tls_error',
  'http_hop_protocol_error',
  'http_hop_response_headers_too_large',
  'http_hop_response_too_large',
  'http_hop_decompressed_response_too_large',
  'http_hop_parser_input_too_large',
  'http_hop_unsupported_content_encoding',
  'http_hop_invalid_content_encoding',
  'http_hop_transport_error',
] as const satisfies readonly WebhookDeliveryReason[];

type StrongWebhookResponse<T> = JsonResponse<T> & { etag: string };

const isRecord = (value: unknown): value is Record<string, unknown> => (
  value !== null && typeof value === 'object' && !Array.isArray(value)
);

const hasExactKeys = (value: Record<string, unknown>, expected: string[]): boolean => {
  const actual = Object.keys(value).sort();
  const sortedExpected = [...expected].sort();
  return actual.length === sortedExpected.length
    && actual.every((key, index) => key === sortedExpected[index]);
};

const hasAllowedKeys = (
  value: Record<string, unknown>,
  required: string[],
  optional: string[] = [],
): boolean => {
  const allowed = new Set([...required, ...optional]);
  const keys = Object.keys(value);
  return required.every((key) => Object.prototype.hasOwnProperty.call(value, key))
    && keys.every((key) => allowed.has(key));
};

const isIntegerAtLeast = (value: unknown, minimum: number): value is number => (
  typeof value === 'number'
  && Number.isSafeInteger(value)
  && value >= minimum
);

const isBoundedString = (value: unknown, minimum: number, maximum: number): value is string => (
  typeof value === 'string' && value.length >= minimum && value.length <= maximum
);

const isIsoTimestamp = (value: unknown): value is string => (
  isBoundedString(value, 20, 64)
  && ISO_TIMESTAMP.test(value)
  && Number.isFinite(Date.parse(value))
);

const isIntegerBetween = (value: unknown, minimum: number, maximum: number): value is number => (
  isIntegerAtLeast(value, minimum) && value <= maximum
);

const isNullableIntegerBetween = (
  value: unknown,
  minimum: number,
  maximum: number,
): value is number | null => value === null || isIntegerBetween(value, minimum, maximum);

const isNullableIntegerAtLeast = (
  value: unknown,
  minimum: number,
): value is number | null => value === null || isIntegerAtLeast(value, minimum);

const isNullableIsoTimestamp = (value: unknown): value is string | null => (
  value === null || isIsoTimestamp(value)
);

const isOneOf = <T extends string>(value: unknown, allowed: readonly T[]): value is T => (
  typeof value === 'string' && allowed.includes(value as T)
);

const arraysEqual = <T>(left: readonly T[], right: readonly T[]): boolean => (
  left.length === right.length && left.every((value, index) => value === right[index])
);

const isUuid4 = (value: unknown): value is string => (
  typeof value === 'string' && UUID4.test(value)
);

const requireWebhookId = (id: number): number => {
  if (!isIntegerAtLeast(id, 1)) {
    throw new WebhookContractError(0, 'Webhook registration ID is invalid');
  }
  return id;
};

const parseStrongWebhookEtag = (etag: string | null): { id: number; revision: number } | null => {
  if (etag === null) return null;
  const match = STRONG_WEBHOOK_ETAG.exec(etag);
  if (!match) return null;
  const id = Number(match[1]);
  const revision = Number(match[2]);
  if (!isIntegerAtLeast(id, 1) || !isIntegerAtLeast(revision, 1)) return null;
  return { id, revision };
};

const registrationIdentity = (value: unknown): { id: number; revision: number } | null => {
  if (!isRecord(value)) return null;
  if (!isIntegerAtLeast(value.id, 1) || !isIntegerAtLeast(value.revision, 1)) return null;
  return { id: value.id, revision: value.revision };
};

const isWebhookRegistration = (value: unknown): value is WebhookRegistration => {
  if (!isRecord(value) || !hasExactKeys(value, [
    'id',
    'description',
    'target_display',
    'target_hostname',
    'event_types',
    'active',
    'timeout_seconds',
    'revision',
    'delivery_config_version',
    'secret_version',
    'secret_rotation_required',
    'created_by',
    'updated_by',
    'created_at',
    'updated_at',
  ])) return false;
  if (!Array.isArray(value.event_types) || value.event_types.length < 1) return false;
  if (!value.event_types.every((eventType) => (
    typeof eventType === 'string' && CANONICAL_WEBHOOK_EVENT_TYPE_SET.has(eventType)
  ))) return false;
  if (new Set(value.event_types).size !== value.event_types.length) return false;
  try {
    const display = new URL(value.target_display as string);
    const displayHostname = display.hostname.replace(/^\[|\]$/gu, '');
    if (display.origin !== value.target_display || displayHostname !== value.target_hostname) {
      return false;
    }
  } catch {
    return false;
  }
  return isIntegerAtLeast(value.id, 1)
    && isBoundedString(value.description, 0, 500)
    && isBoundedString(value.target_display, 1, 2_048)
    && isBoundedString(value.target_hostname, 1, 253)
    && typeof value.active === 'boolean'
    && isIntegerBetween(value.timeout_seconds, 1, 30)
    && isIntegerAtLeast(value.revision, 1)
    && isIntegerAtLeast(value.delivery_config_version, 1)
    && isIntegerAtLeast(value.secret_version, 1)
    && typeof value.secret_rotation_required === 'boolean'
    && isNullableIntegerAtLeast(value.created_by, 1)
    && isNullableIntegerAtLeast(value.updated_by, 1)
    && isIsoTimestamp(value.created_at)
    && isIsoTimestamp(value.updated_at);
};

const isWebhookOffsetPaginationMeta = (
  value: unknown,
  expected: { limit: number; offset: number; total: number },
): value is WebhookOffsetPaginationMeta => (
  isRecord(value)
  && hasExactKeys(value, ['mode', 'limit', 'offset', 'total', 'has_more', 'next_offset'])
  && value.mode === 'offset'
  && value.limit === expected.limit
  && value.offset === expected.offset
  && (value.total === null || value.total === expected.total)
  && typeof value.has_more === 'boolean'
  && (
    value.has_more
      ? isIntegerAtLeast(value.next_offset, 0)
      : value.next_offset === null
  )
);

const hasValidWebhookPaginationEnvelope = (
  value: Record<string, unknown>,
  expected: { limit: number; offset: number; total: number },
): value is Record<string, unknown> & {
  pagination: WebhookOffsetPaginationMeta;
  has_more?: boolean | null;
  next_offset?: number | null;
} => {
  if (!isWebhookOffsetPaginationMeta(value.pagination, expected)) {
    return false;
  }
  const hasMoreValid = !Object.prototype.hasOwnProperty.call(value, 'has_more')
    || value.has_more === null
    || value.has_more === value.pagination.has_more;
  const nextOffsetValid = !Object.prototype.hasOwnProperty.call(value, 'next_offset')
    || value.next_offset === null
    || value.next_offset === value.pagination.next_offset;
  return hasMoreValid && nextOffsetValid;
};

const isWebhookListResponse = (value: unknown): value is WebhookListResponse => (
  isRecord(value)
  && hasAllowedKeys(
    value,
    ['items', 'total', 'limit', 'offset', 'pagination'],
    ['has_more', 'next_offset'],
  )
  && Array.isArray(value.items)
  && value.items.every(isWebhookRegistration)
  && new Set(value.items.map((item) => item.id)).size === value.items.length
  && isIntegerAtLeast(value.total, value.items.length)
  && isIntegerBetween(value.limit, 1, 100)
  && value.items.length <= value.limit
  && isIntegerBetween(value.offset, 0, 1_000)
  && hasValidWebhookPaginationEnvelope(value, {
    limit: value.limit,
    offset: value.offset,
    total: value.total,
  })
);

const isWebhookCatalog = (value: unknown): value is WebhookCatalog => (
  isRecord(value)
  && hasExactKeys(value, [
    'api_version',
    'events',
    'registration_limit',
    'active_limit',
  ])
  && value.api_version === CANONICAL_WEBHOOK_API_VERSION
  && Array.isArray(value.events)
  && value.events.length === CANONICAL_WEBHOOK_EVENT_TYPES.length
  && value.events.every((item, index) => (
    isRecord(item)
    && hasExactKeys(item, ['event_type', 'description'])
    && item.event_type === CANONICAL_WEBHOOK_EVENT_TYPES[index]
    && isBoundedString(item.description, 1, 500)
  ))
  && isIntegerBetween(value.registration_limit, 1, 1_000)
  && isIntegerBetween(value.active_limit, 1, value.registration_limit as number)
);

const canonicalizeWebhookEventTypes = (eventTypes: string[]): string[] => (
  CANONICAL_WEBHOOK_EVENT_TYPES.filter((eventType) => eventTypes.includes(eventType))
);

const normalizedWebhookOrigin = (url: string): string | null => {
  try {
    const parsed = new URL(url);
    const hostname = parsed.hostname.replace(/^\[|\]$/gu, '').replace(/\.$/u, '');
    const host = hostname.includes(':') ? `[${hostname}]` : hostname;
    return `${parsed.protocol}//${host}${parsed.port ? `:${parsed.port}` : ''}`;
  } catch {
    return null;
  }
};

const registrationMatchesCreate = (
  registration: WebhookRegistration,
  body: WebhookCreateRequest,
): boolean => {
  const targetOrigin = normalizedWebhookOrigin(body.url);
  if (targetOrigin === null) return false;
  return registration.active === false
    && registration.description === (body.description ?? '')
    && registration.timeout_seconds === (body.timeout_seconds ?? 10)
    && registration.target_display === targetOrigin
    && arraysEqual(
      registration.event_types,
      canonicalizeWebhookEventTypes(body.event_types),
    );
};

const registrationMatchesPatch = (
  registration: WebhookRegistration,
  body: WebhookPatchRequest,
): boolean => {
  if (body.description !== undefined && registration.description !== body.description) return false;
  if (body.active !== undefined && registration.active !== body.active) return false;
  if (
    body.timeout_seconds !== undefined
    && registration.timeout_seconds !== body.timeout_seconds
  ) return false;
  if (
    body.event_types !== undefined
    && !arraysEqual(
      registration.event_types,
      canonicalizeWebhookEventTypes(body.event_types),
    )
  ) return false;
  if (body.url !== undefined) {
    if (registration.target_display !== normalizedWebhookOrigin(body.url)) return false;
  }
  return true;
};

const requireWebhookRegistrationResponse = (
  response: JsonResponse<unknown>,
): JsonResponse<WebhookRegistration> => {
  if (!isWebhookRegistration(response.data)) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned an invalid registration response',
      response.requestId,
    );
  }
  return response as JsonResponse<WebhookRegistration>;
};

const isWebhookSecretResponse = (value: unknown): value is WebhookSecretResponse => (
  isRecord(value)
  && hasExactKeys(value, ['registration', 'signing_secret', 'replayed'])
  && isWebhookRegistration(value.registration)
  && typeof value.signing_secret === 'string'
  && WEBHOOK_SIGNING_SECRET.test(value.signing_secret)
  && typeof value.replayed === 'boolean'
);

const requireWebhookSecretResponse = (
  response: JsonResponse<unknown>,
): JsonResponse<WebhookSecretResponse> => {
  if (!isWebhookSecretResponse(response.data)) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned an invalid one-time-secret response',
      response.requestId,
    );
  }
  return response as JsonResponse<WebhookSecretResponse>;
};

export const requireStrongWebhookEtag = <T>(
  response: JsonResponse<T>,
  registration: unknown,
  expectedWebhookId?: number,
): StrongWebhookResponse<T> => {
  const etag = parseStrongWebhookEtag(response.etag);
  const identity = registrationIdentity(registration);
  if (
    !etag
    || !identity
    || etag.id !== identity.id
    || etag.revision !== identity.revision
    || (expectedWebhookId !== undefined && identity.id !== expectedWebhookId)
  ) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned a missing or mismatched strong ETag',
      response.requestId,
    );
  }
  return { ...response, etag: response.etag as string };
};

const requireCallerWebhookEtag = (id: number, etag: string): string => {
  const parsed = parseStrongWebhookEtag(etag);
  if (!parsed || parsed.id !== id) {
    throw new WebhookContractError(0, 'Current webhook ETag is invalid');
  }
  return etag;
};

const requireGeneratedIdempotencyKey = (key: string): string => {
  if (!GENERATED_IDEMPOTENCY_KEY.test(key)) {
    throw new WebhookContractError(0, 'Webhook idempotency key is invalid');
  }
  return key;
};

const requireStatus = <T>(
  response: JsonResponse<T>,
  expected: number,
): JsonResponse<T> => {
  if (response.status !== expected) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned an unexpected success status',
      response.requestId,
    );
  }
  return response;
};

const isDeliveryComponent = (
  value: unknown,
  component: WebhookDeliveryComponent['component'],
): value is WebhookDeliveryComponent => {
  if (!isRecord(value) || !hasExactKeys(value, [
    'component',
    'ready',
    'reason_code',
    'heartbeat_age_seconds',
  ])) return false;
  return value.component === component
    && typeof value.ready === 'boolean'
    && (value.reason_code === null || isOneOf(value.reason_code, DELIVERY_RUNTIME_REASONS))
    && isNullableIntegerBetween(value.heartbeat_age_seconds, 0, Number.MAX_SAFE_INTEGER);
};

const isDeliveryCapability = (value: unknown): value is WebhookStatus['delivery'] => {
  if (!isRecord(value) || !hasExactKeys(value, [
    'canonical_schema_version',
    'schema_ready',
    'delivery_schema_ready',
    'migration_complete',
    'key_ready',
    'key_primary_match',
    'jobs_database_ready',
    'queue_ready',
    'job_type_ready',
    'jobs_backend',
    'worker',
    'reconciler',
    'retention',
    'backlog',
    'oldest_nonterminal_age_seconds',
    'acquisition_ready',
    'acquisition_reason_code',
    'delivery_capability_ready',
  ])) return false;
  const booleanFields = [
    'schema_ready',
    'delivery_schema_ready',
    'migration_complete',
    'key_ready',
    'key_primary_match',
    'jobs_database_ready',
    'queue_ready',
    'job_type_ready',
    'acquisition_ready',
    'delivery_capability_ready',
  ] as const;
  if (!booleanFields.every((field) => typeof value[field] === 'boolean')) return false;
  if (!isIntegerAtLeast(value.canonical_schema_version, 0)) return false;
  if (!isOneOf(value.jobs_backend, ['sqlite', 'postgres', 'unavailable'] as const)) return false;
  if (!isDeliveryComponent(value.worker, 'worker')) return false;
  if (!isDeliveryComponent(value.reconciler, 'reconciler')) return false;
  if (!isDeliveryComponent(value.retention, 'retention')) return false;
  if (!isRecord(value.backlog) || !hasExactKeys(value.backlog, [
    'pending',
    'enqueue_claimed',
    'queued',
    'processing',
    'retry_wait',
  ])) return false;
  if (!Object.values(value.backlog).every((count) => isIntegerAtLeast(count, 0))) return false;
  if (!isNullableIntegerBetween(
    value.oldest_nonterminal_age_seconds,
    0,
    Number.MAX_SAFE_INTEGER,
  )) return false;
  return value.acquisition_reason_code === null
    || isOneOf(value.acquisition_reason_code, DELIVERY_RUNTIME_REASONS);
};

const isWebhookStatus = (value: unknown): value is WebhookStatus => {
  if (!isRecord(value) || !hasExactKeys(value, [
    'mode',
    'route_selection',
    'schema_ready',
    'key_state',
    'delivery_capability_ready',
    'delivery',
    'limits',
    'migration',
  ])) return false;
  if (!isOneOf(value.mode, ['off', 'migrate', 'on'] as const)) return false;
  if (value.route_selection !== 'canonical') return false;
  if (typeof value.schema_ready !== 'boolean') return false;
  if (!isBoundedString(value.key_state, 1, 128)) return false;
  if (typeof value.delivery_capability_ready !== 'boolean') return false;
  if (!isDeliveryCapability(value.delivery)) return false;
  if (value.delivery_capability_ready !== value.delivery.delivery_capability_ready) return false;
  if (!isRecord(value.limits) || !hasExactKeys(value.limits, [
    'registrations',
    'active_registrations',
    'current_registrations',
    'current_active_registrations',
    'registrations_over_limit',
    'active_registrations_over_limit',
  ])) return false;
  if (!isIntegerAtLeast(value.limits.registrations, 1)) return false;
  if (!isIntegerAtLeast(value.limits.active_registrations, 1)) return false;
  if (!isIntegerAtLeast(value.limits.current_registrations, 0)) return false;
  if (!isIntegerAtLeast(value.limits.current_active_registrations, 0)) return false;
  if (typeof value.limits.registrations_over_limit !== 'boolean') return false;
  if (typeof value.limits.active_registrations_over_limit !== 'boolean') return false;
  if (!isRecord(value.migration) || !hasExactKeys(value.migration, [
    'phase',
    'imported_count',
    'unresolved_count',
    'rejected_count',
    'secret_rotation_required_count',
    'legacy_file_restore_permitted',
    'rollback_window_expires_at',
  ])) return false;
  if (!isBoundedString(value.migration.phase, 1, 64)) return false;
  for (const field of [
    'imported_count',
    'unresolved_count',
    'rejected_count',
    'secret_rotation_required_count',
  ] as const) {
    if (!isIntegerAtLeast(value.migration[field], 0)) return false;
  }
  if (typeof value.migration.legacy_file_restore_permitted !== 'boolean') return false;
  return isNullableIsoTimestamp(value.migration.rollback_window_expires_at);
};

const getWebhookStatus = async (): Promise<WebhookStatus> => {
  const status = await requestJson<unknown>('/admin/webhooks/status');
  if (!isWebhookStatus(status)) {
    throw new WebhookContractError(200, 'Webhook API returned an invalid status response');
  }
  return status;
};

const getCanonicalWebhooks = async (
  params: { limit?: number; offset?: number } = {},
): Promise<WebhookListResponse> => {
  const query = buildQueryString(params);
  const response = await requestJson<unknown>(`/admin/webhooks${query ? `?${query}` : ''}`);
  if (
    !isWebhookListResponse(response)
    || response.limit !== (params.limit ?? 50)
    || response.offset !== (params.offset ?? 0)
  ) {
    throw new WebhookContractError(200, 'Webhook API returned an invalid registration list');
  }
  return response;
};

const getCanonicalWebhook = async (
  id: number,
): Promise<StrongWebhookResponse<WebhookRegistration>> => {
  const webhookId = requireWebhookId(id);
  const response = requireWebhookRegistrationResponse(requireStatus(
    await requestJsonWithMetadata<unknown>(`/admin/webhooks/${webhookId}`),
    200,
  ));
  return requireStrongWebhookEtag(response, response.data, webhookId);
};

const createCanonicalWebhook = async (
  body: WebhookCreateRequest,
  key: string,
): Promise<StrongWebhookResponse<WebhookSecretResponse>> => {
  const response = requireWebhookSecretResponse(requireStatus(
    await requestJsonWithMetadata<unknown>('/admin/webhooks', {
      method: 'POST',
      headers: { 'Idempotency-Key': requireGeneratedIdempotencyKey(key) },
      body: JSON.stringify(body),
    }),
    201,
  ));
  if (
    response.data.replayed === false
    && !registrationMatchesCreate(response.data.registration, body)
  ) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned a registration that does not match the create command',
      response.requestId,
    );
  }
  return requireStrongWebhookEtag(response, response.data.registration);
};

const updateCanonicalWebhook = async (
  id: number,
  body: WebhookPatchRequest,
  etag: string,
): Promise<StrongWebhookResponse<WebhookRegistration>> => {
  const webhookId = requireWebhookId(id);
  const response = requireWebhookRegistrationResponse(requireStatus(
    await requestJsonWithMetadata<unknown>(`/admin/webhooks/${webhookId}`, {
      method: 'PATCH',
      headers: { 'If-Match': requireCallerWebhookEtag(webhookId, etag) },
      body: JSON.stringify(body),
    }),
    200,
  ));
  if (!registrationMatchesPatch(response.data, body)) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned a registration that does not match the update command',
      response.requestId,
    );
  }
  return requireStrongWebhookEtag(response, response.data, webhookId);
};

const deleteCanonicalWebhook = async (
  id: number,
  etag: string,
): Promise<WebhookDeleteResponse> => {
  const webhookId = requireWebhookId(id);
  const response = requireStatus(
    await requestJsonWithMetadata<WebhookDeleteResponse>(`/admin/webhooks/${webhookId}`, {
      method: 'DELETE',
      headers: { 'If-Match': requireCallerWebhookEtag(webhookId, etag) },
    }),
    200,
  );
  if (response.data?.deleted !== true || response.data.id !== webhookId) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned an invalid delete acknowledgement',
      response.requestId,
    );
  }
  return response.data;
};

const rotateCanonicalWebhookSecret = async (
  id: number,
  etag: string,
  key: string,
): Promise<StrongWebhookResponse<WebhookSecretResponse>> => {
  const webhookId = requireWebhookId(id);
  const response = requireWebhookSecretResponse(requireStatus(
    await requestJsonWithMetadata<unknown>(
      `/admin/webhooks/${webhookId}/rotate-secret`,
      {
        method: 'POST',
        headers: {
          'If-Match': requireCallerWebhookEtag(webhookId, etag),
          'Idempotency-Key': requireGeneratedIdempotencyKey(key),
        },
      },
    ),
    200,
  ));
  return requireStrongWebhookEtag(
    response,
    response.data.registration,
    webhookId,
  );
};

const isWebhookDeliveryAttempt = (value: unknown): value is WebhookDeliveryAttempt => {
  if (!isRecord(value) || !hasExactKeys(value, [
    'id',
    'sequence',
    'state',
    'request_timeout_seconds',
    'status_code',
    'latency_ms',
    'reason_code',
    'requested_retry_delay_seconds',
    'started_at',
    'finished_at',
  ])) return false;
  return isUuid4(value.id)
    && isIntegerBetween(value.sequence, 1, 4)
    && isOneOf(value.state, [
      'processing',
      'succeeded',
      'retryable',
      'failed',
      'canceled',
      'superseded',
      'outcome_unknown',
    ] as const)
    && isNullableIntegerBetween(value.request_timeout_seconds, 1, 30)
    && isNullableIntegerBetween(value.status_code, 100, 599)
    && isNullableIntegerBetween(value.latency_ms, 0, Number.MAX_SAFE_INTEGER)
    && (value.reason_code === null || isOneOf(value.reason_code, DELIVERY_REASONS))
    && isNullableIntegerBetween(value.requested_retry_delay_seconds, 1, 1_800)
    && isIsoTimestamp(value.started_at)
    && isNullableIsoTimestamp(value.finished_at);
};

const isWebhookDelivery = (value: unknown): value is WebhookDelivery => {
  if (!isRecord(value) || !hasExactKeys(value, [
    'id',
    'event_id',
    'event_type',
    'webhook_id',
    'kind',
    'state',
    'delivery_config_version',
    'secret_version',
    'attempt_count',
    'status_code',
    'latency_ms',
    'reason_code',
    'expires_at',
    'created_at',
    'updated_at',
    'terminal_at',
    'redelivery_of_id',
    'completed_after_config_change',
  ])) return false;
  return isUuid4(value.id)
    && isUuid4(value.event_id)
    && isBoundedString(value.event_type, 1, 64)
    && isIntegerAtLeast(value.webhook_id, 1)
    && isOneOf(value.kind, ['automatic', 'manual', 'test'] as const)
    && isOneOf(value.state, [
      'pending',
      'enqueue_claimed',
      'queued',
      'processing',
      'retry_wait',
      'succeeded',
      'dead',
      'canceled',
      'superseded',
    ] as const)
    && isIntegerAtLeast(value.delivery_config_version, 1)
    && isIntegerAtLeast(value.secret_version, 1)
    && isIntegerBetween(value.attempt_count, 0, 4)
    && isNullableIntegerBetween(value.status_code, 100, 599)
    && isNullableIntegerBetween(value.latency_ms, 0, Number.MAX_SAFE_INTEGER)
    && (value.reason_code === null || isOneOf(value.reason_code, DELIVERY_REASONS))
    && isIsoTimestamp(value.expires_at)
    && isIsoTimestamp(value.created_at)
    && isIsoTimestamp(value.updated_at)
    && isNullableIsoTimestamp(value.terminal_at)
    && (value.redelivery_of_id === null || isUuid4(value.redelivery_of_id))
    && typeof value.completed_after_config_change === 'boolean';
};

const parseWebhookDeliveryPage = (value: unknown): WebhookDeliveryListResponse => {
  if (
    !isRecord(value)
    || !hasAllowedKeys(
      value,
      ['items', 'total', 'limit', 'offset', 'pagination'],
      ['has_more', 'next_offset'],
    )
  ) {
    throw new WebhookContractError(200, 'Webhook API returned invalid delivery history');
  }
  if (
    !Array.isArray(value.items)
    || !isIntegerAtLeast(value.total, 0)
    || !isIntegerBetween(value.limit, 1, 100)
    || !isIntegerBetween(value.offset, 0, 1_000)
    || !hasValidWebhookPaginationEnvelope(value, {
      limit: value.limit,
      offset: value.offset,
      total: value.total,
    })
  ) {
    throw new WebhookContractError(200, 'Webhook API returned invalid delivery history');
  }
  const items = value.items.map((item) => {
    if (
      !isRecord(item)
      || !hasExactKeys(item, ['delivery', 'attempts'])
      || !isWebhookDelivery(item.delivery)
      || !Array.isArray(item.attempts)
      || item.attempts.length > 4
      || !item.attempts.every(isWebhookDeliveryAttempt)
    ) {
      throw new WebhookContractError(200, 'Webhook API returned invalid delivery history');
    }
    return { delivery: item.delivery, attempts: item.attempts };
  });
  return {
    items,
    total: value.total,
    limit: value.limit,
    offset: value.offset,
    pagination: value.pagination,
    has_more: value.has_more ?? value.pagination.has_more,
    next_offset: value.next_offset ?? value.pagination.next_offset,
  };
};

const isWebhookTestResponse = (value: unknown): value is WebhookTestResponse => (
  isRecord(value)
  && hasExactKeys(value, ['delivery', 'attempt', 'idempotent_replay', 'in_progress'])
  && isWebhookDelivery(value.delivery)
  && isWebhookDeliveryAttempt(value.attempt)
  && typeof value.idempotent_replay === 'boolean'
  && typeof value.in_progress === 'boolean'
);

const isWebhookRedeliveryResponse = (value: unknown): value is WebhookRedeliveryResponse => (
  isRecord(value)
  && hasExactKeys(value, ['delivery', 'idempotent_replay'])
  && isWebhookDelivery(value.delivery)
  && typeof value.idempotent_replay === 'boolean'
);

const getCanonicalWebhookDeliveries = async (
  id: number,
  params: { limit?: number; offset?: number } = {},
): Promise<WebhookDeliveryListResponse> => {
  const webhookId = requireWebhookId(id);
  const query = buildQueryString(params);
  const value = await requestJson<unknown>(
    `/admin/webhooks/${webhookId}/deliveries${query ? `?${query}` : ''}`,
  );
  return parseWebhookDeliveryPage(value);
};

const testCanonicalWebhook = async (
  id: number,
  body: WebhookTestRequest,
  etag: string,
  key: string,
): Promise<JsonResponse<WebhookTestResponse>> => {
  const webhookId = requireWebhookId(id);
  if (!isIntegerAtLeast(body.delivery_config_version, 1)) {
    throw new WebhookContractError(0, 'Webhook delivery configuration version is invalid');
  }
  const response = await requestJsonWithMetadata<unknown>(`/admin/webhooks/${webhookId}/test`, {
    method: 'POST',
    headers: {
      'If-Match': requireCallerWebhookEtag(webhookId, etag),
      'Idempotency-Key': requireGeneratedIdempotencyKey(key),
    },
    body: JSON.stringify(body),
  });
  if (
    ![200, 202].includes(response.status)
    || !isWebhookTestResponse(response.data)
    || (response.status === 200 && response.data.in_progress)
    || (response.status === 202 && !response.data.in_progress)
    || (response.status === 202 && response.retryAfterSeconds === null)
  ) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned an invalid persisted test response',
      response.requestId,
    );
  }
  return { ...response, data: response.data };
};

const redeliverCanonicalWebhook = async (
  id: number,
  deliveryId: string,
  body: WebhookRedeliveryRequest,
  etag: string,
  key: string,
): Promise<JsonResponse<WebhookRedeliveryResponse>> => {
  const webhookId = requireWebhookId(id);
  if (
    !isUuid4(deliveryId)
    || !isIntegerAtLeast(body.delivery_config_version, 1)
    || typeof body.confirm_changed_configuration !== 'boolean'
  ) {
    throw new WebhookContractError(0, 'Webhook redelivery request is invalid');
  }
  const response = requireStatus(
    await requestJsonWithMetadata<unknown>(
      `/admin/webhooks/${webhookId}/deliveries/${deliveryId}/redeliver`,
      {
        method: 'POST',
        headers: {
          'If-Match': requireCallerWebhookEtag(webhookId, etag),
          'Idempotency-Key': requireGeneratedIdempotencyKey(key),
        },
        body: JSON.stringify(body),
      },
    ),
    202,
  );
  if (!isWebhookRedeliveryResponse(response.data)) {
    throw new WebhookContractError(
      response.status,
      'Webhook API returned an invalid redelivery response',
      response.requestId,
    );
  }
  return { ...response, data: response.data };
};

export const canonicalWebhookApi = Object.freeze({
  getWebhookStatus,
  getWebhookCatalog: async (): Promise<WebhookCatalog> => {
    const catalog = await requestJson<unknown>('/admin/webhooks/catalog');
    if (!isWebhookCatalog(catalog)) {
      throw new WebhookContractError(200, 'Webhook API returned an invalid event catalog');
    }
    return catalog;
  },
  getWebhooks: getCanonicalWebhooks,
  getWebhook: getCanonicalWebhook,
  createWebhook: createCanonicalWebhook,
  updateWebhook: updateCanonicalWebhook,
  deleteWebhook: deleteCanonicalWebhook,
  rotateWebhookSecret: rotateCanonicalWebhookSecret,
  getWebhookDeliveries: getCanonicalWebhookDeliveries,
  testWebhook: testCanonicalWebhook,
  redeliverWebhook: redeliverCanonicalWebhook,
});

function requestRouterAnalytics(path: string, params?: Record<string, string>, signal?: AbortSignal) {
  const queryParams = params ? new URLSearchParams(params).toString() : '';
  return requestJson(`/admin/router-analytics/${path}${queryParams ? `?${queryParams}` : ''}`, { signal });
}

const isIncidentWebhookNotifyResponse = (
  value: unknown,
): value is IncidentWebhookNotifyResponse => (
  isRecord(value)
  && hasExactKeys(value, [
    'incident_id',
    'event_id',
    'event_type',
    'command_id',
    'accepted',
    'replayed',
  ])
  && isBoundedString(value.incident_id, 1, 256)
  && isUuid4(value.event_id)
  && value.event_type === 'incident.notify'
  && typeof value.command_id === 'string'
  && /^sha256:[0-9a-f]{64}$/.test(value.command_id)
  && value.accepted === true
  && typeof value.replayed === 'boolean'
);

const notifyIncidentWebhooks = async (
  incidentId: string,
  body: IncidentWebhookNotifyRequest,
  key: string,
): Promise<IncidentWebhookNotifyResponse> => {
  const normalizedIncidentId = incidentId.trim();
  if (
    !isBoundedString(normalizedIncidentId, 1, 256)
    || (body.narrative !== null && !isBoundedString(body.narrative, 0, 4_096))
    || !Number.isSafeInteger(body.expected_resource_version)
    || body.expected_resource_version < 1
  ) {
    throw new WebhookContractError(0, 'Incident webhook command is invalid');
  }
  const response = requireStatus(
    await requestJsonWithMetadata<unknown>(
      `/admin/incidents/${encodeURIComponent(normalizedIncidentId)}/notify-webhooks`,
      {
        method: 'POST',
        headers: { 'Idempotency-Key': requireGeneratedIdempotencyKey(key) },
        body: JSON.stringify(body),
      },
    ),
    202,
  );
  if (
    !isIncidentWebhookNotifyResponse(response.data)
    || response.data.incident_id !== normalizedIncidentId
  ) {
    throw new WebhookContractError(
      response.status,
      'Incident webhook API returned an invalid response',
      response.requestId,
    );
  }
  return response.data;
};

const isIncidentNotifyResponse = (value: unknown): value is IncidentNotifyResponse => {
  if (!isRecord(value) || !hasExactKeys(value, [
    'incident_id',
    'command_id',
    'replayed',
    'notifications',
  ])) return false;
  if (
    !isBoundedString(value.incident_id, 1, 256)
    || typeof value.command_id !== 'string'
    || !/^sha256:[0-9a-f]{64}$/.test(value.command_id)
    || typeof value.replayed !== 'boolean'
    || !Array.isArray(value.notifications)
    || value.notifications.length > 100
  ) return false;
  const emails = new Set<string>();
  for (const notification of value.notifications) {
    if (!isRecord(notification) || !hasExactKeys(notification, [
      'email',
      'status',
      'error',
    ])) return false;
    if (
      !isBoundedString(notification.email, 3, 320)
      || emails.has(notification.email)
      || !isOneOf(notification.status, ['sent', 'failed', 'unknown'] as const)
      || (
        notification.error !== null
        && !isBoundedString(notification.error, 1, 200)
      )
      || (notification.status === 'sent' && notification.error !== null)
    ) return false;
    emails.add(notification.email);
  }
  return true;
};

const notifyIncidentStakeholders = async (
  incidentId: string,
  body: { recipients: string[]; message?: string },
  key: string,
): Promise<IncidentNotifyResponse> => {
  const normalizedIncidentId = incidentId.trim();
  if (
    !isBoundedString(normalizedIncidentId, 1, 256)
    || !Array.isArray(body.recipients)
    || body.recipients.length < 1
    || body.recipients.length > 100
    || !body.recipients.every((email) => isBoundedString(email, 3, 320))
    || (body.message !== undefined && !isBoundedString(body.message, 0, 4_096))
  ) {
    throw new WebhookContractError(0, 'Incident stakeholder command is invalid');
  }
  const response = requireStatus(
    await requestJsonWithMetadata<unknown>(
      `/admin/incidents/${encodeURIComponent(normalizedIncidentId)}/notify`,
      {
        method: 'POST',
        headers: { 'Idempotency-Key': requireGeneratedIdempotencyKey(key) },
        body: JSON.stringify(body),
      },
    ),
    200,
  );
  if (
    !isIncidentNotifyResponse(response.data)
    || response.data.incident_id !== normalizedIncidentId
  ) {
    throw new WebhookContractError(
      response.status,
      'Incident stakeholder API returned an invalid response',
      response.requestId,
    );
  }
  return response.data;
};

export async function getTeam(teamId: string) {
  return await requestJson(`/admin/teams/${encodeURIComponent(teamId)}`);
}

export async function getTeamMembers(teamId: string) {
  return await requestJson(`/admin/teams/${encodeURIComponent(teamId)}/members`);
}

export async function addTeamMember(teamId: string, member: AddTeamMemberInput) {
  const payload = normalizeTeamMemberInput(member);
  return await requestJson(`/admin/teams/${encodeURIComponent(teamId)}/members`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function removeTeamMember(teamId: string, memberId: string | number) {
  const memberValue = String(memberId).trim();
  if (!memberValue) {
    throw new Error('memberId is required');
  }
  return await requestJson(`/admin/teams/${encodeURIComponent(teamId)}/members/${encodeURIComponent(memberValue)}`, {
    method: 'DELETE',
  });
}

function providerKeyMetadata(response: unknown, kind: 'org' | 'user', id: number): ProviderSecret[] {
  const envelope = response as { user_id?: number; items?: Record<string, unknown>[] } | null;
  if (!Array.isArray(envelope?.items) || (kind === 'user' && envelope.user_id !== id)) {
    throw new Error('Provider key scope unavailable');
  }
  return envelope.items.map(row => {
    if (!row || typeof row.provider !== 'string' || (kind === 'org' && (row.scope_type !== 'org' || row.scope_id !== id))) {
      throw new Error('Unexpected provider key scope');
    }
    return {
      provider: row.provider,
      key_hint: typeof row.key_hint === 'string' ? row.key_hint : null,
      last_used_at: typeof row.last_used_at === 'string' ? row.last_used_at : null,
    };
  });
}

/**
 * API client for tldw_server admin operations
 */
async function getSubscriptionsPage(params: Record<string, QueryParamValue> = {}, signal?: AbortSignal) {
  const query = buildQueryString(params);
  const page = await requestJson<{ items: Subscription[]; total: number }>(
    `/admin/billing/subscriptions${query ? `?${query}` : ''}`, { signal }
  );
  if (!Array.isArray(page?.items) || !Number.isSafeInteger(page.total) || page.total < 0) {
    throw new Error('Invalid subscription ledger response');
  }
  return page;
}

export const api = {
  // ============================================
  // Dashboard & Stats
  // ============================================
  getDashboardStats: () => requestJson('/admin/stats'),
  getRealtimeStats: () =>
    requestJson<{
      active_sessions: number;
      tokens_today: { prompt: number; completion: number; total: number };
    }>('/admin/stats/realtime'),
  getDashboardActivity: (days = 7, params?: { granularity?: 'hour' | 'day' | 'auto' }) => {
    const query = new URLSearchParams({ days: String(days) });
    if (params?.granularity) {
      query.set('granularity', params.granularity);
    }
    return requestJson<DashboardActivityApiResponse>(`/admin/activity?${query.toString()}`);
  },

  // ============================================
  // User Management
  // ============================================
  getUsersPage: async (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    const response = await requestJson(`/admin/users${queryParams ? `?${queryParams}` : ''}`);
    const { items, total, limit } = normalizePagedResponse<UserWithKeyCount>(response, ['users', 'items']);
    const record = response && typeof response === 'object'
      ? (response as Record<string, unknown>)
      : {};
    const page = typeof record.page === 'number' ? record.page : 1;
    const pages = typeof record.pages === 'number'
      ? record.pages
      : (typeof limit === 'number' && limit > 0 ? Math.ceil(total / limit) : 1);
    return {
      items,
      total,
      page,
      limit: limit ?? items.length,
      pages,
    };
  },
  getUsers: async (params?: Record<string, string>) => {
    const response = await api.getUsersPage(params);
    return response.items;
  },
  createUser: (data: Record<string, unknown>) => requestJson('/admin/users', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  getUser: (userId: string) => requestJson<User & { can_manage: boolean }>(`/admin/users/${userId}`),
  getUserOrgMemberships: (userId: string) => requestJson<OrgMembership[]>(`/admin/users/${userId}/org-memberships`),
  getUserTeamMemberships: (userId: string) => requestJson<TeamMembership[]>(`/admin/users/${userId}/team-memberships`),
  getUserEffectivePermissions: (userId: string) =>
    requestJson<EffectivePermissionsResponse>(`/admin/users/${userId}/effective-permissions`),
  getUserSessions: (userId: string) => requestJson(`/admin/users/${userId}/sessions`),
  revokeUserSession: (userId: string, sessionId: string, data: { reason: string; admin_password?: string | null }) =>
    requestJson(`/admin/users/${userId}/sessions/${sessionId}`, {
      method: 'DELETE',
      body: JSON.stringify(data),
    }),
  revokeAllUserSessions: (userId: string, data: { reason: string; admin_password?: string | null }) =>
    requestJson(`/admin/users/${userId}/sessions/revoke-all`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getUserMfaStatus: (userId: string) => requestJson(`/admin/users/${userId}/mfa`),
  getUserMfaStatusBulk: (userIds: number[]) =>
    requestJson<{ mfa_status: Record<string, boolean>; failed_user_ids: number[] }>(`/admin/users/mfa/bulk?ids=${userIds.join(',')}`),
  disableUserMfa: (userId: string, data: { reason: string; admin_password?: string | null }) =>
    requestJson(`/admin/users/${userId}/mfa/disable`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  setUserMfaRequirement: (userId: string, data: { require_mfa: boolean; reason: string; admin_password?: string | null }) =>
    requestJson(`/admin/users/${userId}/mfa/require`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateUser: (userId: string, data: Record<string, unknown>) => requestJson(`/admin/users/${userId}`, {
    method: 'PUT',
    body: JSON.stringify(data),
  }),
  resetUserPassword: (
    userId: string,
    data: { temporary_password: string; force_password_change?: boolean; reason: string; admin_password?: string | null }
  ) => requestJson(`/admin/users/${userId}/reset-password`, {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  securityUnlockUser: (userId: string, data: { reason: string; admin_password?: string | null }) =>
    requestJson<{ unlocked: boolean }>(`/admin/users/${userId}/security-unlock`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteUser: (userId: string, data: { reason: string; admin_password?: string | null }) => requestJson(`/admin/users/${userId}`, {
    method: 'DELETE',
    body: JSON.stringify(data),
  }),
  inviteUser: (data: { email: string; role: string; expiry_days?: number }) => requestJson('/admin/users/invite', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  getInvitations: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/users/invitations${queryParams ? `?${queryParams}` : ''}`);
  },
  revokeInvitation: (invitationId: string) => requestJson(`/admin/users/invitations/${encodeURIComponent(invitationId)}`, {
    method: 'DELETE',
  }),
  resendInvitation: (invitationId: string) => requestJson(`/admin/users/invitations/${encodeURIComponent(invitationId)}/resend`, {
    method: 'POST',
  }),
  getCurrentUser: () => requestJson<User>('/users/me'),
  getCurrentUserCapabilities: () => requestJson<{ user_id: number | null; can_access_admin: boolean }>('/users/me/capabilities'),

  // ============================================
  // Registration Codes
  // ============================================
  getRegistrationSettings: () => requestJson('/admin/registration-settings'),
  updateRegistrationSettings: (data: Record<string, unknown>) => requestJson('/admin/registration-settings', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  getRegistrationCodes: async (includeExpired: boolean = false) => {
    const response = await requestJson(`/admin/registration-codes?include_expired=${includeExpired}`);
    return normalizeListResponse<RegistrationCode>(response, ['codes', 'items']);
  },
  createRegistrationCode: (data: Record<string, unknown>) => requestJson('/admin/registration-codes', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  deleteRegistrationCode: (codeId: number | string) => requestJson(`/admin/registration-codes/${codeId}`, {
    method: 'DELETE',
  }),

  // ============================================
  // API Key Management
  // ============================================
  getApiKeyInventory: (params: Record<string, string>) =>
    requestJson<ApiKeyInventoryPage>(`/admin/api-keys/inventory?${new URLSearchParams(params)}`),
  getUserApiKeys: (
    userId: string,
    params?: {
      include_revoked?: boolean;
    }
  ) => {
    const query = new URLSearchParams();
    if (params?.include_revoked !== undefined) {
      query.set('include_revoked', String(params.include_revoked));
    }
    const suffix = query.toString() ? `?${query.toString()}` : '';
    return requestJson<ApiKey[]>(`/admin/users/${userId}/api-keys${suffix}`);
  },
  createApiKey: (userId: string, data: Record<string, unknown>) => requestJson<ApiKeyMutationResponse>(`/admin/users/${userId}/api-keys`, {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  rotateApiKey: (userId: string, keyId: string) => requestJson<ApiKeyMutationResponse>(`/admin/users/${userId}/api-keys/${keyId}/rotate`, {
    method: 'POST',
    body: JSON.stringify({}),
  }),
  revokeApiKey: (userId: string, keyId: string) => requestJson(`/admin/users/${userId}/api-keys/${keyId}`, {
    method: 'DELETE',
  }),
  getApiKeyAuditLog: (keyId: string) => requestJson(`/admin/api-keys/${keyId}/audit-log`),
  getApiKeyUsage: (keyId: string) => requestJson<ApiKeyUsageSummary>(`/admin/api-keys/${keyId}/usage`),
  getTopApiKeyUsage: (limit: number = 10) => requestJson<ApiKeyUsageTopResponse>(`/admin/api-keys/usage/top?limit=${limit}`),

  // ============================================
  // Organizations
  // ============================================
  getOrganizationsPage: async (params?: Record<string, string>) => {
    const query = new URLSearchParams(params).toString();
    const response = await requestJson(`/admin/orgs${query ? `?${query}` : ''}`);
    return normalizePagedResponse<Organization>(response, ['items']);
  },
  getOrganizations: async (filters?: { q?: string; org_id?: string }): Promise<Organization[]> => {
    const organizations: Organization[] = [];
    let offset = 0;
    for (;;) {
      const page = await api.getOrganizationsPage({ ...filters, limit: '100', offset: String(offset) });
      organizations.push(...page.items);
      offset += page.items.length;
      if (offset >= page.total || page.items.length === 0) return organizations;
    }
  },
  getOrganization: (orgId: string) => requestJson<Organization>(`/orgs/${orgId}`),
  createOrganization: (data: Record<string, unknown>) => requestJson('/admin/orgs', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  updateOrganization: (orgId: string, data: Record<string, unknown>) => requestJson(`/orgs/${orgId}`, {
    method: 'PATCH',
    body: JSON.stringify(data),
  }),
  deleteOrganization: (orgId: string) => requestJson(`/orgs/${orgId}`, {
    method: 'DELETE',
  }),
  getOrgMembers: (orgId: string) => requestJson<OrgMember[]>(`/admin/orgs/${orgId}/members`),
  addOrgMember: (orgId: string, data: Record<string, unknown>) => requestJson(`/admin/orgs/${orgId}/members`, {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  removeOrgMember: (orgId: string, userId: string) => requestJson(`/admin/orgs/${orgId}/members/${userId}`, {
    method: 'DELETE',
  }),
  updateOrgMemberRole: (orgId: string, userId: string, data: Record<string, unknown>) => requestJson(`/admin/orgs/${orgId}/members/${userId}`, {
    method: 'PATCH',
    body: JSON.stringify(data),
  }),
  createOrgInvite: (orgId: string, data: OrganizationInviteCreate) => requestJson<OrganizationInvite>(`/orgs/${encodeURIComponent(orgId)}/invites`, {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  getOrgInvites: (orgId: string, params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson<{ items: OrganizationInvite[]; total: number }>(`/orgs/${encodeURIComponent(orgId)}/invites${queryParams ? `?${queryParams}` : ''}`);
  },
  revokeOrgInvite: (orgId: string, inviteId: string) =>
    requestJson(`/orgs/${encodeURIComponent(orgId)}/invites/${encodeURIComponent(inviteId)}`, {
      method: 'DELETE',
    }),

  // ============================================
  // Teams
  // ============================================
  getTeam,
  getTeams: (orgId: string, page?: { limit: number; offset: number }) => requestJson<Team[]>(
    `/admin/orgs/${orgId}/teams${page ? `?limit=${page.limit}&offset=${page.offset}` : ''}`
  ),
  createTeam: (orgId: string, data: Record<string, unknown>) => requestJson(`/admin/orgs/${orgId}/teams`, {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  updateTeam: (orgId: string, teamId: string, data: Record<string, unknown>) =>
    requestJson(`/orgs/${orgId}/teams/${teamId}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  deleteTeam: (orgId: string, teamId: string) =>
    requestJson(`/orgs/${orgId}/teams/${teamId}`, {
      method: 'DELETE',
    }),
  getTeamMembers,
  addTeamMember,
  updateTeamMemberRole: (teamId: string, memberId: string | number, data: Record<string, unknown>) =>
    requestJson(`/admin/teams/${encodeURIComponent(teamId)}/members/${encodeURIComponent(String(memberId))}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  removeTeamMember,

  // ============================================
  // Roles & Permissions (RBAC)
  // ============================================
  getRoleMatrixPage: (page: number, limit: number) => requestJson<RolePermissionMatrixPage>(
    `/admin/roles/matrix?roles_limit=${limit}&roles_offset=${(page - 1) * limit}`
  ),
  getRoles: () => requestJson('/admin/roles'),
  getRole: (roleId: string) => requestJson(`/admin/roles/${roleId}`),
  createRole: (data: Record<string, unknown>) => requestJson('/admin/roles', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  updateRole: (roleId: string, data: { description: string | null }) => requestJson(`/admin/roles/${encodeURIComponent(roleId)}`, {
    method: 'PATCH',
    body: JSON.stringify(data),
  }),
  deleteRole: (roleId: string) => requestJson(`/admin/roles/${roleId}`, {
    method: 'DELETE',
  }),
  getRolePermissions: (roleId: string) => requestJson(`/admin/roles/${roleId}/permissions`),
  assignPermissionToRole: (roleId: string, permissionId: string) => requestJson(`/admin/roles/${roleId}/permissions/${permissionId}`, {
    method: 'POST',
  }),
  removePermissionFromRole: (roleId: string, permissionId: string) => requestJson(`/admin/roles/${roleId}/permissions/${permissionId}`, {
    method: 'DELETE',
  }),
  getRoleUsers: (roleId: string, limit: number, offset: number) =>
    requestJson<{ items: Pick<User, 'id' | 'username' | 'email'>[]; total: number }>(
      `/admin/roles/${encodeURIComponent(roleId)}/users?limit=${limit}&offset=${offset}`
    ),
  getPermissions: () => requestJson('/admin/permissions'),
  getPermission: (permId: string) => requestJson(`/admin/permissions/${permId}`),
  createPermission: (data: Record<string, unknown>) => requestJson('/admin/permissions', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  updatePermission: (permId: string, data: Record<string, unknown>) => requestJson(`/admin/permissions/${permId}`, {
    method: 'PUT',
    body: JSON.stringify(data),
  }),
  deleteToolPermission: (name: string) => requestJson(`/admin/permissions/tools/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  }),
  // Tool permissions
  getToolPermissions: () => requestJson('/admin/tool-permissions'),
  assignToolPermission: (data: Record<string, unknown>) => requestJson('/admin/tool-permissions', {
    method: 'POST',
    body: JSON.stringify(data),
  }),

  // ============================================
  // Provider Secrets (BYOK)
  // ============================================
  getByokUsagePage: (params: Record<string, QueryParamValue>, signal?: AbortSignal) =>
    requestJson<ByokUsagePage>(`/admin/byok/usage?${buildQueryString(params)}`, { signal }),
  getUserByokKeys: async (userId: string) =>
    providerKeyMetadata(await api.getAdminUserByokKeys(userId), 'user', Number(userId)),
  getAdminUserByokKeys: (userId: string) => requestJson(`/admin/keys/users/${encodeURIComponent(userId)}`),
  deleteUserByokKey: (userId: string, provider: string) =>
    requestJson(`/admin/keys/users/${encodeURIComponent(userId)}/${encodeURIComponent(provider)}`, { method: 'DELETE' }),
  getOrgByokKeys: async (orgId: string) =>
    providerKeyMetadata(await requestJson(`/orgs/${encodeURIComponent(orgId)}/keys/shared`), 'org', Number(orgId)),
  getPlatformOrgByokKeys: async (orgId: number) =>
    providerKeyMetadata(await api.getSharedProviderKeys({ scope_type: 'org', scope_id: orgId }), 'org', orgId),
  createOrgByokKey: (orgId: string, data: { provider: string; api_key: string }) =>
    requestJson(`/orgs/${encodeURIComponent(orgId)}/keys/shared`, { method: 'POST', body: JSON.stringify(data) }),
  deleteOrgByokKey: (orgId: string, provider: string) =>
    requestJson(`/orgs/${encodeURIComponent(orgId)}/keys/shared/${encodeURIComponent(provider)}`, { method: 'DELETE' }),
  getOpenAIOAuthStatus: () => requestJson('/users/keys/openai/oauth/status'),
  startOpenAIOAuth: (data?: { credential_fields?: Record<string, unknown>; return_path?: string }) =>
    requestJson('/users/keys/openai/oauth/authorize', {
      method: 'POST',
      body: JSON.stringify(data ?? {}),
    }),
  refreshOpenAIOAuth: () => requestJson('/users/keys/openai/oauth/refresh', {
    method: 'POST',
  }),
  disconnectOpenAIOAuth: () => requestJson('/users/keys/openai/oauth', {
    method: 'DELETE',
  }),
  switchOpenAICredentialSource: (authSource: 'api_key' | 'oauth') =>
    requestJson('/users/keys/openai/source', {
      method: 'POST',
      body: JSON.stringify({ auth_source: authSource }),
    }),

  // ============================================
  // Budgets
  // ============================================
  getBudgets: (params?: Record<string, string>, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/budgets${queryParams ? `?${queryParams}` : ''}`, { signal });
  },
  updateBudget: async (orgId: string, data: Record<string, unknown>) => {
    const normalizedOrgId = Number(orgId);
    if (!Number.isInteger(normalizedOrgId) || normalizedOrgId <= 0) {
      throw new Error('Invalid organization ID');
    }
    try {
      return await requestJson(`/admin/budgets/${encodeURIComponent(String(normalizedOrgId))}`, {
        method: 'PUT',
        body: JSON.stringify(data),
      });
    } catch (error: unknown) {
      if (error instanceof ApiError && [404, 405].includes(error.status)) {
        return requestJson('/admin/budgets', {
          method: 'POST',
          body: JSON.stringify({
            org_id: normalizedOrgId,
            ...data,
          }),
        });
      }
      throw error;
    }
  },

  // ============================================
  // Data Ops
  // ============================================
  getBackups: (params?: Record<string, string>, options?: RequestInit) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson<BackupsResponse>(`/admin/backups${queryParams ? `?${queryParams}` : ''}`, options);
  },
  createBackup: (data: Record<string, unknown>) => requestJson('/admin/backups', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  restoreBackup: (backupId: string, data: Record<string, unknown>) =>
    requestJson(`/admin/backups/${encodeURIComponent(backupId)}/restore`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  listBackupSchedules: (params?: Record<string, string>, options?: RequestInit) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson<BackupScheduleListResponse>(
      `/admin/backup-schedules${queryParams ? `?${queryParams}` : ''}`,
      options
    );
  },
  createBackupSchedule: (data: Record<string, unknown>) =>
    requestJson<BackupScheduleMutationResponse>('/admin/backup-schedules', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateBackupSchedule: (scheduleId: string, data: Record<string, unknown>) =>
    requestJson<BackupScheduleMutationResponse>(`/admin/backup-schedules/${encodeURIComponent(scheduleId)}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  pauseBackupSchedule: (scheduleId: string) =>
    requestJson<BackupScheduleMutationResponse>(`/admin/backup-schedules/${encodeURIComponent(scheduleId)}/pause`, {
      method: 'POST',
    }),
  resumeBackupSchedule: (scheduleId: string) =>
    requestJson<BackupScheduleMutationResponse>(`/admin/backup-schedules/${encodeURIComponent(scheduleId)}/resume`, {
      method: 'POST',
    }),
  deleteBackupSchedule: (scheduleId: string) =>
    requestJson<BackupScheduleMutationResponse>(`/admin/backup-schedules/${encodeURIComponent(scheduleId)}`, {
      method: 'DELETE',
    }),
  getRetentionPolicies: () => requestJson<RetentionPoliciesResponse>('/admin/retention-policies'),
  previewRetentionPolicyImpact: (policyKey: string, data: Record<string, unknown>) =>
    requestJson<RetentionPolicyPreviewResponse>(`/admin/retention-policies/${encodeURIComponent(policyKey)}/preview`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateRetentionPolicy: (policyKey: string, data: Record<string, unknown>) =>
    requestJson(`/admin/retention-policies/${encodeURIComponent(policyKey)}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    }),
  previewDataSubjectRequest: (data: Record<string, unknown>) =>
    requestJson('/admin/data-subject-requests/preview', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  listDataSubjectRequests: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/data-subject-requests${queryParams ? `?${queryParams}` : ''}`);
  },
  createDataSubjectRequest: (data: Record<string, unknown>) =>
    requestJson('/admin/data-subject-requests', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  // ============================================
  // System Ops
  // ============================================
  getSystemLogs: (params?: Record<string, string>, options?: RequestInit) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/system/logs${queryParams ? `?${queryParams}` : ''}`, options);
  },
  getMaintenanceMode: (options?: RequestInit) => requestJson('/admin/maintenance', options),
  updateMaintenanceMode: (data: Record<string, unknown>) => requestJson('/admin/maintenance', {
    method: 'PUT',
    body: JSON.stringify(data),
  }),
  getFeatureFlags: (params?: Record<string, string>, options?: RequestInit) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/feature-flags${queryParams ? `?${queryParams}` : ''}`, options);
  },
  upsertFeatureFlag: (flagKey: string, data: Record<string, unknown>) =>
    requestJson(`/admin/feature-flags/${encodeURIComponent(flagKey)}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    }),
  deleteFeatureFlag: (flagKey: string, params: Record<string, string>, reason?: string) => {
    const queryParams = new URLSearchParams(params).toString();
    return requestJson(`/admin/feature-flags/${encodeURIComponent(flagKey)}?${queryParams}`, {
      method: 'DELETE',
      ...(reason ? { body: JSON.stringify({ reason }) } : {}),
    });
  },
  getIncidents: (params?: Record<string, string>, options?: RequestInit) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson<IncidentsResponse>(
      `/admin/incidents${queryParams ? `?${queryParams}` : ''}`,
      options
    );
  },
  createIncident: (data: Record<string, unknown>) => requestJson<IncidentItem>('/admin/incidents', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  updateIncident: (incidentId: string, data: Record<string, unknown>) =>
    requestJson<IncidentItem>(`/admin/incidents/${encodeURIComponent(incidentId)}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  addIncidentEvent: (incidentId: string, data: Record<string, unknown>) =>
    requestJson<IncidentItem>(`/admin/incidents/${encodeURIComponent(incidentId)}/events`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteIncident: (incidentId: string) =>
    requestJson(`/admin/incidents/${encodeURIComponent(incidentId)}`, {
      method: 'DELETE',
    }),
  notifyIncidentStakeholders,
  notifyIncidentWebhooks,
  getIncidentSlaMetrics: () =>
    requestJson<{
      total_incidents: number;
      resolved_count: number;
      acknowledged_count: number;
      avg_mtta_minutes: number | null;
      avg_mttr_minutes: number | null;
      p95_mtta_minutes: number | null;
      p95_mttr_minutes: number | null;
    }>('/admin/incidents/metrics/sla'),

  // ============================================
  // Email Delivery Log
  // ============================================
  getEmailDeliveries: (params?: { limit?: number; offset?: number; status?: string }) => {
    const qs = buildQueryString(params);
    return requestJson<EmailDeliveryListResponse>(`/admin/email/deliveries${qs ? `?${qs}` : ''}`);
  },

  // ============================================
  // Audit Logs
  // ============================================
  getAuditLogs: async (params?: Record<string, string>, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    const response = await requestJson(`/admin/audit-log${queryParams ? `?${queryParams}` : ''}`, { signal });
    const { items, total, limit, offset } = normalizePagedResponse(
      response,
      ['entries', 'items']
    );
    const mapped: AuditLog[] = items.map((entry) => {
      const record = entry as Record<string, unknown>;
      const rawDetails = record.details;
      let details: Record<string, unknown> | undefined;
      if (rawDetails && typeof rawDetails === 'string') {
        try {
          const parsed = JSON.parse(rawDetails);
          details = (parsed && typeof parsed === 'object')
            ? (parsed as Record<string, unknown>)
            : { value: parsed };
        } catch {
          details = { value: rawDetails };
        }
      } else if (rawDetails && typeof rawDetails === 'object') {
        details = rawDetails as Record<string, unknown>;
      }
      return {
        id: String(record.id ?? ''),
        timestamp: (record.timestamp ?? record.created_at ?? '') as string,
        user_id: Number(record.user_id ?? 0),
        action: String(record.action ?? ''),
        resource: String(record.resource ?? record.resource_type ?? ''),
        details,
        ip_address: record.ip_address ? String(record.ip_address) : undefined,
        username: record.username ? String(record.username) : undefined,
        request_id: record.request_id ? String(record.request_id)
          : record.context_request_id ? String(record.context_request_id)
          : undefined,
        raw: record,
      };
    });
    return { entries: mapped, total, limit, offset };
  },

  // ============================================
  // Error Breakdown (10.4)
  // ============================================
  getErrorBreakdown: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/errors/breakdown${queryParams ? `?${queryParams}` : ''}`);
  },

  // ============================================
  // Rate Limit Summary (10.5)
  // ============================================
  getRateLimitSummary: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/rate-limits/summary${queryParams ? `?${queryParams}` : ''}`);
  },

  // ============================================
  // Configuration
  // ============================================
  getSetupStatus: () => requestJson('/setup/status'),
  getConfig: () => requestJson('/setup/config'),
  updateConfig: (data: Record<string, unknown>) => requestJson('/setup/config', {
    method: 'POST',
    body: JSON.stringify(data),
  }),

  // ============================================
  // Config Profiles & Editing
  // ============================================
  getEffectiveConfig: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/config/effective${queryParams ? `?${queryParams}` : ''}`);
  },
  getConfigProfiles: () => requestJson('/admin/config/profiles'),
  snapshotConfigProfile: (data: { name: string; description?: string }) =>
    requestJson('/admin/config/profiles/snapshot', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getConfigProfile: (name: string) =>
    requestJson(`/admin/config/profiles/${encodeURIComponent(name)}`),
  restoreConfigProfile: (name: string) =>
    requestJson(`/admin/config/profiles/${encodeURIComponent(name)}/restore`, {
      method: 'POST',
    }),
  deleteConfigProfile: (name: string) =>
    requestJson(`/admin/config/profiles/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),
  updateConfigSection: (section: string, values: Record<string, string>) =>
    requestJson(`/admin/config/sections/${encodeURIComponent(section)}`, {
      method: 'PUT',
      body: JSON.stringify({ values }),
    }),
  exportConfig: () => requestJson('/admin/config/export'),
  importConfig: (sections: Record<string, Record<string, string>>) =>
    requestJson('/admin/config/import', {
      method: 'POST',
      body: JSON.stringify({ sections }),
    }),

  // ============================================
  // LLM Providers
  // ============================================
  getLLMProviders: () => requestJson('/llm/providers'),
  getLLMProviderOverrides: () => requestJson('/admin/llm/providers/overrides'),
  getLLMProviderOverride: (provider: string) => requestJson(`/admin/llm/providers/overrides/${encodeURIComponent(provider)}`),
  updateLLMProviderOverride: (provider: string, data: Record<string, unknown>) => requestJson(`/admin/llm/providers/overrides/${encodeURIComponent(provider)}`, {
    method: 'PUT',
    body: JSON.stringify(data),
  }),
  deleteLLMProviderOverride: (provider: string) => requestJson(`/admin/llm/providers/overrides/${encodeURIComponent(provider)}`, {
    method: 'DELETE',
  }),
  testLLMProvider: (data: Record<string, unknown>) => requestJson('/admin/llm/providers/test', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  getLLMProvidersHealth: () => requestJson('/admin/llm/providers/health'),

  // ============================================
  // Monitoring
  // ============================================
  getWatchlists: () => requestJson('/monitoring/watchlists'),
  createWatchlist: <T extends object>(data: T) => requestJson('/monitoring/watchlists', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  updateWatchlist: <T extends object>(watchlistId: string, data: T) => requestJson(`/monitoring/watchlists/${watchlistId}`, {
    method: 'PUT',
    body: JSON.stringify(data),
  }),
  deleteWatchlist: (watchlistId: string) => requestJson(`/monitoring/watchlists/${watchlistId}`, {
    method: 'DELETE',
  }),
  getAlerts: () => requestJson('/monitoring/alerts'),
  getAdminAlertHistory: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/monitoring/alerts/history${queryParams ? `?${queryParams}` : ''}`);
  },
  getAdminAlertRules: () => requestJson('/admin/monitoring/alert-rules'),
  createAdminAlertRule: (data: Record<string, unknown>) => requestJson('/admin/monitoring/alert-rules', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  deleteAdminAlertRule: (ruleId: string) => requestJson(`/admin/monitoring/alert-rules/${encodeURIComponent(ruleId)}`, {
    method: 'DELETE',
  }),
  acknowledgeAlert: (alertId: string) => requestJson(`/monitoring/alerts/${alertId}/acknowledge`, {
    method: 'POST',
  }),
  dismissAlert: (alertId: string) => requestJson(`/monitoring/alerts/${alertId}`, {
    method: 'DELETE',
  }),
  assignAdminAlert: (alertIdentity: string, data: Record<string, unknown>) => requestJson(
    `/admin/monitoring/alerts/${encodeURIComponent(alertIdentity)}/assign`,
    {
      method: 'POST',
      body: JSON.stringify(data),
    }
  ),
  snoozeAdminAlert: (alertIdentity: string, data: Record<string, unknown>) => requestJson(
    `/admin/monitoring/alerts/${encodeURIComponent(alertIdentity)}/snooze`,
    {
      method: 'POST',
      body: JSON.stringify(data),
    }
  ),
  escalateAdminAlert: (alertIdentity: string, data: Record<string, unknown>) => requestJson(
    `/admin/monitoring/alerts/${encodeURIComponent(alertIdentity)}/escalate`,
    {
      method: 'POST',
      body: JSON.stringify(data),
    }
  ),
  getMonitoringMetrics: (params?: Record<string, string>, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/monitoring/metrics${queryParams ? `?${queryParams}` : ''}`, { signal });
  },
  getHealth: () => requestJson('/health'),
  getHealthMetrics: () => requestJson('/health/metrics'),
  getLlmHealth: () => requestJson('/llm/health'),
  getTtsHealth: () => requestJson('/audio/health'),
  getSttHealth: () => requestJson('/audio/transcriptions/health'),
  getEmbeddingsHealth: () => requestJson('/embeddings/health'),
  getMetrics: () => requestJson('/metrics'),
  getMetricsText: () => requestText('/metrics/text'),
  getRagHealth: () => requestJson('/rag/health'),

  // ============================================
  // Jobs
  // ============================================
  getJobs: (params?: Record<string, string>, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/jobs/list${queryParams ? `?${queryParams}` : ''}`, { signal });
  },
  getJobDetail: (jobId: string | number, params?: Record<string, string>, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/jobs/${encodeURIComponent(String(jobId))}${queryParams ? `?${queryParams}` : ''}`, { signal });
  },
  getJobsThroughput: (params: Record<string, string>, signal?: AbortSignal) =>
    requestJson<{ completed: number; average_processing_seconds: number | null }>(
      `/jobs/throughput?${new URLSearchParams(params)}`, { signal }
    ),
  getJobsStats: (params?: Record<string, string>, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/jobs/stats${queryParams ? `?${queryParams}` : ''}`, { signal });
  },
  getJobsStale: (params?: Record<string, string>, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/jobs/stale${queryParams ? `?${queryParams}` : ''}`, { signal });
  },
  cancelJobs: (data: Record<string, unknown>) => requestJson<{ affected: number }>('/jobs/batch/cancel', {
    method: 'POST',
    headers: { 'X-Confirm': 'true' },
    body: JSON.stringify(data),
  }),
  retryJobsNow: (data: Record<string, unknown>) => requestJson<{ affected: number }>('/jobs/retry-now', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  requeueQuarantinedJobs: (data: Record<string, unknown>) => requestJson<{ affected: number }>('/jobs/batch/requeue_quarantined', {
    method: 'POST',
    headers: { 'X-Confirm': 'true' },
    body: JSON.stringify(data),
  }),

  // ============================================
  // Usage Analytics
  // ============================================
  getUsageDaily: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/usage/daily${queryParams ? `?${queryParams}` : ''}`);
  },
  getUsageTop: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/usage/top${queryParams ? `?${queryParams}` : ''}`);
  },
  getLlmUsageSummary: (params?: Record<string, QueryParamValue>) => {
    const queryParams = buildQueryString(params);
    return requestJson(`/admin/llm-usage/summary${queryParams ? `?${queryParams}` : ''}`);
  },
  getLlmUsage: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/llm-usage${queryParams ? `?${queryParams}` : ''}`);
  },
  getLlmTopSpenders: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/llm-usage/top-spenders${queryParams ? `?${queryParams}` : ''}`);
  },
  getRouterAnalyticsStatus: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('status', params, signal),
  getRouterAnalyticsStatusBreakdowns: (params?: Record<string, string>, signal?: AbortSignal) =>
    requestRouterAnalytics('status/breakdowns', params, signal),
  getRouterAnalyticsQuota: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('quota', params, signal),
  getRouterAnalyticsProviders: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('providers', params, signal),
  getRouterAnalyticsAccess: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('access', params, signal),
  getRouterAnalyticsNetwork: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('network', params, signal),
  getRouterAnalyticsModels: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('models', params, signal),
  getRouterAnalyticsConversations: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('conversations', params, signal),
  getRouterAnalyticsLog: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('log', params, signal),
  getRouterAnalyticsMeta: (params?: Record<string, string>, signal?: AbortSignal) => requestRouterAnalytics('meta', params, signal),

  // ============================================
  // Resource Governor
  // ============================================
  getRateLimitEvents: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson(`/admin/rate-limit-events${queryParams ? `?${queryParams}` : ''}`);
  },
  getResourceGovernorAudiences: (data: { audiences: Array<{ scope: string; scope_id: string }>; user_id?: number }, signal?: AbortSignal) =>
    requestJson<{ items: Array<{ scope: string; scope_id: string; users: number | null; requests_24h: number | null; includes_user: boolean | null }> }>(
      '/resource-governor/audiences', { method: 'POST', body: JSON.stringify(data), signal },
    ),
  getResourceGovernorPolicy: async (signal?: AbortSignal) => {
    type RecordRow = { id: string; payload: Record<string, unknown>; version: number | null; updated_at?: string };
    const snapshot = await requestJson<{ store: string; version: number; policies: Record<string, Record<string, unknown>> }>(
      '/resource-governor/policy?include=full', { signal },
    );
    if (snapshot.store === 'db') {
      const list = await requestJson<{ items: RecordRow[] }>('/resource-governor/policies?include_payload=true', { signal });
      if (!Array.isArray(list.items) || list.items.some(row => !row.id || !isRecord(row.payload) || !Number.isInteger(row.version))) {
        throw new Error('The policy store returned an incomplete record.');
      }
      return { store: 'db' as const, version: snapshot.version, items: list.items };
    }
    if (snapshot.store !== 'file' || !isRecord(snapshot.policies)) throw new Error('Active policy store unavailable.');
    return {
      store: 'file' as const,
      version: snapshot.version,
      items: Object.entries(snapshot.policies).map(([id, payload]): RecordRow => ({ id, payload, version: null })),
    };
  },
  updateResourceGovernorPolicy: (id: string, data: { payload: Record<string, unknown>; mode: 'create' | 'update'; version?: number }) =>
    requestJson<{ status: string; policy_id: string }>(`/resource-governor/policy/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    }),
  deleteResourceGovernorPolicy: (id: string, version: number) =>
    requestJson<{ status: string; deleted: number }>(`/resource-governor/policy/${encodeURIComponent(id)}?version=${version}`, {
      method: 'DELETE',
    }),

  // ============================================
  // Rate Limiting
  // ============================================
  setRoleRateLimits: (roleId: string, data: { resource: string; limit_per_min?: number | null; burst?: number | null }) =>
    requestJson(`/admin/roles/${encodeURIComponent(roleId)}/rate-limits`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  clearRoleRateLimits: (roleId: string) =>
    requestJson(`/admin/roles/${encodeURIComponent(roleId)}/rate-limits`, {
      method: 'DELETE',
    }),
  getUserRateLimits: (userId: string) =>
    requestJson<Array<{ resource: string; limit_per_min: number | null; burst: number | null }>>(`/admin/users/${encodeURIComponent(userId)}/rate-limits`),
  setUserRateLimits: (userId: string, data: { resource: string; limit_per_min?: number | null; burst?: number | null }) =>
    requestJson(`/admin/users/${encodeURIComponent(userId)}/rate-limits`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  // ============================================
  // Notification Settings
  // ============================================
  getNotificationSettings: () => requestJson('/monitoring/notifications/settings'),
  updateNotificationSettings: (data: Record<string, unknown>) =>
    requestJson('/monitoring/notifications/settings', {
      method: 'PUT',
      body: JSON.stringify(data),
    }),
  testNotification: (data?: Record<string, unknown>) =>
    requestJson('/monitoring/notifications/test', {
      method: 'POST',
      body: JSON.stringify(data ?? {}),
    }),
  getRecentNotifications: () => requestJson('/monitoring/notifications/recent'),

  // ============================================
  // User Permission Overrides
  // ============================================
  getUserPermissionOverrides: (userId: string) =>
    requestJson(`/admin/users/${encodeURIComponent(userId)}/overrides`),
  addUserPermissionOverride: (userId: string, data: { permission_id: number; effect: 'allow' | 'deny' }) =>
    requestJson(`/admin/users/${encodeURIComponent(userId)}/overrides`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  removeUserPermissionOverride: (userId: string, permissionId: string) =>
    requestJson(`/admin/users/${encodeURIComponent(userId)}/overrides/${encodeURIComponent(permissionId)}`, {
      method: 'DELETE',
    }),

  // ============================================
  // Shared Provider Keys (Org/Team BYOK)
  // ============================================
  getSharedProviderKeys: (params?: { scope_type?: string; scope_id?: number; provider?: string }) => {
    const queryParams = params ? new URLSearchParams(
      Object.entries(params)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => [k, String(v)])
    ).toString() : '';
    return requestJson(`/admin/keys/shared${queryParams ? `?${queryParams}` : ''}`);
  },
  createSharedProviderKey: (data: { scope_type: string; scope_id: number; provider: string; api_key: string }) =>
    requestJson('/admin/keys/shared', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteSharedProviderKey: (scopeType: string, scopeId: number, provider: string, approval: {
    reason: string; admin_password?: string; admin_reauth_token?: string;
  }) =>
    requestJson(`/admin/keys/shared/${encodeURIComponent(scopeType)}/${encodeURIComponent(String(scopeId))}/${encodeURIComponent(provider)}`, {
      method: 'DELETE',
      body: JSON.stringify(approval),
    }),
  testSharedProviderKey: (data: { scope_type: string; scope_id: number; provider: string; model?: string }) =>
    requestJson('/admin/keys/shared/test', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  createByokValidationRun: (data: ByokValidationRunCreateRequest) =>
    requestJson<ByokValidationRunItem>('/admin/byok/validation-runs', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getByokValidationRuns: (params?: { limit?: number; offset?: number }) => {
    const queryString = buildQueryString(params);
    return requestJson<ByokValidationRunListResponse>(
      `/admin/byok/validation-runs${queryString ? `?${queryString}` : ''}`
    );
  },
  getByokValidationRun: (runId: string) =>
    requestJson<ByokValidationRunItem>(`/admin/byok/validation-runs/${encodeURIComponent(runId)}`),

  // ============================================
  // Security Health
  // ============================================
  getSecurityHealth: () => requestJson<SecurityHealthData>('/health/security'),
  getSecurityAlertStatus: () => requestJson<SecurityAlertStatus>('/admin/security/alert-status'),
  getKeyAgeStats: () => requestJson<{
    buckets: Array<{ label: string; count: number; color: string }>;
    total: number;
  }>('/admin/security/key-age-stats'),
  debugSimulateRateLimit: (data: { user_id: number; endpoint: string }) =>
    requestJson<{
      user_id: number;
      endpoint: string;
      effective_limit_per_min: number | null;
      effective_burst: number | null;
      limit_source: string;
      would_allow: boolean;
      user_limits: Array<Record<string, unknown>>;
      role_limits: Array<Record<string, unknown>>;
    }>('/admin/debug/simulate-rate-limit', { method: 'POST', body: JSON.stringify(data) }),
  getCostAttribution: (groupBy = 'user', rangeDays = 7) =>
    requestJson<{
      group_by: string;
      range_days: number;
      items: Array<{ entity_id: number; request_count: number; total_tokens: number; estimated_cost_usd: number | null }>;
    }>(`/admin/usage/cost-attribution?group_by=${groupBy}&range_days=${rangeDays}`),
  getRiskWeights: () => requestJson<{
    weights: Record<string, { weight: number; cap: number }>;
  }>('/admin/security/risk-weights'),
  setRiskWeights: (weights: Record<string, { weight: number; cap: number }>) =>
    requestJson<{ weights: Record<string, { weight: number; cap: number }> }>('/admin/security/risk-weights', {
      method: 'POST',
      body: JSON.stringify(weights),
    }),
  getAllDependenciesHealth: () => requestJson<{
    status: string;
    dependencies: Array<{ name: string; status: string; latency_ms: number; error?: string; detail?: string }>;
    checked_at: string;
  }>('/admin/dependencies/health'),
  getDependenciesUptimeHistory: (params?: Record<string, QueryParamValue>) => {
    const qs = buildQueryString(params);
    return requestJson<{
      range_days: number;
      services: Record<string, Array<{ bucket: string; uptime_pct: number; probes: number }>>;
    }>(`/admin/dependencies/uptime-history${qs ? `?${qs}` : ''}`);
  },
  getBudgetForecast: (orgId: number) => requestJson<{
    org_id: number;
    forecast_available: boolean;
    burn_rate_usd_per_day?: number;
    projected_monthly_usd?: number;
    days_until_exhaustion?: number | null;
  }>(`/admin/budgets/forecast?org_id=${orgId}`),

  // ============================================
  // Compliance Posture
  // ============================================
  getCompliancePosture: () => requestJson<CompliancePosture>('/admin/compliance/posture'),

  // ============================================
  // Compliance Report Schedules
  // ============================================
  getReportSchedules: () =>
    requestJson<{ items: ComplianceReportSchedule[]; total: number }>('/admin/compliance/report-schedules'),
  createReportSchedule: (data: { frequency: string; recipients: string[]; format: string; enabled: boolean }) =>
    requestJson<ComplianceReportSchedule>('/admin/compliance/report-schedules', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateReportSchedule: (scheduleId: string, data: Record<string, unknown>) =>
    requestJson<ComplianceReportSchedule>(`/admin/compliance/report-schedules/${encodeURIComponent(scheduleId)}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  deleteReportSchedule: (scheduleId: string) =>
    requestJson(`/admin/compliance/report-schedules/${encodeURIComponent(scheduleId)}`, {
      method: 'DELETE',
    }),
  sendReportNow: (scheduleId: string, retryFailed = false) =>
    requestJson<{ sent_count: number; simulated_count?: number; total_recipients: number; errors: string[] }>(
      `/admin/compliance/report-schedules/${encodeURIComponent(scheduleId)}/send-now${retryFailed ? '?retry_failed=true' : ''}`,
      { method: 'POST' },
    ),

  // ============================================
  // Email Digest Preferences
  // ============================================
  getDigestPreference: () => requestJson<DigestPreference>('/admin/digest/preference'),
  setDigestPreference: (data: { email: string; frequency: string }) =>
    requestJson<DigestPreference>('/admin/digest/preference', {
      method: 'PUT',
      body: JSON.stringify(data),
    }),

  // ============================================
  // System Dependencies Health
  // ============================================
  getSystemDependencies: () => requestJson<SystemDependenciesResponse>('/admin/dependencies'),
  getDependencyUptime: (name: string, days: number = 7) =>
    requestJson<DependencyUptimeStats>(`/admin/dependencies/${encodeURIComponent(name)}/uptime?days=${days}`),

  // ============================================
  // Virtual API Keys
  // ============================================
  getUserVirtualKeys: (userId: string) =>
    requestJson(`/admin/users/${encodeURIComponent(userId)}/virtual-keys`),
  createUserVirtualKey: (userId: string, data: { name: string; allowed_endpoints: string[] }) =>
    requestJson(`/admin/users/${encodeURIComponent(userId)}/virtual-keys`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteUserVirtualKey: (userId: string, keyId: string) =>
    requestJson(`/admin/users/${encodeURIComponent(userId)}/virtual-keys/${encodeURIComponent(keyId)}`, {
      method: 'DELETE',
    }),

  // ============================================
  // Tool Permissions (Role-specific)
  // ============================================
  getRoleToolPermissions: (roleId: string) =>
    requestJson(`/admin/roles/${encodeURIComponent(roleId)}/permissions/tools`),
  batchGrantToolPermissions: (roleId: string, data: { tools: string[] }) =>
    requestJson(`/admin/roles/${encodeURIComponent(roleId)}/permissions/tools/batch`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  batchRevokeToolPermissions: (roleId: string, data: { tools: string[] }) =>
    requestJson(`/admin/roles/${encodeURIComponent(roleId)}/permissions/tools/batch/revoke`, {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  grantToolPermissionsByPrefix: (roleId: string, prefix: string) =>
    requestJson(`/admin/roles/${encodeURIComponent(roleId)}/permissions/tools/prefix/grant`, {
      method: 'POST',
      body: JSON.stringify({ prefix }),
    }),
  revokeToolPermissionsByPrefix: (roleId: string, prefix: string) =>
    requestJson(`/admin/roles/${encodeURIComponent(roleId)}/permissions/tools/prefix/revoke`, {
      method: 'POST',
      body: JSON.stringify({ prefix }),
    }),

  // ============================================
  // Cleanup Settings
  // ============================================
  getCleanupSettings: () => requestJson('/admin/cleanup-settings'),
  updateCleanupSettings: (data: Record<string, unknown>) =>
    requestJson('/admin/cleanup-settings', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  // ============================================
  // Notes Title Settings
  // ============================================
  getNotesTitleSettings: () => requestJson('/admin/notes/title-settings'),
  updateNotesTitleSettings: (data: Record<string, unknown>) =>
    requestJson('/admin/notes/title-settings', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  // ============================================
  // Kanban FTS Maintenance
  // ============================================
  runKanbanFtsMaintenance: (userId: number) =>
    requestJson<{ user_id: number; action: 'optimize'; status: string }>(`/admin/kanban/fts/optimize?user_id=${userId}`, {
      method: 'POST',
    }),

  // ============================================
  // Job SLA & Attachments
  // ============================================
  getJobSlaPolicies: (scope?: Record<string, string>, signal?: AbortSignal) => {
    const query = buildQueryString(scope ?? {});
    return requestJson<JobSlaPolicy[]>(`/jobs/sla/policies${query ? `?${query}` : ''}`, { signal });
  },
  createJobSlaPolicy: (policy: JobSlaPolicy) =>
    requestJson<{ ok: boolean }>('/jobs/sla/policy', { method: 'POST', body: JSON.stringify(policy) }),
  deleteJobSlaPolicy: (identity: Pick<JobSlaPolicy, 'domain' | 'queue' | 'job_type'>) =>
    requestJson<{ ok: boolean }>('/jobs/sla/policy', { method: 'DELETE', body: JSON.stringify(identity) }),
  getJobSlaBreaches: (scope?: Record<string, string>, signal?: AbortSignal) => {
    const query = buildQueryString(scope ?? {});
    return requestJson<JobSlaBreach[]>(`/jobs/sla/breaches${query ? `?${query}` : ''}`, { signal });
  },
  getJobAttachments: (jobId: string | number, scope?: Record<string, string>, signal?: AbortSignal) => {
    const query = buildQueryString(scope ?? {});
    return requestJson<JobAttachment[]>(`/jobs/${encodeURIComponent(String(jobId))}/attachments${query ? `?${query}` : ''}`, { signal });
  },
  addJobAttachment: (jobId: string | number, data: { kind: string; content_text?: string; url?: string } | FormData, scope?: Record<string, string>) => {
    const query = buildQueryString(scope ?? {});
    const metadata = data instanceof FormData ? Object.fromEntries(data.entries()) : data;
    return requestJson<JobAttachment>(`/jobs/${encodeURIComponent(String(jobId))}/attachments${query ? `?${query}` : ''}`, {
      method: 'POST', body: JSON.stringify(metadata),
    });
  },

  rotateJobCrypto: () =>
    requestJson('/admin/jobs/crypto/rotate', {
      method: 'POST',
    }),
  createMaintenanceRotationRun: (data: MaintenanceRotationRunCreateRequest) =>
    requestJson<MaintenanceRotationRunCreateResponse>('/admin/maintenance/rotation-runs', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  getMaintenanceRotationRuns: (params?: { limit?: number; offset?: number }) => {
    const search = new URLSearchParams();
    if (typeof params?.limit === 'number') search.set('limit', String(params.limit));
    if (typeof params?.offset === 'number') search.set('offset', String(params.offset));
    const query = search.toString();
    return requestJson<MaintenanceRotationRunListResponse>(
      `/admin/maintenance/rotation-runs${query ? `?${query}` : ''}`
    );
  },
  getMaintenanceRotationRun: (runId: string) =>
    requestJson<MaintenanceRotationRunItem>(`/admin/maintenance/rotation-runs/${encodeURIComponent(runId)}`),

  // ============================================
  // Organization Watchlist Settings
  // ============================================
  getOrgWatchlistSettings: (orgId: string) =>
    requestJson<WatchlistSettings>(`/admin/orgs/${encodeURIComponent(orgId)}/watchlists/settings`),
  updateOrgWatchlistSettings: (orgId: string, data: Record<string, unknown>) =>
    requestJson(`/admin/orgs/${encodeURIComponent(orgId)}/watchlists/settings`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),

  // ============================================
  // Debug Tools
  // ============================================
  debugGetKeyTarget: (userId: number, keyId: number) => requestJson<{
    api_key_id: number; user_id: number; name?: string | null; over_budget: boolean;
    limits: Partial<Record<'llm_budget_day_tokens' | 'llm_budget_month_tokens' | 'llm_budget_day_usd' | 'llm_budget_month_usd', number | null>>;
    day: { tokens: number; usd: number }; month: { tokens: number; usd: number };
  }>(`/authnz/debug/users/${userId}/keys/${keyId}/budget`),
  debugResolvePermissions: (userId: number) =>
    requestJson<{ user_id: number; roles: string[]; effective_permissions: string[]; error?: string }>(
      '/admin/debug/resolve-permissions', { method: 'POST', body: JSON.stringify({ user_id: userId }) },
    ),
  debugValidateToken: (token: string) =>
    requestJson<{ decoded: boolean; signature_verified: boolean; subject?: string; issuer?: string; expires_at?: string; error?: string }>(
      '/admin/debug/validate-token', { method: 'POST', body: JSON.stringify({ token }) },
    ),

  // ============================================
  // ACP Sessions (Admin)
  // ============================================
  getACPSessions: (params?: Record<string, QueryParamValue>) => {
    const queryParams = buildQueryString(params);
    return requestJson(`/admin/acp/sessions${queryParams ? `?${queryParams}` : ''}`);
  },
  getACPSessionUsage: (sessionId: string) =>
    requestJson(`/admin/acp/sessions/${encodeURIComponent(sessionId)}/usage`),
  closeACPSession: (sessionId: string) =>
    requestJson(`/admin/acp/sessions/${encodeURIComponent(sessionId)}/close`, {
      method: 'POST',
    }),
  setSessionBudget: (sessionId: string, data: { token_budget: number; auto_terminate_at_budget?: boolean }) =>
    requestJson(`/admin/acp/sessions/${encodeURIComponent(sessionId)}/budget`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),

  // ============================================
  // ACP Agent Configs (Admin)
  // ============================================
  getACPAgentConfigs: (params?: Record<string, QueryParamValue>) => {
    const queryParams = buildQueryString(params);
    return requestJson(`/admin/acp/agents${queryParams ? `?${queryParams}` : ''}`);
  },
  getACPAgentConfig: (configId: number) =>
    requestJson(`/admin/acp/agents/${configId}`),
  createACPAgentConfig: (data: Record<string, unknown>) =>
    requestJson('/admin/acp/agents', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateACPAgentConfig: (configId: number, data: Record<string, unknown>) =>
    requestJson(`/admin/acp/agents/${configId}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  deleteACPAgentConfig: (configId: number) =>
    requestJson(`/admin/acp/agents/${configId}`, {
      method: 'DELETE',
    }),
  getACPAgentMetrics: () =>
    requestJson<{ items: Array<{
      agent_type: string;
      session_count: number;
      active_sessions: number;
      total_prompt_tokens: number;
      total_completion_tokens: number;
      total_tokens: number;
      total_messages: number;
      last_used_at: string | null;
      total_estimated_cost_usd: number | null;
    }> }>('/admin/acp/agents/metrics'),
  getACPAgentUsage: (rangeDays = 7) =>
    requestJson<{
      agents: Array<{
        agent_type: string;
        invocation_count: number;
        total_tokens: number;
        prompt_tokens: number;
        completion_tokens: number;
        estimated_cost_usd: number | null;
        error_count: number;
        avg_tokens_per_session: number;
      }>;
      range_days: number;
    }>(`/admin/acp/agents/usage?range_days=${rangeDays}`),

  // ============================================
  // ACP Permission Policies (Admin)
  // ============================================
  getACPPermissionPolicies: (params?: Record<string, QueryParamValue>) => {
    const queryParams = buildQueryString(params);
    return requestJson(`/admin/acp/permission-policies${queryParams ? `?${queryParams}` : ''}`);
  },
  createACPPermissionPolicy: (data: Record<string, unknown>) =>
    requestJson('/admin/acp/permission-policies', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateACPPermissionPolicy: (policyId: number, data: Record<string, unknown>) =>
    requestJson(`/admin/acp/permission-policies/${policyId}`, {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),
  deleteACPPermissionPolicy: (policyId: number) =>
    requestJson(`/admin/acp/permission-policies/${policyId}`, {
      method: 'DELETE',
    }),

  // ============================================
  // MCP Servers (Admin)
  // ============================================
  getMCPStatus: () => requestJson('/mcp/status'),
  getMCPMetrics: () => requestJson('/mcp/metrics'),
  getMCPTools: () => requestJson('/mcp/tools'),
  getMCPModules: () => requestJson('/mcp/modules'),
  getMCPModulesHealth: () => requestJson('/mcp/modules/health'),
  getMCPHealth: () => requestJson('/mcp/health'),
  getMCPToolUsage: (params?: Record<string, QueryParamValue>) => {
    const qs = buildQueryString(params);
    return requestJson<{
      period_seconds: number;
      modules: Record<string, { calls: number; avg_latency_ms: number }>;
      tools: Record<string, { calls: number; avg_latency_ms: number }>;
    }>(`/admin/mcp/tool-usage${qs ? `?${qs}` : ''}`);
  },

  // ============================================
  // Voice Commands & Assistant
  // ============================================
  getVoiceCommands: async (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson<VoiceCommandListResponse | VoiceCommand[]>(`/voice/commands${queryParams ? `?${queryParams}` : ''}`);
  },
  getVoiceCommand: (commandId: string, signal?: AbortSignal) =>
    requestJson<VoiceCommand>(`/voice/commands/${encodeURIComponent(commandId)}`, { signal }),
  createVoiceCommand: (data: Record<string, unknown>) =>
    requestJson<VoiceCommand>('/voice/commands', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  updateVoiceCommand: (commandId: string, data: Record<string, unknown>) =>
    requestJson<VoiceCommand>(`/voice/commands/${encodeURIComponent(commandId)}`, {
      method: 'PUT',
      body: JSON.stringify(data),
    }),
  deleteVoiceCommand: (commandId: string) =>
    requestJson(`/voice/commands/${encodeURIComponent(commandId)}`, {
      method: 'DELETE',
    }),
  toggleVoiceCommand: (commandId: string, enabled: boolean) =>
    requestJson<VoiceCommand>(`/voice/commands/${encodeURIComponent(commandId)}/toggle`, {
      method: 'POST',
      body: JSON.stringify({ enabled }),
    }),
  validateVoiceCommand: (commandId: string) =>
    requestJson<VoiceCommandValidationResponse>(`/voice/commands/${encodeURIComponent(commandId)}/validate`, {
      method: 'POST',
    }),

  // Voice Sessions
  getVoiceSessions: (params?: Record<string, string>) => {
    const queryParams = params ? new URLSearchParams(params).toString() : '';
    return requestJson<VoiceSessionListResponse | VoiceSession[]>(`/voice/sessions${queryParams ? `?${queryParams}` : ''}`);
  },
  getVoiceSession: (sessionId: string) =>
    requestJson<VoiceSession>(`/voice/sessions/${encodeURIComponent(sessionId)}`),
  deleteVoiceSession: (sessionId: string) =>
    requestJson(`/voice/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    }),

  // Voice Analytics
  getVoiceAnalytics: (params?: { days?: number; user_id?: number }) => {
    const queryParams = params ? new URLSearchParams(
      Object.entries(params)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => [k, String(v)])
    ).toString() : '';
    return requestJson<VoiceAnalyticsSummary>(`/voice/analytics${queryParams ? `?${queryParams}` : ''}`);
  },
  getVoiceCommandUsage: (commandId: string, params?: { days?: number }, signal?: AbortSignal) => {
    const queryParams = params ? new URLSearchParams(
      Object.entries(params)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => [k, String(v)])
    ).toString() : '';
    return requestJson<VoiceCommandUsage>(`/voice/commands/${encodeURIComponent(commandId)}/usage${queryParams ? `?${queryParams}` : ''}`, { signal });
  },

  // Voice Command Dry-Run
  dryRunVoiceCommand: (data: { phrase: string; command_id?: string }) =>
    requestJson<{
      dry_run: boolean;
      phrase: string;
      matched: boolean;
      match_method: string;
      matched_phrase: string | null;
      confidence: number | null;
      action_type: string;
      action_config: Record<string, unknown>;
      processing_time_ms: number;
      alternatives: Array<{ action_type: string; confidence: number | null; raw_text: string | null }>;
    }>('/voice/commands/dry-run', { method: 'POST', body: JSON.stringify(data) }),

  // Voice Workflow Templates
  getVoiceWorkflowTemplates: () =>
    requestJson('/voice/workflows/templates'),

  // ============================================
  // Plans & Billing
  // ============================================
  getHostedBillingCapabilities: () =>
    requestJson<HostedBillingCapabilities>('/admin/billing/capabilities'),
  getBillingAnalytics: () =>
    requestJson<BillingAnalytics>('/admin/billing/analytics'),

  getPlans: (params?: Record<string, QueryParamValue>) => {
    const qs = buildQueryString(params);
    return requestJson<Plan[]>(`/billing/plans${qs ? `?${qs}` : ''}`);
  },
  getPlan: (planId: string) =>
    requestJson<Plan>(`/billing/plans/${encodeURIComponent(planId)}`),
  createPlan: (data: CreatePlanInput) =>
    requestJson<Plan>('/billing/plans', { method: 'POST', body: JSON.stringify(data) }),
  updatePlan: (planId: string, data: UpdatePlanInput) =>
    requestJson<Plan>(`/billing/plans/${encodeURIComponent(planId)}`, { method: 'PUT', body: JSON.stringify(data) }),
  deletePlan: (planId: string) =>
    requestJson(`/billing/plans/${encodeURIComponent(planId)}`, { method: 'DELETE' }),

  // Subscriptions
  getSubscriptionsPage,
  getSubscriptions: async (params: Record<string, QueryParamValue> = {}) => {
    const subscriptions: Subscription[] = [];
    let offset = 0;
    for (;;) {
      const page = await getSubscriptionsPage({ ...params, limit: 100, offset });
      subscriptions.push(...page.items);
      offset += page.items.length;
      if (offset >= page.total) return subscriptions;
      if (!page.items.length) throw new Error('Incomplete subscription ledger response');
    }
  },
  getOrgSubscription: (orgId: number) =>
    requestJson<Subscription>(`/billing/orgs/${orgId}/subscription`),
  createSubscription: (orgId: number, data: { plan_id: string; trial_days?: number }) =>
    requestJson<{ checkout_url?: string; subscription?: Subscription }>(
      `/billing/orgs/${orgId}/subscription`, { method: 'POST', body: JSON.stringify(data) }),
  updateSubscription: (orgId: number, data: { plan_id: string }) =>
    requestJson<Subscription>(`/billing/orgs/${orgId}/subscription`, { method: 'PUT', body: JSON.stringify(data) }),
  cancelSubscription: (orgId: number) =>
    requestJson(`/billing/orgs/${orgId}/subscription`, { method: 'DELETE' }),

  // Usage & Invoices
  getOrgUsageSummary: (orgId: number, params?: { period?: string }) => {
    const qs = buildQueryString(params);
    return requestJson<OrgUsageSummary>(`/billing/orgs/${orgId}/usage${qs ? `?${qs}` : ''}`);
  },
  getOrgInvoices: (orgId: number, params?: Record<string, QueryParamValue>) => {
    const qs = buildQueryString(params);
    return requestJson<Invoice[]>(`/billing/orgs/${orgId}/invoices${qs ? `?${qs}` : ''}`);
  },

  // Feature Registry
  getFeatureRegistry: () =>
    requestJson<FeatureRegistryEntry[]>('/billing/feature-registry'),
  updateFeatureRegistry: (data: FeatureRegistryEntry[]) =>
    requestJson<FeatureRegistryEntry[]>('/billing/feature-registry', { method: 'PUT', body: JSON.stringify(data) }),

  // Onboarding
  createOnboardingSession: (data: { org_name: string; org_slug: string; plan_id: string; owner_email?: string }) =>
    requestJson<{ checkout_url?: string; org_id?: number }>(
      '/billing/onboarding', { method: 'POST', body: JSON.stringify(data) }),

  // Admin Webhooks
  getWebhookStatus,
  getWebhookCatalog: canonicalWebhookApi.getWebhookCatalog,
  getWebhooks: getCanonicalWebhooks,
  createWebhook: createCanonicalWebhook,
  getWebhook: getCanonicalWebhook,
  updateWebhook: updateCanonicalWebhook,
  deleteWebhook: deleteCanonicalWebhook,
  rotateWebhookSecret: rotateCanonicalWebhookSecret,
  getWebhookDeliveries: getCanonicalWebhookDeliveries,
  testWebhook: testCanonicalWebhook,
  redeliverWebhook: redeliverCanonicalWebhook,
};

export default api;
