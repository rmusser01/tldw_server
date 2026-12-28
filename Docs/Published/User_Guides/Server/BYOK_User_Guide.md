# BYOK (Bring Your Own Keys) User Guide

BYOK lets multi-user deployments store per-user provider keys, with optional org/team shared keys, while keeping server defaults available as a fallback.

## Requirements

- `AUTH_MODE=multi_user`.
- `BYOK_ENABLED=true`.
- `BYOK_ENCRYPTION_KEY` set (base64-encoded 32-byte key).
- Optional: `BYOK_ALLOWED_PROVIDERS` allowlist (comma-separated).
- Optional: `BYOK_ALLOWED_BASE_URL_PROVIDERS` allowlist for BYOK `base_url` overrides.
- Optional: `BYOK_LAST_USED_THROTTLE_SECONDS` (default `300`) to throttle runtime `last_used_at` updates.

Example key generation:

```bash
python -c "import base64, os; print(base64.b64encode(os.urandom(32)).decode())"
```

## OpenAI OAuth First-Time Setup

For the first-time OpenAI account-linking flow (operator prerequisites + user walkthrough), see:

- [OpenAI OAuth First Time Setup](./OpenAI_OAuth_First_Time_Setup.md)

## Anthropic + Claude Code/SDK Setup

For Anthropic setup with Claude Code/Claude SDK and current support limits (API-key based today, no Anthropic OAuth BYOK flow yet), see:

- [Anthropic Claude SDK Setup](../Integrations_Experiments/Anthropic_ClaudeCode_ClaudeSDK_Setup.md)

## Provider Allowlist

BYOK respects an allowlist at both write time and runtime:

- If a provider is **not** allowlisted, new BYOK keys are rejected and stored keys are ignored at runtime.
- Server default keys still apply when BYOK is disallowed.
- `/api/v1/users/keys` shows stored-but-disallowed providers as `source=disabled`.

Default allowlist (commercial providers):

```
anthropic, bedrock, cohere, custom-openai-api, custom-openai-api-2, deepseek,
elevenlabs, google, groq, huggingface, mistral, moonshot, openai, openrouter,
qwen, voyage, zai
```

Voyage and Mistral keys can be stored, but embeddings for them are not implemented: an embeddings request answers 400 whether or not a key is stored (a Mistral key still serves chat). The WebUI no longer offers Voyage when adding a key; a stored Voyage key is still listed and can be deleted.

## Credential Resolution Order

Resolution is per request and normalized to lower-case provider names:

1. User BYOK key
2. Team shared key (if any)
3. Org shared key (if any)
4. Server default key (from `.env` or `Config_Files/config.txt`)

If the provider requires auth and no key resolves, the API returns:

```json
{
  "error_code": "missing_provider_credentials",
  "message": "Provider '<name>' requires an API key."
}
```

### OpenRouter TTS and named speech gateways

Explicit TTS gateways use the narrower `admin URL + optional user API key`
contract documented in the
[TTS Provider Setup Guide](../WebUI_Extension/TTS-SETUP-GUIDE.md). Their canonical
provider IDs are `openrouter` and `gateway:<slug>`.

An enabled gateway with `allow_user_api_key: true` is added dynamically to the
BYOK allowlist. Runtime precedence for each gateway attempt is:

1. the authenticated user's stored key, if a user record exists;
2. the gateway's administrator-configured key.

Team and org keys are not consulted for the first-release TTS gateway route. A
present but unreadable/keyless user record is authoritative and fails closed;
the admin key is not used as a silent substitute. Fallback targets resolve their
credentials separately.

Named gateway key writes/tests report `verified` when the configured discovery
probe authenticates, `stored-unverified` when the probe is unavailable or
inconclusive, and reject the operation with `401` when authentication is
decisively rejected. OpenRouter keeps using its existing shared provider record
and general OpenRouter validation metadata.

Removing or disabling a named gateway makes an existing key inert and lists it
as `source=disabled`. Replacement and testing return `403`, but the key owner
may still delete the orphan with
`DELETE /api/v1/users/keys/gateway:<slug>`.

## Usage Quotas

A call made with your own key is recorded in your usage, with its tokens and cost. It does not count toward the operator's per-user LLM limits (`limits.llm_tokens_per_month`, `limits.llm_cost_per_day_usd`, `limits.llm_cost_per_month_usd`) or a hosted plan's monthly LLM tokens, and those limits never refuse it. That applies to providers that bill your key, such as OpenAI or Anthropic, when the server sends the call to that vendor. A key you store for a custom OpenAI-compatible endpoint reaches the operator's server, so those calls count. So do calls on a provider the operator has pointed at its own server instead of the vendor, and calls on an org or team shared key or on a server key. If you are already over a limit, an endpoint still answers a request whose LLM calls all use your own key: `/chat/completions`, the Messages API, character chat, document generation from a chat, the flashcards and quizzes study assistants, benchmark runs, watchlist output summaries, evaluation runs, media analysis on `/media/add` and the `/media/process-*` endpoints for audio, video, documents, PDFs, ebooks and email (and media ingest jobs), the judge-model evaluations and RAG searches that make no LLM call besides the answer (and, with a chat history, its reformulation). The study assistants, benchmark runs, watchlist output summaries, evaluation runs and media analysis use your own key for their provider whenever it is a key that bills you as described above (not a key for a custom OpenAI-compatible endpoint, or for a provider the operator points at its own server), so those calls are recorded as yours and do not count. A provider the operator has turned off, or a model it has denied, in its provider override is refused whatever key the call uses, your own included (`provider_disabled`, `model_denied`). A model the operator only leaves off the models it offers on the server's key (`allowed_models`) runs on your own key when the server sends the call to that provider's own host; on the server's key, an org or team key, or a key you stored for an endpoint the operator runs, it is refused with `model_not_allowed`. Four paths still hold your own key to `allowed_models`: shared-workspace chat, the persona voice preflight, embeddings, and text-to-speech (`/audio/speech` and streaming). A provider the operator only has no key for is not turned off: your own key still serves it, and the WebUI's model pickers offer it (see Model Pickers below). A raw `api_key` you send with a standalone benchmark run (`POST /api/v1/benchmarks/{name}/run`) or in an evaluation's spec or run config is not your stored key: it counts, so over a limit such a run is refused, and so are a RAG-pipeline evaluation run and an evaluation run of a type that makes no LLM call (exact match, includes, fuzzy match, proposition extraction). An evaluation run or a media ingest job already started keeps using the key it started with if you delete the key; cancel it to stop it (`POST /api/v1/evaluations/runs/{run_id}/cancel`, `DELETE /api/v1/media/ingest/jobs/{job_id}`). Media analysis that also turns on another LLM stage (claims extraction, including the claims extraction the server turns on by default, contextual chunking and the like) is refused over a limit, and so are the web-scraping endpoints, whose scrapers run on the server's key. To turn the server's claims default off, send `perform_claims_extraction=false` with `/media/add`, `/media/process-emails` or a media ingest job (`POST /api/v1/media/ingest/jobs`); the `/media/process-*` endpoints for audio, video, documents, PDFs and ebooks take no such field, so while the server's default is on they refuse media analysis over a limit. In a character chat with automatic memory extraction on, a saved reply is still refused, because extraction runs on the server's key: turn extraction off, or ask for a reply this request does not save (stream it, or send `save_to_db: false`). See `Docs/Operations/Usage_Quotas.md` and ADR-083.

## Credential Fields

Credential fields are validated per provider. By default, unknown providers only
allow `org_id` and `project_id`, and `base_url` is only allowed for providers
listed in `BYOK_ALLOWED_BASE_URL_PROVIDERS` and when the caller is a trusted
principal (admin/service).

Notes:

- Empty strings are rejected.
- Allowed fields must be provided explicitly; they are not inherited from server defaults.
- `base_url` overrides the provider `api_base_url` when permitted.
- `org_id` / `project_id` are applied when not `null`.
- Unsupported fields return `400`.

## Provider validation

`POST /api/v1/config/validate-provider` requires a caller-supplied key.
Only a successful provider response sets `valid` to `true`. Unknown providers
and providers that do not require a key return `valid: false` with an
unsupported validation message. A configuration error or temporary provider
failure also returns `valid: false`. Neither confirms whether the key works.

## User Endpoints

Create or update a key:

```
POST /api/v1/users/keys
```

Request:

```json
{
  "provider": "openai",
  "api_key": "sk-...",
  "credential_fields": { "base_url": "https://api.openai.com/v1" },
  "metadata": { "label": "personal" }
}
```

Response:

```json
{
  "provider": "openai",
  "status": "stored",
  "key_hint": "1234",
  "updated_at": "2025-01-01T00:00:00Z"
}
```

List key status:

```
GET /api/v1/users/keys
```

Response item fields:

- `source`: `user | team | org | server_default | none | disabled`
- `has_key`: `true` if the user stored a key

Test a key:

```
POST /api/v1/users/keys/test
```

Delete a key:

```
DELETE /api/v1/users/keys/{provider}
```

## Model Pickers

The WebUI's model pickers read the provider listing (`GET /api/v1/llm/models/metadata` and
`GET /api/v1/llm/providers`). When you are signed in, a provider your own key serves is listed on your key, also
when the server has no key for it: you can pick it, and its models are the ones your key lists (the server asks
the provider with your key, as chat does). That covers a provider that bills your key at its vendor; a key you
store for an endpoint the operator runs, or an org or team shared key, does not change the listing. A provider the
operator turned off, or a model it denied, is offered to no one; a model it only leaves off the models the
server's key offers (`allowed_models`) is offered to you, because chat runs it on your key (the four paths named
under Usage Quotas still refuse it). Your listing never shows another user's keys or models. Saving or deleting a
key on the LLM Provider Keys settings page refreshes the chat model pickers at once; other pages that list
providers update the next time they are opened. See `Docs/API-related/Providers_API_Documentation.md`.

## Org/Team Shared Keys (Manager Role)

Owners, admins, and leads with an active membership can manage shared keys.
The server checks the caller's membership directly, regardless of roster size.
Global admins retain their existing access.

Org endpoints:

```
POST   /api/v1/orgs/{org_id}/keys/shared
GET    /api/v1/orgs/{org_id}/keys/shared
POST   /api/v1/orgs/{org_id}/keys/shared/test
DELETE /api/v1/orgs/{org_id}/keys/shared/{provider}
```

Team endpoints:

```
POST   /api/v1/teams/{team_id}/keys/shared
GET    /api/v1/teams/{team_id}/keys/shared
POST   /api/v1/teams/{team_id}/keys/shared/test
DELETE /api/v1/teams/{team_id}/keys/shared/{provider}
```

Shared keys apply to all members in that org/team and show as `source=shared` in user listings.

## Admin Endpoints

Admins can list and revoke user keys, and manage shared keys across org/team scopes:

```
GET    /api/v1/admin/keys/users/{user_id}
DELETE /api/v1/admin/keys/users/{user_id}/{provider}

POST   /api/v1/admin/keys/shared
GET    /api/v1/admin/keys/shared
POST   /api/v1/admin/keys/shared/test
DELETE /api/v1/admin/keys/shared/{scope_type}/{scope_id}/{provider}
```

## Auditing and Updates

- `last_used_at` updates on successful provider calls. Calls by the features that resolve your key once, before their calls (the study assistants, benchmark runs, watchlist output summaries, evaluation runs, media analysis and media ingest jobs), do not update it; their usage is still recorded as yours.
- Runtime updates are throttled by `BYOK_LAST_USED_THROTTLE_SECONDS`.
- `keys/test` endpoints update `last_used_at` only if the tested key matches the stored key.
- Responses never include plaintext keys; `key_hint` shows the last 4 characters only.

## Key Rotation

Rotate BYOK encryption keys using the maintenance helper:

1. Set `BYOK_ENCRYPTION_KEY` to the new primary key.
2. Set `BYOK_SECONDARY_ENCRYPTION_KEY` to the old key.
3. Run the rotation helper (dry-run first recommended):

```bash
python -m Helper_Scripts.AuthNZ.rotate_byok_keys --dry-run
python -m Helper_Scripts.AuthNZ.rotate_byok_keys
```

The dry run reports rows it could re-encrypt as `updated` and leaves stored credentials unchanged. Use the same primary and secondary keys for the live run.

If a credential changes or disappears after rotation reads it, a failed conditional write leaves the concurrent change intact. The helper counts that row as `failed`, continues with the remaining rows, and exits with status 1. Keep both keys configured, investigate any other failures, then rerun the helper to read the latest credentials. Purged rows are absent on the next pass. Re-encrypting a retained, revoked credential leaves it revoked.

Remove `BYOK_SECONDARY_ENCRYPTION_KEY` only after all writers use the new primary and a live run completes successfully.

## Error Codes

- `400` invalid payloads.
- `503` missing provider credentials (`error_code=missing_provider_credentials`).
- `403` BYOK disabled or provider disallowed.
- `404` deleting a key that does not exist.
- `401/403` for `/keys/test` when provider rejects credentials.
- `502` for provider test-call failures.

## Metrics (Local-Only by Default)

Metrics appear in `/metrics` and `/api/v1/metrics` when metrics are enabled:

- `byok_resolution_total`
  - Labels: `provider`, `source`, `allowlisted`, `byok_enabled`
- `byok_missing_credentials_total`
  - Labels: `provider`, `operation`, `allowlisted`, `byok_enabled`

Metrics are local-only unless you configure external exporters.
