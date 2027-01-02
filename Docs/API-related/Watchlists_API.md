# Watchlists API Cheat Sheet

Quick reference for first-class Watchlists, recurring scraping (RSS or site lists), runs, items, and outputs.

Auth:
- Single-user: `X-API-KEY: <key>`
- Multi-user: `Authorization: Bearer <token>`

Base path: `/api/v1/watchlists`

## Core concepts

- Watchlist: project-like tracking container for intent, sources, monitors, runs, items, and outputs.
- Source: a target to scrape (`rss` or `site`; `forum` is feature-flagged).
- Job: schedule + scope + filters that produce runs.
- Run: one execution of a job.
- Item: a scraped candidate (ingested, filtered, duplicate, or error).
- Output: rendered report from run items.
- Template: named output template (md/html).

Watchlist fields:
- `name`, `description`, and `objective`
- `domain`: `general`, `cti_osint`, or `news`
- `status`: `active`, `paused`, or `archived`
- `priority`: `low`, `medium`, `high`, or `critical`
- `tags`
- lifecycle timestamps including `created_at`, `updated_at`, `archived_at`, `deleted_at`, and `restore_expires_at`

Existing unscoped data is associated with a default `Imported Watchlist`. New source and job create calls that omit `watchlist_id` are attached to that default container for backward compatibility.

## Endpoints

Watchlists:
- `GET /` (`include_summary=true` adds unread, feed and monitor health and next run to each Watchlist)
- `POST /`
- `GET /{watchlist_id}`
- `PATCH /{watchlist_id}`
- `DELETE /{watchlist_id}` (soft delete with restore window)
- `POST /{watchlist_id}/restore`

Sources:
- `POST /sources`
- `GET /sources`
- `GET /sources/{source_id}`
- `GET /sources/{source_id}/seen` (dedup/seen counters + optional recent keys)
- `PATCH /sources/{source_id}`
- `DELETE /sources/{source_id}`
- `DELETE /sources/{source_id}/seen` (clear dedup/seen state, optional backoff reset)
- `POST /sources/{source_id}/test` (preview without ingestion)
- `POST /sources/bulk` (bulk create)
- `GET /sources/export` (OPML)
- `POST /sources/import` (OPML)

Tags and groups:
- `GET /tags`
- `POST /groups`
- `GET /groups`
- `PATCH /groups/{group_id}`
- `DELETE /groups/{group_id}`

Jobs and filters:
- `POST /jobs`
- `GET /jobs`
- `GET /jobs/{job_id}`
- `PATCH /jobs/{job_id}`
- `DELETE /jobs/{job_id}`
- `POST /jobs/{job_id}/preview`
- `PATCH /jobs/{job_id}/filters` (replace)
- `POST /jobs/{job_id}/filters:add` (append)

The append endpoint adds each batch in request order and keeps duplicates.
Concurrent appends keep both batches. Each response returns the stored filters
at the time its batch was applied. An empty batch reads the current filters
without changing the job. Appending preserves the job's `require_include`
setting. Use `PATCH /jobs/{job_id}/filters` to replace the rules and settings.

Runs:
- `POST /jobs/{job_id}/run`
- `GET /jobs/{job_id}/runs`
- `GET /runs`
- `GET /runs/{run_id}`
- `GET /runs/{run_id}/details`
- `GET /runs/{run_id}/audio`
- `GET /runs/{run_id}/tallies.csv`
- `GET /runs/export.csv`
- `WS /runs/{run_id}/stream`: authenticate with `Authorization: Bearer <token>`, `X-API-KEY: <key>` (`read` scope), the `bearer, <token or key>` subprotocol (browsers; the server echoes `bearer`), or the single-user cookie. Deprecated: `?token=` / `?api_key=` still work but log a warning.

Items:
- `GET /items`
- `GET /items/smart-counts`
- `GET /items/stories?item_ids=<id>&item_ids=<id>` (up to 200 ids)
- `POST /items/batch-update` (batch triage flags)
- `GET /items/{item_id}`
- `PATCH /items/{item_id}` (flagging)

Item saved views:
- `GET /{watchlist_id}/item-views`
- `POST /{watchlist_id}/item-views`
- `PATCH /{watchlist_id}/item-views/{view_id}`
- `DELETE /{watchlist_id}/item-views/{view_id}`

Outputs:
- `POST /outputs`
- `GET /outputs`
- `GET /outputs/{output_id}`
- `GET /outputs/{output_id}/download`
- `GET /outputs/{output_id}/evidence`
- `GET /outputs/{output_id}/readiness`

Content alerts:
- `GET /{watchlist_id}/content-alert-rules`
- `POST /{watchlist_id}/content-alert-rules`
- `POST /{watchlist_id}/content-alert-rules/preview` (read-only trial)
- `PATCH /{watchlist_id}/content-alert-rules/{rule_id}`
- `DELETE /{watchlist_id}/content-alert-rules/{rule_id}`
- `GET /{watchlist_id}/alerts`
- `GET /{watchlist_id}/alerts/{alert_id}`
- `PATCH /{watchlist_id}/alerts/{alert_id}` (review state)

Templates:
- `GET /templates`
- `GET /templates/{template_name}` (optional `version` query parameter)
- `GET /templates/{template_name}/versions`
- `POST /templates` (create or update)
- `POST /templates/validate` (syntax check only)
- `POST /templates/preview` (render against run context)
- `POST /templates/compose/section` (manual inline section generation)
- `POST /templates/compose/flow-check` (manual final flow-check diff)
- `DELETE /templates/{template_name}`

In multi-user mode each account has its own names, revisions and composer metadata. Manual outputs and scheduled briefings use the owner's templates. A name private to another account returns 404. Release templates are shared and read-only. Saving or deleting one returns 403. Choose a different name to save a personal copy.

Single-user mode keeps the original template directory. Multi-user deployments leave old ownerless files and Collections imports in place and hide them from users. See [ADR-342](../ADR/342-watchlist-template-ownership.md) for the offline ownership check, migration and rollback procedure.

Scoped list filters:
- `GET /sources?watchlist_id=<id>`
- `GET /jobs?watchlist_id=<id>`
- `GET /runs?watchlist_id=<id>`
- `GET /runs/export.csv?watchlist_id=<id>`
- `GET /items?watchlist_id=<id>`
- `GET /items/smart-counts?watchlist_id=<id>`
- `GET /outputs?watchlist_id=<id>`

`watchlist_id` filters return `404` when the Watchlist does not exist or has been deleted. The legacy `/{watchlist_id}/clusters` route currently uses a job id despite the path segment name; this route is preserved for compatibility.

## Research Radar

The private academic routes share the Watchlists prefix `/api/v1/watchlists/academic`. See [monitor setup and scheduling](../Architecture/research.md#research-radar-monitoring-phase-2-private-deployment) and the [operator runbook](../Runbooks/research_radar.md). A disabled deployment returns 404.

1. Use `POST /preview` to sample a query. Confirm a new schedule with `POST /monitors`. Use the returned monitor ID and revision to read, edit, pause, resume or delete it.
2. Read `GET /monitors/{monitor_id}/briefing` for the frozen selection. Use `GET /matches?watchlist_id=12` and `GET /matches/{match_id}` for current evidence. `GET /cards?watchlist_id=12` reports analysis progress. `POST /matches/{match_id}/retry` retries failed analysis.
3. To attach a paper, send `POST /handoff` with the chosen private Research Workspace ID and up to 20 distinct matches. For a frozen entry use its observation ID. For current evidence use the ID on the displayed card. Both IDs are 64 lowercase hexadecimal characters. The example uses placeholders.

```json
{
  "workspace_id": "my-study",
  "confirm_full_text": false,
  "selections": [
    {"match_id": "<match_id>", "observation_id": "<observation_id>"}
  ]
}
```

Send `X-TLDW-Expected-User-ID` with the identity shown at confirmation. A stale identity returns 412. The route checks read and write scopes, Media read and create permissions, rate limits and API quotas. Storage quota admission applies when downloads are enabled. Inaccessible destinations return 404 before retrieval. Duplicate matches, extra fields such as URLs or owner IDs, and non-boolean confirmation return 422.

A 200 response contains `outcomes` in selection order. Inspect each result, including when retrying after a timeout.

| Status | Action |
| --- | --- |
| `existing`, `added` | The source is ready. Use `source_id`, `media_id` and the authenticated `observation_href`. |
| `processing` | Check source readiness. With `import_in_progress` another request holds the work lease and a source may not exist yet. |
| `metadata_only` | No eligible PDF was found. The paper remains in Updates. |
| `restricted` | Review access or provider policy. No new source is promised. |
| `failed` | Retry only the affected selection. For `confirmation_required`, obtain explicit consent before setting `confirm_full_text` to true. For `attachment_failed`, retry with downloads off to reuse the completed Media import. |

With downloads off, only readable personal Media is eligible. With downloads on, absent papers are checked again at the provider. `GET /matches/{match_id}/observations/{observation_id}` returns the exact retained `record`, `id`, `work_id` and `discovered_at`, including versions outside the live detail window. A missing, purged or foreign pair returns 404 on a direct read and an individual unavailable outcome in a batch.

Selections of the same work and observation from several Watchlists share one import. Each selection retains its own provenance. If a batch includes a different observation of that work, retry the `version_conflict` selection separately. The evidence GET also honors `X-TLDW-Expected-User-ID`.

### Explore a paper

When `GET /monitors` reports `settings.exploration_enabled`, a reader can submit one request to `POST /matches/{match_id}/observations/{observation_id}/explore`. Send the expected account header and the two IDs of the displayed card, including for older briefings. Requires Watchlists read scope and the discovery search rate limit.

```json
{"mode": "citers", "intent": "Which papers measured maize yield under drought?", "limit": 10}
```

Use `similar` for related work, `citers` for papers that cite the seed and `references` for papers the seed cites. Intent requires 1–256 characters. The optional limit defaults to 10 and accepts integers from 1 to 20. The server chooses a supported ID from retained evidence. No caller-supplied seed, URL or account is accepted in the body.

A successful response includes the original IDs, `provider`, `mode`, `seed_id`, `status`, `items`, `pool_size`, `unlinked_count` and `truncated`. Each item has a provider `paper_id`, `primary_id`, title, resolver URL and nullable ranking score. `ok` can have zero results. `truncated` warns of incomplete coverage, including discarded malformed rows. `unlinked_count` counts omitted papers without a supported identifier. `unsupported_seed` incurs no lookup. `not_indexed` means the provider could not find the seed.

Disabled capability or inaccessible evidence returns 404. Account mismatch returns 412, invalid input 422 and rate limiting 429. Gateway failure, policy or service unavailability, and timeout return 502, 503 and 504 respectively. Each retry is a new explicit lookup.

### Inspect a paper

Use the `match_id` and `observation_id` from the displayed live or frozen paper. Both endpoints require Watchlists read scope, Media read permission and discovery rate admission. Send `X-TLDW-Expected-User-ID` for the active account. Responses are private and use `Cache-Control: no-store`.

1. Check `settings.inspection_enabled` on the monitor list. Submit `POST /matches/{match_id}/observations/{observation_id}/inspect` with the following JSON.

```json
{"source":"local","question":"How was maize yield measured?"}
```

2. The question must contain 1–256 characters. The local search matches distinct question terms against the first 500,000 Unicode code points of the current personal Media version. Up to four excerpts of at most 480 code points are returned in relevance order. Equal scores preserve text order. The server resolves the paper by identifier. No Media ID, URL or abstract is accepted as a search input.
3. To recheck a local quote, submit its entire `locator` object as the body of `POST /matches/{match_id}/observations/{observation_id}/inspect/resolve`. It contains `media_id`, `version_number`, zero-based inclusive `start`, exclusive `end` and a `digest`. Offsets count Unicode code points. This lookup repeats authorization and returns only the original span. An invalidated locator returns 404. A new search is a separate action.
4. If `settings.external_passages_enabled` is true and the reader explicitly authorizes the transfer, use `source: "firecrawl"` with the same question field. This performs one provider lookup and never imports a document. A provider lead has a rank, a null locator and `verified: false`. The result includes the seed and provider paper ID when available.

Each response includes the original observation pair, `source`, `retrieved_at`, `items`, `verified_count`, `truncated` and `status`. A verified excerpt matches the exact local version and offsets. No claim is automatically accepted. `no_match` means the search found no relevant passages and `unavailable` means there was no usable copy or indexed record. Neither rules out a finding. Check for truncation before drawing conclusions. Handle 403 for lost access, 404 for disabled or removed resources, 412 for changed accounts, 422 for invalid input and 429 or 5xx for temporary failures.

### Watch incoming citations

Use the same private prefix and `X-TLDW-Expected-User-ID` as inspection. Check `GET /monitors` for `settings.citations_enabled`. The server requires an OpenAlex observation with a registered identifier on an active Watchlist. The exact pair from a frozen selection works while that evidence remains available.

1. With read access, send `POST /matches/{match_id}/observations/{observation_id}/citation-watch/preview`. For example, this checks daily at 08:00 UTC with a seven-day initial window and a maximum of twenty works per occurrence.

```json
{"schedule":{"local_time":"08:00","timezone":"UTC"},"initial_days":7,"works_per_run":20}
```

2. Review the returned Watchlist, OpenAlex `seed_id`, `direction: "citers"`, depth, limits, schedule and next run. Preview uses one request for up to five sample works. Only `status: "complete"` or `"more"` issues a private one-hour `preview_token`. Purging any Radar monitor invalidates that owner’s pending citation previews. A truncated sample can omit papers. The preview never establishes the baseline.
3. After explicit approval, POST to the same path without `/preview`, adding `"confirm":true` and the exact `preview_token` to the unchanged body. Read and write access are required. Repeating a confirmed request returns the existing monitor. A conflicting request for the same Watchlist member returns 409. Invalid limits or altered preview settings return 422. Missing evidence or a disabled capability returns 404.
4. Manage the monitor through the existing pause, resume, archive, restore and purge routes. The target and settings are fixed. To replace a watch, archive and purge it first. The next watch starts with a fresh silent baseline. Check the [operator guide](../Runbooks/research_radar.md#citation-watches) for request costs, failure states and limitations.

### Rate and rank papers in Updates

Use the private `/api/v1/watchlists/academic` prefix. Pass `X-TLDW-Expected-User-ID` as for citation watches. The monitor list advertises `settings.ranking_enabled`. Match list and detail include `feedback` and `feedback_allowed`. A work with conflicting identifiers awaiting review cannot contribute a judgment.

- `POST /feedback` requires read and write access. Supply the current `watchlist_id`, `match_id` and `rating`. Choose `"relevant"`, `"irrelevant"` or JSON `null` to clear. The server echoes the saved choice. Each member has one current vote.
- `POST /feedback/reset` requires read and write access. Send `{"watchlist_id":12,"confirm":true}`. The response gives `watchlist_id` and the number `cleared`. Clearing remains available while ranking is disabled if Radar itself is on.
- `POST /ranking` requires read access and `media.read`. Send `{"watchlist_id":12,"confirm":true}` and optionally a `workspace_id` for this call. The server chooses the model. Embedding rate limits and the daily API call limit apply. Date paging stays at `GET /matches` with its original cursor.

Only `ranked` returns suggestions. Each item carries its membership ID, title, discovery date and normalized `score`, `feedback_score`, `novelty_score` and optional `workspace_score`. These numbers explain ordering and are not probabilities. The response includes bounded sample counts and both precision measurements when evaluated. Keep the date view on `insufficient`, `regressed`, `unavailable` or `no_candidates`. Discard results on an account or Watchlist change. Refresh after 409 for stale inputs. Never silently switch to a different Workspace on an authorization failure. See the [ranking runbook](../Runbooks/research_radar.md#ranking-in-updates).

## Content alert rules

Send the same body to preview as to create a rule. Preview samples up to 50 recent ingested items from this Watchlist's job history. It returns `checked`, `eligible` (after current feed restrictions), `matched` and up to three example excerpts. It creates no rules or alerts and sends no notifications. A match shows what the draft would find now, independent of past delivery or deduplication.

The matcher joins nonempty title, summary, content, URL and space-separated item tags with newlines. Contains ignores case. Exact compares the complete combined text, including case. Regex in either rule kind or match mode selects a case-insensitive regular expression by default. Other kinds label the match and do not run a classifier.

Omit `source_constraints` and `metadata` on PATCH to preserve them. Sending either replaces that entire object. Set `metadata.notification_snooze_until` to an ISO 8601 timestamp with a timezone to keep recording matches while skipping outbound notification attempts until that time. Clear the value to resume. Already queued messages are unaffected. Disabling the rule stops both matching and notifications for future items.

Set `metadata.alert_expires_at` to a timezone-aware ISO 8601 timestamp such as `2027-06-01T15:00:00Z`. At or after that instant the evaluator stops creating alerts and sending notifications. The enabled flag is preserved. Clear the timestamp to resume an enabled rule or set a later time to extend it. A historical preview still tests the text and feed conditions.

Each newly evaluated match can carry `evidence.notification` with `recorded_at` (UTC) and `outcome`. This describes the local notification service decision for that item. It cannot confirm delivery to a recipient. Older records and interrupted attempts may have no outcome.

| Outcome | Meaning |
| --- | --- |
| `logged` | Written to the local notification log |
| `failed` | Local logging failed. Other routing may still have occurred |
| `batched` | Accepted into a digest queue |
| `skipped` | Below the configured severity threshold |
| `snoozed` | The rule suppressed the attempt |
| `error` | The notification service raised an error |
| `unknown` | No recognized result |

## Minimal payloads

Create a Watchlist:
```json
{
  "name": "Healthcare ransomware",
  "description": "Track hospital impact reports",
  "objective": "Find new ransomware reports affecting hospitals in Germany",
  "domain": "cti_osint",
  "priority": "high",
  "tags": ["ransomware", "healthcare"]
}
```

Update a Watchlist lifecycle or metadata:
```json
{
  "status": "archived",
  "priority": "critical",
  "tags": ["cti", "ransomware"]
}
```

Create a source (RSS):
```json
{
  "name": "Example Feed",
  "url": "https://example.com/feed.xml",
  "source_type": "rss",
  "tags": ["news"],
  "watchlist_id": 42
}
```

Watchlists fetches the URL before saving an RSS source. It recognizes RSS documents with a channel, RSS 1.0 (RDF), and Atom 1.0, including feeds with zero entries. A feed can have any filename or content type. For a homepage or article, select **Website** in the UI or send `source_type: "site"`.

A single create or edit returns HTTP 422 with a reason when the server cannot verify the feed. Enter the publisher's direct feed URL or retry if the publisher is temporarily unavailable. Verification follows the server's outbound network policy and allows up to eight seconds and 8 MiB per feed. Changing an RSS URL or switching a Website source to RSS runs the check again. Editing a name or tags does not require the publisher to be online.

Create a source (site + scrape rules):
```json
{
  "name": "Docs Changelog",
  "url": "https://docs.example.com/changelog",
  "source_type": "site",
  "settings": {
    "top_n": 10,
    "discover_method": "auto",
    "scrape_rules": {
      "list_url": "https://docs.example.com/changelog",
      "item_selector": ".entry",
      "title_selector": "h2 a",
      "link_selector": "h2 a",
      "summary_selector": ".summary",
      "date_selector": "time"
    }
  }
}
```

To switch a scheduled monitor to manual, send `{"schedule_expr": null}` to `PATCH /jobs/{job_id}`. This clears the next scheduled time and disables the linked schedule. An omitted schedule leaves the existing cadence unchanged. Setting `active` alone cannot restart a manual schedule. Set a new cron expression to resume recurring checks.

When a job filter's `require_include` is omitted or null, both preview and execution inherit the organization or server setting. Explicit true or false overrides that default.

Create a job:
```json
{
  "name": "Docs updates",
  "watchlist_id": 42,
  "scope": {"sources": [123]},
  "schedule_expr": "0 */6 * * *",
  "timezone": "UTC",
  "ingest_prefs": {"persist_to_media_db": true},
  "output_prefs": {
    "deliveries": {
      "email": {
        "enabled": true,
        "subject": "Daily Watchlist Digest"
      }
    }
  }
}
```

Create a content alert rule:
```json
{
  "name": "Active exploitation",
  "rule_kind": "cve",
  "match_mode": "contains",
  "pattern": "CVE-2026-1234",
  "severity": "critical",
  "source_constraints": {
    "source_tags": ["advisory"]
  },
  "metadata": {
    "descriptor": "active exploitation"
  }
}
```

Supported rule kinds are `keyword`, `regex`, `descriptor`, `classification`, `entity`, `ioc`, and `cve`. The first implementation is deterministic text matching; richer extractors can later populate descriptors, classifications, entities, and IOCs before matching. `source_constraints` is structured JSON and may include `source_ids`, `source_types`, `source_tags`, or `url_contains`.

Review a content alert:
```json
{
  "status": "read"
}
```

Alert review states are `unread`, `read`, and `dismissed`.

List Watchlist Updates with server-backed triage filters:
```bash
curl "$BASE/api/v1/watchlists/items?watchlist_id=42&sort=alert_severity_desc&has_alert=true&include_alert_summary=true&size=50" \
  -H "Authorization: Bearer $TOKEN"
```

Batch mark all matching unread alert Updates as reviewed:
```json
{
  "watchlist_id": 42,
  "scope": {
    "reviewed": false,
    "has_alert": true,
    "alert_status": "unread"
  },
  "reviewed": true,
  "limit": 500
}
```

Save an Updates review view for a Watchlist:
```json
{
  "name": "Unread critical alerts",
  "filters": {
    "reviewed": false,
    "has_alert": true,
    "alert_severity": "critical"
  },
  "sort": "alert_severity_desc",
  "is_default": false
}
```

Trigger a run:
```json
{}
```

Preview candidates without ingestion:
```json
{}
```

Create/update a template with visual composer metadata (dual storage):
```json
{
  "name": "newsletter_template",
  "format": "md",
  "content": "# {{ title }}\n{% for item in items %}\n- {{ item.title }}\n{% endfor %}",
  "overwrite": true,
  "composer_ast": {
    "schema_version": "1.0.0",
    "nodes": [
      {"id": "header-1", "type": "HeaderBlock", "source": "# {{ title }}"},
      {"id": "loop-1", "type": "ItemLoopBlock", "source": "{% for item in items %}\n- {{ item.title }}\n{% endfor %}"}
    ]
  },
  "composer_schema_version": "1.0.0",
  "composer_sync_hash": "abc123",
  "composer_sync_status": "in_sync"
}
```

Manually generate a section draft (preview only):
```json
{
  "run_id": 42,
  "block_id": "intro-1",
  "prompt": "Write a concise introduction in 2 sentences.",
  "input_scope": "all_items",
  "style": "neutral",
  "length_target": "short"
}
```

Run final flow-check (manual suggest/auto modes):
```json
{
  "run_id": 42,
  "mode": "suggest_only",
  "sections": [
    {"id": "intro-1", "content": "Intro paragraph"},
    {"id": "body-1", "content": "Body paragraph"}
  ]
}
```

## Filters (job-level)

Payload shape:
```json
{
  "filters": [
    {"type": "keyword", "action": "include", "value": {"keywords": ["llm", "ai"]}},
    {"type": "regex", "action": "exclude", "value": {"pattern": "sponsored"}}
  ],
  "require_include": true
}
```

Filter types: `keyword`, `author`, `date_range`, `regex`, `all`
Actions: `include`, `exclude`, `flag`

## Include-only quick semantics

`require_include` can come from:
- Job filters payload (`job_filters.require_include`)
- Org/admin default (when the job value is unset)

Organization admins can read and change the default with `GET` and `PATCH` on `/api/v1/admin/orgs/{org_id}/watchlists/settings`. Send `{"require_include_default": false}` to turn it off. The update preserves other Watchlists settings and organization metadata. If the stored metadata or its `watchlists` entry cannot be merged as a JSON object, PATCH returns HTTP 409 with `invalid_organization_metadata` and leaves the record unchanged.

Decision summary:

| Effective `require_include` | Any active include rule | Include match found | Result |
| --- | --- | --- | --- |
| `false` | no | n/a | Item may ingest unless excluded |
| `false` | yes | no | Item may ingest unless excluded |
| `false` | yes | yes | Item ingests (and can be flagged) |
| `true` | no | n/a | Item is filtered (include-only guard) |
| `true` | yes | no | Item is filtered |
| `true` | yes | yes | Item ingests (unless excluded by higher-priority rule) |

Notes:
- Exclude rules still win when they match.
- Invalid regex filters fail safely (no crash); include-only mode can still filter all items when no include matches.

## Template Composer Notes

- Runtime rendering still uses `content` as source of truth.
- Visual composer metadata is persisted in parallel (`composer_ast`, schema, sync status/hash).
- Unsupported Jinja syntax is preserved as `RawCodeBlock` in visual mode; it is never dropped.
- Inline section generation and final flow-check are manual-only authoring/preview helpers in v1.
- `compose/flow-check` does not schedule jobs or auto-run future outputs; it only returns suggestions/patches.

## OPML import/export examples

Import OPML with optional defaults:
```bash
curl -X POST "$BASE/api/v1/watchlists/sources/import" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@subscriptions.opml" \
  -F "active=true" \
  -F "group_id=12" \
  -F "tags=research" \
  -F "tags=ai"
```

OPML imports check each new `xmlUrl`. Bulk creation and OPML import return HTTP 200 with a result for each entry. A rejected entry has `status: "error"` and an explanation in `error`. The other valid entries are saved.

Single-source creation and successful bulk entries return `was_created` for a new source record and `was_attached` for a newly inserted watchlist membership.

`DELETE /api/v1/watchlists/{watchlist_id}/sources/{source_id}` returns HTTP 204 after detaching a source from that watchlist. Both IDs must belong to the authenticated user. Repeating the call is safe. The source and its other watchlist memberships are preserved.

Export all sources as OPML:
```bash
curl "$BASE/api/v1/watchlists/sources/export" \
  -H "Authorization: Bearer $TOKEN" \
  -o watchlists_sources.opml
```

Export with filters (`group` supports repeated params for OR semantics):
```bash
curl "$BASE/api/v1/watchlists/sources/export?type=rss&tag=ai&group=12&group=19" \
  -H "Authorization: Bearer $TOKEN" \
  -o watchlists_rss_ai_groups_12_19.opml
```

Filter semantics for OPML export:
- Repeated `group` values are OR-ed.
- `tag` + `group` are combined with AND semantics.
- Unknown `group` ids return HTTP 200 with an empty OPML source list.

## Dedup/seen tools

Inspect per-source seen state:
```bash
curl "$BASE/api/v1/watchlists/sources/123/seen?keys_limit=20" \
  -H "Authorization: Bearer $TOKEN"
```

Clear seen state for a source (also clears source backoff by default):
```bash
curl -X DELETE "$BASE/api/v1/watchlists/sources/123/seen?clear_backoff=true" \
  -H "Authorization: Bearer $TOKEN"
```

Admin-only inspect/reset for another user:
- Add `target_user_id=<user_id>` query param.
- Non-admin calls with `target_user_id` return `403` (`watchlists_admin_required_for_target_user`).

Cross-user read support (`target_user_id`) is also available for admin users on:
- `GET /sources`
- `GET /sources/{source_id}`
- `GET /jobs`
- `GET /jobs/{job_id}`
- `GET /jobs/{job_id}/runs`
- `GET /runs`
- `GET /runs/export.csv`
- `GET /runs/{run_id}`
- `GET /runs/{run_id}/details`
- `GET /runs/{run_id}/audio`
- `GET /runs/{run_id}/tallies.csv`
- `GET /items`
- `GET /items/{item_id}`

Sharing policy is controlled by `WATCHLIST_SHARING_MODE`:
- `admin_cross_user` (default): admin can read cross-user watchlists data
- `admin_same_org`: admin cross-user reads require overlapping org membership
- `private_only`: cross-user reads blocked

## Alerts boundary

Watchlist content alerts are user-facing notifications created when newly collected Watchlist items match user-defined descriptors, classifications, entities, keywords, CVEs, IOCs, or source constraints. Alert records preserve matched evidence, item/run/job/source IDs, snippets, and review state.

Each run takes a snapshot of all enabled content rules when it first evaluates an ingested item for that Watchlist. Source refreshes resolve memberships once per source. New or edited rules take effect in the next snapshot; until then an edited rule keeps matching as it was. Before recording a match, the server checks that the rule still exists and remains enabled, so a deleted or disabled rule stops producing alerts at once. Concurrent matches for the same Watchlist, rule and item produce one stored alert and only the creator dispatches a notification.

Run health is available through overview counts, run status and source outcomes. The legacy run-stat rule store and router were retired under ADR-141. Product Watchlists use the Watchlists content rules and notifications, independent of Topic Monitoring.

## Updates triage

The selected Watchlist review queue is user-facing "Updates" copy in the WebUI while the API keeps the existing `items` route names for compatibility.

`GET /items` supports these Stage 4 triage query parameters:
- `sort`: `created_desc`, `created_asc`, `published_desc`, `published_asc`, `unread_first`, `source_asc`, or `alert_severity_desc`. Default behavior remains `created_desc`.
- `reviewed`, `queued_for_briefing`, `status`, `run_id`, `job_id`, `source_id`, `watchlist_id`, `q`, `since`, and `until`.
- `has_alert`, `alert_status`, `alert_severity`, and `alert_rule_id` for content-alert-aware review queues.
- `include_alert_summary=true` to attach compact alert context to each returned item.

`GET /items/smart-counts` accepts the same Watchlist, source, search, date, status, and alert filters. It also supports `queue_run_id` for queued-count scoping.

A run records an article every time it meets it. Outside a `run_id` or `job_id` scope, lists and counts show each article once per Watchlist: full text first, then the latest failed or filtered copy, then a repeat. A repeat keeps the read state; getting the full text makes an article unread again. Articles left out by filters are not unread unless `status=filtered` is asked for.

`GET /items/stories` groups the given items that report the same story. Two items are linked when they come from different feeds within three days and share a claim cluster, or have closely matching headlines (at least four shared content words, covering 80% of the shorter one). Items in no story are left out. Claim clusters only exist for items saved to the Media DB with claims extracted and clusters built.

When `include_alert_summary=true`, each item may include:
- `total`, `unread`, `read`, and `dismissed` alert counts.
- `highest_severity`, `latest_alert_id`, `latest_alert_status`, and `latest_alert_created_at`.
- `latest_matched_text`, `rule_ids`, and `severities`.

Batch triage uses `POST /items/batch-update`. Provide exactly one of:
- `item_ids`: explicit selected/page item IDs.
- `scope`: all-filtered item criteria using `run_id`, `job_id`, `source_id`, `status`, `reviewed`, `queued_for_briefing`, `q`, `search`, `since`, `until`, `has_alert`, `alert_status`, `alert_severity`, or `alert_rule_id`.

The batch payload may set `reviewed`, `status`, and/or `queued_for_briefing`. `limit` defaults to `500` and is capped at `5000`. Responses include `matched`, `changed`, `unchanged`, `failed`, ID lists, `capped`, `exhausted`, and the effective `limit` so clients can explain partial results.

Saved item views are Watchlist-scoped and persist via `/{watchlist_id}/item-views`. Each view stores `name`, `filters`, `sort`, `is_default`, timestamps, and the owning `watchlist_id`. Filters are intentionally the same server-backed item filters used by the Updates queue.

Each user can select one default item view per Watchlist and one default job output preset across their Watchlists. Creating or updating a preference with `is_default: true` switches that default in one transaction. A failed switch keeps the previous selection. Setting the current default to `false` or deleting it leaves the scope without a default. When upgrading data with multiple historical defaults, the first previously listed default survives, ordered by `updated_at` descending and then by `id` descending. The upgrade preserves all preferences and their timestamps.

Report/briefing handoff remains the `queued_for_briefing` flag on items. Stage 4 supports selecting and queueing evidence; it does not create defensible report artifacts, immutable evidence snapshots, weak-evidence warnings, or a full report builder. Those are Stage 5 responsibilities.

## Ingestion and persistence

- Watchlists always store run stats and scraped items in the Watchlists DB.
- Set `ingest_prefs.persist_to_media_db=true` to persist items into the Media DB.
- Items track status: `ingested`, `filtered`, `duplicate`, or `error`.

### Run status

A finished run is `succeeded`, `partial`, `failed` or `cancelled` (see `Docs/ADR/109-watchlists-partial-runs.md`):

- `partial`: at least one source had a problem and at least one was usable. The briefing is still produced, and `error_msg` says how many feeds had problems.
- `failed`: no source was usable, or the run itself failed. No briefing is produced.

`stats.source_statuses` lists every source with its `status`, `error`, `items_found` and `items_ingested`. `error:backoff` is a source waiting to retry after errors; `deferred` is a source waiting because its feed is unchanged or asked for a delay.

A source that cannot be reached 10 times in a row is paused (see `Docs/ADR/116-watchlists-feed-auto-pause.md`): `active` is false and `status` is `paused` or `paused:<code>`. Runs list paused sources in scope; a run with only paused sources is `failed`. Setting `active` to true on an inactive source clears its errors and wait. Sources report `last_success_at`, `consec_errors`, `consec_not_modified` and `defer_until`.

### Testing a web page as a feed

When `POST /sources/test` or `POST /sources/{source_id}/test` is given a web page that links to feeds, `diagnostics.suggested_feed_urls` lists them so a client can offer the right address.

## Outputs

Create a base report from a run:
```json
{
  "run_id": 456,
  "title": "Docs digest",
  "format": "md",
  "ingest_to_media_db": true
}
```

Outputs can render templates (Markdown or HTML). Set `template_name` to use a named template. Each manual report has its own download and evidence snapshot. Submitting the same title and format again adds a short suffix to the new output title. Automatic retries of the same briefing occurrence and version return the original output and its saved content.

Output provenance:
- Generated Watchlists outputs include `metadata.origin="watchlists"`.
- New outputs include `metadata.watchlist_id`, `metadata.job_id`, `metadata.run_id`, `metadata.item_ids`, and `metadata.version`.
- Concurrent manual requests for one owner's run receive distinct versions. The main report and its generated variants share that request's version. Deleting a report preserves its issued version. A failure after reservation can leave a gap.
- `GET /outputs?watchlist_id=<id>` filters by the Watchlist's jobs. Older outputs that do not yet carry `metadata.watchlist_id` are still returned when their stored `job_id` belongs to the requested Watchlist.
- `GET /outputs?run_id=<id>` and `GET /outputs?job_id=<id>` remain supported and can be combined with `watchlist_id`.

Stage 5 defensible report fields on `POST /outputs`:
- `item_ids` selects items from a single run by default. An empty list or a missing item returns HTTP 400 with `items_not_found`. Items from another run return `items_must_belong_to_run`. Omitting the field keeps the default selection of collected items.
- Set `selection_watchlist_id` to combine updates from multiple runs in one owned Watchlist. Send unique `item_ids` in display order and use a contributing `run_id` for storage and versioning. Each evidence row records its source, run and monitor. The server rejects missing or out-of-scope updates. Combined reports include only selected material and use no inherited processing or delivery settings. They support text rendering only, with no excluded trail, external delivery, audio, enrichment or media ingestion.
- For a private manual report, send `"deliveries": {"email": {"enabled": false}, "chatbook": {"enabled": false}}`, `"generate_audio": false` and `"generate_tts": false`. The Watchlists editors send these overrides on creation and regeneration. Other API clients that omit them can inherit the monitor’s delivery and audio settings.
- `report_preset`: `auto`, `cti_osint`, `news_briefing`, or `general_research`. `auto` resolves from the Watchlist domain when available.
- `include_evidence_table`: include immutable evidence rows in the render context. Default `true`.
- `include_excluded_items`: capture same-run excluded/unselected items in the evidence snapshot. Default `true`.
- `require_reviewed_items`: warn when included Updates have not been reviewed. Default `false`.
- `allow_weak_evidence`: allow generation when readiness is `warning`. Set `false` to reject weak evidence with `422 report_readiness_warning`.
- `template_name` and `template_version`: render a stored Watchlists template. Built-in Stage 5 templates include `cti_osint_report_markdown` and `news_briefing_markdown`.
- `summarize` and `summarize_prompt`: summarize each included item with the LLM before rendering. In `summarize_prompt`, and in `briefing_summary.prompt` and `briefing_summary.per_group_prompt`, the first `{text}` marks where the text goes; without it the text is appended after the prompt. Other braces are literal. With `summarize`, a user over an LLM quota gets a 402 and no output is created, unless the summaries' provider (`llm_provider`, else the job's `output_prefs.llm.provider`) runs on a key the user stored that bills them (see `Docs/User_Guides/Server/BYOK_User_Guide.md`): then the summaries run on that key, do not count, and the output is created. Briefing summaries and topic grouping run after the response, on the server's key, so a refusal there sets the output's `metadata.enrichment_status` to `failed` and `metadata.enrichment_error` to the 402 text (see `Docs/Operations/Usage_Quotas.md`).
- Article summaries use the stored full text when available, then the feed summary or title. If the provider returns no usable answer, templates can still display the original excerpt. A later request calls the provider again.
- Deferred group and briefing summaries record a failed phase when the provider gives no usable answer. Successful group replies remain available in `metadata.enriched_groups`. The Scheduler can retry transient provider failures and rate limits once. A permanent provider error or quota/policy refusal leaves the output available with failed enrichment.

Create a CTI/OSINT report from queued Updates:
```json
{
  "run_id": 456,
  "item_ids": [1001, 1002],
  "title": "Healthcare ransomware activity - May 15",
  "format": "md",
  "report_preset": "cti_osint",
  "template_name": "cti_osint_report_markdown",
  "include_evidence_table": true,
  "include_excluded_items": true,
  "allow_weak_evidence": true
}
```

Create a news briefing with source-diversity and recency context:
```json
{
  "run_id": 789,
  "item_ids": [2101, 2104, 2108],
  "title": "Election litigation briefing",
  "format": "md",
  "report_preset": "news_briefing",
  "template_name": "news_briefing_markdown",
  "include_evidence_table": true,
  "include_excluded_items": true
}
```

Stage 5 output metadata includes:
- `report_preset`
- `report_schema_version`
- `report_snapshot_path`
- `report_readiness` with `state`, `score`, and `warnings`
- `included_item_count`
- `excluded_item_count`
- `excluded_item_total_count`
- `excluded_items_truncated`
- `source_count`
- `missing_source_count`
- `alert_count`
- `critical_alert_count`
- `weak_evidence_warning_count`

Readiness states:
- `ready`: report has included evidence and no readiness warnings.
- `warning`: report can be generated, but users should review caveats before relying on it.
- `blocked`: report cannot be generated without included evidence.
- `legacy_live_only`: older output without an immutable snapshot; the server can only expose current metadata/readiness.

Readiness warning codes currently include:
- `no_included_items`: no items were selected for the report.
- `single_source`: only one source is represented.
- `missing_source_provenance`: one or more included items lack source provenance.
- `unreviewed_items`: included items were queued but not reviewed.
- `no_alert_evidence`: CTI report has no matching content alert evidence.
- `stale_news`: news briefing contains stale included updates.
- `legacy_live_only`: output predates immutable evidence snapshots.

Fetch immutable report evidence:
```bash
curl "$BASE/api/v1/watchlists/outputs/9001/evidence" \
  -H "Authorization: Bearer $TOKEN"
```

Response shape:
```json
{
  "output_id": 9001,
  "immutable_snapshot": true,
  "readiness": {
    "state": "warning",
    "score": 76,
    "warnings": [
      {
        "code": "single_source",
        "severity": "warning",
        "message": "Only one source is represented.",
        "affected_item_ids": [1001]
      }
    ]
  },
  "snapshot": {
    "schema_version": 1,
    "snapshot_id": "watchlist-report-...",
    "generated_at": "2026-05-15T12:00:00Z",
    "preset": "cti_osint",
    "included_items": [
      {
        "id": 1001,
        "title": "Vendor advisory confirms exploitation",
        "url": "https://vendor.example/cve",
        "source_name": "Vendor Advisory",
        "published_at": "2026-05-15T10:00:00Z",
        "summary": "Active exploitation against edge devices.",
        "reviewed": true,
        "queued_for_briefing": true,
        "alerts": [
          {
            "rule_name": "Critical CVE",
            "severity": "critical",
            "matched_text": "CVE-2026-1234"
          }
        ]
      }
    ],
    "excluded_items": [
      {
        "id": 1003,
        "title": "Background market note",
        "reason": "not_queued_for_report"
      }
    ],
    "source_summary": {"unique_source_count": 2, "missing_source_count": 0},
    "included_count": 1,
    "excluded_count": 1,
    "alert_count": 1,
    "critical_alert_count": 1
  }
}
```

`GET /outputs/{output_id}/readiness` returns only the `readiness` object. For legacy outputs without `metadata.report_snapshot_path`, `/evidence` returns `immutable_snapshot=false`, `snapshot=null`, and `readiness.state="legacy_live_only"`.

Create a report plus TTS variant output (`type=tts_audio`, `format=mp3`):
```json
{
  "run_id": 456,
  "title": "Docs digest",
  "format": "md",
  "generate_tts": true,
  "tts_model": "kokoro",
  "tts_voice": "af_heart",
  "tts_speed": 1.0
}
```

Create a report and enqueue multi-voice audio briefing workflow:
```json
{
  "run_id": 456,
  "title": "Docs digest",
  "generate_audio": true,
  "target_audio_minutes": 8,
  "audio_model": "kokoro",
  "audio_voice": "af_heart",
  "audio_speed": 1.0,
  "background_audio_uri": "file:///absolute/path/to/background-bed.mp3",
  "background_volume": 0.2,
  "background_delay_ms": 500,
  "background_fade_seconds": 2.5,
  "llm_provider": "openai",
  "llm_model": "gpt-4o-mini",
  "persona_summarize": true,
  "persona_id": "analyst",
  "persona_provider": "openai",
  "persona_model": "gpt-4o-mini",
  "voice_map": {"HOST": "af_bella", "REPORTER": "am_adam"}
}
```

When `generate_audio=true`, output metadata includes:
- `audio_briefing_requested`
- `audio_briefing_task_id`
- `audio_briefing_status` (`pending`, `skipped`, or `enqueue_failed`)

Poll audio briefing status/artifact for the run:
```bash
curl "$BASE/api/v1/watchlists/runs/456/audio" \
  -H "Authorization: Bearer $TOKEN"
```

`GET /runs/{run_id}/audio` typically returns:
- `status: pending` while workflow/artifact is not ready
- `status: completed` with `download_url` when audio artifact is available

## Scrape rules quick notes

Supported fields include:
- `item_selector` / `entry_selector` (list entries)
- `title_selector` / `title_xpath`
- `link_selector` / `url_selector`
- `summary_selector` / `summary_xpath`
- `content_selector` / `content_xpath`
- `date_selector` / `published_xpath`
- `limit`, `pagination`, `alternates`

Full rules live in `tldw_Server_API/app/core/Watchlists/fetchers.py`.

### Publication trends

`GET /api/v1/watchlists/academic/monitors/{monitor_id}/trends?days=7&offset=0` requires Watchlists read access. Assert the current account with `X-TLDW-Expected-User-ID` as for retained observations. Check `settings.trends_enabled` on the monitor list first. Responses are private and use `Cache-Control: no-store`.

- Select an active topic in an active owned Watchlist. Citation monitors are excluded. `days` accepts 7 (default) or 30. Each half ends on the day before the next begins. The latest period ends yesterday in UTC.
- `previous` and `current` have inclusive `start` and `end`, distinct topic `count`, Watchlist `corpus` and fractional `share`. The denominator is the union of the current revisions of active topics in this Watchlist. Works shared across topics count once in the denominator. Share is null when that denominator is zero.
- `relative_change` is the count difference divided by the previous count. A value of 0.25 means a 25% increase. Null means withheld. Check `warnings` for `coverage`, `unresolved`, `small_sample` and `zero_baseline`, then inspect `incomplete_providers`, `excluded` and `minimum_sample`. Reported dates come from retained provider metadata. An arXiv submission may precede journal publication.
- `papers` lists up to 20 contributing works, newest publication first with membership ID breaking ties. Retrieve the retained version using `GET /matches/{match_id}/observations/{observation_id}` under the same prefix. Use `next_offset` until null. This is a live read. Restart at zero if the daily boundary or monitor state changes during paging.
- A disabled feature or unavailable topic returns 404. Invalid periods or offsets return 422. The report fails closed with 409 above 50 active monitors or 20,000 current topic observation links per Watchlist. Coverage checks use the latest 128 retained runs per topic. A missing window withholds the change even when counts are available.

See [the pilot and rollback procedure](../Runbooks/research_radar.md#publication-trends).
