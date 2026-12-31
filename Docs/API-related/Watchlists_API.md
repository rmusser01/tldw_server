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
- `GET` and `PUT /reading-sync` (account preference)
- `POST /read-selections` and `POST /read-actions` (confirm the verified targets)
- [Smart Folders](#smart-folders) under `/smart-folders`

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

Review an inspected Update from an alert filter with `POST /items/batch-update`. Use the observed UID and review version for each entry. Reviewing evidence leaves the alert's own acknowledgement unchanged.
```json
{
  "watchlist_id": 42,
  "item_ids": [17],
  "versions": {
    "17": {"uid": "a80c4834-f419-4704-9dc3-57416cf19351", "review_version": 2}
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
- `is_read`, `reviewed`, `queued_for_briefing`, `status`, `run_id`, `job_id`, `source_id`, `watchlist_id`, `q`, `since`, and `until`.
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
- `scope`: all-filtered item criteria using `run_id`, `job_id`, `source_id`, `status`, `is_read`, `reviewed`, `queued_for_briefing`, `q`, `search`, `since`, `until`, `has_alert`, `alert_status`, `alert_severity`, or `alert_rule_id`.

The batch payload may set `is_read`, `reviewed`, `status`, and/or `queued_for_briefing`. `limit` defaults to `500` and is capped at `5000`. Responses include `matched`, `changed`, `unchanged`, `failed`, ID lists, `capped`, `exhausted`, and the effective `limit` so clients can explain partial results.

After reader cutover, use the UID and versions from `GET /items` or `GET /items/{item_id}`. For example, a review-only `PATCH /items/17` accepts `{"uid":"a80c4834-f419-4704-9dc3-57416cf19351","reviewed":true,"review_version":2}`. A read change needs `read_version`. Send both versions for a combined change. On a batch, send `versions` keyed by item ID, including for filtered reads. Review requires explicit inspected IDs. A queue-only patch can still send `{"queued_for_briefing":true}`. A missing or stale identity or version can return `409 stale_reader_entry`. Reload the entries and ask for a fresh decision, even when repeating a value.

Saved item views are Watchlist-scoped and persist via `/{watchlist_id}/item-views`. Each view stores `name`, `filters`, `sort`, `is_default`, timestamps, and the owning `watchlist_id`. Filters are intentionally the same server-backed item filters used by the Updates queue.

Each user can select one default item view per Watchlist and one default job output preset across their Watchlists. Creating or updating a preference with `is_default: true` switches that default in one transaction. A failed switch keeps the previous selection. Setting the current default to `false` or deleting it leaves the scope without a default. When upgrading data with multiple historical defaults, the first previously listed default survives, ordered by `updated_at` descending and then by `id` descending. The upgrade preserves all preferences and their timestamps.

Report/briefing handoff remains the `queued_for_briefing` flag on items. Stage 4 supports selecting and queueing evidence; it does not create defensible report artifacts, immutable evidence snapshots, weak-evidence warnings, or a full report builder. Those are Stage 5 responsibilities.

The `queued_for_briefing` flag controls inclusion in a briefing. Read and unread filters use `is_read`. The report warning and **Needs review** use `reviewed` independently. A Saved View can require both.

## Smart Folders

Paths below are relative to `/api/v1/watchlists`. Each folder, operation, decision, grant and exception belongs to the signed-in owner. Never supply an owner or infer a link from a numeric ID. All IDs in these examples are synthetic. Use the identities and versions returned by your server.

### Reconcile a pre-reader installation

Inspect `GET /reader-upgrade?offset=0&limit=50`. Totals are owner-wide. While `blocked` is true, legacy group or Watchlist links and historical Updates need review. The overview returns 409, and the catalog remains navigable without counts. Monitor runs and WebSub acceptance wait for reconciliation.

For each proposed link, send `POST /reader-upgrade` with `decision` set to `bind` or `discard`, the observed `source_uid`, and exactly one of `group_uid` or `watchlist_uid`. Review each page of historical Updates before posting `{"decision":"acknowledge_history","count":12}` with the current `unresolved_items` total. Acknowledgement preserves history as read-only. It does not establish successful ingestion. Reload the inventory after each decision. A stale proposal returns 409.

### Create and inspect a folder

Check `GET /smart-folders/capabilities` for `enabled`, `reader_ready`, `filing`, `independent`, `semantic` and `unavailable_fields`. Keep the ordinary source reader available if folder access is absent. `GET /smart-folders/selectors` lists Watchlists, groups and sources with stable UIDs. From **Updates**, the editor starts with the current Watchlist. From **All sources** it starts with `{"mode":"all"}`. A selected scope uses the union of `watchlist_uids`, `group_uids` and `source_uids`. Empty selected scope includes no sources.

Test this draft with `POST /smart-folders/preview`, then save it with `POST /smart-folders` for a 201 response.

```json
{
  "name": "Orbital news",
  "scope": {
    "mode": "selected",
    "watchlist_uids": ["2b865065-1fa7-4192-9350-491731f9dc25"]
  },
  "rule": {"type":"predicate","field":"title","operator":"contains","value":"Orbit"},
  "history": {"mode":"all"},
  "grouping": "exact",
  "independent": false,
  "file_on_match": false
}
```

For boolean logic nest conditions in `{"type":"group","operator":"and","children":[…]}` with `and`, `or` or single-child `not`. A tree has up to 64 conditions and eight levels. Retained history defaults to `all`. Use `future` for new arrivals only, or `range` with timezone-aware `start` inclusive and `end` exclusive for the historical window. New eligible arrivals continue to participate.

- A preview returns `sample`, `articles`, `complete:false` and an optional `operation_uid`. Join `sample.results[].entry_uid` to `articles[].uid` for evidence. Use `?entry_uid=…` for one entry or `?full=true` for a full comparison (202). Poll `GET /smart-folders/operations/{operation_uid}` for the completed `preview`. Check partial counts, pending work, additions, removals and projected unread sources and Collections articles separately. A test or edit preview grants no filing authority.
- `GET /smart-folders` returns `{"folders":[…]}`. `GET /smart-folders/{uid}` returns one summary with the definition, `revision`, `rule_revision`, `active_revision`, `scope_version`, `health`, `pause`, `operation_uid` and counts. Replace the draft with `PATCH /smart-folders/{uid}?expected_revision=N`. While a replacement runs the last published results may remain visible. Show partial or stopped health alongside counts.
- `GET /smart-folders/{uid}/items?limit=50&unread_only=false` returns `groups`, optional similarity `clusters`, `page_token`, `next_cursor`, `health` and counts. Continue with `cursor` and the same filter. For more copies use `GET /smart-folders/{uid}/groups/{group_uid}/copies?version=…&cursor=…` with the group's version and continuation. Encode opaque values. A read or publication may expire a page. Restart at the first page with fresh cursors.
- Exact grouping counts each normalized URL once while any matching copy remains unread. Inspect each original URL, `reasons`, `source_read`, `shared_read`, optional `local_read` and `reviewed`. In `separate` mode count entries. In `similar` mode `unread` counts clusters and `unread_articles` counts unread exact groups. A cluster never acts as a single read or review target.

### Confirm a reading decision

For a group, send `POST /read-selections` with the observed group version.

```json
{
  "origin": "folder",
  "folder_uid": "015c41e3-2b57-460b-9ec2-45956df60a56",
  "revision": 1,
  "action": "read",
  "selection": "group",
  "group_uid": "6b891a7c-881a-493e-8c84-a77f591ff835",
  "group_version": "observed-version"
}
```

Other folder selections are `page` with `page_token`, `filtered` with `unread_only`, `folder`, or `entry` with explicit occurrence `ids`. Only `entry` accepts `review`, `unreview` or `read_and_review`. Other selections accept `read` and `unread`. For `source`, `saved_view`, `run` or `collections`, send `origin`, `action` and up to 5,000 explicit UIDs in `ids`. Collections uses article UIDs.

The ten-minute deadline applies to new confirmations. Once an origin commits a read, recovery may finish the verified counterpart later. A review-only edit does not cancel a committed read. A newer read decision, invalid link or changed preference can prevent the mirror.

Present the returned `group_count` where available, `entry_count`, `article_count`, `skipped_count` and `feeds`. Before `expires_at`, submit the confirmed `selection_id` to `POST /read-actions`. Include `folder_uid` for a folder decision. Use a fresh operation UUID for a new decision and the same command to retry a lost acknowledgement.

```json
{
  "folder_uid": "015c41e3-2b57-460b-9ec2-45956df60a56",
  "selection_id": "2cdb386d-57bc-4752-96d5-a80ec3f8f36c",
  "operation_id": "de69befb-4ff3-4aee-b35d-3276d10be5e9",
  "action": "read"
}
```

The response lists `changed`, `unchanged`, `pending`, `skipped` and `failed` UIDs. Reconcile each outcome. A read of copies A and B updates the same verified Collections article once and leaves out-of-scope C alone. An explicit Collections action can reach all three. A shared read leaves independent folder badges alone. An independent read also clears its source, while marking unread there changes only the independent queue. No read alone certifies review.

`GET /reading-sync` returns `mode`, `version` and `reader_ready`. Change subsequent decisions with `PUT /reading-sync` and, for example, `{"mode":"watchlists_only","version":0}`. This isolates Collections in both directions. Returning to the default `unified` leaves past differences in place until another explicit decision.

### Processing and recovery

The following paths are relative to `/api/v1/watchlists/smart-folders`.

| Control | Request and effect |
| --- | --- |
| Pause or resume | `PATCH /{uid}?expected_revision=N` with only `{"pause":"filing"}`, `{"pause":"processing"}` or `{"pause":"none"}`. Filing pause keeps membership updating. Processing pause preserves existing results and stops new evaluations. Resume treats missed matches as history. |
| Manage work | `POST /{uid}/rebuild` scans retained entries. `POST /operations/{operation_uid}/cancel` or `/retry` returns a job status. Follow the returned operation UID. No retry, resume or rebuild authorizes historical filing. |
| Correct a result | `PUT /{uid}/exceptions/{target_uid}?expected_revision=N` with `{"kind":"exclude_entry"}`, `include_entry`, `exclude_source` or an explicit `{"kind":null}` to remove. Use the occurrence UID or the source UID as appropriate. Excluded sources override article inclusions. Scope, history and retention still apply. |
| Inspect exceptions | `GET /{uid}/exceptions?limit=50` returns `revision`, `scope_version`, `items` and `next_cursor`. Pass `cursor` alone for continuation. A dormant choice may have no title or source name. Keep its UID for removal. |
| File history once | With `file_on_match` enabled, wait for complete current publication. `POST /{uid}/filing/preview?expected_revision=N` starts a saved-only preview. After completion and explicit confirmation send `POST /{uid}/filing` with `{"preview_uid":"<preview.snapshot_uid>","include_protected":false}`. Including protected unread targets requires separate permission. Partial or stale previews cannot authorize filing. |
| Inspect and undo | `GET /{uid}/filing` lists batches. `GET /{uid}/filing/{batch_uid}?offset=0` returns affected entries. `skipped_count` counts targets with recorded skips, including later outcomes during undo. The per-page `eligible`, `pending` and `skipped` fields describe current outcomes. For example, a successful filing can have zero recorded skips until `POST /{uid}/filing/{batch_uid}/undo` preserves a newer manual decision and records a skip. Undo also respects other filing contributions. Automatic filing and undo leave folder reads and reviews intact. |
| Delete | Offer undo first. `DELETE /{uid}?expected_revision=N` also takes `expected_latest_batch_uid` when history exists. Deletion keeps originals and prior decisions. The folder's batches can no longer be undone. |

For semantic rules such as `{"type":"semantic","topic":"Moon surveys","threshold":0.8}`, or similar grouping with a separate `similarity_threshold`, prefer an installed local model. Check the `local` flag in `GET /providers`, even when a provider is named “local”. Show the model, endpoint, scope, history and selected fields before requesting remote permission. Send `POST /grants` with `provider_id`, the exact `draft`, `fields` drawn from `title`, `summary`, `content`, `approved:true`, `purpose` and `allow_future`. Include `expected_revision` for an existing draft UID. Attach the returned UID as `?grant_uid=…` to the matching request. A one-use `preview` grant requires `allow_future:false` and expires within 15 minutes. The reader requests a separate `ongoing` grant for a save with future processing. `DELETE /grants/{uid}` revokes permission. There is no provider fallback.

Treat a missing or foreign object as unavailable (404), invalid rules or incompatible inputs as validation errors (422) and stale state as a conflict (409). Refresh stale selections, previews and revisions before asking for a decision again. See the [Smart Folders runbook](../Runbooks/watchlists_smart_folders.md) for browser verification, release and recovery.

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
