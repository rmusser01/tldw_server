# Guardian Controls & Self-Monitoring

Design document for content moderation, parental controls, and self-monitoring features.

## Overview

Two interconnected features sharing a common database layer (`GuardianDB`):

1. **Guardian Controls** (Use Case A) — A guardian user configures content blocking/notification rules on a dependent's account
2. **Self-Monitoring** (Use Case B) — A user configures awareness notifications on their own account

Both features layer on top of the existing `ModerationService` and `TopicMonitoringService` without modifying them.

---

## Architecture

### Database: `Guardian_DB.py`

Single SQLite database per user with 7 tables:

| Table | Purpose |
|-------|---------|
| `guardian_relationships` | Guardian-dependent account links with lifecycle states |
| `supervised_policies` | Guardian-imposed content rules (block/redact/warn/notify) |
| `supervision_audit_log` | Audit trail of guardian actions |
| `governance_policies` | Named policy groups that bundle multiple rules with scheduling |
| `self_monitoring_rules` | User-defined awareness rules with escalation and cooldown |
| `self_monitoring_alerts` | Recorded alert instances with dedup tracking |
| `escalation_state` | Per-rule session/window escalation counters |

Pattern: RLock + WAL mode + FK ON (same as `Personalization_DB.py`).

### Service Layer

```
GuardianDB (storage)
    |
    +-- SupervisedPolicyEngine (supervised_policy.py)
    |       - Compiles per dependent (60s cache for local rules, fresh owner reads for indexed links)
    |       - check_text() evaluates all active policies
    |       - build_moderation_policy_overlay() for pipeline integration
    |
    +-- SelfMonitoringService (self_monitoring_service.py)
            - Compiles user rules with include/exclude patterns (30s cache TTL)
            - check_text() with phase filtering, min_context_length, dedup, escalation
            - Cooldown protection against impulsive rule disabling
            - Crisis resource integration (988 Lifeline, Crisis Text Line, SAMHSA, IASP)
```

### Governance Policy Features

Governance policies are named groups that bundle supervised policies and self-monitoring rules with schedule, scope, and transparency settings.

- **Schedule Filtering** — Each governance policy may define `schedule_start` and `schedule_end` (HH:MM), `schedule_days` (comma-separated: `mon,tue,wed,thu,fri,sat,sun`), and `schedule_timezone` (IANA identifier, default UTC). Overnight ranges are supported (e.g., 22:00–06:00 spans midnight). On parse errors the schedule fails open (policy remains active).
- **Chat-Type Scoping** — The `scope_chat_types` field accepts `"all"` (default) or a comma-separated list of chat types (e.g., `"regular,character,rag"`). Policies only evaluate when the current `chat_type` matches the scope.
- **Transparent Mode** — The `transparent` flag controls whether block messages reveal the policy. When true, blocked responses include the governance policy name and category, e.g., `[School Policy] Category: entertainment — ...`.
- **Implementation** — `governance_utils.py` provides two pure functions: `is_schedule_active()` and `chat_type_matches()`. These have no database dependencies and are used by both `SupervisedPolicyEngine` and `SelfMonitoringService` to filter policies at evaluation time.

### API Layer

| Prefix | Module | Routes |
|--------|--------|--------|
| `/api/v1/guardian` | `guardian_controls.py` | Relationships CRUD, policies CRUD, audit log |
| `/api/v1/self-monitoring` | `self_monitoring.py` | Rules CRUD, alerts, governance policies, crisis resources |

---

## Use Case A: Guardian Controls

### Relationship Lifecycle

```
pending  -->  active  -->  suspended  -->  active  -->  dissolved
  |                            ^                          ^
  +--- (accept by dependent)   |                          |
                               +-- (suspend/reactivate) --+
                               +-- (dissolve) ------------+
```

- Guardian creates a link (`pending`), dependent accepts (`active`)
- Either party can dissolve; guardian can suspend/reactivate
- Supervised policies only enforce when relationship is `active`

### Relationship discovery and upgrades

The guardian's `Guardian.db` holds consent, status, supervised policies, wizard plans and audit history. A private `guardian_relationship_index.db` under `USER_DB_BASE_DIR` maps the dependent and relationship IDs to the guardian ID. The API verifies both participants against that guardian's record. An active relationship with `dependent_visible=false` omits monitoring details, counts and categories from dependent status. Indexed policy evaluation reads current owner state and governance settings so suspension and dissolution take effect on the next check. Self-monitoring and partner approval continue to use their own rules.

New relationships register automatically. For older installations, run the following from the repository root with the server environment active, substituting the existing guardian account IDs. This command is safe to repeat and opens only the named source stores.

```bash
python -m tldw_Server_API.app.core.DB_Management.guardian_relationship_index 11 33
```

Alternatively, a guardian listing their relationships repairs that account's missing entries. Until either step occurs, a legacy link stored only with the guardian cannot appear in the dependent's list. Keep the index private when backing up or restoring the user database directory. Rebuild missing entries after restoring individual accounts. See [ADR-338](../ADR/338-guardian-relationship-discovery.md).

### Policy Configuration

Each supervised policy specifies:
- **patterns** — literal strings or regex (compiled per `pattern_type`)
- **action** — `block` | `redact` | `warn` | `notify` (priority ordering)
- **phase** — `input` | `output` | `both`
- **category** — grouping label (e.g., `explicit_content`, `weapons`)
- **severity** — `info` | `warning` | `critical`
- **notify_context** — `topic_only` | `snippet` | `full_message` (privacy control)
- **governance_policy_id** — optional link to a `GovernancePolicy` that controls schedule, chat-type scope, and transparent mode for this supervised policy

### Pipeline Integration

`SupervisedPolicyEngine.build_moderation_policy_overlay()` merges supervised rules into a base `ModerationPolicy` object that is compatible with the existing moderation pipeline. Guardian and self-monitoring checks are wired into chat input moderation (`moderate_input_messages` and the chat endpoint integration); expanding this coverage to additional entry points is tracked as follow-up work.

After the overlay is built in `moderate_input_messages()`, the engine performs a direct `check_text()` evaluation and calls `dispatch_guardian_notification()` (in `supervised_policy.py`) when `notify_guardian=True` on the matched policy. This routes alerts through `NotificationService.notify_or_batch()` using the same JSONL sink and optional webhook/email pipeline as topic monitoring alerts.

The `chat_type` parameter (e.g., `"regular"`, `"character"`, `"rag"`) is now passed through the chat pipeline to both the supervised policy overlay and self-monitoring evaluation, enabling governance policy chat-type scoping at both layers.

---

## Use Case B: Self-Monitoring

### Rule Configuration

Self-monitoring rules add awareness features beyond blocking:

- **except_patterns** — false-positive exclusions (e.g., pattern `suicide` with except `prevention`)
- **notification_frequency** — `every_message` | `once_per_conversation` | `once_per_day` | `once_per_session`
- **display_mode** — `inline_banner` | `sidebar_note` | `post_session_summary` | `silent_log`
- **escalation** — session-level and rolling-window thresholds with action escalation
- **cooldown_minutes** — prevents impulsive disabling (must wait N minutes before deactivation)
- **bypass_protection** — controls how a rule can be deactivated, with four modes:
  - `none` — disable immediately with no restrictions
  - `cooldown` — wait `cooldown_minutes` after requesting deactivation, then call `POST /rules/{id}/deactivate` again to disable the rule
  - `confirmation` — the owner submits the one-time token to `POST /rules/{id}/confirm-deactivation`
  - `partner_approval` — a different user designated by `bypass_partner_user_id` submits the one-time token to `POST /rules/{id}/approve-deactivation`
- **crisis_resources_enabled** — shows crisis helpline information when triggered

Request a token with `POST /rules/{id}/deactivate`. Submit the latest `confirmation_token` as the JSON field `token`. Each request replaces the previous token. Approving once disables the rule and consumes the token in the owner's database. For older partner tokens without an owner hint, include `owner_user_id` in the approval body.

While protection is active, owners can edit metadata such as the name or context note. To disable or delete a rule, change its matching or actions, or modify protection settings, complete the configured consent step or wait for the requested cooldown to expire. The server checks the saved rule before applying any part of a combined edit. A blocked edit or deletion returns HTTP 400. If another write changes the rule during the operation, reload it after HTTP 409 before retrying.

### Dedup Logic

Each notification frequency applies to one user's rule.

- `every_message` records each eligible match.
- `once_per_conversation` records the first eligible match in each identified conversation.
- `once_per_session` records the first eligible match in each identified session.
- `once_per_day` records the first eligible match in a rolling 24-hour window.

A repeated match within that interval produces no additional alert or notification. A block or redaction still applies on every eligible message. A notify-only repeat passes through. Redaction replaces only the original text matched by rules whose effective action is `redact`. A block takes precedence.

### Escalation System

Only a newly recorded alert advances the counters. Guardian decides the action and records the alert in one transaction. Repeated matches evaluate the current action using the existing counts.

1. The session threshold applies when the count reaches the configured number. A change to a new identified session starts its count at one on the first recorded alert.
2. The rolling-window threshold uses that user's stored alerts for the rule in the configured number of days, including the current admitted alert. If both thresholds apply, the window action takes precedence.

### Crisis Resources

Built-in resources (not external API calls):
- 988 Suicide & Crisis Lifeline
- Crisis Text Line (text HOME to 741741)
- SAMHSA National Helpline
- International Association for Suicide Prevention

Displayed with disclaimer: *"tldw is not a mental health service..."*

---

## Scenarios

### B1: Fitness Awareness
- Pattern: `workout|exercise|diet|fitness|calories`
- Action: `notify`, display: `inline_banner`
- Frequency: `once_per_conversation`
- Optional future integration: webhook push to a fitness tracking app

### B2: Crisis/Mental Health
- Pattern: `\b(suicid|self.harm|kill myself)\b` (regex)
- Except: `prevention|hotline|awareness|research`
- Action: `notify` (with escalation to `block`), severity: `critical`
- Crisis resources: enabled
- Escalation: 3 in session -> block, 5 in 7 days -> block
- Cooldown: 1440 minutes (24h), bypass protection on

### B3: Professional Boundaries
- Pattern: client names, case numbers (user-configured regex)
- Action: `notify`, display: `inline_banner`
- Frequency: `every_message`
- For low-interruption logging, use `display_mode = silent_log` to avoid inline UI while still recording alerts

---

## Schema: Pydantic Models

Key models in `guardian_schemas.py`:

- `GuardianRelationshipCreate/Response/List`
- `SupervisedPolicyCreate/Update/Response/List`
- `GovernancePolicyCreate/Response/List`
- `SelfMonitoringRuleCreate/Update/Response/List`
- `SelfMonitoringAlertResponse/List`
- `MarkAlertsReadRequest`
- `DeactivationConfirmRequest` — token-based confirmation for `confirmation` bypass mode
- `DeactivationApproveRequest` — token-based partner approval for `partner_approval` bypass mode
- `CrisisResource/CrisisResourceList`
- `DetailResponse`

---

## Testing

Coverage is concentrated in four dedicated test modules:

| File | Focus |
|------|-------|
| `test_guardian_db.py` | All CRUD for 7 tables, validation, cascade deletion |
| `test_supervised_policy.py` | Pattern matching, actions, phases, cache, overlay building |
| `test_self_monitoring.py` | Matching, dedup, escalation, cooldown, crisis resources |
| `test_chat_integration.py` | `moderate_input_messages` integration with supervised and self-monitoring services |

Core Guardian DB/service tests use real SQLite databases (tmp_path fixtures). The chat integration module also uses targeted fakes/mocks for moderation dependencies.

To check the current collected test count for these modules:

```bash
python3 -m pytest --collect-only -q \
  tldw_Server_API/tests/Guardian/test_chat_integration.py \
  tldw_Server_API/tests/Guardian/test_guardian_db.py \
  tldw_Server_API/tests/Guardian/test_supervised_policy.py \
  tldw_Server_API/tests/Guardian/test_self_monitoring.py
```

---

## Files

| File | Role |
|------|------|
| `tldw_Server_API/app/core/DB_Management/Guardian_DB.py` | Database layer |
| `tldw_Server_API/app/core/Moderation/supervised_policy.py` | Supervised policy engine |
| `tldw_Server_API/app/core/Moderation/governance_utils.py` | Schedule/chat-type utility functions |
| `tldw_Server_API/app/core/Monitoring/self_monitoring_service.py` | Self-monitoring service |
| `tldw_Server_API/app/api/v1/schemas/guardian_schemas.py` | Pydantic schemas |
| `tldw_Server_API/app/api/v1/endpoints/guardian_controls.py` | Guardian REST API |
| `tldw_Server_API/app/api/v1/endpoints/self_monitoring.py` | Self-monitoring REST API |
| `tldw_Server_API/app/api/v1/API_Deps/guardian_deps.py` | FastAPI DI |
| `tldw_Server_API/tests/Guardian/test_guardian_db.py` | DB tests |
| `tldw_Server_API/tests/Guardian/test_supervised_policy.py` | Policy engine tests |
| `tldw_Server_API/tests/Guardian/test_self_monitoring.py` | Service tests |
| `tldw_Server_API/tests/Guardian/test_chat_integration.py` | Chat moderation integration tests |
| `tldw_Server_API/tests/Guardian/test_governance_utils.py` | Governance utils tests |

---

## Future Work (P1/P2)

- **P1**: Expand guardian/self-monitoring enforcement to additional non-chat entry points
- **P1**: In-app notification UI
- **P2**: Age-based rule relaxation schedules
- **P2**: External crisis API integration (988 API when available)
- **P2**: Adaptive frequency (reduce alerts for topics user consistently acknowledges)
- **P2**: Multi-guardian support (divorced parents, institutional settings)
- **P2**: Coercion detection (flag if self-monitoring rules are being set by someone else)
