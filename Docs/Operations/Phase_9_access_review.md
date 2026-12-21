# Phase 9 storage isolation review

TASK-16940 continues the [Phase 8 review](Phase_8_access_review.md). The [register](phase9_table_review.csv) covers every open name from [Phase 8](phase8_table_review.csv). Of the 97 names, 42 have a decision for the path reviewed and 55 need more tracing.

| Decision | Names | Meaning |
| --- | ---: | --- |
| Changed | 14 | A control or its error handling changed. Multiple names can share a fix. |
| Scoped | 25 | The inspected path binds an account, checks an owned parent or both. |
| Internal | 3 | A migration, internal limiter or audit writer has a different trust boundary. |
| Follow-up | 55 | Writer inspected. Authority across callers, related records or workers remains unverified. |

The seven priority entries received direct review. For each name, the register identifies current writer functions under `tldw_Server_API/app/`. There are 130 references to 124 distinct functions. The owner input and local check columns summarize selected arguments, attributes and helper calls found by inspecting Python syntax. They omit indirect calls, closures and some SQL conditions. A blank column does not establish missing authorization. The decisions cover the named paths, not every operation on every store with a similar table name.

## Changes and intentional access

- **Federation.** [Claim mapping](../../tldw_Server_API/app/core/AuthNZ/federation/claim_mapping.py) accepts only boolean true for `email_verified` and compares the mapped address to the provider's standard email after trimming and lowercasing. [Login](../../tldw_Server_API/app/api/v1/endpoints/auth.py) and [provisioning](../../tldw_Server_API/app/core/AuthNZ/federation/provisioning_service.py) require this for first-time email linking and automatic registration. Existing active provider and subject links still work without email. Inactive or dangling links cannot fall through to email matching. The admin dry run can return `deny_unverified_email`. [SQLite and PostgreSQL conflict handling](../../tldw_Server_API/app/core/AuthNZ/repos/federated_identity_repo.py) prevents login from transferring a subject or reviving an inactive link.
- **Managed grants.** A provider now checks the insert or membership writer outcome before recording a newly managed role, organization or team. A simulated competing writer reproduced the prior false attribution. The grant ledger remains separate from the membership transaction. Manual removal and regrant between those writes, and overlapping providers, need additional concurrency coverage. Provider configuration remains privileged and determines the mapped targets.
- **Administration.** [Role and permission](../../tldw_Server_API/app/api/v1/endpoints/admin/admin_rbac.py) and [rate-limit](../../tldw_Server_API/app/api/v1/endpoints/admin/admin_rate_limits.py) writes already checked user scope and hierarchy. Some handlers converted denials to 500. They now preserve 403. The admin router restricts entry, platform admins retain global access and scoped reads retain existing membership rules. Role administration, registration, account synchronization, migrations and federation have distinct writers. No new last-platform-admin policy or rate ceiling was introduced.
- **Prompt Studio.** [Live project access](../../tldw_Server_API/app/api/v1/API_Deps/prompt_studio_deps.py) remains owner or admin. The [deprecated local permission manager](../../tldw_Server_API/app/core/Prompt_Management/prompt_studio/auth_permissions.py) has separate identities. It now uses the actual project owner column, checks active managers before grants and revocations, and honors explicit project access rather than global editor defaults. No live grant caller was found. Keep it disconnected pending an identity migration.
- **Saved state.** [VN Play](../../tldw_Server_API/app/core/DB_Management/VNPlay_DB.py) binds events, checkpoints and branches to a live owned session. Optional parent events must match. Slot writes require the checkpoint to belong to the same session and user. [Restore and retry](../../tldw_Server_API/app/core/VN_Play/service.py) supply both identifiers. Trusted list helpers still accept optional filters. Interactive paths supply the owner. Direct repository callers of single checkpoint, event and branch lookups now need both identifiers.
- **Other shared stores.** [Meetings](../../tldw_Server_API/app/core/DB_Management/Meetings_DB.py) validates the session and user inside artifact, event and integration dispatch transactions. [Watchlists](../../tldw_Server_API/app/core/DB_Management/Watchlists_DB.py) resolves parent groups through the current user's store on creation and reparenting. Null parents are still allowed. The tests demonstrate repository-level mismatches in shared databases. They do not establish public exposure on a deployment with separate files.
- **Intentional exceptions.** Storage quota migrations copy the source user ID and preserve existing overrides. Evaluation tiers use an internal user-specific store. Share audit events deliberately distinguish the actor from the resource owner.

## Remaining work

Filter the register by `Follow-up` for the specific writer, uncertainty and next check. Prioritize invite redemption and password history, four sync entries covering device and owner authorization, then background jobs for imports, research, notifications and delivery. The other entries include different kinds of related data such as note links, script versions, chat handoffs, profiles and meeting templates. The count of 55 is a review queue. It does not measure confirmed failures.

## Deployment checks

1. In each identity provider's application settings, confirm a stable non-reassignable subject, the standard email and a boolean verification claim. Run the identity provider dry run in staging with a verified account and again without verification. Expect the second case to deny a new email association. Keep linking and automatic registration disabled where the provider cannot attest to the address.
2. Compare historical identity links and managed grants with the provider directory and administrator records before enabling reconciliation that revokes grants. Check custom subject mappings and issuer changes. Keep a recovery administrator available when modifying platform roles.
3. On a restricted database copy, compare VN parent session, event and checkpoint owners, meeting child and session owners, and watchlist child and parent owners. Investigate mismatches before repair. No production data was read or rewritten and no provider keys were changed.

## Architecture

Existing [ADR-017](../ADR/017-scoped-org-team-rbac-core-semantics.md), [ADR-018](../ADR/018-resource-governance-endpoint-policy-and-route-map.md), [ADR-055](../ADR/055-prompt-studio-db-single-implementation.md) and [ADR-085](../ADR/085-authnz-membership-writer-transaction-and-version-ownership.md) govern scope, endpoint policy, Prompt Studio storage and membership writers. These changes enforce existing boundaries without introducing a new storage or authority model. No new ADR is required.

## Verification

The selected pytest runs cover 441 distinct passing cases across Phase 9, counting repeated tests once. Coverage comprises 79 federation cases, 89 administration and Prompt Studio cases, 164 VN Play cases, 13 meeting cases, 8 watchlist cases, 87 related storage and policy cases and one register check. The federation cases include the complete AuthNZ_Federation directory. SQLite and PostgreSQL fixtures exercised subject ownership conflicts. The competing grant writer test simulates the lost insert. It does not establish atomicity across separate transactions.

The initial denial tests caught 500 responses. The first expanded run also passed a database argument to three read handlers that do not take one. The corrected read and write cases passed. The email collision fixture now supplies verified mail so it still reaches collision handling. These were targeted runs across the phase, including focused reruns after changes. The full repository suite and a deployed provider login were outside this verification.

Python compilation and the register check passed. Ruff and Bandit were compared with the Phase 8 commit on touched Python files. No new diagnostics were identified. The Bandit comparison excludes B101 assertions. The pre-existing findings and warnings were not cleared by this phase.
