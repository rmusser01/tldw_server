# Phase 12 launch checklist

TASK-17971 revisits the original 20 controls. The evidence covers this checkout, local fixtures and registry results. No production data, accounts, keys or provider settings were changed. The legal items depend on audience, jurisdiction and business model. Treat them as questions for the operator and counsel.

## What the repository establishes

Paths starting with `app/` and `tests/` are relative to `tldw_Server_API/`.

| # | Control | Evidence and limits |
| --- | --- | --- |
| 1 | Provider spending | [Usage quotas](Usage_Quotas.md) limit selected operations. No provider dashboard settings are visible here. No active SMS sender was identified. |
| 2 | Signup, login and verification | `app/api/v1/endpoints/auth.py` applies `check_auth_rate_limit` to registration and login. Resend checks IP, global and hashed recipient budgets before sending. See `Config_Files/resource_governor_policies.yaml` and `tests/AuthNZ_Unit/test_resend_throttling.py`. |
| 3 | Daily AI calls | [Production Compose](../../Dockerfiles/docker-compose.production.yml) enables quotas by default. Only admin-assigned user, team or organization limits apply. Unassigned users remain unlimited. Verified user-funded calls, embeddings, audio, images and unattributed jobs fall outside this counter. |
| 4 | Credentials | WebUI production build guards in `apps/tldw-frontend/scripts/validate-networking-config.mjs`, Docker exclusions and startup masking remain in place. Pattern matching has limited coverage and cannot establish whether an old key is still live. |
| 5 | Endpoint authorization | [Phase 3](Phase_3_access_review.md) records exceptions. The route baseline lists 129 dependency exceptions. One additional uncommitted media stream handler checks a signed capability inline. See verification below. Dependency checks alone do not establish ownership or input validation. |
| 6 | Data isolation | [Phase 11](Phase_11_access_review.md) closed the previous inventory. The RLS ratchet passed against its baseline of 278 tables without policies and seven exemptions. It also reported 28 dynamic CREATE statements it cannot check. Some stores rely on owner-scoped repositories or separate databases. |
| 7 | Uploads and shares | `app/core/Storage/filesystem_storage.py` provides no public URLs. The local media changes use five-minute signed streams. Explicit chatbook and workspace shares can remain valid indefinitely. See `app/api/v1/schemas/sharing_schemas.py` and `app/api/v1/endpoints/sharing.py`. |
| 8 | Logging | Startup key masking, query and path redaction and [frontend error scrubbing](../../apps/tldw-frontend/lib/sentry-scrub.ts) have regression tests. External collectors and retained archives are separate. |
| 9 | Payment signatures | `app/core/Billing/runtime_flags.py` disables the commercial runtime. `tests/Billing/test_billing_public_api_removed.py` verifies public billing routes are absent. A hosted receiver needs its own signature verification. |
| 10 | Expired access | `app/core/AuthNZ/repos/billing_repo.py` now checks end dates on individual, transactional and batch reads. `app/core/Billing/enforcement.py` refreshes limits on every check. Usage totals retain their cache. |
| 11 | Age and consent | `app/api/v1/schemas/auth_schemas.py` accepts registration information without an age check. No verified parental consent flow was established. |
| 12 | Remote fonts | Removed 11 Google Fonts imports from eight built-in Reveal.js themes. Installed or fallback fonts may change line breaks. `tests/Slides/test_slides_export.py` checks real CSS and an exported ZIP. Custom themes and older exports are separate. |
| 13 | Session recording | No active replay SDK was identified in the web and admin dependency review. Error reporting is present. Deployed tags, integrations and consent settings remain unknown. |
| 14 | Commercial email | `app/core/AuthNZ/email_service.py` handles account messages. No marketing campaign sender was identified in this path. |
| 15 | Automatic renewal | [Billing settings](../../apps/packages/ui/src/components/Option/Settings/TldwBillingSettings.tsx) show price and cycle before handoff. The actual hosted purchase and cancellation screens are outside the OSS runtime. |
| 16 | Copyright | Media ingestion accepts uploads. No dedicated public complaint page was identified. Agent designation cannot be verified from code. |
| 17 | Backups | `app/services/admin_backup_scheduler.py` and `admin_backup_jobs_worker.py` are opt-in. Local tests restored AuthNZ into a separate restricted PostgreSQL database. This covers one dataset. |
| 18 | Dashboard MFA | Application MFA cannot establish provider or administrator account MFA. |
| 19 | Dependencies | Both tracked Bun lockfiles returned empty advisory results. Python 3.12 runtime resolutions for macOS (264 packages) and Linux x86-64 (285) had the same ten distinct advisory IDs. No fixed versions were listed. See below. |
| 20 | Production hygiene | The direct Uvicorn launcher in `app/main.py` now disables reload in production using `app/core/testing.py`. Startup guards and production preflight have test coverage. Live account and data inventories were untouched. |

### Billing behavior for hosted installations

An expired or malformed deadline drops effective limits to free defaults even if status is stale. A trial requires a trial end. An active provider-linked subscription, a canceling subscription or a scheduled cancellation requires a period end. Active local grants with no provider subscription and no pending cancellation can remain undated. Naive database timestamps are interpreted as UTC. A hosted checkout may need to wait for a subscription update before paid limits apply. Admin views can still show the original plan and stored overrides for reconciliation. Check the effective limits when verifying access.

### Dependency findings

| Resolved package | Distinct IDs reported by pip-audit |
| --- | --- |
| chromadb 1.5.9 | PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815 |
| ecdsa 0.19.2 | PYSEC-2026-1325 |
| orjson 3.13.0 | PYSEC-2026-4403, PYSEC-2026-4404, PYSEC-2026-4405, PYSEC-2026-4406 |
| python-jose 3.5.0 | PYSEC-2026-4298 |

These are fresh default resolutions from `pyproject.toml`. Installed images, optional extras and OS packages can differ. Two duplicate IDs per resolution were counted once each.

### Phase 13 deployment review of the ten advisories

TASK-17972 used the Python 3.12 Linux x86-64 profiles in [Dockerfile.prod](../../Dockerfiles/Dockerfile.prod) with `TTS_kitten_tts` (297 dependencies) and [Dockerfile.worker](../../Dockerfiles/Dockerfile.worker) with `multiplayer` (286). The worker is a separate build. Both resolutions contained all ten IDs above. Neither audit listed fixed releases. The [reference Compose file](../../Dockerfiles/docker-compose.production.yml) takes an external `TLDW_APP_IMAGE`. A fresh resolution cannot establish the contents of a running image.

| PYSEC-2026 advisory | Applicability to these profiles |
| --- | --- |
| [311](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) and [3814](https://github.com/advisories/GHSA-36p7-vc44-83pf) | The affected Chroma HTTP collection creation and update handlers are absent from this topology. The app uses local SDK calls. Reassess any separately exposed Chroma service or client-supplied embedding configuration. |
| [3813](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr) and [3815](https://github.com/advisories/GHSA-xph7-9rjv-w5fr) | Neither a shared Chroma HTTP authorization service nor its SimpleRBAC provider is configured here. Application ownership checks and filesystem separation still matter. |
| [4404](https://github.com/advisories/GHSA-gxwc-9pfr-x84p) and [4406](https://github.com/advisories/GHSA-x24x-6cph-g679) | Chroma depends on `orjson`. Its HTTP serializers can handle arrays. No application use of those serializers or FastAPI's optional ORJSONResponse was identified on the reviewed local paths. |
| [4403](https://github.com/advisories/GHSA-8w9h-qcf8-jg86) and [4405](https://github.com/advisories/GHSA-xx49-6mph-j9xm) | No application path was found decoding untrusted JSON keys or passing released memory views to `orjson.loads`. A local write, reopen and read observed zero calls to either orjson entry point. This sample cannot cover plugins or all request paths. |
| [1325](https://github.com/advisories/GHSA-wj6h-64fc-37mp) | `python-jose` installs `ecdsa`. With the resolved JOSE stack, EC operations selected the [cryptography backend](https://pypi.org/project/python-jose/3.5.0/). No direct use of the affected fallback was found. |
| [4298](https://github.com/advisories/GHSA-3qf3-8w2g-rqmx) | Local token verifiers already constrain algorithms. OIDC allowed provider or discovery policy to override the selected key's restrictions. The verifier now intersects those policies and passes only the validated algorithm to JOSE. No successful token bypass was demonstrated. |

**Behavior changes.** [Embedded Chroma settings](../../tldw_Server_API/app/core/Embeddings/chroma_settings.py) reject HTTP and unknown backends before any of the six built-in persistent client factories open. Both local Rust and Segment drivers remain supported. Previously, `CHROMA_API_IMPL` could redirect a directory-scoped client. [OIDC](../../tldw_Server_API/app/core/AuthNZ/federation/oidc_service.py) requires a recognized asymmetric key type and rejects conflicting algorithm declarations. Providers relying on symmetric keys in a public JWKS need reconfiguration. The mitigations leave all ten package alerts open.

**Verify on each deployed app and worker.** Run the following inside each trusted container using its normal Python environment. It prints package versions, the selected EC backend and whether the resolved Chroma settings select a local implementation. It opens no database or network client.

```python
from importlib.metadata import version
from chromadb.config import Settings
from jose.backends import ECKey

for package in ("chromadb", "orjson", "python-jose", "ecdsa", "cryptography"):
    print(package, version(package))
print("EC backend", ECKey.__module__)
print("Embedded Chroma", Settings().chroma_api_impl in {
    "chromadb.api.rust.RustBindingsAPI", "chromadb.api.segment.SegmentAPI",
})
```

Expect `jose.backends.cryptography_backend` and `Embedded Chroma True`. Investigate missing packages, unexpected versions or a different backend before relying on this assessment. Confirm no standalone Chroma API is reachable, review plugins for direct orjson use and exercise a normal sign-in for each enabled identity provider. Record the image digest, rerun the audit against its SBOM and track vendor fixes.

## Steps I need to take myself

Record the date, environment, owner and result of each check. Use synthetic accounts and sandbox payment events. Keep secrets and personal data out of screenshots.

### Cost controls (1–3)

- [ ] Open each live AI, mail and SMS provider's billing dashboard. Set a hard cap where available and send threshold alerts to a monitored address. Confirm an alert arrives.
- [ ] Check the active governor policy and shared limiter backend on all replicas. Verify excess registration, login and verification requests are refused before email delivery.
- [ ] Follow [Usage quotas](Usage_Quotas.md) to assign `limits.llm_calls_per_day` only where intended. Confirm quota enforcement is enabled, all workers share AuthNZ, an assigned account stops at the limit and an unassigned account has no daily ceiling. Budget separately for excluded workloads.

### Credentials and logs (4, 8)

- [x] Confirm revocation for the two historical provider keys. The owner confirmed on 2026-12-25 that both are revoked. This is the owner's statement. Neither key was tested.
- [ ] Review historical provider keys and public build settings, especially [WebUI builds](../../apps/tldw-frontend/scripts/validate-networking-config.mjs), [Docker build inputs](../../Dockerfiles/Dockerfile.webui) and CI artifacts. Replace any exposed key in the server secret store, redeploy, verify service health and revoke the old key. Retire cached builds and inspect provider usage.
- [ ] Send harmless markers through login, verification, media and sharing flows. Check API, worker, proxy, CDN, error reporting and retained logs for those markers. Restrict or purge old copies under your retention policy. Follow [OWASP secret lifecycle guidance](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html).

### Isolation and delivery (5–7)

- [ ] Test two unrelated accounts and a revoked member on the deployed release. Confirm protected reads, writes, downloads, jobs and exports require the right account and reject invalid inputs.
- [ ] Check PostgreSQL policies using the actual app and worker roles, including ownership and RLS bypass privileges.
- [ ] Verify per-user volume permissions, disable anonymous bucket and CDN reads, and test expiry and revocation. Inventory older permanent links and revoke unintended ones.
- [ ] Follow the [Watchlist checks](Phase_11_access_review.md) for file permissions, webhook recipients and retained data. Use immediate delivery unless a digest flush is scheduled.

### Hosted billing only (9, 10, 15)

- [ ] In the payment dashboard, inventory every endpoint. Verify the original body against its endpoint secret before any state change, reject invalid signatures, and check duplicate events have no second effect. See [Stripe signature verification](https://docs.stripe.com/webhooks/signature).
- [ ] Reconcile subscription IDs, period ends, trial ends and cancellation flags before rollout. Test late events, renewal, failed payment, cancellation and expiry against actual feature access.
- [ ] Check the final button shows price, frequency, trial conversion and cancellation instructions. Verify explicit consent, receipts, reminders and cancellation with counsel where applicable. See the [California Attorney General guidance](https://oag.ca.gov/node/608083).

### Audience and browser privacy (11–13)

- [ ] Decide who can register and what information is collected before signup. If the service is child-directed or has actual knowledge of collection from children under 13, review [FTC COPPA guidance](https://www.ftc.gov/business-guidance/resources/complying-coppa-frequently-asked-questions) and implement any required notice and verifiable parental consent before collecting data.
- [ ] Check the deployed site, tag manager, custom slide assets and older exported decks in a clean browser. Inspect requests before consent, after refusal and after withdrawal. Confirm fonts stay local and typed content stays out of replay and analytics. Review applicable consent rules with counsel.

### Outreach and copyright (14, 16)

- [ ] If you send commercial mail, inspect a delivered sample for a valid postal address and working opt-out. Test the suppression list against the [FTC CAN-SPAM guide](https://www.ftc.gov/business-guidance/resources/can-spam-act-compliance-guide-business).
- [ ] If hosting user content, decide with counsel whether to seek [Section 512 protection](https://www.copyright.gov/512/index.html). Publish the complaint contact and process, check the [Copyright Office directory](https://www.copyright.gov/dmca-directory/), register or renew as appropriate, and test notice handling.

### Recovery and dashboard access (17–18)

- [ ] Schedule daily backups for every live store. If using built-in dataset schedules, enable `ADMIN_BACKUP_SCHEDULER_ENABLED` and `ADMIN_BACKUP_JOBS_WORKER_ENABLED` on the designated processes and check completed runs.
- [ ] Cover database, uploaded files, Redis and separately protected secrets. Alert on missing backups. Restore into an empty isolated environment and verify sign-in, permissions and sample content using the [deployment drill](../Deployment/Production_Reference_Deployment.md).
- [ ] In Stripe, hosting, database and provider dashboards verify every privileged user's MFA, recovery access and removal of former admins.

### Release gate (19–20)

- [ ] Audit the actual release image, extras and installed dependency versions. Follow the [Phase 13 image checks](#phase-13-deployment-review-of-the-ten-advisories) for the four packages, apply available fixes or remove unused components, document residual risk and rerun before release.
- [ ] Run the [production preflight](../../Helper_Scripts/Deployment/production_preflight.py) for the deployed configuration, check production flags on every process, disable debug and reload, and confirm errors reveal no stack traces.
- [ ] Inventory test accounts, records, credentials and fixtures. Back up first, confirm ownership and remove only confirmed test material.

## Review record

Credential review covered tracked application and frontend paths, selected local logs and added lines in Git text diffs across local refs. Two historical settings warrant operator review under item 4. Other reviewed candidates came from synthetic fixtures or ordinary text. This was a pattern scan. It cannot rule out unrecognized formats, binary content, external artifacts or secrets injected after build.

The combined backend selection collected 859 distinct tests. All passed across targeted runs. This includes login lockout, daily admission, verification throttling, access registers, log redaction, storage, sharing, slide exports, startup, billing, budget and restore checks. Thirteen initially skipped PostgreSQL cases passed with the official fixtures. The restore passed with PostgreSQL 18.3 client tools on PATH. Frontend tests passed in the WebUI (58) and admin UI (33). These selections do not cover the full monorepo.

The route-auth and RLS ratchets passed on an isolated export of the committed backend at `dbd01e40d97`. The shared working tree also passed the RLS ratchet. Its route-auth check flagged one pre-existing local addition in `app/api/v1/endpoints/media/file.py`, `GET /api/v1/media/{media_id:int}/stream`. It validates a signed stream token in the handler before opening the owner's database. The local media contract test in `tests/Media/test_media_ux_contracts_adr143.py` passed valid range delivery and denied the wrong media ID, invalid token and expired token. This endpoint and its test are outside the Phase 12 commits. Before shipping that separate work, make its authorization visible to the route checker or record a reviewed capability exception. No baseline was relaxed.

Compilation and diff checks passed. The touched Python files added no Bandit findings beyond test assertions and no new Ruff diagnostics compared with the Phase 11 revision. Five existing non-assertion Bandit results in test code and nine existing Ruff diagnostics remain in scope. Seven files differ from whole-file Ruff formatting. Unrelated formatting was preserved.

ADR assessment for TASK-17971 follows [ADR-019](../ADR/019-security-request-edge-middleware.md), [ADR-056](../ADR/056-resource-governor-safety-net.md), [ADR-064](../ADR/064-usage-quotas-per-user-limits.md) and [ADR-083](../ADR/083-llm-quotas-skip-calls-on-the-users-own-key.md). The changes implement existing production and entitlement boundaries. No new architecture decision is required.
