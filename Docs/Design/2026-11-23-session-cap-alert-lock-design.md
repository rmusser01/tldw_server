# Session cap, new-sign-in alert and account lock

**Status:** Approved by the owner 2026-11-23; revised the same day after an independent review against the code (see "Changes from review")
**Date:** 2026-11-23
**Task:** TASK-15632 (design); supersedes the options in TASK-15628
**ADR assessment:** an ADR is required. This creates durable security and persistence rules (a per-user session cap, a locked-account state enforced on every authentication path and on background work). It is written with PR 1 as the next free ADR number.

## Intent

Give a user a bounded number of signed-in sessions, tell them when a new one appears, and give them one decisive response to a suspected takeover: lock the account so that nothing works until they come back in through their email.

Why now: on 2026-11-23 a browser that would not keep the sign-in cookie created a new 30-day single-user session about every 1.7 seconds (TASK-15627 fixed the client; TASK-15628 recorded that the server has no bound). Nothing in AuthNZ limits how many sessions a user holds, nothing tells a user that someone else signed in, and the only response to a suspected takeover today is an administrator setting the account inactive.

## Decisions made by the owner

1. A user has at most **4** signed-in sessions at once.
2. When a new session is created, the user's other signed-in sessions are alerted.
3. The alert offers **lock**: all sessions are signed out and the user must come back in through an emailed link.
4. Where no email link can be sent (single-user mode, or no SMTP provider configured), the cap and the alert still apply, and the alert offers **sign out all other sessions** instead of lock. Lock exists only in multi-user mode with SMTP.
5. While an account is locked its **API keys stop working** until it is unlocked. They are suspended, not deleted.
6. While an account is locked its **scheduled and background work is paused** until it is unlocked.
7. After unlock, **API keys created in the 7 days before the lock stay suspended** until the user restores each one.

## Goals

- The sessions table cannot grow without bound for any user, in either auth mode, on SQLite and PostgreSQL.
- A user learns of a new sign-in from any browser they are already signed in on, and can see and end their sessions.
- A user can lock their own account from any signed-in browser session, and recover without an administrator when email works.
- One place decides whether an account is locked, and every way of authenticating or running work for the user goes through it.

## Non-goals

- Device fingerprinting, trusted devices, or "remember this browser". (The per-install id in section 1 only groups a browser's own sessions for eviction; it grants nothing.)
- Geolocation or risk scoring of sign-ins.
- Emailing the user on every new sign-in. The alert is in-app only.
- Changing the failed-login lockout (`lockout_tracker`), MFA, or password rules.
- Closing streams and WebSockets that are already open at the moment of a lock, and stopping jobs that are already executing (see Known limits).
- Making the cap configurable per user or per organisation.

## Anti-goals

- A lock that the owner cannot undo by themselves when email works.
- A lock whose email an intruder can redirect to themselves.
- A lock that leaves any credential working (a session, a refresh token, an API key, a token minted before the lock).
- A cap that can keep the real owner out: a full set of sessions must never block a new sign-in.
- An alert that the new session can silence for everyone before the owner sees it.

## What exists today (origin/dev 2aa1f81c, verified by the review)

- `sessions` is the only live session table (`AuthNZ/session_manager.py`, `AuthNZ/repos/sessions_repo.py`). Rows are created by password login, magic-link verify, the OIDC callback, the single-user cookie mint (`single_user_session.mint_single_user_session`) and an e2e support service. `create_session` is a plain insert with no count check.
- `sessions.device_id` is set only by the single-user cookie mint, always to the constant `single-user-cookie:v1`, and cookie validation requires that exact value. Multi-user logins never set it. The bundled Next.js proxy forwards the browser's user agent but not its IP.
- Single-user `POST /login` also inserts a session row that stores the API key as both tokens; nothing ever validates that row.
- Revoking a session takes effect on the next request (`verify_jwt_and_fetch_user` checks the token blacklist and revoked rows; cookie sessions are validated against the table). `revoke_all_user_sessions` exists but blacklists only tokens that belong to session rows: self-service virtual-key JWTs (up to 24 h), impersonation tokens and workflow-minted tokens are not touched.
- `GET /api/v1/auth/sessions`, `DELETE /api/v1/auth/sessions/{id}` and `POST /api/v1/auth/sessions/revoke-all` exist and accept any credential, including an API key. `SessionResponse` has no "current session" field. The WebUI has no sessions page.
- There is no locked state. `users.is_active=false` is enforced on request authentication but also blocks magic-link sign-in, and nothing in Jobs, the Scheduler or the workflow engine checks it. `users.locked_until` is a column nothing reads. The admin `is_locked` field writes a column that does not exist.
- **Email can be changed by any signed-in session with no password and no confirmation** (`PUT /users/me`, `PATCH /users/me/profile` → `update_user_email`), and `is_verified` stays true.
- Email: `AuthNZ/email_service.py`, provider `mock` by default (links are redacted and unusable) or `smtp`; any other value fails. The SMTP connection has no timeout and `send_email` returns False instead of raising. Magic link is single-use (its `jti` goes into `token_blacklist`), multi-user only, and has no MFA step.
- `APIKeyManager.validate_api_key` has about nine direct callers, never loads the user row, records usage before returning, and turns every exception except `DatabaseError` into None. `authenticate_api_key_user` loads the user and checks `is_active`. The MCP paths do not check `is_active`.
- Notifications are per user in the Collections DB (`create_user_notification`), streamed over SSE, with a closed list of kinds. Any session can mark one read or dismiss it for the whole user. The WebUI only increments an unread count for a new notification (no toast); the extension raises an OS notification for every event.
- Telegram, Slack and Discord integrations queue jobs owned by the linked user with no credential of that user.

## Approaches

### Where the alert and the lock control live

| Approach | Trade-off |
| --- | --- |
| **A. Notifications inbox + a new Active sessions page (chosen)** | Reuses the stream and inbox. The notification links to the page; the page holds the buttons. Needs one new notification kind and a small banner/toast in the WebUI. |
| B. Notifications with action buttons that POST | A larger change to a shared system, and a destructive button inside a toast is easy to hit by accident. |
| C. A separate per-session alert channel | Duplicates the stream the app already has, for one event type. |

### Where "locked" is stored

| Approach | Trade-off |
| --- | --- |
| **A. A dedicated lock timestamp on the user, checked in one shared function (chosen)** | One new column and one function that every authentication path calls. |
| B. Reuse `is_active=false` | Magic-link would be refused too, so the owner could not recover. Also indistinguishable from an administrator's deactivation. |
| C. A flag inside `users.metadata` JSON | Not indexable, easy to miss on a path, and not visible in admin listings. |

### How the owner comes back

| Approach | Trade-off |
| --- | --- |
| **A. The existing magic-link sign-in clears the lock (chosen)** | No new token type, endpoint or page: the lock email carries a magic link, and "send me a new link" is the existing magic-link request. |
| B. A separate `account_unlock` token, endpoint and page | Three new surfaces that do what magic link already does. |

### How the cap is enforced

One sensible way: inside session creation, under a per-user lock, so that two simultaneous sign-ins cannot both pass the count. The evicted session is revoked, not deleted, so its tokens stop on the next request and its browser can be told why.

## Design

### 0. Email-change hardening (PR 0, prerequisite for lock)

Without this, an intruder with a session changes the email and then locks: every recovery link goes to the intruder. It is a takeover hole today, independent of lock.

- Both self-service email-change paths require the **current password** in the same request. An account with no password (SSO only) cannot change its email self-service; the response says to ask an administrator.
- On a change, the old address is kept in `users.previous_email` with `users.email_changed_at`, and a notice is sent to the old address.
- For **7 days** after a change, lock and unlock mail is sent to **both** the previous and the current address. (This covers the case where the password itself leaked.)
- Admin email changes are unchanged.

### 1. Session cap (PR 1)

- **Limit:** 4 live sessions per user. A setting `MAX_SESSIONS_PER_USER` (default 4, minimum 1) exists for tests and operators; there is no per-user override.
- **What counts as live:** a row with `is_active` true, not revoked, whose longest-lived credential has not expired: `COALESCE(refresh_expires_at, expires_at) > now`. The cap, the listing and the alert all use this one predicate. Changing it also changes the other callers of `get_active_sessions` (`require_online` in the workflows scheduler, the admin session listing, the `/users/sessions` aliases); each gets a test. Cleanup today deletes by access-token expiry, which removes idle sessions whose refresh token is still valid; cleanup moves to the same predicate.
- **What counts as a session:** rows created by password login (after MFA where MFA applies), magic-link verify, the OIDC callback, and the single-user cookie mint. Single-user `POST /login` stops inserting its row (nothing validates it, and it would let a script evict real browsers). API keys are not sessions.
- **MFA:** the session row is created when MFA completes, not before; the MFA payload already carries the user id. There is no pending row and no new column, and someone holding only the password cannot sign the owner out. (Builder: confirm nothing else reads the placeholder row before removing it.)
- **Per-install id:** the WebUI and the extension generate a random id once, keep it in localStorage, and send it on login and on the cookie mint. It is stored in `sessions.device_id` (single-user: `single-user-cookie:v1:<id>`, with validation changed from exact match to that prefix). It is a grouping hint only; a client that lies about it can only evict its own claimed group or fall through to the default rule.
- **At the cap:** creating a session revokes live sessions until the new one fits, with `revoke_reason="session_cap"`. Sign-in is never refused because of the cap.
- **Which session is evicted:** first the least recently active live session in the **same group** as the new one; if there is none, the least recently active live session of the user (`COALESCE(last_activity, created_at)`, then `created_at`). A group is one `device_id`; sign-ins that send no id (scripts, the CLI wizard, the admin UI's login route, OIDC redirects) form one group of their own, so a script that logs in repeatedly replaces its own sessions before any browser's. Least-recently-active is used rather than oldest-created because refresh keeps a daily-used session alive indefinitely with its original creation time; evicting by creation time would sign out the most-used device first. IP address and user agent are not used: they are spoofable and merge machines behind one NAT. Without the group rule, one browser that keeps dropping its cookie would evict every other browser within seconds; with it, that browser only replaces its own row.
- **Atomicity:** count, evict and insert run in one transaction per user. PostgreSQL takes a transaction-scoped advisory lock using the two-key namespaced form (as `user_provider_secrets_repo` does; the single-key space is shared with other code). SQLite uses its `BEGIN IMMEDIATE`. Eviction is done with statements inside that transaction, not by calling `revoke_session` (which opens its own). Token-blacklist entries for the evicted sessions are written after commit. The account-lock state is re-read inside this transaction (see section 3).
- **Telling the evicted browser:** a multi-user request or refresh on a session revoked with `session_cap` gets 401 with code `session_replaced` (the reason is read from the token blacklist, so it survives the purge below), and the WebUI shows "You were signed out because your account was signed in on another device" on the sign-in page.
- **Bounded storage:** rows revoked with `session_cap` are purged by cleanup after `max(1 hour, access-token lifetime)` instead of seven days.
- **Single-user mode:** the same cap applies to cookie sessions. This is the fix for TASK-15628: a browser that drops its cookie holds one row (its own id), and other browser profiles keep theirs.

### 2. New-sign-in alert and Active sessions page (PR 2)

- **When:** after a session is created, if the user has at least one other live session. The notification write goes to the per-user content database and is best-effort, after the response.
- **What:** one notification, kind `new_sign_in` (added to `NotificationKind` in the same PR), severity warning, title "New sign-in to your account", message naming the browser/OS family, the IP address and the time. It links to the Active sessions page. `source_domain="auth_session"` and `source_job_id=<new session id>` record which session caused it; no notifications schema change.
- **Seeing it:** the WebUI shows a banner for unread `new_sign_in` notifications on load and when one arrives on the stream (today it only bumps a count). An owner who was signed out by the cap therefore sees it on their next sign-in.
- **Not alerting itself:** a client suppresses the banner/OS notification when the notification's IP and user-agent label match its own current session (from `is_current` in the sessions listing). The inbox entry stays visible.
- **Not silenceable by a newer session:** a `new_sign_in` notification can be marked read, dismissed or snoozed only by a browser session created before the notification's source session. The source session, later sessions and non-session credentials are refused. Once the notification is 24 hours old any browser session may dismiss it, so alerts cannot become undismissable. The preference toggles do not offer an off switch for this kind.
- **Storm guard:** `dedupe_key` is user + new session's `device_id` (or IP + user agent when absent) + a 10-minute bucket. Repeated sign-ins from one browser inside a bucket produce one notification.
- **Client IP:** the bundled Next.js proxy forwards the browser's IP, and the backend uses it only where its existing trusted-proxy handling allows; otherwise the alert shows what the server saw.
- **Sessions API:** `SessionResponse` gains `is_current` and `device_label`. Revoke-all gains an opt-in `keep_current` flag (default behaviour unchanged). The session id is read from the bearer token the way logout already does.
- **Interactive credential required:** revoke-one, revoke-all, dismissing a `new_sign_in`, and lock (section 3) require a browser session principal (an access token carrying a session id, or a single-user cookie session). API keys, virtual keys and service tokens are refused. A stolen API key can therefore not sign the owner out or lock the account.
- **Active sessions page** (`/settings/sessions`, linked from the account menu and from the notification): lists live sessions with device label, IP, signed-in time, last activity, and "This device". Per-row "Sign out"; "Sign out all other sessions"; and, where lock is available, "Lock account" with a confirmation that states what will happen, where the link will be sent (masked address or addresses), and that team API keys owned by this account stop too. Where lock is not available the page says why in one line.
- **Is lock available?** A capability flag from the server: multi-user mode, mail provider is `smtp`, and the user has a verified email address.

### 3. Account lock and email-link unlock (PR 3)

- **State:** `users.security_locked_at` (null when unlocked) and `users.credentials_valid_after` (set at unlock), on SQLite and PostgreSQL. The acting session is recorded in the audit log, not on the row. The unused `locked_until` column is left alone; the admin `is_locked` field that writes a missing column is removed.
- **Locking** (`POST /api/v1/auth/account/lock`; browser session only, CSRF-protected, no password prompt). Order: (1) set the lock; (2) revoke every session and token of the user, including the caller's; (3) send the lock email. From step 1 the enforcement function refuses everything, so a failure in step 2 cannot leave a working credential; step 2 is idempotent. If the email fails, the response says the account is locked and to use "Send me a new link" on the sign-in page. The SMTP connection gets a timeout and the send result is checked.
- **One enforcement function**, `assert_account_not_locked(user, token_iat=None)`, called from: password login (after the password is verified, so a wrong password cannot reveal the lock), token refresh, the per-request JWT check (`verify_jwt_and_fetch_user`, which WebSockets and MCP also use), the OIDC callback, password reset, the virtual-key mint, admin impersonation, and inside the cap transaction (so a sign-in racing the lock cannot leave a session behind). A locked account gets HTTP 423 with code `account_locked`. It also refuses any JWT issued before `credentials_valid_after` and any session row created before it; that is what stops tokens that have no session row (virtual-key JWTs, workflow-minted tokens) from working again after unlock. Password reset does not unlock.
- **API keys:** the lock is checked inside `validate_api_key`, before usage is recorded, with a direct (uncached) lookup; a key of a locked user validates as invalid and callers answer with their existing refusal (401 or a WebSocket close). Nothing is written to the key rows. The MCP paths' missing `is_active` check is fixed by the same change.
- **API keys after unlock:** keys created more than 7 days before the lock work again immediately. Keys created in the 7 days before the lock stay suspended (`api_keys.suspended_at`) until the user restores each one from the API-keys page, which lists them with created time and last-used IP. (Owner decision 7.)
- **Unlock:** the lock email (template `account_locked`: locked from a signed-in session, when, from which browser and IP, link and lifetime) carries an ordinary magic-link token. `magic-link/verify` on a locked account clears the lock, sets `credentials_valid_after = now`, and signs the user in with one new session. For an account with MFA the verify step returns the existing MFA challenge with an `unlock` marker in its payload, and `/mfa/login` clears the lock when it completes; the lock stays until then.
- **Requesting another link:** the sign-in page shows "Account locked" with "Send me a new link" when it receives `account_locked`. That is the existing anonymous magic-link request (same generic answer, same rate limits); for a locked account it sends the `account_locked` template. Forgot-password for a locked account sends the same email instead of a reset link.
- **Chat integrations:** Telegram, Slack and Discord refuse a linked user who is locked where the request arrives.
- **Admin:** `POST /admin/users/{id}/security-unlock` (with the admin re-authentication that changing `is_active` requires) clears the lock; admin listings show it as its own field; the `reset_admin_password` CLI also clears it, so a sole admin with broken SMTP is not stranded. Admin impersonation of a locked user is refused. Administrators do not get a "security lock" action: to block a user they deactivate the account as today.
- **Audit:** lock, unlock, lock-email-sent and cap evictions are written to the audit log with user id, acting session id, IP and user agent.
- **After unlock:** the user lands signed in with one session on a page that suggests changing the password and shows the suspended recent API keys.

### 4. Pausing background work (PR 4)

One helper in AuthNZ, `blocked_owner_ids()` / `owner_blocked(user_id)`: true when `security_locked_at` is set **or `is_active` is false** (administrator deactivation does not stop background work today; the same check fixes that). Backed by the AuthNZ database with a cache of about 30 seconds, because the Jobs database is separate and sidecar workers cannot join against it.

- **Jobs claim:** every worker claims through `JobManager.acquire_next_job`. The candidate SQL in both backends (`Jobs/operations/sqlite/lifecycle.py`, `.../postgres/lifecycle.py`) excludes jobs whose `owner_user_id` is blocked. Queued jobs wait and consume no retries. The worker SDK's claim-then-release hook is not used (a released job is picked first again and would block its queue).
- **Scheduled fires are skipped at the producer:** `_run_schedule` and `_run_acp_schedule` in `services/workflows_scheduler.py` and `_fire` in `services/scheduled_task_automation_scheduler.py` skip a blocked owner and compute the next run, the way `require_online` already does. Scheduler handlers (`core/Scheduler/handlers/workflows.py`, `watchlists.py`, `acp.py`) complete an already-queued task of a blocked owner as skipped rather than failing it.
- **Running workflows:** `_wait_if_paused` in `core/Workflows/engine.py` also waits while the owner is blocked, so runs stop at the next step boundary and resume on unlock.
- **Webhook retries:** `services/workflows_webhook_dlq_service.py` skips blocked owners (it re-sends run data to outside URLs an intruder could have configured).
- **Due while locked:** skipped, not caught up. Catching up would run an intruder's automations the moment the owner unlocks. Producers that hold one slot per schedule (reminders, reading digest) may run one stale slot on unlock.

## Constraints

- SQLite and PostgreSQL both, with migrations for each; `tests/AuthNZ/conftest.py` carries its own users/sessions DDL and must be updated in step.
- Single-user mode has no deliverable email and its API key can always mint a new cookie session, so lock is not offered there, and no lock check is added to single-user cookie validation.
- The notifications kind list is closed: an unknown kind makes the inbox endpoint fail, so the kind is added in the PR that writes it.
- MFA is available only on PostgreSQL in multi-user mode; the MFA part of unlock applies only there.
- No new dependencies. User-agent labelling uses a small in-repo parser (browser and OS family only); an unrecognised agent is shown as "Unknown browser".

## Known limits

- A single-user cookie session evicted by the cap gets a plain 401 and its browser silently signs in again; only multi-user sessions are told why.
- Scripts that sign in with a password share the no-id group with OIDC sign-ins and the admin UI; scripts should use API keys.
- A job that is already executing when the lock is set finishes; Jobs have no cooperative pause.
- Not paused: the embeddings workers on Redis Streams, detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion), and direct per-user loops (claims-alert emails, WebSub renewal, metrics). Recorded as a follow-up task.
- A lock does not close SSE streams or WebSockets that are already open; they end when they next authenticate or reconnect.
- The background pause takes up to the cache interval (about 30 seconds) to apply.
- The alert is in-app. A user with no other signed-in browser sees it on their next sign-in, not before.
- Any signed-in browser session can lock, including an intruder's. The cost to the owner is one email round trip. Requiring the password first was rejected: the password may be what leaked.
- Only one previous email address is kept. If the owner changes their email and an intruder holding the password changes it again within 7 days, lock mail goes to the oldest and the newest address; the one in between gets only the change notice.
- The notice to the old address can be abused to mail a third party (set an account's email to their address, then change it away). Bounded by the follow-up rate-limit task (TASK-15641).
- Administrators can still change their own email through the admin endpoints without a password; admin sessions are outside this threat model.
- Org and team API keys owned by a locked user stop working for the whole team until unlock.
- Magic link has no MFA step for ordinary sign-in today (only the unlock path gets one here). Existing gap, separate task.
- The hosted-mode `/api/auth/*` proxy is outside this repo; `is_current` and client IPs there are unverified.

## Delivery

Five PRs against `dev`, each with its own Backlog task, independently reviewed:

0. **Email-change hardening** - password on change, previous address kept, notice to the old address.
1. **Cap** - closes TASK-15628. Backend plus the per-install id in the WebUI and extension. ADR written here.
2. **Alert + Active sessions page** - notification, API fields, interactive-credential rule, WebUI page and banner.
3. **Lock + unlock link** - schema, enforcement function on every path, API-key suspension, magic-link unlock, email template, WebUI flows, admin unlock.
4. **Background pause** - Jobs claim filter, scheduler skips, engine wait, webhook retries.

Each is usable without the next: after PR 1 the table is bounded; after PR 2 users can see and end sessions; PR 3 adds lock; PR 4 extends it to background work. PR 3 must not ship before PR 0.

## Changes from review (2026-11-23)

An independent reviewer checked the first draft against the code. What changed:

- Added PR 0: email could be changed with no password, so the lock email could be redirected.
- Same-browser eviction now uses a client-sent per-install id; the server had nothing to tell browsers apart (and in single-user mode every session looked identical).
- Evicted browsers are told why; the alert is shown as a banner on next load.
- Session management and lock require a browser session, not an API key.
- Lock is set before the email is sent, not after.
- Tokens issued before an unlock are refused (`credentials_valid_after`); recent API keys stay suspended.
- Unlock reuses magic link instead of a new token, endpoint and page; the pending-session column, the locked-by column and Redis key deletion were dropped.
- Single-user `/login` no longer inserts a session row.
- Second review round (2026-11-24): eviction is by least recent activity, not creation time; sign-ins without an install id form their own group; the eviction reason survives the row purge.
- Background pause designed (PR 4), covering administrator deactivation as well.

## Changes from the PR 2 plan (2026-11-25)

- Proxy IP: the Next.js rewrite proxy cannot see the peer address and sets only `x-forwarded-host`, so it cannot forward the browser's IP. The alert shows the IP the server saw, subject to `AUTH_TRUST_X_FORWARDED_FOR` and `AUTH_TRUSTED_PROXY_IPS`.
- Own-browser banner suppression uses the server-computed `same_install` flag (install id equality), not IP and device label: the label is client-chosen and a public IP is shared, so both can be matched by an attacker on the owner's network. The install id is never returned.
- `GET /notifications` gains an optional `kind` filter, and `new_sign_in` gets a 30-day retention, so a flood of other notifications cannot bury the alert.
- The "is lock available" flag is deferred to PR 3, which owns lock.
- `logout` is guarded: `all_devices: true` and the no-`session_id` fallback need an interactive session, so an API key sent as a Bearer token cannot sign every session out.
- The alert is also written when the capped insert evicted a session (the evicted owner must still see it), except when the same install signs in again.
- `revoke_all_sessions_for_user` counts and updates live rows only, so "Signed out N other sessions" is accurate and `revoke_reason` of dead rows is kept.
- The WebUI already toasts every stream notification (`NotificationToastBridge`); the toast is skipped for `new_sign_in` so the banner is the one surface.
- Mark-read returns `refused_ids`; all-refused is 403 `new_sign_in_protected`.
- Known limit: cancelling a snooze is not covered by the silence rule. Snoozing dismisses the alert and only an allowed session can snooze; the reminder task can be changed or deleted with any credential through `PATCH`/`DELETE /api/v1/tasks/{task_id}`, and the fired reminder is an ordinary `reminder_due` notification, so gating the one route would close nothing.

## Changes from the PR 3 plan (2026-11-26)

The lock is built as `Docs/superpowers/plans/2026-11-26-account-lock-backend.md`; the record is `Docs/ADR/104-account-security-lock.md`. Where this section and the sections above disagree, this section wins.

- **Split.** PR 3a is the server; PR 3b is the WebUI and admin UI (lock button, a real `/auth/magic-link` page, "send me a new link", restoring suspended keys on the Active sessions page, the admin Unlock dialog).
- **The decision owed (owner, 2026-11-26, option A).** A link sent to the previous address within 7 days of an email change takes the account back and wins over a link sent to the newer address. It restores that address, replaces the password with an unusable one, ends every session and every token minted before it, suspends the keys and removes the SSO links created since a week before the change or the lock (whichever is earlier), and signs the redeemer in. It does not remove Telegram links, agent triggers or scheduled workflows the intruder created; the owner then sets a password through forgot-password. Cost: for 7 days after an email change the holder of the old mailbox can take the account whenever it is locked. Options rejected: first click wins, restore the address but keep the password, sign in only, and mailing the previous address from forgot-password.
- **Lock only when the link can be opened (Q3).** Multi-user mode, `EMAIL_PROVIDER=smtp`, `PUBLIC_WEB_BASE_URL` set, verified email; otherwise the availability answer names the missing one.
- **Suspended keys are restored from the Active sessions page (Q4)**, through `POST /users/api-keys/{key_id}/unsuspend`; no new API-keys page.
- **An inactive owner's API key answers 401 "Invalid API key" (Q5)** instead of 400, which also closes the gap where inactive users' keys worked on MCP.
- **No MFA step on unlock (Q6).** The design asked for one. Enrolling MFA needs no password today, so an intruder could enrol an authenticator and make every unlock link ask for a code the owner does not have. Follow-up TASK-15680: MFA enrolment requires the password and magic-link sign-in and unlock get an MFA step.
- **423, not 401.** A locked account answers 423 `account_locked`; a token issued before `credentials_valid_after` answers 401. Sessions the lock revokes carry `revoke_reason="account_locked"`, and the 423 is given only while the user is locked at that moment.
- **Unlock accepts only unlock links.** On a locked account `magic-link/verify` accepts only `purpose="account_unlock"` tokens. Every magic link is refused when its email claim is no longer the account's address (or its take-back address), before it is spent and again after the session is created.
- **Old credentials stay dead.** `users.credentials_valid_after` (the whole second after both the lock's second and the unlock's own) refuses access, refresh and reset tokens and MFA challenges issued before it; recent API keys are suspended (`api_keys.suspended_at`) and rotating one is refused. Unlock runs in a fixed order and waits until that second has begun.
- **Take-back details.** It locks fresh first, repeats at most 3 times when its compare-and-set loses and then leaves the account locked, and is refused with the account locked when another account holds the address. A second link to the previous address, redeemed once that address is the email again, unlocks plainly. A self-service email change to an address another account released in the last 7 days is refused (`email_recently_released`).
- **Enforcement by mechanism, not one call.** Section 3's single function became several mechanisms (the ADR lists them). One was added: password change, password reset and the self-service email change read the lock columns on their own transaction before the credential that allows the write (on PostgreSQL holding the user's row `FOR NO KEY UPDATE`), so a take-back cannot be undone by a write that was already in flight. The administrator routes do not do this (a known limit).
- **Integrations.** Chat integrations refuse a locked owner: Slack and Discord when the resolved owner id is all digits, ACP trigger webhooks, Telegram approvals (left pending). MCP demo tokens and service tokens are not checked.
- **Admin.** Security unlock needs the step-up check and is audited; an administrator's own email change needs step-up; impersonating a locked user is refused; `is_locked` is removed from the update request; `reset_admin_password` also clears the lock and writes the unlock audit event (`via: "cli"`).
- **Audit.** Lock, unlock, lock mail and key restore are written through the existing lazy audit helper; cap evictions are audited too. Audit failures never fail a lock, unlock or sign-in; the key restore's audit is mandatory.
- **Mail.** SMTP gets a fixed 15-second connection timeout; no new settings.
- **Older defect fixed on the way.** On SQLite, password reset now revokes the user's sessions after its commit; PostgreSQL revokes inside the request, as before.
- **Not changed.** The "Known limits" above stand; the ADR lists the limits the build added.

## Changes from the PR 3b plan (2026-11-28)

PR 3b builds the WebUI half as `Docs/superpowers/plans/2026-11-28-account-lock-webui.md`; the record is `Docs/ADR/104-account-security-lock.md` (The WebUI). Where this section and the sections above disagree, this section wins.

- **No API change.** The after-unlock notice comes from the link token's own `purpose` and `restore_email` claims, which `/auth/magic-link` decodes for display. The alternative, a server answer that says what the unlock did, needs a schema change and an OpenAPI regeneration. The cost of the chosen way: the WebUI depends on two claim names. The server tests pin them (`test_account_lock_endpoint_sqlite.py`, `test_account_unlock_sqlite.py`) and the page's tests pin what it reads, but no test ties the two together, so a rename on the server, with its tests updated, removes the notice without a page test failing. The page also cannot tell a link that unlocked the account from a link redeemed after another unlock got there first.
- **The page names the link's address before the button.** Anyone can mail a link for their own address to someone else, and one press would sign the victim in to the sender's account. The address is shown only when the link's `email` claim has the shape of an email address and at most 254 characters, so a crafted link cannot put arbitrary text there; otherwise the page shows a neutral line. For an unlock or take-back link the page also says what pressing the button does, and it says when the browser is signed in to another account.
- **Redeem on a click; the token leaves the address bar on load.** A mail scanner that opens links would otherwise spend the link. The cost is one click, and a reload loses the token, so the page asks for the mail link to be opened again. The token stays in the browser's history list and in access logs.
- **`Referrer-Policy: no-referrer` on `/auth/*`**, set in `next.config.mjs`, so requests the page makes do not carry the token in Referer.
- **The Sentry scrub is in `sentry.client.config.ts` only**, the only Sentry config this app loads, in the browser, and only in webpack builds started with `NEXT_PUBLIC_SENTRY_DSN` set. It replaces `token=` values in strings.
- **The two auth pages are public routes in the shell**, so a signed-out browser, which is the browser a lock just signed out, is not sent to `/login` first. In hosted mode both keep their placeholders.
- **The one-time notice travels in `sessionStorage`**, not in the address, and is ignored after five minutes. Its sentence about suspended keys is shown only while the key list reports at least one key.
- **The email-link routes are exempt from the CSRF check.** `magic-link/request`, `magic-link/verify`, `forgot-password` and `reset-password` join login and refresh in the middleware's `excluded_paths`: a browser calls them before any session exists, they carry no ambient credential and set no authentication cookie, and each acts only on the token or address in its own body. With CSRF on, the default in multi-user mode, they answered 403 to the WebUI, and the plan missed it because nothing ran the pages against a live server before the build.
- **A browser that never connected can use a mailed link.** With no stored connection, the link page and the reset page first connect the browser in multi-user mode to this deployment's own server (the app's origin in quickstart mode, otherwise the URL hint the start-up seeding stores: the server this browser last saved when it has one, else the address the app was built or started with), as a multi-user Save in Settings does, and run the request pinned to it. The address never comes from the link, the query string or the page; with none, the page sends nothing and says the browser is not connected.
- **423 handling is in the shared client's direct runtime**, which ends the session through the refresh-session invalidation. The extension's background worker and the web-only `apiClient` get none; the session there ends at the next shared-client request, or when the user signs out in Settings.
- **A lost answer to the lock request is checked once.** After a network error, a timeout or a 5xx, the page asks for the session list, and a 423 there counts as locked.
- **Active sessions makes one request each for lock availability and the API-key list.** A failed key list hides the section. A suspended key has no Revoke: it does not work, so the page says to leave it.
- **Reset page and forgot-password (owner decision, 2026-11-28).** No WebUI code called `forgot-password` or `reset-password`, and every reset mail links to `/auth/reset-password`, so after a take-back only an administrator could give the account a password. `/auth/reset-password` and "Forgot password?" on the sign-in page are built. There is no change-password form.
- **Unlock only in Server Admin (owner decision, 2026-11-28).** The standalone `admin-ui/` shows nothing about a lock; that is TASK-15699.
- **The hosted overlay is outside this PR.** It keeps its own auth pages and app shell, so it gets none of these pages; its patches touch seven shared files this PR also changes; its own magic-link page still redeems on load.
- **The lock mail's token line** now says to copy the token into the "Magic link token" field in Settings, instead of "where the page asks for it".
- **Requests that wait on mail** (lock, "Send me a new link", forgot-password) use a 60-second timeout, because the server sends the mail before it answers.

## Changes from the PR 4a plan (2026-11-28)

The background pause is built as `Docs/superpowers/plans/2026-11-28-account-lock-background-pause.md` (TASK-15851); the record is `Docs/ADR/104-account-security-lock.md`, section "Background work (PR 4a)". Where this section and section 4 disagree, this section wins.

- **Split.** PR 4 became PR 4a, the pause, and PR 4b, the take-back sweep of what an intruder set up to act later (TASK-15683).
- **A synchronous read in each process.** `core/AuthNZ/blocked_owners.py` reads the blocked ids from the AuthNZ database synchronously and caches them per process for 30 seconds: the Jobs claim it serves is synchronous and also runs in sidecar worker processes, which read the AuthNZ database at their own `DATABASE_URL`. Mirroring the ids into a Jobs-database table was not chosen: it needs a table on both backends, a writer on every lock, unlock, deactivation and reactivation, and a reconcile loop.
- **The event loop never waits on the read.** On an event-loop thread a due read runs in a background thread and the call answers from the current snapshot; until a process's first read finishes, for at most 5 seconds, its Jobs claims made on an event loop take nothing. The schedulers, the Scheduler handlers, the dead-letter loops and the workflow engine call it through `asyncio.to_thread`. A failed lookup never raises into a caller and fails open, with a warning: while the settings do not load nothing is paused, a first read that fails, or that has not finished within 5 seconds for a caller waiting on it, leaves nothing paused, and a later one that fails keeps the last set.
- **More producers.** Besides the ones section 4 names, companion reflections and claims review metrics are skipped at the fire, because each queues one job per user per slot and a deactivated user would add one every slot indefinitely; and meetings webhook and Slack dispatches of a blocked user wait as the workflow webhook retries do. The "Not paused" limit above now reads: the embeddings workers on Redis Streams, detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion), claims-alert emails and WebSub renewal (TASK-15852).
- **Handlers read the payload and close what waits on them.** The core Scheduler's tasks have no user column, so each handler reads the owner from its payload and completes a blocked owner's task as skipped (`{"status": "skipped", "reason": "owner_blocked"}`). A skipped enrichment, briefing delivery or audio briefing would otherwise leave its watchlist record pending indefinitely, so the handler records it as failed with code `owner_blocked` and finalizes as failed a delivery attempt still `intent` or `queued`, or an audio attempt still `intent`, `queued` or `sending`, so that a retry claims a new attempt instead of reusing it. Nothing retries them on unlock.
- **Dead-letter rows are rescheduled, not skipped in place.** The workflows loop moves a blocked owner's row one interval ahead with its attempt count unchanged, so the row neither spends an attempt nor comes back in every batch; the meetings loop skips a blocked user's database before its claim.
- **Running workflows are cancelled, not paused (owner question 1; the owner asked for advice and the advice, cancel, was built).** Section 4 says a run waits at the next step boundary and resumes on unlock. A waiting run would keep its admission slots in the per-process `WorkflowScheduler` (per tenant, `WORKFLOWS_TENANT_CONCURRENCY`, default 2; per saved workflow, `WORKFLOWS_WORKFLOW_CONCURRENCY`, default 1) until it ends, and every user without a tenant claim is in tenant `default`: two waiting runs in one process would stop every other run of that tenant until the unlock, or for a deactivated owner until reactivation. A run an intruder started would also resume on unlock, which "Due while locked: skipped, not caught up" is meant to avoid. So the run is cancelled with `status_reason = "owner_blocked"` at its next start, resume or step attempt, starts no further step and is not resumed; a deactivation of any length therefore cancels for good every run of the user that reaches one of those points meanwhile. Every cancelled run, also one a user cancelled, now starts no further step, keeps its status and reason, and leaves no step run `running`. An owner-blocked cancel sends no completion webhook, because nothing more should go out in the name of an account that may be taken over and the URL may be the intruder's, and neither does a run that ends while its owner is blocked, whatever its status (it is not sent later); a user's cancel of a run whose owner is not blocked sends it the same way whether the run was started or resumed.
- **Exempt administrator job domains (owner decision, 2026-11-28).** Jobs of `admin_backups`, `maintenance`, `byok` and `privilege_maps` are not paused: their recorded owner is the administrator who asked for the work or, for a backup, the user being backed up. The owner accepted that such work an intruder asked for through a locked administrator account still runs.
- **Known limits.** "The background pause takes up to the cache interval (about 30 seconds) to apply" stands, plus the time of one read, and so does lifting it after an unlock or reactivation; a queued job then starts at its worker's next poll and a webhook retry at its dead-letter loop's next pass. ADR 104 lists the limits the build added.

## Changes from the PR 4b plan (2026-11-28)

The take-back sweep is built as `Docs/superpowers/plans/2026-11-28-account-lock-take-back-sweep.md` (TASK-15683); the record is `Docs/ADR/104-account-security-lock.md`, section "The take-back sweep (TASK-15683)". Where this section and the sections above disagree, this section wins.

- **The sweep runs inside the take-back.** It runs under the take-back's fresh lock, before the address is restored, so a request that is cancelled or fails there leaves the account locked and the next take-back sweeps again. A sweep after the unlock would have left a moment in which the account is open and the intruder's automations still armed.
- **Every automation is paused, whatever its age (owner decision).** Workflow schedules, scheduled-task definitions and agent triggers carry no reliable time of their last change, and an intruder can re-arm an old one; pausing all of them once and naming them in the notice costs the owner a review, and misses none.
- **Active workflow runs are cancelled.** PR 4a cancels a blocked owner's run only at its next start, resume or step attempt, so a run that was mid-step or waiting would have gone on after the unlock.
- **Webhook retries are dropped and queued jobs are left (owner decision).** A retry posts to a URL that may be the intruder's. A queued job works inside the account; cancelling queued jobs would wedge reminders and probably digests, leave Chatbooks and VN export records showing queued, and delete staged uploads.
- **Links, workspace shares and collaborators made in the window are revoked (owner decision).** A workspace share changed in the window is revoked too. Older ones are kept. Workspace shares to a team or an organisation were added to the owner's list as the same class. Share links to single chat conversations are not revoked; the notice tells the owner to check them.
- **A plain unlock sweeps nothing (owner decision).** Only the link to the previous address proves that the account was taken.
- **Links of a locked or deactivated owner are refused (owner decision)**, with one check shared with the background pause.
- **The owner is told in the inbox, not in the mail.** The unlock mail is sent before the link is redeemed and cannot list what the take-back did. The Active sessions page points to the notifications.
- **Not swept:** share links to single chat conversations, per-user evaluation webhooks and claims-monitoring delivery settings (follow-up TASK-15893), and the outbound settings ADR 104 lists under Known limits.

## Changes from the burn-down server plan (2026-11-29)

Built by the burn-down server PR (TASK-15680, TASK-15852, TASK-15853); ADR 104 has the detail.

- **MFA.** Turning MFA on needs the current password, checked on one transaction with the identity-write guard and the MFA write. An emailed sign-in or unlock link of an account with MFA on needs the authenticator code or a backup code, in the same request, before the link is spent; the code is read through a service built on the request's pool. A take-back asks for no code and turns MFA off (owner decision, 2026-11-29). The console reset gains `--disable-mfa` for a lost authenticator.
- **Producers.** A blocked owner's WebSub push is answered 503 after its signature check, WebSub renewal and claims-alert evaluation and email skip the owner. The embeddings stream workers and the evaluation, research, sandbox and persona tasks are left: they start only from a signed-in request or a Jobs worker.
- **Skip records.** A skipped audio briefing is mirrored onto its run as failed with the reason; a skipped automation leaves one `skipped` run for each stretch of skips.
- **The refresh thread.** Every read of the blocked accounts runs in one daemon thread. An off-loop caller waits for what is left of the read's deadline and of its own, and once more for a second read when the first was invalidated while it ran. A hung read is replaced once per 30 seconds.
- **Jobs owner.** `CreateJobCommand` turns any owner into text, so an int owner no longer breaks the quota and per-user limit checks on PostgreSQL.

## Changes from the burn-down clients plan (2026-11-29)

The plan (`Docs/superpowers/plans/2026-11-29-account-lock-burndown-clients.md`) closes TASK-15699, TASK-15700 and TASK-15684.

- **Times carry their zone.** `SessionResponse` and `APIKeyMetadata` use one annotated type, `UtcDatetime` (`core/Utils/iso_datetime.py`), so `/auth/sessions`, `/users/sessions`, `/users/api-keys` and the admin routes that share those schemas send times ending in `Z`; the admin key audit log (`APIKeyAuditEntry`) does too. The WebUI keeps its read-as-UTC rule for older servers.
- **admin-ui.** The users list gets a "Locked" badge and an "Unlock account" action through the privileged-action dialog. The user detail page is not changed.
- **WebUI minors.** A 423 after a token refresh ends the session. Refusals take the keyboard focus on the link page and in the form that mails a link, except while the two-factor code field is on screen. After a sign-in whose navigation fails, Sign in only navigates again. The reset page clears its fields, offers the link's address to a password manager, shows the rules on a bare 400 and ties its errors to their fields. Active sessions hides an emptied keys section's heading, names same-name keys apart, leaves out an empty address line, points 401 and 403 at signing in again and uses `h2` under the settings layout's `h1`. Server Admin formats the lock time. A mailed link's connection is checked again before it is written. The Sentry scrub redacts a `token` key.
- **Criterion 4 of TASK-15700 amended.** "The sessions list is fetched once per load" is true of the page already; concurrent identical GETs share one request, and the banner and the notification subscription fetch on their own schedule by design. A test pins that the page asks once.
- **The PostgreSQL test fault (TASK-15684) had a different cause than the plan guessed.** Not the deferred heavy startup: the app's provider-override refresh service asks for the AuthNZ pool on the app's loop every 5 seconds, and `get_db_pool()` then closes the pool a test holds on the test loop. `isolated_test_environment` stops that service once the test app is up.
- **The suite speed-up is not in this plan's pull request.** It is filed as TASK-15975 and gets a pull request of its own: its template-database lever changes how every AuthNZ SQLite test builds its schema, and its before and after need a machine that runs nothing else.

## Left to the builder

- Exact SQL, index choice for the live-session predicate, and migration numbering.
- Wording of UI copy and the emails, within the facts stated above.
- The user-agent label rules beyond "browser family and OS family".
- Test layout, following the existing AuthNZ unit / SQLite / PostgreSQL split; every enforcement point in sections 3 and 4 gets a test that a locked account is refused or skipped there.
