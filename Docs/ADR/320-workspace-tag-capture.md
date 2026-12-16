# ADR-320: Isolate native Workspace auto-tag capture

**Status:** Proposed
**Date:** 2026-12-14
**Backfilled from:** not backfilled
**Decision owner:** Workspace and Sync maintainers (pending review)
**Related task:** TASK-12020.50.2
**Related spec/plan:** [Keyword publication coordination](../superpowers/plans/2026-09-27-keyword-publication-coordination.md)

## Decision

Use a separately provisioned owner/Workspace dataset for server-origin auto-tag
batches. Its exact domain set is `chat.conversation`, `notes.keyword` and
`notes.keyword_link`. The server-only `workspace_tag_capture_v1` marker
distinguishes it from a personal Notes bootstrap or ordinary Workspace enrollment.

## Context

Native chats are created outside personal Sync. A keyword link requires both
parents in the same dataset. Updating the topic watermark first made a rejected
batch look processed to the next background run.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Register the chat in personal Sync or skip parent validation | Crosses the scope boundary or permits dangling links. |
| Bootstrap all Notes domains into a Workspace | Copies unrelated personal records. |
| Record applied envelopes after changing tags | A Sync commit failure can strand a changed product with no durable retry plan. |

## Consequences

- Enrollment is an explicit server operation. No new route, client enrollment,
  push permission, or automatic backfill. Existing histories cannot be rebound.
  Read access requires both ownership and current Workspace Sync access.
- In this profile only, the chat upsert is a dependency witness, **not** a chat
  replica. It records scope, incarnation, versions and the desired keyword IDs,
  not title or messages. Never use it to reconstruct a chat. Each link checks
  the same native identity under Workspace-first product locks.
- [ADR-034](034-durable-server-origin-sync-mutation-batches.md) governs append
  and ordered retry. [ADR-319](319-keyword-publication-native-owner-dispatch.md)
  governs each product settlement. An accepted batch may be partially applied;
  retry the same snapshot to resume it. A changed or deleted subject fails
  closed and may require reconciliation. This is not a distributed transaction.
- An unchanged set needs no additional envelopes. The product watermark is
  written only after checking the projected identities against the locked chat.
  Global capture, manual overrides and inactive local tagging retain their
  previous authority.

## Follow-up

Review the profile and recovery policy before enabling provisioning for clients.
This decision does not certify general Workspace replication or clustering.
