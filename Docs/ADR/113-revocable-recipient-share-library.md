# ADR-113: Link imported resources to the owner's share token

**Status:** Accepted
**Date:** 2026-11-29
**Decision owner:** Repository owner
**Related task:** TASK-15801 and TASK-15723.207

## Decision

Importing an ordinary workspace or Chatbook share gives the signed-in recipient a library link to the owner's resource. Each read requires the recipient's import receipt and a live source token.

## Context

The public import endpoint verified the password, consumed a use and returned the owner's resource ID. The recipient's personal workspace and Chatbook stores could not open that ID. The owner chose a revocable reference for the recipient's Shared With Me library.

## Alternatives considered

A permanent, independently usable grant would outlive the owner's revocation. An automatic copy would duplicate owner content and bypass the explicit workspace clone decision. Persisting a public URL in the browser would retain a bearer secret and would exclude other signed-in devices from the library.

## Consequences

AuthNZ records each recipient and token once. First redemption consumes one use in the same transaction. A recipient can reopen a live link after its admission limit is exhausted. Expiry and revocation close it on subsequent reads. The server continues to apply the owner's resource checks and the signed-in recipient's permissions.

Imported workspaces open in the existing shared workspace view. Explicit team and organization access remains independently revocable. A separately authorized and published clone retains its existing recipient-owned lifetime. Chatbooks open an authenticated preview of the owner's archive. Importing a link writes no workspace copy, Chatbook archive or recipient import job.

The SQLite and PostgreSQL upgrades preserve existing share IDs and grant rows. Each migration can roll back and be retried. Recipients of historical imports can redeem a still-available token to add it to their library. The migration does not infer access from best-effort audit logs or assign receipts for previously exhausted tokens.
