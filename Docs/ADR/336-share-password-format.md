# ADR-336 — Use versioned Argon2id hashes for new share passwords

**Status:** Proposed
**Date:** 2026-12-15
**Backfilled from:** Not backfilled
**Decision owner:** Sharing maintainers
**Related task:** TASK-15721.1737
**Related spec/plan:** [Sharing token service](../../tldw_Server_API/app/core/Sharing/share_token_service.py)

## Decision

Store new share passwords in the existing `share_tokens.password_hash` text field using the application's configured Argon2id hasher and continue verifying existing bcrypt records.

## Context

The sharing API accepts passwords of 4 to 128 characters. UTF-8 can represent each character with multiple bytes. Raw bcrypt has a 72-byte boundary, and newer versions reject longer input. Earlier versions could silently discard suffixes. Sharing and account login have different password rules, but both can use the configured Argon2id encoding, which includes its version and parameters.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Limit passwords to 72 UTF-8 bytes | Breaks the published character limit. |
| Truncate before hashing | Treats different passwords as identical. |
| Add a custom digest format before bcrypt | Adds a separate encoding to maintain when the existing hasher already handles the full input. |

## Consequences

The API shape, share length rules and database schema stay unchanged. Share creation uses the hasher directly to preserve the existing share validation rules. Creation and verification run off the event loop, with two concurrent jobs per loop to bound memory and CPU consumption.

No bulk rewrite is possible without the original input. Existing bcrypt links remain readable for inputs within bcrypt's byte limit. A legacy record cannot establish which overlong suffix was originally supplied. Reject overlong candidates for those records and recreate affected links. Malformed hashes fail verification.

Deploy readers that support both formats before serving newly issued links across a mixed fleet. Older builds cannot verify new Argon2id links. A rollback to those builds requires recreating affected links.
