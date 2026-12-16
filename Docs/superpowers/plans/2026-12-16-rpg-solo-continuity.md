# Solo RPG completion and conversation continuity

Follow-up to the [live playthrough](../evidence/TASK-16495/README.md) and [workspace design](../../Design/RPG-workspace-modes.md).

ADR required: no. [ADR-337](../../ADR/337-rpg-roleplay-link.md) keeps the linked character chat authoritative. [ADR-338](../../ADR/338-rpg-explicit-party-projection.md) limits shared play to the public projection. These fixes use existing client settings and owner reads without changing storage or permissions.

## 1. Character generation timeout · TASK-16498

Complete. The ordinary 10-second browser deadline ended before a 39.8-second character completion could finish. Character completion now uses the existing 120-second generation budget with support for explicit chat and per-call timeouts. Four failing cases reproduced the cutoff. All 21 timeout tests, strict TypeScript and targeted ESLint passed.

## 2. Restore inline Solo history · TASK-16499

In progress. The composer starts with empty local state on every mount. Read recent messages from the linked chat, display actions and narration, and reconcile new turns by message ID. Check remounts, retries, failed reads and chat changes. Never execute historical checks or proposals.

## 3. Default-profile verification · TASK-16500

Planned. Run targeted tests and frontend gates. Play Solo in Chromium with no timeout overrides, PostgreSQL and the approved llama.cpp endpoint. Compare the visible exchange and roll before and after reload with independent storage reads.
