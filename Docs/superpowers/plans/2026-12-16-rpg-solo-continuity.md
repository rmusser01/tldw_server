# Solo RPG completion and conversation continuity

Follow-up to the [live playthrough](../evidence/TASK-16520.4/README.md) and [workspace design](../../Design/RPG-workspace-modes.md).

ADR required: no. [ADR-346](../../ADR/346-rpg-roleplay-link.md) keeps the linked character chat authoritative. [ADR-347](../../ADR/347-rpg-explicit-party-projection.md) limits shared play to the public projection. These fixes use existing client settings and owner reads without changing storage or permissions.

## 1. Character generation timeout · TASK-16520.7

Complete. The ordinary 10-second browser deadline ended before a 39.8-second character completion could finish. Character completion now uses the existing 120-second generation budget with support for explicit chat and per-call timeouts. Four failing cases reproduced the cutoff. All 21 timeout tests, strict TypeScript and targeted ESLint passed.

## 2. Restore inline Solo history · TASK-16520.8

Complete. The composer now reads up to 50 recent linked messages and reconciles live receipts by ID. Four new tests cover remounts, retry, switching chats, read-only access, malformed payloads and inert check and proposal history. All four passed with default settings.

## 3. Default-profile verification · TASK-16520.9

Complete. [Live evidence](../evidence/TASK-16520.9/README.md) records the 56.850-second completion, the visible exchange and the +1 roll before and after reload. A separate application process verified both messages and the roll in PostgreSQL. Chromium used no timeout overrides.

Vitest passed 144 of 149 RPG and timeout tests with default waits. Five tests for the workspace, sheets and tabletop timed out twice under load. All five passed with temporary 30-second Vitest and 10-second Testing Library waits. No test files or project settings were changed to extend those waits.

Strict TypeScript passed for the four changed sources. Targeted ESLint and RPG formatting checks passed. The shared UI lint check reported zero failures across 7,004 files and emitted existing Next.js pages-directory warnings. Bandit found no Python files in the changed UI directories.
