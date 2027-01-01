# WebUI Consultant UX Review Prompts

Reusable, repo-grounded **Senior HCI/UX Consultant** audit prompts for follow-up agent sessions. Each prompt is self-contained, read-only, anchored to the live Dec 2026 codebase, governing ADRs, and backend-to-UI surface gaps, and enforces strict evidence provenance (`[Observed live]`, `[Verified in code]`, `[Backend-UI gap]`, `[Hypothesis]`).

Tracked by `TASK-16051`.

## Prompt Index

| Page | File | Primary Focus |
| --- | --- | --- |
| `/chat` | [2026-12-05-ux-review-chat.md](2026-12-05-ux-review-chat.md) | Current calm-chat experience + incremental Chatbook Console parity across 9 domains (`F, C, B, X, A, W, M, R, D`) |
| `/watchlists` | [2026-12-05-ux-review-watchlists.md](2026-12-05-ux-review-watchlists.md) | Multi-cadence IA (Daily Reader vs CTI/OSINT Analyst vs Pipeline Operator), ADR-109 partial runs, ADR-116 auto-pause, ecosystem boundaries |
| `/notes` | [2026-12-05-ux-review-notes.md](2026-12-05-ux-review-notes.md) | Post-burndown writing calm, organizing-primitive taxonomy, Graph/Wikilinks, task checklists, Notes Studio, ADRs 031–040 & 065 |
| `/media` | [2026-12-05-ux-review-media.md](2026-12-05-ux-review-media.md) | Stacked chrome, triple "Collections" collision, multimodal consumption & PDF→Document Workspace gap, Embeddings & Claims surfacing |
| `/research-workspace` | [2026-12-05-ux-review-research-workspace.md](2026-12-05-ux-review-research-workspace.md) | NotebookLM simplicity vs control-plane creep, domain leakage, honest evidence integrity, unwired academic/Zotero discovery, ADR-007 boundaries |
| `/flashcards` | [2026-12-05-ux-review-flashcards.md](2026-12-05-ux-review-flashcards.md) | Distraction-free SRS review vs dashboard bloat, tab identity, missing deck/pack/plan/leech lifecycles, cross-route study ecosystem |
| `/prompts` | [2026-12-05-ux-review-prompts.md](2026-12-05-ux-review-prompts.md) | Dec 2026 refresh: 3 competing editors, dual server DBs (`Prompts_DB` vs `PromptStudioDatabase`), missing `PromptAssist` parity, ecosystem sprawl |

## Usage

Copy and paste any individual prompt file directly into a fresh agent session (Antigravity, Codex, Claude Code, etc.) targeting this repository. All prompts instruct the reviewer to stay **read-only** and deliver an actionable report, spatial/IA blueprint, phased roadmap, and owner decisions list.
