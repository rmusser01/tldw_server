# SillyTavern scene migration · TASK-16180

The approved walkthrough is captured in Docs/Design/2026-12-11-sillytavern-scene-migration.md. Apply the existing import and resume contracts. Do not modify ComposerToolbar, the chat menu layout, or its tests.

## Stage 1 · Lore and character import
Goal: Preserve source metadata and make changed behavior explicit in the real import dialogs.
Success criteria: A lighthouse AND storm cannot become an active lighthouse OR storm rule. V2 and V3 cards report embedded lore separately from active linked books.
Tests: World Books conversion and manager tests, card parser and card preview tests.
Status: In Progress

## Stage 2 · Continue a transcript
Goal: Bring a supported one-on-one JSONL transcript to a new conversation copy from Characters.
Success criteria: Review speaker mapping, timestamps, chosen replies and unsupported data before writing. Refusal, cancellation and failure preserve the original. Provide an identifiable continuation path.
Tests: Realistic multi-turn fixtures, malformed input and unsupported metadata, request failure and success handoff.
Status: In Progress

## Stage 3 · Enter and review a scene
Goal: Make missing cards actionable, distinguish AI and user and explain rendering versus prompt presets.
Success criteria: An empty library offers import or create. A search miss and API error keep their existing recovery actions. The role-play preview identifies speakers and the settings explain their scope.
Tests: Picker, scene review and prompt preset regression suites.
Status: In Progress

## Stage 4 · Integration and delivery
Goal: Validate the combined flow and record limits in a migration guide.
Success criteria: Relevant tests and Bandit results recorded, menu layout unchanged, diff reviewed and verified commits available in the isolated worktree.
Tests: Combined touched-scope regressions, real persistence or browser workflow where available, accessibility and git diff checks.
Status: Not Started
