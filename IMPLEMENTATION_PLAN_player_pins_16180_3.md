# TASK-16180.3 · Player pinning
See Docs/Design/2026-12-11-player-persona-pins.md.

## Stage 1 · Account preferences
**Goal**: Import and manage player profiles and resolve default precedence.
**Success Criteria**: Two owners and two characters cannot override each other.
**Tests**: Parser, profile lifecycle, fallback and scope.
**Status**: In Progress

## Stage 2 · Server behavior
**Goal**: Freeze player identity for native creation and explicit settings changes.
**Success Criteria**: Prompt and history survive switch, fork and reopen.
**Tests**: Regression tests for validation, prompts, creation, mutation and fork.
**Status**: In Progress

## Stage 3 · Player controls
**Goal**: Connect the role-play drawer, greeting and first send to the accepted identity.
**Success Criteria**: Clear scope, confirmed save, cancellation and retries.
**Tests**: Component, preview, owner change and request tests.
**Status**: In Progress

## Stage 4 · Integration
**Goal**: Verify the combined experience and document it.
**Success Criteria**: Verified changes committed with recorded limitations.
**Tests**: Focused regression suites, OpenAPI, lint, Bandit and git checks.
**Status**: Not Started
