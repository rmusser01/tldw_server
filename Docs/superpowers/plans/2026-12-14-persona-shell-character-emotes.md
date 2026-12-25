# Persona shell character emotes implementation plan

> **For agentic workers** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan one checkbox at a time.

**Goal** — Let a character reply briefly change the artwork of a Persona shell that the owner explicitly linked to that conversation.

**Status** — Implemented in TASK-16459 following TASK-16449. The prerequisite is a link the owner creates in the open view. Fresh conversation and Persona reads verify the link. Unlinking or changing context invalidates it, and a snapshot child needs its own link. ADR required: yes. [ADR-334](../../ADR/334-persona-shell-links.md) defines the lifetime and scope.

The steps below preserve the original plan. See the [browser regression guide](../../Code_Documentation/Buddy_Legacy_Emote_Recovery.md#browser-regression) for repeatable checks with a synthetic owner, reviewed fixture artwork and a deterministic provider. Mounted tests cover changes of owner and host. Live provider qualification remains outside this run.

**Architecture** — React, TypeScript, Vitest and Playwright. Keep the subscription in the mounted client and the cue in a decorative layer. Current senders own admission and settlement. The existing companion engine owns behavior, positioning and actions. Paths below are relative to `apps/packages/ui/src` unless otherwise specified.

**Original ADR assessment** — No new ADR for the client adapter if a verified binding already exists at implementation time. Preserve [ADR-046](../../ADR/046-persona-live-conversation-and-voice-runtime.md), [ADR-049](../../ADR/049-chat-history-selection-ownership.md), [ADR-050](../../ADR/050-native-chat-fork-storage-lifecycle.md) and [ADR-149](../../ADR/149-persona-video-packs-require-reviewed-raster-fallback.md). A new persisted link, server permission or cross-surface delivery contract requires a separate ADR assessment before building that prerequisite.

## 1. Prove the binding can be trusted

- Trace `hooks/useChatDraftOwner.ts`, `hooks/chat/character-visual-settlement.ts` and `components/Common/PersonaBuddy/BuddyShellHost.tsx`. Record which authenticated read proves that the owner chose this specific Persona for this specific character conversation, how revocation reaches the view and which revision changes on relink. Require a current request scope, including the actual credential scope. Selected Persona, a matching name, a visible chat or a copied attachment alone conveys no permission.
- If the read or revocation signal is missing, keep the shell unsubscribed. Open a prerequisite for an explicit owner link with unlink, account isolation, revision and deletion semantics. Stop adapter implementation here until that prerequisite lands. Never reuse independent Buddy attachment authority while its host suppresses the shell.
- Once available, add `components/Common/PersonaBuddy/__tests__/shellCharacterBinding.test.ts`. Start with one positive test and one test for each changed field. Run `cd apps/packages/ui && bunx vitest run src/components/Common/PersonaBuddy/__tests__/shellCharacterBinding.test.ts`. Verify the first failure comes from the missing binding guard.
- Implement `shellCharacterBinding.ts` beside the host. Compare the verified link to the active owner, server scope, conversation, character, Persona, link revision and active reviewed pack revision. For a snapshot child require exactly `snapshot:<child conversation ID>`. Require an explicit link for that child. A source character card, workspace-wide link, unresolved owner, hidden view or superseding independent Buddy returns no binding. Rerun the tests and commit the guard and tests together.

## 2. Subscribe only the current mount

- Add tests to `components/Common/PersonaBuddy/__tests__/BuddyShellHost.integration.test.tsx`. Begin a turn with `beginCharacterVisualTurn`, send two eligible labels and an unknown one, settle once and expect only the second eligible state. Replace the pack or unlink and relink before settlement and expect no reaction. Repeat with a late mount, hidden document, new attempt, Stop and unmount.
- In `components/Common/PersonaBuddy/useShellCharacterCue.ts` reuse `subscribeCharacterVisualHost` from `services/character-visual-state.ts`. Capture a new subscription per link, mount and pack generation. Recheck the owner lease and generation in `accepts`, `present`, media completion and expiry. Detach synchronously on invalidation. Preserve the existing five-event budget and settlement checks. Never derive an event from restored message metadata.
- Follow `BuddyCharacterArtwork.tsx` for timing. Give the settled cue one second to reach idle and at most two seconds on screen. Cover 999/1000 ms and 1999/2000 ms with fake timers. Discard on voice, tool, recovery, drag, explicit override or other competing activity. Test that lateness cannot restart the timer. Run the host tests first red and then green. Commit the subscription and cancellation tests.

## 3. Render within the approved artwork

- Add renderer tests for exact raster, reviewed video with raster fallback, unavailable codec, missing asset, reserved state, reduced motion and failed or late loads. A fallback-only match never replaces an earlier eligible cue. Reduced motion allows an exact approved static PNG only.
- Connect the hook in `BuddyShellHost.tsx` after deriving the ordinary semantic state. Preserve `usePersonaCompanion` inputs and `personaVisualState.ts` precedence. Render the temporary layer with `personaVisualRenderers.tsx` and `usePersonaVisualAssetUrls.tsx`. Reuse existing authorized loading and fallback. Remove the layer on expiry even if the replacement asset stalls. Preserve the base frame or static placeholder, focus, position and active action.
- Run from `apps/packages/ui` and commit the renderer change after these suites pass.

```sh
bunx vitest run src/components/Common/PersonaBuddy/__tests__ \
  src/services/__tests__/character-visual-state.test.ts \
  src/hooks/chat/__tests__/native-history-character-send.scene.test.tsx \
  src/hooks/chat/__tests__/roleplay-resume-send.test.ts
```

## 4. Qualify both clients and rollback

- Extend `tldw_Server_API/tests/Chat/buddy_emote_browser.py` and `apps/extension/tests/e2e/buddy-emotes.spec.ts` from the repository root. Use the actual owner link and a reviewed pack. Exercise WebUI and Options with the independent attachment removed. Verify the shell reacts once, the portrait retains its settled mood, and a reload, unrelated chat, child fork and account change emit nothing. Reattach an independent Buddy and verify exactly one host receives the next turn.
- Use the [browser run instructions](../../Code_Documentation/Buddy_Legacy_Emote_Recovery.md#browser-regression) and record both results, media controls and skips. Update the owner guide and implementation task. Revert the shell subscription to roll back. Existing saved messages, packs, companion actions and the independent host must keep working.
