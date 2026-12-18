# Shared Notes and Chat workspace

**Proposed for review** · TASK-16780 · [#3132 S6](https://github.com/rmusser01/tldw_server/issues/3132)

Someone writing a note should be able to start another note, see where it is saved and return to the same draft without navigating chat history. Someone reading a chat should find the equivalent actions in the same places. The [UX review](../../Design/2026-10-02-notes-chat-ux-review.md#83-strategic-bets-larger-redesigns) identifies five parts of this experience. Group them into three visible areas on wide screens.

| Area | Notes | Chat |
| --- | --- | --- |
| Left, app navigation | Label the navigation **tldw**. Put **New note** first under **New…**, then **New chat**. Keep chat history out of Notes. | Use the same menu with **New chat** first. Keep active runs and quick switching available. |
| Left, current list | Search above notes. Show removable filters, compact rows and the current note. Respect required tags from saved filters. | Search above chats. Keep the current chat, source and query when removing a filter or changing density. |
| Center, header | Edit the title in the existing title field. Show save status, the primary action for the current view and a menu for secondary actions. | Rename a saved chat in place. Show its saving mode, primary action and secondary menu. Keep Send with the draft. |
| Center, content | Give the editor the available height. Preserve draft capture and the transition to preview. | Preserve reading position and the composer's available width while a reply streams. |
| Right, optional panel | Show Outline or Connections in the collapsible inspector. | Show Context or Model settings in the same workbench slot, one at a time. |

At narrow widths, keep content visible by default. Open navigation, the list or the optional panel on demand. Escape dismisses the innermost menu first, then its drawer. Return focus to the opener. If the user chooses an item, move to the destination instead. A cancelled discard or failed save must leave the original draft and address intact.

## What already exists

[Notes](../../../apps/packages/ui/src/components/Notes/NotesManagerPage.tsx) and [Chat](../../../apps/packages/ui/src/components/Option/Playground/PlaygroundCockpitShell.tsx) use [WorkspaceFrame](../../../apps/packages/ui/src/components/Common/WorkspaceFrame.tsx) to put skip links before the panels. Each page reveals and focuses its own targets. Keep one main landmark and one level-one heading per page.

The [five switches](../../../apps/packages/ui/src/hooks/useFeatureFlags.ts) default to off. Test them independently and together using the [trial guide](../plans/2026-12-16-3132-workspace-list-density.md). Removing a switch and reloading restores the usual controls. No data migration is needed.

| Switch | Decision to test |
| --- | --- |
| `ff_workspaceNewMenu` | Can participants create either item without confusing the two actions or losing an unsaved draft? |
| `ff_workspaceListDensity` | Can they scan more results while keeping the current item and using touch actions accurately? |
| `ff_workspaceFilterChips` | Can they explain which results remain after removing a filter? |
| `ff_workspaceTitle` | Can they rename the open item, cancel and resume reading or writing? |
| `ff_workspaceSaveDetails` | Can they tell a confirmed save from a pending edit or a temporary chat without triggering another save? |

The extension side panel reuses the list trial for Chat history. Its narrow Chat view does not need a second app rail. Use the full-page extension for the cross-page tasks.

## Before migration

1. Verify [N4 routes and titles](https://github.com/rmusser01/tldw_server/issues/3128) by opening saved links, reloading and using Back after switching items. Verify [N12 composer layout](https://github.com/rmusser01/tldw_server/issues/3129) with a long draft and a narrow viewport. Both tracking issues remain open. Keep WebUI message views and the extension's own density controls.
2. Run the [WebUI scenarios](../../../apps/tldw-frontend/e2e/smoke/workspace-trials.spec.ts), [full-page extension scenarios](../../../apps/extension/tests/e2e/notes-ux.spec.ts) and [side-panel checks](../../../apps/extension/tests/e2e/sidepanel-chat-reading.spec.ts). Verify skip links, focus recovery, light and dark themes and horizontal fit at 320, 390, 768, 1024, 1440 and 1920 px where supported. Record missing coverage separately from passing checks.
3. Run the trial tasks with participants and the [screen-reader checks](../../Development/Chat_Screen_Reader_Smoke.md). Record client, viewport, input method, enabled switches, task outcome and any assistance needed. A lost draft, misleading save state, unreachable action or focus trap blocks that interaction from rollout.
4. Record the reviewer's decision and evidence for each proposed control here before migrating the page defaults. Keep undecided controls off. The [stage 6 plan](../plans/2026-10-03-notes-chat-ux-remediation-plan.md) requires design approval and verification across the three surfaces.

**Decision pending.** No participant results or rollout approval are recorded here.

**ADR required: no.** The proposal preserves the [Notes organization and inspector](../../ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md) and the [three-zone WebUI Chat workbench and offline shell](../../ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md).
