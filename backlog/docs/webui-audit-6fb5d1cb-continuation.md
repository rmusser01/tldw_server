---
id: DOC-8
title: WebUI audit continuation from organization membership through the remaining
  workflows at 6fb5d1cb
---

Continuation of [TASK-15941](../tasks/task-15941%20-%20Audit-WebUI-modules-and-reconcile-route-behavior-performance-and-reuse-coverage-at-6fb5d1cb.md) at `6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`. The source continuation opened 27 tasks (6 high, 19 medium and 2 low) and added evidence and regression criteria to 4 existing records. The original 148-route navigation sweep is in the [route matrix](webui-audit-6fb5d1cb-routes.md).

The workflow entries below retain the observations from disposable test runs. The [verification record](webui-audit-6fb5d1cb-verification.md) describes the test environment and coverage limits. The [findings index](webui-audit-6fb5d1cb-report.md) links each finding to its evidence and regression criteria.

## Membership denial and recovery

Both expanded member tables retained member 301 after the server returned HTTP 403. Neither displayed an alert. An initial denial looked identical to an empty membership. Pressing Enter on the focused Refresh button retried the same organization or team, replaced the rows with member 912 and kept focus. [TASK-15941.501](../tasks/task-15941.501%20-%20Handle-denied-organization-and-team-member-lists-without-displaying-stale-membership.md)

## Repair order

1. Protect saved work and explicit cancellation. Only B replayed after saving offline notes A and B. A queue-full response after Cancel All sent the same file to the persistent ingestion endpoint. A late media analysis also published A’s output into B’s viewer. [TASK-12446.10](../tasks/task-12446.10%20-%20Implement-notes-PR-10-import-export-and-offline-draft-sync.md), [TASK-15941.546](../tasks/task-15941.546%20-%20Stop-canceled-Quick-Ingest-uploads-before-the-queue-full-persistent-fallback.md), [TASK-15941.543](../tasks/task-15941.543%20-%20Associate-generated-analysis-and-dialog-completion-with-the-selected-media-record.md)
2. Protect identity and authorization boundaries. Hide membership after denial and invalidate assistant catalogs and selections when the configured server changes. [TASK-15941.501](../tasks/task-15941.501%20-%20Handle-denied-organization-and-team-member-lists-without-displaying-stale-membership.md), [TASK-15941.534](../tasks/task-15941.534%20-%20Scope-the-mounted-assistant-picker-s-character-and-persona-catalogs-to-the-current-server.md)
3. Keep Watchlist actions attached to the selected workspace. Both rules and monitors could revert to a previous workspace. Clicking a stale rule supplied ids from different workspaces. [TASK-15941.511](../tasks/task-15941.511%20-%20Bind-Watchlist-rule-management-to-the-current-workspace.md), [TASK-15941.508](../tasks/task-15941.508%20-%20Keep-Watchlist-monitor-rows-scoped-to-the-latest-workspace-and-page.md)

## Browser verification

| Workflow | Observed result |
|---|---|
| Organization and team membership | Chromium ran two cases at /admin/orgs with synthetic HTTP. In each case an initial 200 populated member 301, a 403 left it visible and produced zero alerts, and Enter fetched 912 from the same expanded resource. Focus stayed on Refresh. Only the outer directory used the legacy array because of .332. |
| Watchlist monitor previews | On /watchlists?view=all&tab=monitors, Chromium requested previews 71 and 72 after closing A and opening B. B appeared first. Completing A replaced B’s visible candidate with A’s. A subsequent workspace switch loaded the correct monitor. |
| Watchlist monitor rows on a narrow screen | At 390 CSS pixels with a dark color-scheme preference, Chromium selected workspace B by keyboard. Requests carried ids 17 and 23. The heading stayed on B when the late A response replaced its monitor. No job ran. |
| Notes offline queue and reconnect | In Chromium, two notes were saved while the browser was offline. Only B remained in local storage, and after connectivity returned the intercepted API received only B. OpenAPI advertised Notes and the repository’s E2E connection-store hook controlled the online transition. Both notes were synthetic. |
| Splash keyboard dismissal with reduced motion | Chromium rendered the manual preview without a canvas under prefers-reduced-motion. Enter opened the preview and Enter to dismiss fired a second click on its underlying Preview button. |
| Splash preference on a successful-login event | After disabling the switch and reloading /settings/splash, the switch remained off. Dispatching the standard successful-login event still opened a visible splash dialog. This checked the registered WebUI listener with a synthetic event. |

The browser used Next.js from a disposable archive and intercepted backend HTTP. The organization role check used the actual Python request types. The other focused checks used Vitest and React Testing Library in the repository harness, including real stores, hooks or rendering code where indicated. Responses, providers and device grants were controlled. Passing characterization checks sometimes assert a reproduced failure state.

## Workflow coverage

The 32 entries include each named handoff, a splash and helper follow-up, and a separate check on the media route’s test fixture. `WEB` means `apps/tldw-frontend` and `UI` means `apps/packages/ui/src`. The [file manifest](webui-audit-6fb5d1cb-files.md) counts a shared file once.

### Administration and Watchlists

**Organization and team member-list denial and keyboard recovery**

Expand organization 17 or team 23. Load member 301, deny a focused keyboard refresh, then grant the next request and return member 912. Also test initial denial, reversed refreshes, canonical rows, role options and counts at 101. A 403 retained prior rows with zero alerts. An initial 403 showed the empty table. Enter retried the same resource, displayed only member 912 and retained focus in both panels. The older organization refresh could replace the latest rows. Viewer was offered on both panels, canonical Joined was blank, and expanded organizations had no access to later member or team pages. [TASK-15941.501](../tasks/task-15941.501%20-%20Handle-denied-organization-and-team-member-lists-without-displaying-stale-membership.md), [TASK-15941.502](../tasks/task-15941.502%20-%20Ignore-superseded-member-refreshes-in-expanded-organization-and-team-tables.md), [TASK-15941.503](../tasks/task-15941.503%20-%20Page-organization-members-and-teams-in-expanded-admin-rows.md), [TASK-15941.504](../tasks/task-15941.504%20-%20Match-administrator-membership-role-choices-to-the-API-contract.md), [TASK-15941.505](../tasks/task-15941.505%20-%20Render-canonical-membership-fields-in-organization-and-team-tables.md)

RTL 9 supplemental cases and 2 existing outer guard cases passed. Two Chromium cases recorded 200 → 403 → 200 and the same resource on all three calls. Four Pydantic request types rejected viewer and accepted all four supported literals. Controlled HTTP under a synthetic administrator. The outer directory used the supported legacy array so the nested checks could run despite .332. The nested records used the canonical formats. No live privileged mutation.

Traced `UI/components/Option/Admin/OrgsTeamsPage.tsx`, `UI/services/tldw/domains/admin.ts`, `tldw_Server_API/app/api/v1/endpoints/admin/admin_orgs.py`, `tldw_Server_API/app/api/v1/schemas/org_team_schemas.py`, `WEB/pages/admin/orgs.tsx`.

**Watchlists workspaces and container recovery**

Refuse and then retry the container index. Load 101 containers with the final one selected. Retry recovered the requested list and displayed its heading. A valid active id beyond page one was replaced, and only the first 100 options appeared. The workspace selector is the Watchlists container switcher. [TASK-15941.506](../tasks/task-15941.506%20-%20Make-every-Watchlist-workspace-reachable-from-the-container-selector.md)

Two focused RTL cases using controlled paginated responses. The actual FastAPI endpoint supports page, size and total. No standalone Workspaces tab exists. The dataset is synthetic.

Traced `UI/routes/option-watchlists.tsx`, `UI/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx`, `UI/store/watchlists.tsx`, `UI/services/watchlists.ts`, `tldw_Server_API/app/api/v1/endpoints/watchlists.py`, `WEB/pages/watchlists.tsx`.

**Watchlists rule management and filtering**

Switch from workspace 42 to 84, then settle B before A and toggle the displayed rule. Render 101 rules and inspect options and service requests. Rule 72 from A replaced B’s rule and the toggle sent the pair (workspace 84, rule 72) to the mock. Only page 1 of the 101-rule set was requested. Management and filters omitted the last rule. [TASK-15941.507](../tasks/task-15941.507%20-%20Expose-rules-beyond-the-first-page-in-Watchlist-management-and-filters.md), [TASK-15941.511](../tasks/task-15941.511%20-%20Bind-Watchlist-rule-management-to-the-current-workspace.md)

Two focused RTL scenarios and the real rules endpoint pagination contract. The existing AlertsTab baseline covers current-scope error and retry. Rules are managed inside Alerts. The recorded pair is a frontend call. No server-side state change was attempted.

Traced `UI/routes/option-watchlists.tsx`, `UI/components/Option/Watchlists/AlertsTab/AlertsTab.tsx`, `UI/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx`, `UI/store/watchlists.tsx`, `UI/services/watchlists.ts`, `tldw_Server_API/app/api/v1/endpoints/watchlists.py`.

**Watchlists monitors, details and preview**

Switch workspaces with monitor lists pending. Open preview A, close it, open B, resolve B then A. Separately reject the current preview, check keyboard recovery and confirm the ordinary monitor list’s existing retry behavior. The previous workspace’s monitors replaced B. A late preview replaced B’s candidates. A rejected preview showed empty copy with no retry, while the ordinary monitor list could retry and dialog close returned focus in the existing test. [TASK-15941.508](../tasks/task-15941.508%20-%20Keep-Watchlist-monitor-rows-scoped-to-the-latest-workspace-and-page.md), [TASK-15941.509](../tasks/task-15941.509%20-%20Prevent-an-earlier-monitor-preview-from-replacing-the-currently-open-preview.md), [TASK-15941.510](../tasks/task-15941.510%20-%20Show-monitor-preview-failures-with-a-keyboard-retry.md)

Three supplemental RTL scenarios and the original monitor/preview/advanced-detail controls. The four Watchlists RTL copies together ran 20 passing observations and controls. The six unchanged Watchlists suites ran 22 passing checks. Monitors is the user-facing name for jobs. Schedule execution and real providers were outside the fixture.

Traced `UI/routes/option-watchlists.tsx`, `UI/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx`, `UI/components/Option/Watchlists/JobsTab/JobsTab.tsx`, `UI/components/Option/Watchlists/JobsTab/JobPreviewModal.tsx`, `UI/store/watchlists.tsx`, `UI/services/watchlists.ts`, `UI/types/watchlists.ts`.


### Conversation, capture and media

**Composer preference with two mounted consumers**

Mount the real chat settings checkbox and two consumers of the production enabled-preference hook, then change the checkbox. Deliver a separate-window storage event to both consumers. In a third probe change the controlled server profile and restore window focus/visibility before reopening a consumer. Checkbox became true and raw local storage was 1, while the two same-document observers remained false. A native-style cross-document event reached both. After the separate-origin profile changed, both stayed false on reactivation; they had made exactly two initial reads, and remounting loaded true. [TASK-15941.403](../tasks/task-15941.403%20-%20Publish-WebUI-storage-changes-to-mounted-settings-consumers.md)

Three focused RTL cases, one passing same-origin event control and two failing live-sync expectations. The pinned hook’s 14 existing cases passed. Two production hook instances were mounted beside an actual settings control; the normal stock WebUI routes do not co-mount two full composer UIs and settings. The different-origin check changed a controlled profile without delivering a same-origin event; no extension browser or two physical browsing contexts were run.

Traced `WEB/pages/settings/chat.tsx:5-10`, `UI/components/Option/Settings/ChatSettings.tsx:488`, `UI/components/Chat/composer/settings/ComposerStyleSettings.tsx:78-85,101-116`, `UI/components/Chat/composer/hooks/useComposerEnabledPreference.ts:63-96,101-135`, `UI/components/Option/Playground/PlaygroundForm.tsx:611`, `UI/components/Sidepanel/Chat/form.tsx:350`, `UI/services/tldw/TldwApiClient.ts:1716-1757`.

**Speech recording microphone denial, permission recovery and release**

Click Start recording on the real RecordingStrip. Browser getUserMedia rejects once with NotAllowedError. Allow the next request, click Start again, then unmount the strip. The strip displayed 'Microphone access is blocked' with browser permission guidance, started no recorder and left ownership empty after denial. The second click started one recorder and acquired speech_playground ownership. Exit stopped one granted track and cleared ownership.

One focused RTL control passed using the production recorder hook and actual audio capture coordinator. The existing RecordingStrip and capture coordinator suites passed. Simulated only browser MediaRecorder, permission outcome and audio track. The OS prompt, actual microphone and remote transcription were not exercised. A grant kept pending until after exit is independently tracked by TASK-15941.103.

Traced `WEB/pages/stt.tsx:3`, `UI/components/Option/STT/SttPlaygroundPage.tsx:503`, `UI/components/Option/STT/RecordingStrip.tsx:36,93-125`, `UI/hooks/useAudioRecorder.ts:69-92,100-142,156-164`, `UI/audio/index.ts:1-3`, `UI/audio/audio-capture-session-coordinator.ts:27-52`.

**Quick Ingest preset switch during file submission followed by cancellation**

Seed one valid File in the real WebUI wizard, hold its direct submit pending, return through the actual stepper to Configure, choose Deep, close and confirm Cancel All, then deliver the late submission response. The captured file contained the ten bytes for audit file. Standard sent overwrite=false and processOnly=false. While processing, Deep was pressed in the UI and the same persisted session recorded overwrite=true and reviewBeforeStorage=true. Cancel All sent exactly one cancellation to qi-direct-owned with reason user_cancelled and zero known batch IDs. The late response left lifecycle cancelled, with one total submission. The direct transport controls exposed two additional late-response defects: a late batch acknowledgment reset the persisted lifecycle to processing and a late queue-full 429 sent a second upload to persistent /media/add. [TASK-15941.541](../tasks/task-15941.541%20-%20Keep-an-active-Quick-Ingest-session-s-saved-preset-consistent-with-its-submitted-file.md)

One focused case passed its cancellation assertions and measured the incorrect stored configuration. The existing wizard session, preset selector, stepper, and legacy cancellation tests all passed. Both production transport checks subsequently failed their cancellation expectations; 31 original direct-client tests passed. The actual stepper, selector, providers, persisted session and cancel handlers ran. The queue and progress views were supplied by the existing fixture; a controlled direct submit received the real file payload but did not transfer network bytes or use a live SSE server. The continuation’s originally named useIngestPresets hook belongs to the legacy modal; the WebUI shell launches the wizard. In the transport follow-up, only the HTTP boundary was controlled.

Traced `UI/components/Layouts/QuickIngestButton.tsx:15-18,373`, `UI/components/Common/hooks/useIngestPresets.tsx:35`, `UI/components/Common/QuickIngestModal.tsx:202`, `UI/components/Common/QuickIngest/IngestWizardStepper.tsx:76-98,114-117`, `UI/components/Common/QuickIngest/WizardConfigureStep.tsx:511-519`, `UI/components/Common/QuickIngest/IngestWizardContext.tsx:222-228,244-264`, `UI/components/Common/QuickIngest/presets.ts:29-64`, `UI/components/Common/QuickIngestWizardModal.tsx:563-573,598-615,790-817,1395-1407,1429-1450,1503-1518,1532-1555,1750-1766`.

**Character avatar replacement and editor exit**

Use the real upload handler and a controlled FileReader. Clear an existing preview, choose a valid local replacement and select URL before the reader finishes. In a second case exit the field before the reader resolves. The selected URL mode reverted to upload when the previous read finished. After unmount, the pending read still invoked onChange once. [TASK-15941.542](../tasks/task-15941.542%20-%20Invalidate-pending-character-avatar-reads-when-the-mode-changes-or-the-editor-closes.md)

Two focused expectations failed. The existing AvatarField design-system suite passed. Used a real React field and Ant Design upload controls, a controlled form owner, and deterministic delayed browser file reads. No character was saved and no server state was changed.

Traced `WEB/pages/characters.tsx:3`, `UI/components/Option/Characters/CharacterEditorForm.tsx:624-647,1026`, `UI/components/Option/Characters/AvatarField.tsx:101-109,118-189,192-199,303-325,345-362`.

**Media analysis completes after the selected record changes**

Start Generate Analysis on record 42, hold the stream, replace the modal’s selected-record props with 43, then release the old result. Independently exercise the real route's 30-second stale-selection recovery with a 404 for the first item and a surviving second item. The obsolete stream remained live. Completion emitted A-only analysis to the active viewer callback once, wrote only /api/v1/media/42, and closed once on a successful save response. The parent route’s stale-selection recovery selected the second item after the first disappeared. Ordinary URL query changes do not independently switch an already-selected item. [TASK-15941.543](../tasks/task-15941.543%20-%20Associate-generated-analysis-and-dialog-completion-with-the-selected-media-record.md)

One focused stale-completion regression failed. Existing modal cancellation and streaming suites passed. A corrected disposable copy of the canonical stage-13 parent test passed the auto-switch case. The modal test drove the actual prop boundary using a successful controlled PUT; the route selection control separately exercised a 404 on the original record. No live server persisted a write or verified a closed B dialog after a 404. A separate frozen stage-13 fixture problem is disclosed under verification below.

Traced `WEB/pages/media.tsx:3`, `UI/components/Review/ViewMediaPage.tsx:70,333-337,1761-1765`, `UI/components/Review/hooks/useMediaNavigationState.ts:215-221,325-375,400-406`, `UI/components/Media/ContentViewer.tsx:1952-1967`, `UI/components/Media/hooks/useContentViewerModals.tsx:235,285-300`, `UI/components/Media/hooks/useContentEditState.tsx:145-149,195-203,221-230`, `UI/components/Media/AnalysisModal.tsx:140-182,267-296,364-413,420-466`.

**VN asset pack selection after later-list selection and external deletion**

Load 32 packs, click the 32nd visible row and check its selected state and detail request. Remove it from the controlled server listing, unmount and reopen the workbench. All 32 were available in one flat list. Pack 32 acquired aria-pressed and loaded its detail request. The new list contained 31, selected the first surviving pack and omitted 32. Exactly two pack listings were requested. There were no Next page or Delete pack controls to exercise.

One focused workbench case passed; both existing VN component suites passed. The API exposes deletion and an unpaginated list, while the WebUI workbench exposes pack selection and creation. Removal was simulated in the next server response and observed on remount. No native paging action, in-place Delete, or automatic live refresh is implemented. These controls do not constitute a reproduction of an in-place selection bug.

Traced `WEB/pages/vn-assets.tsx:3`, `WEB/components/vn-assets/PackList.tsx:5-35`, `WEB/components/vn-assets/VNAssetsWorkbench.tsx:89-115,118-155,173-175,316-322`, `WEB/lib/api/vnAssets.ts:30-47`, `tldw_Server_API/app/api/v1/endpoints/vn_assets.py:701-705,731-738`.

**Agent approval keyboard focus after resolution**

Render the real ApprovalBanner with real approval actions and a parent matching the successful route removal. Focus Approve and press Enter. Repeat with two pending rows and again with one remaining. Removing the focused row moved document.activeElement to BODY despite another Approve action or an enabled chat input being present. Both dispositions tested were individual grants. No native tool ran. [TASK-15941.544](../tasks/task-15941.544%20-%20Restore-keyboard-focus-when-an-agent-approval-row-disappears.md)

Two focused keyboard expectations failed in RTL, one per remaining-count state. The native agent loop and parent were controlled; the route removes rows only with an active agentRef. TASK-15941.115 documents the stock WebUI native bridge limitation. A native extension installation, actual approval execution, and screen-reader announcements were not exercised; Reject is an acceptance case for the shared removal path.

Traced `WEB/pages/chat/agent.tsx:3`, `UI/routes/sidepanel-agent.tsx:66,342-364,374-389,416-429,690-718`, `UI/components/Agent/ApprovalBanner.tsx:205-237,329-386`.

**Quick Ingest cancellation reaches the real direct file-upload client**

Drive a 10-byte file through the actual wizard, production start/submit/cancel functions and direct client. Hold the multipart job request at its HTTP boundary, select Deep, close, confirm Cancel All, hide the session as the shell does and wait for the client to settle. Run isolated variants returning an accepted batch and a queue-full 429 after cancellation. Late acceptance yielded one backend cancellation for the newly assigned batch and one upload, but its tracking notification set the saved session back to processing. A late queue-full 429 produced two POST uploads: the initial /api/v1/media/ingest/jobs and then the same file to the persistent /api/v1/media/add endpoint after cancellation. The direct result was ok while the saved session still said cancelled. [TASK-15941.545](../tasks/task-15941.545%20-%20Keep-canceled-Quick-Ingest-sessions-terminal-when-upload-tracking-arrives-late.md), [TASK-15941.546](../tasks/task-15941.546%20-%20Stop-canceled-Quick-Ingest-uploads-before-the-queue-full-persistent-fallback.md)

The two focused transport expectations each failed under isolated Vitest runs with the production close/hidden behavior. The existing quick-ingest-batch suite passed 31/31, including an uncancelled queue-full fallback. The browser File and provider/handler stack ran through bgUpload/bgRequest. HTTP responses were explicitly controlled; no actual backend accepted or persisted a file. The late-success branch proved one request to cancel the new batch, without testing whether a real server complied.

Traced `UI/components/Layouts/QuickIngestButton.tsx:125-135,372-377`, `UI/components/Common/QuickIngestWizardModal.tsx:1429-1449,1503-1518,1532-1555,1774-1778`, `UI/store/quick-ingest-session.ts:664-676`, `UI/services/tldw/quick-ingest-batch.ts:1048-1095,1107-1125,1216-1267`, `UI/services/tldw/ingest-jobs-orchestrator.ts:279-289`, `UI/services/tldw/quick-ingest-fallback.ts:41-47`, `tldw_Server_API/app/api/v1/endpoints/media/add.py:26-39,47-63`.


### Knowledge, notes, reading and presentation

**AttachedFiles removal and Knowledge thread retry**

Keyboard-remove B from two attached files in the chat Knowledge panel. Separately, start processing B, remove the already-attached A, then release B. In /knowledge/thread/[threadId], exercise a transient retry, a terminal failure, and out-of-order thread loads. Removal updates the uploaded-file and context arrays for only the selected id. The late B completion retains B and leaves A removed. A transient Knowledge permalink retries the same thread, a terminal response stops retries, and late request A cannot replace B. The shared context attachment component is mounted by the chat composer and extension sidepanel. The standalone thread route mounts KnowledgeQA and has no file-removal control. No independent defect.

2/2 new RTL cases and 4/4 selected canonical route/provider cases passed. The thread matcher intentionally excludes 33 other tests. AttachedFiles.tsx:88–109, ContextTab.tsx:161–166, PlaygroundForm.tsx:5402–5422, useFileUpload.ts:63–80,102–105, sidepanel form.tsx:1883–1891, KnowledgeQA/index.tsx:205–276 and KnowledgeQAProvider.tsx:2781–2820,2881–2889. File processing and thread transport used controlled promises or existing mocks. The standalone Knowledge route and chat pane are distinct, so a simultaneous combined control does not exist there. No extension browser or live backend run.

Traced `WEB/pages/knowledge/thread/[threadId].tsx`, `UI/routes/option-knowledge.tsx`, `UI/components/Option/KnowledgeQA/index.tsx`, `UI/components/Option/KnowledgeQA/KnowledgeQAProvider.tsx`, `UI/components/Option/KnowledgeQA/__tests__/KnowledgeQA.golden-layout.test.tsx`, `UI/components/Option/KnowledgeQA/__tests__/KnowledgeQAProvider.history.test.tsx`, `UI/components/Option/Playground/PlaygroundForm.tsx`, `UI/components/Option/Playground/PlaygroundKnowledgeSection.tsx`, `UI/components/Sidepanel/Chat/form.tsx`, `UI/components/Knowledge/KnowledgePanel.tsx`, `UI/components/Knowledge/ContextTab/ContextTab.tsx`, `UI/components/Knowledge/ContextTab/AttachedFiles.tsx`, `UI/hooks/chat/useFileUpload.ts`.

**NotesEditorHeader failed save, focus, and consecutive offline drafts**

With a new note, focus Save & new and reject the pending POST. Retry successfully. In a separate single profile, take Notes offline, Save & new for A, save a second note B, remount online and inspect replay. An online failure preserved the editable title/body and action focus. One retry succeeded and focused a blank title. Offline Save & new focused the title but restored A into the new editor. Saving B then left exactly one queue entry containing B. Reconnection posted B once and never posted A. Add to the open offline draft task TASK-12446.10 alongside its account-scoping case. [TASK-12446.10](../tasks/task-12446.10%20-%20Implement-notes-PR-10-import-export-and-offline-draft-sync.md)

2/2 new RTL cases, 6/6 canonical header tests, 3/3 canonical offline tests passed. Real NotesManagerPage, store and localStorage with deferred background API mocks. NotesEditorHeader.tsx:499–540, NotesManagerPage.tsx:263–266,838–846, useNotesEditorState.tsx:240–252,309–319,888–905,1063–1096,1787–1795. One browser origin and actor, no live account switching. The observed data loss is independent of the previously reported cross-profile queue ownership.

Traced `WEB/pages/notes.tsx`, `UI/components/Notes/NotesEditorHeader.tsx`, `UI/components/Notes/NotesManagerPage.tsx`, `UI/components/Notes/hooks/useNotesEditorState.tsx`, `UI/components/Notes/notes-manager-utils.ts`, `UI/components/Notes/__tests__/NotesEditorHeader.stage2.touch-layout.test.tsx`, `UI/components/Notes/__tests__/NotesManagerPage.stage41.offline-drafting-sync.test.tsx`.

**Sources index denied response and retry**

Render /sources while connected with capability present, reject the actual Query hook’s deferred list request with HTTP 403, activate Try again and resolve the next request with one labeled source. Also run the unsupported-capability regression. The index showed permission denial and HTTP 403 diagnostics, hid the true-empty state, and showed the recovered row after exactly one retry. Detail-page defect .220 concerns a different branch. The canonical unsupported-capability test separately requires an obsolete third text string; the actual badge and heading are already correctly asserted by neighboring lines. [TASK-15941.522](../tasks/task-15941.522%20-%20Remove-the-obsolete-unavailable-state-assertion-from-the-Sources-index-suite.md)

1/1 new RTL case passed. The unchanged canonical SourcesWorkspacePage suite passed 6/7. Removing only its obsolete check in an archive-only copy passed all 7/7. SourcesWorkspacePage.tsx:26–40,81–130, SourcesAvailabilityGate.tsx:29–55, capability-state.ts:119,139–149,168–178, SourcesWorkspacePage.test.tsx:171–192. The endpoint response was mocked at the API-client method. The real TanStack query, list component, capability gate, recovery controls and diagnostics rendered. Production denied behavior passed.

Traced `WEB/pages/sources.tsx`, `UI/components/Option/Sources/index.tsx`, `UI/components/Option/Sources/SourcesWorkspacePage.tsx`, `UI/components/Option/Sources/SourcesAvailabilityGate.tsx`, `UI/components/Option/Sources/__tests__/SourcesWorkspacePage.test.tsx`, `UI/components/ui/state/capability-state.ts`, `UI/components/ui/state/StatePanel.tsx`, `UI/components/ui/state/RecoveryCallout.tsx`, `UI/hooks/use-ingestion-sources.ts`, `UI/services/tldw/domains/collections.ts`.

**DocumentWorkspaceErrorBoundary retry for the same document**

Select document 91 on page 4 in the real document store. Let a child throw during render, make that same child healthy, and activate Try again. The named fallback appeared. Retry cleared the boundary error and remounted the child with document 91 and page 4. The selected document and location survived. The boundary is mounted in both desktop and mobile page layouts. No independent defect.

1/1 new RTL same-document test and 1/1 canonical fallback test passed. DocumentWorkspaceErrorBoundary.tsx:31–54,69–109, DocumentWorkspacePage.tsx:526–545,1034–1093,1099–1220, store/document-workspace.ts:61–75. Simulated reversible React child-render exception in JSDOM. Blob/network reload and annotation/progress persistence have separate owners (.213–.219); a render-boundary retry does not repair a corrupted file.

Traced `WEB/pages/document-workspace.tsx`, `UI/components/DocumentWorkspace/DocumentWorkspacePage.tsx`, `UI/components/DocumentWorkspace/DocumentWorkspaceErrorBoundary.tsx`, `UI/components/DocumentWorkspace/DocumentViewer/index.tsx`, `UI/store/document-workspace.ts`, `UI/components/DocumentWorkspace/__tests__/DocumentWorkspaceErrorBoundary.design-system.test.tsx`.

**HighlightCard keyboard actions after paging**

Open the Highlights tab from the normal Reading List default, press Enter on page 2 in a 21-highlight result set, then use Enter on View Article and Space on Edit. Separately use keyboard Delete and confirm the only highlight on page 2. View Article opened the real drawer for article B, and Edit selected highlight h21. Confirmed deletion also targeted h21. After successful refetch with 20 highlights remaining, HighlightsList stayed on page 2, showed “No highlights yet” and removed pagination. The user cannot get back to the 20 highlights through the page controls. Separate from .210’s request fan-out and partial failures. [TASK-15941.521](../tasks/task-15941.521%20-%20Clamp-the-highlights-page-after-deleting-its-last-row.md)

2/2 new RTL cases and 2/2 canonical HighlightCard tests passed. Used real tabs, Ant Design controls, store, card, query, editor and article drawer, with controlled client data. HighlightCard.tsx:65–96, HighlightsList.tsx:127–137,164–177,259–274,321–353, ReadingItemsList.tsx:1175 and store/collections.tsx:406–415,546–563. Keyboard events were exercised in JSDOM. Browser visual focus, pointer layout and screen-reader announcement timing remain unmeasured.

Traced `WEB/pages/collections.tsx`, `WEB/pages/reading.tsx`, `UI/components/Option/Collections/index.tsx`, `UI/components/Option/Collections/Highlights/HighlightCard.tsx`, `UI/components/Option/Collections/Highlights/HighlightsList.tsx`, `UI/components/Option/Collections/Highlights/__tests__/HighlightCard.test.tsx`, `UI/components/Option/Collections/ReadingList/ReadingItemsList.tsx`, `UI/components/Option/Collections/ReadingList/ReadingItemDetail.tsx`, `UI/store/collections.tsx`, `tldw_Server_API/app/api/v1/endpoints/reading_highlights.py`.

**PresentationStudio MediaRail during an active project change**

Start loading presentation A, switch the same mounted page to project B, finish B first, then either resolve or reject A. Inspect the real media rail and project store. Both schedules left the active project and slide at B. A’s late success changed no title or status, and A’s late rejection produced no B error. The rail displayed slide readiness, media statuses and autosave metadata, with zero actionable buttons. The slide editor changes draft fields. The extension start panel can seed a new presentation. The requested rail replacement action is absent. No independent defect and no recurrence of .201 was observed in these load-only cases.

2/2 deferred success/rejection RTL cases and 10/10 canonical PresentationStudioPage tests passed. PresentationStudioPage.tsx:147–187, ProjectWorkspace.tsx:19–24, MediaRail.tsx:15–32,44–85,183–200, SlideEditorPane.tsx:65–99,228–250 and store/presentation-studio.tsx:547–587. Mocked API loading only. No generated media, provider jobs, persisted edits or live backend. Existing .201 covers an in-flight autosave losing subsequent edits and is outside this read-only rail path.

Traced `WEB/pages/presentation-studio/[projectId].tsx`, `UI/components/Option/PresentationStudio/PresentationStudioPage.tsx`, `UI/components/Option/PresentationStudio/ProjectWorkspace.tsx`, `UI/components/Option/PresentationStudio/MediaRail.tsx`, `UI/components/Option/PresentationStudio/SlideEditorPane.tsx`, `UI/components/Option/PresentationStudio/ExtensionStartPanel.tsx`, `UI/store/presentation-studio.tsx`, `UI/components/Option/PresentationStudio/__tests__/PresentationStudioPage.test.tsx`.


### Study, writing and shared controls

**FlashcardsManager selection after a deck disappears**

Enter Review from Quiz 21 / attempt 88 with deck 4 selected. Replace the loaded non-workspace deck list [4, 9] with [9], then activate Test With Quiz. Review still received 4, and the outgoing Quiz URL included deck_id=4, start_quiz_id=21 and source_attempt_id=88. Review also uses the selected ID for due, counts and analytics queries. The separate Scheduler selection logic does reconcile a removed ID. [TASK-15941.531](../tasks/task-15941.531%20-%20Clear-a-confirmed-deleted-flashcard-deck-from-Review-and-its-quiz-handoff.md)

The deck-deletion fixture exercised the actual manager with its ordinary route, mounted child spies and a refetched short list. FlashcardsManager.consistency passed 29/29 and SchedulerTab passed 2/2. The mounted WebUI exposes creation and update for decks. The deletion was represented by the post-delete list refresh, corresponding to the versioned backend soft delete. The test did not perform an HTTP deletion. The list defaults to 100 and has workspace visibility filters. Absence from a full first page alone cannot establish deletion. This differs from rating submission in TASK-15941.226.

Traced `UI/components/Flashcards/FlashcardsManager.tsx`, `UI/components/Flashcards/tabs/ReviewTab.tsx`, `UI/components/Flashcards/tabs/SchedulerTab.tsx`, `UI/components/Flashcards/hooks/useFlashcardQueries.ts`, `UI/services/flashcards.ts`, `tldw_Server_API/app/api/v1/endpoints/flashcards.py`, `UI/components/Flashcards/__tests__/FlashcardsManager.consistency.test.tsx`, `UI/components/Flashcards/tabs/__tests__/SchedulerTab.test.tsx`.

**AddColumnModal invalid input and focus return**

Use Enter to open Add Column. Submit pRICE with existing column Price, cancel with Enter, and separately submit three spaces. Validate the resulting empty name against the pinned Python content-update schema. A case-insensitive duplicate showed its field error, kept pRICE and left the callback untouched. Keyboard Cancel returned focus to the opener. Three spaces passed form validation and produced a successful callback with name equal to an empty string. The Python model rejected columns[0].name with string_too_short. [TASK-15941.532](../tasks/task-15941.532%20-%20Reject-a-blank-normalized-name-before-adding-a-Data-Tables-column.md)

The column-form fixture used the real Ant Design modal and form with a stateful caller matching both mounted table components. In JSDOM the fixture delivered the CSS animation-end event for modal exit. The contract check used the Python DataTableContentUpdateRequest model. TablePreview.product-state passed 2/2. DataTablesPage.golden-path failed 2/2 because its router mock omits useLocation, already TASK-15941.234. The focus check exercised keyboard behavior in JSDOM with the exit animation completed explicitly. No HTTP request or browser paint was used.

Traced `UI/components/Option/DataTables/AddColumnModal.tsx`, `UI/components/Option/DataTables/TablePreview.tsx`, `UI/components/Option/DataTables/EditableDataTable.tsx`, `UI/store/data-tables.tsx`, `tldw_Server_API/app/api/v1/schemas/data_tables_schemas.py`, `tldw_Server_API/app/api/v1/endpoints/data_tables.py`, `UI/components/Option/DataTables/__tests__/TablePreview.product-state.test.tsx`, `UI/components/Option/DataTables/__tests__/DataTablesPage.golden-path.test.tsx`, `UI/services/tldw/data-tables.ts`.

**Writing Playground Agent navigation during a pending suggestion**

Send a Quick question, switch to Planning before the deferred completion resolves, then release it. In a separate case, leave while the manuscript context read is pending, then complete that read. The response to the Quick question appeared in Planning after its transcript had already cleared. In the second case sendMessage was invoked once after unmount. The mounted Agent uses the non-streaming completion path with stream set to false. [TASK-15941.533](../tasks/task-15941.533%20-%20Discard-obsolete-Writing-Agent-submissions-when-leaving-the-tab-or-changing-mode.md)

Both regressions reproduced on the real Agent tab using deferred manuscript and chat service calls. WritingPlayground.inspector-tabs passed 10/10. The actual caller consumes a single completion. Provider network traffic and provider-side cancellation were not exercised. This concerns Agent submissions, separate from unsaved editor drafts in TASK-15941.231 and manuscript list response decoding in TASK-15941.405.

Traced `UI/components/Option/WritingPlayground/AIAgentTab.tsx`, `UI/components/Option/WritingPlayground/index.tsx`, `UI/services/tldw/TldwChat.ts`, `tldw_Server_API/app/api/v1/endpoints/chat.py`, `UI/components/Option/WritingPlayground/__tests__/WritingPlayground.inspector-tabs.test.tsx`.

**Chat assistant selection after changing servers**

Mount the picker against A, defer its character or persona list, switch the simulated active origin to B and issue the production tldw:config-updated event and a storage notification. Keep the picker mounted, finish A, and select the result. The mounted picker issued one catalog call for the tested resource. Both A1 (character) and PA1 (persona) remained visible and were passed to setSelectedAssistant after the switch. Neither independent fixture fetched the B catalog. [TASK-15941.534](../tasks/task-15941.534%20-%20Scope-the-mounted-assistant-picker-s-character-and-persona-catalogs-to-the-current-server.md)

Two RTL cases used the real picker and the selection callback used by its normal composer entry. Existing AssistantSelect.behavior and AssistantSelect.tabs passed 26/26. Transport, origin state and persistence were mocked. Disk persistence or later network transmission was not observed. TASK-15941.107 covers model catalogs, and TASK-15941.303 covers the shared QueryClient. The assistant picker instead owns the character and persona arrays in local component state.

Traced `UI/components/Common/AssistantSelect.tsx`, `UI/components/Option/Playground/ComposerToolbar.tsx`, `UI/components/Option/Settings/tldw.tsx`, `UI/services/tldw/TldwApiClient.ts`, `UI/hooks/useSelectedAssistant.ts`, `UI/components/Common/__tests__/AssistantSelect.behavior.test.tsx`, `UI/components/Common/__tests__/AssistantSelect.tabs.test.tsx`.

**DictionaryStatsModal initial activity error and keyboard pagination**

Use Enter on the directory row’s Statistics control with a successful count response but failed initial activity request. In a separate populated modal, activate Next using Enter, reject page two, then retry with Enter. On initial activity failure the modal asserted “No transformation activity recorded yet.” and showed no retry. With page one already present, the failed page-two request displayed its error and kept page 1 of 2. A second keyboard activation retried exactly the same limit/offset and opened page 2 of 2. [TASK-15941.535](../tasks/task-15941.535%20-%20Show-a-retryable-error-when-initial-dictionary-activity-fails-to-load.md)

The initial-load case mounted DictionariesManager and its real dialog. The pagination case mounted the populated dialog and verified both requests used limit 10, offset 10. Existing Manager.statsStage1 passed 2/2. The two dictionary endpoints were mocked. This issue covers initial activity availability, separate from the unfiltered entry-list duplication in TASK-15941.230.

Traced `UI/components/Option/Dictionaries/components/useDictionaryRowActions.ts`, `UI/components/Option/Dictionaries/DictionaryStatsModal.tsx`, `UI/components/Option/Dictionaries/Manager.tsx`, `UI/services/tldw/TldwApiClient.ts`, `tldw_Server_API/app/api/v1/endpoints/chat_dictionaries.py`, `UI/components/Option/Dictionaries/__tests__/Manager.statsStage1.test.tsx`.

**EvaluationsPage error and keyboard behavior with a populated definition**

Open the Evaluations tab with a 403 list response. Render a populated definition, press ArrowRight then Enter on the active navigation tab, then compare Enter and a click on the definition itself. The 403 displayed “Unable to load evaluations”. The real top-level tab control requested ?tab=runs. The definition card had no interactive role and a tab index of -1. Sending Enter to it selected nothing; a pointer click selected evaluation-fixture. [TASK-15941.229](../tasks/task-15941.229%20-%20Give-evaluation-and-run-selection-independent-keyboard-controls.md)

The page-level fixture mounted the actual page, Ant Design tab list and EvaluationsTab with mocked router, query, sibling panels and store. A separate fixture exercised the list panel. Existing recipe-tab and empty-state suites passed 4/4. Router navigation and the store setter were observed at their boundaries. This supplies direct page-level evidence for TASK-15941.229. TASK-15941.228 concerns pagination.

Traced `UI/components/Option/Evaluations/EvaluationsPage.tsx`, `UI/components/Option/Evaluations/tabs/EvaluationsTab.tsx`, `UI/components/Option/Evaluations/components/EvaluationRecoveryCallout.tsx`, `UI/components/Option/Evaluations/__tests__/EvaluationsPage.recipe-tab.test.tsx`, `UI/components/Option/Evaluations/tabs/__tests__/EvaluationsTab.empty-state.test.tsx`.

**QuizMarkdown rich content and keyboard links in quiz results**

Render an attempt explanation with a heading, emphasis, table, image alt text and a reference. Tab to its link and press Enter. Also use Enter on View Details in a populated two-question ResultsTab attempt. The shared renderer exposed a semantic heading and table, emphasis, a lazy image with alt text and a native new-tab link with noopener noreferrer. Tab reached the link and Enter activated it. The mounted Results dialog showed the Markdown explanation and its link accepted Enter.

The Markdown fixture used the actual Markdown parser and JSDOM keyboard events. The quiz fixture exercised the actual ResultsTab drill-down with a populated saved attempt. Existing QuizMarkdown passed 2/2. The click observer prevented external navigation. External content loading, screen-reader output and browser pixel rendering were outside this test. Quiz timer behavior belongs to TASK-15941.227.

Traced `UI/components/Quiz/components/QuizMarkdown.tsx`, `UI/components/Common/MarkdownErrorBoundary.tsx`, `UI/components/Quiz/tabs/TakeQuizTab.tsx`, `UI/components/Quiz/tabs/ResultsTab.tsx`, `UI/components/Quiz/components/__tests__/QuizMarkdown.test.tsx`, `UI/components/Quiz/tabs/__tests__/ResultsTab.details.test.tsx`.


### Startup splash and rendering helpers

**Splash settings, reduced-motion preview, skip, replay and automatic completion**

From /settings/splash, filter by minimal_fade and open its Preview, then skip with Escape and reopen the same row. Exercise a 1-second chosen duration, reduced motion at entry, pointer dismissal, random preview with one checked card and named preview of an unchecked card. Reduced motion produced ASCII art and static text with no canvas or hint animation. Shift kept the dialog fully visible. Escape began one 300 ms fade. Reopening the row started a fresh preview: opacity was 1 at 999 ms, 0 at 1,000 ms, and the dialog was absent at 1,300 ms. Click dismissed the random preview. The same row remained manually previewable after Disable all. The UI provides Preview again for replay and click/keypress for skip.

2 new mounted settings cases cover this workflow. The 5 existing overlay cases also check rapid click+key triggers the completion callback once, pointer release at fade start, static rendering and themed styles. Settings control, actual named card and overlay were mounted with controlled store, translation fallback, matchMedia and clock. Source branches: settings 98–140,201–214,229–245,288–316; overlay 19–47,49–70,83–96; ASCII overlay 75,89–93. Both Chromium cases passed on /settings/splash. With emulated reduced motion, a manual Preview displayed zero canvases. The per-millisecond finish assertions and static text styles used JSDOM; Chromium independently checked the manually opened reduced-motion route. Physical screen-reader output, high-DPI pixel fidelity and switching the OS preference mid-preview were outside this pass.

Traced `WEB/pages/settings/splash.tsx`, `UI/components/Layouts/settings-nav-config.ts`, `UI/components/Option/Settings/splash.tsx`, `UI/components/Common/SplashScreen/SplashOverlay.tsx`, `UI/components/Common/SplashScreen/AsciiArtOverlay.tsx`, `UI/components/Common/SplashScreen/engine/useAnimationFrame.ts`, `UI/data/splash-cards.ts`, `UI/data/splash-ascii-art.ts`, `UI/data/splash-messages.ts`, `UI/services/settings/ui-settings.ts`, `UI/components/Common/SplashScreen/__tests__/stage5-overlay-behavior.test.tsx`, `UI/data/__tests__/splash-card-selection.test.ts`.

**Successful login with a disabled splash preference or no allowed cards**

Turn the login switch off, or choose Disable all, then emit the actual successful-login event through the mounted WebUI AppProviders. Repeat each with genuine Web storage, previously persisted values and a fresh app mount. All four combinations displayed one splash dialog. The fresh mounts read back true for disabled and [] for enabled cards. Disable all displayed a warning and disabled random preview, while the post-login chooser still drew from the canonical pool. Credential and magic-link success emit the same forced event, as does explicitly successful single-user connection. The self-host /login wrapper redirects to /settings/tldw and hosted /login mounts these settings. [TASK-15941.551](../tasks/task-15941.551%20-%20Honor-saved-splash-preferences-when-login-succeeds.md)

4 new cases: 2 mounted settings interaction cases and 2 fresh-mount integration cases using the production registry, Web storage shim, settings hook, WebUI AppProviders, splash hook, login emitter and overlay. The 8 existing splash-hook cases, 4 shared-shell cases, 2 auth service cases and 3 single-user auth helper cases support the wiring. No backend credentials are needed to dispatch the scoped event in these integration cases. Chromium also persisted the disabled switch, reloaded /settings/splash and observed a dialog after the standard synthetic successful-login event. The fresh-mount cases isolate forced login and empty-list fallback from same-tab storage propagation. No live identity provider, browser extension host, token refresh, real server sign-in or logout was run.

Traced `WEB/pages/login.tsx`, `WEB/pages/_app.tsx`, `WEB/components/AppProviders.tsx`, `WEB/hooks/useAuth.tsx`, `UI/components/Option/Settings/tldw.tsx`, `UI/services/tldw/TldwAuth.ts`, `UI/services/splash-auth.ts`, `UI/services/splash-events.ts`, `UI/entries/shared/AppShell.tsx`, `UI/components/Option/Settings/splash.tsx`, `UI/hooks/useSplashScreen.ts`, `UI/data/splash-cards.ts`, `UI/services/settings/ui-settings.ts`, `UI/hooks/__tests__/useSplashScreen.test.tsx`, `UI/entries/shared/__tests__/app-shell.splash.test.tsx`, `UI/services/__tests__/splash-auth.test.ts`, `UI/services/__tests__/tldw-auth.splash-event.test.ts`.

**Change the splash card whitelist without remounting the WebUI**

Persist only minimal_fade, mount the provider and settings, remove that card, enable only text_explosion, then inspect random preview and the next successful-login selection in the same mount. The form and production settings registry held only text_explosion. The form’s random-preview operation received [text_explosion], then the mounted login shell received [minimal_fade]. TASK-15941.403 already covers change publication between mounted settings consumers. [TASK-15941.403](../tasks/task-15941.403%20-%20Publish-WebUI-storage-changes-to-mounted-settings-consumers.md)

1 new integration case uses the real settings registry, storage shim, useSetting, settings form, WebUI AppProviders and successful-login dispatcher. A spy forwards to the original random selection function and records the list supplied to each invocation. The selections each contained one item. This specifically tests one-origin, same-tab updates. Cross-tab, profile storage and extension storage delivery are covered separately by the storage task.

Traced `UI/components/Option/Settings/splash.tsx`, `UI/hooks/useSplashScreen.ts`, `UI/hooks/useSetting.ts`, `UI/services/settings/registry.ts`, `UI/services/settings/ui-settings.ts`, `WEB/extension/shims/plasmo-storage-hook.tsx`, `WEB/extension/shims/plasmo-storage.ts`, `WEB/components/AppProviders.tsx`, `UI/data/splash-cards.ts`.

**Keyboard dismissal and the foreground control**

Click Preview random enabled and press Enter to dismiss the resulting overlay. Also open the automatic overlay over a focused settings search, then type x using user-event. After manual preview the foreground dialog did not take focus. Its underlying trigger remained active: Enter ran the original random-card selector a second time while it started the dismissal fade. In the second case the input remained focused; x both dismissed the dialog and changed minimal_fade to minimal_fadex. [TASK-15941.552](../tasks/task-15941.552%20-%20Consume-splash-dismissal-keys-before-they-activate-background-controls.md)

2 new RTL user-event cases with the actual settings controls and overlay. The manual case counts an original selector call (1 before Enter, 2 after); the automatic case inspects the current DOM focus, edited input value and dialog opacity. The existing rapid-dismiss case checks only callback counts. In real Chromium with reduced motion, Enter opened the named Preview and Enter to dismiss activated the same underlying preview button a second time (2 counted clicks). The input-edit case sends the successful-login event while the settings search is focused in JSDOM. The directly reachable manual Preview button case was independently verified in Chromium. No screen-reader session was run.

Traced `UI/components/Option/Settings/splash.tsx`, `WEB/components/AppProviders.tsx`, `UI/components/Common/SplashScreen/SplashOverlay.tsx`, `UI/components/Common/SplashScreen/AsciiArtOverlay.tsx`, `UI/components/Common/SplashScreen/__tests__/stage5-overlay-behavior.test.tsx`.

**Resize the running canonical minimal_fade effect**

Mount the real SplashCanvas for the registered minimal_fade card; advance its actual lazy-loaded Typewriter effect, resize its parent from 800×480 to 320×800 and inspect the next draw at the same completed-text state. The canvas surface and host clear became 320×800, but Typewriter immediately painted an 800×480 background and rendered all 36 non-space glyphs at the landscape coordinates. The row stayed at y=241.5; it ranged from x=180 to 600 and 25 of 36 glyph origins were outside the 320-pixel width. Unmount canceled the next animation frame. [TASK-15941.553](../tasks/task-15941.553%20-%20Resize-the-running-splash-effect-with-its-canvas.md)

1 new focused RTL test using the real effect, effect registry, frame hook and grid. A controlled clock drives requestAnimationFrame; a recording 2D context and measured parent supply dimensions. One canonical resize-sensitive effect was exercised through the canvas lifecycle. No real GPU, device orientation sensor, browser screenshot or pixel diff was used; the recorded out-of-surface draw requests are deterministic.

Traced `UI/components/Option/Settings/splash.tsx`, `UI/data/splash-cards.ts`, `UI/components/Common/SplashScreen/SplashOverlay.tsx`, `UI/components/Common/SplashScreen/SplashCanvas.tsx`, `UI/components/Common/SplashScreen/engine/registry.ts`, `UI/components/Common/SplashScreen/engine/types.ts`, `UI/components/Common/SplashScreen/engine/useAnimationFrame.ts`, `UI/components/Common/SplashScreen/effects/classic/Typewriter.ts`, `UI/components/Common/SplashScreen/engine/CharGrid.ts`.

**Representative splash effect implementations, reusable transformations and remaining registry coverage**

Render a clipped and centered colored string, advance a particle in milliseconds through projection, expiry and reuse, and convert Rich styles consumed by TerminalBoot. Run the canonical effect/config, ASCII label, source-mapping and selection suites, and compare actual effect constructors exercised against the lazy-load registry. A 5×2 grid clipped both edges and emitted 5 glyphs at the expected colors and coordinates. At 500 ms the particle moved (1,2)→(3,1) and had 0.5 s of life. At 1,000 ms it emitted no glyph and its slot could be reused. Named/modifier, multiword, RGB, hex and fallback color cases matched TerminalBoot's CSS contract. Fifteen of 87 registered effect implementations were instantiated by the union of the selected suites and probe. The [reconciliation](#reconciliation) lists the other 72 registered effects.

3 new helper cases plus the new real Typewriter canvas case. Existing stage2 has 4 behavior cases, stage3 has 10 targeted config cases plus 1 declared-key map check, AsciiSpinner has 1 runtime label case, source-fidelity has 4 mapping/hash/reference cases and card selection has 2 cases. Whole bounded pass: 10 canonical files / 44 passed and 3 temporary files / 13 passed (57 cases). Per-workflow references to the same canonical tests overlap. The two separate Chromium cases also passed, for 59 cases across the combined evidence. Registration, hashes and declared config-key checks do not exercise an effect animation. Only AsciiMorph, AsciiSpinner, Glitch, GlitchReveal, OldFilm, PixelZoom, QuantumParticles, Raindrops, SoundBars, Spotlight, SpyVsSpy, Starfield, TerminalBoot, TextExplosion and Typewriter were instantiated. The other 72 effect bodies, extended-only visuals, per-frame parity, and cross-browser/device appearance remain reference-only or unmeasured. The color module's randomHSL, lerpColor and adjustBrightness have no production importer in the checked frontend tree and were left reference-only.

Traced `UI/components/Common/SplashScreen/engine/registry.ts`, `UI/components/Common/SplashScreen/engine/CharGrid.ts`, `UI/components/Common/SplashScreen/engine/ParticlePool.ts`, `UI/components/Common/SplashScreen/engine/color-utils.ts`, `UI/components/Common/SplashScreen/effects/tech/TerminalBoot.ts`, `UI/components/Common/SplashScreen/effects/classic/TextExplosion.ts`, `UI/components/Common/SplashScreen/effects/tech/SpyVsSpy.ts`, `UI/components/Common/SplashScreen/effects/classic/Typewriter.ts`, `UI/components/Common/SplashScreen/__tests__/stage2-effects.test.ts`, `UI/components/Common/SplashScreen/__tests__/stage3-config-fidelity.test.ts`, `UI/components/Common/SplashScreen/effects/tech/__tests__/AsciiSpinner.design-system.test.ts`, `UI/data/__tests__/splash-source-fidelity.test.ts`.


### Media route test coverage

**Media Inspector Stage 13 error-handling fixture**

Run the unchanged five-case Stage 13 suite. In a disposable copy, run the actual media-search query with a populated response/total, wait for the full inspector before clicks and axe, then empty the library when the last selected item is removed. Frozen 1 passed and 4 failed. Populating and waiting restored retry recovery, stale-content removal and selection of the surviving second item. The final item removal entered true-empty onboarding, so its initial assertions looking for a mounted viewer failed. Checking the rendered state verified the list is empty, the old detail and inspector are gone and the user received the stale-selection warning. All five intended scenarios then passed, including the axe scan on the populated inspector. [TASK-15941.127](../tasks/task-15941.127%20-%20Restore-populated-media-queries-in-the-permalink-undo-and-chat-handoff-fixtures.md)

The archived source passed 1 of 5 cases. The intermediate fixture passed 4 of 5, and the final fixture passed all 5. The existing axe rule set stayed unchanged. A running warning toast was proven by the real navigation hook’s call to the controlled message API. Disposable examination only. The route and navigation hook were real; the canonical suite’s ResultsList, ContentViewer, fixtures and message sink were controlled. No checkout edits.

Traced `UI/components/Review/__tests__/ViewMediaPage.stage13.error-handling.test.tsx:37-43,258-272,288-343,345-375,377-434,436-521,523-583`, `UI/components/Review/ViewMediaPage.tsx:1090-1133,1187,1493-1503,1735-1742,1761-1764`, `UI/components/Review/hooks/useMediaNavigationState.ts:325-375,385-406`.

## Verification totals and limits

- Organization membership ran nine additional RTL cases and two unmodified guard cases. Watchlists ran 20 observational and inherited checks in four copied suites, including seven new cases. The six original Watchlists suites passed 22 checks. Copied controls overlap the original tests.
- Conversation, media and capture ran 71 passing unmodified checks across 12 files. Across the combined 13 supplemental cases, four characterization checks passed and nine desired-behavior assertions failed at the audited revision. A further 31 canonical direct-upload checks passed, bringing this area to 102 passing unmodified checks in 13 suites. The additional Stage 13 route-fixture result is listed separately above.
- Knowledge, reading and Notes ran 10 passing supplemental cases. Of 33 selected original checks, 32 passed and the obsolete Sources assertion failed. Its archive-only correction passed 7/7.
- Study, writing and shared controls ran 13 supplemental checks. Seven desired-behavior assertions reproduced five defects, and six characterization checks passed. The existing selection passed 77/79. Both failures were the Data Tables router mock already tracked in [TASK-15941.234](../tasks/task-15941.234%20-%20Restore-Data-Tables-route-tests-with-a-router-fixture-that-supplies-location.md).
- Splash ran 44/44 original checks across ten suites and 13/13 supplemental component/engine cases across three files. Both additional Chromium cases reached the documented observations. Fifteen of 87 registered effects were instantiated.
- Device hardware, live provider billing, live administrative writes, separate real extension origins and assistive-technology sessions were outside these fixtures. The full production build and full test suites were outside this follow-up. Bandit has no changed Python source to analyze.

## Reconciliation

157 unique production paths from the handoff were traced in this continuation. Of those, 70 moved to focused coverage, bringing the total to 836 of 3,531. 42 additional test, backend or extension paths checked contracts outside the production denominator. The full [task index](webui-audit-6fb5d1cb-report.md) contains 156 audit children.

Existing owners extended in this pass include [TASK-15941.403](../tasks/task-15941.403%20-%20Publish-WebUI-storage-changes-to-mounted-settings-consumers.md), [TASK-12446.10](../tasks/task-12446.10%20-%20Implement-notes-PR-10-import-export-and-offline-draft-sync.md), [TASK-15941.229](../tasks/task-15941.229%20-%20Give-evaluation-and-run-selection-independent-keyboard-controls.md), [TASK-15941.127](../tasks/task-15941.127%20-%20Restore-populated-media-queries-in-the-permalink-undo-and-chat-handoff-fixtures.md). The record for the Data Tables router fixture was also confirmed. [TASK-15941.234](../tasks/task-15941.234%20-%20Restore-Data-Tables-route-tests-with-a-router-fixture-that-supplies-location.md).

The named follow-up interactions have evidence or a documented owning control. The subsequent live pass completed the canonical organization and member-list handoff in both auth modes. The audited WebUI blocked native expansion and the receiving WebUI opened both rosters. The next organization regression is keyboard recovery from the receiving route-wide 403 guard and focus restoration after inline Retry. The route matrix retains remaining shell-only and navigation-only depths. [TASK-15941.501](../tasks/task-15941.501%20-%20Handle-denied-organization-and-team-member-lists-without-displaying-stale-membership.md) · [live organization verification](webui-audit-6fb5d1cb-live-admin-orgs.md)

The following 72 registered splash effects still have registry or source coverage only. `MatrixRain`, `Fade`, `Pulse`, `Blink`, `RetroTerminal`, `PixelDissolve`, `LoadingBar`, `ScrollingCredits`, `FractalZoom`, `DataStream`, `BinaryMatrix`, `DnaSequence`, `CodeScroll`, `TypewriterNews`, `NeuralNetwork`, `PhoneboothsDialing`, `DigitalRain`, `CyberpunkGlitch`, `ChaoticTypewriter`, `QuantumTunnel`, `RubiksCube`, `HackerTerminal`, `CircuitTrace`, `MusicVisualizer`, `CircuitBoard`, `HolographicInterface`, `Mining`, `NeonSignFlicker`, `DoomFire`, `AsciiWave`, `PlasmaField`, `AsciiFire`, `AsciiKaleidoscope`, `SpiralGalaxy`, `MorphingShape`, `DnaHelix`, `WaveRipple`, `TrainJourney`, `ClockMechanism`, `AsciiAquarium`, `ConstellationMap`, `BookshelfBrowser`, `ParticleSwarm`, `Fireworks`, `OrigamiFolding`, `AntColony`, `WeatherSystem`, `ZenGarden`, `RetroGamingIntro`, `WorldMap`, `CharacterSelect`, `Pacman`, `AchievementUnlocked`, `Tetris`, `LevelUp`, `VersusScreen`, `SpaceInvaders`, `TetrisBlock`, `GameOfLife`, `MazeGenerator`, `MeltingScreen`, `DeepDream`, `HypnoSwirl`, `TrippyTunnel`, `ShroomVision`, `ElectricSheep`, `PsychedelicMandala`, `Kaleidoscope`, `LavaLamp`, `AsciiMandala`, `EmojiFace`, `CustomImage`.
