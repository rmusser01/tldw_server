---
id: DOC-10
title: WebUI audit file manifest at 6fb5d1cb
---

Audited source commit `6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`. The scope contains **3,531 unique tracked files**, including shared candidates with no resolved runtime import. The SHA-256 of their sorted, newline-terminated repository-relative paths is `574aff0013dc7454ce5810ecaa3e10a46a4545eb3b97ff4576bbc11ff981056e`. Each file appears in one directory below. Parent task [TASK-15941](../tasks/task-15941%20-%20Audit-WebUI-modules-and-reconcile-route-behavior-performance-and-reuse-coverage-at-6fb5d1cb.md).

The source audit numbered this manifest `DOC-4`. Its ID on this branch is `DOC-10`. See the [audit record identifiers](webui-audit-6fb5d1cb-report.md#audit-record-identifiers) for the source-to-branch mapping.

The [continuation](webui-audit-6fb5d1cb-continuation.md) directly traced 157 distinct files in this inventory and promoted 70 of them to focused coverage. The original denominator and import graph are unchanged.

## Read the coverage marks

| Mark | Evidence | Files |
|---|---|---:|
| F | A reviewer inspected a specific source branch, contract or fixture interaction. Individual test and browser outcomes are in the linked records. | 836 |
| P | The page wrapper and its imports were reconciled with policy and a concrete browser route. | 15 |
| S | Source parsed or screened for imports, UI events, query/storage calls, async resources, cleanup, state and accessibility signatures. A targeted interaction review can still find defects here. | 2217 |
| I | Indexed asset, locale, declaration or other support file. | 463 |

The second column of marks in the directory inventory describes import reach. **H** means reachable from `_app` or `_document`, **R** means reachable from a page or configuration entry, **A** means a public WebUI asset, and **U** means supplemental or reference-only under this resolver. Runtime URLs, build-time file copying, developer-only sentry configuration and feature gates can change what actually executes. A static import path alone establishes no bundle-size or performance finding.

## Scope and method

- `WEB` expands to `apps/tldw-frontend`. `UI` expands to `apps/packages/ui/src`. The manifest comes from `git ls-tree -rz --name-only 6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`, restricted to the Pages Router, runtime and configuration surfaces under WEB and first-party production candidates under UI.
- Include all 153 page files, even the legitimate debug route named `__debug__/authz.spec.tsx`. Exclude tests, mocks, fixtures, developer docs, dependencies, public E2E fixtures and build outputs. Backend, extension and test sources used to check a contract are recorded separately.
- Resolve the aliases in `WEB/next.config.mjs` and `WEB/tsconfig.json`, including React Router, Plasmo and WXT shims. Walk relative imports, re-exports, literal dynamic imports, translation templates and local CSS resources from all pages and framework entries. Ignore explicit type-only edges for reach. Directory/file shadowing is resolved at the actual web target; `SharedWithMe.tsx` and `SharedWithMe/index.tsx` have different response handling.
- The graph found 2,656 potentially reachable entries, including 739 from the shell. The two Vite documentation globs are runtime-specific. Next reads Markdown through its own manifest/content API. `UI/public` and `WEB/public` may be addressed directly even without a module import. The scope includes 863 supplemental candidates so the dedupe search covers platform-specific or abandoned alternatives.
- `WEB/extension/routes` contains 63 mirrors. Every file has a shared counterpart, 58 differ by bytes, and no import enters the mirror tree from the mapped runtime. Some WebUI tests read these files as text. Extension options boot through `apps/extension/entrypoints/options/main.tsx` into the shared UI package; check those consumers before changing a cross-platform contract.

## Coverage by feature family

The table assigns each path to a single family by its directory or feature name. Cross-cutting components can affect more than one route. The task references and route matrix carry those additional effects.

| Family | Pages | Focused | Wrapper | Structural | Indexed |
|---|---:|---:|---:|---:|---:|
| Agents, workflows and jobs | 6 | 54 | 0 | 73 | 3 |
| Audio, STT, TTS and audiobooks | 5 | 18 | 0 | 54 | 2 |
| Chat, chatbooks and composer | 8 | 40 | 2 | 255 | 39 |
| Collections and reading | 2 | 13 | 0 | 12 | 38 |
| Document and presentation studios | 4 | 46 | 0 | 36 | 0 |
| Documentation | 1 | 6 | 0 | 2 | 0 |
| Localization, styles and assets | 0 | 2 | 0 | 77 | 175 |
| Media library, ingestion and trash | 7 | 41 | 2 | 116 | 39 |
| Moderation, watchlists and MCP | 9 | 49 | 2 | 135 | 39 |
| Notifications and integrations | 6 | 8 | 4 | 12 | 1 |
| Persona, companion, characters and VN | 7 | 43 | 0 | 150 | 0 |
| Playgrounds and audience pages | 7 | 21 | 1 | 22 | 0 |
| Research, knowledge, search and sources | 9 | 41 | 0 | 121 | 40 |
| Settings and keyboard preferences | 25 | 56 | 0 | 84 | 39 |
| Setup, account, admin and billing | 34 | 79 | 2 | 78 | 0 |
| Shell, shims and shared infrastructure | 4 | 197 | 2 | 593 | 6 |
| Study, tables and evaluations | 4 | 47 | 0 | 123 | 41 |
| Workspace, sharing and notes | 5 | 24 | 0 | 53 | 0 |
| Writing, prompts and dictionaries | 5 | 51 | 0 | 221 | 1 |

## Unique files

Each row gives the filename, review depth, and import reach. Prefix it with the directory heading.

### apps/packages/ui/src/

- `ambient.d.ts` · I · U
- `wxt-augment.d.ts` · I · U

### UI/assets/fonts/

- `Arimo.ttf` · I · U
- `Inter-Medium.ttf` · I · U
- `Inter-Regular.ttf` · I · U
- `Inter-SemiBold.ttf` · I · U
- `SpaceGrotesk-Medium.ttf` · I · U
- `SpaceGrotesk-SemiBold.ttf` · I · U

### UI/assets/

- `icon.png` · I · H
- `react-pdf.css` · S · H
- `tailwind-shared.css` · S · H
- `tailwind.css` · S · H

### UI/assets/locale/ar/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/da/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/de/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/en/

- `audiobook.json` · I · H
- `collections.json` · I · H
- `common.json` · I · H
- `dataTables.json` · I · H
- `evaluations.json` · I · H
- `knowledge.json` · I · H
- `option.json` · I · H
- `playground.json` · I · H
- `review.json` · I · H
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `sources.json` · I · U
- `tutorials.json` · I · U
- `watchlists.json` · I · H
- `workflows.json` · I · H

### UI/assets/locale/es/

- `collections.json` · F · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/fa/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/fr/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/it/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/ja-JP/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/ko/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/ml/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/no/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/pt-BR/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/ru/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/sv/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/uk/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/zh-TW/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/assets/locale/zh/

- `collections.json` · I · U
- `common.json` · I · H
- `dataTables.json` · I · U
- `knowledge.json` · I · H
- `option.json` · I · U
- `playground.json` · I · H
- `review.json` · I · U
- `settings.json` · I · H
- `sidepanel.json` · I · H
- `watchlists.json` · I · U

### UI/audio/

- `audio-capture-session-coordinator.ts` · F · R
- `index.ts` · F · R
- `resolve-audio-capture-plan.ts` · S · R
- `source-types.ts` · S · R

### UI/components/Agent/

- `AgentErrorBoundary.tsx` · F · R
- `ApprovalBanner.tsx` · F · R
- `DiffViewer.tsx` · S · U
- `ErrorBoundaryTestTrigger.tsx` · S · R
- `SessionHistoryPanel.tsx` · S · R
- `SessionRestoreDialog.tsx` · S · R
- `TerminalOutput.tsx` · S · U
- `ToolCallLog.tsx` · S · U
- `WorkspaceSelector.tsx` · F · U
- `index.ts` · S · R

### UI/components/Agent/utils/

- `workspace-paths.ts` · S · U

### UI/components/Chat/composer/

- `ChatComposer.tsx` · F · R
- `types.ts` · S · U

### UI/components/Chat/composer/hooks/

- `useComposerAttachments.ts` · F · R
- `useComposerEnabledPreference.ts` · F · R
- `useComposerQueue.ts` · S · R
- `useComposerSubmit.ts` · S · R
- `useComposerText.ts` · S · R
- `useComposerVariantPreference.ts` · S · R
- `useComposerVoiceChat.ts` · S · R

### UI/components/Chat/composer/settings/

- `ComposerStyleSettings.tsx` · F · R

### UI/components/Chat/composer/shared/

- `BriefField.tsx` · S · R
- `FacetRow.tsx` · S · R
- `IconButton.tsx` · S · R
- `Pill.tsx` · S · R
- `SendButton.tsx` · S · R
- `SlashPalette.tsx` · S · R
- `SourceChip.tsx` · S · R
- `TokenMeter.tsx` · S · R

### UI/components/Chat/composer/variants/

- `RadialCommandV5.tsx` · S · R
- `SplitBriefV3.tsx` · S · R
- `TerminalStackV1.tsx` · S · R

### UI/components/Common/

- `AssistantSelect.tsx` · F · R
- `AudioSourcePicker.tsx` · S · R
- `BackendRecoveryUiContext.tsx` · S · H
- `BackendUnavailableRecovery.tsx` · S · H
- `Beta.tsx` · S · R
- `Button.tsx` · F · H
- `CharacterProgressBar.tsx` · S · R
- `CharacterSelect.tsx` · F · R
- `ChatGreetingPicker.tsx` · S · R
- `ChatQueuePanel.tsx` · S · R
- `ChatSidebar.tsx` · F · H
- `CodeBlock.tsx` · F · H
- `CommandPalette.tsx` · S · H
- `CommandPaletteHost.tsx` · S · H
- `ConnectFeatureBanner.tsx` · S · R
- `ConnectionProblemBanner.tsx` · S · R
- `DismissibleBetaAlert.tsx` · S · R
- `DocumentCard.tsx` · S · U
- `EventHosts.tsx` · S · H
- `FeatureEmptyState.tsx` · F · R
- `FeatureHint.tsx` · S · R
- `IconButton.tsx` · S · H
- `ImageExport.tsx` · S · U
- `KeyboardShortcutsModal.tsx` · S · H
- `LabelWithHelp.tsx` · S · R
- `LocaleJsonDiagnostics.tsx` · S · U
- `LongformDraftEditor.tsx` · S · R
- `ManagedMarkdownImage.tsx` · S · H
- `Markdown.tsx` · F · H
- `MarkdownErrorBoundary.tsx` · F · R
- `MarkdownPreview.tsx` · S · R
- `McpToolSelector.tsx` · S · R
- `Mermaid.tsx` · S · H
- `MermaidDiagramBlock.tsx` · S · H
- `MermaidPreviewDialog.tsx` · S · H
- `ModelSelect.tsx` · S · R
- `ModelSelectOption.tsx` · S · U
- `MyChatIdentityMenu.tsx` · S · R
- `NoProviderBanner.tsx` · S · R
- `OmniSearchBar.tsx` · S · U
- `PageAssistLoader.tsx` · S · H
- `PageAssistProvider.tsx` · S · H
- `PageHelpModal.tsx` · S · H
- `PageShell.tsx` · F · R
- `PromptInsertModal.tsx` · S · U
- `PromptSearch.tsx` · S · U
- `PromptSelect.tsx` · S · R
- `ProviderIcon.tsx` · S · H
- `QuickIngestInspectorDrawer.tsx` · S · U
- `QuickIngestModal.tsx` · F · U
- `QuickIngestWizardModal.tsx` · F · H
- `QuickSwitchPanel.tsx` · S · U
- `RouteErrorBoundary.tsx` · F · R
- `SaveButton.tsx` · S · H
- `ServerConnectionCard.tsx` · S · U
- `ServerOverviewHint.tsx` · S · R
- `SettingGroup.tsx` · S · U
- `SettingRow.tsx` · S · R
- `ShareModal.tsx` · F · U
- `StatusBadge.tsx` · S · R
- `StorageQuotaBanner.tsx` · S · R
- `TableBlock.tsx` · S · H
- `TtsJobProgress.tsx` · S · R
- `TutorialPrompt.tsx` · S · R
- `TutorialRunner.tsx` · S · H
- `UnifiedAudioPlayer.tsx` · S · R
- `UnifiedLoadingState.tsx` · F · U
- `UpgradePrompt.tsx` · S · U
- `VoicePreviewButton.tsx` · S · R
- `WaveformCanvas.tsx` · S · R
- `WorkspaceConnectionGate.tsx` · F · R
- `confirm-danger.tsx` · F · H
- `prompt-input.tsx` · S · H
- `system-prompt-utils.ts` · S · H

### UI/components/Common/ChatSidebar/

- `ChatStateBadge.tsx` · S · H
- `FolderChatList.tsx` · S · H
- `LocalChatList.tsx` · F · U
- `ServerChatList.tsx` · F · H
- `ServerChatRow.tsx` · S · H
- `index.ts` · S · U
- `shortcut-actions.ts` · S · H
- `shortcut-active.ts` · S · H

### UI/components/Common/DynamicUI/

- `DynamicMessageRenderer.tsx` · S · R
- `DynamicUIErrorBoundary.tsx` · S · R
- `DynamicUISourceFallback.tsx` · S · R
- `registry.ts` · S · R

### UI/components/Common/DynamicUI/renderers/

- `OpenUIRenderer.tsx` · S · R

### UI/components/Common/NotesDock/

- `NotesDockButton.tsx` · S · H
- `NotesDockHost.tsx` · S · H
- `NotesDockPanel.tsx` · S · H
- `index.tsx` · S · H

### UI/components/Common/PersonaBuddy/

- `BuddyShellDock.tsx` · S · H
- `BuddyShellHost.tsx` · S · H
- `BuddyShellPopover.tsx` · S · H
- `BuddyShellRenderContext.tsx` · S · H
- `SpriteFrameRenderer.tsx` · S · H
- `index.ts` · S · H
- `personaVisualAssets.ts` · S · H
- `personaVisualDiagnostics.ts` · S · H
- `personaVisualRenderers.tsx` · S · H
- `personaVisualState.ts` · S · H
- `personaVisualTypes.ts` · S · H

### UI/components/Common/Playground/

- `ActionInfo.tsx` · S · R
- `ChatErrorBoundary.tsx` · S · R
- `CompactMessage.tsx` · S · U
- `DiscoSkillAnnotation.tsx` · S · R
- `DocumentChip.tsx` · S · R
- `DocumentFile.tsx` · S · R
- `DocumentGeneratorDrawer.tsx` · S · R
- `EditMessageForm.tsx` · S · R
- `GenerationInfo.tsx` · S · R
- `HumanMessge.tsx` · S · R
- `Message.tsx` · F · R
- `MessageActionsBar.tsx` · S · R
- `MessageContent.tsx` · S · U
- `MessageSource.tsx` · S · R
- `MessageSourcePopup.tsx` · S · U
- `MessageSourcesSection.tsx` · S · U
- `PlaygroundUserMessage.tsx` · S · R
- `ReasoningBlock.tsx` · S · R
- `message-layout.ts` · S · R
- `message-types.ts` · S · U
- `message-usage.ts` · S · R
- `message-visibility.ts` · S · R
- `playground-message-shortcuts.ts` · S · R
- `quick-message-actions.ts` · S · R
- `routing-fallback-audit.ts` · S · R
- `types.ts` · S · U
- `useMessageState.ts` · S · U

### UI/components/Common/QuickChatHelper/

- `QuickChatGuidesPanel.tsx` · S · H
- `QuickChatHelperButton.tsx` · S · H
- `QuickChatHelperModal.tsx` · S · H
- `QuickChatInput.tsx` · S · H
- `QuickChatMessage.tsx` · S · H
- `docs-rag-profile.ts` · S · H
- `index.tsx` · S · H
- `popout-state.ts` · S · H
- `rag-response.ts` · S · H
- `workflow-guides.ts` · S · H

### UI/components/Common/QuickIngest/

- `AddContentStep.tsx` · F · H
- `BatchMetadataPanel.tsx` · S · H
- `ErrorClassification.ts` · S · U
- `FloatingProgressWidget.tsx` · S · H
- `IngestOptionsPanel.tsx` · S · U
- `IngestWizardContext.tsx` · F · H
- `IngestWizardStepper.tsx` · F · H
- `ItemMetadataTable.tsx` · S · H
- `PlaylistPreflightPanel.tsx` · S · H
- `PresetSelector.tsx` · S · H
- `ProcessingStep.tsx` · S · H
- `QueuedFileRow.tsx` · S · U
- `QueuedItemRow.tsx` · S · U
- `QuickIngestTabs.tsx` · S · U
- `ResultsListItem.tsx` · S · U
- `ResultsPanel.tsx` · S · U
- `ReviewStep.tsx` · S · H
- `WizardConfigureStep.tsx` · F · H
- `WizardResultsStep.tsx` · S · H
- `advanced-field-options.ts` · S · R
- `constants.ts` · S · H
- `presets.ts` · F · H
- `queued-row-keydown.ts` · S · U
- `result-actions.ts` · S · H
- `timeEstimation.ts` · S · H
- `types.ts` · S · U
- `useIngestSSE.ts` · F · U

### UI/components/Common/QuickIngest/OptionsTab/

- `OptionsTab.tsx` · S · U

### UI/components/Common/QuickIngest/QueueTab/

- `FileDropZone.tsx` · F · H
- `QueueTab.tsx` · S · U

### UI/components/Common/QuickIngest/ResultsTab/

- `ResultsTab.tsx` · S · U

### UI/components/Common/QuickIngest/shared/

- `ProcessButton.tsx` · S · U

### UI/components/Common/Settings/

- `ActorEditor.tsx` · S · H
- `ActorPopout.tsx` · S · R
- `ActorTokens.tsx` · S · H
- `AdvancedCORSSettings.tsx` · S · U
- `ColorTokenRow.tsx` · S · R
- `CurrentChatModelSettings.tsx` · S · H
- `LlamaCppAdvancedControls.tsx` · S · H
- `LlamaGrammarLibraryModal.tsx` · S · H
- `LorebookDebugPanel.tsx` · S · H
- `PromptAssemblyPreview.tsx` · S · H
- `SettingsSkeleton.tsx` · S · R
- `ThemeAdvancedEditor.tsx` · S · R
- `ThemeEditorModal.tsx` · S · U
- `ThemePicker.tsx` · S · R
- `ThemePreview.tsx` · S · U
- `ThemeQuickEditor.tsx` · S · R
- `current-chat-model-settings-values.ts` · S · H

### UI/components/Common/Settings/tabs/

- `ActorTab.tsx` · S · H
- `AdvancedParamsTab.tsx` · S · H
- `ConversationTab.tsx` · S · H
- `ModelBasicsTab.tsx` · S · H
- `index.ts` · S · H

### UI/components/Common/SplashScreen/

- `AsciiArtOverlay.tsx` · F · H
- `SplashCanvas.tsx` · F · H
- `SplashOverlay.tsx` · F · H
- `index.ts` · S · H
- `types.ts` · S · U

### UI/components/Common/SplashScreen/effects/classic/

- `AsciiMorph.ts` · S · H
- `Blink.ts` · S · H
- `Fade.ts` · S · H
- `Glitch.ts` · S · H
- `GlitchReveal.ts` · S · H
- `LoadingBar.ts` · S · H
- `MatrixRain.ts` · S · H
- `OldFilm.ts` · S · H
- `PixelDissolve.ts` · S · H
- `PixelZoom.ts` · S · H
- `Pulse.ts` · S · H
- `RetroTerminal.ts` · S · H
- `ScrollingCredits.ts` · S · H
- `Spotlight.ts` · S · H
- `TextExplosion.ts` · F · H
- `Typewriter.ts` · F · H

### UI/components/Common/SplashScreen/effects/custom/

- `CustomImage.ts` · S · H
- `EmojiFace.ts` · S · H

### UI/components/Common/SplashScreen/effects/environmental/

- `AntColony.ts` · S · H
- `AsciiAquarium.ts` · S · H
- `AsciiFire.ts` · S · H
- `AsciiKaleidoscope.ts` · S · H
- `AsciiWave.ts` · S · H
- `BookshelfBrowser.ts` · S · H
- `ClockMechanism.ts` · S · H
- `ConstellationMap.ts` · S · H
- `DnaHelix.ts` · S · H
- `DoomFire.ts` · S · H
- `Fireworks.ts` · S · H
- `MorphingShape.ts` · S · H
- `OrigamiFolding.ts` · S · H
- `ParticleSwarm.ts` · S · H
- `PlasmaField.ts` · S · H
- `QuantumParticles.ts` · S · H
- `Raindrops.ts` · S · H
- `SpiralGalaxy.ts` · S · H
- `Starfield.ts` · S · H
- `TrainJourney.ts` · S · H
- `WaveRipple.ts` · S · H
- `WeatherSystem.ts` · S · H
- `ZenGarden.ts` · S · H

### UI/components/Common/SplashScreen/effects/gaming/

- `AchievementUnlocked.ts` · S · H
- `CharacterSelect.ts` · S · H
- `GameOfLife.ts` · S · H
- `LevelUp.ts` · S · H
- `MazeGenerator.ts` · S · H
- `Pacman.ts` · S · H
- `RetroGamingIntro.ts` · S · H
- `SoundBars.ts` · S · H
- `SpaceInvaders.ts` · S · H
- `Tetris.ts` · S · H
- `TetrisBlock.ts` · S · H
- `VersusScreen.ts` · S · H
- `WorldMap.ts` · S · H

### UI/components/Common/SplashScreen/effects/psychedelic/

- `AsciiMandala.ts` · S · H
- `DeepDream.ts` · S · H
- `ElectricSheep.ts` · S · H
- `HypnoSwirl.ts` · S · H
- `Kaleidoscope.ts` · S · H
- `LavaLamp.ts` · S · H
- `MeltingScreen.ts` · S · H
- `PsychedelicMandala.ts` · S · H
- `ShroomVision.ts` · S · H
- `TrippyTunnel.ts` · S · H

### UI/components/Common/SplashScreen/effects/tech/

- `AsciiSpinner.ts` · S · H
- `BinaryMatrix.ts` · S · H
- `ChaoticTypewriter.ts` · S · H
- `CircuitBoard.ts` · S · H
- `CircuitTrace.ts` · S · H
- `CodeScroll.ts` · S · H
- `CyberpunkGlitch.ts` · S · H
- `DataStream.ts` · S · H
- `DigitalRain.ts` · S · H
- `DnaSequence.ts` · S · H
- `FractalZoom.ts` · S · H
- `HackerTerminal.ts` · S · H
- `HolographicInterface.ts` · S · H
- `Mining.ts` · S · H
- `MusicVisualizer.ts` · S · H
- `NeonSignFlicker.ts` · S · H
- `NeuralNetwork.ts` · S · H
- `PhoneboothsDialing.ts` · S · H
- `QuantumTunnel.ts` · S · H
- `RubiksCube.ts` · S · H
- `SpyVsSpy.ts` · F · H
- `TerminalBoot.ts` · F · H
- `TypewriterNews.ts` · S · H

### UI/components/Common/SplashScreen/engine/

- `CharGrid.ts` · F · H
- `ParticlePool.ts` · F · H
- `color-utils.ts` · F · H
- `registry.ts` · F · H
- `types.ts` · F · U
- `useAnimationFrame.ts` · F · H

### UI/components/Common/Workflow/

- `ContextualSuggestion.tsx` · S · H
- `INTEGRATION.md` · I · U
- `SidepanelWorkflowIntegration.tsx` · S · H
- `WizardShell.tsx` · S · H
- `WorkflowButton.tsx` · S · H
- `WorkflowCard.tsx` · S · H
- `WorkflowContainer.tsx` · S · H
- `WorkflowIntegrationHost.tsx` · S · H
- `WorkflowLanding.tsx` · S · H
- `WorkflowRunInspector.tsx` · S · H
- `index.ts` · S · H
- `workflow-definitions.ts` · S · H

### UI/components/Common/Workflow/steps/

- `AnalyzeBookWorkflow.tsx` · F · H
- `QuickSaveWorkflow.tsx` · F · H
- `SummarizePageWorkflow.tsx` · F · H
- `_TEMPLATE.tsx.example` · I · U
- `index.ts` · S · H

### UI/components/Common/hooks/

- `index.ts` · S · U
- `useIngestOptions.tsx` · F · U
- `useIngestPresets.tsx` · F · U
- `useIngestQueue.tsx` · F · U
- `useIngestResults.tsx` · S · U
- `useIngestWizardFlow.tsx` · F · U

### UI/components/ContentReview/

- `ContentReviewPage.tsx` · S · R

### UI/components/DocumentWorkspace/

- `DocumentPickerModal.tsx` · F · R
- `DocumentShortcutsModal.tsx` · F · R
- `DocumentTabBar.tsx` · F · R
- `DocumentWorkspaceErrorBoundary.tsx` · F · R
- `DocumentWorkspacePage.tsx` · F · R
- `SyncStatusIndicator.tsx` · S · R
- `TabIconLabel.tsx` · S · R
- `WorkspaceTips.tsx` · S · R
- `config.tsx` · S · R
- `document-utils.ts` · S · R
- `index.ts` · S · R
- `types.ts` · S · R

### UI/components/DocumentWorkspace/DocumentViewer/EpubViewer/

- `EpubSearch.tsx` · F · R
- `EpubSettingsPanel.tsx` · F · R
- `index.tsx` · F · R

### UI/components/DocumentWorkspace/DocumentViewer/

- `PageNoteButton.tsx` · F · R
- `PdfSearch.tsx` · F · R
- `TTSPanel.tsx` · F · R
- `TextSelectionPopover.tsx` · F · R
- `ViewerToolbar.tsx` · F · R
- `index.tsx` · F · R

### UI/components/DocumentWorkspace/DocumentViewer/PdfViewer/

- `PdfDocument.tsx` · F · R
- `PdfPage.tsx` · F · R

### UI/components/DocumentWorkspace/LeftSidebar/

- `DocumentInfoTab.tsx` · S · R
- `PagesTab.tsx` · S · R
- `QuickInsightsTab.tsx` · F · R
- `ReferencesTab.tsx` · F · R
- `TableOfContentsTab.tsx` · S · R
- `index.tsx` · S · U

### UI/components/DocumentWorkspace/RightPanel/

- `AnnotationsPanel.tsx` · S · R
- `CitationPanel.tsx` · S · R
- `DocumentChat.tsx` · F · R
- `ExportAnnotationsModal.tsx` · S · R
- `QuizPanel.tsx` · S · R
- `SuggestedQuestions.tsx` · S · R
- `index.tsx` · S · U

### UI/components/DocumentWorkspace/utils/

- `annotationExport.ts` · S · R
- `bibtexExport.ts` · S · R

### UI/components/Flashcards/

- `FlashcardsManager.tsx` · F · R
- `FlashcardsWorkspace.tsx` · F · R

### UI/components/Flashcards/components/

- `DeckSchedulerSettingsEditor.tsx` · S · R
- `DeckStudyDashboard.tsx` · S · R
- `DeckStudyDefaultsFields.tsx` · S · R
- `FileDropZone.tsx` · S · R
- `FlashcardActionsMenu.tsx` · S · R
- `FlashcardCreateDrawer.tsx` · S · R
- `FlashcardDeckReferenceSection.tsx` · S · R
- `FlashcardDocumentRow.tsx` · S · R
- `FlashcardDocumentView.tsx` · S · R
- `FlashcardEditDrawer.tsx` · F · R
- `FlashcardImageInsertButton.tsx` · S · R
- `FlashcardMarkdownSnippet.tsx` · S · R
- `FlashcardSaveTemplateModal.tsx` · S · R
- `FlashcardStudyAssistantPanel.tsx` · S · R
- `FlashcardTagPicker.tsx` · F · R
- `FlashcardTemplateForm.tsx` · S · R
- `FlashcardTemplateValueModal.tsx` · S · R
- `FlipCardDemo.tsx` · S · R
- `KeyboardShortcutsModal.tsx` · S · R
- `MarkdownWithBoundary.tsx` · S · R
- `NewDeckConfigurationFields.tsx` · S · R
- `RecentStudySessions.tsx` · S · R
- `ReviewAnalyticsSummary.tsx` · S · R
- `ReviewProgress.tsx` · S · R
- `StudyPackCreateDrawer.tsx` · S · R
- `VoiceTranscriptComposer.tsx` · S · R
- `index.ts` · S · R

### UI/components/Flashcards/constants/

- `drawer-tokens.ts` · S · R
- `help-links.ts` · S · R
- `index.ts` · S · R
- `layout-guardrails.ts` · S · R

### UI/components/Flashcards/hooks/

- `index.ts` · S · R
- `useCardsKeyboardNav.ts` · S · R
- `useDebouncedFormField.ts` · F · R
- `useDeckSchedulerDraft.ts` · S · R
- `useFlashcardDocumentQuery.ts` · S · R
- `useFlashcardDocumentRowState.ts` · S · R
- `useFlashcardQueries.ts` · F · R
- `useFlashcardShortcuts.ts` · F · R
- `useFlashcardsShortcutHintDensity.ts` · S · R
- `useStudyPackQueries.ts` · S · R

### UI/components/Flashcards/tabs/

- `ImageOcclusionPanel.tsx` · S · R
- `ImageOcclusionTransferPanel.tsx` · S · R
- `ImportExportTab.tsx` · S · R
- `ManageTab.tsx` · S · R
- `ReviewTab.tsx` · F · R
- `SchedulerTab.tsx` · F · R
- `TemplatesTab.tsx` · S · R
- `index.ts` · S · R

### UI/components/Flashcards/tabs/ImportExport/

- `ExportPanel.tsx` · S · R
- `GeneratePanel.tsx` · S · R
- `ImportPanel.tsx` · S · R
- `StudyPackPanel.tsx` · S · R
- `shared.ts` · S · R

### UI/components/Flashcards/utils/

- `calculateIntervals.ts` · S · R
- `date-display.ts` · S · R
- `deck-display.ts` · S · R
- `document-cache-policy.ts` · S · R
- `error-taxonomy.ts` · S · R
- `field-byte-limit.ts` · S · R
- `flashcard-template-resolution.ts` · S · R
- `image-occlusion-canvas.ts` · S · R
- `image-occlusion.ts` · S · R
- `model-type-labels.ts` · S · R
- `queue-state-badges.tsx` · S · R
- `review-card-hygiene.ts` · S · R
- `review-undo.ts` · S · R
- `scheduler-settings.ts` · F · R
- `source-reference.ts` · S · R
- `tag-normalization.ts` · S · R
- `template-helpers.ts` · S · R
- `text-selection.ts` · S · R

### UI/components/Folders/

- `FolderPicker.tsx` · S · H
- `FolderToolbar.tsx` · S · H
- `FolderTree.tsx` · S · H
- `index.ts` · S · H

### UI/components/Icons/

- `AliBaBaCloud.tsx` · S · H
- `CSVIcon.tsx` · S · R
- `ChatSettings.tsx` · S · U
- `ChutesIcon.tsx` · S · H
- `DeepSeek.tsx` · S · H
- `Fireworks.tsx` · S · H
- `GeminiIcon.tsx` · S · H
- `Groq.tsx` · S · H
- `HuggingFaceIcon.tsx` · S · H
- `InfinigenceAI.tsx` · S · H
- `LMStudio.tsx` · S · H
- `LlamacppLogo.tsx` · S · H
- `Llamafile.tsx` · S · H
- `Mistral.tsx` · S · H
- `Moonshot.tsx` · S · H
- `Novita.tsx` · S · H
- `Ollama.tsx` · S · H
- `OpenAI.tsx` · S · H
- `OpenRouter.tsx` · S · H
- `PDFIcon.tsx` · S · R
- `SiliconFlow.tsx` · S · H
- `TXTIcon.tsx` · S · R
- `TencentCloud.tsx` · S · H
- `Togther.tsx` · S · H
- `VercelIcon.tsx` · S · H
- `VllmLogo.tsx` · S · H
- `VolcEngine.tsx` · S · H
- `XAI.tsx` · S · H

### UI/components/Knowledge/ContextTab/

- `AttachedFiles.tsx` · F · U
- `AttachedTabs.tsx` · S · U
- `ContextTab.tsx` · F · U
- `PinnedResults.tsx` · S · U
- `index.ts` · S · U

### UI/components/Knowledge/FileSearchTab/

- `FileResultItem.tsx` · S · U
- `FileSearchFilters.tsx` · S · U
- `FileSearchTab.tsx` · S · U
- `index.ts` · S · U

### UI/components/Knowledge/

- `KnowledgePanel.tsx` · F · U
- `KnowledgeTabs.tsx` · S · U
- `index.ts` · S · R

### UI/components/Knowledge/QASearchTab/

- `GeneratedAnswerCard.tsx` · S · U
- `QAQuickSettings.tsx` · S · U
- `QAResultsView.tsx` · S · U
- `QASearchTab.tsx` · S · U
- `SourceChunkItem.tsx` · S · U
- `SourceChunksList.tsx` · S · U
- `index.ts` · S · U

### UI/components/Knowledge/SearchTab/

- `PinnedChips.tsx` · S · U
- `ResultItem.tsx` · S · U
- `ResultsList.tsx` · S · U
- `SearchEmptyState.tsx` · S · U
- `SearchInput.tsx` · S · U
- `SearchTab.tsx` · S · U
- `SourceChips.tsx` · S · U
- `index.ts` · S · U

### UI/components/Knowledge/SettingsTab/

- `SettingsTab.tsx` · S · R
- `index.ts` · S · R

### UI/components/Knowledge/SettingsTab/sections/

- `AdvancedSection.tsx` · S · R
- `AllOptionsSection.tsx` · S · R
- `CitationsSection.tsx` · S · R
- `GenerationSection.tsx` · S · R
- `QualitySection.tsx` · S · R
- `SafetySection.tsx` · S · R
- `index.ts` · S · R

### UI/components/Knowledge/SettingsTab/shared/

- `CollapsibleSection.tsx` · S · R
- `SettingField.tsx` · S · R

### UI/components/Knowledge/hooks/

- `index.ts` · S · R
- `useFileSearch.ts` · F · R
- `useKnowledgeSearch.ts` · S · R
- `useKnowledgeSettings.ts` · S · U
- `useQASearch.ts` · F · R

### UI/components/Layouts/

- `ChatHeader.tsx` · F · H
- `ConnectionStatus.tsx` · S · R
- `Header.tsx` · F · H
- `HeaderShortcuts.tsx` · S · H
- `Layout.tsx` · F · R
- `ModeSelector.tsx` · S · U
- `MoreOptions.tsx` · F · U
- `NewChat.tsx` · S · U
- `PrimaryToolbar.tsx` · S · U
- `QuickIngestButton.tsx` · F · H
- `SettingsOptionLayout.tsx` · F · R
- `chat-share-links.ts` · S · H
- `header-action-policy.ts` · F · H
- `header-shortcut-items.ts` · S · H
- `settings-active-route.ts` · S · R
- `settings-nav-config.ts` · F · R
- `settings-nav.ts` · F · R

### UI/components/Media/

- `AnalysisEditModal.tsx` · F · R
- `AnalysisModal.tsx` · F · R
- `ContentEditModal.tsx` · S · R
- `ContentViewer.tsx` · F · R
- `ContentViewerActionModals.tsx` · S · R
- `ContentViewerDocumentIntelligenceSection.tsx` · S · R
- `ContentViewerMetadataSectionBody.tsx` · S · R
- `DeveloperToolsSection.tsx` · S · R
- `DiffViewModal.tsx` · S · R
- `FilterChips.tsx` · S · R
- `FilterPanel.tsx` · S · R
- `JumpToNavigator.tsx` · S · R
- `KeyboardShortcutsOverlay.tsx` · S · R
- `MediaIngestJobsPanel.tsx` · S · R
- `MediaLibraryStatsPanel.tsx` · S · R
- `MediaSectionNavigator.tsx` · S · R
- `Pagination.tsx` · S · R
- `ResultsList.tsx` · S · R
- `SearchBar.tsx` · S · R
- `VersionHistoryPanel.tsx` · S · R
- `analysisPresets.ts` · S · R
- `diff-worker-client.ts` · S · R
- `diff.worker.ts` · S · U
- `highlightMatches.tsx` · S · R
- `mediaMetadataUtils.ts` · S · R
- `types.ts` · S · U

### UI/components/Media/hooks/

- `useContentEditState.tsx` · F · R
- `useContentMetadata.tsx` · S · R
- `useContentRendering.tsx` · S · R
- `useContentViewerModals.tsx` · F · R
- `useReadingProgress.tsx` · S · R
- `useTranscriptDisplay.tsx` · S · R

### UI/components/Media/read-along/

- `MediaReadAlongPopover.tsx` · S · R
- `MediaReadAlongTransport.tsx` · S · R
- `media-read-along-cache-key.ts` · S · R
- `media-read-along-cache.ts` · S · R
- `media-read-along-dom.ts` · S · R
- `media-read-along-segments.ts` · S · R
- `types.ts` · S · U
- `useContentSelectionActions.ts` · S · R
- `useMediaReadAlongSession.ts` · S · R

### UI/components/Notes/

- `CollapsibleSection.tsx` · F · R
- `KeywordPickerModal.tsx` · F · R
- `NotesEditorHeader.tsx` · F · R
- `NotesEditorPane.tsx` · S · R
- `NotesGraphModal.tsx` · S · R
- `NotesListPanel.tsx` · S · R
- `NotesListPanelEmptyStates.tsx` · S · R
- `NotesManagerOverlays.tsx` · S · R
- `NotesManagerPage.tsx` · F · R
- `NotesSaveStatus.tsx` · S · R
- `NotesSidebar.tsx` · S · R
- `NotesStudioCreateModal.tsx` · S · R
- `NotesStudioDiagramCard.tsx` · S · R
- `NotesStudioView.tsx` · S · R
- `NotesToolbar.tsx` · S · U
- `TaskActivityNotice.tsx` · S · H
- `TaskChecklistPreview.tsx` · S · H
- `export-utils.ts` · S · R
- `notes-manager-types.ts` · F · U
- `notes-manager-utils.ts` · F · R
- `notes-studio-types.ts` · S · U
- `task-markdown.ts` · S · H
- `types.ts` · S · U
- `wikilinks.ts` · S · U

### UI/components/Notes/hooks/

- `index.ts` · S · R
- `useNotesEditorState.tsx` · F · U
- `useNotesExport.tsx` · S · U
- `useNotesImport.tsx` · S · U
- `useNotesKeywords.tsx` · F · U
- `useNotesListManagement.tsx` · F · U
- `useNotesWikilinks.tsx` · S · U

### UI/components/Option/ACPPlayground/

- `ACPChatPanel.tsx` · S · R
- `ACPPermissionModal.tsx` · F · R
- `ACPPlaygroundHeader.tsx` · S · R
- `ACPSessionCreateModal.tsx` · S · R
- `ACPSessionPanel.tsx` · F · R
- `ACPStatusCard.tsx` · S · U
- `ACPToolsPanel.tsx` · S · R
- `ACPWorkspacePanel.tsx` · F · R
- `MCPServerConfigForm.tsx` · S · R
- `MCPServerConfigList.tsx` · S · R
- `index.tsx` · F · R
- `sessionMetrics.ts` · S · R

### UI/components/Option/Admin/

- `AdminAudioInstallerCard.tsx` · S · R
- `AdminOperationsOverviewPage.tsx` · S · R
- `ApiKeyManagementPage.tsx` · F · R
- `BillingDashboardPage.tsx` · F · R
- `CollapsibleSection.tsx` · S · R
- `DataOpsPage.tsx` · F · R
- `LlamacppAdminPage.tsx` · F · R
- `LlamacppAssetsPanel.tsx` · S · R
- `LlamacppInventoryPanel.tsx` · S · R
- `LlamacppLaunchPanel.tsx` · S · R
- `LlamacppProfilesPanel.tsx` · S · R
- `LlamacppReadinessPanel.tsx` · S · R
- `LlamacppRuntimePanel.tsx` · S · R
- `MaintenancePage.tsx` · F · R
- `MlxAdminPage.tsx` · F · R
- `MonitoringDashboardPage.tsx` · F · R
- `OrgsTeamsPage.tsx` · F · R
- `RateLimitingPage.tsx` · F · R
- `RbacEditorPage.tsx` · F · R
- `RuntimeConfigPage.tsx` · F · U
- `ServerAdminPage.tsx` · F · R
- `ServerArgsEditor.tsx` · F · R
- `StatusBanner.tsx` · S · R
- `UsageAnalyticsPage.tsx` · F · R
- `WatchlistsPage.tsx` · F · U
- `admin-error-utils.ts` · S · R

### UI/components/Option/AgentRegistry/

- `index.tsx` · F · R

### UI/components/Option/AgentTasks/

- `index.tsx` · F · R

### UI/components/Option/Audio/

- `AudioPresetControls.tsx` · S · R
- `AudioReadinessStrip.tsx` · S · R
- `audio-error-classification.ts` · S · R
- `audio-readiness.ts` · S · R
- `comparison-provenance.ts` · S · R

### UI/components/Option/AudiobookStudio/

- `AudiobookStudioPage.tsx` · F · R

### UI/components/Option/AudiobookStudio/ChapterEditor/

- `ChapterItem.tsx` · S · R
- `ChapterList.tsx` · S · R
- `ChapterPreviewPlayer.tsx` · S · R
- `ChapterVoiceSelector.tsx` · S · R
- `SortableChapterItem.tsx` · S · R

### UI/components/Option/AudiobookStudio/ContentInput/

- `ImportFromKnowledgeBase.tsx` · S · R
- `TextEditor.tsx` · S · R

### UI/components/Option/AudiobookStudio/Generation/

- `GenerationPanel.tsx` · S · R

### UI/components/Option/AudiobookStudio/Output/

- `AudiobookPlayer.tsx` · S · R
- `OutputPanel.tsx` · S · R

### UI/components/Option/AudiobookStudio/ProjectManagement/

- `ProjectListView.tsx` · S · R
- `ProjectMetadataForm.tsx` · S · R

### UI/components/Option/Characters/

- `ActiveFilterChips.tsx` · F · R
- `AvatarField.tsx` · F · R
- `CharacterDialogs.tsx` · F · R
- `CharacterEditorForm.tsx` · F · R
- `CharacterGalleryCard.tsx` · S · R
- `CharacterListContent.tsx` · S · R
- `CharacterListToolbar.tsx` · S · R
- `CharacterPreview.tsx` · S · R
- `CharacterPreviewPopup.tsx` · S · R
- `CharactersWorkspace.tsx` · S · R
- `GenerateCharacterPanel.tsx` · S · R
- `GenerateFieldButton.tsx` · S · R
- `Manager.tsx` · F · R
- `characters-list-performance.ts` · S · U
- `import-state-model.ts` · S · U
- `search-utils.ts` · S · U
- `tag-manager-utils.ts` · S · R
- `utils.ts` · S · R

### UI/components/Option/Characters/hooks/

- `index.ts` · S · R
- `useCharacterBulkOps.tsx` · S · U
- `useCharacterCrud.tsx` · S · U
- `useCharacterData.tsx` · F · U
- `useCharacterFiltering.tsx` · S · U
- `useCharacterImportQueue.tsx` · F · U
- `useCharacterInlineEdit.tsx` · S · U
- `useCharacterModalState.tsx` · S · U
- `useCharacterQuickChat.tsx` · F · U
- `useCharacterTagManagement.tsx` · S · U
- `useCharacterVersionHistory.tsx` · S · U

### UI/components/Option/ChatWorkflows/

- `ChatWorkflowsPage.tsx` · F · R
- `index.tsx` · F · R

### UI/components/Option/ChatWorkspace/

- `ChatWorkspaceConsole.tsx` · S · R
- `ChatWorkspacePage.tsx` · S · R
- `ContextStagingCard.tsx` · S · R
- `InspectorRail.tsx` · S · R
- `WorkspaceChatPanel.tsx` · F · R
- `WorkspaceRail.tsx` · S · R
- `WorkspaceStatusStrip.tsx` · S · R
- `index.ts` · S · R
- `staging.ts` · S · R
- `types.ts` · S · U
- `workspaceIdentity.ts` · S · R

### UI/components/Option/Chatbooks/

- `ChatbooksPlaygroundPage.tsx` · F · R

### UI/components/Option/ChunkingPlayground/

- `ChunkCardView.tsx` · F · R
- `ChunkInlineView.tsx` · F · R
- `ChunkingCapabilitiesPanel.tsx` · S · R
- `ChunkingTemplatesPanel.tsx` · S · R
- `CompareView.tsx` · F · R
- `MediaSelector.tsx` · S · R
- `SampleTexts.tsx` · S · R
- `SaveAsTemplateModal.tsx` · S · R
- `SplitView.tsx` · S · R
- `constants.ts` · S · R
- `index.tsx` · F · R

### UI/components/Option/Collections/Digests/

- `DigestSchedulesPanel.tsx` · F · R

### UI/components/Option/Collections/Highlights/

- `HighlightCard.tsx` · F · R
- `HighlightEditor.tsx` · S · R
- `HighlightsList.tsx` · F · R

### UI/components/Option/Collections/ImportExport/

- `ImportExportPanel.tsx` · F · R

### UI/components/Option/Collections/ReadingList/

- `AddUrlModal.tsx` · S · R
- `ReadingItemCard.tsx` · S · R
- `ReadingItemDetail.tsx` · F · R
- `ReadingItemsList.tsx` · F · R
- `SavedSearchesMenu.tsx` · S · R
- `bulkActions.ts` · S · R

### UI/components/Option/Collections/Templates/

- `TemplateEditor.tsx` · S · R
- `TemplatePreview.tsx` · S · R
- `TemplatesList.tsx` · F · R

### UI/components/Option/Collections/common/

- `StatusBadge.tsx` · S · R
- `TagSelector.tsx` · S · R

### UI/components/Option/Collections/

- `index.tsx` · F · R

### UI/components/Option/Companion/

- `CompanionPage.tsx` · S · U

### UI/components/Option/CompanionHome/

- `CompanionHomePage.tsx` · S · R
- `CompanionHomeShell.tsx` · F · R
- `CustomizeHomeDrawer.tsx` · S · R
- `GettingStartedSection.tsx` · S · R
- `hooks.ts` · S · R
- `index.ts` · S · R
- `mission-cards.ts` · S · R

### UI/components/Option/CompanionHome/cards/

- `AutomationInboxCard.tsx` · S · R
- `CardShell.tsx` · S · R
- `GoalsFocusCard.tsx` · S · R
- `InboxPreviewCard.tsx` · S · R
- `NeedsAttentionCard.tsx` · S · R
- `ReadingQueueCard.tsx` · S · R
- `RecentActivityCard.tsx` · S · R
- `ResumeWorkCard.tsx` · S · R
- `WhatsNextCard.tsx` · S · R
- `factory.tsx` · S · R

### UI/components/Option/CompanionHome/hooks/

- `useMissionCards.ts` · S · R

### UI/components/Option/DataTables/

- `AddColumnModal.tsx` · F · R
- `CreateTableWizard.tsx` · S · R
- `DataTablesList.tsx` · S · R
- `DataTablesPage.tsx` · F · R
- `EditableCell.tsx` · S · R
- `EditableDataTable.tsx` · F · R
- `ExportMenu.tsx` · S · R
- `GenerationPanel.tsx` · S · R
- `SaveTablePanel.tsx` · S · R
- `SourceSelector.tsx` · F · R
- `TableDetailModal.tsx` · S · R
- `TablePreview.tsx` · F · R
- `index.tsx` · S · R

### UI/components/Option/Dictionaries/

- `DictionariesWorkspace.tsx` · F · R
- `DictionaryStatsModal.tsx` · F · R
- `DictionaryVersionHistoryModal.tsx` · S · R
- `Manager.tsx` · F · R
- `entryListUtils.ts` · S · R
- `importValidationUtils.ts` · S · R
- `listUtils.ts` · S · H

### UI/components/Option/Dictionaries/components/

- `DictionaryActionsCell.tsx` · S · R
- `DictionaryEntryBulkActions.tsx` · S · R
- `DictionaryEntryCreateForm.tsx` · S · R
- `DictionaryEntryEditForm.tsx` · S · R
- `DictionaryEntryEditPanel.tsx` · S · R
- `DictionaryEntryListSection.tsx` · S · R
- `DictionaryEntryManager.tsx` · S · R
- `DictionaryEntryToolsPanel.tsx` · S · R
- `DictionaryFormModal.tsx` · S · R
- `DictionaryImportModal.tsx` · F · R
- `DictionaryListSection.tsx` · S · R
- `DictionaryManagerOverlays.tsx` · S · R
- `DictionaryPreviewPanel.tsx` · S · R
- `DictionaryQuickAssignModal.tsx` · S · R
- `DictionaryValidationPanel.tsx` · S · R
- `DictionaryValidationStatusCell.tsx` · S · R
- `dictionaryEntryUtils.ts` · S · R
- `dictionaryFormPayloadUtils.ts` · S · R
- `dictionaryImportPreviewUtils.ts` · S · R
- `dictionaryStarterTemplates.ts` · S · R
- `focusUtils.ts` · S · R
- `useDictionariesAvailability.ts` · S · R
- `useDictionariesManagerState.ts` · S · R
- `useDictionaryChatContextNavigation.ts` · S · R
- `useDictionaryDeactivationConfirmation.ts` · S · R
- `useDictionaryEntriesPanel.ts` · S · R
- `useDictionaryEntryCreate.ts` · F · R
- `useDictionaryEntryData.ts` · F · R
- `useDictionaryEntryEdit.ts` · F · R
- `useDictionaryEntryListTable.ts` · S · R
- `useDictionaryEntryManagerActions.ts` · S · R
- `useDictionaryEntryManagerContext.ts` · F · R
- `useDictionaryEntryManagerPublicState.ts` · S · R
- `useDictionaryEntryManagerRowTableActions.ts` · S · R
- `useDictionaryEntryManagerShortcutBindings.ts` · S · R
- `useDictionaryEntryManagerShortcuts.ts` · S · R
- `useDictionaryEntryManagerState.ts` · F · R
- `useDictionaryEntryRowOperations.ts` · F · R
- `useDictionaryEntryTableColumns.tsx` · S · R
- `useDictionaryEntryTools.ts` · S · R
- `useDictionaryExportActions.ts` · S · R
- `useDictionaryFormManagement.ts` · S · R
- `useDictionaryImportExecution.ts` · S · R
- `useDictionaryImportFlow.ts` · S · R
- `useDictionaryImportMutation.ts` · S · R
- `useDictionaryImportState.ts` · S · R
- `useDictionaryInlineEdit.ts` · F · R
- `useDictionaryListData.ts` · F · R
- `useDictionaryManagerAvailabilityColumns.ts` · S · R
- `useDictionaryManagerColumns.ts` · S · R
- `useDictionaryManagerDataFlows.ts` · S · R
- `useDictionaryManagerDialogs.ts` · S · R
- `useDictionaryManagerEnvironment.ts` · S · R
- `useDictionaryManagerFocusRefs.ts` · S · R
- `useDictionaryManagerFocusRestoration.ts` · S · R
- `useDictionaryManagerFormDialogs.ts` · S · R
- `useDictionaryManagerListRenderProps.ts` · S · R
- `useDictionaryManagerListSectionProps.ts` · S · R
- `useDictionaryManagerOverlayProps.ts` · S · R
- `useDictionaryManagerOverlayRenderProps.ts` · S · R
- `useDictionaryManagerRenderProps.ts` · S · R
- `useDictionaryManagerRowActionControls.ts` · S · R
- `useDictionaryManagerShortcuts.ts` · S · R
- `useDictionaryManagerValidationColumns.ts` · S · R
- `useDictionaryManagerWorkflows.ts` · S · R
- `useDictionaryManagerWorkspaceControls.ts` · S · R
- `useDictionaryMetadata.ts` · S · R
- `useDictionaryPreviewDrafts.ts` · F · R
- `useDictionaryQuickAssign.ts` · S · R
- `useDictionaryRegexSafetyValidation.ts` · S · R
- `useDictionaryRowActions.ts` · F · R
- `useDictionaryTableColumns.tsx` · S · R
- `useDictionaryValidationAndActivation.ts` · S · R
- `useRestoreFocusOnClose.ts` · S · R
- `useValidationRowHighlight.ts` · S · R

### UI/components/Option/Documentation/

- `DocumentationPage.tsx` · F · R

### UI/components/Option/Evaluations/

- `EvaluationsPage.tsx` · F · R
- `EvaluationsPlaygroundPage.tsx` · F · R

### UI/components/Option/Evaluations/components/

- `CopyButton.tsx` · F · R
- `CreateEvaluationWizard.tsx` · S · R
- `DatasetUpload.tsx` · S · R
- `EvaluationRecoveryCallout.tsx` · F · R
- `EvaluationsBreadcrumb.tsx` · S · R
- `JsonEditor.tsx` · S · R
- `MetricsChart.tsx` · S · R
- `PollingIndicator.tsx` · S · R
- `RateLimitsWidget.tsx` · S · R
- `RunComparisonView.tsx` · S · R
- `StatusBadge.tsx` · S · R
- `VisualSpecBuilder.tsx` · S · R
- `index.ts` · S · R

### UI/components/Option/Evaluations/hooks/

- `index.ts` · S · U
- `useDatasets.ts` · F · R
- `useEvaluations.ts` · F · R
- `useHistory.ts` · F · R
- `useRecipes.ts` · F · R
- `useRuns.ts` · F · R
- `useSyntheticEval.ts` · F · R
- `useWebhooks.ts` · F · R

### UI/components/Option/Evaluations/tabs/

- `DatasetsTab.tsx` · F · R
- `EvaluationsTab.tsx` · F · R
- `HistoryTab.tsx` · F · R
- `RecipesTab.tsx` · S · R
- `RunsTab.tsx` · F · R
- `SyntheticReviewTab.tsx` · S · R
- `WebhooksTab.tsx` · S · R
- `index.ts` · S · U

### UI/components/Option/Evaluations/tabs/recipe-configs/

- `EmbeddingsModelSelectionConfig.tsx` · S · R
- `RagAnswerQualityConfig.tsx` · S · R
- `RagRetrievalTuningConfig.tsx` · S · R

### UI/components/Option/Evaluations/utils/

- `evalSpecSchemas.ts` · S · R
- `metricsFormatter.ts` · S · R

### UI/components/Option/Integrations/

- `IntegrationConnectionDrawer.tsx` · S · R
- `IntegrationManagementPage.tsx` · F · R
- `IntegrationPolicyPanel.tsx` · F · R
- `IntegrationProviderCard.tsx` · S · R

### UI/components/Option/Items/

- `ItemsWorkspace.tsx` · S · R

### UI/components/Option/KanbanPlayground/

- `ArchivedItemsDrawer.tsx` · F · R
- `BoardGallery.tsx` · F · R
- `BoardView.tsx` · F · R
- `CardDetailPanel.tsx` · F · R
- `ChecklistSection.tsx` · F · R
- `ImportPanel.tsx` · S · R
- `LabelManager.tsx` · F · R
- `index.tsx` · F · R
- `kanbanDateTime.ts` · S · R
- `useKanbanShortcuts.ts` · S · R

### UI/components/Option/Knowledge/

- `KnowledgeIcon.tsx` · S · R
- `RagDocsPerReplyHint.tsx` · S · R
- `index.tsx` · S · R

### UI/components/Option/Knowledge/utils/

- `unsupported-types.ts` · S · R

### UI/components/Option/KnowledgeQA/

- `AnswerPanel.tsx` · S · R
- `ConversationThread.tsx` · S · R
- `ExportDialog.tsx` · S · R
- `FollowUpInput.tsx` · S · R
- `HistorySidebar.tsx` · F · R
- `KnowledgeQAProvider.tsx` · F · R
- `SearchBar.tsx` · S · R
- `SearchDetailsPanel.tsx` · S · R
- `SetupDiagnostics.tsx` · S · R
- `SourceCard.tsx` · S · R
- `SourceList.tsx` · S · R
- `SourceViewerModal.tsx` · S · R
- `answerMarkdown.ts` · S · R
- `comparisonModel.ts` · S · R
- `conference-scope.ts` · S · R
- `constants.ts` · S · R
- `errorMessages.ts` · S · R
- `historyStorage.ts` · F · R
- `historyUtils.ts` · S · R
- `index.tsx` · F · R
- `querySuggestions.ts` · S · R
- `retryScheduler.ts` · S · R
- `scopeValidation.ts` · S · R
- `sourceHealth.ts` · S · R
- `sourceListUtils.ts` · S · R
- `trustState.ts` · S · R
- `trustSummary.ts` · S · R
- `types.ts` · S · U

### UI/components/Option/KnowledgeQA/SettingsPanel/

- `BasicSettings.tsx` · S · R
- `ExpertSettings.tsx` · S · R
- `PresetSelector.tsx` · S · R
- `index.tsx` · S · R

### UI/components/Option/KnowledgeQA/composer/

- `KnowledgeComposer.tsx` · S · R

### UI/components/Option/KnowledgeQA/context/

- `AnswerModelMenu.tsx` · S · R
- `CompactToolbar.tsx` · S · R
- `KnowledgeContextBar.tsx` · S · R

### UI/components/Option/KnowledgeQA/empty/

- `InlineRecentSessions.tsx` · S · R
- `KnowledgeReadyState.tsx` · S · R
- `recoveryState.ts` · S · U

### UI/components/Option/KnowledgeQA/evidence/

- `EvidenceRail.tsx` · S · R

### UI/components/Option/KnowledgeQA/history/

- `HistoryPane.tsx` · S · R

### UI/components/Option/KnowledgeQA/hooks/

- `useCitationPersistence.ts` · S · U
- `useKnowledgeQA.ts` · F · U
- `useLayoutMode.ts` · S · R
- `useSearchHistory.ts` · F · U

### UI/components/Option/KnowledgeQA/layout/

- `KnowledgeQALayout.tsx` · S · R

### UI/components/Option/KnowledgeQA/panels/

- `AnswerWorkspace.tsx` · S · R
- `LowQualityRecoveryBanner.tsx` · S · R
- `NoResultsRecovery.tsx` · S · R

### UI/components/Option/LandingHub/

- `LandingCard.tsx` · S · U
- `index.tsx` · S · U

### UI/components/Option/MCPHub/

- `AcpProfilesTab.tsx` · F · R
- `ApprovalPoliciesTab.tsx` · F · R
- `CapabilityMappingsTab.tsx` · F · R
- `DeploymentDiagnosticsPanel.tsx` · F · R
- `ExternalAccessSummary.tsx` · S · R
- `ExternalServersTab.tsx` · F · R
- `GovernanceAuditTab.tsx` · F · R
- `GovernancePacksTab.tsx` · F · R
- `McpHubPage.tsx` · S · R
- `PathScopesTab.tsx` · F · R
- `PermissionProfilesTab.tsx` · F · R
- `PersonaPolicySummary.tsx` · F · R
- `PolicyAssignmentsTab.tsx` · F · R
- `PolicyDocumentEditor.tsx` · F · R
- `SharedWorkspacesTab.tsx` · F · R
- `ToolCatalogsTab.tsx` · F · R
- `WorkspaceSetsTab.tsx` · F · R
- `governanceAuditHelpers.ts` · S · R
- `index.tsx` · S · R
- `mcpHubWorkflowConfig.ts` · S · R
- `policyHelpers.ts` · S · R
- `runtimeRefresh.ts` · S · R

### UI/components/Option/ModelPlayground/

- `DebugPanel.tsx` · F · R
- `ModelPlaygroundChat.tsx` · F · R
- `ParametersSidebar.tsx` · F · R
- `index.tsx` · F · R

### UI/components/Option/Models/

- `AddUpdateModelSettings.tsx` · S · U
- `AvailableModelsList.tsx` · S · R
- `CancelPullingModel.tsx` · S · U
- `ModelNicknameModal.tsx` · S · U
- `index.tsx` · S · R
- `modelsDisplayUtils.ts` · S · R

### UI/components/Option/ModerationPlayground/

- `AdvancedPanel.tsx` · S · R
- `BlocklistStudioPanel.tsx` · S · R
- `ModerationContextBar.tsx` · S · R
- `ModerationPlaygroundShell.tsx` · S · R
- `PolicySettingsPanel.tsx` · S · R
- `TestSandboxPanel.tsx` · S · R
- `UserOverridesPanel.tsx` · S · R
- `index.tsx` · S · R
- `moderation-utils.ts` · S · R

### UI/components/Option/ModerationPlayground/components/

- `BlocklistSyntaxRef.tsx` · S · R
- `CategoryPicker.tsx` · S · R
- `PolicyStatusBadges.tsx` · S · R
- `QuickTestInline.tsx` · S · R

### UI/components/Option/ModerationPlayground/hooks/

- `useBlocklist.ts` · S · R
- `useModerationContext.ts` · S · R
- `useModerationSettings.ts` · S · R
- `useModerationTest.ts` · S · R
- `useUserOverrides.ts` · S · R

### UI/components/Option/ModerationReview/

- `AuditTimeline.tsx` · S · R
- `BulkDecisionBar.tsx` · S · R
- `DecisionBar.tsx` · S · R
- `ModerationReviewShell.tsx` · F · R
- `ReviewItemDetail.tsx` · S · R
- `ReviewQueueList.tsx` · S · R
- `ReviewQueueToolbar.tsx` · S · R
- `ReviewStatePanels.tsx` · S · R
- `index.ts` · S · R
- `review-utils.ts` · S · R

### UI/components/Option/ModerationReview/hooks/

- `useModerationReviewQueue.ts` · F · R

### UI/components/Option/Onboarding/

- `CharacterChatOnboardingLane.tsx` · S · R
- `FirstSourceMilestonePrompt.tsx` · F · R
- `OnboardingConnectForm.tsx` · F · R
- `OnboardingWizard.tsx` · S · R
- `PostSetupApiRecovery.tsx` · F · R
- `ProgressItem.tsx` · S · R
- `SetupReadinessPanel.tsx` · F · R
- `UnifiedSetupWizard.tsx` · F · R
- `onboarding-diagnostics.ts` · S · R
- `validation.ts` · S · R

### UI/components/Option/Onboarding/steps/

- `AudioSetupStep.tsx` · S · R
- `FirstChatStep.tsx` · S · R
- `IngestDefaultsStep.tsx` · S · R
- `MultiUserExitPanel.tsx` · S · R
- `OptionalAdvancedStep.tsx` · S · R
- `PrivacySecurityStep.tsx` · S · R
- `ProviderSetupStep.tsx` · S · R
- `SetupPathStep.tsx` · S · R

### UI/components/Option/Playground/

- `AttachedResearchContextChip.tsx` · S · R
- `AttachmentsSummary.tsx` · S · R
- `CharacterChatReadinessPanel.tsx` · S · R
- `CharacterChatSessionsPanel.tsx` · S · R
- `ChatModelSelectorDropdown.tsx` · S · R
- `CompareToggle.tsx` · S · R
- `ComposerTextarea.tsx` · S · R
- `ComposerToolbar.tsx` · F · R
- `ComposerToolbarOverflow.tsx` · S · R
- `ContextFootprintPanel.tsx` · S · R
- `ConversationBranching.tsx` · S · R
- `CostEstimation.tsx` · S · R
- `JsonModeToggle.tsx` · S · R
- `MentionHighlighter.tsx` · S · U
- `MentionsDropdown.tsx` · S · R
- `ModelRecommendationsPanel.tsx` · S · R
- `ParameterPresets.tsx` · S · R
- `Playground.tsx` · F · R
- `PlaygroundChat.tsx` · F · R
- `PlaygroundChatErrorBanner.tsx` · S · R
- `PlaygroundCockpitShell.tsx` · S · R
- `PlaygroundCompareCluster.tsx` · F · R
- `PlaygroundComposerNotices.tsx` · S · R
- `PlaygroundCompositionPreview.tsx` · S · R
- `PlaygroundContextRail.tsx` · S · R
- `PlaygroundContextWindowModal.tsx` · S · R
- `PlaygroundEmpty.tsx` · S · R
- `PlaygroundEnhancedToolbar.tsx` · S · R
- `PlaygroundForm.tsx` · F · R
- `PlaygroundImageGenModal.tsx` · S · R
- `PlaygroundKnowledgeSection.tsx` · F · R
- `PlaygroundMcpControl.tsx` · S · R
- `PlaygroundMcpSettingsModal.tsx` · S · R
- `PlaygroundModeLauncher.tsx` · S · R
- `PlaygroundModelCatalogControls.tsx` · S · R
- `PlaygroundNewChat.tsx` · S · U
- `PlaygroundRailSection.tsx` · S · R
- `PlaygroundRawRequestModal.tsx` · S · R
- `PlaygroundRuntimeInspector.tsx` · S · R
- `PlaygroundSendControl.tsx` · S · R
- `PlaygroundSettings.tsx` · S · U
- `PlaygroundStartupTemplateModal.tsx` · F · R
- `PlaygroundStatusStrip.tsx` · S · R
- `PlaygroundToolsPopover.tsx` · S · R
- `ResearchRunStatusStack.tsx` · S · R
- `RolePlaySetupDrawer.tsx` · S · R
- `RolePlaySetupPreview.tsx` · S · R
- `SavedRolePlaySetupsPanel.tsx` · S · R
- `SessionInsightsPanel.tsx` · S · R
- `SidepanelImportedContextBanner.tsx` · S · R
- `SystemPromptTemplates.tsx` · S · R
- `TokenProgressBar.tsx` · S · R
- `VoiceChatIndicator.tsx` · S · R
- `VoiceModeSelector.tsx` · S · R
- `compare-interoperability.ts` · S · R
- `compare-normalized-preview.ts` · S · R
- `compare-preflight.ts` · S · R
- `compare-response-diff.ts` · S · R
- `conversation-summary-checkpoint.ts` · S · R
- `mobile-composer-layout.ts` · S · R
- `model-recommendations.ts` · S · R
- `playground-cockpit-actions.ts` · S · R
- `playground-cockpit-rail-styles.ts` · S · R
- `playground-cockpit-state.ts` · S · R
- `playground-cockpit-summaries.ts` · S · R
- `playground-composition-preview.ts` · S · R
- `playground-features.ts` · S · R
- `playground-shortcuts.ts` · S · R
- `playground-thread-search.ts` · S · R
- `research-chat-context.ts` · S · R
- `research-run-status.ts` · S · H
- `role-play-compatibility.ts` · S · R
- `role-play-scene.ts` · S · R
- `role-play-state.ts` · S · R
- `session-insights.ts` · S · R
- `startup-template-bundles.ts` · F · R
- `usage-metrics.ts` · S · R
- `useMobileComposerViewport.ts` · S · R

### UI/components/Option/Playground/hooks/

- `index.ts` · S · R
- `useComposerInput.tsx` · S · R
- `useContextWindow.ts` · S · R
- `useModelComparison.ts` · S · R
- `usePlaygroundAttachments.ts` · F · R
- `usePlaygroundContextItems.ts` · S · R
- `usePlaygroundImageGen.ts` · S · R
- `usePlaygroundPersistence.tsx` · S · R
- `usePlaygroundQueueManagement.ts` · S · R
- `usePlaygroundRawPreview.ts` · S · R
- `usePlaygroundSettings.ts` · S · R
- `usePlaygroundSubmit.ts` · F · R
- `usePlaygroundVoiceChat.ts` · S · R
- `usePromptTemplates.ts` · S · R
- `useSidepanelChatHandoffImport.ts` · S · R
- `utils.ts` · S · R

### UI/components/Option/PresentationStudio/

- `ExtensionStartPanel.tsx` · F · U
- `MediaRail.tsx` · F · R
- `PresentationStudioPage.tsx` · F · R
- `PresentationStudioStatusBadge.tsx` · S · R
- `ProjectWorkspace.tsx` · F · R
- `SlideEditorPane.tsx` · F · R
- `SlideRail.tsx` · S · R
- `VisualStyleManager.tsx` · S · R
- `VisualStylePicker.tsx` · S · R
- `presentationStudioReadiness.ts` · S · R

### UI/components/Option/Processed/

- `index.tsx` · S · R

### UI/components/Option/Prompt/

- `ConflictResolutionModal.tsx` · F · R
- `ContextualHint.tsx` · S · R
- `FacetedFilters.tsx` · S · R
- `FilterPresets.tsx` · S · R
- `ProjectSelector.tsx` · S · R
- `PromptActionsMenu.tsx` · S · R
- `PromptBodyContainer.tsx` · S · U
- `PromptBulkActionBar.tsx` · S · R
- `PromptDrawer.tsx` · F · R
- `PromptEditorPreview.tsx` · S · R
- `PromptFullPageEditor.tsx` · S · R
- `PromptGalleryCard.tsx` · S · R
- `PromptInspectorPanel.tsx` · S · R
- `PromptKeyboardShortcutsPanel.tsx` · S · U
- `PromptListTable.tsx` · S · R
- `PromptListToolbar.tsx` · S · R
- `PromptPageErrorBoundary.tsx` · S · R
- `PromptSidebar.tsx` · S · R
- `PromptStarterCards.tsx` · S · R
- `PromptsWorkspace.tsx` · F · R
- `SmartCollections.tsx` · S · R
- `SyncStatusBadge.tsx` · S · R
- `bulk-result-utils.ts` · S · R
- `copilot-prompts-utils.ts` · S · R
- `custom-prompts-utils.ts` · S · R
- `index.tsx` · F · R
- `prompt-collections-utils.ts` · S · R
- `prompt-import-error-utils.ts` · S · R
- `prompt-import-utils.ts` · S · R
- `prompt-length-utils.ts` · S · R
- `prompt-table-columns.tsx` · S · R
- `prompt-template-variable-utils.ts` · S · R
- `prompt-workspace-types.ts` · S · U
- `structured-prompt-utils.ts` · S · R
- `sync-batch-utils.ts` · S · R
- `trash-prompts-utils.ts` · S · R
- `useContextualHints.ts` · S · R
- `useFilterPresets.ts` · S · R
- `usePromptPaletteCommands.ts` · S · H
- `usePromptWorkspaceState.ts` · S · U
- `workspace-v1.ts` · S · U

### UI/components/Option/Prompt/Structured/

- `BlockEditorPanel.tsx` · S · R
- `BlockListPanel.tsx` · S · R
- `StructuredPromptEditor.tsx` · S · R
- `VariableEditorPanel.tsx` · S · R

### UI/components/Option/Prompt/Studio/Evaluations/

- `CreateEvaluationWizard.tsx` · S · R
- `EvaluationDetailPanel.tsx` · S · R
- `EvaluationsTab.tsx` · S · R

### UI/components/Option/Prompt/Studio/Optimizations/

- `CompareStrategiesModal.tsx` · S · R
- `CreateOptimizationWizard.tsx` · S · R
- `OptimizationProgressPanel.tsx` · S · R
- `OptimizationsTab.tsx` · S · R
- `strategyMetadata.ts` · S · R

### UI/components/Option/Prompt/Studio/Projects/

- `ProjectFormModal.tsx` · S · R
- `ProjectsTab.tsx` · S · R

### UI/components/Option/Prompt/Studio/Prompts/

- `ExecutePlayground.tsx` · F · R
- `PromptEditorDrawer.tsx` · F · R
- `StudioPromptsTab.tsx` · F · R
- `VersionHistoryDrawer.tsx` · S · R
- `execute-playground-provider-utils.ts` · S · R

### UI/components/Option/Prompt/Studio/

- `QueueHealthWidget.tsx` · S · R
- `StudioTabContainer.tsx` · F · R
- `queue-health-utils.ts` · S · R

### UI/components/Option/Prompt/Studio/TestCases/

- `TestCaseBulkPanel.tsx` · S · R
- `TestCaseFormModal.tsx` · S · R
- `TestCaseGenerateModal.tsx` · S · R
- `TestCaseRunModal.tsx` · S · R
- `TestCasesTab.tsx` · S · R

### UI/components/Option/Prompt/hooks/

- `usePromptBulkActions.tsx` · S · R
- `usePromptCollections.tsx` · S · R
- `usePromptEditor.tsx` · F · R
- `usePromptFilteredData.tsx` · F · R
- `usePromptImportExport.tsx` · S · R
- `usePromptInteractions.tsx` · F · R
- `usePromptSync.tsx` · S · R
- `usePromptUtilities.tsx` · S · R

### UI/components/Option/PromptStudio/

- `PromptStudioPlaygroundPage.tsx` · F · U

### UI/components/Option/PrototypeWorkspace/

- `PrototypeWorkspaceOwnerView.tsx` · F · R
- `PrototypeWorkspacePage.tsx` · F · R
- `PrototypeWorkspaceSessionView.tsx` · F · R
- `index.ts` · S · U
- `index.tsx` · F · R

### UI/components/Option/PublicShare/

- `index.tsx` · F · R

### UI/components/Option/Repo2Txt/

- `Repo2TxtPage.tsx` · F · R
- `fetchFilesWithConcurrency.ts` · F · R
- `index.ts` · F · R

### UI/components/Option/Repo2Txt/components/

- `AdvancedFilters.tsx` · S · R
- `FileTree.tsx` · F · R
- `OutputPanel.tsx` · S · R
- `ProviderSelector.tsx` · F · R

### UI/components/Option/Repo2Txt/formatter/

- `Formatter.ts` · S · R
- `TokenizerWorker.ts` · S · R

### UI/components/Option/Repo2Txt/providers/

- `BaseProvider.ts` · S · R
- `GitHubProvider.ts` · F · R
- `LocalProvider.ts` · F · R
- `types.ts` · F · U

### UI/components/Option/Repo2Txt/store/

- `fileTreeSlice.ts` · S · R
- `index.ts` · S · R
- `types.ts` · S · U

### UI/components/Option/Repo2Txt/workers/

- `tokenizer.worker.ts` · S · U

### UI/components/Option/ResearchWorkspace/ChatPane/

- `index.tsx` · F · R

### UI/components/Option/ResearchWorkspace/

- `PaneResizer.tsx` · S · R
- `ShareDialog.tsx` · F · R
- `SharedWorkspaceBanner.tsx` · S · R
- `SharedWorkspaceContext.tsx` · S · R
- `TransferSourcesModal.tsx` · S · R
- `WorkspaceACPHistoryModal.tsx` · S · R
- `WorkspaceAgentTaskHandoffModal.tsx` · S · R
- `WorkspaceBanner.tsx` · S · R
- `WorkspaceCapabilityRemediation.tsx` · S · R
- `WorkspaceHeader.tsx` · F · R
- `WorkspaceSandboxDiagnosticsPanel.tsx` · S · R
- `WorkspaceShortcutsModal.tsx` · F · R
- `WorkspaceStatusBar.tsx` · S · R
- `deep-research-bundle-import.ts` · S · R
- `drag-source.ts` · S · R
- `index.tsx` · F · R
- `research-workspace-capabilities.ts` · S · R
- `research-workspace-route-state.ts` · F · R
- `source-location-copy.ts` · S · R
- `undo-manager.ts` · S · R
- `use-source-list-view-state.ts` · F · R
- `workspace-banner-image.ts` · S · R
- `workspace-global-search.ts` · S · R
- `workspace-header.utils.ts` · S · R
- `workspace-server-reconcile.ts` · F · R

### UI/components/Option/ResearchWorkspace/SourcesPane/

- `AddSourceModal.tsx` · S · R
- `SourceAdvancedControls.tsx` · S · R
- `SourceFolderMembershipMenu.tsx` · S · R
- `SourceFolderTree.tsx` · S · R
- `index.tsx` · S · R
- `media-library-normalization.ts` · S · R
- `source-ingestion-utils.ts` · S · R
- `source-list-view.ts` · S · R

### UI/components/Option/ResearchWorkspace/StudioPane/

- `ArtifactModalContent.tsx` · S · R
- `QuickNotesSection.tsx` · F · R
- `TraceableArtifactDetail.tsx` · S · R
- `WorkProductTemplateChooser.tsx` · S · R
- `index.tsx` · F · R
- `literature-deep-research-launch.ts` · S · R
- `literature-workproducts.ts` · S · R
- `proposal-deep-research-verification.ts` · S · R

### UI/components/Option/ResearchWorkspace/StudioPane/hooks/

- `index.ts` · S · R
- `useArtifactExport.tsx` · F · R
- `useArtifactGeneration.tsx` · F · R
- `useAudioTtsSettings.tsx` · S · R
- `useQuizParsing.tsx` · S · R
- `useStudioDerivedState.tsx` · S · R

### UI/components/Option/STT/

- `ComparisonPanel.tsx` · S · R
- `HistoryPanel.tsx` · S · U
- `InlineSettingsPanel.tsx` · S · U
- `RecordingStrip.tsx` · F · R
- `SttPlaygroundPage.tsx` · F · R

### UI/components/Option/ScheduledTasks/

- `ReminderScheduleControls.tsx` · F · R
- `ReminderTaskEditor.tsx` · F · R
- `ScheduledTaskAutomationDefinitionEditor.tsx` · S · R
- `ScheduledTaskCreatePanel.tsx` · S · R
- `ScheduledTaskDetailDrawer.tsx` · S · R
- `ScheduledTaskOverview.tsx` · S · R
- `ScheduledTaskResultDetailDrawer.tsx` · S · R
- `ScheduledTaskResultsPanel.tsx` · S · R
- `ScheduledTaskTable.tsx` · S · R
- `ScheduledTasksPage.tsx` · F · R
- `WatchlistJobReadOnlyPanel.tsx` · S · U
- `WatchlistTaskActionLinks.tsx` · S · R
- `reminder-schedule-utils.ts` · S · R
- `scheduled-task-automation-status.ts` · S · R
- `scheduled-task-planned-template-copy.ts` · S · R
- `scheduled-task-result-links.ts` · S · U
- `scheduled-task-results.ts` · S · R
- `scheduled-task-route-state.ts` · S · R
- `scheduled-task-status.ts` · S · R
- `scheduled-task-template-capabilities.ts` · S · R
- `scheduled-task-templates.ts` · S · R

### UI/components/Option/Settings/

- `ChatSettings.tsx` · F · R
- `DiscoSkillsSettings.tsx` · S · R
- `FamilyGuardrailsWizard.tsx` · S · R
- `GuardianSettings.tsx` · F · R
- `ImageGenerationSettings.tsx` · F · R
- `ProviderKeysSettings.tsx` · S · R
- `QuickChatWorkflowGuidesSettings.tsx` · S · R
- `QuickIngestSettings.tsx` · F · R
- `SSTSettings.tsx` · S · R
- `SpeechSettings.tsx` · S · R
- `TTSModeSettings.tsx` · F · R
- `TldwBillingSettings.tsx` · S · R
- `TldwConnectionSettings.tsx` · F · R
- `TldwTimeoutSettings.tsx` · S · R
- `WorkspaceLinks.tsx` · S · R
- `about.tsx` · F · R
- `chatbooks.tsx` · F · R
- `data-management.tsx` · F · U
- `evaluations.tsx` · F · R
- `general-settings.tsx` · F · R
- `health-status.tsx` · F · R
- `health-summary.tsx` · S · U
- `model-settings.tsx` · F · U
- `prompt-studio.tsx` · F · R
- `prompt.tsx` · F · U
- `rag.tsx` · S · R
- `search-mode.tsx` · F · R
- `server-health-probe.ts` · F · R
- `sidepanel-rag.tsx` · S · U
- `splash.tsx` · F · R
- `system-settings.tsx` · F · R
- `tldw-connection-status.ts` · S · R
- `tldw-settings-tabs.tsx` · S · R
- `tldw.tsx` · F · R
- `ui-customization.tsx` · S · R

### UI/components/Option/Setup/

- `AudioInstallerPanel.tsx` · F · R
- `ReadinessSetupScreen.tsx` · F · U

### UI/components/Option/Setup/hooks/

- `useAudioInstaller.ts` · F · R
- `useSetupReadiness.ts` · F · U

### UI/components/Option/Share/

- `index.tsx` · S · R

### UI/components/Option/

- `SharedWithMe.tsx` · F · R
- `Sidebar.tsx` · F · H
- `productStatePrimitives.tsx` · S · R

### UI/components/Option/SharedWithMe/

- `index.tsx` · F · U

### UI/components/Option/Skills/

- `Manager.tsx` · S · R
- `SkillDrawer.tsx` · S · R
- `SkillPreview.tsx` · S · R
- `SkillsWorkspace.tsx` · S · R
- `skill-form-utils.ts` · S · R

### UI/components/Option/Sources/

- `SourceDetailPage.tsx` · F · R
- `SourceForm.tsx` · F · R
- `SourceItemsTable.tsx` · F · R
- `SourceListTable.tsx` · F · R
- `SourceStatusPanels.tsx` · F · R
- `SourcesAvailabilityGate.tsx` · F · R
- `SourcesWorkspacePage.tsx` · F · R
- `index.tsx` · F · U

### UI/components/Option/Speech/

- `RenderStrip.tsx` · S · R
- `SpeechPlaygroundPage.tsx` · F · R
- `TtsAdvancedTab.tsx` · S · R
- `TtsInspectorPanel.tsx` · S · R
- `TtsOutputTab.tsx` · S · R
- `TtsProviderStrip.tsx` · S · R
- `TtsStickyActionBar.tsx` · S · R
- `TtsVoiceTab.tsx` · S · R
- `VoicePickerModal.tsx` · S · R

### UI/components/Option/TTS/

- `TtsPlaygroundPage.tsx` · F · U
- `TtsProviderCatalog.tsx` · S · U
- `TtsProviderPanel.tsx` · S · U
- `VoiceCloningManager.tsx` · S · R

### UI/components/Option/Watchlists/AlertsTab/

- `AlertsTab.tsx` · F · R
- `index.ts` · S · U

### UI/components/Option/Watchlists/ItemsTab/

- `ItemsTab.tsx` · F · R
- `index.ts` · S · R
- `items-utils.ts` · S · R

### UI/components/Option/Watchlists/JobsTab/

- `FilterBuilder.tsx` · F · R
- `JobFormModal.tsx` · F · R
- `JobPreviewModal.tsx` · F · R
- `JobsTab.tsx` · F · R
- `SchedulePicker.tsx` · F · R
- `ScopeSelector.tsx` · F · R
- `clone-utils.ts` · S · R
- `duration-utils.ts` · S · R
- `email-utils.ts` · S · R
- `filter-preview.ts` · S · R
- `index.ts` · S · U
- `job-summaries.ts` · S · R
- `job-undo.ts` · S · R
- `output-presets.ts` · S · R
- `schedule-frequency.ts` · S · R
- `schedule-utils.ts` · S · R

### UI/components/Option/Watchlists/OutputsTab/

- `OutputPreviewDrawer.tsx` · S · R
- `OutputsTab.tsx` · F · R
- `ReportBuilderDrawer.tsx` · F · R
- `ReportEvidencePanel.tsx` · S · R
- `index.ts` · S · U
- `outputMetadata.ts` · S · R

### UI/components/Option/Watchlists/OverviewTab/

- `OverviewTab.tsx` · F · R
- `PipelineWizard.tsx` · S · R
- `index.ts` · S · U
- `pipeline-contract.ts` · S · R
- `pipeline-wizard-state.ts` · S · R
- `quick-setup.ts` · S · R

### UI/components/Option/Watchlists/RunsTab/

- `RunDetailDrawer.tsx` · S · R
- `RunsTab.tsx` · F · R
- `index.ts` · S · U
- `polling-utils.ts` · S · R
- `run-notifications.ts` · S · R
- `runs-filter-fetch.ts` · S · R

### UI/components/Option/Watchlists/SettingsTab/

- `SettingsTab.tsx` · S · R
- `index.ts` · S · U

### UI/components/Option/Watchlists/SetupWizard/

- `WatchlistSetupWizard.tsx` · S · U
- `index.ts` · S · R
- `watchlist-setup-model.ts` · S · U

### UI/components/Option/Watchlists/SourcesTab/

- `GroupsTree.tsx` · F · R
- `SourceFormModal.tsx` · S · R
- `SourceSeenDrawer.tsx` · S · R
- `SourcesBulkImport.tsx` · F · R
- `SourcesTab.tsx` · F · R
- `bulk-action-summary.ts` · S · R
- `check-now-utils.ts` · S · R
- `clone-utils.ts` · S · R
- `empty-state.ts` · S · R
- `group-hierarchy.ts` · S · R
- `index.ts` · S · U
- `opml-preflight.ts` · S · R
- `source-settings.ts` · S · R
- `source-undo.ts` · S · R
- `source-usage.ts` · S · R
- `sourceStatus.ts` · S · R

### UI/components/Option/Watchlists/TemplatesTab/

- `FlowCheckDiffPanel.tsx` · S · R
- `TemplateCodeEditor.tsx` · S · R
- `TemplateEditor.tsx` · F · R
- `TemplatePreviewPane.tsx` · F · R
- `TemplateSnippetPalette.tsx` · S · R
- `TemplateVariablesPanel.tsx` · S · R
- `TemplatesTab.tsx` · F · R
- `VisualComposerPane.tsx` · S · R
- `composer-roundtrip.ts` · S · R
- `composer-types.ts` · S · R
- `index.ts` · S · U
- `template-context-schema.ts` · S · R
- `template-mode.ts` · S · R
- `template-recipes.ts` · S · R
- `template-usage.ts` · S · R

### UI/components/Option/Watchlists/

- `WatchlistsPlaygroundPage.tsx` · F · R
- `index.ts` · S · U
- `watchlist-selection.ts` · S · R

### UI/components/Option/Watchlists/shared/

- `CronDisplay.tsx` · S · R
- `StatusTag.tsx` · S · R
- `WatchlistsCommandPalette.tsx` · S · R
- `WatchlistsEmptyState.tsx` · S · R
- `WatchlistsHealthBar.tsx` · F · R
- `WatchlistsHelpTooltip.tsx` · S · R
- `WatchlistsMobileNavigation.tsx` · F · R
- `focus-management.ts` · S · R
- `help-docs.ts` · S · R
- `index.ts` · S · R
- `onboarding-path.ts` · S · R
- `runStatus.ts` · S · R
- `scale-benchmark.ts` · S · U
- `scale-profiles.ts` · S · U
- `templateNames.ts` · S · R
- `useWatchlistsKeyboardShortcuts.ts` · S · R
- `useWatchlistsViewport.ts` · S · R
- `watchlists-error.ts` · S · R
- `watchlists-modal-layout.ts` · S · R

### UI/components/Option/Workspaces/

- `WorkspaceCreateDialog.tsx` · S · R
- `WorkspaceList.tsx` · S · R
- `WorkspaceMetadataDialog.tsx` · S · R
- `WorkspaceProjectRootPanel.tsx` · S · R
- `WorkspaceReconciliationPanel.tsx` · S · R
- `WorkspacesManagerPage.tsx` · F · R
- `workspace-local-reconciliation.ts` · S · R
- `workspace-manager-copy.ts` · S · U
- `workspace-manager-models.ts` · F · R

### UI/components/Option/WorldBooks/

- `Manager.tsx` · F · R
- `WorldBookBudgetBar.tsx` · F · R
- `WorldBookDetailPanel.tsx` · S · R
- `WorldBookEmptyState.tsx` · S · R
- `WorldBookEntryManager.tsx` · S · R
- `WorldBookForm.tsx` · S · R
- `WorldBookListPanel.tsx` · S · R
- `WorldBookTestMatchingModal.tsx` · F · R
- `WorldBookToolbar.tsx` · S · R
- `WorldBooksWorkspace.tsx` · F · R
- `entryParsers.ts` · S · R
- `worldBookBulkActionUtils.ts` · S · R
- `worldBookBulkUtils.ts` · S · R
- `worldBookEntryUtils.ts` · S · R
- `worldBookFormUtils.ts` · S · R
- `worldBookGlobalStatsUtils.ts` · S · R
- `worldBookInteropUtils.ts` · S · R
- `worldBookLabelUtils.ts` · S · R
- `worldBookListUtils.ts` · S · R
- `worldBookManagerUtils.ts` · S · R
- `worldBookRelationshipUtils.ts` · S · R
- `worldBookStatsUtils.ts` · S · R

### UI/components/Option/WorldBooks/hooks/

- `useWorldBookBulkActions.tsx` · F · R
- `useWorldBookFiltering.tsx` · F · R
- `useWorldBookImportExport.tsx` · S · R
- `useWorldBookTestMatching.tsx` · F · R

### UI/components/Option/WritingPlayground/

- `AIAgentTab.tsx` · F · R
- `CharacterWorldTab.tsx` · F · R
- `FeedbackTab.tsx` · S · R
- `ManuscriptTreePanel.tsx` · S · R
- `ResearchTab.tsx` · S · R
- `WritingActionBar.tsx` · S · R
- `WritingAnalysisModalHost.tsx` · F · R
- `WritingPlayground.types.ts` · S · U
- `WritingPlaygroundActiveSessionGuard.tsx` · S · R
- `WritingPlaygroundDiagnostics.types.ts` · S · U
- `WritingPlaygroundDiagnosticsPanel.tsx` · S · R
- `WritingPlaygroundEditorPanel.tsx` · S · R
- `WritingPlaygroundInspectorPanel.tsx` · S · R
- `WritingPlaygroundLibraryPanel.tsx` · S · R
- `WritingPlaygroundModalHost.tsx` · S · R
- `WritingPlaygroundResponseInspectorCard.tsx` · S · R
- `WritingPlaygroundShell.tsx` · S · R
- `WritingPlaygroundTokenInspectorCard.tsx` · S · R
- `WritingPlaygroundWordcloudCard.tsx` · S · R
- `WritingRevisionDiff.tsx` · S · R
- `WritingRevisionQueue.tsx` · S · R
- `WritingTipTapEditor.tsx` · F · R
- `WritingWorldInfoImportControls.tsx` · S · R
- `extra-body-utils.ts` · S · R
- `feedback-constants.ts` · S · R
- `index.tsx` · F · R
- `index.tsx.bak` · I · U
- `writing-context-preview-utils.ts` · S · U
- `writing-context-utils.ts` · S · R
- `writing-diagnostics-utils.ts` · S · R
- `writing-editor-actions-utils.ts` · S · R
- `writing-editor-adapter.ts` · S · R
- `writing-generation-stats-utils.ts` · S · R
- `writing-layout-utils.ts` · S · R
- `writing-logit-bias-utils.ts` · S · R
- `writing-logprob-utils.ts` · S · R
- `writing-response-inspector-utils.ts` · S · U
- `writing-revision-presets.ts` · S · R
- `writing-revision-prompt-utils.ts` · S · R
- `writing-revision-types.ts` · S · U
- `writing-revision-utils.ts` · S · R
- `writing-session-import-utils.ts` · F · U
- `writing-snapshot-import-utils.ts` · F · U
- `writing-speech-settings-utils.ts` · S · R
- `writing-speech-utils.ts` · S · R
- `writing-stop-mode-utils.ts` · S · R
- `writing-template-import-utils.ts` · S · U
- `writing-template-theme-utils.ts` · S · U
- `writing-theme-import-utils.ts` · S · U
- `writing-tiptap-utils.ts` · S · R
- `writing-token-utils.ts` · S · U
- `writing-wordcloud-utils.ts` · S · U
- `writing-workspace-mode-prefs.ts` · S · U
- `writing-workspace-mode-utils.ts` · S · U
- `writing-world-info-transfer-utils.ts` · S · R
- `writing-world-info-utils.ts` · S · U

### UI/components/Option/WritingPlayground/extensions/

- `AIAnnotationExtension.ts` · S · R
- `CitationExtension.ts` · S · R
- `SceneBreakExtension.ts` · S · R

### UI/components/Option/WritingPlayground/hooks/

- `index.ts` · S · R
- `useWritingContextComposition.ts` · S · U
- `useWritingFeedback.ts` · S · U
- `useWritingGenerationSettings.ts` · S · U
- `useWritingImportExport.ts` · S · U
- `useWritingInspectorPanels.ts` · S · U
- `useWritingRevisions.ts` · S · R
- `useWritingSessionManagement.ts` · F · U
- `useWritingTemplateLibrary.ts` · S · U
- `utils.ts` · F · R

### UI/components/Option/WritingPlayground/modals/

- `ConnectionWebModal.tsx` · F · R
- `EventLineModal.tsx` · S · R
- `PlotTrackerModal.tsx` · S · R
- `StoryPulseModal.tsx` · S · R

### UI/components/PersonaGarden/

- `ArchetypeCard.tsx` · S · R
- `ArchetypePickerStep.tsx` · S · R
- `AssistantDefaultsPanel.tsx` · S · R
- `AssistantSetupWizard.tsx` · S · R
- `AssistantVoiceCard.tsx` · S · R
- `BuddyDraftReviewPanel.tsx` · S · R
- `BuddyGuidedBuilder.tsx` · S · R
- `BuddyImportFormatPanel.tsx` · S · R
- `BuddySourcePicker.tsx` · S · R
- `BuddyStarterCatalogPicker.tsx` · S · R
- `BuddyStateConfigurationPanel.tsx` · S · R
- `CommandAnalyticsSummary.tsx` · S · R
- `CommandsPanel.tsx` · S · R
- `ConnectionsPanel.tsx` · S · R
- `ExemplarImportPanel.tsx` · S · R
- `FirstRunBanner.tsx` · S · R
- `FirstRunGate.tsx` · F · H
- `LiveSessionPanel.tsx` · S · R
- `MCPAccessControlTier.tsx` · S · U
- `MCPExternalCatalog.tsx` · S · U
- `MCPModuleToggleGrid.tsx` · S · U
- `MCPServerCatalogCard.tsx` · S · U
- `McpToolPicker.tsx` · S · R
- `PersonaBuddyDiagnosticsPanel.tsx` · S · R
- `PersonaGardenTabs.tsx` · S · R
- `PersonaSetupAnalyticsCard.tsx` · S · R
- `PersonaSetupHandoffCard.tsx` · S · R
- `PersonaSetupStatusCard.tsx` · S · R
- `PersonaTurnDetectionControls.tsx` · S · R
- `PersonaTurnDetectionFeedbackCard.tsx` · S · R
- `PoliciesPanel.tsx` · S · R
- `ProfilePanel.tsx` · S · R
- `ScopesPanel.tsx` · S · R
- `SetupSafetyConnectionsStep.tsx` · S · R
- `SetupStarterCommandsStep.tsx` · S · R
- `SetupTestAndFinishStep.tsx` · S · R
- `StateDocsPanel.tsx` · F · R
- `TestLabPanel.tsx` · S · R
- `ToolsConnectionsStep.tsx` · S · U
- `VisualBuddySetupChoiceCard.tsx` · S · R
- `VisualPackEditor.tsx` · S · R
- `VisualPackReusePanel.tsx` · F · R
- `VoiceExamplesPanel.tsx` · S · R
- `buddyBuilderArchive.ts` · S · R
- `buddyBuilderState.ts` · S · R
- `personaBuddyDiagnostics.ts` · S · R
- `personaSetupProgress.ts` · S · R
- `personaStarterCommandTemplates.ts` · S · R
- `personaVisualGenerationReadiness.ts` · S · R
- `personaVisualManagementSummary.ts` · S · R

### UI/components/Quiz/

- `QuizPlayground.tsx` · F · R
- `QuizWorkspace.tsx` · F · R
- `navigation.ts` · S · U
- `stateKeys.ts` · S · R

### UI/components/Quiz/components/

- `QuizMarkdown.tsx` · F · R
- `QuizRemediationPanel.tsx` · S · R
- `SourceCitations.tsx` · S · R

### UI/components/Quiz/hooks/

- `index.ts` · S · R
- `quizSubmissionQueue.ts` · F · R
- `useQuizAutoSave.ts` · F · R
- `useQuizQueries.ts` · S · R
- `useQuizTimer.ts` · F · R

### UI/components/Quiz/tabs/

- `CreateTab.tsx` · S · R
- `GenerateTab.tsx` · F · R
- `ManageTab.tsx` · S · R
- `ResultsTab.tsx` · F · R
- `TakeQuizTab.tsx` · F · R
- `index.ts` · S · U

### UI/components/Quiz/utils/

- `errorMessages.ts` · S · U
- `fillBlankAnswer.ts` · S · R
- `matchingAnswer.ts` · S · R
- `optionShuffle.ts` · S · R
- `sourceBundle.ts` · S · R

### UI/components/Review/

- `ComparisonSplit.tsx` · S · R
- `ConferenceCollectionReview.tsx` · F · R
- `ContentRenderer.tsx` · S · R
- `InContentSearch.tsx` · S · R
- `MediaBulkToolbar.tsx` · S · R
- `MediaReviewBatchBar.tsx` · S · R
- `MediaReviewFilterSidebar.tsx` · S · R
- `MediaReviewPage.tsx` · F · R
- `MediaReviewReadingPane.tsx` · S · R
- `MediaReviewResultsList.tsx` · F · R
- `MediaTrashPage.tsx` · F · R
- `PromptDropdown.tsx` · S · U
- `ResizablePanels.tsx` · S · R
- `ReviewPage.tsx` · S · U
- `SectionNavigator.tsx` · S · R
- `ViewMediaPage-Old.tsx` · S · U
- `ViewMediaPage.tsx` · F · R
- `card-content-density.ts` · S · R
- `content-filtering-progress.ts` · S · R
- `filter-chip-priority.ts` · S · R
- `interaction-context.ts` · S · R
- `media-multi-batch-actions.ts` · S · R
- `media-review-types.ts` · S · R
- `mediaFilterParams.ts` · S · R
- `mediaKinds.ts` · S · R
- `mediaMetadataSearchRequest.ts` · S · R
- `mediaPermalink.ts` · F · R
- `mediaSearchRequest.ts` · F · R
- `mediaTypeCache.ts` · F · R
- `reading-pane-section-navigation.ts` · S · R
- `stack-virtualization.ts` · S · R
- `usePromptSearch.ts` · S · U

### UI/components/Review/hooks/

- `useMediaKeyboardShortcuts.ts` · S · R
- `useMediaNavigationState.ts` · F · R
- `useMediaReviewActions.tsx` · S · R
- `useMediaReviewKeyboard.ts` · S · R
- `useMediaReviewState.ts` · F · R
- `useMediaSearch.ts` · F · R
- `useMediaSelection.ts` · S · R
- `useMediaViewPreferences.ts` · S · R
- `useSyncedScroll.ts` · S · R

### UI/components/Select/

- `LoadingIndicator.tsx` · S · U
- `index.tsx` · S · U

### UI/components/

- `ShortcutConfig.tsx` · S · U

### UI/components/Sidepanel/Chat/

- `ArtifactsPanel.tsx` · S · R
- `BulkFolderPickerModal.tsx` · S · H
- `BulkTagPickerModal.tsx` · S · H
- `CharacterControlsSheet.tsx` · S · R
- `CharacterSelect.tsx` · S · R
- `ConnectionBanner.tsx` · S · R
- `ConnectionStatusIndicator.tsx` · S · R
- `ContextChips.tsx` · S · R
- `ControlRow.tsx` · S · R
- `ConversationContextMenu.tsx` · S · R
- `ConversationContextPopover.tsx` · S · R
- `FeedbackButtons.tsx` · S · R
- `FeedbackModal.tsx` · S · R
- `FolderPickerModal.tsx` · S · R
- `MentionsMenu.tsx` · S · R
- `ModeToggle.tsx` · S · H
- `ModelParamsPanel.tsx` · S · R
- `RagSearchBar.tsx` · S · U
- `SaveStatusIcon.tsx` · S · U
- `Sidebar.tsx` · S · R
- `SidepanelHeaderSimple.tsx` · S · R
- `SlashCommandMenu.tsx` · S · R
- `SourceFeedback.tsx` · S · R
- `StatusDot.tsx` · S · R
- `TemporaryChatBadge.tsx` · S · U
- `ToolCallBlock.tsx` · S · R
- `TtsClipsDrawer.tsx` · S · H
- `body.tsx` · S · R
- `conversation-context-utils.ts` · S · R
- `empty.tsx` · S · R
- `form.tsx` · F · R
- `sidepanel-chat-handoff-context.ts` · S · R

### UI/components/Sidepanel/Chat/hooks/

- `useRagFilterPanel.tsx` · S · U
- `useRagResultsDisplay.tsx` · S · U
- `useRagSearchHistory.tsx` · S · U
- `useRagSearchState.tsx` · S · U

### UI/components/Sidepanel/Clipper/

- `ClipDestinationFields.tsx` · S · U
- `ClipEnhancementFields.tsx` · S · U
- `ClipPreview.tsx` · S · U
- `WebClipperPanel.tsx` · S · U

### UI/components/Sidepanel/Notes/

- `NoteQuickSaveModal.tsx` · S · R

### UI/components/Sidepanel/Settings/

- `CitationDictionarySettings.tsx` · S · U
- `body.tsx` · S · U
- `header.tsx` · S · U

### UI/components/StudySuggestions/

- `StudySuggestionsPanel.tsx` · S · R
- `TopicBuilder.tsx` · S · R

### UI/components/StudySuggestions/hooks/

- `useStudySuggestions.ts` · S · R

### UI/components/Timeline/

- `GraphCanvas.tsx` · S · H
- `NodeInfoPanel.tsx` · S · H
- `TimelineModal.tsx` · S · H
- `TimelineToolbar.tsx` · S · H
- `index.ts` · S · H

### UI/components/WorkflowEditor/

- `ExecutionPanel.tsx` · F · R
- `NodeConfigPanel.tsx` · F · R
- `NodePalette.tsx` · F · R
- `WorkflowCanvas.tsx` · F · R
- `WorkflowEditor.tsx` · F · R
- `connection-validation.ts` · S · R
- `dynamic-options.ts` · S · R
- `index.ts` · S · R
- `keyboard-shortcuts.ts` · S · R
- `schema-utils.ts` · S · R
- `step-icons.ts` · S · R
- `step-registry.ts` · S · R

### UI/components/WorkflowEditor/nodes/

- `WorkflowNode.tsx` · S · R

### UI/components/ui/feedback/

- `EmptyState.tsx` · F · R
- `LoadingState.tsx` · F · R
- `index.ts` · S · H

### UI/components/ui/

- `index.ts` · S · H

### UI/components/ui/layout/

- `ModalFooter.tsx` · F · U
- `index.ts` · S · H

### UI/components/ui/primitives/

- `Alert.tsx` · S · H
- `Badge.tsx` · S · R
- `badgeUtils.ts` · S · H
- `index.ts` · S · H

### UI/components/ui/state/

- `ActionGroup.tsx` · F · H
- `DiagnosticRow.tsx` · S · H
- `PermissionNotice.tsx` · F · H
- `RecoveryCallout.tsx` · F · H
- `SetupRequiredPanel.tsx` · S · H
- `StatePanel.tsx` · F · H
- `capability-state.ts` · F · H
- `index.ts` · S · H

### UI/config/

- `connection-timing.ts` · S · H
- `constants.ts` · S · R
- `platform.ts` · S · H
- `ui-constants.ts` · S · R

### UI/constants/

- `disco-skills.ts` · S · R

### UI/context/

- `FontSizeProvider.tsx` · F · H
- `demo-mode.tsx` · F · H
- `index.tsx` · F · H

### UI/data/

- `actor-presets.ts` · S · U
- `character-prompt-presets.ts` · S · H
- `character-templates.ts` · S · R
- `ocr-language.ts` · S · H
- `settings-index.ts` · S · H
- `splash-ascii-art.ts` · F · H
- `splash-cards.ts` · F · H
- `splash-messages.ts` · F · H
- `splash-source-snapshot.ts` · S · U

### UI/db/dexie/

- `audiobook-projects.ts` · F · R
- `branch.ts` · F · H
- `chat.ts` · F · H
- `drafts.ts` · S · R
- `firefox-sync.ts` · F · R
- `helpers.ts` · F · H
- `migration.ts` · F · H
- `models.ts` · S · H
- `nickname.ts` · S · H
- `processed.ts` · S · R
- `schema.ts` · F · H
- `stt-recordings.ts` · S · R
- `tts-clips.ts` · S · H
- `types.ts` · F · H

### UI/db/

- `index.ts` · F · H
- `model-provider-utils.ts` · S · H
- `models.ts` · S · H
- `nickname.ts` · S · H

### UI/design-system/

- `index.ts` · S · H
- `states.ts` · F · H

### UI/entries/

- `background.ts` · S · U
- `copilot-popup.content.tsx` · S · U
- `hf-pull.content.ts` · S · U
- `web-clipper.content.ts` · F · U

### UI/entries/options/

- `App.tsx` · S · U
- `index.html` · I · U
- `main.tsx` · S · U

### UI/entries/shared/

- `AppShell.tsx` · F · U
- `apps.tsx` · S · U
- `background-init.ts` · S · U
- `ingest-payloads.ts` · F · H
- `messaging.ts` · S · U
- `notification-subscription.ts` · S · U
- `options-app.tsx` · S · U
- `quick-ingest-session-runtime.ts` · S · U
- `router-utils.tsx` · S · U
- `sidepanel-app.tsx` · S · U

### UI/entries/sidepanel/

- `App.tsx` · S · U
- `index.html` · I · U
- `main.tsx` · S · U

### UI/hooks/chat-helper/

- `index.ts` · S · H

### UI/hooks/chat-modes/

- `chatModePipeline.ts` · S · H
- `continueChatMode.ts` · S · H
- `documentChatMode.ts` · S · H
- `normalChatMode.ts` · S · H
- `ragMode.ts` · S · H
- `tabChatMode.ts` · S · H

### UI/hooks/chat/

- `abort-turn-cleanup.ts` · S · H
- `characterPersistOutcome.ts` · S · H
- `chat-action-utils.ts` · F · H
- `compare-constants.ts` · S · H
- `effective-assistant-state.ts` · S · H
- `personaServerChat.ts` · S · H
- `useCharacterChatMode.ts` · S · U
- `useChatActions.ts` · F · H
- `useChatBaseState.ts` · S · H
- `useChatSettingsRecord.ts` · S · H
- `useClearChat.ts` · S · H
- `useCompareMode.ts` · S · H
- `useCompareSubmit.ts` · F · U
- `useConversationContextComposition.ts` · S · R
- `useDynamicUIActionBridge.ts` · S · R
- `useFileUpload.ts` · F · H
- `useImageEventSync.ts` · S · U
- `useMessageOperations.ts` · S · U
- `usePromptPersistence.ts` · S · H
- `useQueuedRequests.ts` · S · R
- `useRagSettings.ts` · S · H
- `useSelectServerChat.ts` · S · H
- `useSelectedModel.ts` · S · H
- `useServerChatHistoryId.ts` · S · H
- `useServerChatLoader.ts` · F · H

### UI/hooks/document-workspace/

- `index.ts` · S · R
- `offlineQueue.ts` · F · R
- `request-retry.ts` · S · U
- `useAnnotationSync.ts` · F · R
- `useAnnotations.ts` · F · U
- `useCitation.ts` · S · R
- `useDocumentChat.ts` · F · R
- `useDocumentFigures.ts` · S · U
- `useDocumentInsights.ts` · S · U
- `useDocumentMetadata.ts` · S · R
- `useDocumentQuiz.ts` · F · R
- `useDocumentReferences.ts` · S · U
- `useDocumentTTS.ts` · F · R
- `useEpubOutline.ts` · S · R
- `useEpubReader.ts` · F · U
- `useEpubSearch.ts` · F · U
- `useEpubSettings.ts` · F · R
- `usePdfOutline.ts` · S · R
- `usePdfSearch.ts` · F · R
- `useReadingProgress.ts` · F · U
- `useResizablePanel.ts` · S · R
- `useTextSelection.ts` · S · R
- `useTranslate.ts` · S · R

### UI/hooks/handlers/

- `messageHandlers.ts` · F · H

### UI/hooks/keyboard/

- `index.ts` · S · R
- `useKeyboardShortcuts.ts` · S · H
- `useShortcutConfig.ts` · F · H

### UI/hooks/

- `personaWakeDetector.ts` · S · R
- `playground-session-restore.ts` · S · R
- `use-ingestion-sources.ts` · F · R
- `useACPAgents.ts` · S · U
- `useACPSession.tsx` · F · R
- `useActorWorldBooks.ts` · S · H
- `useAntdMessage.ts` · S · H
- `useAntdModal.ts` · S · H
- `useAntdNotification.ts` · S · H
- `useAntdVariants.ts` · S · U
- `useArchetypeCatalog.ts` · S · R
- `useArchetypePreview.ts` · S · U
- `useAudioPresets.ts` · S · R
- `useAudioRecorder.ts` · F · R
- `useAudioSourceCatalog.tsx` · S · R
- `useAudioSourcePreferences.tsx` · S · R
- `useAudiobookGeneration.tsx` · F · R
- `useAudiobookProjects.ts` · F · R
- `useAutoButtonTitles.ts` · S · U
- `useBackgroundMessage.tsx` · S · R
- `useBulkChatOperations.ts` · S · H
- `useCanonicalConnectionConfig.ts` · F · R
- `useCharacterGeneration.ts` · S · R
- `useCharacterGreeting.ts` · S · R
- `useCharacterShortcuts.ts` · S · R
- `useChatModelsSelect.ts` · S · H
- `useChatMoodBadgePreference.ts` · S · R
- `useChatSettings.ts` · F · R
- `useChatWorkflows.ts` · S · R
- `useComparisonTranscribe.ts` · S · U
- `useComposerEvents.tsx` · S · R
- `useComposerFocus.ts` · S · R
- `useComputedTokens.ts` · S · U
- `useConfirmModal.ts` · S · R
- `useConnectionState.ts` · S · H
- `useDarkmode.tsx` · S · H
- `useDebounce.tsx` · F · H
- `useDictationStrategy.tsx` · S · R
- `useDiscoSkills.ts` · S · R
- `useDraftPersistence.tsx` · S · R
- `useDropZone.tsx` · S · U
- `useDynamicTextareaSize.tsx` · S · R
- `useFeatureFlags.ts` · S · H
- `useFeedback.tsx` · S · R
- `useFirstRunCheck.ts` · S · H
- `useFormDraft.ts` · S · R
- `useI18n.tsx` · F · R
- `useImplicitFeedback.tsx` · S · R
- `useKeyboardShortcuts.ts` · S · H
- `useLayoutEffectsOwner.ts` · S · H
- `useLoadLocalConversation.ts` · F · R
- `useLocal.tsx` · S · U
- `useMCPConnectionTest.ts` · S · U
- `useMCPServerCatalog.ts` · S · U
- `useMcpTools.tsx` · S · R
- `useMediaNavigation.ts` · S · R
- `useMediaQuery.ts` · F · H
- `useMediaReadingProgress.ts` · S · R
- `useMessage.routing.ts` · S · H
- `useMessage.tsx` · F · R
- `useMessageOption.tsx` · F · H
- `useMicStream.ts` · F · R
- `useMigration.tsx` · S · H
- `useMultiRenderState.ts` · S · R
- `useNotificationCount.ts` · S · U
- `useOmniSearchDeps.tsx` · S · U
- `usePersonaGardenRouteBootstrap.ts` · F · R
- `usePersonaLiveControl.tsx` · S · H
- `usePersonaLiveVoiceController.tsx` · S · R
- `usePersonaSetupWizard.ts` · S · R
- `usePlaygroundSessionPersistence.tsx` · S · R
- `usePostOnboardingMediaReadiness.ts` · S · R
- `usePresentationStudioAutosave.tsx` · F · R
- `usePrototypeWorkspaces.ts` · S · R
- `useQuickChat.tsx` · F · H
- `useResolvedPersonaVoiceDefaults.tsx` · S · R
- `useScrollToServerCard.ts` · S · R
- `useSelectedAssistant.ts` · F · H
- `useSelectedCharacter.ts` · S · H
- `useSelectionKeyboard.ts` · S · R
- `useServerCapabilities.ts` · S · H
- `useServerChatHistory.ts` · S · H
- `useServerDictation.tsx` · S · R
- `useServerOnline.ts` · S · H
- `useServerUrlHint.ts` · S · U
- `useSessionPersistence.ts` · F · R
- `useSetting.ts` · F · H
- `useSetupOnboarding.ts` · S · R
- `useSetupReadinessSummary.ts` · S · R
- `useSharing.ts` · F · R
- `useSidepanelInit.ts` · S · U
- `useSimpleForm.ts` · S · R
- `useSlashCommands.tsx` · S · R
- `useSmartScroll.tsx` · S · R
- `useSpeechRecognition.tsx` · S · R
- `useSplashScreen.ts` · F · H
- `useStorageMigrations.ts` · S · H
- `useStorageQuota.ts` · S · R
- `useStreamingAudioPlayer.tsx` · S · R
- `useSttSettings.tsx` · S · R
- `useTTS.tsx` · S · R
- `useTabMentions.ts` · S · R
- `useTemporaryChatToggle.tsx` · S · R
- `useTheme.ts` · S · H
- `useTldwApiClient.tsx` · S · R
- `useTldwAudioStatus.tsx` · S · R
- `useTldwModels.ts` · S · U
- `useTldwStt.ts` · S · R
- `useTranscriptionModelsCatalog.ts` · S · R
- `useTtsPlayground.tsx` · F · R
- `useTtsProviderData.ts` · S · R
- `useUndoNotification.tsx` · S · R
- `useVoiceChatMessages.tsx` · S · R
- `useVoiceChatSettings.tsx` · S · R
- `useVoiceChatStream.tsx` · S · R
- `useWorkflowSuggestions.ts` · S · U
- `useWorkspaceHistory.ts` · S · U

### UI/hooks/playground/

- `index.ts` · S · R
- `modelSelectorUtils.ts` · S · H
- `useActionBarVisibility.ts` · S · R
- `useComposerTokens.ts` · S · R
- `useDeferredComposerInput.ts` · S · R
- `useImageBackend.tsx` · S · R
- `useMcpToolsControl.ts` · S · R
- `useMessageCollapse.ts` · S · U
- `useModelSelector.tsx` · S · U
- `usePersistenceMode.tsx` · S · R
- `useSlashCommands.ts` · S · R

### UI/hooks/utils/

- `messageHelpers.ts` · S · H

### UI/i18n/

- `icu-format.ts` · S · H
- `index.ts` · F · U
- `support-language.ts` · F · R
- `translateMessage.ts` · S · H

### UI/i18n/lang/

- `ar.ts` · S · U
- `da.ts` · S · U
- `de.ts` · S · U
- `en.ts` · S · U
- `es.ts` · S · U
- `fa.ts` · S · U
- `fr.ts` · S · U
- `it.ts` · S · U
- `ja.ts` · S · U
- `ko.ts` · S · U
- `ml.ts` · S · U
- `no.ts` · S · U
- `pt.ts` · S · U
- `ru.ts` · S · U
- `sv.ts` · S · U
- `uk.ts` · S · U
- `zh-TW.ts` · S · U
- `zh.ts` · S · U

### UI/lib/

- `utils.ts` · F · U

### UI/libs/

- `byte-formater.ts` · F · U
- `class-name.tsx` · F · H
- `clean-url.ts` · S · R
- `export-import.ts` · F · R
- `fetcher.ts` · F · H
- `get-html.ts` · F · R
- `get-screenshot.ts` · F · R
- `get-tab-contents.ts` · F · H
- `openai.ts` · S · H
- `reasoning.ts` · S · H
- `send-notification.ts` · S · U
- `to-base64.ts` · S · R
- `utils.ts` · F · H

### UI/models/

- `ChatTldw.ts` · S · H
- `ChatTypes.ts` · S · H
- `index.ts` · S · H

### UI/models/utils/

- `chrome.ts` · S · U

### UI/parser/

- `amazon.ts` · F · H
- `default.ts` · F · H
- `google-docs.ts` · F · R
- `google-sheets.ts` · F · U
- `reader.ts` · F · U
- `twitter.ts` · F · H
- `wiki.ts` · F · H

### UI/public/_locales/ar/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/da/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/de/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/en/

- `audiobook.json` · I · U
- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `evaluations.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `tutorials.json` · I · U
- `watchlists.json` · I · U
- `workflows.json` · I · U

### UI/public/_locales/es/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/fa/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/fr/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/it/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/ja-JP/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/ja/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/ko/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/ml/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/no/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/pt-BR/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/ru/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/sv/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/uk/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/zh-TW/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/zh/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/zh_CN/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/_locales/zh_TW/

- `collections.json` · I · U
- `common.json` · I · U
- `dataTables.json` · I · U
- `knowledge.json` · I · U
- `messages.json` · I · U
- `option.json` · I · U
- `playground.json` · I · U
- `review.json` · I · U
- `settings.json` · I · U
- `sidepanel.json` · I · U
- `watchlists.json` · I · U

### UI/public/

- `icon.png` · I · U
- `pdf.worker.min.mjs` · I · U

### UI/public/icon/

- `128.png` · I · U
- `16.png` · I · U
- `32.png` · I · U
- `48.png` · I · U
- `64.png` · I · U

### UI/routes/

- `HostedAudioFeatureMessage.tsx` · S · R
- `RouteAliasNavigate.tsx` · S · U
- `app-route.tsx` · S · U
- `audio-route-jobs.ts` · S · U
- `composer-variants-preview.tsx` · S · R
- `deferred-options-route.tsx` · S · U
- `operations-route-jobs.ts` · S · R
- `option-acp-playground.tsx` · F · R
- `option-admin-api-keys.tsx` · F · R
- `option-admin-billing.tsx` · F · R
- `option-admin-data-ops.tsx` · F · R
- `option-admin-integrations.tsx` · F · R
- `option-admin-llamacpp.tsx` · F · R
- `option-admin-maintenance.tsx` · F · R
- `option-admin-mlx.tsx` · F · R
- `option-admin-monitoring.tsx` · F · R
- `option-admin-orgs.tsx` · F · R
- `option-admin-rate-limiting.tsx` · F · R
- `option-admin-rbac.tsx` · F · R
- `option-admin-runtime-config.tsx` · F · U
- `option-admin-server.tsx` · F · R
- `option-admin-sources.tsx` · F · R
- `option-admin-usage.tsx` · F · R
- `option-admin-watchlists-items.tsx` · F · R
- `option-admin-watchlists.tsx` · F · U
- `option-agent-tasks.tsx` · F · R
- `option-agents.tsx` · F · R
- `option-audiobook-studio.tsx` · F · R
- `option-characters.tsx` · F · R
- `option-chat-route-registry.tsx` · S · U
- `option-chat-workflows.tsx` · F · R
- `option-chat-workspace.tsx` · F · R
- `option-chat.tsx` · F · R
- `option-chatbooks-playground.tsx` · F · R
- `option-chunking-playground.tsx` · F · R
- `option-collections.tsx` · F · R
- `option-companion-conversation.tsx` · F · U
- `option-companion.tsx` · F · R
- `option-content-review.tsx` · S · R
- `option-data-tables.tsx` · F · R
- `option-dictionaries.tsx` · F · R
- `option-document-workspace.tsx` · F · R
- `option-documentation.tsx` · S · U
- `option-evaluations.tsx` · F · R
- `option-family-guardrails-wizard.tsx` · S · U
- `option-flashcards.tsx` · F · R
- `option-home-resolver.tsx` · F · U
- `option-hosted-home.tsx` · S · R
- `option-index.tsx` · S · R
- `option-integrations.tsx` · F · R
- `option-items.tsx` · S · R
- `option-kanban-playground.tsx` · F · R
- `option-knowledge.tsx` · F · R
- `option-mcp-hub.tsx` · F · R
- `option-media-collection.tsx` · F · R
- `option-media-multi.tsx` · F · R
- `option-media-review-route-registry.tsx` · S · U
- `option-media-trash.tsx` · F · R
- `option-media-view-route-registry.tsx` · S · U
- `option-media.tsx` · F · R
- `option-model-playground.tsx` · F · R
- `option-moderation-playground.tsx` · F · U
- `option-moderation-review.tsx` · F · R
- `option-moderation-rules.tsx` · F · R
- `option-notes.tsx` · F · R
- `option-onboarding-test.tsx` · S · R
- `option-presentation-studio-detail.tsx` · F · R
- `option-presentation-studio-new.tsx` · F · R
- `option-presentation-studio-start.tsx` · F · U
- `option-presentation-studio.tsx` · F · R
- `option-prompts.tsx` · F · R
- `option-prototype-workspaces.tsx` · F · R
- `option-public-share.tsx` · F · U
- `option-quick-chat-popout.tsx` · F · R
- `option-quiz.tsx` · F · R
- `option-repo2txt.tsx` · F · R
- `option-research-workspace.tsx` · F · R
- `option-review.tsx` · S · U
- `option-route-visibility.ts` · S · U
- `option-scheduled-tasks.tsx` · F · R
- `option-settings-health.tsx` · S · R
- `option-settings-mcp-hub.tsx` · S · R
- `option-settings-processed.tsx` · S · R
- `option-settings-route-registry.tsx` · F · U
- `option-setup.tsx` · S · R
- `option-shared-with-me.tsx` · F · R
- `option-skills.tsx` · S · R
- `option-sources-detail.tsx` · F · R
- `option-sources-new.tsx` · F · R
- `option-sources.tsx` · F · R
- `option-speech.tsx` · F · R
- `option-startup-routes.tsx` · S · U
- `option-stt.tsx` · F · R
- `option-tts.tsx` · F · R
- `option-watchlists.tsx` · F · R
- `option-workflow-editor.tsx` · F · R
- `option-workspaces.tsx` · F · R
- `option-world-books.tsx` · F · R
- `option-writing-playground.tsx` · F · R
- `options-route-shell.tsx` · S · U
- `personaTypes.ts` · F · R
- `route-capabilities.ts` · F · R
- `route-hosted-visibility.ts` · S · H
- `route-metadata.ts` · F · H
- `route-path-normalization.ts` · S · H
- `route-paths.ts` · S · H
- `route-registry.tsx` · F · U
- `settings-route.tsx` · F · R
- `setup-status.ts` · S · R
- `sidepanel-agent.tsx` · F · R
- `sidepanel-chat-resume.ts` · S · R
- `sidepanel-chat.tsx` · S · R
- `sidepanel-clipper.tsx` · S · U
- `sidepanel-companion-conversation.tsx` · S · U
- `sidepanel-companion.tsx` · S · U
- `sidepanel-error-boundary-test.tsx` · S · R
- `sidepanel-flashcards.tsx` · S · U
- `sidepanel-home-resolver.tsx` · S · U
- `sidepanel-note-capture.ts` · S · U
- `sidepanel-persona.tsx` · F · R
- `sidepanel-route-registry.tsx` · S · U
- `sidepanel-route-shell.tsx` · S · U
- `sidepanel-settings.tsx` · S · U
- `study-safety-specialized-route-jobs.ts` · S · U

### UI/routes/hooks/

- `index.ts` · S · U
- `usePersonaAnalytics.tsx` · S · R
- `usePersonaGovernanceContext.tsx` · S · R
- `usePersonaIncomingPayload.ts` · F · R
- `usePersonaLiveSession.tsx` · F · R
- `usePersonaSetupOrchestrator.ts` · S · R
- `usePersonaStateDocs.ts` · F · R

### UI/services/acp/

- `client.ts` · S · R
- `connection.ts` · S · R
- `constants.ts` · F · R
- `index.ts` · S · U
- `readiness.ts` · S · R
- `types.ts` · F · U

### UI/services/

- `action.ts` · S · R
- `actor-settings.ts` · S · H
- `api-send.ts` · F · H
- `app.ts` · S · H
- `application.ts` · S · R
- `auth-errors.ts` · S · H
- `backend-unreachable.ts` · S · H
- `background-helpers.ts` · S · U
- `background-proxy.ts` · F · H
- `chat-settings.ts` · S · H
- `chat-surface-scope.ts` · S · H
- `chunking.ts` · F · R
- `companion-capture.ts` · S · U
- `companion-home.ts` · S · R
- `companion.ts` · S · R
- `elevenlabs.ts` · S · R
- `evaluations-settings.ts` · S · R
- `evaluations.ts` · F · R
- `family-wizard.ts` · S · R
- `feedback.ts` · S · R
- `flashcard-assets.ts` · S · H
- `flashcards.ts` · F · R
- `folder-api.ts` · S · H
- `guardian.ts` · S · R
- `image-generation.ts` · S · H
- `integrations-control-plane.ts` · F · R
- `kanban.ts` · F · R
- `kb.ts` · S · H
- `model-settings.ts` · S · H
- `moderation.ts` · S · R
- `note-capture.ts` · S · U
- `note-keywords.ts` · S · R
- `notes-capture.ts` · S · R
- `notes-studio.ts` · S · R
- `notes-tasks.ts` · S · H
- `notifications.ts` · F · R
- `ocr.ts` · S · H
- `openai-tts.ts` · F · R
- `persona-live-control.ts` · S · U
- `persona-stream.ts` · S · H
- `persona-visuals.ts` · S · H
- `prompt-studio-settings.ts` · S · R
- `prompt-studio-stream.ts` · S · R
- `prompt-studio.ts` · F · R
- `prompt-sync.ts` · S · R
- `prompts-api.ts` · S · H
- `query-client.ts` · F · H
- `quizzes.ts` · S · R
- `request-events.ts` · S · H
- `resource-client.ts` · S · H
- `response-envelope.ts` · F · R
- `scheduled-tasks-control-plane.ts` · F · R
- `search.ts` · S · H
- `sidepanel-chat-handoff.ts` · S · R
- `splash-auth.ts` · F · R
- `splash-events.ts` · F · H
- `studySuggestions.ts` · S · R
- `title.ts` · S · H
- `tldw-server.ts` · F · H
- `tts-provider.ts` · F · R
- `tts-providers.ts` · S · H
- `tts.ts` · F · H
- `watchlists-overview.ts` · S · R
- `watchlists-stream.ts` · S · R
- `watchlists.ts` · F · R
- `writing-playground.ts` · F · R

### UI/services/agent/

- `agent-loop.ts` · F · R
- `types.ts` · S · R

### UI/services/agent/storage/

- `constants.ts` · S · R
- `index.ts` · S · R
- `sessionStorage.ts` · S · R
- `types.ts` · S · R
- `utils.ts` · S · R
- `workspaceHistory.ts` · S · R

### UI/services/character-generation/

- `CharacterGenerationService.ts` · S · R
- `index.ts` · S · R
- `prompts.ts` · S · R
- `types.ts` · S · R

### UI/services/chat-loop/

- `bridge.ts` · S · H
- `client.ts` · S · H
- `hooks.ts` · S · H
- `reducer.ts` · S · H
- `stream.ts` · S · H
- `types.ts` · S · U

### UI/services/conversation-context/

- `conversationContextComposer.ts` · S · R
- `conversationContextSettings.ts` · S · H

### UI/services/native/

- `native-client.ts` · F · R

### UI/services/rag/

- `sourceMetadata.ts` · S · R
- `unified-rag.ts` · S · H

### UI/services/settings/

- `index.ts` · S · R
- `local-bucket.ts` · S · R
- `registry.ts` · F · H
- `ui-settings.ts` · F · H

### UI/services/timeline/

- `api.ts` · S · H
- `graph-builder.ts` · S · H
- `index.ts` · S · H
- `search.ts` · S · H

### UI/services/tldw/

- `TldwApiClient.ts` · F · H
- `TldwAuth.ts` · F · H
- `TldwChat.ts` · F · H
- `TldwLlamaGrammars.ts` · S · H
- `TldwMedia.ts` · S · U
- `TldwModels.ts` · F · H
- `api-error.ts` · S · H
- `audio-models.ts` · S · R
- `audio-providers.ts` · S · R
- `audio-voices.ts` · S · R
- `auth-fetch.ts` · S · H
- `browser-networking.ts` · F · H
- `browser-websocket.ts` · S · H
- `chat-request-debug.ts` · S · H
- `chat-workflows.ts` · S · H
- `client-ownership.ts` · S · U
- `client-utils.ts` · S · H
- `collections-normalizers.ts` · S · H
- `conference-collections.ts` · S · H
- `data-tables.ts` · F · H
- `deployment-mode.ts` · F · H
- `embedding-collections.ts` · S · R
- `fallback-schemas.ts` · S · R
- `flashcards-generate-handoff.ts` · S · R
- `index.ts` · S · H
- `ingest-defaults.ts` · S · H
- `ingest-job-results.ts` · F · H
- `ingest-jobs-orchestrator.ts` · F · H
- `json-response-like.ts` · S · H
- `mcp-hub.ts` · F · H
- `mcp.ts` · S · R
- `media-chat-handoff.ts` · S · H
- `media-routing.ts` · S · H
- `model-normalization.ts` · S · H
- `model-provider-availability.ts` · S · H
- `openapi-guard.ts` · S · U
- `path-utils.ts` · S · H
- `persona-normalizers.ts` · S · H
- `persona-setup-analytics.ts` · S · R
- `playlist-preflight.ts` · S · H
- `presentation-style.ts` · S · H
- `quick-ingest-batch.ts` · F · H
- `quick-ingest-chunking.ts` · S · H
- `quick-ingest-fallback.ts` · F · H
- `quick-ingest-session-reattach.ts` · F · H
- `quiz-flashcards-handoff.ts` · S · R
- `request-core.ts` · F · H
- `server-capabilities.ts` · S · H
- `setup-readiness.ts` · S · H
- `sidepanel-chat-webui-handoff.ts` · S · R
- `study-pack-handoff.ts` · S · R
- `tts-provider-keys.ts` · S · R
- `voice-cloning.ts` · S · R
- `voice-conversation.ts` · S · R
- `watchlist-chat-handoff.ts` · S · H
- `workflows.ts` · S · H

### UI/services/tldw/domains/

- `admin.ts` · F · H
- `characters.ts` · F · H
- `chat-rag.ts` · F · H
- `collections.ts` · F · H
- `index.ts` · S · U
- `media.ts` · F · H
- `models-audio.ts` · F · H
- `presentations.ts` · F · H
- `prototype-workspaces.ts` · S · H
- `setup-onboarding.ts` · S · H
- `web-clipper.ts` · S · H
- `workspace-api.ts` · F · H

### UI/services/web-clipper/

- `analyze-handoff.ts` · S · R
- `content-extract.ts` · F · U
- `draft-builder.ts` · S · U
- `enrichment.ts` · S · R
- `pending-draft.ts` · S · U
- `save-runtime.ts` · S · U
- `types.ts` · S · U

### UI/services/workspace-context/

- `contracts.ts` · S · R
- `hooks.tsx` · S · R
- `index.ts` · S · R
- `normalizers.ts` · S · R

### UI/services/workspace-index/

- `contracts.ts` · S · U
- `index.ts` · S · U
- `normalizers.ts` · S · U

### UI/store/

- `acp-sessions.ts` · F · R
- `actor.tsx` · S · H
- `artifacts.tsx` · S · H
- `audiobook-studio.tsx` · F · R
- `chat-surface-coordinator.ts` · S · H
- `collections.tsx` · F · R
- `companion-home-layout.ts` · S · R
- `connection.tsx` · F · H
- `data-tables.tsx` · F · H
- `document-workspace.ts` · F · R
- `evaluations.tsx` · S · R
- `feedback.tsx` · F · R
- `folder.tsx` · F · H
- `index.tsx` · S · H
- `knowledge-workspace.ts` · S · U
- `layout-ui.ts` · S · H
- `mcp-tools.ts` · S · H
- `milestones.ts` · F · R
- `model-settings-scope.ts` · S · H
- `model.tsx` · S · H
- `notes-dock.tsx` · S · H
- `option.tsx` · S · H
- `persona-buddy-shell.ts` · S · H
- `persona-visual-runtime.ts` · S · H
- `playground-session.tsx` · S · H
- `presentation-studio.tsx` · F · R
- `prompt-studio.ts` · S · R
- `prototype-workspace.ts` · S · R
- `quick-chat.tsx` · S · H
- `quick-ingest-session.ts` · F · H
- `quick-ingest.tsx` · S · H
- `research-workspace-legacy-storage-inventory.ts` · S · R
- `route-transition.ts` · S · H
- `sidepanel-chat-tabs.tsx` · S · R
- `storage-quota-events.ts` · S · R
- `timeline.tsx` · S · H
- `tutorials.ts` · S · H
- `ui-mode.tsx` · S · H
- `watchlists.tsx` · F · R
- `webui.tsx` · S · H
- `workflow-editor.ts` · F · R
- `workflows.ts` · F · H
- `workspace-api.ts` · S · U
- `workspace-bundle.ts` · S · R
- `workspace-chat-session-key.ts` · S · R
- `workspace-events.ts` · F · R
- `workspace-migration.ts` · S · R
- `workspace-organization.ts` · S · R
- `workspace-source-transfer.ts` · S · R
- `workspace-sync-contract.ts` · S · H
- `workspace.ts` · F · R
- `writing-playground.tsx` · S · R

### UI/store/option/slices/

- `compare-slice.ts` · S · H
- `core-slice.ts` · S · H
- `rag-slice.ts` · S · H
- `reply-slice.ts` · S · H
- `server-chat-slice.ts` · S · H
- `types.ts` · S · U

### UI/store/option/

- `types.ts` · S · U

### UI/store/workspace-slices/

- `index.ts` · S · U
- `sources-slice.ts` · S · R
- `studio-slice.ts` · S · R
- `types.ts` · S · U
- `ui-slice.ts` · S · R
- `workspace-list-slice.ts` · S · R

### UI/styles/

- `design-tokens.ts` · S · U

### UI/styles/tokens/

- `borders.ts` · S · U
- `colors.ts` · S · U
- `components.ts` · S · U
- `focus.ts` · S · U
- `index.ts` · S · U
- `layout.ts` · S · U
- `motion.ts` · S · U
- `shadows.ts` · S · U
- `spacing.ts` · S · U
- `typography.ts` · S · U

### UI/themes/

- `antd-theme.ts` · S · H
- `apply-theme.ts` · S · H
- `contrast.ts` · S · R
- `conversion.ts` · S · H
- `custom-themes.ts` · S · H
- `defaults.ts` · S · H
- `derivation.ts` · S · R
- `import-export.ts` · S · R
- `index.ts` · S · U
- `migration.ts` · S · H
- `presets.ts` · S · H
- `primer-preset.ts` · S · H
- `runtime-tokens.ts` · S · H
- `types.ts` · S · U
- `user-preference-migration.ts` · S · H
- `validation.ts` · S · H

### UI/tutorials/definitions/

- `characters.ts` · S · H
- `document-workspace.ts` · S · H
- `evaluations.ts` · S · H
- `flashcards.ts` · S · H
- `getting-started.ts` · S · H
- `knowledge.ts` · S · H
- `mcp-hub.ts` · S · H
- `media.ts` · S · H
- `moderation.ts` · S · H
- `monitoring.ts` · S · H
- `notes.ts` · S · H
- `playground.ts` · S · H
- `prompts.ts` · S · H
- `quiz.ts` · S · H
- `research-workspace.ts` · S · H
- `stt.ts` · S · H
- `tts.ts` · S · H
- `watchlists.ts` · S · H
- `world-books.ts` · S · H

### UI/tutorials/

- `index.ts` · S · H
- `registry.ts` · S · H

### UI/types/

- `actor.ts` · S · H
- `archetype.ts` · S · U
- `assistant-selection.ts` · S · H
- `audio-presets.ts` · S · U
- `character.ts` · S · U
- `chat-modes.ts` · S · U
- `chat-scope.ts` · S · H
- `chat-session-settings.ts` · S · H
- `chat-settings.ts` · S · H
- `chat-workflows.ts` · S · U
- `collections.ts` · S · U
- `connection.ts` · S · H
- `conversation-context.ts` · S · U
- `data-tables.ts` · S · U
- `disco-skills.ts` · S · R
- `document.ts` · S · U
- `dynamic-ui.ts` · S · U
- `epubjs.d.ts` · I · U
- `index.ts` · S · U
- `ingestion-sources.ts` · S · U
- `kanban.ts` · F · U
- `llamacpp-admin.ts` · S · U
- `message-steering.ts` · S · U
- `message.ts` · S · U
- `messages.ts` · S · H
- `pa-tesseract.d.ts` · I · U
- `persona-buddy.ts` · S · H
- `persona-visuals.ts` · S · H
- `prototype-workspace.ts` · S · U
- `setup-onboarding.ts` · S · U
- `sharing.ts` · F · R
- `skill.ts` · S · U
- `tool-calls.ts` · S · U
- `watchlists.ts` · F · U
- `workflow-editor.ts` · S · U
- `workflows.ts` · S · U
- `workspace.ts` · F · R

### UI/utils/

- `action.ts` · S · U
- `actor.ts` · S · H
- `antd-notification-compat.ts` · S · H
- `api-key.ts` · S · H
- `assistant-overlay.ts` · S · R
- `assistant-select-events.ts` · S · H
- `audio-concat.ts` · S · R
- `billing-error.ts` · S · H
- `browser-runtime.ts` · S · R
- `build-llamacpp-server-args.ts` · S · R
- `build-mlx-load-request.ts` · S · R
- `character-chat-mode-intent.ts` · S · H
- `character-chat-session.ts` · S · H
- `character-export.ts` · F · U
- `character-greetings.ts` · S · H
- `character-mood.ts` · S · H
- `characters-route.ts` · S · R
- `chat-display-name.ts` · S · R
- `chat-error-message.ts` · F · H
- `chat-model-availability.ts` · S · R
- `chat-model-validation.ts` · S · R
- `chat-request-queue.ts` · S · H
- `chat-rich-text-style.ts` · F · H
- `chat-rich-text.ts` · S · H
- `chat-style.ts` · S · R
- `chat-tools.ts` · S · H
- `chunk-processing.ts` · S · R
- `clean-headers.ts` · S · U
- `clean.ts` · S · R
- `cleanup-ant-overlays.ts` · S · H
- `clipboard.ts` · F · R
- `code-theme.ts` · S · H
- `color.ts` · S · R
- `compare-metrics.ts` · S · H
- `compress.ts` · F · R
- `constant.ts` · S · R
- `content-review-ai.ts` · S · R
- `content-review.ts` · S · R
- `conversation-export.ts` · S · R
- `conversation-state.ts` · S · H
- `create-event-host.ts` · F · H
- `data-table-export.ts` · S · R
- `data-tables-create-flow.ts` · S · H
- `data-tables-jobs.ts` · S · R
- `data-tables-prefill.ts` · S · H
- `date-input.ts` · S · R
- `dateFormatters.ts` · F · H
- `default-character-preference.ts` · S · H
- `default-prompts.ts` · S · R
- `demo-content.ts` · S · R
- `dictation-diagnostics.ts` · S · R
- `disco-skill-check.ts` · S · R
- `download-blob.ts` · S · H
- `dynamic-ui-openui-prompt.ts` · S · H
- `dynamic-ui.ts` · S · H
- `extension-permissions.ts` · S · R
- `extract-token-from-chunk.ts` · S · H
- `family-guardrails-wizard-telemetry.ts` · S · R
- `feature-rollout.ts` · S · H
- `feedback.ts` · S · R
- `ff-error.ts` · F · H
- `file-processor.ts` · S · H
- `flashcards-error-recovery-telemetry.ts` · S · R
- `flashcards-shortcut-hint-telemetry.ts` · S · R
- `focus-return.ts` · F · R
- `format-docs.ts` · S · H
- `format-error-message.ts` · F · H
- `format.ts` · S · H
- `ftux-storage.ts` · S · R
- `generate-history.ts` · S · H
- `gguf-model-metadata.ts` · S · U
- `google-domains.ts` · S · R
- `human-message.tsx` · S · H
- `humanize-milliseconds.ts` · S · R
- `image-backends.ts` · S · H
- `image-generation-chat.ts` · S · H
- `image-prompt-refinement.ts` · S · R
- `image-prompt-strategies.ts` · S · R
- `image-utils.ts` · F · H
- `is-private-mode.ts` · S · H
- `json-validation.ts` · S · U
- `key-down.tsx` · S · R
- `knowledge-qa-search-metrics.ts` · S · R
- `language-extension.ts` · S · H
- `latex.ts` · S · H
- `llm-helpers.ts` · S · H
- `lorebook-debug.ts` · S · H
- `markdown-to-ssml.ts` · S · R
- `markdown-to-text.ts` · S · R
- `mcp-disclosure.ts` · S · H
- `media-detail-content.ts` · S · R
- `media-navigation-performance.ts` · S · U
- `media-navigation-resume.ts` · S · R
- `media-navigation-scope.ts` · S · H
- `media-navigation-target-actions.ts` · S · R
- `media-navigation-target.ts` · S · R
- `media-navigation-telemetry.ts` · S · R
- `media-navigation-tree.ts` · S · R
- `media-render-mode.ts` · S · R
- `media-rich-html-sanitizer.ts` · S · R
- `media-transcript-display.ts` · S · R
- `message-steering.ts` · S · H
- `message-variants.ts` · S · H
- `model-pricing.ts` · S · R
- `model-startup-selection.ts` · S · R
- `model.ts` · S · H
- `normalize-chat-role.ts` · S · H
- `notifications.ts` · S · U
- `oai-api-providers.ts` · S · U
- `ocr.ts` · S · H
- `omni-search.ts` · S · U
- `onboarding-ingestion-telemetry.ts` · S · R
- `onboarding-route-intent.ts` · S · H
- `output-formatting-guide.ts` · S · H
- `persona-command-drafts.ts` · S · R
- `persona-garden-route.ts` · S · H
- `prompt-select-events.ts` · S · R
- `provider-registry.ts` · S · H
- `quick-ingest-open.ts` · S · H
- `rag-format.ts` · S · R
- `react-instance-check.ts` · S · U
- `request-timeout.ts` · S · R
- `research-workspace-prefill.ts` · S · R
- `research-workspace-telemetry.ts` · S · R
- `resolve-api-provider.ts` · S · H
- `return-to.ts` · S · R
- `route-alias-telemetry.ts` · S · R
- `safe-storage.ts` · F · H
- `search-provider.ts` · S · R
- `select-variable.ts` · S · R
- `selected-assistant-storage.ts` · F · H
- `selected-character-storage.ts` · F · H
- `selection-replace.ts` · S · U
- `server-error-message.ts` · S · R
- `settings-return.ts` · S · H
- `sidepanel-full-app-route.ts` · S · R
- `sidepanel-overlay-resume.ts` · S · R
- `sidepanel.ts` · S · R
- `stable-hash.ts` · S · H
- `storage-budget.ts` · S · R
- `storage-guard.ts` · S · R
- `storage-migrations.ts` · S · H
- `streaming-chunks.ts` · F · H
- `subtitle-generator.ts` · S · R
- `supported-languages.ts` · S · H
- `system-message.ts` · S · H
- `template-guards.ts` · S · R
- `text-highlight.tsx` · S · H
- `text-stats.ts` · S · R
- `timeline-actions.ts` · S · H
- `to-source.ts` · S · H
- `tts-speed.ts` · S · R
- `tts.ts` · S · R
- `ui-diagnostics.ts` · S · U
- `update-page-title.ts` · S · H
- `verify-page-share.ts` · S · R
- `watchlists-ia-experiment-telemetry.ts` · S · R
- `watchlists-ia-rollout.ts` · S · R
- `watchlists-onboarding-telemetry.ts` · S · R
- `watchlists-prevention-telemetry.ts` · S · R

### UI/utils/marked/

- `katex.tsx` · S · H

### UI/utils/perf/

- `composer-perf.ts` · S · R
- `render-profiler.ts` · S · R

### UI/workspace-templates/

- `types.ts` · S · U
- `work-product-templates.ts` · S · R

### WEB/components/

- `AppProviders.tsx` · F · H
- `ErrorBoundary.tsx` · S · H
- `VlmBackendsCard.tsx` · S · U

### WEB/components/chat/

- `FeedbackModal.tsx` · S · U

### WEB/components/content-review/

- `DraftEditor.tsx` · S · U
- `DraftListSidebar.tsx` · S · U
- `ReattachSourceModal.tsx` · S · U
- `utils.ts` · S · U

### WEB/components/documentation/

- `WebDocumentationRoute.tsx` · F · R

### WEB/components/landing/

- `LandingCTA.tsx` · F · R
- `LandingComparison.tsx` · S · R
- `LandingFeatures.tsx` · S · R
- `LandingHero.tsx` · F · R
- `LandingLayout.tsx` · F · R
- `LandingPricing.tsx` · F · R
- `LandingProblem.tsx` · S · R
- `LandingTestimonials.tsx` · S · R
- `index.ts` · S · R

### WEB/components/layout/

- `BackendUnavailableModalGate.tsx` · S · H
- `Header.tsx` · S · U
- `Layout.tsx` · S · U
- `WebLayout.tsx` · F · H

### WEB/components/navigation/

- `ConnectorRoutePlaceholder.tsx` · S · R
- `HostedOnlyRoutePlaceholder.tsx` · F · R
- `RouteChunkLoading.tsx` · S · R
- `RoutePlaceholder.tsx` · F · R
- `RouteRedirect.tsx` · F · R

### WEB/components/networking/

- `ConfigurationErrorScreen.tsx` · S · H
- `ConfigurationGuard.tsx` · S · H
- `ServerHealthWarningBanner.tsx` · S · H
- `ServerReadinessGate.tsx` · F · H

### WEB/components/notifications/

- `NotificationToastBridge.tsx` · F · H

### WEB/components/ui/

- `Badge.tsx` · S · R
- `Button.tsx` · S · R
- `ChatComposer.tsx` · S · U
- `ChatMessageList.tsx` · S · U
- `ConfirmDialog.tsx` · S · R
- `HotkeysOverlay.tsx` · S · U
- `Input.tsx` · S · R
- `JsonEditor.tsx` · S · R
- `JsonTree.tsx` · S · U
- `JsonViewer.tsx` · S · U
- `Skeleton.tsx` · S · U
- `Switch.tsx` · S · U
- `Tabs.tsx` · S · U
- `ToastProvider.tsx` · S · H
- `VirtualizedTable.tsx` · S · U

### WEB/components/vn-assets/

- `GenerationMonitor.tsx` · F · R
- `MatrixEditor.tsx` · F · R
- `PackList.tsx` · F · R
- `PackSetup.tsx` · S · R
- `PortabilityPanel.tsx` · F · R
- `PromptPreview.tsx` · S · R
- `ReadinessPanel.tsx` · S · R
- `ReviewBoard.tsx` · S · R
- `VNAssetsWorkbench.tsx` · F · R

### WEB/components/vn-play/

- `BranchTimelinePanel.tsx` · S · R
- `ChoicePanel.tsx` · S · R
- `DialoguePanel.tsx` · S · R
- `GenerationInspector.tsx` · S · R
- `NewSessionDialog.tsx` · S · R
- `SceneInspector.tsx` · S · R
- `SceneStage.tsx` · S · R
- `SessionList.tsx` · S · R
- `VNPlayWorkspace.tsx` · F · R
- `runtime.ts` · S · R

### WEB/components/vn-scripts/

- `VNScriptsWorkbench.tsx` · F · R

### WEB/extension/routes/

- `app-route.tsx` · S · U
- `option-acp-playground.tsx` · S · U
- `option-admin-integrations.tsx` · S · U
- `option-admin-llamacpp.tsx` · S · U
- `option-admin-mlx.tsx` · S · U
- `option-admin-monitoring.tsx` · S · U
- `option-admin-server.tsx` · S · U
- `option-admin-sources.tsx` · S · U
- `option-characters.tsx` · S · U
- `option-chat-workspace.tsx` · S · U
- `option-chatbooks-playground.tsx` · S · U
- `option-chunking-playground.tsx` · S · U
- `option-collections.tsx` · S · U
- `option-content-review.tsx` · S · U
- `option-data-tables.tsx` · S · U
- `option-dictionaries.tsx` · S · U
- `option-documentation.tsx` · S · U
- `option-evaluations.tsx` · S · U
- `option-family-guardrails-wizard.tsx` · S · U
- `option-flashcards.tsx` · F · U
- `option-index.tsx` · S · U
- `option-integrations.tsx` · S · U
- `option-kanban-playground.tsx` · S · U
- `option-knowledge.tsx` · S · U
- `option-mcp-hub.tsx` · S · U
- `option-media-collection.tsx` · S · U
- `option-media-multi.tsx` · S · U
- `option-media-trash.tsx` · S · U
- `option-media.tsx` · S · U
- `option-moderation-playground.tsx` · S · U
- `option-moderation-review.tsx` · S · U
- `option-moderation-rules.tsx` · S · U
- `option-notes.tsx` · S · U
- `option-onboarding-test.tsx` · S · U
- `option-prompts.tsx` · S · U
- `option-quick-chat-popout.tsx` · S · U
- `option-quiz.tsx` · S · U
- `option-research-workspace.tsx` · S · U
- `option-review.tsx` · S · U
- `option-scheduled-tasks.tsx` · S · U
- `option-settings-health.tsx` · S · U
- `option-settings-mcp-hub.tsx` · S · U
- `option-settings-processed.tsx` · S · U
- `option-sources-detail.tsx` · S · U
- `option-sources-new.tsx` · S · U
- `option-sources.tsx` · S · U
- `option-speech.tsx` · S · U
- `option-stt.tsx` · S · U
- `option-tts.tsx` · S · U
- `option-watchlists.tsx` · S · U
- `option-world-books.tsx` · S · U
- `option-writing-playground.tsx` · S · U
- `options-route-shell.tsx` · S · U
- `route-registry.tsx` · F · U
- `settings-route.tsx` · S · U
- `sidepanel-agent.tsx` · S · U
- `sidepanel-chat.tsx` · F · U
- `sidepanel-error-boundary-test.tsx` · S · U
- `sidepanel-flashcards.tsx` · S · U
- `sidepanel-persona.tsx` · S · U
- `sidepanel-route-registry.tsx` · S · U
- `sidepanel-route-shell.tsx` · S · U
- `sidepanel-settings.tsx` · S · U

### WEB/extension/shims/

- `plasmo-storage-hook.tsx` · F · H
- `plasmo-storage.ts` · F · H
- `react-router-dom.tsx` · F · H
- `runtime-bootstrap.ts` · F · H
- `wxt-browser.ts` · F · H

### WEB/hooks/

- `useAuth.tsx` · F · U
- `useChatSessions.ts` · S · U
- `useConfig.tsx` · S · U
- `useConnectorBackend.ts` · S · U
- `useDebounce.ts` · F · U
- `useIsAdmin.ts` · S · U
- `useVlmBackends.ts` · S · U

### WEB/lib/

- `ajv.ts` · S · U
- `api-base.ts` · S · H
- `api-config.ts` · S · U
- `api.ts` · F · H
- `auth.ts` · F · U
- `authStorage.ts` · F · H
- `authz.ts` · S · R
- `chatTransforms.ts` · S · U
- `configured-auth-state.ts` · F · H
- `deployment-mode.ts` · S · U
- `documentation.ts` · F · R
- `drafts.ts` · S · U
- `history.ts` · S · H
- `i18n-web.ts` · F · H
- `quickforms.ts` · S · U
- `schema.ts` · S · U
- `session.ts` · F · H
- `sse.ts` · F · H
- `urlNormalize.ts` · S · U
- `utils.ts` · F · H

### WEB/lib/api/

- `characters.ts` · S · U
- `notifications.ts` · F · H
- `researchRuns.ts` · F · R
- `vnAssets.ts` · F · R
- `vnPlay.ts` · F · R
- `vnScripts.ts` · F · R

### apps/tldw-frontend/

- `next.config.mjs` · F · R
- `postcss.config.mjs` · S · U
- `sentry.client.config.ts` · S · R
- `sentry.edge.config.ts` · S · R
- `sentry.server.config.ts` · S · R
- `tailwind.config.js` · S · U

### WEB/pages/

- `404.tsx` · F · R
- `_app.tsx` · F · H
- `_document.tsx` · F · H
- `acp-playground.tsx` · F · R
- `agent-tasks.tsx` · F · R
- `agents.tsx` · F · R
- `audio.tsx` · F · R
- `audiobook-studio.tsx` · F · R
- `characters.tsx` · F · R
- `chat-workflows.tsx` · F · R
- `chat-workspace.tsx` · F · R
- `chatbooks-playground.tsx` · F · R
- `chatbooks.tsx` · F · R
- `chunking-playground.tsx` · F · R
- `claims-review.tsx` · P · R
- `collections.tsx` · F · R
- `companion.tsx` · F · R
- `composer-variants-preview.tsx` · P · R
- `config.tsx` · F · R
- `content-review.tsx` · P · R
- `data-tables.tsx` · F · R
- `dictionaries.tsx` · F · R
- `document-workspace.tsx` · F · R
- `documentation.tsx` · F · R
- `evaluations.tsx` · F · R
- `flashcards.tsx` · F · R
- `index.tsx` · F · R
- `integrations.tsx` · F · R
- `items.tsx` · P · R
- `kanban.tsx` · F · R
- `knowledge.tsx` · F · R
- `login.tsx` · F · R
- `mcp-hub.tsx` · F · R
- `media-multi.tsx` · F · R
- `media-trash.tsx` · F · R
- `media.tsx` · F · R
- `model-playground.tsx` · F · R
- `moderation-playground.tsx` · F · R
- `moderation.tsx` · F · R
- `notes.tsx` · F · R
- `notifications.tsx` · F · R
- `onboarding-test.tsx` · P · R
- `persona.tsx` · F · R
- `presentation-studio.tsx` · F · R
- `privileges.tsx` · F · R
- `profile.tsx` · F · R
- `prompt-studio.tsx` · F · R
- `prompts.tsx` · F · R
- `prototype-workspaces.tsx` · F · R
- `quick-chat-popout.tsx` · F · R
- `quiz.tsx` · F · R
- `reading.tsx` · F · R
- `repo2txt.tsx` · F · R
- `research-workspace.tsx` · F · R
- `research.tsx` · F · R
- `review.tsx` · P · R
- `scheduled-tasks.tsx` · F · R
- `search.tsx` · F · R
- `setup.tsx` · F · R
- `shared.tsx` · F · R
- `signup.tsx` · F · R
- `skills.tsx` · P · R
- `sources.tsx` · F · R
- `speech.tsx` · F · R
- `stt.tsx` · F · R
- `tts.tsx` · F · R
- `vn-assets.tsx` · F · R
- `vn-play.tsx` · F · R
- `vn-scripts.tsx` · F · R
- `watchlists.tsx` · F · R
- `workflow-editor.tsx` · F · R
- `workspaces.tsx` · F · R
- `world-books.tsx` · F · R
- `writing-playground.tsx` · F · R

### WEB/pages/__debug__/

- `authz.spec.tsx` · P · R
- `mermaid-chat-cards.tsx` · P · R
- `sidepanel-chat.tsx` · P · R
- `sidepanel-error-boundary.tsx` · P · R

### WEB/pages/account/

- `index.tsx` · F · R

### WEB/pages/admin/

- `api-keys.tsx` · F · R
- `billing.tsx` · F · R
- `data-ops.tsx` · F · R
- `index.tsx` · F · R
- `integrations.tsx` · F · R
- `llamacpp.tsx` · F · R
- `maintenance.tsx` · F · R
- `mlx.tsx` · F · R
- `monitoring.tsx` · F · R
- `orgs.tsx` · F · R
- `rate-limiting.tsx` · F · R
- `rbac.tsx` · F · R
- `server.tsx` · F · R
- `sources.tsx` · F · R
- `usage.tsx` · F · R
- `watchlists-items.tsx` · F · R
- `watchlists-runs.tsx` · F · R

### WEB/pages/api/documentation/

- `content.ts` · F · R
- `manifest.ts` · F · R

### WEB/pages/api/

- `hello.ts` · F · R

### WEB/pages/auth/

- `magic-link.tsx` · F · R
- `reset-password.tsx` · F · R
- `verify-email.tsx` · F · R

### WEB/pages/billing/

- `cancel.tsx` · F · R
- `index.tsx` · F · R
- `success.tsx` · F · R

### WEB/pages/chat/

- `agent.tsx` · F · R
- `index.tsx` · F · R

### WEB/pages/connectors/

- `browse.tsx` · P · R
- `index.tsx` · P · R
- `jobs.tsx` · P · R
- `sources.tsx` · P · R

### WEB/pages/for/

- `journalists.tsx` · F · R
- `osint.tsx` · F · R
- `researchers.tsx` · F · R

### WEB/pages/knowledge/shared/

- `[shareToken].tsx` · F · R

### WEB/pages/knowledge/thread/

- `[threadId].tsx` · F · R

### WEB/pages/media-collections/

- `[collectionId].tsx` · F · R

### WEB/pages/media/[id]/

- `view.tsx` · F · R

### WEB/pages/moderation/

- `rules.tsx` · F · R

### WEB/pages/presentation-studio/

- `[projectId].tsx` · F · R
- `new.tsx` · F · R

### WEB/pages/scheduled-tasks/

- `results.tsx` · F · R

### WEB/pages/settings/

- `about.tsx` · F · R
- `characters.tsx` · F · R
- `chat-dictionaries.tsx` · F · R
- `chat.tsx` · F · R
- `chatbooks.tsx` · F · R
- `evaluations.tsx` · F · R
- `family-guardrails.tsx` · F · R
- `guardian.tsx` · F · R
- `health.tsx` · F · R
- `image-gen.tsx` · F · R
- `image-generation.tsx` · F · R
- `index.tsx` · F · R
- `knowledge.tsx` · F · R
- `mcp-hub.tsx` · F · R
- `model.tsx` · F · R
- `processed.tsx` · F · R
- `prompt-studio.tsx` · F · R
- `prompt.tsx` · F · R
- `provider-keys.tsx` · F · R
- `quick-ingest.tsx` · F · R
- `rag.tsx` · F · R
- `share.tsx` · F · R
- `speech.tsx` · F · R
- `splash.tsx` · F · R
- `tldw.tsx` · F · R
- `ui.tsx` · F · R
- `world-books.tsx` · F · R

### WEB/pages/share/

- `[token].tsx` · F · R

### WEB/pages/sources/

- `[sourceId].tsx` · F · R
- `new.tsx` · F · R

### WEB/pages/vn-play/sessions/[sessionId]/

- `generations.tsx` · F · R

### WEB/public/

- `favicon.ico` · I · A
- `file.svg` · I · A
- `globe.svg` · I · A
- `icon.png` · I · A
- `next.svg` · I · A
- `vercel.svg` · I · A
- `window.svg` · I · A

### WEB/public/fonts/

- `Arimo.ttf` · I · H
- `Inter-Medium.ttf` · I · H
- `Inter-Regular.ttf` · I · H
- `Inter-SemiBold.ttf` · I · H
- `JetBrainsMono-Medium.ttf` · I · H
- `JetBrainsMono-Regular.ttf` · I · H
- `JetBrainsMono-SemiBold.ttf` · I · H
- `SpaceGrotesk-Medium.ttf` · I · H
- `SpaceGrotesk-SemiBold.ttf` · I · H

### WEB/public/icon/

- `128.png` · I · A
- `16.png` · I · A
- `32.png` · I · A
- `48.png` · I · A
- `64.png` · I · A

### WEB/scripts/

- `validate-networking-config.mjs` · F · R

### WEB/styles/

- `globals.css` · S · H

### WEB/types/

- `api.ts` · S · U
- `characters.ts` · S · U
- `common.ts` · S · U
- `config.ts` · S · U
- `content-review.ts` · S · U
- `reading.ts` · S · U
- `vn-assets.ts` · S · U
- `vn-play.ts` · S · U
- `vn-scripts.ts` · S · U


## Other paths traced

Test, extension and backend paths below establish contracts outside the production denominator.

- `AGENTS.md`
- `apps/extension/entrypoints/options/main.tsx`
- `apps/extension/wxt.config.ts`
- `apps/packages/ui/package.json`
- `UI/components/Chat/composer/__tests__/useComposerAttachments.test.tsx`
- `UI/components/Common/QuickIngest/__tests__/FileDropZone.acceptance.test.tsx`
- `UI/components/Common/QuickIngest/__tests__/QuickIngestWizardModal.integration.test.tsx`
- `UI/components/Common/QuickIngest/__tests__/QuickIngestWizardModal.session.test.tsx`
- `UI/components/Common/QuickIngest/__tests__/WizardResultsStep.navigation.test.tsx`
- `UI/components/Common/SplashScreen/__tests__/stage5-overlay-behavior.test.tsx`
- `UI/components/Common/__tests__/FeatureEmptyState.test.tsx`
- `UI/components/Common/__tests__/QuickIngestModal.session-cancel.test.tsx`
- `UI/components/Common/__tests__/RouteErrorBoundary.backend-recovery.test.tsx`
- `UI/components/Common/__tests__/RouteErrorBoundary.test.tsx`
- `UI/components/Common/__tests__/UnifiedLoadingState.test.tsx`
- `UI/components/DocumentWorkspace/DocumentViewer/__tests__/TextSelectionPopover.test.tsx`
- `UI/components/DocumentWorkspace/DocumentViewer/__tests__/ViewerToolbar.focus.test.tsx`
- `UI/components/DocumentWorkspace/LeftSidebar/__tests__/QuickInsightsTab.loading-state.test.tsx`
- `UI/components/DocumentWorkspace/LeftSidebar/__tests__/ReferencesTab.test.tsx`
- `UI/components/DocumentWorkspace/__tests__/DocumentTabBar.test.tsx`
- `UI/components/Flashcards/__tests__/FlashcardsWorkspace.connection-state.test.tsx`
- `UI/components/Flashcards/components/__tests__/FlashcardEditDrawer.reset-scheduling.test.tsx`
- `UI/components/Flashcards/hooks/__tests__/useFlashcardShortcuts.test.ts`
- `UI/components/Flashcards/tabs/__tests__/ManageTab.undo-stage3.test.tsx`
- `UI/components/Flashcards/tabs/__tests__/ReviewTab.queue-state.test.tsx`
- `UI/components/Flashcards/tabs/__tests__/ReviewTab.rerate.test.tsx`
- `UI/components/Flashcards/tabs/__tests__/__snapshots__/ManageTab.undo-stage3.test.tsx.snap`
- `UI/components/Knowledge/__tests__/KnowledgePanelTabRouting.test.tsx`
- `UI/components/Knowledge/hooks/__tests__/useFileSearch.test.ts`
- `UI/components/Knowledge/hooks/__tests__/useQASearch.test.ts`
- `UI/components/Layouts/__tests__/Header.share-links.integration.test.tsx`
- `UI/components/Layouts/__tests__/settings-nav.guardian.test.ts`
- `UI/components/Notes/__tests__/KeywordPickerModal.stage26.frequency-tone.test.tsx`
- `UI/components/Notes/__tests__/NotesManagerPage.stage21.accessibility-modal-focus.test.tsx`
- `UI/components/Notes/__tests__/NotesManagerPage.stage41.offline-drafting-sync.test.tsx`
- `UI/components/Notes/hooks/__tests__/useNotesListManagement.search-response.test.tsx`
- `UI/components/Option/Admin/__tests__/ApiKeyManagementPage.design-system.test.tsx`
- `UI/components/Option/Admin/__tests__/OrgsTeamsPage.design-system.test.tsx`
- `UI/components/Option/Admin/__tests__/RbacEditorPage.design-system.test.tsx`
- `UI/components/Option/Admin/__tests__/ServerAdminPage.design-system.test.tsx`
- `UI/components/Option/Admin/__tests__/ServerAdminPage.media-budget.test.tsx`
- `UI/components/Option/AgentTasks/__tests__/AgentTasksPage.connection.test.tsx`
- `UI/components/Option/AudiobookStudio/__tests__/AudiobookStudioPage.test.tsx`
- `UI/components/Option/ChatWorkflows/__tests__/ChatWorkflowsPage.test.tsx`
- `UI/components/Option/ChatWorkspace/__tests__/ChatWorkspacePage.test.tsx`
- `UI/components/Option/ChatWorkspace/__tests__/WorkspaceChatPanel.test.tsx`
- `UI/components/Option/Chatbooks/__tests__/ChatbooksPlaygroundPage.openwebui-import.test.tsx`
- `UI/components/Option/Collections/ImportExport/__tests__/ImportExportPanel.test.tsx`
- `UI/components/Option/Collections/ReadingList/__tests__/ReadingItemsList.test.tsx`
- `UI/components/Option/Collections/ReadingList/__tests__/reading-item-detail-note-links.test.tsx`
- `UI/components/Option/Collections/__tests__/CollectionsPlaygroundPage.test.tsx`
- `UI/components/Option/DataTables/__tests__/DataTablesList.a11y.test.tsx`
- `UI/components/Option/DataTables/__tests__/DataTablesPage.golden-path.test.tsx`
- `UI/components/Option/Dictionaries/__tests__/DictionaryImportModal.test.tsx`
- `UI/components/Option/Dictionaries/__tests__/Manager.entryStage1.test.tsx`
- `UI/components/Option/Dictionaries/__tests__/Manager.responsiveStage1.test.tsx`
- `UI/components/Option/Dictionaries/__tests__/Manager.responsiveStage2.test.tsx`
- `UI/components/Option/Dictionaries/__tests__/Manager.stage3.test.tsx`
- `UI/components/Option/Evaluations/tabs/__tests__/DatasetsTab.pagination.test.tsx`
- `UI/components/Option/Evaluations/tabs/__tests__/EvaluationsTab.empty-state.test.tsx`
- `UI/components/Option/Evaluations/tabs/__tests__/HistoryTab.filters.test.tsx`
- `UI/components/Option/Evaluations/tabs/__tests__/SyntheticReviewTab.test.tsx`
- `UI/components/Option/KanbanPlayground/__tests__/KanbanPlayground.empty-state.test.tsx`
- `UI/components/Option/KnowledgeQA/__tests__/KnowledgeQAProvider.cancel-search.test.tsx`
- `UI/components/Option/KnowledgeQA/__tests__/KnowledgeQAProvider.history.test.tsx`
- `UI/components/Option/MCPHub/__tests__/WorkspaceSetsTab.test.tsx`
- `UI/components/Option/ModerationReview/__tests__/ModerationReviewShell.test.tsx`
- `UI/components/Option/Playground/__tests__/PlaygroundModalFooters.design-system.test.tsx`
- `UI/components/Option/Playground/__tests__/saved-role-play-setups.test.ts`
- `UI/components/Option/Playground/__tests__/startup-template-bundles.integration.test.ts`
- `UI/components/Option/Prompt/Studio/Prompts/__tests__/ExecutePlayground.design-system.test.tsx`
- `UI/components/Option/Prompt/Studio/Prompts/__tests__/PromptEditorDrawer.structured.test.tsx`
- `UI/components/Option/Prompt/__tests__/ProjectSelector.test.tsx`
- `UI/components/Option/Prompt/__tests__/PromptDrawer.template-variables.test.tsx`
- `UI/components/Option/PrototypeWorkspace/__tests__/PrototypeWorkspacePage.test.tsx`
- `UI/components/Option/Repo2Txt/__tests__/Repo2TxtPage.flow.test.tsx`
- `UI/components/Option/ResearchWorkspace/__tests__/QuickNotesSection.stage4.test.tsx`
- `UI/components/Option/ResearchWorkspace/__tests__/ShareDialog.modal-prop-guard.test.ts`
- `UI/components/Option/ResearchWorkspace/__tests__/research-workspace-route-state.test.ts`
- `UI/components/Option/ResearchWorkspace/__tests__/workspace-server-reconcile.test.ts`
- `UI/components/Option/STT/__tests__/RecordingStrip.test.tsx`
- `UI/components/Option/STT/__tests__/SttPlaygroundPage.test.tsx`
- `UI/components/Option/SharedWithMe.test.tsx`
- `UI/components/Option/Sources/__tests__/SourceDetailPage.test.tsx`
- `UI/components/Option/Sources/__tests__/SourceForm.test.tsx`
- `UI/components/Option/Speech/__tests__/SpeechPlaygroundPage.audio-source.test.tsx`
- `UI/components/Option/Watchlists/AlertsTab/__tests__/AlertsTab.test.tsx`
- `UI/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.batch-controls.test.tsx`
- `UI/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.keyboard-shortcuts.test.tsx`
- `UI/components/Option/Watchlists/JobsTab/__tests__/ScopeSelector.pagination.test.tsx`
- `UI/components/Option/Watchlists/OutputsTab/__tests__/ReportBuilderDrawer.test.tsx`
- `UI/components/Option/Watchlists/TemplatesTab/__tests__/TemplateEditor.roundtrip.test.tsx`
- `UI/components/Option/Watchlists/TemplatesTab/__tests__/TemplateEditor.visual-mode.test.tsx`
- `UI/components/Option/Watchlists/__tests__/WatchlistsPlaygroundPage.extension-navigation.test.tsx`
- `UI/components/Option/Watchlists/__tests__/WatchlistsPlaygroundPage.first-class.test.tsx`
- `UI/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx`
- `UI/components/Option/Workspaces/__tests__/WorkspacesManagerPage.test.tsx`
- `UI/components/Option/WorldBooks/__tests__/WorldBookBudgetBar.test.tsx`
- `UI/components/Option/WorldBooks/__tests__/WorldBooksManager.accessibilityStage1.test.tsx`
- `UI/components/Option/WorldBooks/__tests__/WorldBooksManager.attachmentStage1.test.tsx`
- `UI/components/Option/WorldBooks/__tests__/WorldBooksManager.entryStage1.test.tsx`
- `UI/components/Option/WorldBooks/__tests__/WorldBooksManager.responsiveStage1.test.tsx`
- `UI/components/Option/WorldBooks/__tests__/WorldBooksManager.responsiveStage2.test.tsx`
- `UI/components/Option/WritingPlayground/__tests__/ConnectionWebModal.design-system-feedback.test.tsx`
- `UI/components/Option/WritingPlayground/__tests__/WritingPlayground.phase1-baseline.test.tsx`
- `UI/components/Option/WritingPlayground/__tests__/WritingPlaygroundActiveSessionGuard.design-system-alert.test.tsx`
- `UI/components/Option/WritingPlayground/__tests__/WritingRevisionQueue.test.tsx`
- `UI/components/Option/WritingPlayground/__tests__/WritingTipTapEditor.external-sync.test.tsx`
- `UI/components/Option/WritingPlayground/__tests__/writing-session-import-utils.test.ts`
- `UI/components/Option/WritingPlayground/__tests__/writing-snapshot-import-utils.test.ts`
- `UI/components/Option/WritingPlayground/hooks/__tests__/useWritingFeedback.test.tsx`
- `UI/components/Option/__tests__/PublicShare.test.tsx`
- `UI/components/Option/__tests__/SharedWithMe.research-workspace-route.test.tsx`
- `UI/components/Quiz/__tests__/QuizWorkspace.connection-state.test.tsx`
- `UI/components/Quiz/hooks/__tests__/quizSubmissionQueue.test.ts`
- `UI/components/Review/__tests__/MediaReviewPage.stage4.stack-virtualization.test.tsx`
- `UI/components/Review/__tests__/MediaTrashPage.connection.test.tsx`
- `UI/components/Review/__tests__/MediaTrashPage.stage2-3.test.tsx`
- `UI/components/Review/__tests__/ViewMediaPage.permalink.test.tsx`
- `UI/components/Review/__tests__/ViewMediaPage.search-experience.integration.test.tsx`
- `UI/components/ui/feedback/__tests__/LoadingState.style.test.tsx`
- `UI/components/ui/primitives/__tests__/Alert.test.tsx`
- `UI/components/ui/state/__tests__/capability-state.test.ts`
- `UI/components/ui/state/__tests__/state-primitives.test.tsx`
- `UI/db/dexie/__tests__/stt-recordings.test.ts`
- `UI/hooks/__tests__/use-ingestion-sources.test.tsx`
- `UI/hooks/__tests__/useChatWorkflows.test.tsx`
- `UI/hooks/__tests__/useMicStream.test.tsx`
- `UI/hooks/__tests__/usePresentationStudioAutosave.test.tsx`
- `UI/hooks/__tests__/useTtsPlayground.test.tsx`
- `UI/hooks/document-workspace/__tests__/offlineQueue.test.ts`
- `UI/hooks/document-workspace/__tests__/request-retry.test.ts`
- `UI/hooks/document-workspace/__tests__/useAnnotationSync.test.tsx`
- `UI/hooks/document-workspace/__tests__/useDocumentTTS.test.tsx`
- `UI/hooks/document-workspace/__tests__/usePdfSearch.test.tsx`
- `UI/hooks/document-workspace/__tests__/useReadingProgress.test.tsx`
- `UI/hooks/document-workspace/__tests__/useResizablePanel.test.tsx`
- `UI/libs/__tests__/get-screenshot.test.ts`
- `UI/routes/__tests__/family-guardrails-route-parity.test.ts`
- `UI/routes/__tests__/repo2txt-locale-keys.test.ts`
- `UI/routes/__tests__/sidepanel-persona.blocker.test.tsx`
- `UI/routes/__tests__/sidepanel-persona.command-handoff.test.tsx`
- `UI/routes/__tests__/sidepanel-persona.test.tsx`
- `UI/routes/hooks/__tests__/usePersonaIncomingPayload.visuals.test.tsx`
- `UI/services/__tests__/flashcards-structured-import.test.ts`
- `UI/services/__tests__/flashcards.decks.test.ts`
- `UI/services/__tests__/tldw-api-client.users-storage.test.ts`
- `UI/services/__tests__/tldw-server.chat-models.test.ts`
- `UI/store/__tests__/acp-sessions.persistence.test.ts`
- `UI/store/__tests__/research-workspace-legacy-storage-inventory.test.ts`
- `UI/store/__tests__/workspace-events.test.ts`
- `UI/utils/__tests__/chat-error-message.test.ts`
- `UI/utils/__tests__/focus-return.test.ts`
- `UI/utils/__tests__/storage-guard.test.ts`
- `UI/utils/__tests__/streaming-chunks.test.ts`
- `apps/packages/ui/vitest.config.ts`
- `WEB/AGENTS.md`
- `WEB/__tests__/auth.logout.test.ts`
- `WEB/__tests__/auth.mode.test.ts`
- `WEB/__tests__/extension/plasmo-storage.test.ts`
- `WEB/__tests__/extension/runtime-bootstrap.test.ts`
- `WEB/__tests__/navigation/route-redirect-component.test.tsx`
- `WEB/__tests__/pages/notifications.test.tsx`
- `WEB/__tests__/pages/research-run-console.test.tsx`
- `WEB/__tests__/testUtils/renderWithProviders.tsx`
- `WEB/__tests__/vn-assets/VNAssetsWorkbench.test.tsx`
- `WEB/__tests__/vn-assets/vnAssetsApi.test.ts`
- `WEB/__tests__/vn-play/VNPlayWorkspace.test.tsx`
- `WEB/__tests__/vn-scripts/VNScriptsWorkbench.test.tsx`
- `WEB/e2e/page-mapping.ts`
- `WEB/e2e/smoke/page-inventory.ts`
- `WEB/e2e/workflows/media-view-redirect.spec.ts`
- `WEB/package.json`
- `WEB/vitest.config.ts`
- `WEB/vitest.setup.ts`
- `tldw_Server_API/app/api/v1/endpoints/admin/admin_api_keys.py`
- `tldw_Server_API/app/api/v1/endpoints/admin/admin_orgs.py`
- `tldw_Server_API/app/api/v1/endpoints/admin/admin_rbac.py`
- `tldw_Server_API/app/api/v1/endpoints/admin/admin_user.py`
- `tldw_Server_API/app/api/v1/endpoints/agent_client_protocol.py`
- `tldw_Server_API/app/api/v1/endpoints/audio/audio_tts.py`
- `tldw_Server_API/app/api/v1/endpoints/auth.py`
- `tldw_Server_API/app/api/v1/endpoints/characters_endpoint.py`
- `tldw_Server_API/app/api/v1/endpoints/chat_dictionaries.py`
- `tldw_Server_API/app/api/v1/endpoints/chat_documents.py`
- `tldw_Server_API/app/api/v1/endpoints/chatbooks.py`
- `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_crud.py`
- `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_datasets.py`
- `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_embeddings_abtest.py`
- `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_rag_pipeline.py`
- `tldw_Server_API/app/api/v1/endpoints/flashcards.py`
- `tldw_Server_API/app/api/v1/endpoints/ingestion_sources.py`
- `tldw_Server_API/app/api/v1/endpoints/kanban/kanban_boards.py`
- `tldw_Server_API/app/api/v1/endpoints/mcp_hub_management.py`
- `tldw_Server_API/app/api/v1/endpoints/media/document_annotations.py`
- `tldw_Server_API/app/api/v1/endpoints/media/listing.py`
- `tldw_Server_API/app/api/v1/endpoints/media/reading_progress.py`
- `tldw_Server_API/app/api/v1/endpoints/moderation.py`
- `tldw_Server_API/app/api/v1/endpoints/notifications.py`
- `tldw_Server_API/app/api/v1/endpoints/orgs.py`
- `tldw_Server_API/app/api/v1/endpoints/persona.py`
- `tldw_Server_API/app/api/v1/endpoints/prompt_studio/prompt_studio_prompts.py`
- `tldw_Server_API/app/api/v1/endpoints/prompts.py`
- `tldw_Server_API/app/api/v1/endpoints/reading.py`
- `tldw_Server_API/app/api/v1/endpoints/reading_highlights.py`
- `tldw_Server_API/app/api/v1/endpoints/research_runs.py`
- `tldw_Server_API/app/api/v1/endpoints/sharing.py`
- `tldw_Server_API/app/api/v1/endpoints/slides.py`
- `tldw_Server_API/app/api/v1/endpoints/vn_assets.py`
- `tldw_Server_API/app/api/v1/endpoints/vn_play.py`
- `tldw_Server_API/app/api/v1/endpoints/vn_scripts.py`
- `tldw_Server_API/app/api/v1/endpoints/workflows.py`
- `tldw_Server_API/app/api/v1/endpoints/workspaces.py`
- `tldw_Server_API/app/api/v1/endpoints/writing.py`
- `tldw_Server_API/app/api/v1/endpoints/writing_manuscripts.py`
- `tldw_Server_API/app/api/v1/schemas/admin_rbac_schemas.py`
- `tldw_Server_API/app/api/v1/schemas/chunking_schema.py`
- `tldw_Server_API/app/api/v1/schemas/data_tables_schemas.py`
- `tldw_Server_API/app/api/v1/schemas/flashcards.py`
- `tldw_Server_API/app/api/v1/schemas/media_request_models.py`
- `tldw_Server_API/app/api/v1/schemas/media_response_models.py`
- `tldw_Server_API/app/api/v1/schemas/org_team_schemas.py`
- `tldw_Server_API/app/api/v1/schemas/vn_asset_schemas.py`
- `tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py`
- `tldw_Server_API/app/core/DB_Management/VNPlay_DB.py`
- `tldw_Server_API/app/core/DB_Management/media_db/api.py`
- `tldw_Server_API/app/core/Research/service.py`
- `tldw_Server_API/app/core/VN_Play/service.py`
- `tldw_Server_API/app/services/admin_orgs_service.py`
- `tldw_Server_API/tests/VN_Assets/test_vn_assets_api.py`
- `UI/components/Common/SplashScreen/__tests__/stage2-effects.test.ts`
- `UI/components/Common/SplashScreen/__tests__/stage3-config-fidelity.test.ts`
- `UI/components/Common/SplashScreen/effects/tech/__tests__/AsciiSpinner.design-system.test.ts`
- `UI/components/Common/__tests__/AssistantSelect.behavior.test.tsx`
- `UI/components/Common/__tests__/AssistantSelect.tabs.test.tsx`
- `UI/components/DocumentWorkspace/__tests__/DocumentWorkspaceErrorBoundary.design-system.test.tsx`
- `UI/components/Flashcards/__tests__/FlashcardsManager.consistency.test.tsx`
- `UI/components/Flashcards/tabs/__tests__/SchedulerTab.test.tsx`
- `UI/components/Notes/__tests__/NotesEditorHeader.stage2.touch-layout.test.tsx`
- `UI/components/Option/Collections/Highlights/__tests__/HighlightCard.test.tsx`
- `UI/components/Option/DataTables/__tests__/TablePreview.product-state.test.tsx`
- `UI/components/Option/Dictionaries/__tests__/Manager.statsStage1.test.tsx`
- `UI/components/Option/Evaluations/__tests__/EvaluationsPage.recipe-tab.test.tsx`
- `UI/components/Option/KnowledgeQA/__tests__/KnowledgeQA.golden-layout.test.tsx`
- `UI/components/Option/PresentationStudio/__tests__/PresentationStudioPage.test.tsx`
- `UI/components/Option/Sources/__tests__/SourcesWorkspacePage.test.tsx`
- `UI/components/Option/WritingPlayground/__tests__/WritingPlayground.inspector-tabs.test.tsx`
- `UI/components/Quiz/components/__tests__/QuizMarkdown.test.tsx`
- `UI/components/Quiz/tabs/__tests__/ResultsTab.details.test.tsx`
- `UI/components/Review/__tests__/ViewMediaPage.stage13.error-handling.test.tsx`
- `UI/data/__tests__/splash-card-selection.test.ts`
- `UI/data/__tests__/splash-source-fidelity.test.ts`
- `UI/entries/shared/__tests__/app-shell.splash.test.tsx`
- `UI/hooks/__tests__/useSplashScreen.test.tsx`
- `UI/services/__tests__/splash-auth.test.ts`
- `UI/services/__tests__/tldw-auth.splash-event.test.ts`
- `tldw_Server_API/app/api/v1/endpoints/chat.py`
- `tldw_Server_API/app/api/v1/endpoints/data_tables.py`
- `tldw_Server_API/app/api/v1/endpoints/media/add.py`
- `tldw_Server_API/app/api/v1/endpoints/watchlists.py`
