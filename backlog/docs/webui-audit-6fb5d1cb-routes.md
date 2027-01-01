---
id: DOC-6
title: WebUI page policies, smoke inventory and Chromium observations at 6fb5d1cb
---

Pinned source `6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`. The Pages Router has **148 UI patterns**, including eight dynamic patterns. The other five page files are the two framework entries and three local APIs. All 129 concrete paths in the effective Playwright smoke inventory resolve to real pages. Of the 148 page patterns, **109 are active, 20 carry explicit skips and 19 have no inventory entry**. Some omissions concern intentionally internal fixtures. [File manifest](webui-audit-6fb5d1cb-files.md) · [Findings and verification](webui-audit-6fb5d1cb-report.md).

## Policy and routing

- `UI/routes/route-metadata.ts` advertises 84 paths. All 80 with Web availability exist in Next. The four exclusive to the extension sidepanel are `/agent`, `/clipper`, `/companion/conversation` and `/error-boundary-test`. The 68 remaining pages include children covered by feature or layout policy and unregistered roots. The three regular root pages outside metadata are `/moderation`, `/prototype-workspaces` and `/vn-scripts`.
- Evaluate the exported Playwright inventory after its root-only metadata include, explicit cases, deduplication and skips. For example, `/admin/mlx` has manual policy and `/settings/image-generation` has include policy. Both disappear from the resulting array. TASK-15941.1 covers the inventory. TASK-15941.2 covers the separate responsive suite that fails its own policy prerequisite.
- Static routes win over dynamic siblings. In particular, `/sources/new` and `/presentation-studio/new` exercise creation pages. Dynamic paths below use concrete synthetic fixture IDs. The Next redirect `/chat/settings` resolves to `/settings/chat` without its own page file. A route can be a conditional redirect or guarded by the shell. Metadata canonical paths and wrapper destinations are shown separately.
- Default self-hosted, advanced, labs, operator, private-hosted and QA entries all appear. Billing and hosted identity screens use the shipped OSS placeholders where the private implementation is absent. Login branches also depend on the configured auth mode. The composer preview explicitly returns a production 404. The debug auth fixture replaces its location with the home route after hydration. Role and connection checks still apply inside appropriate page boundaries.

## Browser observations

Fresh Chromium contexts navigated all 148 patterns with fixture authentication, a 1,280 px desktop viewport and a mix of empty catalog, service-unavailable and role fixtures. The initial sweep sometimes captured only shell before client imports settled. Follow-up navigation waited for a feature landmark or readable body. Each row shows the strongest actual observation across runs. The browser did not perform a mutation for every row. Verified actions, API contracts and narrow/zoom runs are reported separately.

| Outcome | Patterns |
|---|---:|
| heading/status | 134 |
| shell/loading | 1 |
| visible content | 13 |

HTTP outcomes were 200 on 147, 404 on 1. Visiting the explicit recovery page /404 produces the expected 404. A 200 entry establishes that Next served the page. The visible evidence column shows what hydrated before the checkpoint. Synthetic permission or unavailable responses are observations of the fixture state.

## Browser workflows added by the continuation

The [continuation](webui-audit-6fb5d1cb-continuation.md) records the HTTP fixtures, keyboard outcomes and original component tests. Chromium ran two cases at /admin/orgs with synthetic HTTP. In each case an initial 200 populated member 301, a 403 left it visible and produced zero alerts, and Enter fetched 912 from the same expanded resource. Focus stayed on Refresh. Only the outer directory used the legacy array because of .332. On /watchlists?view=all&tab=monitors, Chromium requested previews 71 and 72 after closing A and opening B. B appeared first. Completing A replaced B’s visible candidate with A’s. A subsequent workspace switch loaded the correct monitor. At 390 CSS pixels with a dark color-scheme preference, Chromium selected workspace B by keyboard. Requests carried ids 17 and 23. The heading stayed on B when the late A response replaced its monitor. No job ran. In Chromium, two notes were saved while the browser was offline. Only B remained in local storage, and after connectivity returned the intercepted API received only B. OpenAPI advertised Notes and the repository’s E2E connection-store hook controlled the online transition. Both notes were synthetic. Chromium rendered the manual preview without a canvas under prefers-reduced-motion. Enter opened the preview and Enter to dismiss fired a second click on its underlying Preview button. After disabling the switch and reloading /settings/splash, the switch remained off. Dispatching the standard successful-login event still opened a visible splash dialog. This checked the registered WebUI listener with a synthetic event.

## Route-by-route ledger

Each source path is relative to `WEB/pages/`. Shared and WebUI module prefixes are defined in the file manifest. The module column gives an entry import or redirect. Per-route transitive dependencies are included once in the manifest.

| Page pattern and concrete sample, if dynamic | Page source | Metadata and canonical path | Effective smoke | Entry module or redirect target | Chromium result |
|---|---|---|---|---|---|
| `/404` | `404.tsx` | default self hosted · manual | skipped<br>Manual smoke: Recovery route for unknown paths. | Page-local | 404 · We could not find that route |
| `/__debug__/authz.spec` | `__debug__/authz.spec.tsx` | No separate row | absent | → `/`<br>Page-local | 200 · / → `/` |
| `/__debug__/mermaid-chat-cards` | `__debug__/mermaid-chat-cards.tsx` | internal qa debug · exclude | absent | `UI/components/Common/Markdown.tsx`<br>`UI/components/Common/MermaidDiagramBlock.tsx` | 200 · Mermaid Chat Card QA / Assistant Mermaid render |
| `/__debug__/sidepanel-chat` | `__debug__/sidepanel-chat.tsx` | internal qa debug · exclude | absent | `UI/routes/sidepanel-chat.tsx` | 200 · tldw Assistant New chat Opens /chat in a new tab. Use Continue in WebUI from the composer tools to |
| `/__debug__/sidepanel-error-boundary` | `__debug__/sidepanel-error-boundary.tsx` | internal qa debug · exclude | absent | `UI/routes/sidepanel-error-boundary-test.tsx` | 200 · Error Boundary Test |
| `/account` | `account/index.tsx` | hosted only · manual | skipped<br>Manual smoke: Hosted account management route. | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Hosted Account Pages Live In The Private Distribution |
| `/acp-playground` | `acp-playground.tsx` | advanced self hosted · include | active | `UI/routes/option-acp-playground.tsx` | 200 · Agent Playground / Tools & Capabilities |
| `/admin/api-keys` | `admin/api-keys.tsx` | No separate row | active | `UI/routes/option-admin-api-keys.tsx` | 200 · API Key Management |
| `/admin/billing` | `admin/billing.tsx` | No separate row | active | `UI/routes/option-admin-billing.tsx` | 200 · Shell/loading. Strict Mode regression independently reproduced (.14) |
| `/admin/data-ops` | `admin/data-ops.tsx` | No separate row | active | `UI/routes/option-admin-data-ops.tsx` | 200 · Data Operations |
| `/admin` | `admin/index.tsx` | admin operator · manual | skipped<br>Manual smoke: Admin landing route for operator-only workflows. | `UI/components/Option/Admin/AdminOperationsOverviewPage.tsx` | 200 · Admin Operations / Server Admin |
| `/admin/integrations` | `admin/integrations.tsx` | No separate row | active | `UI/routes/option-admin-integrations.tsx` | 200 · Workspace integrations |
| `/admin/llamacpp` | `admin/llamacpp.tsx` | No separate row | active | `UI/routes/option-admin-llamacpp.tsx` | 200 · Llama.cpp Admin / Admin APIs are not available on this serverThis tldw server does not expose the  |
| `/admin/maintenance` | `admin/maintenance.tsx` | No separate row | active | `UI/routes/option-admin-maintenance.tsx` | 200 · Maintenance Console |
| `/admin/mlx` | `admin/mlx.tsx` | admin operator · manual | absent | `WEB/components/navigation/RouteChunkLoading.tsx`<br>`UI/routes/option-admin-mlx.tsx` | 200 · Loading MLX Admin |
| `/admin/monitoring` | `admin/monitoring.tsx` | No separate row | active | `UI/routes/option-admin-monitoring.tsx` | 200 · Monitoring & Alerting |
| `/admin/orgs` | `admin/orgs.tsx` | No separate row | active | `UI/routes/option-admin-orgs.tsx` | 200 · Organizations & Teams; [live organization verification](webui-audit-6fb5d1cb-live-admin-orgs.md) covers canonical expansion, org/team denial and keyboard retry in both auth modes |
| `/admin/rate-limiting` | `admin/rate-limiting.tsx` | No separate row | active | `UI/routes/option-admin-rate-limiting.tsx` | 200 · Rate Limiting & Resource Governor |
| `/admin/rbac` | `admin/rbac.tsx` | No separate row | active | `UI/routes/option-admin-rbac.tsx` | 200 · Permission Matrix Roles User Permissions |
| `/admin/server` | `admin/server.tsx` | No separate row | active | `UI/routes/option-admin-server.tsx` | 200 · Server Admin / No system statistics |
| `/admin/sources` | `admin/sources.tsx` | No separate row | active | `UI/routes/option-admin-sources.tsx` | 200 · Sources are unavailable on this server |
| `/admin/usage` | `admin/usage.tsx` | No separate row | active | `UI/routes/option-admin-usage.tsx` | 200 · Usage Analytics |
| `/admin/watchlists-items` | `admin/watchlists-items.tsx` | No separate row | active | `UI/routes/option-admin-watchlists-items.tsx` | 200 · Watchlists Items |
| `/admin/watchlists-runs` | `admin/watchlists-runs.tsx` | No separate row | active | `WEB/components/navigation/RoutePlaceholder.tsx` | 200 · Watchlist Runs Admin Is Coming Soon |
| `/agent-tasks` | `agent-tasks.tsx` | advanced self hosted · include | active | `UI/routes/option-agent-tasks.tsx` | 200 · Agent orchestration unavailableThis server does not expose agent orchestration endpoints.Agent tas |
| `/agents` | `agents.tsx` | advanced self hosted · include | active | `UI/routes/option-agents.tsx` | 200 · Health check unavailableCould not reach the ACP health endpoint. Ensure the server is running. / E |
| `/audio` | `audio.tsx` | legacy alias · include → `/speech` | active | → `/speech`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · This route has moved / This route has movedWe are sending you to the updated page.Redirecting from |
| `/audiobook-studio` | `audiobook-studio.tsx` | advanced self hosted · include | active | `UI/routes/option-audiobook-studio.tsx` | 200 · Project save status: Draft not saved / Beta FeatureAudiobook Studio is currently in beta. Some fea |
| `/auth/magic-link` | `auth/magic-link.tsx` | No separate row | active | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Magic Link Sign-In Is Not Active Here |
| `/auth/reset-password` | `auth/reset-password.tsx` | No separate row | active | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Password Reset Is Not Active Here |
| `/auth/verify-email` | `auth/verify-email.tsx` | No separate row | active | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Email Verification Is Not Active Here |
| `/billing/cancel` | `billing/cancel.tsx` | No separate row | active | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Hosted Billing Redirects Live In The Private Distribution |
| `/billing` | `billing/index.tsx` | hosted only · manual | skipped<br>Manual smoke: Hosted billing entry point. | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Hosted Billing Lives In The Private Distribution |
| `/billing/success` | `billing/success.tsx` | No separate row | active | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Hosted Billing Redirects Live In The Private Distribution |
| `/characters` | `characters.tsx` | default self hosted · include | active | `UI/routes/option-characters.tsx` | 200 · Feature unavailableCharacters API not available on this server |
| `/chat-workflows` | `chat-workflows.tsx` | advanced self hosted · include | active | `UI/routes/option-chat-workflows.tsx` | 200 · Chat Workflows / Beta featureTemplate authoring, guided run playback, and free-chat handoff are re |
| `/chat-workspace` | `chat-workspace.tsx` | advanced self hosted · include | active | `UI/routes/option-chat-workspace.tsx` | 200 · Chat Workspace / Workspace |
| `/chat/agent` | `chat/agent.tsx` | No separate row | active | `UI/routes/sidepanel-agent.tsx` | 200 · tldw-agent not installed Setup Chat Diff Terminal Select a workspace to use Agent Agent actions ru |
| `/chat` | `chat/index.tsx` | default self hosted · include | active | `UI/routes/option-chat.tsx` | 200 · Chat / Start a new chat |
| `/chatbooks-playground` | `chatbooks-playground.tsx` | advanced self hosted · include | active | `UI/routes/option-chatbooks-playground.tsx` | 200 · Chatbooks Playground Export and import chatbooks with full control over content selection and job |
| `/chatbooks` | `chatbooks.tsx` | advanced self hosted · manual | skipped<br>Covered in Stage 5 release gate; intermittently stalls all-pages webpack route traversal in CI. | `UI/routes/option-chatbooks-playground.tsx` | 200 · Chatbooks Playground Export and import chatbooks with full control over content selection and job |
| `/chunking-playground` | `chunking-playground.tsx` | advanced self hosted · include | active | `UI/routes/option-chunking-playground.tsx` | 200 · Chunking Playground Experiment with different chunking settings to see how text gets split into sm |
| `/claims-review` | `claims-review.tsx` | advanced self hosted · manual | skipped<br>Manual smoke: Claims review and verification route. | → `/content-review`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · This route has moved / This route has movedWe are sending you to the updated page.Redirecting from |
| `/collections` | `collections.tsx` | default self hosted · include | active | `UI/routes/option-collections.tsx` | 200 · Collections / Beta FeatureCollections is currently in beta. Some features may require backend supp |
| `/companion` | `companion.tsx` | default self hosted · include | active | `WEB/components/navigation/RouteChunkLoading.tsx`<br>`UI/routes/option-companion.tsx` | 200 · Loading Companion |
| `/composer-variants-preview` | `composer-variants-preview.tsx` | internal qa debug · exclude | absent | `UI/routes/composer-variants-preview.tsx` | 200 · Primer composer variants / Loading composer… |
| `/config` | `config.tsx` | advanced self hosted · manual | skipped<br>Manual smoke: Deployment configuration route surfaced outside the main settings area. | `WEB/components/navigation/RoutePlaceholder.tsx` | 200 · Configuration Center Is Coming Soon |
| `/connectors/browse` | `connectors/browse.tsx` | No separate row | active | `WEB/components/navigation/ConnectorRoutePlaceholder.tsx` | 200 · Connector Catalog / Supported alternatives |
| `/connectors` | `connectors/index.tsx` | advanced self hosted · include | active | `WEB/components/navigation/ConnectorRoutePlaceholder.tsx` | 200 · Connectors / Supported alternatives |
| `/connectors/jobs` | `connectors/jobs.tsx` | No separate row | active | `WEB/components/navigation/ConnectorRoutePlaceholder.tsx` | 200 · Connector Jobs / Supported alternatives |
| `/connectors/sources` | `connectors/sources.tsx` | No separate row | active | `WEB/components/navigation/ConnectorRoutePlaceholder.tsx` | 200 · Connector Sources / Supported alternatives |
| `/content-review` | `content-review.tsx` | advanced self hosted · manual | skipped<br>Manual smoke: Content review queue route. | `UI/routes/option-content-review.tsx` | 200 · Content Review 0 ready 0 committed 0 total Commit All Clear drafts No drafts yet. Use Quick Ingest |
| `/data-tables` | `data-tables.tsx` | advanced self hosted · include | active | `UI/routes/option-data-tables.tsx` | 200 · Data Tables Studio / Beta FeatureData Tables is currently in beta. Table generation requires backe |
| `/dictionaries` | `dictionaries.tsx` | default self hosted · include | active | `UI/routes/option-dictionaries.tsx` | 200 · Chat Dictionaries |
| `/document-workspace` | `document-workspace.tsx` | advanced self hosted · include | active | `UI/routes/option-document-workspace.tsx` | 200 · Document Workspace |
| `/documentation` | `documentation.tsx` | default self hosted · include | active | `WEB/components/documentation/WebDocumentationRoute.tsx` | 200 · Documentation / Admin Orgs Teams |
| `/evaluations` | `evaluations.tsx` | advanced self hosted · include | active | `UI/routes/option-evaluations.tsx` | 200 · Evaluations playground / Beta FeatureEvaluations is currently in beta. Some features may be incomp |
| `/flashcards` | `flashcards.tsx` | default self hosted · include | active | `UI/routes/option-flashcards.tsx` | 200 · Flashcards |
| `/for/journalists` | `for/journalists.tsx` | No separate row | active | `WEB/components/landing/index.ts` | 200 · Your Sources Trust You With Their Safety.\nYour Research Tool Should Deserve That Tru / The Tools  |
| `/for/osint` | `for/osint.tsx` | No separate row | active | `WEB/components/landing/index.ts` | 200 · Media Intelligence Without the Exposure / Your Tradecraft Stops at Your Tools |
| `/for/researchers` | `for/researchers.tsx` | No separate row | active | `WEB/components/landing/index.ts` | 200 · Your Research Data Deserves Better Than\n$1.50/Minute Transcription and NVivo / Qualitative Resear |
| `/` | `index.tsx` | default self hosted · include | active | `UI/routes/option-index.tsx` | 200 · Add your first source / Loading home... |
| `/integrations` | `integrations.tsx` | advanced self hosted · include | active | `UI/routes/option-integrations.tsx` | 200 · Personal integrations |
| `/items` | `items.tsx` | advanced self hosted · include | active | `UI/routes/option-items.tsx` | 200 · Items |
| `/kanban` | `kanban.tsx` | advanced self hosted · include | active | `UI/routes/option-kanban-playground.tsx` | 200 · Kanban Playground |
| `/knowledge` | `knowledge.tsx` | default self hosted · include | active | `UI/routes/option-knowledge.tsx` | 200 · Ask Your Library |
| `/knowledge/shared/[shareToken]`<br>`/knowledge/shared/audit-preview` | `knowledge/shared/[shareToken].tsx` | No separate row | absent | `UI/routes/option-knowledge.tsx` | 200 · Ask Your Library |
| `/knowledge/thread/[threadId]`<br>`/knowledge/thread/audit-thread` | `knowledge/thread/[threadId].tsx` | No separate row | absent | `UI/routes/option-knowledge.tsx` | 200 · Ask Your Library |
| `/login` | `login.tsx` | hosted only · manual | skipped<br>Manual smoke: Hosted or multi-user authentication entry point. | → `/settings/tldw`<br>`WEB/components/navigation/RouteRedirect.tsx`<br>`UI/services/tldw/deployment-mode.ts` | 200 · Login is managed in local settings |
| `/mcp-hub` | `mcp-hub.tsx` | advanced self hosted · include | active | `UI/routes/option-mcp-hub.tsx` | 200 · MCP Hub / Servers & Credentials |
| `/media-collections/[collectionId]`<br>`/media-collections/1` | `media-collections/[collectionId].tsx` | No separate row | absent | `UI/routes/option-media-collection.tsx` | 200 · Collection unavailable |
| `/media-multi` | `media-multi.tsx` | advanced self hosted · include | active | `UI/routes/option-media-multi.tsx` | 200 · 0 items selected, 30 remaining / Searching media… |
| `/media-trash` | `media-trash.tsx` | advanced self hosted · include | active | `UI/routes/option-media-trash.tsx` | 200 · Feature unavailableMedia Review isn’t available on this server yet |
| `/media` | `media.tsx` | default self hosted · include | active | `UI/routes/option-media.tsx` | 200 · Media Inspector / No media item selected |
| `/media/[id]/view`<br>`/media/123/view` | `media/[id]/view.tsx` | No separate row | skipped<br>Dynamic redirect alias covered by the route metadata contract. | → `/media`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · This route has moved / This route has movedWe are sending you to the updated page.Redirecting from |
| `/model-playground` | `model-playground.tsx` | advanced self hosted · include | active | `UI/routes/option-model-playground.tsx` | 200 · Model Playground / Start a new chat |
| `/moderation-playground` | `moderation-playground.tsx` | advanced self hosted · include | active | → `/moderation/rules`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · Moderation Playground has moved / Moderation Playground has movedContent Rules now contains modera |
| `/moderation` | `moderation.tsx` | No separate row | active | `UI/routes/option-moderation-review.tsx` | 200 · Moderation Review |
| `/moderation/rules` | `moderation/rules.tsx` | No separate row | active | `UI/routes/option-moderation-rules.tsx` | 200 · Content Rules |
| `/notes` | `notes.tsx` | default self hosted · include | active | `UI/routes/option-notes.tsx` | 200 · Loading notes... / No server save status yet |
| `/notifications` | `notifications.tsx` | default self hosted · include | active | `WEB/components/ui/ToastProvider.tsx`<br>`WEB/lib/api/notifications.ts` | 200 · Notifications |
| `/onboarding-test` | `onboarding-test.tsx` | internal qa debug · exclude | absent | `UI/routes/option-onboarding-test.tsx` | 200 · Onboarding Test Harness / Welcome to tldw Browser Assistant— Let’s get you connected |
| `/persona` | `persona.tsx` | default self hosted · include | active | `UI/routes/sidepanel-persona.tsx` | 200 · tldw Assistant Persona Garden Opens /chat in a new tab. Use Continue in WebUI from the composer to |
| `/presentation-studio` | `presentation-studio.tsx` | advanced self hosted · include | active | `UI/routes/option-presentation-studio.tsx` | 200 · Presentation Studio |
| `/presentation-studio/[projectId]`<br>`/presentation-studio/1` | `presentation-studio/[projectId].tsx` | No separate row | absent | `UI/routes/option-presentation-studio-detail.tsx` | 200 · Presentation Studio |
| `/presentation-studio/new` | `presentation-studio/new.tsx` | No separate row | active | `UI/routes/option-presentation-studio-new.tsx` | 200 · Presentation Studio |
| `/privileges` | `privileges.tsx` | advanced self hosted · manual | skipped<br>Manual smoke: Privilege inspection route for deployments with authorization features. | → `/settings`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · Privileges moved to settings / Privileges moved to settingsRole and permission controls now live i |
| `/profile` | `profile.tsx` | hosted only · manual | skipped<br>Manual smoke: User profile and account identity route. | `WEB/components/navigation/RoutePlaceholder.tsx` | 200 · Profile Page Is Coming Soon |
| `/prompt-studio` | `prompt-studio.tsx` | legacy alias · include → `/prompts` | active | → `/prompts?tab=studio`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · Prompt Studio has moved / Prompt Studio has movedPrompt Studio is now part of the Prompts page.Red |
| `/prompts` | `prompts.tsx` | default self hosted · include | active | `UI/routes/option-prompts.tsx` | 200 · Prompts |
| `/prototype-workspaces` | `prototype-workspaces.tsx` | No separate row | absent | `UI/routes/option-prototype-workspaces.tsx` | 200 · Prototype Workspace / Create workspace |
| `/quick-chat-popout` | `quick-chat-popout.tsx` | advanced self hosted · include | active | `UI/routes/option-quick-chat-popout.tsx` | 200 · Quick Chat Helper |
| `/quiz` | `quiz.tsx` | default self hosted · include | active | `UI/routes/option-quiz.tsx` | 200 · Quiz |
| `/reading` | `reading.tsx` | default self hosted · include | active | → `/collections`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · This route has moved / This route has movedWe are sending you to the updated page.Redirecting from |
| `/repo2txt` | `repo2txt.tsx` | advanced self hosted · include | active | `UI/routes/option-repo2txt.tsx` | 200 · Source Provider / Output |
| `/research-workspace` | `research-workspace.tsx` | labs beta · manual | skipped<br>Manual smoke: Research workspace and source orchestration route. | `UI/routes/option-research-workspace.tsx` | 200 · New Research / Start your research |
| `/research` | `research.tsx` | advanced self hosted · manual | skipped<br>Manual smoke: Research run route discovered outside the original smoke inventory. | `UI/routes/route-paths.ts`<br>`WEB/components/ui/ToastProvider.tsx` | 200 · Run console / Newly created runs |
| `/review` | `review.tsx` | advanced self hosted · include | active | → `/media-multi`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · This route has moved / This route has movedWe are sending you to the updated page.Redirecting from |
| `/scheduled-tasks` | `scheduled-tasks.tsx` | advanced self hosted · include | active | `UI/routes/option-scheduled-tasks.tsx` | 200 · Scheduled tasks / Loading tasks and latest run state |
| `/scheduled-tasks/results` | `scheduled-tasks/results.tsx` | No separate row | absent | `UI/routes/option-scheduled-tasks.tsx` | 200 · Scheduled tasks / Loading tasks and latest run state |
| `/search` | `search.tsx` | legacy alias · include → `/knowledge` | active | → `/knowledge`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · This route has moved / This route has movedWe are sending you to the updated page.Redirecting from |
| `/settings/about` | `settings/about.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/about.tsx` | 200 · About |
| `/settings/characters` | `settings/characters.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/WorkspaceLinks.tsx` | 200 · Characters / Characters workspace |
| `/settings/chat-dictionaries` | `settings/chat-dictionaries.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/WorkspaceLinks.tsx` | 200 · Chat Dictionaries / Chat dictionaries workspace |
| `/settings/chat` | `settings/chat.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/ChatSettings.tsx` | 200 · Chat / Chat behavior |
| `/settings/chatbooks` | `settings/chatbooks.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/chatbooks.tsx` | 200 · Chatbooks / Chatbooks |
| `/settings/evaluations` | `settings/evaluations.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/evaluations.tsx` | 200 · Evaluations / Evaluations |
| `/settings/family-guardrails` | `settings/family-guardrails.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/FamilyGuardrailsWizard.tsx` | 200 · Family Guardrails Wizard / Checking for saved household drafts... |
| `/settings/guardian` | `settings/guardian.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/GuardianSettings.tsx` | 200 · Guardian & Monitoring |
| `/settings/health` | `settings/health.tsx` | No separate row | active | `UI/routes/option-settings-health.tsx` | 200 · Server is not configured. / Don’t have a server yet?You can explore the UI first, then connect a t |
| `/settings/image-gen` | `settings/image-gen.tsx` | No separate row | skipped<br>Legacy redirect alias covered by the route metadata contract. | → `/settings/image-generation`<br>`WEB/components/navigation/RouteRedirect.tsx` | 200 · This route has moved / This route has movedWe are sending you to the updated page.Redirecting from |
| `/settings/image-generation` | `settings/image-generation.tsx` | advanced self hosted · include | absent | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/ImageGenerationSettings.tsx` | 200 · Image Generation / Image generation |
| `/settings` | `settings/index.tsx` | default self hosted · include | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/general-settings.tsx` | 200 · Settings / Tune how tldw Assistant behaves |
| `/settings/knowledge` | `settings/knowledge.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Knowledge/index.tsx` | 200 · Knowledge QA / Knowledge search & chat |
| `/settings/mcp-hub` | `settings/mcp-hub.tsx` | No separate row | active | `UI/routes/option-settings-mcp-hub.tsx` | 200 · MCP Hub → `/mcp-hub` |
| `/settings/model` | `settings/model.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Models/index.tsx` | 200 · Model settings |
| `/settings/processed` | `settings/processed.tsx` | No separate row | active | `UI/routes/option-settings-processed.tsx` | 200 · Processed Items (Local) |
| `/settings/prompt-studio` | `settings/prompt-studio.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/prompt-studio.tsx` | 200 · Prompt Studio |
| `/settings/prompt` | `settings/prompt.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/WorkspaceLinks.tsx` | 200 · Manage Prompts / Prompts workspace |
| `/settings/provider-keys` | `settings/provider-keys.tsx` | No separate row | absent | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/ProviderKeysSettings.tsx` | 200 · Provider Keys / LLM Provider Keys |
| `/settings/quick-ingest` | `settings/quick-ingest.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/QuickIngestSettings.tsx` | 200 · Quick Ingest / Quick Ingest settings |
| `/settings/rag` | `settings/rag.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/rag.tsx` | 200 · RAG Settings / RAG Settings |
| `/settings/share` | `settings/share.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Share/index.tsx` | 200 · Manage Share |
| `/settings/speech` | `settings/speech.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/SpeechSettings.tsx` | 200 · Speech / Speech settings |
| `/settings/splash` | `settings/splash.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/splash.tsx` | 200 · Splash screens / Splash screens |
| `/settings/tldw` | `settings/tldw.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/tldw.tsx` | 200 · tldw Server / tldw Server Configuration |
| `/settings/ui` | `settings/ui.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/ui-customization.tsx` | 200 · UI customization / UI customization |
| `/settings/world-books` | `settings/world-books.tsx` | No separate row | active | `UI/routes/settings-route.tsx`<br>`UI/components/Option/Settings/WorkspaceLinks.tsx` | 200 · World Books / World Books workspace |
| `/setup` | `setup.tsx` | default self hosted · include | active | `UI/routes/option-setup.tsx` | 200 · Setup / Setup operator recovery |
| `/share/[token]`<br>`/share/audit-preview` | `share/[token].tsx` | No separate row | absent | `UI/components/Option/PublicShare/index.tsx` | 200 · This share link is invalid, expired, or has been revoked. |
| `/shared` | `shared.tsx` | advanced self hosted · include | active | `UI/routes/option-shared-with-me.tsx` | 200 · Service temporarily unavailable in audit fixture |
| `/signup` | `signup.tsx` | hosted only · manual | skipped<br>Manual smoke: Hosted account creation entry point. | `WEB/components/navigation/HostedOnlyRoutePlaceholder.tsx` | 200 · Signup Is Not Part Of The OSS Web Surface |
| `/skills` | `skills.tsx` | advanced self hosted · include | active | `UI/routes/option-skills.tsx` | 200 · Checking Skills API support / LoadingChecking Skills API supportThe Skills manager will load after |
| `/sources` | `sources.tsx` | default self hosted · include | active | `UI/routes/option-sources.tsx` | 200 · Sources are unavailable on this server |
| `/sources/[sourceId]`<br>`/sources/1` | `sources/[sourceId].tsx` | No separate row | absent | `UI/routes/option-sources-detail.tsx` | 200 · Sources are unavailable on this server |
| `/sources/new` | `sources/new.tsx` | No separate row | active | `UI/routes/option-sources-new.tsx` | 200 · Checking whether this server allows folder sync. |
| `/speech` | `speech.tsx` | default self hosted · include | active | `UI/routes/option-speech.tsx` | 200 · Speech Playground / TTS readinessBrowser local output: ReadyServer TTS: Blocked |
| `/stt` | `stt.tsx` | default self hosted · include | active | `UI/routes/option-stt.tsx` | 200 · Speech to Text / STT readinessSTT models: Unknown |
| `/tts` | `tts.tsx` | default self hosted · include | active | `UI/routes/option-tts.tsx` | 200 · Text to Speech / TTS readinessBrowser local output: ReadyServer TTS: Blocked |
| `/vn-assets` | `vn-assets.tsx` | labs beta · manual | skipped<br>Manual smoke: Visual novel asset route discovered outside the original smoke inventory. | `WEB/components/vn-assets/VNAssetsWorkbench.tsx` | 200 · VN asset packs / Packs |
| `/vn-play` | `vn-play.tsx` | labs beta · manual | skipped<br>Manual smoke: Visual novel play route discovered outside the original smoke inventory. | `WEB/components/vn-play/VNPlayWorkspace.tsx` | 200 · VN play / Sessions |
| `/vn-play/sessions/[sessionId]/generations`<br>`/vn-play/sessions/1/generations` | `vn-play/sessions/[sessionId]/generations.tsx` | No separate row | absent | `WEB/components/vn-play/VNPlayWorkspace.tsx` | 200 · VN play / Sessions |
| `/vn-scripts` | `vn-scripts.tsx` | No separate row | absent | `WEB/components/vn-scripts/VNScriptsWorkbench.tsx` | 200 · VN Scripts / Scripts |
| `/watchlists` | `watchlists.tsx` | labs beta · include | active | `UI/routes/option-watchlists.tsx` | 200 · Watchlists / Watchlists unavailableFailed to load WatchlistsRetry |
| `/workflow-editor` | `workflow-editor.tsx` | advanced self hosted · include | active | `UI/routes/option-workflow-editor.tsx` | 200 · Untitled Workflow Save Step types loading Validation clear Saved Run idle Import Export Run Nodes |
| `/workspaces` | `workspaces.tsx` | advanced self hosted · manual | skipped<br>Manual smoke: Canonical Workspace manager for research and project workspaces. | `UI/routes/option-workspaces.tsx` | 200 · Workspaces |
| `/world-books` | `world-books.tsx` | default self hosted · include | active | `UI/routes/option-world-books.tsx` | 200 · Feature unavailableWorld Books are offline |
| `/writing-playground` | `writing-playground.tsx` | advanced self hosted · manual | skipped<br>Covered in Stage 5 release gate; intermittently trips the global error boundary during full all-pages traversal in CI. | `UI/routes/option-writing-playground.tsx` | 200 · Sessions New session Sessions Manuscript Create your first session to start writing. No session Ge |

## Framework and local APIs

| Entry | Check |
|---|---|
| `WEB/pages/_app.tsx` and `_document.tsx` | Web shell, app providers, document initialization, shared layout, language and theme. The global provider/query client ownership is covered by TASK-15941.303. |
| `WEB/pages/api/hello.ts` | Chromium polled the actual handler to distinguish server availability from client-side loading. It returns a small JSON object with HTTP 200. |
| `WEB/pages/api/documentation/manifest.ts` | The real Next handler returned 199 server documents and zero extension documents from the archive with the documentation sources present. |
| `WEB/pages/api/documentation/content.ts` | The known extension guide returned 404. The viewer displayed a synthetic README; TASK-15941.4 records source lookup and acceptance criteria. |

## Remaining browser depth

Start with `/admin/billing`. For admin billing, TASK-15941.14 explains the reproduced Strict Mode loading failure and the separate control with an ordinary server switch. After remediation, repeat the administrative dashboard workflow with the correct role and a seeded billing record. Other rows still require full workflows where only a landmark was captured.
