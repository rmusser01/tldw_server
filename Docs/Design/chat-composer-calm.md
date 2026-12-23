# Calm Chat composer

Task: TASK-13275. Mode: Operate. User-selected direction: a calmer writing space, with tools revealed when needed.

The existing Chat page identity, semantic theme tokens, typography, and configured composer-style preference remain authoritative. This is a local composer redesign, with no new visual identity or dependencies.

The message field and essential footer form one bordered editing surface. The footer retains attachments, a labelled Tools disclosure, the model picker, and the existing delivery control. Mobile keeps these controls reachable instead of suppressing the toolbar. Prompt assistance moves into Tools. Command hints share the attachment/Tools row, and history/temporary mode shares the model/delivery row; neither gets a dedicated footer line.

Tools uses one persisted disclosure (the existing playgroundComposerOptionsExpanded key), closed for new users and preserving explicit saved choices. Its groups use headings and visible rules: context setup, prompts and people, and response/tools. Related actions have explicit rows: source search/web/research; Modes/MCP; Prompt/System prompts/assistance; character selection; Buddy/role-play; response settings/generation/compare; and formatting/OpenUI/other tools. The bounded scrolling tray keeps a growing tool list from consuming the viewport. Escape closes the tray and returns focus to Tools. Existing feature pickers and settings remain responsible for their own interaction. The current dev storage hook retains watch-before-read ordering, pending-read protection, visit-only recovery and owned focus handling.

Selected context and warnings remain actionable when Tools is closed; idle counters are omitted. Dictation and voice share the model/delivery controls row, with a compact microphone button on small screens; active sessions remain available to stop when Tools is closed. Selectors remain mounted, and external starter events reveal Tools before opening them. Buddy setup retains its opening control for return focus.

Preserve text ownership, drafts, IME input, slash commands, mentions, privacy locks, capability checks, queue/stop behavior, errors, and notices. The existing optional V1/V3/V5 shells continue to wrap the same shared input/footer; V5 delegates delivery to the shared footer.

ADR required: no. This changes presentation and disclosure within existing shared UI boundaries; storage, server APIs, provider integration, and security ownership do not change.

Validation: focused component and integration tests, responsive browser checks at 1440×1000 and 390×844 in light and dark themes, composer-scoped axe checks, optional-shell delivery checks, TypeScript, scoped ESLint, Bandit applicability check, and a bounded Impeccable review.

## Tools panel review follow-up (2026-12-10)

A heuristic review of the open Tools panel found controls that did not say what they do. The quick wins:

- Search & Context keeps one name; its open state shows with the shared on-state tint and `aria-expanded`, not a "Close …" label plus `aria-pressed`.
- The OpenUI toggle is named "Interactive response" (matching the "Interactive response on" status), with the tooltip keeping the OpenUI name, and uses the shared text-control size.
- Improve prompt shows its name beside the icon in Tools (`showLabel`); the side panel keeps the icon-only trigger.
- At-rest Truncation and Context mix readouts leave Tools. As warnings they still join the active-context strip; the token meter's context window dialog keeps both figures.
- "Chat settings" uses sentence case like its neighbours.

Deferred to the panel restructure (rows with inline values, one home per feature): removing Modes, which still backs the `toggle_modes` shortcut and the "Review modes"/"Adjust modes" conflict actions; merging Character, Avatar and Role-play setup; clearer MCP and Avatar names. More tools moves into the composer bar separately.
