# Task127 instrumented public-CDP/onConnect capability diagnostic

Status: **Proposed; design only.** `readyForImplementation=false` and
`readyForHostedExecution=false`. Root associated this document pair with existing
Task127 and parent83 through backlog-py before edits. Only this document and the
[diagnostic plan](../Plans/IMPLEMENTATION_PLAN_native_sidepanel_public_cdp_driver_task127_20261205.md)
are released. Root owns tracking, exact source release and publication.

This design-only contract correction specifies an explicitly instrumented
public-CDP/onConnect capability diagnostic. Frozen d66fde and68f633 predecessors,
their exact document snapshots and proofs remain preserved. Root canonically
associated the correction before edits. No listener, Port, implementation,
browser, runtime or hosted execution is released.

## Purpose and observed boundary

Propose one instrumented public `connectOverCDP` diagnostic for the same owned
Chromium instance, profile and physical browser context. It would use a new
Playwright wrapper, with `noDefaults: true`, after the native target exists.
The current pipe profile remains unchanged. This is a different driver boundary,
not recovery of the original wrapper or a relabelled result. It cannot establish
unchanged cold behavior, full-workload behavior or historical replay, and does
not confer native acceptance.

The once-consumed TEMP63 result (run47504915156, diagnostic63f164ce) reports
SIDE_PANEL1, original matching Page0, an owned CDP page target in the options
browser context with attached=false, and public Pages options1/empty1/sidepanel0.
Chrome views report visible/focused, but native-window validity is false and
window equality is unknown. Source/cleanup checks passed; feasibility/native/
release remained false. These facts neither prove an attachment cause nor waive
the missing supported Page and later actionability/identity checks. No evidence
is fetched again by this design.

## Alternatives and source basis

| Approach | Assessment |
| --- | --- |
| Current pipe owner and existing context | Keep as the historical baseline. No documented public browser-CDP adoption route into its existing Page map was found. |
| One fresh public reconnect to the same browser | Proposed, unproved. A new root autoattachment pass can consider existing related targets and create its own Page wrappers. |
| Private Playwright hooks, attach-other switch, raw DOM driver, tab/overlay or copied surface | Rejected. These bypass the supported Page/native-surface contract. No browser recreation, storage injection or permission change is proposed. |

Pinned Playwright1.65.1 source establishes these narrower facts:

- [CRBrowser.connect](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/src/server/chromium/crBrowser.ts#L61)
  creates a new root and persistent-context wrapper, enables root autoattachment
  and waits for initialization. It has no target-list/manual-attach fallback.
  Root attachment creates the Page map entry; context membership alone is
  insufficient. [CDP Target](https://raw.githubusercontent.com/ChromeDevTools/devtools-protocol/master/pdl/domains/Target.pdl)
  describes attachment of existing related targets; the reviewed current schema
  digest is retained in the proof packet, not assumed to match the bundled build.
- [Chromium reconnect](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/src/server/chromium/chromium.ts#L90)
  connects to a public HTTP/WebSocket endpoint and calls that new root path.
  It creates no physical browser context or new native document.
  [Page initialization](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/src/server/chromium/crPage.ts#L472)
  still enables Page/Runtime domains, creates bindings and can pause/resume
  targets. Reconnect is active automation, not a read-only observation.
- [Public noDefaults](https://github.com/microsoft/playwright/blob/v1.65.1/docs/src/api/class-browsertype.md#L233)
  avoids new default-context focus/download/media overrides. It does not undo
  existing state or prove native focus. No emulation override may replace a
  failed focus predicate.
- [Launch transport](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/src/server/chromium/chromium.ts#L355)
  retains the managed pipe even with custom arguments. Explicit debugging-port
  arguments trigger endpoint-readiness handling. These files do not prove actual
  dual pipe/port operation, loopback binding or the bundled browser's
  DevToolsActivePort contract. Current launch establishes no public endpoint.

The retained [bundle declaration](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/browsers.json)
names Chromium159.0.8154.6/revision1255, expected-only until executable attestation.
That tag's [listener source](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/chrome/browser/devtools/remote_debugging_server.cc#335)
supports independent pipe/HTTP startup and loopback binding. Its
[HTTP source](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/content/browser/devtools/devtools_http_handler.cc#278)
atomically writes port/LF/browser-WebSocket-path without requiring a final LF;
descriptor IDs and [CDP target IDs](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/content/browser/devtools/protocol/target_handler.cc#96)
share agent-host identity. These source correspondences do not establish actual
executable, listener, endpoint ownership, native initialization or timing proof.

## Endpoint eligibility and two identity barriers

Only a fresh job-owned profile and a proved loopback-only endpoint are eligible.
The candidate is an ephemeral debugging port alongside the original pipe; its
exact argv is **not yet released**. Bind the bundled executable/revision and
first verify the corresponding official Chromium launch/listener/profile-file
contracts. An address flag alone, loopback reachability alone or a profile file
alone does not prove absence of an external listener.

Require a regular, non-link DevToolsActivePort file, at most4096 bytes/two lines,
created in that initially fresh owned profile, stable identity/content, a valid
nonzero port and the exact browser WebSocket path. Reject foreign/default
profiles, stale files,
wildcard/non-loopback addresses, redirects, proxies, credentials, arbitrary URL
schemes and channel-name profile discovery. Endpoint bytes, paths and identifiers
stay private. Actual listener ownership/binding must have an independently
reviewed closed proof; no broad process/socket scan is authorized here.

Root approved this ordering; there is only **one** reconnect:

1. **Owner barrier, before the unchanged Settings click.** Join the owned endpoint
   to the original public owner/session, profile, physical browser context and
   original options target. A candidate is the endpoint's fixed public
   `/json/list` descriptor, privately matched to the original options Page's
   public CDP target identity. Bound it to65536 bytes/128 rows/8 owned matches;
   stream under the shared deadline before strict JSON parsing. Its exact bundled-
   browser schema, target-ID correspondence and listener-ownership proof remain
   source gates; none of these metadata caps enlarges existing owner/output caps.
   Matching version strings, URLs, port numbers or directory spelling alone is
   insufficient. No pre-validation reconnect wrapper is allowed. If supported
   endpoint data cannot prove this join, this profile is ineligible.
2. **Native barrier, after the unchanged SIDE_PANEL/no-TAB observation.** Make
   one fresh public reconnect with `noDefaults: true`. Privately join its Page,
   browser/context/target/document identities to the already-created owned native
   target and original extension context before any panel action or acceptance.
   Require a source-supported public document/context-to-Page/target relation,
   unique matches and unchanged endpoint/profile ownership. Matching URLs alone
   cannot manufacture document equality. Missing, malformed, foreign, ambiguous
   or changed identities refuse.

The original single options Page is baseline setup. Add no `newPage`, tab,
synthetic document, auto-open, cached extension state or second validation
connection. The creating Settings click necessarily precedes native-target
identity; no native-target-before-creation claim is made.

## Conditional document bridge

Reject Page/frame/loader/DOM substitution. [Page loader IDs](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/third_party/blink/renderer/core/inspector/identifiers_factory.cc#84)
use a DevTools navigation token, frame IDs use DevTools frame identity and DOM IDs
are integers. Extension document IDs have a separate
[per-document origin](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/extensions/browser/extension_api_frame_id_map.cc#398).
No URL/token conversion or undocumented getDocumentId shortcut supplies the join.

The proposed bridge reads documented receiver-side
[Port.sender.documentId](https://developer.chrome.com/docs/extensions/reference/api/runtime#type-MessageSender).
It is optional. When present, messaging and getContexts use the same document-ID
helper for the actual sending RenderFrameHost. Chromium
[populates the source conditionally](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/extensions/browser/api/messaging/message_service.cc#624);
do not predict sidepanel availability or infer it from chrome.tabs.getCurrent.
Absent/empty/unknown sender metadata refuses.

The bound5ed [production onConnect callbacks](https://github.com/rmusser01/tldw_server/blob/5ed9317ce0a8b82dd20a65cf2ecff777718ca963/apps/packages/ui/src/entries/background.ts#L4620)
both receive the event and check sender trust. Their operation names are
pgCopilot, tldw:stt and tldw:stream. An unmatched own-extension name enters none
of those branches. Nevertheless, the channel can queue/wake a worker and affect
liveness; a restart can run ordinary application startup. Do not describe the
probe as globally passive or claim unchanged worker lifetime from handler guards.

The prior design added a universal G0/G1 generation/uniqueness admission guard;
it was absent from the original15 expects and current acceptance criteria, and
would not prove passivity. This correction removes only that added guard.
Worker continuity is **UNKNOWN** and lifecycle effects are **UNVERIFIED**.
Existing worker-based original readbacks remain mandatory against their original
worker and may fail normally; never select a replacement worker to force a pass.

The source limitation remains explicit. [ProcessManager](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/extensions/browser/process_manager.cc#996)
creates a UUID for a tracked running instance and removes it on stop, while
[getContexts](https://chromium.googlesource.com/chromium/src/+/refs/tags/159.0.8154.6/extensions/browser/api/runtime/runtime_api.cc#1185)
exposes only the first active worker with its uniqueness check disabled.
[Playwright's worker](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/src/server/chromium/crServiceWorker.ts#L41)
handles execution restarts without exposing that UUID/start-token join. These
contracts do not establish universal execution continuity or uniqueness. They
are limitations, not an observed hidden-worker event, historical cause or pass.
No additional worker-observation API is proposed.

Within barrier2 the finite sequence is:

1. After supported native Page acquisition, join its public target/context
   identity with owned proof sessions, then capture
   one proof-only public JSHandle to its actual main-frame document and check it
   remains current. Install one receiver in the **original
   options Page**, represented by a closed JSHandle with read/retire operations.
   Its closure owns the exact runtime.onConnect listener reference; no globals,
   method replacement or new Page. Accept exactly one fresh nonce-qualified name,
   different from every production name, and the expected own-extension/native
   source. Foreign/wrong-nonce ports are untouched; duplicates refuse.
2. In that genuine native Page/main frame, call runtime.connect exactly once
   using that name. Own its initiator Port through a proof-only handle. There is
   **no sendMessage, postMessage, payload echo or recognized production name**.
   Read sender metadata only at the receiver, never from the initiator Port.
3. Require actual bounded nonempty sender documentId and exact opaque equality
   with the unique live SIDE_PANEL getContexts row. Require unchanged public
   target/context/source identity and current document-handle equality before/
   after the handshake, with stable context document identity. Navigation,
   destroyed realms, missing metadata or ambiguity refuse. This proves document
   stability during the bridge, not after handles retire through later UI work.
4. Disconnect both correlated owned Port endpoints, remove only the owned
   listener by function reference and dispose every proof-only JSHandle/CDPSession.
   A disposed handle does not close its Port or remove its listener. Credit
   actual completed operations and the public immediate/idempotent disconnect
   contract, not flags/call counts alone. onDisconnect fires on the other end;
   do not invent symmetric acknowledgements. Never close foreign ports/listeners.
5. Confirm **all added bridge resources retire before any panel action or
   acceptance**. Keep worker continuity UNKNOWN and lifecycle effects UNVERIFIED;
   completed cleanup cannot prove absence of wake/startup/resource effects. The
   fresh driver transport/Page remain for original panel actions; those are not
   proof-only handles.

Register pending handle/listener/Port work before awaiting it. Retain ownership
of late success under cancellation/timeout; a stopped flag cannot abandon an
owned endpoint. Unknown ownership or retirement is not zero resources. Missing
the1000ms limit blocks panel actions and qualification: attempt owned cleanup in
the original failure/physical-owner envelope, preserve the deadline failure and
report unknown cleanup honestly. No fresh allowance, replacement bridge or
second reconnect is permitted.

## Oracle and budget boundary

A future profile must be selected explicitly before launch, with no silent pipe
fallback. Its action context would be the secondary wrapper of the same physical
context. Root must review that exact mapping before code release. Preserve all
original **15 expect predicates and 2 polls**, including SIDE_PANEL/no same-URL
TAB, one supported matching Page, visible/clickable body, window/document/target
identity, no tab, actual focus and resource/error checks. Record the original
owner's Page observation separately, with its sampling meaning; never turn the
historical Page0 poll into a pass or claim byte-identical execution after changing
the action wrapper. Every predicate remains mandatory for the new profile.

| Original source oracle | Required mapping |
| --- | --- |
| 1 extension identity;2-3 manifest checks | Same sealed artifact, worker and original comparisons. |
| 4-5 Settings visible/enabled | Original options Page/click; owner barrier passes first. |
| 6 SIDE_PANEL poll;7 same-URL TAB0 | Original context query,15s poll and no tab substitute. |
| 8 matching supported Page poll | Explicit fresh wrapper of the same physical context, original15s poll; original-owner Page observation remains separate. |
| 9 visible body and original body click | Genuine joined Page, after bridge listener/Port/proof-handle retirement. |
| 10 window equality;11 no tab;12 focus;13 target URL | Original predicates; no window replacement or focus emulation. |
| 14 resource hashes;15 page-error0 | Original actual inventory loop and source/artifact checks. |

These are all15 source expect callsites, not15 synthetic result flags. The
resource-hash callsite still executes for the actual validated inventory.

Native-window validity is an independent gate. Do not normalize an invalid value,
replace it with the options window or infer inequality from null. Even successful
Page attachment cannot qualify the profile until the original window/identity
predicates genuinely pass.

Keep one case, workers1/retries0/repeat1, **180000ms case / 240s process**, the
30s worker limit, original 15s UI/poll caps and existing resource/cleanup limits.
Propose one shared, non-renewable at-most **1000ms acquisition/optional-observation
allowance**, clipped to the remaining case deadline, starting at the owner
barrier. The intervening click/poll does not pause it. It covers acquisition,
listener, both Port endpoints and proof-only handles, all retired **before panel
actions**. Reconnect uses only a strictly positive remaining timeout, never its
default30s or timeout0. The driver transport/Page then serve original panel
actions and retire with both browser owners within original180s/240s cleanup
envelopes; no new1000ms is granted later. Optional failure observations also get
no fresh allowance. Actual fit is unknown. Expiry makes the
profile ineligible; no timeout increase, retry, shortened original assertion or
second connection follows.

## Ownership and closed evidence

The secondary wrapper owns its transport/session listeners; the original
persistent context/process-group owner retains physical browser shutdown.
[Connected close](https://github.com/microsoft/playwright/blob/v1.65.1/packages/playwright-core/src/server/browser.ts#L186)
delegates to the reconnect adapter's transport-close and owned temporary cleanup,
unlike the launched owner's browser-close/process retirement path. Retire the
secondary first, then perform the original context/group cleanup and artifact/
source checks within their unchanged envelope. Neither close is proof of the
other owner's retirement.

Register the pending connect before awaiting it. Timeout/cancellation cannot mean
"no secondary": retain ownership of late success and close that returned wrapper.
Unknown completion or unconfirmed disconnect remains an explicit failed cleanup
fact. Do not detach the original owner, close foreign contexts, sweep PIDs, kill
by name or reset a global registry. Preserve the primary error independently of
cleanup failure; no cleanup exception may replace the original oracle error.

The future exact-schema capsule may add a literal driver-profile label, finite
checkpoint/reason/outcome labels, bounded separate owner/driver Page counts and
nullable booleans for endpoint/binding/profile/browser/context/target/document/
window joins, connect attempt/completion, secondary retirement and physical
cleanup. Add only closed unique-receiver, document-stable and listener/Port/
proof-handle retirement predicates; raw IDs, nonces and handles stay private.
Label the profile explicitly instrumented; worker continuity stays UNKNOWN and
lifecycle effects UNVERIFIED, without a generation/uniqueness admission field.
Unknown/missing/malformed required identity or retirement facts never qualify.
Publish no endpoints,
ports, paths, target/context/document/window IDs, titles, content or raw errors.
Retain all existing source/artifact/cleanup fields and diagnosticOnly=true,
nativeUatQualified=false, certifiesRelease=false. A new wrapper cannot be credited
through CDP/views alone or substituted into the old capsule's qualification path.

## Release decisions and remaining holds

Before any implementation, Root must approve: the bundled Chromium dual-transport
and loopback/endpoint proof; the fixed descriptor/identity protocol for barrier1;
the conditional Port/document join, explicit instrumentation/effect disclosure
and exact two-barrier/15-predicate wrapper mapping; bridge retirement before
panel actions and later driver/physical cleanup within unchanged limits. If any
source gate has no supported solution, stop this alternative. Public API
availability is not runtime proof.

No current code/workflow, launch argument, permission, extension/application
config or storage changes here. No browser/RPC/port/test/Actions/evidence activity
occurs. Four later real backend/provider/PostgreSQL/scenes remain held, including
unavailable original provider/card/scene inputs. No missing-provider replay,
native protocol, cold, full-owner or release result is promoted.

ADR required: **no new durable production rule** for this proposed CI profile.
Preserve [025](../ADR/025-llm-provider-adapter-routing-and-overrides.md),
[030](../ADR/030-configured-local-llm-egress-policy.md),
[049](../ADR/049-chat-history-selection-ownership.md),
[059](../ADR/059-backlog-py-task-editor-cutover.md) and
[084](../ADR/084-backlog-task-ids-unique-checked-on-every-pr.md).
Root carries the assessment into tracking; no ADR rationale or status is edited.
