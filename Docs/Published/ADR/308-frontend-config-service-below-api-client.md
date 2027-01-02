# ADR-308: Connection-config lifecycle is a narrow service below the API client

**Status:** Proposed
**Date:** 2026-12-08
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (direction given via TASK-13526 remainder burndown)
**Related task:** TASK-13526
**Related spec/plan:** `Docs/Plans/2026-12-08-config-service-extraction-13526-implementation-plan.md`

## Decision

In `packages/ui`, the tldw connection-config lifecycle (load, hydrate, commit, clear and
pre-flight-check `tldwConfig`) lives in one narrow module,
`services/tldw/config-service.ts` (`TldwConfigService`), which `TldwApiClient` composes and
delegates to. Modules that load with the shared bundle (UI stores, bootstrap code) depend on
that service for connection config and never statically import `TldwApiClient` or its domain
mixins. The import-cycle ratchet enforces this as an import boundary.

## Context

`TldwApiClient.ts` statically imports every API domain mixin (14 today), so any static import
of it brings the whole API surface into the importing chunk. The connection store is reachable from
`_app` and needed only `initialize`, `getConfig`, `updateConfig` and
`clearManualSingleUserCredentials`; to keep the client out of the bundle every page downloads,
it lazy-imported the client through a `getTldwClient()` helper. That workaround was a comment
and a convention with nothing enforcing it, and it forced an async dynamic import for
synchronous-intent config reads.

The lifecycle was already self-contained inside the client: one contiguous block owns the
config cache, its storage handles and the initialization counters, and the domain mixins reach
it only through public methods. Its own dependencies never import the client at runtime.

This carries out the workaround-removal half of ADR-069's Stage 3 follow-up.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep the dynamic-import workaround | Unenforced convention; every future shared-bundle consumer of connection config must rediscover and re-apply the trick. |
| Convert the store to a static import of the client | Pulls the client and every domain mixin into the shared bundle, the regression the workaround exists to prevent. |
| One module-level singleton for all config state | Tests construct `new TldwApiClient()` hundreds of times and rely on a fresh config cache per instance; a global cache would bleed state between them and change ad-hoc client semantics. |
| Service that calls only its own methods internally | The auth-commit and configuration suites steer the real lifecycle by replacing the client's public `initialize` and `getConfig`; bypassing them would leave those suites asserting against methods the lifecycle no longer calls. |
| Put the lifecycle in a new domain mixin | Mixins are applied to the client prototype and typed by the merged client interface; the store would still have to import the client module to reach them. |

## Consequences

- `TldwConfigService` is created per client by default, preserving per-instance config caches
  for ad-hoc clients. The exported `tldwClient` is constructed with the exported
  `tldwConfigService` singleton so that the client and its non-client consumers share one
  state.
- The service keeps a host back-reference to the client it serves, so its internal
  `initialize` / `getConfig` / credential steps still go through the client's public methods.
  In production that is the same call; it keeps the client's public methods the seam that
  overrides and tests observe.
- `services/tldw/config-service.ts` and `store/connection.tsx` must not statically reach
  `services/tldw/TldwApiClient.ts`, `services/tldw/index.ts` or `services/tldw/domains/`.
  `scripts/check-ui-import-cycles.mjs` reports a violation as a failure; adding a static import
  of the client to either module fails the `frontend-required` gate.
- `TldwConfig` is defined in the service module and re-exported by the client module, so
  existing type imports keep resolving. New code should import it from the service module.
- The store's RAG health read goes through `apiSend` rather than a client domain method, since
  a single domain call is not a reason to load every domain.
- The service's chunk joins the shared `_app` set, which the client's never enters. Measured on
  the production WebUI build: shared `_app` 574.5 -> 580.2 KB gzip (+5.7 KB, 33 -> 34 files)
  against the 604 KB budget, while each API-client chunk shrinks by about 5 KB. This is a
  boundary win, not a shell-size win.

## Follow-up

- `tldw-server.ts` still imports the client for `healthCheck` and provider config; moving those
  onto narrow modules would let its three lazy importers become static.
  _Reassessed 2026-12-17 (TASK-13526): narrower than stated, and not sufficient on its own.
  `services/tldw/TldwModels.ts`, the `tldwModels` that `tldw-server.ts` calls throughout, imports
  `tldwClient` and `isActiveCookieSessionConfig` from the client module, and `tldw-server.ts`
  already has 25 static importers. Freeing the module means moving `TldwModels` off the client
  first, an extraction the size of this one. Left as is until that is decided._
- `getCurrentBrowserSurface` is still defined as a local copy in six other modules and
  `getQuickstartWebUiServerUrl` in four; only the client's copies moved.
  _Done 2026-12-17 (PR #5847). The six modules import both helpers from `browser-networking.ts`
  and a guard test keeps each helper to one definition._
- Two WebUI routes (`routes/auth-magic-link.tsx`, `routes/link-connection.ts`) still load the
  client lazily only to call `getConfig` / `updateConfig`; they can now import the service
  directly. `routes/login.tsx` also needs `getFirstRunMetadata`, so it keeps the client.
  _Done 2026-12-17 (PR #5845), with a correction to "directly": the routes import the service
  lazily, where they lazily loaded the client. Imported statically, the service grows first-load
  JS. Measured on the production WebUI build against the untouched base, route-own chunks went
  from 20.0 to 41.7 KB gzip on `/auth/magic-link` and from 147.0 to 153.4 KB on `/login`, while
  the shared `_app` set moved only 599.5 to 599.7 KB: the bundler copies part of the service's
  dependency closure into each route's first-load chunk. `routes/login.tsx` keeps one lazy client
  call for `getFirstRunMetadata`._
