# Research Workspace Final UAT Runner

Use this runner when re-certifying the Research Workspace UAT matrix from a
clean browser/session state. It is designed for local and Codex macOS sessions
where browser launch failures must be separated from product failures.

## Prerequisites

- Backend API is running and healthy at `http://127.0.0.1:8000`, or set
  `NEXT_PUBLIC_API_URL`/`TLDW_E2E_SERVER_URL` to the active backend.
- Local network access to `127.0.0.1` is allowed for the Codex session.
- The selected Playwright browser channel can launch in the host session.
- If the WebUI is autostarted, bind it to localhost explicitly. The runner
  defaults to `bun run dev -- -H 127.0.0.1 -p 8080` instead of the broader
  bind that previously failed with `EPERM`.
- Strict sandbox diagnostics require a backend started with the sandbox route
  enabled in `config.txt` or a temporary `TLDW_CONFIG_FILE`. Normal runtime
  does not use `ROUTES_ENABLE=sandbox`; that override is test-only.

Add this to a copied backend config used through `TLDW_CONFIG_FILE`:

```ini
[API-Routes]
stable_only = true
enable = sandbox

[Sandbox]
enable_execution = true
```

Keep `stable_only = true` in copied configs; omitting it changes the backend
route-policy fallback for an explicitly present `[API-Routes]` section.

For real Docker evidence, start the backend with fake execution disabled and a
reachable Docker daemon:

```bash
TLDW_CONFIG_FILE=/tmp/research-workspace-uat-sandbox-config.txt \
SANDBOX_ENABLE_EXECUTION=1 \
TLDW_SANDBOX_DOCKER_FAKE_EXEC=0 \
python -m uvicorn tldw_Server_API.app.main:app --host 127.0.0.1 --port 8000
```

### Local llama.cpp Generation

For JSON-generation UAT with a reasoning-capable model, explicitly select the
server's non-reasoning mode when that is the intended validation configuration:

```bash
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 9099 \
  --ctx-size 8192 --reasoning off
```

`LLAMA_ARG_REASONING=off` is the equivalent llama.cpp server environment setting.
Setting `LLAMA_CPP_ENABLE_THINKING=false` on the backend does not configure the
server's reasoning mode. If reasoning is intentionally enabled, its tokens also
consume the completion budget. A response with `finish_reason=length` is not
valid generation evidence; quiz generation reports a `max_tokens` exhaustion
error instead of treating empty or truncated JSON as successful output.

## Command

From `apps/tldw-frontend`:

```bash
bun run e2e:research-workspace:uat
```

The command runs these focused specs by default:

```text
e2e/workflows/research-workspace.spec.ts
e2e/workflows/research-workspace.real-backend.spec.ts
```

Useful overrides:

```bash
TLDW_WEB_AUTOSTART=false \
TLDW_WEB_URL=http://localhost:8080 \
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 \
TLDW_E2E_REQUIRE_SANDBOX_WORKSPACE_RUN=1 \
TLDW_E2E_EXPECT_SANDBOX_RUN_PHASE=completed \
bun run e2e:research-workspace:uat -- --no-autostart
```

```bash
bun run e2e:research-workspace:uat -- \
  --spec e2e/workflows/research-workspace.spec.ts \
  --grep "opens and closes workspace search"
```

## Measure Studio loading with saved outputs

Use an authenticated local WebUI and a workspace whose saved outputs all come from section-generation jobs. The quickstart WebUI can bootstrap its own single-user session. The check opens that existing workspace in a fresh Chromium context and reloads the same tab. It reads the saved outputs list without starting a generation job.

From `apps/tldw-frontend`, set the WebUI origin and the prepared workspace ID.

```bash
TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://127.0.0.1:8080 \
TLDW_RESEARCH_WORKSPACE_ID="<workspace-id>" \
bunx playwright test e2e/workflows/research-workspace-artifact-loading.manual.spec.ts \
  --project=chromium --workers=1 --reporter=line
```

Each navigation prints the time from navigation start to the first visible saved output card, plus the artifact requests' durations and encoded, decoded and transfer bytes. The Playwright test attaches both samples as JSON. It requires a successful metadata read and fails if Studio requests the full artifact list or any individual artifact during entry. Compare timings on the same workspace and machine across builds.

## Shared Recipient CI Coverage

The deterministic recipient spec uses stubbed canonical API responses to cover
desktop and mobile interaction behavior:

```bash
bunx playwright test e2e/workflows/research-workspace.shared-recipient.spec.ts \
  --project=chromium --reporter=line --workers=1
```

This is CI interaction coverage only. While a `shared` query parameter is
active, its request ledger fails on local workspace, Studio, notes, MCP, ACP,
sandbox, artifact, source mutation, extension writable-destination, and removed
full-media requests. Recipient API traffic must stay under the canonical
`/api/v1/sharing/shared-with-me/{share_id}/...` paths.

Task 11 remains the live product-truth gate. Its real backend, WebUI, and CDP
evidence must exercise owner, member, and nonmember identities; source changes;
membership and share revocation; recipient credentials; request correlation;
and the absence of local or owner sentinel leakage. A passing stubbed spec does
not certify those live boundaries.

## Evidence

The runner writes two files by default:

- `test-results/research-workspace-final-uat-report.json`
- `test-results/research-workspace-final-uat-evidence.json`

The evidence file has a `status` field:

- `passed`: the focused specs executed without skips, flaky tests, or
  unexpected failures.
- `product_failed`: tests executed but assertions, skips, or flakiness mean the
  product is not certified.
- `environment_blocked`: the browser/server/test harness did not reach product
  assertions. This is not a product pass.

Known environment-blocked signatures include macOS browser-launch Mach port
errors such as `bootstrap_check_in ... Permission denied (1100)` and localhost
bind failures such as `EPERM ... 0.0.0.0:8080`.

## Codex In-App Browser Fallback

If standalone Playwright reports `environment_blocked` in a sandboxed Codex
macOS session, use the in-app browser/CDP surface for the final UAT pass and
record:

- Browser URL, backend URL, auth mode, seeded data, and login/key state.
- Screenshots for each persona state.
- Console errors, page errors, failed network requests, and timing notes.
- Which workflows were verified, blocked, or skipped.

Do not mark blocked or skipped standalone Playwright runs as product passes in
the UAT matrix. Record them as environment-blocked and link the in-app CDP
evidence or the follow-up task that removes the blocker.
