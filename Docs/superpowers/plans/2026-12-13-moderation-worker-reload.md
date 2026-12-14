# Moderation Worker Policy Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** TASK-13950.205: enforce stable persisted edits on the first eligible worker call due after five seconds without restarting workers.

**Architecture:** Build one replacement snapshot away from live API state. A registration-owned synchronous coordinator serializes refresh and publishes by reference; async hooks offload resolution, then use existing moderation execution.

**Tech Stack:** Python stdlib, existing PolicyCompiler, gateway hooks, ModerationReviewStore, pytest.

---

[Design](../specs/2026-12-13-moderation-worker-reload-design.md).
ADR required: no. Preserve [ADR-025](../../ADR/025-llm-provider-adapter-routing-and-overrides.md)
and [ADR-097](../../ADR/097-moderation-killable-stdlib-regex-execution.md).
No new DB schema, public API, poller, queue or regex engine.

Run from the repo root with the project virtualenv activated. In this worktree
use the shared project environment if there is no local one. Confirm imports
resolve to this checkout. Use these shell variables throughout:

```bash
source /Users/appledev/Documents/GitHub/tldw_server/.venv/bin/activate
export PYTHONPATH=".:tools/backlog-py/src:${PYTHONPATH:-}"
M=tldw_Server_API/app/core/Moderation
T=tldw_Server_API/tests/Moderation
S=tldw_Server_API/app/services
W=$T/test_worker_policy_reload.py
I=$T/test_worker_policy_incidents.py
python -m backlog_py --cwd . task TASK-13950.205
rg -n 'register_moderation_gateway_hooks\(' tldw_Server_API/app
```

For every stage, run the named test first and record the expected behavioral
failure (not an unrelated dependency or collection error). Repeat after the
change. Keep the task current via backlog-py. Before each commit, run Stage 5's
changed-file checks on that stage, inspect the staged diff and include the task.

## Stage 1: Build the candidate

**Status:** Not started. **Success:** Strict worker reads cannot partially
update policy; manual reload, API writes and startup remain compatible.

- [ ] In `$W`, use the real `make_service` fixture and its temporary files.
  Add this contract test. Use `tmp_path / "bl.txt"`, `"uo.json"`, and
  `"ro.json"` from `$T/conftest.py`. Run `python -m pytest -q "$W" -k candidate`.
  Expect missing worker loader behavior before implementation.

```python
def test_candidate_rejects_new_bad_rules(make_service, tmp_path):
    from tldw_Server_API.app.core.Moderation.worker_policy import load_candidate, ReloadFailure

    svc = make_service()
    path = tmp_path / "bl.txt"
    path.write_text("old -> invalid\n", encoding="utf-8")
    first = load_candidate(svc, None)
    path.write_text("valid -> block\nold -> invalid\n", encoding="utf-8")
    second = load_candidate(svc, first)
    assert second.rejects == first.rejects
    assert second.policy.block_patterns
    path.write_text("new -> invalid\n", encoding="utf-8")
    with pytest.raises(ReloadFailure):
        load_candidate(svc, second)
```

- [ ] In `$M/moderation_service.py`, extract shared pure transformations
  from runtime override parsing, global compilation and effective-policy
  selection. Pass explicit config, lines, runtime and PII rules to compilation;
  return the report as well as policy. Preserve existing tolerant wrappers
  and log behavior for non-worker callers. Reuse the resolved paths and
  baseline config, not the previously overridden effective settings.
- [ ] Create `$M/worker_policy.py`. Define `ReloadFailure(kind, reason)`
  with fixed codes and frozen `Snapshot` holding signatures, policy, surface
  flags, overrides, runtime and reject counts. Never expose or mutate its
  private mappings. Define `load_candidate(service, previous, *, force=False)`: stat the
  configured paths in fixed order; return the previous object if unchanged
  and healthy. Treat unconfigured and initially absent optional files as
  empty. Missing formerly present files and all other I/O failures reject.
  Read present files once into local values with strict UTF-8. Do not invoke
  the permissive file loaders. The ordinary singleton initialization is
  separate; never accept its fallback as a validated worker snapshot.
- [ ] Validate JSON objects before sanitizing. Reuse `_validate_override_actions`,
  `_validate_override_rules_strict`, `_sanitize_user_override` and runtime
  boolean/category parsing. Reject invalid recognized values, not unknown
  extension keys. Compile the original line list including comments and
  blanks. Use the compiler's zero-based issue indices, one per rejected line:

```python
indices = {i.index for i in result.report.issues if i.source == "blocklist"}
if None in indices:
    raise ReloadFailure("blocklist", "invalid")
rejects = Counter(lines[i] for i in indices)
if previous is not None and not rejects <= previous.rejects:
    raise ReloadFailure("blocklist", "invalid")
```

- [ ] Restat after compilation. Reject mismatched signatures. Test duplicate
  rejects, removal and reintroduction, malformed JSON, bad per-user rules,
  unsupported shapes, missing versus permission denied, valid empty files,
  runtime PII reset, and a replacement injected during compilation. Assert
  no live API fields change on success or failure. Repeat candidate tests;
  run existing compiler/service tests. Commit: `refactor(moderation): isolate worker policy candidates (TASK-13950.205)`.

## Stage 2: Serialize refresh and recovery

**Status:** Not started. **Success:** One attempt per due interval across loops
and threads. A failed first load cannot permit an unchecked call.

- [ ] Add this test in `$W`; run `python -m pytest -q "$W" -k refresh`.
  Expect missing coordinator before the change.

```python
def test_refresh_keeps_last_good(make_service, tmp_path):
    from tldw_Server_API.app.core.Moderation.worker_policy import WorkerPolicy

    svc = make_service()
    now = [0.0]
    cache = WorkerPolicy(lambda: svc, clock=lambda: now[0])
    old = cache.current()
    path = tmp_path / "uo.json"
    path.write_text("{", encoding="utf-8")
    now[0] = 5.0
    assert cache.current() is old
    path.write_text('{"7":{"enabled":false}}', encoding="utf-8")
    now[0] = 9.99
    assert cache.current() is old
    now[0] = 10.0
    assert cache.current().overrides["7"]["enabled"] is False
```

- [ ] Implement `WorkerPolicy(service_factory, *, clock=time.monotonic)` in
  `worker_policy.py`. Initialize deadline to negative infinity, snapshot to
  None and a dedicated threading.Lock. Inside `current()`, under that lock,
  check the deadline. For due work call the factory and candidate builder;
  force a fresh read after failure even if the old signature returns (pass
  a keyword `force=True`, retaining previous reject and presence history).
  Convert unexpected ordinary loader exceptions to sanitized failure codes;
  do not catch BaseException. State transition:

```python
try:
    candidate = load_candidate(self.service_factory(), self.snapshot, force=self.failed)
except ReloadFailure as error:
    self.failed = True
    event = self.failure_event(error)
else:
    self.snapshot = candidate
    self.failed = False
    event = self.legacy_or_recovery_event(candidate)
finally:
    self.next_due = self.clock() + 5.0
```

- [ ] Define `failure_event` to select retained versus unavailable based on
  snapshot presence and `legacy_or_recovery_event` to select degraded versus
  healthy. Capture snapshot and episode under lock; report after unlocking.
  Return that captured reference, or raise a sanitized unavailable exception
  even on a throttled call with no snapshot. Do not cache a fabricated policy.
- [ ] Use threading.Event barriers and an injected clock to assert one build
  under mixed sync/async contention, zero stat calls inside interval, no
  compile on unchanged signatures, and retry after failed cold load, deletion,
  restoration and same-mtime atomic replacement. Repeat refresh tests.
  Commit: `feat(moderation): serialize worker refresh and retain valid policy (TASK-13950.205)`.

## Stage 3: Report operational failures

**Status:** Not started. **Success:** A real review item is readable by the
admin API; reporting failures neither change enforcement nor flood logs.

- [ ] Create `$I`. Use the temporary review DB fixture pattern in the existing
  execution incident tests. Run `python -m pytest -q "$I"`. Assert the
  following on a captured upsert payload and validate the persisted row
  with `ModerationReviewItem` from `app/api/v1/schemas/moderation_schemas.py`:

```python
assert payload["phase"] == "unspecified"
assert payload["source_type"] == "moderation_engine"
assert payload["category"] == "moderation_engine_failure"
assert payload["context"] == {
    "operation": "worker_policy_reload", "kind": "user_overrides",
    "reason": "invalid", "disposition": "retained",
}
assert payload["matches"] == [] and payload["effective_policy"] == {}
```

- [ ] In `$M/execution_incidents.py` add an independent reload reporter using
  the existing ReviewStore upsert, safe-fields flags, high severity, fixed
  excerpt, needs_review and escalate. Do not manufacture a regex execution
  exception. Reject unknown labels before persistence. Reuse the bounded
  store timeout. Use a separate key namespace:

```python
key = f"worker-policy-v1:{kind}:{reason}:{disposition}:{int(time.time() // 300)}"
idempotency_key = hashlib.sha256(key.encode("ascii")).hexdigest()
```

- [ ] Claim an episode under the coordinator mutex; report outside it.
  Suppress unchanged successful reports until recovery. On failure permit
  a retry after 60 monotonic seconds, including on unchanged legacy snapshots.
  Associate completions with an episode generation so late writes cannot reset
  a newer incident. Log one recovery; never close an admin decision.
  Exercise reporter outage, two worker instances, same-bucket recovery and
  recurrence, and sentinel secrets absent in DB and captured logs. Repeat
  incident and reload tests. Commit: `feat(moderation): report worker refresh degradation (TASK-13950.205)`.

## Stage 4: Connect the gateway

**Status:** Not started. **Success:** Both hook modes honor refresh before
policy selection, without changing ordinary API or stream behavior.

- [ ] Add worker tests in `$W` using `make_service`, `stub_llm_registry` and
  the real gateway with the provider and request fixtures in
  `$T/test_gateway_hooks.py`. Run `python -m pytest -q "$W" -k gateway`.
  Use the gateway, PROVIDER and LLMPolicyRefusal imports from that module.
  In the test, import gateway_hooks as hooks and WorkerPolicy from worker_policy:

```python
svc = make_service()
now = [0.0]
cache = WorkerPolicy(lambda: svc, clock=lambda: now[0])
monkeypatch.setattr(hooks, "WorkerPolicy", lambda factory: cache)
hooks.register_moderation_gateway_hooks(worker=True)

def invoke():
    return gateway.perform_chat_api_call(
        api_endpoint=PROVIDER, model="m", api_key="k", streaming=False,
        messages_payload=[{"role": "user", "content": "newterm"}],
        llm_surface="rag.generation",
    )

invoke()
(tmp_path / "bl.txt").write_text("newterm -> block\n", encoding="utf-8")
now[0] += 4.99
invoke()
now[0] += 0.02
with pytest.raises(LLMPolicyRefusal):
    invoke()
assert len(stub_llm_registry.requests) == 2
```

- [ ] In `$M/gateway_hooks.py` add keyword-only `worker=False` to registration.
  Keep one pair and shared removal. Capture a registration-local holder in
  the hooks; ordinary registration permanently promotes that holder to API
  mode. Unregister detaches the holder, not a later registration. Do not
  hold the registration lock during resolution. Preserve direct hook calls.
- [ ] For eligible unresolved worker calls capture the holder's cache. Resolve
  base policy from one snapshot using Stage 1's shared selector; apply Guardian
  once. For async calls use `await asyncio.to_thread(resolve_worker, call, cache)`
  where `resolve_worker` returns the policy or skip, never mutating the call.
  Set the call cache only after awaiting; route unavailable through the
  existing input refusal or post-only output refusal. Await returned hook
  awaitables exactly once; do not consume async iterators. Preserve the
  existing empty-policy admission bypass. Test cancellation while paused
  inside the builder, an event-loop heartbeat, and subsequent recovery.
- [ ] Opt in only standalone bootstrap registrations. Inspect each call
  below, not embedded worker loops. Include a registration inventory test.

```text
tldw_Server_API/app/services/{media_ingest_jobs_worker,audio_jobs_worker}.py
tldw_Server_API/app/core/{Embeddings/services,Research,Explainer,Data_Tables}/jobs_worker.py
tldw_Server_API/app/core/TTS/tts_jobs_worker.py
tldw_Server_API/app/core/Collections/reading_import_jobs_worker.py
tldw_Server_API/app/core/Prompt_Management/prompt_studio/services/jobs_worker.py
tldw_Server_API/app/core/Evaluations/embeddings_abtest_jobs_worker.py
```

- [ ] Test both registration orders, repeated calls/removal, stale refresh
  after promotion, API-only edits, disabled-to-enabled overrides, both JSON
  sources, exemptions, post-only calls, cold refusal and recovery, and a
  stream spanning a policy change. Run `python -m pytest -q "$W" "$T/test_gateway_hooks.py" "$T/test_gateway_hooks_zero_calls.py"`.
  Commit: `feat(moderation): refresh standalone gateway policy (TASK-13950.205)`.

## Stage 5: Verify and document

**Status:** Not started. **Success:** Both acceptance criteria proven, no
new findings, documentation and task evidence current.

- [ ] Update `Docs/Code_Documentation/Moderation-Guardrails.md` worker paragraph:
  five seconds after completion, next eligible call, shared paths and review
  DB, atomic replacement, deletion versus intentional clear, degraded and
  cold-start behavior, recovery, and manual restart for config-path changes.
- [ ] Run all Moderation tests plus the Workflow regression. Expect no new
  failures. Compare unexpected failures with the clean dev base.
- [ ] For each stage scope checks to its explicit staged paths. Use the
  following from the root (Bash); expect no compiler errors, new lint or
  security findings. Inspect Bandit results including expected test asserts.

```bash
python -m pytest -q "$T" tldw_Server_API/tests/Workflows/test_engine_llm_user.py
git diff --cached --check
git diff --cached --name-only -z | xargs -0 pre-commit run --files
if ! git diff --cached --quiet -- '*.py'; then
    git diff --cached --name-only -z -- '*.py' | xargs -0 python -m py_compile
    git diff --cached --name-only -z -- '*.py' | xargs -0 ruff check --no-cache
    git diff --cached --name-only -z -- '*.py' | xargs -0 python -m bandit -f json -o /tmp/task-13950.205-bandit.json
fi
```

- [ ] Request independent review of the integrated diff. Record commands,
  results, skips, ADR assessment and review fixes in TASK-13950.205.
  Commit: `docs(moderation): explain worker policy refresh and recovery (TASK-13950.205)`.
  Do not mark merged or arm auto-merge during implementation.
