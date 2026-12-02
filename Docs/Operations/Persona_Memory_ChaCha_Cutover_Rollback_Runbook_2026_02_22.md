# Persona Memory ChaCha Cutover + Rollback Runbook (2026-02-22)

## Purpose
Cut over persona memory reads/writes from legacy `PersonalizationDB` to `ChaChaNotesDB` with an idempotent backfill and a reversible rollout path.

## Safety Invariants
- Personalization opt-in remains the write/read gate for persona memory behavior.
- Use `dual_write` during rollout to keep rollback lossless.
- Keep `chacha_first_fallback_legacy` until backfill and parity checks are complete.

## Runtime Flags
Set via env vars or `[persona]` config keys:
- `PERSONA_MEMORY_READ_MODE` / `persona_memory_read_mode`
- `PERSONA_MEMORY_WRITE_MODE` / `persona_memory_write_mode`

Allowed values:
- Read: `legacy_only`, `chacha_only`, `chacha_first_fallback_legacy`
- Write: `legacy_only`, `chacha_only`, `dual_write`

## Rollout Phases
1. Baseline
- Read: `legacy_only`
- Write: `legacy_only`

2. Safe cutover (recommended)
- Read: `chacha_first_fallback_legacy`
- Write: `dual_write`
- Outcome: new writes land in both stores; reads prefer ChaCha and fall back to legacy.

3. Final cutover
- Read: `chacha_only`
- Write: `chacha_only`
- Do this only after parity checks are stable.

## Backfill (Idempotent + Resumable)
Run from repo root:

```bash
source .venv/bin/activate
python - <<'PY'
from tldw_Server_API.app.core.Persona.memory_integration import backfill_persona_memory_from_legacy

user_id = "1"
persona_id = "research_assistant"
checkpoint = None

while True:
    result = backfill_persona_memory_from_legacy(
        user_id=user_id,
        persona_id=persona_id,
        batch_size=200,
        checkpoint=checkpoint,
        include_usage_events=True,
    )
    print(result)
    if result.completed:
        break
    checkpoint = result.next_checkpoint
PY
```

Save the entire `next_checkpoint` for this user and persona after each successful batch. Each stream records its last source timestamp and ID, so deleting an earlier row during a repair cannot skip a later one. The offset fields count processed rows. Older checkpoints containing only offsets safely replay from the beginning. A storage error raises and stops the loop. Fix the error and retry from the last saved checkpoint. Rows already committed by the interrupted batch keep their deterministic IDs. Resuming from `None` also works if the checkpoint was lost or if historical rows were added behind the saved position.

If you ran an earlier cutover, repeat it from `checkpoint = None` for each migrated user and persona before relying on `chacha_only` reads. The replay archives existing copies of hidden legacy memories and preserves destination content, previously archived memories, and deletions. Newly migrated hidden memories enter ChaCha archived. Users who opted out stay excluded.

## Validation
Run Stage 0 regression checks:

```bash
source .venv/bin/activate
python -m pytest -q \
  tldw_Server_API/tests/Persona/test_persona_memory_cutover.py \
  tldw_Server_API/tests/Persona/test_persona_memory_integration.py \
  tldw_Server_API/tests/Persona/test_persona_ws.py \
  tldw_Server_API/tests/Persona/test_ws_metrics_persona.py \
  tldw_Server_API/tests/Persona/test_persona_policy_evaluator.py \
  tldw_Server_API/tests/Persona/test_persona_profiles_api.py \
  tldw_Server_API/tests/Persona/test_persona_sessions.py -q
```

## Rollback
Immediate rollback:
1. Set read/write to legacy:
   - `PERSONA_MEMORY_READ_MODE=legacy_only`
   - `PERSONA_MEMORY_WRITE_MODE=legacy_only`
2. Restart API workers.
3. Re-run the Stage 0 regression checks above.

Lossless rollback guarantee:
- Guaranteed while rollout uses `dual_write`.
- If you run `chacha_only` writes for a period, reverting to legacy-only can exclude those writes unless reverse backfill is performed.
