# Persona Memory ChaCha Cutover + Rollback Runbook (2026-02-22)

## Purpose
Cut over persona memory reads/writes from legacy `PersonalizationDB` to `ChaChaNotesDB` with an idempotent backfill and a reversible rollout path.

## Safety Invariants
- Personalization opt-in remains the write/read gate for persona memory behavior.
- Keep `dual_write` active during rollout and reconcile incomplete writes before switching stores.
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
- Successful writes reach both stores. Only unscoped reads can fall back to legacy. A missed persistent or session scope returns no memories, since legacy search covers the entire user. An explicit `legacy_only` rollback restores owner-wide search.

3. Final cutover
- Read: `chacha_only`
- Write: `chacha_only`
- Do this only after parity checks are stable.

## Recover an interrupted turn

In `dual_write`, a successful turn requires both stores to acknowledge the usage event and any requested summary. A failed store does not prevent the other attempt once opt-in is confirmed. Each store commits its own records together. The boolean `persist_persona_turn` reports false on incomplete delivery.

For retryable callers, retain the original arguments and a unique turn ID before the first attempt. Live voice and tool turns reuse their transcript ID. Supply the same arguments and ID on retry, including the original namespace, metadata and summary choice. Never reuse the ID for a new turn with identical text.

```python
from tldw_Server_API.app.core.Persona.memory_integration import persist_persona_turn_result

result = persist_persona_turn_result(**turn, turn_id=transcript_turn_id)
if result.partial:
    # After restoring the failed store, replay the original turn in dual_write.
    result = persist_persona_turn_result(**turn, turn_id=result.turn_id)
```

Inspect `legacy_ok` and `chacha_ok` or the structured warning `Persona memory dual write incomplete`. A skipped destination reports `None`. When the caller omits the ID, use the returned `turn_id` or the warning's `generated_turn_id`. Replay requires the original inputs and remains subject to opt-in. There is no automatic retry queue.

If only legacy committed, a backfill from the beginning also repairs the matching persona and preserves that turn's scope. Backfill and replay share deterministic row IDs. If only ChaCha committed, replay the turn before rollback. Verify the recovered content in both stores.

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
- Verify all dual writes succeeded or were reconciled before reverting. Unresolved ChaCha-only successes will be missing from legacy reads.
- If a user edits or hard-deletes a stored summary in one store while a dual-write outage is still unreconciled, `persist_persona_turn_result` replay will report a mismatch rather than overwriting the edit or resurrecting the deleted copy; reconcile those turns through checkpointed backfill or manual review.
- If you run `chacha_only` writes for a period, reverting to legacy-only can exclude those writes unless reverse backfill is performed.
