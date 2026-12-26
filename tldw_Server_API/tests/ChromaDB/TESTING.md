# Running the ChromaDB tests

From the repository root, use a virtual environment with the server test extras and ChromaDB installed.

```sh
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/ChromaDB -q -rxXs --timeout=900
```

For faster feedback, select `tldw_Server_API/tests/ChromaDB/unit`. The full selection includes persistent-client integration tests and property tests. The longer per-test timeout allows for the state machine on slower machines. If the system temporary directory is restricted, set `TMPDIR` to a writable test directory.

## Coverage of the 19 historical outcomes (TASK-16945)

| Previous outcome | What runs now |
| --- | --- |
| 4 expected failures in security validation | Check preserved names, rejected owners and the security audit callback, metadata as sent to Chroma, and malformed vectors anywhere in the request. |
| 4 expected failures in recovery | Exercise bounded retries of transient segment errors, exhaustion, permanent failures, and provider failure before collection creation. |
| 4 expected failures in resource management | Check cumulative read budgets for collections, elements and metadata bytes. Verify aligned upserts at the SDK batch limit and duplicate detection across batches. |
| 3 expected failures in audit logging | Check operation counts and ensure the manager's failure messages omit query text, IDs and backend payloads. |
| 2 unexpected passes | Replace the empty invalid-name test with checks before creation and reset. Keep the working collection-list proxy assertion. |
| 2 skips | Exercise actual storage-session contention and release, plus ordered provider batches and one usage callback per request. |

The read budgets apply to existing-store inspection. They do not impose per-user write quotas or a process memory ceiling. The manager preserves metadata rather than truncating it to an arbitrary length. Invalid owners use the security audit adapter. Ordinary operation logs do not establish a durable per-operation audit trail.

The manager validates all vectors and IDs before the first upsert. Each batch is a separate write. If the backend fails on a later batch, earlier batches may remain. Retry with the same stable IDs and content.

## Optional coverage

The default embedding fixture uses deterministic vectors within a run. To attempt an external model, pass `--run-model-tests` or set `RUN_MODEL_TESTS=1`. This may download a model. The fixture can fall back to deterministic vectors, so a passing run alone does not verify a live provider. The provider batching unit test uses a mock.

Use `-rxXs` to inspect any conditional outcomes, including the persistence reopen check on platforms where client initialization fails.
