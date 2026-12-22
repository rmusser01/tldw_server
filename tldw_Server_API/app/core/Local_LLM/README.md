# Local_LLM

Local_LLM manages local inference backends such as llama.cpp, llamafile, Ollama,
and Hugging Face runtimes. It wraps process lifecycle, model inventory,
configuration, profiles, acquisition jobs, and OpenAI-like inference routing for
offline or self-hosted model deployments.

## Start Here

- Unified manager and handlers: `LLM_Inference_Manager.py`,
  `LLM_Base_Handler.py`, `LlamaCpp_Handler.py`, `Llamafile_Handler.py`,
  `Ollama_Handler.py`, and `Huggingface_Handler.py`.
- llama.cpp control plane: `llamacpp_*` modules.
- API endpoint and schemas: `app/api/v1/endpoints/llamacpp.py`,
  `app/api/v1/schemas/llamacpp_schemas.py`, and
  `app/api/v1/schemas/llamacpp_admin_schemas.py`, which re-exports the models defined in this package's
  `llamacpp_admin_schemas.py`.
- Tests: `tests/LLM_Local/`.

## Responsibilities

- Route local inference requests to the selected backend handler.
- Start, stop, and inspect managed llama.cpp/llamafile processes.
- Track llama.cpp profiles, hardware capabilities, inventory, runtime state, and
  configuration locks.
- Acquire local model assets through Jobs-backed acquisition services.
- Normalize local backend failures into typed inference exceptions.

## Module Map

- `LLM_Inference_Manager.py` owns handler registration and request delegation.
- `LLM_Inference_Schemas.py` and `LLM_Inference_Exceptions.py` define shared
  request/result/error shapes.
- `handler_utils.py` and `http_utils.py` hold backend utility code.
- `llamacpp_config_service.py`, `llamacpp_profile_store.py`,
  `llamacpp_inventory_service.py`, `llamacpp_process_runner.py`, and
  `llamacpp_supervisor_service.py` implement the llama.cpp control plane.
- `llamacpp_acquisition_service.py` and `llamacpp_acquisition_jobs.py` enqueue
  and process model acquisition work.

## How It Connects

- The `/llamacpp` endpoint exposes management, profile, inventory, acquisition,
  and inference routes. While a managed profile is starting, instance status exposes
  `health.ready=false` and includes the PID once the child is available. Selecting
  it for chat or requesting inference
  through the managed default returns HTTP 409 until the readiness probe succeeds.
- The llama.cpp and llamafile launchers drain child output during readiness. An
  interrupted launch waits for child termination and releases readers and open
  logs. If termination fails, explicit stop can retry using the retained handle.
- Jobs tracks acquisition and long-running local model operations.
- LLM provider registries can route local model calls through configured local
  OpenAI-compatible endpoints.

## Extension Points

- Add a new backend by implementing a handler with the base-handler contract and
  registering it in the inference manager.
- Add llama.cpp admin settings through runtime models, config service validation,
  endpoint schemas, and tests together.
- Keep process execution in `llamacpp_process_runner.py` or the supervisor so
  lifecycle cleanup remains centralized.

## Testing

- Management and lifecycle APIs: `tests/LLM_Local/test_llamacpp_management_api.py`,
  `tests/LLM_Local/test_llamacpp_lifecycle_api_contract.py`, and
  `tests/LLM_Local/test_llamacpp_runtime_api.py`.
- Config/profile/inventory: `tests/LLM_Local/test_llamacpp_admin_config_api.py`,
  `tests/LLM_Local/test_llamacpp_profile_store.py`, and
  `tests/LLM_Local/test_llamacpp_inventory_api.py`.
- Acquisition: `tests/LLM_Local/test_llamacpp_acquisition_service.py`,
  `tests/LLM_Local/test_llamacpp_acquisition_api.py`, and
  `tests/LLM_Local/test_llamacpp_acquisition_jobs_worker.py`.

## Local Hugging Face models

`download_model("huggingface", "organization/model")` returns the installed directory. The default directory includes a digest of the full repository identifier. The model list exposes that identifier for inference. Explicit allowed destinations and complete older model directories remain available by path. A qualified Hub name resolves only to its own validated source. Use an absolute or explicitly relative path such as `./group/model` for a nested unmanaged directory.

A download uses a private sibling directory and publishes the complete tokenizer, configuration and weights together. An existing empty destination is accepted when its parent is an allowed staging location. A complete managed installation for the same source is reused. An occupied unmanaged directory, a partial managed installation or a different recorded source produces a download error. Choose a fresh destination to install alongside those files. When a bare managed source shares a name with an older local folder, the list displays the local folder by its absolute path. Native file locks serialize publishers for one destination. A waiter that reaches the lock timeout may retry.

Within a handler, simultaneous requests for the same installation and effective quantization share one tokenizer and model load. A cancelled caller leaves the load running for other callers. Failed loads can be retried. Calling `unload_model` by name or allowed path evicts all quantizations for that directory. An earlier load can still finish for its waiting callers, but cannot put the unloaded model back into the cache.

The durable format and legacy adoption policy are recorded in [ADR-122](../../../../Docs/ADR/122-local-hugging-face-model-publication.md).

## Llamafile downloads

A refresh keeps the installed executable or model readable until its replacement
is ready. The handler stages each transfer on the destination filesystem, checks
the configured SHA-256 digest, and applies executable permissions before replacing
the file. Overlapping successful refreshes publish in completion order. Cancellation
waits for the current transfer or file preparation to finish before removing that
attempt's temporary files. ZIP releases need space for the archive and its extracted
executable alongside the current installation.

## Gotchas

- Local process management is OS- and port-sensitive. Tests should use fakes or
  temporary profiles unless they explicitly exercise real backends.
- Never trust model paths from requests without using the config/profile
  validation helpers.
