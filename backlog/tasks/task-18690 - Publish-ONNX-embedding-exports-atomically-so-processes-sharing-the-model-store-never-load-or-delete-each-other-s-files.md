---
id: TASK-18690
title: Publish ONNX embedding exports atomically so processes sharing the model store
  never load or delete each other's files
status: Done
labels:
- embeddings
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ONNXEmbedder._ensure_model_converted_and_ready exports straight into the shared model directory and only holds an in-process lock. Two processes that need the same ONNX model for the first time can load a file the other is still writing, and the cleanup after a failed export deletes model.onnx even when another process wrote it. TASK-18668 shares the model store between worker containers, which makes the race reachable across containers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A reader sees either no exported model or a complete one, external data files included
- [x] #2 A failed export leaves a model published by another process in place and uses it
- [x] #3 A failed export with no other model raises and leaves no partial or temporary files, so the next call can export
- [x] #4 The process that loses the race uses the winner's files, never a mix of both exports
- [x] #5 Models exported before this change still load without a new export
- [x] #6 Exported and temporary files stay inside the directory _safe_model_storage_subdir validated
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Bug fix inside one class; the storage layout below the validated model directory is internal.
The race is confirmed by tests that fail on the old code: a reader opened an export another process was still writing, and the cleanup after a failed export deleted the other process's finished model.
The export now goes to .onnx_export-<uuid> inside the model directory and is renamed to onnx_export/. The whole directory is renamed, not model.onnx alone, because optimum copies model.onnx before its external data files (read in the source of optimum 1.23.3).
Tokenizer and config: the tokenizer is loaded from the Hugging Face cache inside the model directory at the configured revision, never from the exported files, and that cache has its own cross-process locks. The exported config and external data are published together with their model.
Containment: only fixed names are added below the directory _safe_model_storage_subdir returns; its rules are unchanged.
An independent Opus review found six more points, all handled: the location is chosen at load time with onnx_export/ first, so a flat model deleted while the server runs is exported again and an earlier release writing flat files does not hide a published model; an onnx_export/ without model.onnx names the directory to delete; leftovers of killed exports are removed by the next successful export; onnxruntime errors, which derive from Exception directly, also fall back to a published model; the staging directory is a plain one, so it has the same access rights as its parent.
Known limits: while an earlier release shares the store and nothing is published yet, a new process can still read the flat file that release is writing. Files are not flushed to disk before the rename, so a power loss right after an export can leave a truncated model; the old code had the same limit. Models an earlier release left truncated are not detected.
Not verified: no real optimum export (not installed here), no containers and no Windows run; the tests use a stand-in for optimum and onnxruntime, with real files and a real rename.
Tests: 987 passed and 2 failed in the suites that use the embeddings engine or its model storage (11 of them new). The two failures, test_a_missing_engine_leaves_the_app_importable_and_embeddings_unavailable and test_connection_pool_http_error_log_omits_response_body, fail the same way on unmodified dev at 9716bf97c5e. Bandit reports nothing on the changed file; mypy reports the same 55 errors as before; pre-commit passes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The first export of an ONNX embedding model is staged next to its target and renamed into place as one directory, so processes sharing the model store see a complete model or none. A process that loses the race, or whose export fails, uses the published model and never deletes it. Models exported by earlier releases still load. Not run with a real optimum export, in containers or on Windows.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
