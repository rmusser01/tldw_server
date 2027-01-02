# Chat Workflows

Chat_Workflows implements template-driven multi-step chat workflows and moderated dialogue runs. It stores workflow templates and run state in a per-user database, renders or drafts questions, records answers, drives Socratic dialogue rounds through the shared chat orchestrator, and exposes the workflow lifecycle through the chat workflows API.

## Start Here

- `service.py` contains `ChatWorkflowService`, the main service for templates, draft generation, run start, current step lookup, answer recording, dialogue rounds, and cancellation.
- `dialogue_orchestrator.py` coordinates debate and moderator LLM turns for dialogue workflows.
- `question_renderer.py` renders the current step prompt and generation metadata.
- Related API surface: `tldw_Server_API/app/api/v1/endpoints/chat_workflows.py`, declared with prefix `/api/v1/chat-workflows`.
- Related dependencies: `tldw_Server_API/app/api/v1/API_Deps/chat_workflows_deps.py`.
- Related schemas: `tldw_Server_API/app/api/v1/schemas/chat_workflows.py`.
- Related tests: `tldw_Server_API/tests/Chat_Workflows/`.

## Responsibilities

- Create, list, retrieve, update, and delete workflow templates.
- Generate draft templates from user goals, an optional base question, and the desired step count.
- Start workflow runs and track active, completed, or canceled state.
- Render current workflow questions and record answers.
- Run moderated dialogue rounds with debate and moderator model selections.
- Build run transcripts and continue chat after structured workflow steps.
- Enforce idempotency for repeated workflow-start requests.

## Module Map

- `service.py`: workflow template and run service, idempotency handling, state transitions, answer recording, and transcript behavior.
- `dialogue_orchestrator.py`: debate/moderator LLM orchestration and moderator decision parsing.
- `question_renderer.py`: question rendering helper for workflow steps.
- `__init__.py`: package marker.

## How It Connects

- The endpoint uses AuthNZ permissions for chat workflow read, run, and write operations.
- `chat_workflows_deps.py` resolves the per-user chat workflows database path through `DatabasePaths` and caches database instances.
- Persistence is handled by `ChatWorkflowsDatabase` in the DB management layer.
- LLM calls route through the shared Chat module, including `chat_orchestrator.chat_api_call_async`.
- Context reference fields are preserved in schemas, templates, and runs, but current draft generation does not resolve content sources or pass `context_refs` into the service; run start stores `selected_context_refs` with an empty `resolved_context_snapshot`.
- API schemas define LLM selection, dialogue config, template steps, draft requests, run requests, answers, rounds, transcripts, and continue-chat responses.

## Architecture Notes

### Core Flow

- Template and run requests enter through `chat_workflows.py`, resolve the per-user `ChatWorkflowsDatabase` in `chat_workflows_deps.py`, then call `ChatWorkflowService`.
- `service.py` owns run lifecycle: create or reuse an idempotent run, render the current step through `question_renderer.py`, record answers, advance steps, and build transcripts.
- Dialogue workflows call `dialogue_orchestrator.py`, which runs debate and moderator turns through the shared Chat orchestrator instead of direct provider adapters.
- Dialogue rounds use `ChatWorkflowsDatabase.begin_dialogue_round` and `complete_dialogue_round` to distinguish fresh, replayed, stale, failed, and conflicting idempotent submissions.

### Retrying a request

- Only the run owner can continue a completed workflow in Chat. The conversation and its message chain use the authenticated user ID as the Chat owner. The optional browser client ID does not identify the owner.
- Continue Chat commits the conversation, transcript and message metadata together in ChaChaNotes. The workflow database then publishes the conversation ID and handoff event together. Concurrent requests and retries use the same conversation key. Reuse requires an owned global conversation whose workflow reference matches this run. A retry after an interruption between commits can finish publication without copying messages again. Previously issued workflow IDs with no chat row are materialized on first use.
- A matching dialogue submission returns HTTP 409 while another request holds the round. Retry with the same message and idempotency key. Cancellation or provider failure releases the attempt immediately. After a worker exits without cleanup, a matching retry can reclaim the round 120 seconds after the last heartbeat. The service renews every 40 seconds during model work.
- Each attempt checks its claim before calling the debate model and again before calling the moderator. Only the current attempt can commit a result. A matching keyed retry that overlaps completion replays the committed result without invoking the provider again. A provider may already have received a request when a worker dies, so recovery can repeat that external work.

### State And Data

- `DB_Management/ChatWorkflows_DB.py` owns templates, template steps, runs, answers, run events, and dialogue rounds. Idempotency keys are enforced in the database and mirrored by service-level conflict handling.
- Authored templates run in array order. The API numbers steps from zero on create and update. Transcripts use the same positions to find answers and dialogue rounds from older run snapshots.
- `selected_context_refs` are stored with runs and passed into dialogue orchestration, while `resolved_context_snapshot` remains empty unless a caller adds source resolution.
- Database instances are cached per user by dependency helpers, so tests that override paths should use the existing dependency override fixtures.

Answer and dialogue transitions return the projected run to the endpoint. After checking access, the endpoint serializes that result. The service reuses the answer list to render a new question or report the completed answer count.

The latest `question_rendered` event for the run and step supplies the displayed question and its generation metadata. Transcripts load dialogue rounds once per run in step and round order, then use the same rows for the active prompt.

### Security And Operations

- Permission boundaries live at the endpoint and dependency layer. Service code assumes it is called with a user-scoped database handle and should not open a global workflow DB.
- Moderator decisions are parsed from model output. Treat parser changes as behavior changes and cover malformed, continue, and finish cases.
- Repeated answer or dialogue requests must stay idempotent for matching keys and reject key reuse with different content.

### Questions and dialogue prompts

Stock steps use the authored question. For `llm_phrased` steps the built-in renderer returns that question with `fallback_used=true` and reason `renderer_unavailable`, even when a model was selected. If an injected renderer raises, the reason is `renderer_error`. The workflow records the exception type and omits the exception message from its warning and metadata. The `question_rendered` event stores the fallback flag and metadata. After submission, clients can read the reason in `answers[].question_generation_meta`.

Both debate and moderator calls keep fixed rules in the system message. The user message carries workflow instructions, selected context, prior rounds and the current turn. The sorted JSON context and chronological history each have a separate 1,200-character limit, including their section heading and any trailing `[truncated]` marker. Both calls share the same prefixes. These limits apply only to those two sections. They leave the stored data and current turn intact.

### Extension Checklist

- New template or run field: update `schemas/chat_workflows.py`, `ChatWorkflows_DB.py`, `service.py`, and schema/database tests.
- New dialogue policy: update `dialogue_orchestrator.py`, moderator parsing tests, and API tests that exercise dialogue rounds.
- New context resolution: update endpoint request handling, `service.py`, dependency wiring, and tests for both stored `selected_context_refs` and resolved snapshots.

## Extension Points

- Add template fields or validation in `schemas/chat_workflows.py`, then update `service.py` and schema tests.
- Add a new dialogue policy in `dialogue_orchestrator.py`.
- Change step rendering in `question_renderer.py`.
- Extend run lifecycle behavior in `service.py` before changing endpoint handlers.
- If adding context source resolution, start in the service and dependency path around `service.py`, `chat_workflows_deps.py`, and the endpoint draft/run handlers.

## Testing

- Direct tests live under `tldw_Server_API/tests/Chat_Workflows/`.
- Use `test_chat_workflows_service.py` for service behavior.
- Use `test_chat_workflows_api.py` for endpoint behavior.
- Use `test_chat_workflows_dialogue_orchestrator.py` for moderated dialogue behavior.
- Use `test_chat_workflows_schemas.py` and `test_chat_workflows_db.py` for schemas and persistence.

## Gotchas

- The endpoint file declares a prefix that already includes `/api/v1`; check router mounting before adding or moving routes.
- Moderator responses are expected to parse into the configured decision shape, including continue or finish decisions.
- Database instances are cached per user, so tests that change paths should use the existing dependency fixtures.
