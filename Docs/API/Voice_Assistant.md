# /api/v1/voice (Voice Assistant API)

Purpose: real-time and REST-driven voice commands using a shared core pipeline:

- STT (optional) → intent parse → action execute → TTS (optional)
- Actions can route to MCP tools, workflows, custom handlers, or LLM chat

Core implementation:

- REST + WebSocket endpoints: `tldw_Server_API/app/api/v1/endpoints/voice_assistant.py`
- Core module: `tldw_Server_API/app/core/VoiceAssistant/`

## Endpoints (REST)

### POST `/api/v1/voice/command`

Process a text command as if it were spoken (bypasses STT).

Request body (`VoiceCommandRequest`):

- `text` (required): transcribed text to process
- `session_id` (optional): reuse an existing voice session
- `include_tts` (default `true`): include base64 TTS in the response
- `tts_provider`, `tts_voice`, `tts_format` (optional overrides)

Response (`VoiceCommandResponse`):

- `session_id`: resolved session identifier
- `intent`: parsed intent (action type + metadata)
- `action_result`: action result (success, response text, error)
- `output_audio` / `output_audio_format`: base64 TTS (when enabled)
- `processing_time_ms`: end-to-end processing time

### Voice Commands CRUD

Voice commands can be system-level (YAML defaults, `user_id=0`) or user-level
(DB-backed).

- GET `/api/v1/voice/commands`
  - Query:
    - `include_system` (default `true`)
    - `include_disabled` (default `false`)
- POST `/api/v1/voice/commands`
  - Creates a user command
- GET `/api/v1/voice/commands/{command_id}`
  - Fetch a specific command (user or system)
- PUT `/api/v1/voice/commands/{command_id}`
  - Update a user command (system commands are forbidden)
- POST `/api/v1/voice/commands/{command_id}/toggle`
  - Enable/disable a user command
- DELETE `/api/v1/voice/commands/{command_id}`
  - Soft-delete a user command

Command definition notes:

- `phrases` are matched as prefixes.
- Conflicts are resolved by match score, then `priority`.
- See `tldw_Server_API/Config_Files/voice_commands.yaml` for system defaults.

### Persona connections

A custom command with a `connection_id` uses the active connection owned by the current user and selected persona. The connection remains usable even when it falls outside the first 200 results of `GET /api/v1/persona/profiles/{persona_id}/connections`.

An unknown, archived, deleted or out-of-scope connection stops the action before any outbound request. The same rule applies when the ID belongs to another kind of persona memory. Updating, deleting or testing such an ID under `/api/v1/persona/profiles/{persona_id}/connections/{connection_id}` returns HTTP 404.

### Sessions + Analytics

A REST command or WebSocket configuration can resume a stored session by ID on
any worker sharing the user's ChaCha database. The server restores the last
20 turns, pending confirmation, metadata and last result. A missing, deleted,
foreign or inactive session (over 30 minutes) starts a fresh session with a
new server-generated ID. Use the returned ID for subsequent turns.

Only one command may act on a stored session at a time. A competing turn
returns `success: false` without executing. Wait for the first result before
continuing. Cancelling an unfinished turn releases its claim and consumes any
confirmation it claimed. Check whether an external action already ran before
trying it again. A result already saved stays in the history. If the worker
dies mid-turn, start a new session. The interrupted session remains busy
until its inactivity timeout.

- GET `/api/v1/voice/sessions`
  - Query:
    - `active_only` (default `true`): uses the session timeout window
    - `limit` (default `100`, max `1000`)
- GET `/api/v1/voice/sessions/{session_id}`
  - Session detail snapshot
- DELETE `/api/v1/voice/sessions/{session_id}`
  - End a session (204 on success)

Analytics:

- GET `/api/v1/voice/analytics`
  - Query:
    - `days` (default `7`, range `1..365`)
  - Returns aggregate metrics, top commands, and daily usage
- GET `/api/v1/voice/commands/{command_id}/usage`
  - Query:
    - `days` (default `30`, range `1..365`)
  - Returns per-command usage stats

### Workflows (Voice Bridge)

- GET `/api/v1/voice/workflows/templates`
  - Lists voice-oriented workflow templates
- GET `/api/v1/voice/workflows/{run_id}/status`
  - Workflow run status for the current user
- POST `/api/v1/voice/workflows/{run_id}/cancel`
  - Best-effort cancellation

## WebSocket: `/api/v1/voice/assistant`

Purpose: low-latency voice turns with streamed STT input and streamed TTS output.

High-level protocol:

1. Client sends `auth`
2. Server sends `auth_ok` (or closes). Its `session_id` is reserved for a new
   session. If storage initialization fails, `auth_ok` includes `"session_persisted": false`.
3. Client sends `config` with an optional `session_id` to resume. Use the resolved
   ID in `config_ack`. If saving a new session fails, `config_ack` includes
   `"session_persisted": false` and the socket remains usable in memory.
   Clients skipping configuration start the reserved session on the first command.
4. Client streams `audio` and/or sends `text`
5. Client sends `commit` to finalize an utterance
6. Server sends `transcription` → `intent` → `action_*` → `tts_*`

### Client → Server Messages

First message must be `auth`. It is the only frame the server reads before it knows the caller, and its token is
verified like `Authorization: Bearer` on HTTP (revocation, API-key `read` scope, single-user key and IP allowlist):

- any other first message: `auth_error` "Expected AUTH message", then close `4400`;
- a missing, refused or revoked token: `auth_error` "Invalid credentials", then close `4401`;
- no `auth` message within 10 seconds: `auth_error` "Authentication timeout", then close `4401`.

A frame without a token falls back to the single-user WebUI session cookie, then to a credential on the upgrade
request, then to the deprecated `?token=` query parameter (logged as deprecated; URLs end up in access logs).
`?api_key=` is not read. A first message over 16,384 characters is refused like any other non-`auth` message, unparsed.

Auth:

```json
{"type": "auth", "token": "YOUR_API_KEY_OR_JWT"}
```

Config:

```json
{
  "type": "config",
  "stt_model": "parakeet",
  "stt_language": "en",
  "tts_provider": "kokoro",
  "tts_voice": "af_heart",
  "tts_format": "mp3",
  "sample_rate": 16000
}
```

Use the recording's sample rate in hertz, from 8,000 to 192,000 (default 16,000).
Commit or cancel the current recording before changing its rate. Send mono
little-endian float32 PCM, base64-encoded in one or more frames. The default STT
provider is `parakeet`. The waveform adapter also supports `canary`,
`qwen2audio`, configured `external` providers and Faster Whisper models such as
`whisper-small`. The server passes `stt_language` to the adapter.

```json
{"type": "audio", "data": "<base64_float32_pcm>", "sequence": 1}
```

Commit:

```json
{"type": "commit"}
```

The server combines the frames into one utterance for transcription. Its
default limit is 1,920,000 decoded bytes (30 seconds at 16 kHz). Operators can
set `VOICE_ASSISTANT_MAX_AUDIO_BYTES` to a positive byte count. If an utterance
exceeds the limit or contains an invalid base64 frame, the server returns a
recoverable error and discards that utterance. Send `commit` or `cancel` before
starting the next recording on the same connection.

Text (bypass STT):

```json
{"type": "text", "text": "search for notes about rag reranking"}
```

Other controls:

- `{"type":"cancel"}` stops the current voice turn, clears buffered audio and
  pending confirmations, then returns `state_change` with `state: "idle"`. No
  further results or speech from that turn follow. Already executed actions
  cannot be undone. Use `workflow_cancel` separately for a running workflow.
- `{"type":"workflow_subscribe","run_id":"..."}` streams progress while the
  socket continues to accept voice input and workflow controls.
- `{"type":"workflow_cancel","run_id":"..."}` requests cancellation. On success,
  the matching subscription ends with one `workflow_complete` frame. A failed
  request reports a recoverable error and leaves the subscription active.

Each connection supports one voice turn and one workflow subscription at a
time. Wait for idle before sending more audio or text. Overlapping turns and
subscriptions return a recoverable error. A single `config` received during a
turn takes effect after the turn ends. Disconnecting stops the local turn and
subscription. The workflow itself can continue running.

### Server → Client Messages (Typical Turn)

State changes:

```json
{"type": "state_change", "state": "listening"}
{"type": "state_change", "state": "processing"}
```

Transcription:

```json
{"type": "transcription", "text": "search for rag benchmarks", "is_final": true}
```

Intent + action:

```json
{"type": "intent", "action_type": "mcp_tool", "command_name": "Search Media"}
{"type": "action_start", "action_type": "mcp_tool"}
{"type": "action_result", "success": true, "response_text": "I found 3 results."}
```

TTS streaming:

```json
{"type": "tts_chunk", "sequence": 1, "format": "mp3", "data": "<base64_audio>"}
{"type": "tts_end", "total_chunks": 4, "total_bytes": 58231}
```

On completion, the server returns to idle:

```json
{"type": "state_change", "state": "idle"}
```

## Configuration + Route Gating Notes

Voice routes are mounted under the `voice-assistant` and `voice-assistant-ws`
route keys in `tldw_Server_API/app/main.py`.

Important for tests:

- When `MINIMAL_TEST_APP=1`, voice routes are not mounted.
- For voice endpoint tests, set:
  - `MINIMAL_TEST_APP=0`
  - `ULTRA_MINIMAL_APP=0`
  - and reload `tldw_Server_API.app.main` if already imported

## Data Model + Analytics Notes

Voice persistence and analytics live in the ChaChaNotes DB:

- `voice_commands`: command definitions
- `voice_sessions`: session snapshots
- `voice_command_events`: per-turn analytics events

Analytics endpoints are powered by aggregate queries in
`tldw_Server_API/app/core/VoiceAssistant/db_helpers.py`.

## Testing Pointers

Targeted test commands:

- REST endpoints:
  - `python -m pytest -q tldw_Server_API/tests/VoiceAssistant/test_rest_endpoints.py`
- Pipeline behaviors:
  - `python -m pytest -q tldw_Server_API/tests/VoiceAssistant/test_e2e_pipeline.py`
