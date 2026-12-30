# Telegram

Telegram is a small core helper package for deterministic Telegram chat-to-session mapping. Most Telegram webhook, linking, approval, policy, delivery, and admin behavior lives in endpoint, service, and AuthNZ repository modules; this package provides the reusable conversation key derivation used by those flows.

## Start Here

- `session_mapper.py` contains the session-key and conversation-id helpers.
- Related API surface: `app/api/v1/endpoints/telegram.py`, `app/api/v1/utils/chatops/telegram_support.py`, and `app/api/v1/endpoints/integrations_control_plane.py`.
- Related schemas: `app/api/v1/schemas/telegram_schemas.py`.
- Related tests: `tests/Telegram/`.

## Responsibilities

- Coerce Telegram chat/user identifiers into non-empty string values.
- Build deterministic Telegram session keys from bot/user/chat context.
- Derive assistant, persona, and character conversation identifiers from Telegram sessions.
- Keep session identity logic shared between webhook, command, approval, and delivery flows.

## Module Map

- `session_mapper.py` - identifier coercion plus session and conversation key builders.

## How It Connects

- `app/api/v1/endpoints/telegram.py` handles webhook and command entry points that use these session keys.
- `app/api/v1/utils/chatops/telegram_support.py` and `app/api/v1/endpoints/integrations_control_plane.py` expose support/admin operations around Telegram integrations.
- `app/core/AuthNZ/repos/telegram_runtime_repo.py` and `telegram_approvals_repo.py` store runtime and approval state.
- `app/services/telegram_delivery_service.py` handles outbound delivery.

## Expiry and replay

Each receipt, approval or pairing code write attempts to remove up to 32 expired
rows from its table across all scopes. Failed cleanup retries on the next write.
Idle tables can retain expired rows until writes resume. Expiry checks at use
still apply, including for a repeated update outside the cleanup batch. Actor
links have no expiry and are excluded from this maintenance.

## Extension Points

- For new conversation modes, add deterministic key helpers in `session_mapper.py` and extend `tests/Telegram/test_telegram_session_mapper.py`.
- For webhook or command behavior, start in `app/api/v1/endpoints/telegram.py`; this core package only owns identity mapping.
- For approval or delivery changes, inspect the AuthNZ Telegram repos and `app/services/telegram_delivery_service.py`.

## Telegram ask worker

For a linked actor, the webhook queues each accepted `/ask` under the linked
user on the Jobs `telegram` domain, `default` queue and `telegram.ask` type.
The API starts the worker when the Telegram route is enabled. Set
`TELEGRAM_ASK_JOBS_WORKER_ENABLED=false` to disable in-process handling. For
sidecar deployments run `python -m tldw_Server_API.app.services.telegram_ask_worker`
with the same Jobs and AuthNZ databases, Chat storage, provider configuration
and bot encryption settings as the API.

The worker verifies the issued identity and current link before generation
and again before delivery. It uses the default Chat provider with the linked
user's credentials and gateway moderation under `telegram.ask`. The last 20
messages in that user's mapped conversation supply context. The worker saves
one exchange and replies to the originating message in its thread. Replies
are limited to one plain text message of 4,096 characters.

Inspect the job for the delivery correlation ID and Telegram message ID.
A Telegram rejection with `ok=false` and a 429 or 5xx code retries through
Jobs with the saved answer. The normal Jobs retry limit applies. A permanent
rejection fails the job. Reclaimed jobs with a sent receipt complete without
sending again. Telegram sendMessage has no idempotency key. If a worker dies
after recording its send intent or loses the response, a retry cannot know
whether Telegram received the message. The job fails with
`telegram_delivery_unknown`. Check the original thread before resubmitting.
A process interruption before the local exchange commits can repeat inference.

## Testing

- `tests/Telegram/test_telegram_session_mapper.py`
- `tests/Telegram/test_telegram_webhook.py`
- `tests/Telegram/test_telegram_commands.py`
- `tests/Telegram/test_telegram_linking_and_policy.py`
- `tests/Telegram/test_telegram_approvals.py`
- `tests/Telegram/test_telegram_jobs_and_delivery.py`
- `tests/Telegram/test_telegram_ask_worker.py`
- `tests/Telegram/test_telegram_admin_api.py`
- `tests/Telegram/test_telegram_admin_link_inventory.py`
- `tests/Telegram/test_telegram_schemas.py`
- AuthNZ-related Telegram tests also live under `tests/AuthNZ/unit/`.

## Gotchas

- Keep session keys stable. Changing the key format can orphan existing chat sessions and approval records.
- The core package does not own Telegram runtime policy, webhook authentication, or outbound delivery; those are implemented in adjacent endpoint/service/repository modules.
