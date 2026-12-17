# Solo playthrough with default browser settings

December 16, 2026 · TASK-16520.9 · [Plan](../../plans/2026-12-16-rpg-solo-continuity.md) · [Previous playthrough](../TASK-16520.4/README.md)

**Passed.** The AI GM completed a turn beyond the ordinary 10-second request deadline. A page reload restored the player action, narration, rules reference and session roll. An independent read of PostgreSQL matched the browser receipts.

## Setup

- Playwright drove a fresh Chromium 159.0.8154.6 profile through the integrated Next.js `/rpg` page against a live multi-user FastAPI server. The browser checked that both `requestTimeoutMs` and `chatRequestTimeoutMs` were unset. The harness waited up to 125 seconds for the completion response without changing the client's deadlines.
- The WebUI kept its ordinary 10-second default. TASK-16520.7 gives character completions the 120-second generation default. TASK-16520.8 reads the linked owner's most recent 50 messages on reopening a session.
- The project fixtures provisioned two disposable PostgreSQL 18.6 databases for AuthNZ and content with default pool settings and a restricted content role. The content schema was initialized before creating a non-admin player and a Fate session with Lark and the harbor scene. The initial readiness wait expired during cold startup. Setup continued once the server was listening.
- The existing llama.cpp service at `http://127.0.0.1:9931` served `RVN-Q8_0-multilingual-mtp.gguf`. No model responses, browser routes or persistence calls were mocked.

## Play and reload

1. Open **Play Solo**, select *The Forgotten Coast* and *The salt lantern*, link the resumable *Harbor Guide* chat and leave **AI GM** checked.
2. Send the following player action.

   > As Lark, I hold the salt lantern up to the fog. What clue does its light reveal? Narrate in one short sentence, no check is needed.

   The WebUI displayed the live reply.

   > The flameless glow bends the fog into a pale spiral, showing a wet footprint stepping away toward the breakwater. What do you do?

3. Roll `4dF` as a free roll. Confirm the sum and the inline exchange, reload the page, reopen the campaign and session and compare the journal and conversation.

| Observation | Result |
| --- | --- |
| Rules lookup and input | HTTP 200 and 201 respectively |
| Live provider | The API logged HTTP 200 from `POST http://127.0.0.1:9931/v1/chat/completions`. The returned provider, model and linked chat matched the setup. |
| Generation | `complete-v2` returned HTTP 200 with `saved=true` in 56.850 seconds. The browser measured 63.639 seconds from clicking **Send action** to receiving the reply. |
| Dice | HTTP 200 in 2.137 seconds. The values 0, −1, +1 and +1 summed to +1. |
| Inline conversation | The action and narration each appeared once before and after reload. The chat link, AI GM selection and journal roll survived. No GM instruction block or serialized narration appeared inline. |
| Saved chat | The linked chat API returned three messages, the greeting, one player input and one GM reply. Each matching message ID appeared once. |
| Independent PostgreSQL check | A separate process reopened the owner's content database using the application repositories. It matched the action and narration to the two receipt IDs, verified the chat was still resumable and found exactly one matching roll as event 3 after the actor and scene events. |

During cold startup, a background LLM usage rollup reported a PostgreSQL transaction timeout before sign-in. The live gameplay requests above all succeeded. This run did not verify the usage rollup.

The temporary WebUI and API stopped and the PostgreSQL fixtures closed. The existing llama.cpp service was left running.
