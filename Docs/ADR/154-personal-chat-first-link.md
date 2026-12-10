# ADR-154. Explicit first link for retained personal Chat history

**Status** Accepted

**Date** 2026-12-02

**Task** TASK-15942.1

An authenticated Chatbook device selects both Chat domains before it can capture retained
global Chat conversations and messages from its owner's default server-trusted personal
dataset. Bare enrollment and Notes-only devices leave Chat untouched.

Scan conversations before messages in bounded, restartable keyset pages. Capture canonical
plaintext rows under the same projection fence used for native WebUI writes. Keep the original
IDs and parent graph. A message whose conversation or parent has no applied head waits for a
later pass. The server reports retained authored sidecars and unsupported native records as
held. No first-link operation edits the product rows or exports the server's history authority.
An independently populated device attempting a first write to an unadopted native ID receives
a conflict before it can change that row.

A server scan returns counts, its next page key and the accepted Chat journal frontier.
The replica pulls and acknowledges its own selection separately. A scan is reproducible after
interruption and concurrent native writes use the ordinary journal. Whole-library conversion
would lose native fork records, unsupported media or private history state. A timestamp-only
scan cannot establish branch ancestry.

This applies the existing [history owner](049-chat-history-selection-ownership.md) and
[server-origin transaction](034-durable-server-origin-sync-mutation-batches.md) decisions.
