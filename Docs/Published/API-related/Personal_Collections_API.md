# Personal Collections API

Open **Home → Workspace Hub → Personal collections** to create a named collection, edit its members, or archive and restore it. The web editor uses the authenticated user's Collections database. A collection can contain Notes, Media, Chat conversations, Reading List bookmarks and unresolved labels.

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/api/v1/personal-collections` | List active and archived collections in creation order. Supply `limit` (1–100) and `offset`. Advance by the number of returned items. |
| POST | `/api/v1/personal-collections` | Create a new UUID-backed collection from a `record`. Equal names are allowed. |
| GET | `/api/v1/personal-collections/{id}` | Read the current `{id,revision,record}`. |
| PUT | `/api/v1/personal-collections/{id}` | Save `{expected_revision,record}`. A stale revision returns HTTP 409. Set `archived` to true or false to archive or restore. |

The web editor sends a fresh `creation_id` UUID for each new draft. API clients can include the same optional field beside `record`. If a connection drops during creation, repeat the original request with that UUID to receive its original revision-1 response. Reusing the UUID with different content or presenting the UUID of an independently created collection returns HTTP 409. Use GET to read subsequent edits.

A create request can contain a member whose target is unavailable.

```json
{
  "record": {
    "v": 1,
    "name": "Fieldwork",
    "description": "Interviews and field notes",
    "created_at": "2026-12-10T10:00:00Z",
    "archived": false,
    "members": [
      {
        "id": "5edc6d29-b558-4974-8db8-e8a077089426",
        "source_type": "note",
        "title": "Interview notes",
        "created_at": "2026-12-10T10:00:00Z",
        "target": null
      }
    ]
  }
}
```

Keep member UUIDs on reorder. A non-null `target` carries a matching `domain` and portable `object` ID. The supported domains are `notes.note`, `media.item`, `chat.conversation` and `reading.bookmark`. An unknown source type retains its title and a null target. Removing a member changes only the collection. Records support up to 10,000 members and 8 MiB of canonical UTF-8 JSON.

## Chatbook exchange

Every Chatbook device selects `personal_collections_v1` on an enrolled, server-trusted personal home. `GET /api/v1/sync/personal-collections/readiness` reports the database epoch and device selection. `POST /enable`, `POST /scan` and `PUT /items/{id}` under the same prefix check the dataset, device and epoch. Writes carry an expected head, mutation UUID and complete record. Independent edits require review. Repeating an accepted mutation returns the original receipt.

`POST /api/v1/sync/personal-collections/ancestry` accepts `{dataset_id,device_id,owner_epoch,id,head,ancestor}`. Use the current head from a scan and the exact ancestor head remembered by the device. The response echoes all six fields and adds `descends`. A selected device receives `true` for the current head itself or for an exact earlier head recorded in that collection’s history for this account and database epoch. An unknown ancestor returns `false`. If the scanned collection is missing or its head has moved, the server returns HTTP 409. Scan again before requesting a new proof.

Native edits and device writes save version evidence in the same transaction as the collection. A database backup restores the collection and its evidence together. Edits made on a discarded branch stay unproven even if new edits pass their revision number. For a catalog upgraded from a version without this history, the server can attest to the current record and subsequent edits.

SQLite upgrades the Collections schema when opened. For PostgreSQL, run the Collections migration as the schema owner and apply the deployment's standard table and sequence grants to the serving role before serving traffic. The new tables use forced row-level security for each account. [Storage decision](../ADR/158-editable-personal-collections.md)
