# VN pack cast and sprite coverage

Implementation scope for TASK-15677.2 and TASK-16186.2, [#2022](https://github.com/rmusser01/tldw_server/issues/2022)
and [#2024](https://github.com/rmusser01/tldw_server/issues/2024).
The [API](../API-related/VN_ASSET_PACKS_API.md) adds an opt-in pair named
lead and guest. A nullable cast column in the per-user pack table holds the
immutable bindings. Existing rows retain v1 behavior. The matrix assigns
member keys to sprite slots and the service validates and locks the bindings.
The first version keeps the last image on a missing expression and leaves an
empty position if no image has loaded. Automatic neutral fallback, arbitrary
cast sizes and portable v2 archives remain future work.

## 1. Bind each sprite slot to one cast member

A cast member has an immutable key within the pack and an owner-local character
reference. The pack identifies one primary member. Its character must match
`primary_character_id`. Reject duplicate keys, duplicate character bindings,
missing primary members and inaccessible characters. A member with referenced
slots cannot be removed or rebound in place. Create a new member for a recast.
Never reuse a retired key in the same pack.

Each sprite slot belongs to exactly one member. Its unique pack-wide slot key
identifies one expression and pose combination, including any action variant.
Reject two slots for the same member and combination. Image variants belong
inside a slot. Treat keys as opaque and look up membership explicitly. Labels,
display names and position in an array cannot establish ownership. Backgrounds
and CGs remain shared. Depth follows its approved background by item and
dependency slot, independent of the speaker.

Keep v1 reads unchanged. Adapt the primary character to the single member
`lead` in memory. Preserve stored slot keys, labels, requirement flags, variant
order and seeded rankings. In particular, the starter matrix encodes happy as
`slot_name=primary_happy`. It need not have an emotion label. Do not infer the
meaning of a custom v1 slot from its spelling.

## 2. Check coverage before approval and resolve within the actor

For new cast packs require a neutral standing slot per member. An author can
require additional combinations with `required_for_runtime`. Optional poses do
not block publication. A required slot needs at least one approved, readable
item from that exact slot and pack with verified owner and file integrity.
Preference ranks eligible variants only. Count a slot once regardless of the
number of approved variants. Check the declared requirements against the slot
inventory first so deleting a required slot cannot make a pack ready.

Example with character 42 as lead and 73 as guest. Both have approved neutral
standing sprites. Background and CG requirements are satisfied.

| Member | Slot key | Expression and pose | Required | Approved item |
| --- | --- | --- | --- | --- |
| lead | sprite.lead.neutral | neutral standing | yes | 10 |
| lead | sprite.lead.happy | happy standing | yes | 11 |
| guest | sprite.guest.neutral | neutral standing | yes | 20 |
| guest | sprite.guest.happy | happy standing | yes | 22, preferred |
| guest | sprite.guest.wave | happy waving | no | none |

A v1 request for the primary happy sprite still resolves the stored
`sprite.42.primary_happy` slot. In the example, searching only for happy
would pick 22 even when 42 speaks. Resolve the requested member and combination
to a slot first, then pass that exact key to the existing approved-item selector.
The lead gets 11 and the guest gets 22 in either list order. Preserve the
directive index and seed used by [#5339](https://github.com/rmusser01/tldw_server/pull/5339).
An explicit slot belonging to another member fails. Require a member or
unambiguous slot for multi-member requests. Keep the separate Visual Identity
actor and persona resolution path intact.

Rejecting 22 blocks new publication with this proposed readiness response excerpt.

```json
{
  "ready": false,
  "missing_required": [
    {"member_key": "guest", "slot_key": "sprite.guest.happy", "reason": "no_approved_item"}
  ]
}
```

Return all failures sorted by member key and slot key. Distinguish a missing
slot, no approved candidate and an inaccessible file without exposing paths.
The optional wave never appears in missing requirements. During play a missing
optional pose keeps the same member's currently approved sprite, then tries
that member's neutral, then leaves the position empty. A withdrawn pinned
asset produces a warning and clears the unavailable image. Never substitute a
different actor or silently rewrite a pinned cue. Dialogue and choices continue.

## 3. Freeze and restore ownership

- **Generation.** Snapshot the member key, local character binding, slot,
  resolved character and world-book prompt, model settings and variant plan in
  the accepted recipe. Include binding and slot in request identity. Replay the
  snapshot under existing Jobs leases. Stop on revoked access. A new cast edit
  cannot redirect a retry. Keep legacy recipes on their existing reader.
- **Manifest.** The `vn_asset_manifest.v2` format declares the primary key,
  member keys and per-sprite member and slot keys. Publish only approved assets.
  Validate membership, slot and item references together before serving. Old
  clients must reject an unsupported major version. Never flatten two members
  into a v1 pack. Single-member v1 exports keep their original schema.
- **Playback.** Store the pack, member key, position and selected item in the
  existing scene snapshot and event log. Replay and restore by member key,
  checking current access before displaying an item. An expression change
  affects only that position. Preserve the order of authored cues from
  [#5542](https://github.com/rmusser01/tldw_server/pull/5542).
- **Future archive import.** Require an explicit destination-owned character mapping for each
  member. For example, map lead 42 to 501 and guest 73 to 502. Preserve the
  keys, remap pack, slot, item, file and depth references, and validate the
  resulting graph before publication. Reject missing, duplicated or foreign
  bindings before writes. Never trust numeric source IDs or activate imported
  job receipts. Roll back staged mappings on failure.
- **Future archive backup.** Restore old backups through the v1 adapter without rewriting
  stored receipts. A v2 backup must include membership, requirements and slot
  bindings in the same consistent snapshot as the pack. Reject unsupported
  versions before writes. Verify round trips with reordered members, withdrawn
  files and interrupted restores before enabling v2 writes.

## Implementation and verification

1. Preserve the legacy schema on reads and add immutable owner-local bindings
   on creation. Check neutral requirements and per-actor selection.
2. Freeze the selected character and prompt for each sprite. Verify an
   intervening character edit cannot redirect a worker request.
3. Replay one change at a time and key each actor independently. Exercise
   restored snapshots, interrupted image loads and reduced motion at desktop
   and phone widths.

ADR required: no. [ADR-020](../ADR/020-db-management-per-user-paths-and-content-backend.md)
governs per-user storage and [ADR-094](../ADR/094-jobs-resource-admission-and-domain-publication.md)
governs Jobs and publication. The opt-in manifest version uses the existing
pack database, event log and recipe lifecycle. It adds no new authority or
cross-module persistence rule. Reassess archive compatibility before v2 imports.
