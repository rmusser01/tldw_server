# VN pack cast and sprite coverage

Proposal for TASK-15677.2, [#2022](https://github.com/rmusser01/tldw_server/issues/2022)
and [#2024](https://github.com/rmusser01/tldw_server/issues/2024).
The [current API](../API-related/VN_ASSET_PACKS_API.md) still serves single-character packs.
This proposal defines the prerequisite for stable stage positions in TASK-16186.2.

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
- **Manifest.** A proposed `vn_asset_manifest.v2` declares the primary key,
  member keys and per-sprite member and slot keys. Publish only approved assets.
  Validate membership, slot and item references together before serving. Old
  clients must reject an unsupported major version. Never flatten two members
  into a v1 pack. Single-member v1 exports keep their original schema.
- **Playback.** Store the pack, member key, position and selected item in the
  existing scene snapshot and event log. Replay and restore by member key,
  checking current access before displaying an item. An expression change
  affects only that position. Preserve the order of authored cues from
  [#5542](https://github.com/rmusser01/tldw_server/pull/5542).
- **Import.** Require an explicit destination-owned character mapping for each
  member. For example, map lead 42 to 501 and guest 73 to 502. Preserve the
  keys, remap pack, slot, item, file and depth references, and validate the
  resulting graph before publication. Reject missing, duplicated or foreign
  bindings before writes. Never trust numeric source IDs or activate imported
  job receipts. Roll back staged mappings on failure.
- **Backup.** Restore old backups through the v1 adapter without rewriting
  stored receipts. A v2 backup must include membership, requirements and slot
  bindings in the same consistent snapshot as the pack. Reject unsupported
  versions before writes. Verify round trips with reordered members, withdrawn
  files and interrupted restores before enabling v2 writes.

## Implementation sequence and checks

1. Test v1 parity and the two-actor selection example against the existing
   selector. Confirm broad emotion matching reproduces the wrong choice.
2. Before schema adoption, test duplicate and inaccessible mappings, missing
   required slots, optional poses, stale retries and cross-owner import rollback.
3. After the manifest is available, verify position stability across branch
   restore, interrupted loads and reduced motion on desktop and phone.

ADR required: no for this design proposal. [ADR-020](../ADR/020-db-management-per-user-paths-and-content-backend.md)
governs per-user storage and [ADR-094](../ADR/094-jobs-resource-admission-and-domain-publication.md)
governs Jobs and publication. Reassess the durable schema and compatibility
rules before adopting v2. This document does not change a stored or wire format.
