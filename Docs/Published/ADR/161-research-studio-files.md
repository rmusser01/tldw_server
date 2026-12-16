# Research Studio file snapshots

Accepted December 11, 2026. Chatbook TASK-1602.16.6 and server TASK-12464.16.6.

## Decision

Extend owned Research Studio sync with a separate device selection, `research_workspace_studio_files_v2`, dependent on Studio. A text-only device must neither see nor write these revisions, including removals. Owners may enroll workspaces they share. Existing authorization continues to govern access. Only completed, saved outputs qualify.

Carry a saved audio overview, video overview, presentation or generated image as a versioned snapshot. Keep the title, rendered content and mapped source associations together with a single verified original or an exact-version deck export. A passive descriptor carries a display name, format, byte count and SHA-256. Bound files to 128 MiB and upload chunks to the authenticated owner before publishing a conditional revision. Check downloads against their revision before committing locally. Commit the visible bytes and the owner's receipt together. Retain an immutable retry while pending. Apply existing Studio conflict, review, removal and detached recovery rules.

Resolve native IDs only at the originating owner. Never dereference arbitrary remote URLs or grant access from a descriptor. Hold missing or unrepresentable outputs safely. Save local files only on user request. No automatic playback, execution, generation or specialist publication.

## Alternatives

References alone break offline access and can disclose private handles. Inline base64 in the existing document would break compatibility and inflate every scan. Replicating generation jobs or live editor state would confer unrelated authority and still fail to preserve the saved output.
