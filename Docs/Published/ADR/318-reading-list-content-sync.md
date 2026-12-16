# ADR-318 — Enrolled Reading List content

Renumbered from ADR-157 on 2026-12-12 because dev already uses ADR-157 for Audio Studio.

Accepted December 10, 2026 for TASK-16375 and companion Chatbook TASK-45613.

Keep the authenticated native Collections owner and its existing bookmark mappings. Require a separate selection for richer Reading List content on that device, dataset and store epoch. Give each child or saved search a portable UUID and its own revision. Write native data and its mutation receipt together. An independent edit or unrecognized representation requires review. A dangling reference keeps its portable target until the owning product can resolve it.

Only explicitly kept archive bytes qualify for transfer. Verify size and digest and honor the owner's quota. A receiver must be able to open the verified copy through its normal reader. Ordinary removals keep other replicas' records and bytes. Cross-device permanent erasure would require a separately confirmed durable decision. [Native Reading List API](../API-related/Reading_List_API.md) · [Personal home enrollment](312-converge-native-notes-chat-sync-histories.md)
