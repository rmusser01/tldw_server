# ADR-158 — Native editable personal collections

Accepted December 10, 2026. The owner chose an editable collection of mixed references in both Chatbook and the server, with an explicit, non-destructive import from Chatbook’s legacy library.

Store UUID-backed personal collections in the authenticated Collections owner on SQLite and PostgreSQL. The native API and web reader edit the same records the separately selected `personal_collections_v1` exchange scans and conditionally updates. Each version preserves the ordered membership, labels, supported portable references and inert unresolved entries. Archive and restore operate on the container. Removing a member preserves its target. Account, dataset, device and store generation constrain the exchange. Record mutations and their retry receipts in one transaction.

Reading List bookmarks describe articles. Media Collections arrange ingest inputs and may dispatch jobs. Neither represents an editable mixed collection. Keep their storage, controls and permissions independent. The complete original legacy export remains available at its Chatbook owner. [Media Collections and Reading List boundaries](143-media-library-ia-server-collections-and-multimodal-boundaries.md)

The web editor assigns one creation UUID to a draft and reuses it after a lost reply. Its owner-scoped receipt permits the original response to be returned even after a later edit. Each home head carries the native revision and a digest. A device can recognize an older home revision after a restore and request review before either version is replaced. [Personal Collections API](../API-related/Personal_Collections_API.md)
