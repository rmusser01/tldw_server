# ADR-155. Original attachments on personal Chat messages

**Status** Accepted
**Task** TASK-15942.3

A saved personal message owns its ordered attachments. The native store retains original file bytes and uses the existing ordered image rows for renderable images. Download requires access to the live conversation and message. File names are optional for legacy images.

On a newly reserved personal home, the server records file approval for the specific installation and dataset. A device can use binary Chat on another dataset and still select text-only Chat here. The explicit file choice upgrades that home’s selection. [Personal home enrollment](152-converge-native-notes-chat-sync-histories.md)

Plain messages keep adapter version 1. A binary append uses schema and adapter version 2 with ordered attachment descriptors and a SHA-256 digest over each original. Each attachment ID binds the dataset, message, position and digest. A completed M2 upload binds the dataset owner, product domain, message ID, logical attachment ID, declared type, length and digest. Equal physical bytes may have different logical names and media types. The receiving product verifies every original before it commits a message or reports progress. The scanner only publishes binary appends for devices that negotiate this version. See ADR-154 for first link and ADR-049 for history ownership.
