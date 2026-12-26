# Bring a SillyTavern scene into the WebUI

A returning player needs to know who will speak, which lore can activate and where the story will resume. A character card supplies character data. World Info supplies rules. A JSONL transcript carries conversation turns. Keep the original files unchanged. Import only after showing what the server can represent.

## Entry and scene review

Reuse the empty assistant picker, Characters workspace and role-play drawer. Keep the existing chat toolbar, shortcuts and layout files untouched. Make character import and creation reachable from the empty library. Identify the AI and player separately in the review. Distinguish character section ordering from message rendering and show where post-history text lands. Preserve existing cancel, retry, alternate greeting, branch and resume actions.

## Conversion decisions

* Recognize standalone and embedded World Info. Keep primary and secondary conditions distinct. Where the native matcher cannot reproduce a condition, show the affected rule and keep it inactive or exclude it. Display changes to priority or matching. Require the user to review losses before import.
* Keep v2 and v3 embedded books on the imported card. Distinguish retaining an embedded book from linking an active World Book. Show what is known before saving a JSON card and identify when image metadata has yet to be checked. Preserve the existing restrictions on unknown extensions.
* Let the player select a character, inspect a one-to-one JSONL transcript and import a distinct copy. Use existing history contracts with account scoping. Keep speaker roles and text, identify alternatives and unsupported records and explicitly report losses before committing. Refuse ambiguous player or group mappings. A failed request must not be presented as success. Surface a real route back to the imported conversation.

## Boundaries and evaluation

The general chat toolbar belongs to the concurrent rewrite. Shared content components may change without a new menu layout. Group campaigns, arbitrary third-party plugins, external media and device sync cannot be promised by a single-chat converter. Document each limitation and test a supported return visit. Use synthetic data only. No new dependency or external provider is required.

## Saved conversation contract

The existing chat-import request accepts an optional roleplay_setup with the selected provider, model and player name. The creation transaction saves a native character conversation and verifies the chosen branch before acknowledging the copy. Validating the bounded player name in saved behavior settings keeps the character prompt consistent on reopen and fork. Existing callers can omit the setup. No database migration is required. The owner check on character upload reuses the existing expected-user header. ADR-069 applies to the generated API fingerprint.

ADR required: no. ADR-138 governs declared import fidelity and native branching. This work uses existing persistence and assistant identity boundaries.
