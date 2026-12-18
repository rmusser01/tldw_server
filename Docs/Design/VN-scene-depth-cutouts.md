# VN layered scenes

TASK-15677.1, TASK-15686.1 and TASK-16186.1 extend the VN asset pack and play designs for #2022. Keep the approved background usable by itself. Pin the approved background when scheduling a lazy depth image. Require an explicit parent and matching dimensions for new uploaded maps. Keep prompted maps experimental.

A reviewer can request a cutout of a sprite with a uniform border. Remove only connected background pixels and trim transparent margins. Keep the original. Use the existing quota, upload identity and review checks for a separate draft PNG. Leave complex backgrounds to a human editor.

Use uploaded or estimated near-white depth maps as masks for subtle pointer movement. Keep text and sprites stationary. When the pair changes, loading fails, motion is reduced or no fine pointer exists, show the ordinary background. No sensor access or continuous animation.

No new ADR is required. [ADR-069](../ADR/069-frontend-api-contract-package.md) governs the shared OpenAPI fingerprint for the two additional multipart fields. The work uses existing item relationships, review states and rendering boundaries without a database migration.

## Verification plan

1. Reproduce lost parent links. Exercise generation and upload with valid and mismatched parents.
2. Check transparent pixels, enclosed detail, draft status and replay of a cutout request.
3. Check motion eligibility, replacement and fallback with component tests and desktop and phone Chromium.
