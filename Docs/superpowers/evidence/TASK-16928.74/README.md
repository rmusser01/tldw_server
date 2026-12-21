# TASK-16928.74 · Generated worlds and tabletop

On 21 December 2026, two local multi-user accounts continued the [voice and campaign playthrough](../TASK-16928.66/README.md) in Chromium 159. The API used PostgreSQL for auth and campaign state with the default content pool of 20 and overflow limit of 40. The clients used their normal deadlines. Neither new tool needs a model call.

## Reproduction and outcomes

1. As GM, open **Generate a world** on an empty regional atlas. Choose four highland regions and high danger. Preview, rename the atlas to Lantern Reach, edit the first settlement, faction and encounter. The preview left the session at event 25.
2. Adopt the world once. One request saved the atlas and four private marks at event 30. All edits survived a reload. The player saw one discovered cell, the atlas name and zero marks. Generating another world was unavailable. The automated reachability test separately checked 100 seeds and sizes from two to five regions.
3. Create a 6 × 5 encounter with walls, water, mountains, Nera at A1 and a hidden Warden at E3. Toggle 3D and adjust the viewing angle to 40 degrees. Chromium rendered a 3D transform. The GM returned to 2D while the assigned player joined in a second browser context, enabled 3D and moved with the arrow keys and Enter. The server accepted A1 to B1, back to A1, then B1 on the final run. Both projections agreed. Only the owner saw the hidden token.
4. In early runs switching away from the solo screen during loading canceled the abandoned campaign or adapter read. Waiting for those reads revealed that the temporary player lacked rules-list access. Giving just that fixture rules-read access let the solo screen finish loading. The last run had no canceled or failed tracked requests. No application permission or timeout was changed.
5. A fresh repository read of snapshot 24 at event 34 confirmed the four private stops and both tokens, including the hero at B1. The temporary servers and PostgreSQL fixtures shut down after verification.

## Review

TASK-16928.75 covers the integrated retry test. A lookup for the digit 3 matched a new region-count option and the roll result. Scoping to the dice form confirms the visible total and expression while preserving the original retry-body and idempotency assertions.

Scoped TypeScript, ESLint, Prettier and diff checks passed. Bandit found no issues in the adjacent Python atlas and tabletop rules. This branch changes no Python code. See the [design and ADR assessment](../../../Design/RPG_World_and_Tabletop.md).

The final RPG UI run passed all 364 tests across 31 files, including all 37 workspace cases.
