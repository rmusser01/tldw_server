# Generated worlds and optional 3D tabletop

## TASK-16928.23 · Building a region

A GM can start with a seed, a landscape, a region count and a level of danger. A local, deterministic generator places a settlement in each geographic band and cuts a passable path from the northwest through each site. Climate weights the terrain. The encounter reflects the danger setting. The GM edits regional names, settlements, factions and encounters before adopting anything. Changing inputs invalidates the preview. The seed never leaves the browser.

The atlas name will be visible to players. All settlement labels, factions and hooks become private waypoints. The ordinary waypoint editor controls subsequent disclosure. An owner-only event batch creates the atlas and its marks under a single cursor check. Existing worlds, read-only sessions and participant projections have no adoption control. A different session or cursor discards the preview. Reuse the normal retry flow, movement costs, discovery and continuation.

## TASK-16928.24 · Inspecting an encounter

The existing accessible grid starts in 2D. A local switch enables an angled 3D view with raised terrain and tokens on supported small boards. Keep the same grid, key handling, coordinates, selection and server commands in both modes. Use the projected tokens supplied to the viewer and never load a second board. Restrict the effect to boards of at most 12 by 12, keep angle controls bounded and provide a direct return to the flat grid. No animation or external renderer is required.

## ADR assessment

Reviewed the [ADR index](../ADR/README.md). [ADR-345](../ADR/345-rpg-session-continuation.md) and [ADR-347](../ADR/347-rpg-explicit-party-projection.md) govern continuation and explicit disclosure. Both features use existing events and projections. No new persistence, visibility or rendering authority is introduced, so no new ADR is needed.
