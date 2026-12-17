import { describe, expect, it } from "vitest"

import type { PersonaVisualPack } from "@/types/persona-visuals"
import { shellCharacterStates } from "../shellCharacterArtwork"

function pack(video = false) {
  const raster = {
    manifest_version: 1,
    renderer_type: "sprite_frames",
    states: {
      idle: { animation_id: "still" },
      speaking: { animation_id: "still" },
      "sad-smile": { animation_id: "still" },
      absent: { animation_id: "missing" },
      animated: { animation_id: "gif" },
      password: { animation_id: "still" }
    },
    fallbacks: { inferred: ["sad-smile"], absent: ["sad-smile"] },
    animations: {
      still: { asset_ids: ["png"] },
      missing: { asset_ids: ["missing"] },
      gif: { asset_ids: ["gif"] }
    }
  }
  const manifest = video ? {
    renderer_type: "video_clips",
    manifest_version: 1,
    fallback_manifest: raster,
    states: {
      "sad-smile": { animation_id: "clip" },
      inferred: { animation_id: "clip" },
      absent: { animation_id: "clip" }
    },
    animations: { clip: { asset_id: "clip", alignment: { baseline: 1 }, loop: false } }
  } : raster
  return {
    id: "pack",
    persona_id: "persona",
    user_id: "owner",
    status: "active",
    version: 7,
    revision_number: 1,
    review: { pack_id: "pack", user_id: "owner", fingerprint: "f".repeat(64), pack_version: 5 },
    renderer_type: manifest.renderer_type,
    manifest_version: 1,
    manifest,
    assets: ["png", "gif", "clip"].map((id) => ({
      id,
      pack_id: "pack",
      persona_id: "persona",
      url: `/api/v1/persona/profiles/persona/visual-packs/pack/assets/${id}/content`,
      byte_size: 84,
      checksum_sha256: "f".repeat(64),
      mime_type: id === "clip" ? "video/webm" : `image/${id}`
    }))
  } as unknown as PersonaVisualPack
}

describe("shellCharacterStates", () => {
  it("offers only exact custom artwork, excluding reserved names, missing frames and fallback chains", () => {
    expect(shellCharacterStates(pack(), false)).toEqual(["sad-smile", "animated"])
  })

  it("requires exact reviewed raster artwork even for a mapped video", () => {
    expect(shellCharacterStates(pack(true), false)).toEqual(["sad-smile", "animated"])
  })

  it.each([false, true])("offers only PNG previews in reduced motion (video %s)", (video) => {
    expect(shellCharacterStates(pack(video), true)).toEqual(["sad-smile"])
  })

  it.each([false, true])("rejects missing, invalid or oversized byte declarations (reduced motion %s)", (reduced) => {
    const current = pack()
    current.assets[0].checksum_sha256 = "invalid"
    current.assets[1].byte_size = 17 * 1024 * 1024
    expect(shellCharacterStates(current, reduced)).toEqual([])
    const incomplete = pack()
    Reflect.deleteProperty(incomplete.assets[0], "checksum_sha256")
    Reflect.deleteProperty(incomplete.assets[1], "byte_size")
    expect(shellCharacterStates(incomplete, reduced)).toEqual([])
  })

  it("rejects unreviewed, inactive, wrong-pack and external assets", () => {
    const current = pack()
    expect(shellCharacterStates({ ...current, review: null }, false)).toEqual([])
    expect(shellCharacterStates({ ...current, status: "archived" }, false)).toEqual([])
    current.assets[0].pack_id = "other"
    current.assets[1].url = "https://example.invalid/gif"
    expect(shellCharacterStates(current, false)).toEqual([])
  })
})
