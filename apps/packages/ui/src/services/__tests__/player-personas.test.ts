import { spyOnStorageSet } from "@/hooks/chat/__tests__/native-plasmo-storage-fixture"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { installSettingsLocks } from "./chat-settings-fixture"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import {
  importPlayerProfiles,
  readPlayerLibrary,
  readPlayerPortrait,
  resolvePlayerDefault,
  savePlayerLibrary,
  validatePlayerProfile,
  watchPlayerLibrary,
  type PlayerLibrary
} from "../player-personas"

const scout = { id: crypto.randomUUID(), name: "Scout", description: "Explorer" }
const guide = { id: crypto.randomUUID(), name: "Guide", description: "" }
const library = (): PlayerLibrary => ({
  profiles: [scout, guide],
  defaultId: scout.id,
  characters: { "12": guide.id, "13": scout.id }
})
const ownerKey = (userId: string) =>
  chatDraftOwnerKey({
    userId,
    config: {
      serverUrl: "https://example.test",
      authMode: "multi-user",
      expectedRefreshToken: "test-secret"
    }
  })
const alice = ownerKey("alice")
const bob = ownerKey("bob")
const current = () => true
const json = (value: unknown) =>
  new File([JSON.stringify(value)], "personas.json", { type: "application/json" })
const png =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

describe("player import", () => {
  it("joins SillyTavern persona descriptions by avatar key, ignoring connections, defaults and paths", async () => {
    const profiles = await importPlayerProfiles(
      json({
        personas: { "1.png": "Guide", "2.png": " Scout ", "3.png": "Guide" },
        persona_descriptions: {
          "2.png": { description: "{{user}} meets {{char}}", position: 1 },
          "1.png": { description: "Explorer", connections: [{ type: "character", id: "12" }] }
        },
        default_persona: "1.png"
      })
    )
    expect(profiles).toEqual([
      { id: expect.any(String), name: "Guide", description: "Explorer" },
      { id: expect.any(String), name: "Scout", description: "{{user}} meets {{char}}" },
      { id: expect.any(String), name: "Guide", description: "" }
    ])
    expect(new Set(profiles.map((profile) => profile.id)).size).toBe(3)
  })

  it("assigns a fresh identity to simple JSON and retains only player fields", async () => {
    const [profile] = await importPlayerProfiles(
      json({
        ...guide,
        apiKey: "test-secret",
        avatar: "https://example.test/image.png"
      })
    )
    expect(profile).toEqual({ ...guide, id: expect.stringMatching(/^[a-f0-9-]{36}$/) })
    expect(profile.id).not.toBe(guide.id)
  })

  it.each([
    { personas: {}, persona_descriptions: {} },
    { personas: { "1": "Guide" }, persona_descriptions: { "1": { description: 5 } } },
    { personas: { "1": "Guide", "2": null }, persona_descriptions: {} },
    { name: "Guide", description: {} },
    { name: "Guide", portrait: "https://example.test/image.png" },
    null
  ])("rejects the entire malformed import %#", async (value) => {
    await expect(importPlayerProfiles(json(value))).rejects.toThrow()
  })

  it("bounds the file and keeps invalid JSON contents out of errors", async () => {
    await expect(importPlayerProfiles(json("x".repeat(2 * 1024 * 1024)))).rejects.toThrow(/2 MiB/)
    const invalid = new File(["sensitive text"], "test.json")
    await expect(importPlayerProfiles(invalid)).rejects.toThrow(/^Invalid player JSON\.$/)
  })
})

describe("player profile validation", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("rejects a malformed profile identifier", () => {
    expect(() => validatePlayerProfile({ ...scout, id: "name" })).toThrow(/ID/)
  })

  it("counts Unicode code points, trims the display name and normalizes line endings", () => {
    const name = "🧑".repeat(128)
    const description = "🧑".repeat(1996) + "\t\n\n "
    const profile = {
      ...scout,
      name: " " + name + " ",
      description: description.replace("\n\n", "\r\n\r")
    }
    expect(validatePlayerProfile(profile)).toEqual({ ...scout, name, description })
  })

  it.each(["", "  ", "\nScout", "Scout\u200b", "x\u2028", "\ud800", "😀".repeat(129)])(
    "rejects invalid display name %#",
    (name) => {
      expect(() => validatePlayerProfile({ ...guide, name })).toThrow(/name/)
    }
  )
  it.each(["\0", "\u202e", "\ud800", "😀".repeat(2001)])(
    "rejects invalid description %#",
    (description) => {
      expect(() => validatePlayerProfile({ ...guide, description })).toThrow(/description/)
    }
  )

  it("retains a local raster portrait across upload and import", async () => {
    // jsdom does not implement browser image decoding.
    vi.stubGlobal(
      "Image",
      class {
        decode = async () => {}
      }
    )
    const bytes = Uint8Array.from(atob(png), (char) => char.charCodeAt(0))
    const file = new File([bytes], "scout.png", { type: "image/png" })
    const portrait = await readPlayerPortrait(file)
    expect(portrait).toBe("data:image/png;base64," + png)
    expect(await importPlayerProfiles(json({ name: "Scout", portrait }))).toMatchObject([
      { portrait }
    ])
  })

  it("rejects a matching image header when the browser cannot decode the content", async () => {
    vi.stubGlobal(
      "Image",
      class {
        decode = async () => {
          throw new Error("bad image")
        }
      }
    )
    const file = json({ name: "Scout", portrait: "data:image/png;base64," + png })
    await expect(importPlayerProfiles(file)).rejects.toThrow(/portrait/)
  })

  it("bounds the decoded image dimensions even for compressed files", async () => {
    vi.stubGlobal(
      "Image",
      class {
        decode = async () => {}
        naturalWidth = 4097
        naturalHeight = 1
      }
    )
    const file = json({ name: "Scout", portrait: "data:image/png;base64," + png })
    await expect(importPlayerProfiles(file)).rejects.toThrow(/4096 pixels/)
  })

  it.each([
    new File(["<svg/>"], "scout.svg", { type: "image/svg+xml" }),
    new File(["<svg/>"], "scout.png", { type: "image/png" }),
    new File([new Uint8Array(512 * 1024 + 1)], "large.png", { type: "image/png" })
  ])("rejects unsupported, disguised or oversized portraits %#", async (file) => {
    await expect(readPlayerPortrait(file)).rejects.toThrow(/portrait/)
  })
})

describe("device player library", () => {
  beforeEach(() => {
    localStorage.clear()
    installSettingsLocks()
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("resolves a character preference before the account and removes deleted references", async () => {
    await savePlayerLibrary(alice, library(), current)
    const saved = await readPlayerLibrary(alice)
    expect(resolvePlayerDefault(saved, "12")).toEqual({ profile: guide, source: "character" })
    expect(resolvePlayerDefault(saved, "14")).toEqual({ profile: scout, source: "account" })
    await savePlayerLibrary(alice, { ...saved, profiles: [scout] }, current)
    const remaining = await readPlayerLibrary(alice)
    expect(remaining.characters).toEqual({ "13": scout.id })
    expect(resolvePlayerDefault(remaining, "12")).toEqual({ profile: scout, source: "account" })
    await savePlayerLibrary(alice, { ...remaining, profiles: [] }, current)
    expect(resolvePlayerDefault(await readPlayerLibrary(alice), "13")).toBeNull()
  })

  it("separates device records and change listeners by verified owner and unsubscribes", async () => {
    const refresh = vi.fn()
    const stop = watchPlayerLibrary(alice, refresh)
    await savePlayerLibrary(bob, library(), current)
    const empty = await readPlayerLibrary(alice)
    expect(empty.profiles).toEqual([])
    expect(refresh).not.toHaveBeenCalled()
    await savePlayerLibrary(alice, { ...empty, profiles: [guide] }, current)
    expect(refresh).toHaveBeenCalledOnce()
    stop()
    await savePlayerLibrary(alice, { ...(await readPlayerLibrary(alice)), profiles: [] }, current)
    expect(refresh).toHaveBeenCalledOnce()
    expect(await readPlayerLibrary(bob)).toMatchObject(library())
    expect(JSON.stringify(localStorage)).not.toMatch(/alice|bob|test-secret/)
  })

  it("refuses a changed account while saving or a library prepared for another owner", async () => {
    const fresh = await readPlayerLibrary(alice)
    await expect(savePlayerLibrary(bob, { ...fresh, profiles: [scout] }, current)).rejects.toThrow()
    let active = true
    const pending = savePlayerLibrary(alice, library(), () => active)
    active = false
    await expect(pending).rejects.toThrow()
    expect(localStorage.length).toBe(0)
  })

  it("refuses concurrent and stale replacements even in the same millisecond", async () => {
    vi.spyOn(Date, "now").mockReturnValue(1234)
    await savePlayerLibrary(alice, library(), current)
    const first = await readPlayerLibrary(alice)
    const second = await readPlayerLibrary(alice)
    const results = await Promise.allSettled([
      savePlayerLibrary(alice, { ...first, profiles: [guide] }, current),
      savePlayerLibrary(alice, { ...second, profiles: [scout] }, current)
    ])
    expect(results.filter((result) => result.status === "fulfilled")).toHaveLength(1)
    const saved = await readPlayerLibrary(alice)
    await expect(savePlayerLibrary(alice, first, current)).rejects.toThrow()
    expect(await readPlayerLibrary(alice)).toEqual(saved)
  })

  it("reports a failed write without changing the previous profiles", async () => {
    await savePlayerLibrary(alice, library(), current)
    const saved = await readPlayerLibrary(alice)
    spyOnStorageSet().mockRejectedValueOnce(new Error("quota exceeded"))
    await expect(savePlayerLibrary(alice, { ...saved, profiles: [] }, current)).rejects.toThrow(
      /save/
    )
    expect(await readPlayerLibrary(alice)).toEqual(saved)
  })

  it("does not silently replace unreadable storage or accept unverified owners", async () => {
    await expect(readPlayerLibrary("test-secret")).rejects.toThrow()
    await savePlayerLibrary(alice, library(), current)
    const key = localStorage.key(0)!
    const damaged = JSON.stringify({
      updatedAt: 1,
      value: { profiles: [guide, guide], characters: {} }
    })
    localStorage.setItem(key, damaged)
    await expect(readPlayerLibrary(alice)).rejects.toThrow()
    await expect(savePlayerLibrary(alice, library(), current)).rejects.toThrow()
    expect(localStorage.getItem(key)).toEqual(damaged)
  })
})
