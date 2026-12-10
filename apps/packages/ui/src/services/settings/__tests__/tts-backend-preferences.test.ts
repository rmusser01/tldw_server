// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { Storage as PlasmoStorage } from "@plasmohq/storage"
import { resolveRecipePersistenceOwnerView } from "@/services/recipe-persistence-uncertainty"
import { getTTSSettings, getTldwTTSBackend, getTldwTTSModel, getTldwTTSVoice, setTTSSettings } from "@/services/tts"
import { createLocalRegistryBucket } from "../local-bucket"
import {
  captureTtsPreferenceScope,
  loadTtsBackendPreferences,
  normalizeTtsBackendPreferences,
  rememberTtsBackendSelection,
  removeCurrentTtsBackendPreferences,
  readSavedTtsSelection,
  restoreTtsBackendSelection,
  saveTtsBackendPreferences,
  type TtsBackendSelection
} from "../tts-backend-preferences"

vi.mock("@plasmohq/storage", () => import("../../../../../../tldw-frontend/extension/shims/plasmo-storage"))
vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: vi.fn()
}))

const prefix = "tts-backend-preferences:"
const ownerA = { ownerId: "recipe-owner:sha256:" + "a".repeat(64), authorizationRevision: "authority-a" }
const ownerB = { ownerId: "recipe-owner:sha256:" + "b".repeat(64), authorizationRevision: "authority-b" }
const saved: TtsBackendSelection = {
  backend: "openrouter", model: "Vendor/Exact", voice: "Guide",
  voiceMode: "catalog", format: "mp3", allowFallback: false
}
const defaults: TtsBackendSelection = { ...saved, model: "Vendor/Default", voice: "Narrator", allowFallback: true }
const legacy: TtsBackendSelection = { ...saved, backend: "legacy", model: "Local/Model", voice: "LocalVoice" }
const capability = {
  models: ["Vendor/Default", "Vendor/Exact"],
  default_model: "Vendor/Default",
  model_capabilities: {
    "Vendor/Default": { voices: ["Narrator"], default_voice: "Narrator", formats: ["mp3"], allows_manual_voice: false },
    "Vendor/Exact": { voices: ["Guide"], formats: ["mp3"], allows_manual_voice: true }
  },
  discovery: { status: "fresh" as const },
  fallback: { available: true }
}

const changeAuthority = () => window.dispatchEvent(new Event("tldw:auth-principal-changed"))
const disableWebLocks = () => vi.stubGlobal("navigator", Object.create(window.navigator, {
  locks: { configurable: true, value: undefined }
}))
const deferred = () => {
  let release!: () => void
  const promise = new Promise<void>((resolve) => { release = resolve })
  return { promise, release }
}

describe("TTS preference restoration", () => {
  it("restores the exact authorized choice and a disabled fallback", () => {
    expect(restoreTtsBackendSelection(saved, defaults, capability)).toEqual(saved)
  })

  it("replaces model-dependent choices only after a definitive catalog removal", () => {
    const missing = { ...capability, models: ["Vendor/Default"] }
    const original = { ...saved, voice: "CustomCase", voiceMode: "manual" as const, format: "wav" }
    expect(restoreTtsBackendSelection(original, defaults, { ...missing, discovery: { status: "unavailable" } })).toEqual(original)
    expect(restoreTtsBackendSelection(original, defaults, missing)).toEqual({ ...defaults, allowFallback: false })
  })

  it("retains a case-sensitive manual voice only when allowed", () => {
    const manual = { ...saved, voice: "MiXeD/Narrator\u202fFR", voiceMode: "manual" as const, format: "wav" }
    expect(restoreTtsBackendSelection(manual, defaults, capability)).toEqual({ ...manual, format: "mp3" })
    expect(restoreTtsBackendSelection(manual, defaults, {
      ...capability, model_capabilities: {
        ...capability.model_capabilities,
        "Vendor/Exact": { voices: ["Guide"], formats: ["mp3"], allows_manual_voice: false }
      }, fallback: { available: false }
    })).toEqual(saved)
  })

  it("keeps the newest 64 distinct backends and a separate legacy selection when recently used", () => {
    let history = rememberTtsBackendSelection(null, legacy)
    for (let i = 0; i < 64; i++) {
      history = rememberTtsBackendSelection(history, { ...saved, backend: `gateway:relay-${i}` })
    }
    expect(history.entries).toHaveLength(64)
    expect(history.entries.some((entry) => entry.backend === "legacy")).toBe(false)
    history = rememberTtsBackendSelection(history, legacy)
    expect(history.entries[0]).toEqual(legacy)
    expect(history.entries.some((entry) => entry.backend === "gateway:relay-0")).toBe(false)
  })

  it("discards invalid entries without importing them or losing valid peers", () => {
    const entries = [legacy, { ...saved, backend: "gateway:UPPER" }, { ...saved, backend: "gateway:a", voice: "a".repeat(513) }]
    expect(normalizeTtsBackendPreferences({ version: 1, active: saved, entries })).toEqual({
      version: 1, active: saved, entries: [saved, legacy]
    })
    expect(normalizeTtsBackendPreferences({ version: 2, active: saved, entries })).toBeNull()
    expect(normalizeTtsBackendPreferences({ version: 1, active: saved, entries: ["🌳".repeat(66000)] })).toBeNull()
  })
})

describe("TTS preference persistence", () => {
  beforeEach(() => {
    localStorage.clear()
    changeAuthority()
    vi.mocked(resolveRecipePersistenceOwnerView).mockResolvedValue(ownerA)
    const pending = new Map<string, Promise<unknown>>()
    vi.stubGlobal("navigator", Object.create(window.navigator, { locks: { configurable: true, value: {
      request: (key: string, operation: () => unknown) => {
        const next = (pending.get(key) ?? Promise.resolve()).then(operation)
        pending.set(key, next.catch(() => undefined))
        return next
      }
    } } }))
  })
  afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals() })

  it("uses only scoped defaults for runtime getters and never writes back the global selection", async () => {
    const storage = new PlasmoStorage({ area: "local" })
    await storage.set("tldwTtsModel", "Unowned/Model")
    await storage.set("tldwTtsVoice", "UnownedVoice")
    await storage.set("tldwTtsBackend", "gateway:unowned")
    expect(await getTldwTTSModel()).toBe("KittenML/kitten-tts-nano-0.8")
    const scope = await captureTtsPreferenceScope()
    await saveTtsBackendPreferences(await loadTtsBackendPreferences(scope, "settings"), rememberTtsBackendSelection(null, saved))
    expect(await getTldwTTSBackend()).toBe("openrouter")
    expect(await getTldwTTSVoice()).toBe("Guide")
    const settings = await getTTSSettings()
    await setTTSSettings({ ...settings, tldwTtsModel: "DoNot/Publish", ttsAutoPlay: true })
    expect(await storage.get("tldwTtsModel")).toBe("Unowned/Model")
    expect(await getTldwTTSModel()).toBe("Vendor/Exact")
    expect((await getTTSSettings()).ttsAutoPlay).toBe(true)
  })

  it("keeps legacy-only runtimes on the same owner's separate model and voice", async () => {
    const scope = await captureTtsPreferenceScope()
    const current = rememberTtsBackendSelection(rememberTtsBackendSelection(null, legacy), saved)
    await saveTtsBackendPreferences(await loadTtsBackendPreferences(scope, "settings"), current)
    expect(await readSavedTtsSelection(scope, "legacy")).toEqual(legacy)
    expect(await readSavedTtsSelection(scope)).toEqual(saved)
  })

  it("reopens each surface and owner independently, without adopting global keys", async () => {
    await new PlasmoStorage({ area: "local" }).set("tldwTtsVoice", "Unowned")
    const a = await captureTtsPreferenceScope()
    const initial = await loadTtsBackendPreferences(a, "settings")
    expect(initial.record).toBeNull()
    await saveTtsBackendPreferences(initial, rememberTtsBackendSelection(null, saved))
    await saveTtsBackendPreferences(await loadTtsBackendPreferences(a, "playground"), rememberTtsBackendSelection(null, legacy))

    vi.mocked(resolveRecipePersistenceOwnerView).mockResolvedValue(ownerB)
    changeAuthority()
    const b = await captureTtsPreferenceScope()
    expect((await loadTtsBackendPreferences(b, "settings")).record).toBeNull()
    vi.mocked(resolveRecipePersistenceOwnerView).mockResolvedValue({ ...ownerA, authorizationRevision: "new-session" })
    changeAuthority()
    const again = await captureTtsPreferenceScope()
    expect((await loadTtsBackendPreferences(again, "settings")).record?.active).toEqual(saved)
    expect((await loadTtsBackendPreferences(again, "playground")).record?.active).toEqual(legacy)
    expect(JSON.stringify(Object.values(localStorage))).not.toContain("new-session")
  })

  it("rejects a competing stale Save without publishing half the preference", async () => {
    const scope = await captureTtsPreferenceScope()
    const first = await loadTtsBackendPreferences(scope, "settings")
    const second = await loadTtsBackendPreferences(scope, "settings")
    const winner = rememberTtsBackendSelection(null, saved)
    await saveTtsBackendPreferences(first, winner)
    await expect(saveTtsBackendPreferences(second, rememberTtsBackendSelection(null, legacy))).rejects.toThrow()
    expect((await loadTtsBackendPreferences(scope, "settings")).record).toEqual(winner)
  })

  it("keeps the stored record after a quota failure", async () => {
    const scope = await captureTtsPreferenceScope()
    const original = rememberTtsBackendSelection(null, saved)
    const snapshot = await saveTtsBackendPreferences(await loadTtsBackendPreferences(scope, "settings"), original)
    const set = vi.spyOn(PlasmoStorage.prototype, "set").mockRejectedValueOnce(new DOMException("Full", "QuotaExceededError"))
    await expect(saveTtsBackendPreferences(snapshot, rememberTtsBackendSelection(original, legacy))).rejects.toThrow()
    set.mockRestore()
    expect((await loadTtsBackendPreferences(scope, "settings")).record).toEqual(original)
  })

  it("retires a read and a write that were waiting when the account changed", async () => {
    const scope = await captureTtsPreferenceScope()
    const snapshot = await loadTtsBackendPreferences(scope, "settings")
    const entered = deferred(), release = deferred()
    const get = PlasmoStorage.prototype.get
    vi.spyOn(PlasmoStorage.prototype, "get").mockImplementation(async function<T>(this: PlasmoStorage, key: string) {
      if (key.startsWith(prefix)) { entered.release(); await release.promise }
      return get.call(this, key) as Promise<T | undefined>
    })
    const writer = saveTtsBackendPreferences(snapshot, rememberTtsBackendSelection(null, saved))
    const reader = loadTtsBackendPreferences(scope, "settings")
    const retired = Promise.allSettled([writer, reader])
    await entered.promise
    changeAuthority()
    release.release()
    expect((await retired).map((result) => result.status)).toEqual(["rejected", "rejected"])
    expect((await loadTtsBackendPreferences(await captureTtsPreferenceScope(), "settings")).record).toBeNull()
  })

  it("removes only the outgoing owner's two records on explicit removal", async () => {
    const bucket = createLocalRegistryBucket({ prefix })
    const key = (ownerId: string, surface: string) => JSON.stringify([ownerId, surface])
    const value = rememberTtsBackendSelection(null, saved)
    await bucket.set(key(ownerA.ownerId, "settings"), value)
    await bucket.set(key(ownerA.ownerId, "playground"), value)
    await bucket.set(key(ownerB.ownerId, "settings"), value)
    const outgoing = await captureTtsPreferenceScope()
    await removeCurrentTtsBackendPreferences(outgoing)
    expect((await loadTtsBackendPreferences(outgoing, "settings")).record).toBeNull()
    expect((await loadTtsBackendPreferences(outgoing, "playground")).record).toBeNull()
    expect((await bucket.get(key(ownerB.ownerId, "settings")))?.value).toEqual(value)
  })

  it("reports a failed surface clear and can retry for the same owner", async () => {
    const scope = await captureTtsPreferenceScope()
    for (const surface of ["settings", "playground"] as const) {
      await saveTtsBackendPreferences(
        await loadTtsBackendPreferences(scope, surface), rememberTtsBackendSelection(null, saved)
      )
    }
    vi.spyOn(PlasmoStorage.prototype, "set").mockRejectedValueOnce(new DOMException("Full", "QuotaExceededError"))

    await expect(removeCurrentTtsBackendPreferences(scope)).rejects.toThrow("Could not clear saved speech preferences.")
    await removeCurrentTtsBackendPreferences(scope)
    expect((await loadTtsBackendPreferences(scope, "settings")).record).toBeNull()
    expect((await loadTtsBackendPreferences(scope, "playground")).record).toBeNull()
  })

  it("does not let another tab's pending first Save recreate cleared preferences", async () => {
    const secondTab = createLocalRegistryBucket({ prefix })
    const key = JSON.stringify([ownerA.ownerId, "settings"])
    const expected = await secondTab.get(key, { failClosed: true })
    const outgoing = await captureTtsPreferenceScope()
    await removeCurrentTtsBackendPreferences(outgoing)
    const pendingSave = await secondTab.set(key, rememberTtsBackendSelection(null, saved), Date.now(), expected)
    expect(pendingSave).toBe(false)
    expect((await loadTtsBackendPreferences(outgoing, "settings")).record).toBeNull()
  })

  it("saves a verified owner's choices for the session without touching a durable record when Web Locks are absent", async () => {
    const scope = await captureTtsPreferenceScope()
    const original = rememberTtsBackendSelection(null, saved)
    await saveTtsBackendPreferences(await loadTtsBackendPreferences(scope, "playground"), original)

    disableWebLocks()
    const snapshot = await loadTtsBackendPreferences(scope, "playground")
    await saveTtsBackendPreferences(snapshot, rememberTtsBackendSelection(null, legacy))

    expect((await loadTtsBackendPreferences(scope, "playground")).record?.active).toEqual(legacy)
    expect(snapshot.record).toBeNull()
    expect((await createLocalRegistryBucket({ prefix }).get(JSON.stringify([ownerA.ownerId, "playground"])))?.value).toEqual(original)
  })

  it("rejects a stale same-session Save without changing the winning selection", async () => {
    disableWebLocks()
    const scope = await captureTtsPreferenceScope()
    const first = await loadTtsBackendPreferences(scope, "settings")
    const second = await loadTtsBackendPreferences(scope, "settings")
    await saveTtsBackendPreferences(first, rememberTtsBackendSelection(null, saved))

    await expect(saveTtsBackendPreferences(second, rememberTtsBackendSelection(null, legacy))).rejects.toThrow()
    expect((await loadTtsBackendPreferences(scope, "settings")).record?.active).toEqual(saved)
    expect((await createLocalRegistryBucket({ prefix }).list()).records).toEqual({})
  })

  it("honors copied session snapshots without letting two saves in one tick share a revision", async () => {
    disableWebLocks()
    vi.spyOn(Date, "now").mockReturnValue(1000)
    const scope = await captureTtsPreferenceScope()
    const value = rememberTtsBackendSelection(null, saved)
    const first = await saveTtsBackendPreferences(await loadTtsBackendPreferences(scope, "playground"), value)

    await saveTtsBackendPreferences(structuredClone(first), value)

    await expect(saveTtsBackendPreferences(first, rememberTtsBackendSelection(null, legacy))).rejects.toThrow()
    expect((await loadTtsBackendPreferences(scope, "playground")).record?.active).toEqual(saved)
  })

  it("keeps session choices separate across surfaces and verified owners", async () => {
    disableWebLocks()
    const a = await captureTtsPreferenceScope()
    await saveTtsBackendPreferences(await loadTtsBackendPreferences(a, "settings"), rememberTtsBackendSelection(null, saved))

    expect((await loadTtsBackendPreferences(a, "playground")).record).toBeNull()
    vi.mocked(resolveRecipePersistenceOwnerView).mockResolvedValue(ownerB)
    const b = await captureTtsPreferenceScope()
    expect((await loadTtsBackendPreferences(b, "settings")).record).toBeNull()
  })

  it("rejects a session Save waiting for owner verification when the connection changes", async () => {
    disableWebLocks()
    const scope = await captureTtsPreferenceScope()
    const snapshot = await loadTtsBackendPreferences(scope, "playground")
    const release = deferred()
    vi.mocked(resolveRecipePersistenceOwnerView).mockImplementationOnce(async () => {
      await release.promise
      return ownerA
    })
    const operation = saveTtsBackendPreferences(snapshot, rememberTtsBackendSelection(null, saved))
    const retired = expect(operation).rejects.toThrow("The TTS account or server changed.")

    changeAuthority()
    release.release()

    await retired
    expect((await loadTtsBackendPreferences(await captureTtsPreferenceScope(), "playground")).record).toBeNull()
  })

  it("keeps ownerless choices in memory only until an authority change", async () => {
    vi.mocked(resolveRecipePersistenceOwnerView).mockResolvedValue(null)
    const scope = await captureTtsPreferenceScope()
    await saveTtsBackendPreferences(await loadTtsBackendPreferences(scope, "settings"), rememberTtsBackendSelection(null, saved))
    expect((await loadTtsBackendPreferences(scope, "settings")).record?.active).toEqual(saved)
    expect((await createLocalRegistryBucket({ prefix }).list()).records).toEqual({})
    changeAuthority()
    expect((await loadTtsBackendPreferences(await captureTtsPreferenceScope(), "settings")).record).toBeNull()
  })
})
