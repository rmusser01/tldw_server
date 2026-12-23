import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const boundary = vi.hoisted(() => ({
  get: vi.fn(),
  fetch: vi.fn(),
  sendMessage: vi.fn(),
  runtimeId: null as string | null
}))
vi.mock("wxt/browser", () => ({
  browser: {
    runtime: {
      get id() {
        return boundary.runtimeId
      },
      sendMessage: (...args: unknown[]) => boundary.sendMessage(...args)
    }
  }
}))
vi.mock("@/utils/safe-storage", () => ({
  safeStorageSerde: {
    serializer: JSON.stringify,
    deserializer: (value: unknown) => value
  },
  createSafeStorage: () => ({
    get: boundary.get,
    set: vi.fn(async () => {}),
    remove: vi.fn(async () => {})
  })
}))
vi.mock("@/services/tldw/runtime-auth-override", () => ({
  getRuntimeSingleUserApiKeyOverride: () => null,
  isCookieSessionConfigInvalidated: () => false
}))


import { bgRequest } from "../background-proxy"
import { requestScopeFields } from "../tldw/domains/service-prompts"
import {
  archiveAudioStudioProject,
  cancelAudioStudioJob,
  createAudioStudioExport,
  createAudioStudioGeneration,
  createAudioStudioProject,
  createAudioStudioRender,
  fetchSectionSourceWav,
  getAudioStudioProject,
  getAudioStudioSpeechProviders,
  getAudioStudioVoices,
  listAudioStudioJobs,
  publishSectionMix,
  readSectionEditor,
  reserveSectionStage,
  saveSectionEdit,
  uploadSectionStage,
  upsertAudioStudioSection,
  type SectionEditManifest
} from "../audio-studio"
const serverUrl = "https://studio.example"
const config = (user = 7) => ({ serverUrl, authMode: "multi-user" as const, authSource: "manual" as const, accessToken: `fixture.${btoa(JSON.stringify({sub: String(user)}))}.signature` })
const options = { requestScope: { config: { serverUrl, authMode: "multi-user" as const, authSource: "manual" as const }, userId: 7 }, signal: new AbortController().signal }
const target = { idempotency_key: "studio-unit-operation", target_resource_kind: "section", target_resource_id: "s", target_revision_id: "r" }
const editorPath = "/api/v1/audio-studio/projects/p/sections/s/editor"
const requestKey = "studio-section-operation"
const stageId = "a".repeat(32)
const manifest: SectionEditManifest = {
  schema_version: 1, sample_rate_hz: 48000, master_gain: 1,
  tracks: [], clips: [], crossfades: [], markers: []
}
const stage = { request_key: requestKey, byte_length: 48, sha256: "d".repeat(64) }
const save = { request_key: requestKey, expected_audio_state_version: 4, manifest }
const mix = { request_key: requestKey, edit_id: "edit", stage_id: stageId }
const sectionOperations = [
  { name: "read editor receipt", path: editorPath + "?receipt_operation=save_edit&request_key=" + requestKey,
    method: "GET", invoke: () => readSectionEditor("p", "s", options, { operation: "save_edit", requestKey }) },
  { name: "reserve source", path: editorPath + "/stages", method: "POST", body: stage,
    invoke: () => reserveSectionStage("p", "s", stage, options) },
  { name: "save edit", path: editorPath + "/edit", method: "PUT", body: save,
    invoke: () => saveSectionEdit("p", "s", save, options) },
  { name: "publish mix", path: editorPath + "/mixes", method: "POST", body: mix,
    invoke: () => publishSectionMix("p", "s", mix, options) },
  { name: "archive project", path: "/api/v1/audio-studio/projects/p", method: "DELETE", body: { base_revision_id: "r" },
    invoke: () => archiveAudioStudioProject("p", "r", options) }
]
const operations = [
  { name: "detail", invoke: () => getAudioStudioProject("p", options) },
  { name: "create", invoke: () => createAudioStudioProject({ title: "Private", workflow: "narration" }, options) },
  { name: "section", invoke: () => upsertAudioStudioSection("p", "s", { base_revision_id: "r", body_text: "Text" }, options) },
  { name: "generate", invoke: () => createAudioStudioGeneration("p", { ...target, kind: "speech", provider: "tts" }, options) },
  { name: "render", invoke: () => createAudioStudioRender("p", { ...target, render_type: "preview_mix" }, options) },
  { name: "export", invoke: () => createAudioStudioExport("p", { ...target, export_type: "single_audio" }, options) },
  { name: "jobs", invoke: () => listAudioStudioJobs("p", options) },
  { name: "cancel", invoke: () => cancelAudioStudioJob("p", "j", options) },
  { name: "speech providers", invoke: () => getAudioStudioSpeechProviders(options) },
  { name: "voices", invoke: () => getAudioStudioVoices("pocket_tts", "pocket_tts", options) },
  ...sectionOperations
]
beforeEach(() => {
  vi.clearAllMocks(); boundary.runtimeId = null
  boundary.get.mockImplementation(async (key: string) => key === "tldwConfig" ? config() : null)
  boundary.fetch.mockImplementation(async () => new Response(JSON.stringify({ jobs: [], providers: {}, voices: [] }), { status: 200, headers: { "Content-Type": "application/json" } }))
  boundary.sendMessage.mockResolvedValue({ ok: true, status: 200, data: { jobs: [], providers: {}, voices: [] } })
  vi.stubGlobal("fetch", boundary.fetch)
})
afterEach(() => vi.unstubAllGlobals())
describe("B06 actual captured Studio transport", () => {
  it.each(operations)("dispatches direct $name with captured owner", async ({ invoke, name }) => {
    await invoke()
    expect(boundary.fetch).toHaveBeenCalledTimes(name === "voices" ? 2 : 1)
    for (const [url, init] of boundary.fetch.mock.calls) {
    expect(String(url)).toMatch(/^https:\/\/studio\.example\/api\/v1\/audio/)
    expect(new Headers(init.headers).get("X-TLDW-Expected-User-ID")).toBe("7")
    expect(new Headers(init.headers).get("Authorization")).toBe(`Bearer ${config().accessToken}`)
    expect(init.signal).toBeInstanceOf(AbortSignal)
    }
  })
  it.each(operations)("retains extension scope for $name", async ({ invoke, name }) => {
    boundary.runtimeId = "extension-fixture"
    await invoke()
    expect(boundary.sendMessage).toHaveBeenCalledTimes(name === "voices" ? 2 : 1)
    for (const [message] of boundary.sendMessage.mock.calls) expect(message.payload.servicePromptConfig).toMatchObject({ serverUrl, expectedUserId: 7 })
    expect(boundary.fetch).not.toHaveBeenCalled()
  })
  it.each(operations)("refuses changed principal before $name dispatch", async ({ invoke }) => {
    boundary.get.mockImplementation(async (key: string) => key === "tldwConfig" ? config(8) : null)
    await expect(invoke()).rejects.toMatchObject({ status: 412 })
    expect(boundary.fetch).not.toHaveBeenCalled()
    expect(boundary.sendMessage).not.toHaveBeenCalled()
  })
  it("B06 refuses a principal change between owned voice and builtin catalog reads", async () => {
    boundary.fetch.mockImplementationOnce(async () => {
      boundary.get.mockImplementation(async (key: string) => key === "tldwConfig" ? config(8) : null)
      return new Response(JSON.stringify({ voices: [{ voice_id: "owned", provider: "pocket_tts", name: "Private" }] }), { status: 200, headers: { "Content-Type": "application/json" } })
    })
    await expect(getAudioStudioVoices("pocket_tts", "pocket_tts", options)).rejects.toMatchObject({ status: 412 })
    expect(boundary.fetch).toHaveBeenCalledTimes(1)
  })
  it.each([
    ["/api/v1/audio-studio/projects/p", "PUT"],
    [editorPath + "/edit", "POST"],
    [editorPath + "/stages", "PUT"],
    [editorPath + "/mixes", "DELETE"],
    [editorPath + "/stages/invalid-id/content", "PUT"],
    [editorPath + "/stages/stage/content/extra", "PUT"],
    ["/api/v1/audio-studio/projects/p/jobs/j/cancel", "GET"],
    ["/api/v1/audio-studio/projects/p/admin", "GET"],
    ["/api/v1/audio-studio/projects/p/sections/s/extra", "PUT"],
    ["/api/v1/audio-studio/projects/a%2fb", "GET"],
    ["/api/v1/audio/providers", "POST"],
    ["/api/v1/audio/voices", "POST"],
    ["/api/v1/audio/voices/owned", "GET"],
    ["/api/v1/audio/voices/catalog/extra", "GET"],
  ])("refuses unrepresented method/path %s %s", async (path, method) => {
    await expect(bgRequest({ path: path as never, method: method as never, ...requestScopeFields(options.requestScope) })).rejects.toThrow(/Service Prompt config/)
    expect(boundary.fetch).not.toHaveBeenCalled()
    expect(boundary.sendMessage).not.toHaveBeenCalled()
  })
})

describe("section editor Studio transport", () => {
  it.each(sectionOperations)("sends $name with its exact method, path and payload", async ({ invoke, path, method, body }) => {
    await invoke()
    const [url, init] = boundary.fetch.mock.calls[0]
    expect(url).toBe(serverUrl + path)
    expect(init.method).toBe(method)
    expect(init.body).toBe(body === undefined ? undefined : JSON.stringify(body))
  })

  it("exposes a save conflict and its server detail", async () => {
    boundary.fetch.mockResolvedValueOnce(new Response(JSON.stringify({ detail: "section_audio_stale_version" }), {
      status: 409,
      headers: { "Content-Type": "application/json" }
    }))
    await expect(saveSectionEdit("p", "s", save, options)).rejects.toMatchObject({
      status: 409,
      details: { detail: "section_audio_stale_version" }
    })
  })

  it("passes raw WAV bytes through the captured direct upload transport", async () => {
    const wav = new Uint8Array([82, 73, 70, 70]).buffer
    boundary.runtimeId = "extension-fixture"
    await uploadSectionStage("p", "s", stageId, wav, options)
    expect(boundary.sendMessage).not.toHaveBeenCalled()
    const [url, init] = boundary.fetch.mock.calls[0]
    expect(url).toBe(serverUrl + editorPath + "/stages/" + stageId + "/content")
    expect(init.method).toBe("PUT")
    expect(init.body).toBe(wav)
    expect(new Headers(init.headers).get("Content-Type")).toBe("audio/wav")
    expect(new Headers(init.headers).get("X-TLDW-Expected-User-ID")).toBe("7")
    expect(new Headers(init.headers).get("Authorization")).toBe(`Bearer ${config().accessToken}`)
  })

  it("downloads a private WAV as bytes through the captured direct transport", async () => {
    boundary.runtimeId = "extension-fixture"
    boundary.fetch.mockResolvedValueOnce(new Response(new Uint8Array([82, 73, 70, 70]), {
      headers: { "Content-Type": "audio/wav" }
    }))
    const wav = await fetchSectionSourceWav("p", "a", options)
    expect(new Uint8Array(wav)).toEqual(new Uint8Array([82, 73, 70, 70]))
    expect(boundary.sendMessage).not.toHaveBeenCalled()
    const [url, init] = boundary.fetch.mock.calls[0]
    expect(url).toBe(serverUrl + "/api/v1/audio-studio/projects/p/artifacts/a/media")
    expect(new Headers(init.headers).get("X-TLDW-Expected-User-ID")).toBe("7")
    expect(new Headers(init.headers).get("Authorization")).toBe(`Bearer ${config().accessToken}`)
  })

  it("rejects an oversized WAV response before consuming its body", async () => {
    const cancel = vi.fn()
    const stream = new ReadableStream({ cancel })
    boundary.fetch.mockResolvedValueOnce(new Response(stream, {
      headers: { "Content-Length": String(64 * 1024 * 1024 + 1), "Content-Type": "audio/wav" }
    }))
    await expect(fetchSectionSourceWav("p", "a", options)).rejects.toMatchObject({ code: "RESPONSE_TOO_LARGE" })
    expect(cancel).toHaveBeenCalledTimes(1)
  })

  it("rejects an oversized WAV upload before dispatch", async () => {
    const wav = new ArrayBuffer(64 * 1024 * 1024 + 1)
    await expect(uploadSectionStage("p", "s", stageId, wav, options)).rejects.toThrow(/64 MiB/)
    expect(boundary.fetch).not.toHaveBeenCalled()
    expect(boundary.sendMessage).not.toHaveBeenCalled()
  })

  it("refuses owner changes before either WAV transfer", async () => {
    boundary.get.mockImplementation(async (key: string) => key === "tldwConfig" ? config(8) : null)
    const wav = new ArrayBuffer(44)
    await expect(uploadSectionStage("p", "s", stageId, wav, options)).rejects.toMatchObject({ status: 412 })
    await expect(fetchSectionSourceWav("p", "a", options)).rejects.toMatchObject({ status: 412 })
    expect(boundary.fetch).not.toHaveBeenCalled()
    expect(boundary.sendMessage).not.toHaveBeenCalled()
  })
})
