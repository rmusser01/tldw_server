// Keep the cases in step with
// tldw_Server_API/tests/LLM_Adapters/unit/test_llm_model_type_inference.py (TASK-17906).
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({ getModels: vi.fn() }))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  isActiveCookieSessionConfig: () => false,
  tldwClient: {
    getConfig: async () => ({
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "test-key"
    }),
    initialize: async () => undefined,
    getModels: mocks.getModels
  }
}))

vi.mock("@/utils/safe-storage", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/safe-storage")>()),
  createSafeStorage: () => ({
    get: async () => null,
    set: async () => undefined
  })
}))

const typeOf = async (name: string, id = name) => {
  mocks.getModels.mockResolvedValue([{ id, name, provider: "llama" }])
  const { TldwModelsService } = await import("@/services/tldw/TldwModels")
  const [model] = await new TldwModelsService().getModels(true)
  return model?.type
}

describe("model type inference from names", () => {
  beforeEach(() => {
    mocks.getModels.mockReset()
  })

  it.each([
    "inkling-2-mini",
    "Inkling-2-Mini",
    "thinkingmachines/inkling-2-mini",
    "duckling-7b",
    "klingon-translator-7b",
    "caveon-7b",
    "sorabian-7b",
    "influx-chat",
    "reflux-13b",
    "futurecraft-8b",
    "basra-7b",
    "alan-watts-7b",
    "invoice-parser-7b",
    "claudio-7b",
    "speechless-llama2-13b",
    "embedded-systems-coder-7b",
    "horse-whisperer-7b",
    "nightwhisper",
    "scottsdale-7b",
    "invoicechat-7b",
    "gpt-4o-mini"
  ])("keeps %s as a chat model", async (name) => {
    expect(await typeOf(name)).toBe("chat")
  })

  it.each([
    ["kling-v2", "other"],
    ["klingv2.1", "other"],
    ["KlingAI-v2", "other"],
    ["kwaivgi/kling-1.6", "other"],
    ["veo-3", "other"],
    ["veo3-fast", "other"],
    ["sora-2-pro", "other"],
    ["sora_turbo", "other"],
    ["opensora-v2", "other"],
    ["cogvideox-5b", "other"],
    ["hunyuanvideo", "other"],
    ["black-forest-labs/flux.1-dev", "image"],
    ["flux1-schnell", "image"],
    ["recraftv3", "image"],
    ["recraft-v3", "image"],
    ["gpt-image-1", "image"],
    ["imagen-4.0-generate-001", "image"],
    ["dall-e-3", "image"],
    ["dalle3", "image"],
    ["gpt-4o-mini-tts", "other"],
    ["tts-1-hd", "other"],
    ["xtts-v2", "other"],
    ["chattts", "other"],
    ["melotts-english", "other"],
    ["cosyvoice-v2", "other"],
    ["SenseVoiceSmall", "other"],
    ["vibevoice-1.5b", "other"],
    ["speecht5_tts", "other"],
    ["speech-02-hd", "other"],
    ["fastspeech2", "other"],
    ["qwen3-asr-flash", "other"],
    ["fireredasr-aed", "other"],
    ["gpt-4o-audio-preview", "other"],
    ["qwen2audio-7b", "other"],
    ["openaudio-s1", "other"],
    ["musicgen-audiogen-medium", "other"],
    ["whisper-1", "other"],
    ["whisperx-large", "other"],
    ["neuphonic/neutts-air-q4-gguf", "other"],
    ["kittentts", "other"],
    ["omnivoice", "other"],
    ["pockettts-onnx", "other"],
    ["echotts", "other"],
    ["fireredtts2", "other"],
    ["megatts3", "other"],
    ["moss-ttsd", "other"],
    ["emotivoice", "other"],
    ["nemotron-voicechat", "other"],
    ["speechgpt-7b", "other"],
    ["faster-whisper-large-v3", "other"],
    ["fasterwhisper", "other"],
    ["distilwhisper-small", "other"],
    ["whisperkit-coreml", "other"],
    ["whispercpp", "other"],
    ["whisperspeech", "other"],
    ["nyrahealth/faster_CrisperWhisper", "other"],
    ["vinai/PhoWhisper-large", "other"],
    ["gpt-4o-transcribe", "other"],
    ["bge-reranker-v2-m3", "other"],
    ["omni-moderation-latest", "other"],
    ["llama-3.1-nemotron-safety-guard-8b", "other"],
    ["text-embedding-3-small", "embedding"],
    ["embeddinggemma-300m", "embedding"],
    ["nomic-embed-text", "embedding"]
  ])("types %s as %s", async (name, expected) => {
    expect(await typeOf(name)).toBe(expected)
  })

  it("reads the id when the display name has no hint", async () => {
    expect(await typeOf("Studio Pro", "kwaivgi/kling-1.6")).toBe("other")
    expect(await typeOf("Studio Pro", "local/inkling-2-mini")).toBe("chat")
  })
})
