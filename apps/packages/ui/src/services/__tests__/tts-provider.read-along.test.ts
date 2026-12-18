import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/services/tts', () => ({
  getOpenAITTSModel: vi.fn(async () => 'tts-1'),
  getOpenAITTSVoice: vi.fn(async () => 'alloy'),
  getVoice: vi.fn(async () => 'Browser Voice'),
  getElevenLabsApiKey: vi.fn(async () => ''),
  getElevenLabsModel: vi.fn(async () => ''),
  getElevenLabsVoiceId: vi.fn(async () => ''),
  getRemoveReasoningTagTTS: vi.fn(async () => false),
  getSpeechPlaybackSpeed: vi.fn(async () => 1),
  getTTSProvider: vi.fn(async () => 'browser'),
  getTldwTTSModel: vi.fn(async () => 'kokoro'),
  getTldwTTSBackend: vi.fn(async () => ''),
  getTldwTTSSelection: vi.fn(async () => ({
    backend: "legacy", model: "kokoro", voice: "af_heart", voiceMode: "catalog", format: "mp3", allowFallback: true
  })),
  getTldwTTSResponseFormat: vi.fn(async () => 'mp3'),
  getTldwTTSSpeed: vi.fn(async () => 1),
  getTldwTTSVoice: vi.fn(async () => 'af_heart'),
  isSSMLEnabled: vi.fn(async () => false),
  isSupportedTldwTtsResponseFormat: vi.fn(() => true),
  normalizeTldwTtsResponseFormat: vi.fn((format: string) => format)
}))

vi.mock('@/services/tts-providers', () => ({
  TTS_PROVIDER_VALUES: ['browser', 'elevenlabs', 'openai', 'tldw']
}))

vi.mock('@/utils/markdown-to-ssml', () => ({
  markdownToSSML: vi.fn((text: string) => text)
}))

vi.mock('@/libs/reasoning', () => ({
  removeReasoning: vi.fn((text: string) => text)
}))

vi.mock('@/utils/markdown-to-text', () => ({
  markdownToText: vi.fn((text: string) => text)
}))

vi.mock('@/services/elevenlabs', () => ({
  generateSpeech: vi.fn()
}))

vi.mock('@/services/openai-tts', () => ({
  generateOpenAITTS: vi.fn()
}))

vi.mock('@/utils/provider-registry', () => ({
  inferProviderFromModel: vi.fn(() => 'kokoro')
}))

vi.mock('@/services/tldw/TldwApiClient', () => ({
  tldwClient: {
    synthesizeSpeechDetailed: vi.fn(async () => ({
      buffer: new ArrayBuffer(8),
      fallbackUsed: false
    }))
  }
}))

vi.mock('@/services/tldw/audio-providers', () => ({ fetchTtsProviders: vi.fn() }))

import { tldwClient } from '@/services/tldw/TldwApiClient'
import { fetchTtsProviders } from '@/services/tldw/audio-providers'
import { generateSpeech } from '@/services/elevenlabs'
import { generateOpenAITTS } from '@/services/openai-tts'
import { markdownToText } from '@/utils/markdown-to-text'
import { applyVoiceSpeedOverrides } from '@/utils/tts-speed'
import {
  getElevenLabsApiKey,
  getElevenLabsModel,
  getElevenLabsVoiceId,
  getOpenAITTSModel,
  getOpenAITTSVoice,
  getTldwTTSSelection,
  getVoice,
  isSSMLEnabled
} from '@/services/tts'
import {
  applyBrowserSpeechSynthesisVoice,
  resolveTtsProviderContext
} from '../tts-provider'

describe('tts provider read-along synthesis', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(fetchTtsProviders).mockResolvedValue({
      supports_explicit_backend: true, voices: {}, providers: {
        openrouter: {
          models: ["Scope/Model", "Vendor/Exact"],
          model_capabilities: {
            "Scope/Model": { voices: ["Exact Voice"], allows_manual_voice: true, formats: ["wav"], supports_speed: false },
            "Vendor/Exact": { voices: ["Narrator"], formats: ["mp3"] }
          },
          fallback: { available: true }
        }
      }
    })
  })

  it('passes abort signals through tldw synthesis', async () => {
    const controller = new AbortController()
    const context = await resolveTtsProviderContext('hello', { provider: 'tldw' })

    await context.synthesize?.('hello', { signal: controller.signal })

    expect(tldwClient.synthesizeSpeechDetailed).toHaveBeenCalledWith(
      'hello',
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    )
  })

  it("uses an owner's atomic selection and fallback for implicit playback", async () => {
    vi.mocked(getTldwTTSSelection).mockResolvedValueOnce({
      backend: "openrouter", model: "Scope/Model", voice: "Exact Voice",
      voiceMode: "manual", format: "wav", allowFallback: false
    })
    const context = await resolveTtsProviderContext("hello", { provider: "tldw" })
    await context.synthesize?.("hello")
    expect(tldwClient.synthesizeSpeechDetailed).toHaveBeenCalledWith("hello", expect.objectContaining({
      backend: "openrouter", model: "Scope/Model", voice: "Exact Voice", responseFormat: "wav", allowFallback: false
    }))
    expect(vi.mocked(tldwClient.synthesizeSpeechDetailed).mock.calls.at(-1)?.[1]).not.toHaveProperty("speed")
  })

  it("uses the same owner's legacy selection on a server without explicit backend support", async () => {
    vi.mocked(getTldwTTSSelection)
      .mockResolvedValueOnce({
        backend: "openrouter", model: "Gateway/Model", voice: "GatewayVoice",
        voiceMode: "catalog", format: "mp3", allowFallback: false
      })
      .mockResolvedValueOnce({
        backend: "legacy", model: "Legacy/Model", voice: "LegacyVoice",
        voiceMode: "catalog", format: "wav", allowFallback: true
      })
    vi.mocked(fetchTtsProviders).mockResolvedValueOnce({ providers: {}, voices: {}, supports_explicit_backend: false })
    const context = await resolveTtsProviderContext("hello", { provider: "tldw" })
    await context.synthesize?.("hello")
    expect(tldwClient.synthesizeSpeechDetailed).toHaveBeenCalledWith("hello", expect.objectContaining({
      backend: undefined, model: "Legacy/Model", voice: "LegacyVoice", responseFormat: "wav", requireExplicitBackend: false
    }))
  })

  it('uses an override backend before the stored preference and preserves the exact model', async () => {
    const context = await resolveTtsProviderContext('hello', {
      provider: 'tldw',
      tldwBackend: 'gateway:company-proxy',
      tldwAllowFallback: false,
      tldwModel: 'Vendor/Case-Sensitive-TTS'
    })

    await context.synthesize?.('hello')

    expect(tldwClient.synthesizeSpeechDetailed).toHaveBeenCalledWith(
      'hello',
      expect.objectContaining({
        backend: 'gateway:company-proxy',
        allowFallback: false,
        model: 'Vendor/Case-Sensitive-TTS'
      })
    )
    expect(context.cacheSettings).toMatchObject({
      backend: 'gateway:company-proxy',
      cacheable: false
    })
  })

  it('does not reapply saved speed and language to a gateway model that rejects them', async () => {
    const context = await resolveTtsProviderContext('hello', {
      provider: 'tldw', tldwBackend: 'openrouter', tldwModel: 'Vendor/Exact',
      tldwVoice: 'ExactVoice', tldwSpeed: 1.4, tldwLanguage: 'en',
      tldwGatewayCapabilities: { supports_speed: false, supports_language: false }
    })
    await context.synthesize?.('hello')
    const options = vi.mocked(tldwClient.synthesizeSpeechDetailed).mock.calls.at(-1)?.[1]
    expect(options).not.toHaveProperty('speed')
    expect(options).not.toHaveProperty('language')
  })

  it.each([true, false])('uses saved chapter speed and language only when the explicit gateway supports them (%s)', async (supportsOptions) => {
    vi.mocked(fetchTtsProviders).mockResolvedValueOnce({
      supports_explicit_backend: true, voices: {}, providers: {
        'gateway:company-proxy': {
          models: ['Vendor/Exact'],
          model_capabilities: {
            'Vendor/Exact': { supports_speed: supportsOptions, supports_language: supportsOptions }
          }
        }
      }
    })
    const context = await resolveTtsProviderContext('hello', applyVoiceSpeedOverrides({
      provider: 'tldw', tldwBackend: 'gateway:company-proxy', tldwModel: 'Vendor/Exact',
      tldwVoice: 'Narrator', speed: 1.5, tldwLanguage: 'en-US'
    }))

    await context.synthesize?.('hello')

    const options = vi.mocked(tldwClient.synthesizeSpeechDetailed).mock.calls.at(-1)?.[1]
    expect(options).toMatchObject({ backend: 'gateway:company-proxy', model: 'Vendor/Exact' })
    if (supportsOptions) expect(options).toMatchObject({ speed: 1.5, language: 'en-US' })
    else {
      expect(options).not.toHaveProperty('speed')
      expect(options).not.toHaveProperty('language')
    }
  })

  it('passes the stored backend with an explicit fallback default', async () => {
    vi.mocked(getTldwTTSSelection).mockResolvedValueOnce({
      backend: "openrouter", model: "Vendor/Exact", voice: "Narrator", voiceMode: "catalog", format: "mp3", allowFallback: true
    })
    const context = await resolveTtsProviderContext('hello', {
      provider: 'tldw'
    })

    await context.synthesize?.('hello')

    expect(tldwClient.synthesizeSpeechDetailed).toHaveBeenCalledWith(
      'hello',
      expect.objectContaining({
        backend: 'openrouter',
        allowFallback: true
      })
    )
  })

  it('keeps empty backend preferences on the legacy inference path', async () => {
    const context = await resolveTtsProviderContext('hello', {
      provider: 'tldw'
    })

    await context.synthesize?.('hello')

    expect(tldwClient.synthesizeSpeechDetailed).toHaveBeenCalledWith(
      'hello',
      expect.not.objectContaining({ backend: expect.any(String) })
    )
    expect(context.cacheSettings).toMatchObject({ cacheable: true })
  })

  it('propagates actual backend and fallback metadata from the detailed capability gate', async () => {
    vi.mocked(tldwClient.synthesizeSpeechDetailed).mockResolvedValueOnce({
      buffer: new ArrayBuffer(8),
      actualBackend: 'openrouter',
      fallbackUsed: true
    })
    const context = await resolveTtsProviderContext('hello', {
      provider: 'tldw',
      tldwBackend: 'gateway:company-proxy'
    })

    await expect(context.synthesize?.('hello')).resolves.toMatchObject({
      actualBackend: 'openrouter',
      fallbackUsed: true
    })
  })

  it('captures OpenAI model and voice when provider context is resolved', async () => {
    vi.mocked(getOpenAITTSModel).mockResolvedValueOnce('model-a')
    vi.mocked(getOpenAITTSVoice).mockResolvedValueOnce('voice-a')
    vi.mocked(generateOpenAITTS).mockResolvedValueOnce(new ArrayBuffer(8))

    const context = await resolveTtsProviderContext('hello', { provider: 'openai' })
    vi.mocked(getOpenAITTSModel).mockResolvedValue('model-b')
    vi.mocked(getOpenAITTSVoice).mockResolvedValue('voice-b')

    await context.synthesize?.('next segment')

    expect(generateOpenAITTS).toHaveBeenCalledWith({
      text: 'next segment',
      model: 'model-a',
      voice: 'voice-a',
      speed: undefined,
      signal: undefined
    })
  })

  it('passes abort signals through OpenAI synthesis', async () => {
    const signal = new AbortController().signal
    vi.mocked(generateOpenAITTS).mockResolvedValueOnce(new ArrayBuffer(8))
    const context = await resolveTtsProviderContext('hello', { provider: 'openai' })

    await context.synthesize?.('hello', { signal })

    expect(generateOpenAITTS).toHaveBeenCalledWith(
      expect.objectContaining({ signal })
    )
  })

  it('normalizes mixed-case provider overrides before provider support checks', async () => {
    vi.mocked(generateOpenAITTS).mockResolvedValueOnce(new ArrayBuffer(8))

    const context = await resolveTtsProviderContext('hello', {
      provider: ' OpenAI ',
      openAiModel: 'model-a',
      openAiVoice: 'voice-a'
    })
    await context.synthesize?.('hello')

    expect(context.provider).toBe('openai')
    expect(context.supported).toBe(true)
    expect(generateOpenAITTS).toHaveBeenCalledWith(
      expect.objectContaining({
        text: 'hello',
        model: 'model-a',
        voice: 'voice-a'
      })
    )
  })

  it('passes abort signals through ElevenLabs synthesis', async () => {
    const signal = new AbortController().signal
    vi.mocked(getElevenLabsApiKey).mockResolvedValueOnce('eleven-key')
    vi.mocked(getElevenLabsModel).mockResolvedValueOnce('model-a')
    vi.mocked(getElevenLabsVoiceId).mockResolvedValueOnce('voice-a')
    vi.mocked(generateSpeech).mockResolvedValueOnce(new ArrayBuffer(8))
    const context = await resolveTtsProviderContext('hello', { provider: 'elevenlabs' })

    await context.synthesize?.('hello', { signal })

    expect(generateSpeech).toHaveBeenCalledWith(
      'eleven-key',
      'hello',
      'voice-a',
      'model-a',
      undefined,
      { signal }
    )
  })

  it('uses scoped browser voice listeners without overwriting global handlers', () => {
    const originalHandler = vi.fn()
    let voices: SpeechSynthesisVoice[] = []
    const listeners: EventListener[] = []
    const synthesis = {
      onvoiceschanged: originalHandler,
      getVoices: vi.fn(() => voices),
      addEventListener: vi.fn((_eventName: string, listener: EventListener) => {
        listeners.push(listener)
      }),
      removeEventListener: vi.fn()
    } as unknown as SpeechSynthesis
    const firstUtterance = {} as SpeechSynthesisUtterance
    const secondUtterance = {} as SpeechSynthesisUtterance
    const voice = { name: 'Browser Voice' } as SpeechSynthesisVoice

    const cleanupFirst = applyBrowserSpeechSynthesisVoice(
      firstUtterance,
      synthesis,
      'Browser Voice'
    )
    const cleanupSecond = applyBrowserSpeechSynthesisVoice(
      secondUtterance,
      synthesis,
      'Browser Voice'
    )
    voices = [voice]
    listeners.forEach((listener) => listener(new Event('voiceschanged')))

    expect(synthesis.onvoiceschanged).toBe(originalHandler)
    expect(synthesis.addEventListener).toHaveBeenCalledTimes(2)
    expect(firstUtterance.voice).toBe(voice)
    expect(secondUtterance.voice).toBe(voice)

    cleanupFirst()
    cleanupSecond()

    expect(synthesis.removeEventListener).toHaveBeenCalledTimes(2)
    expect(synthesis.removeEventListener).toHaveBeenCalledWith(
      'voiceschanged',
      listeners[0]
    )
    expect(synthesis.removeEventListener).toHaveBeenCalledWith(
      'voiceschanged',
      listeners[1]
    )
  })

  it('captures reusable text normalization at provider resolution time', async () => {
    vi.mocked(markdownToText).mockImplementation((text: string) => `plain:${text}`)

    const context = await resolveTtsProviderContext('hello', { provider: 'browser' })
    vi.mocked(isSSMLEnabled).mockResolvedValue(true)

    expect(context.utterance).toBe('plain:hello')
    expect(context.normalizeText?.('next')).toBe('plain:next')
  })

  it('captures the configured browser voice name for read-along playback', async () => {
    vi.mocked(getVoice).mockResolvedValueOnce('Voice A')

    const context = await resolveTtsProviderContext('hello', { provider: 'browser' })

    expect(context.browserVoiceName).toBe('Voice A')
  })
})
