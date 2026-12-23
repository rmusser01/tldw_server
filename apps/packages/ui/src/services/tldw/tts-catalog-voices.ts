import type { TldwTtsModelCapabilities, TldwTtsProviderCapabilities } from "./audio-providers"

export const isTtsGatewayBackend = (id?: string): boolean =>
  id === "openrouter" || Boolean(id?.startsWith("gateway:"))

export const allowsManualGatewayVoice = (caps?: TldwTtsModelCapabilities): boolean =>
  caps?.allows_manual_voice ?? (caps?.requires_freeform_voice === true ||
    (!caps?.default_voice && !caps?.voices?.length))

export function gatewayModelVoiceIds(caps?: TldwTtsModelCapabilities): string[] {
  return Array.from(new Set([
    ...(caps?.default_voice ? [caps.default_voice] : []),
    ...(caps?.voices ?? []),
    ...(allowsManualGatewayVoice(caps) ? caps?.suggested_voices ?? [] : [])
  ]))
}

export const isPartialTtsDiscovery = (discovery?: TldwTtsProviderCapabilities["discovery"]): boolean =>
  discovery?.status === "stale" || discovery?.status === "unavailable"

export const gatewayPreviewFormat = (caps?: TldwTtsModelCapabilities): "mp3" | "wav" | null => {
  if (!caps?.formats || caps.formats.includes("mp3")) return "mp3"
  return caps.formats.includes("wav") ? "wav" : null
}
