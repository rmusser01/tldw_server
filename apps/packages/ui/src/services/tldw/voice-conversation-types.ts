export type VoiceConversationReason =
  | "ok"
  | "not_connected"
  | "transport_missing"
  | "auth_missing"
  | "audio_unhealthy"
  | "tts_config_missing"
  | "tts_provider_unsupported"
  | "model_missing"
  | "voice_chat_disconnected"
  | "voice_chat_tts_error"
  | "voice_chat_error"

export type VoiceConversationRuntimeError = {
  reason: Extract<
    VoiceConversationReason,
    "voice_chat_disconnected" | "voice_chat_tts_error" | "voice_chat_error"
  >
  message: string
}
