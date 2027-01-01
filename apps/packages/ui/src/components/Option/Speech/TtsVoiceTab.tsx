import React, { useEffect, useId, useRef } from "react"
import { Button, Select, Slider, Switch } from "antd"
import type { RefSelectProps } from "antd/es/select"
import { useTranslation } from "react-i18next"
import { VoicePreviewButton } from "@/components/Common/VoicePreviewButton"
import { GatewayVoiceField } from "@/components/Common/GatewayVoiceField"
import { TTS_PROVIDER_OPTIONS } from "@/services/tts-providers"

type Props = {
  provider: string
  model: string
  voice: string
  backend?: string
  backendOptions?: { label: string; value: string }[]
  onBackendChange?: (value: string) => void
  selectionDisabled?: boolean
  transient?: boolean
  voiceMode?: "catalog" | "manual"
  allowFallback?: boolean
  allowsManualVoice?: boolean
  partialDiscovery?: boolean
  previewDisabledReason?: string | null
  previewFormat?: "mp3" | "wav" | null
  onProviderChange: (value: string) => void
  onModelChange: (value: string) => void
  onVoiceChange: (value: string, voiceMode?: "catalog" | "manual") => void
  modelOptions: { label: string; value: string }[]
  voiceOptions: { label: string; value: string }[]
  language?: string
  onLanguageChange?: (value: string) => void
  languageOptions?: { label: string; value: string }[]
  emotion?: string
  onEmotionChange?: (value: string) => void
  emotionIntensity?: number
  onEmotionIntensityChange?: (value: number) => void
  supportsEmotion?: boolean
  useVoiceRoles?: boolean
  onVoiceRolesChange?: (value: boolean) => void
  voiceRolesContent?: React.ReactNode
  onOpenVoiceMixer?: () => void
  focusField: string | null
  onFocusHandled: () => void
}

const showModel = (provider: string) => provider !== "browser"
const showEmotion = (provider: string) => provider === "tldw"
const showVoiceRoles = (provider: string) => provider === "tldw"

export const TtsVoiceTab: React.FC<Props> = (props) => {
  const { t } = useTranslation("playground")
  const modelRef = useRef<RefSelectProps>(null)
  const voiceRef = useRef<{ focus: () => void } | null>(null)
  const voiceId = useId()
  const voiceLabel = t("tts.voice.label", "Voice")
  const { focusField, onFocusHandled } = props

  useEffect(() => {
    if (!focusField) return
    const timer = setTimeout(() => {
      if (focusField === "model") modelRef.current?.focus()
      if (focusField === "voice") voiceRef.current?.focus()
      onFocusHandled()
    }, 100)
    return () => clearTimeout(timer)
  }, [focusField, onFocusHandled])

  return (
    <div className="space-y-4">
      <div>
        <label className="text-sm text-text mb-1 block">Provider</label>
        <Select
          className="w-full"
          value={props.provider}
          onChange={props.onProviderChange}
          options={TTS_PROVIDER_OPTIONS.map(({ label, value }) => ({ label, value }))}
        />
      </div>
      {props.backendOptions && (
        <div>
          <label className="text-sm text-text mb-1 block">
            {t("tts.voice.backend", "Speech TTS backend")}
          </label>
          <Select
            aria-label={t("tts.voice.backend", "Speech TTS backend")}
            className="w-full"
            value={props.backend || ""}
            options={props.backendOptions}
            disabled={props.selectionDisabled}
            onChange={props.onBackendChange}
          />
        </div>
      )}
      {props.transient && (
        <p role="status" className="text-xs text-text-subtle">
          {t("tts.preferences.temporary", "These choices are temporary. Switch backends to restore remembered choices.")}
        </p>
      )}
      {showModel(props.provider) && (
        <div>
          <label className="text-sm text-text mb-1 block">Model</label>
          <Select
            ref={modelRef}
            className="w-full"
            value={props.model}
            onChange={props.onModelChange}
            disabled={props.selectionDisabled}
            options={props.modelOptions}
            showSearch
            optionFilterProp="label"
          />
        </div>
      )}
      <div>
        <label htmlFor={voiceId} className="text-sm text-text mb-1 block">{voiceLabel}</label>
        {props.allowsManualVoice !== undefined ? (
          <GatewayVoiceField
            key={JSON.stringify([props.backend, props.model])}
            id={voiceId}
            label={voiceLabel}
            value={props.voice}
            voiceMode={props.voiceMode}
            onChange={props.onVoiceChange}
            options={props.voiceOptions}
            allowsManualVoice={props.allowsManualVoice}
            disabled={props.selectionDisabled}
            controlRef={(node) => { voiceRef.current = node }}
          />
        ) : (
          <Select
            ref={(node) => { voiceRef.current = node }}
            id={voiceId}
            aria-label={voiceLabel}
            className="w-full"
            value={props.voice}
            onChange={(value) => props.onVoiceChange(value, "catalog")}
            disabled={props.selectionDisabled}
            options={props.voiceOptions}
            showSearch
            optionFilterProp="label"
          />
        )}
        {props.partialDiscovery && (
          <p role="status" className="mt-1 text-xs text-text-subtle">
            {t("tts.voice.catalogIncomplete", "Live discovery is incomplete. Your current model and voice are kept.")}
          </p>
        )}
        {props.provider !== "browser" && (
          <div className="mt-1">
            <VoicePreviewButton
              model={props.model}
              voice={props.voice}
              provider={props.provider}
              backend={props.backend}
              allowFallback={props.allowFallback}
              responseFormat={props.previewFormat ?? undefined}
              disabledReason={props.previewDisabledReason || (props.previewFormat === null
                ? t("tts.voice.previewFormatUnavailable", "This model does not support MP3 or WAV preview.")
                : null)}
            />
          </div>
        )}
        {props.onOpenVoiceMixer && (
          <Button type="link" size="small" className="px-0" onClick={props.onOpenVoiceMixer}>
            {t("playground:tts.mixer.openMixer", "Mix a voice")}
          </Button>
        )}
      </div>
      {props.languageOptions && props.languageOptions.length > 0 && (
        <div>
          <label className="text-sm text-text mb-1 block">Language</label>
          <Select
            className="w-full"
            value={props.language}
            onChange={props.onLanguageChange}
            options={props.languageOptions}
            allowClear
            placeholder="Auto"
          />
        </div>
      )}
      {showEmotion(props.provider) && props.supportsEmotion && (
        <>
          <div>
            <label className="text-sm text-text mb-1 block">Emotion preset</label>
            <Select
              className="w-full"
              value={props.emotion}
              onChange={props.onEmotionChange}
              allowClear
              placeholder="Default"
              options={[
                { label: "Neutral", value: "neutral" },
                { label: "Calm", value: "calm" },
                { label: "Energetic", value: "energetic" },
                { label: "Happy", value: "happy" },
                { label: "Sad", value: "sad" },
                { label: "Angry", value: "angry" }
              ]}
            />
          </div>
          <div>
            <label className="text-sm text-text mb-1 block">Emotion intensity</label>
            <Slider
              min={0.1}
              max={2}
              step={0.1}
              value={props.emotionIntensity ?? 1}
              onChange={props.onEmotionIntensityChange}
            />
          </div>
        </>
      )}
      {showVoiceRoles(props.provider) && props.onVoiceRolesChange && (
        <div className="rounded-md border border-border p-3 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-sm text-text">Multi-voice narration</div>
              <div className="text-xs text-text-subtle">
                Assign roles to 1–4 voices for multi-speaker output.
              </div>
            </div>
            <Switch
              size="small"
              checked={props.useVoiceRoles ?? false}
              onChange={props.onVoiceRolesChange}
            />
          </div>
          {props.useVoiceRoles && props.voiceRolesContent}
        </div>
      )}
    </div>
  )
}
