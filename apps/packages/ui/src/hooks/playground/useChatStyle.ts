import React from "react"
import { useTranslation } from "react-i18next"
import { shallow } from "zustand/shallow"
import { getPresetByKey } from "@/components/Option/Playground/ParameterPresets"
import {
  matchStylePreset,
  chatStyleIsSet,
  styleValueLine,
  type StylePresetKey
} from "@/components/Option/Playground/style-presets"
import type { ChatStyleValues } from "@/db/dexie/types"
import { getSavedModelSettings, resolveInheritedSampling } from "@/models/chat-sampling-defaults"
import { getAllDefaultModelSettings } from "@/services/model-settings"
import { useStoreChatModelSettings } from "@/store/model"
import type { ChatGenerationOverride, ChatSettingsRecord } from "@/types/chat-session-settings"
import { CHAT_STYLE_KEYS } from "@/utils/chat-tool-state"
import { parseProviderQualifiedModelSelection } from "@/utils/resolve-api-provider"

export type ChatStyleTarget = "store" | "characterStore" | "override"

export type ChatStyle = {
  preset: StylePresetKey | null
  isSet: boolean
  valueLine: string
  ready: boolean
  choose: (key: StylePresetKey) => void
  reset: () => void
}

/** Where a chat's Style is written. Saved character chats send only their generation override. */
export function chatStyleTarget(input: {
  trackedCharacter: boolean
  serverChatId: string | null
  savedRoleplay: boolean
}): ChatStyleTarget {
  if (input.savedRoleplay || (input.trackedCharacter && input.serverChatId)) return "override"
  return input.trackedCharacter ? "characterStore" : "store"
}

// The character send path refuses top-k and repeat penalty.
const CHARACTER_STYLE_KEYS = ["temperature", "topP", "frequencyPenalty", "presencePenalty"] as const

type ChatSettingsRecordHandle = {
  settings: Partial<ChatSettingsRecord> | null
  updateSettings: (patch: Partial<ChatSettingsRecord>) => unknown
  isReady: boolean
}

/** The Style row's state: what this chat sends, which preset it matches, and how to change it. */
export function useChatStyle(input: {
  modelId: string | null
  serverChatId: string | null
  trackedCharacter: boolean
  savedRoleplay: boolean
  /** The chat's settings record, from the caller's useChatSettingsRecord. */
  record: ChatSettingsRecordHandle
}): ChatStyle {
  const { t } = useTranslation(["playground"])
  const target = chatStyleTarget(input)
  const chat = useStoreChatModelSettings(
    (state) => {
      const values: ChatStyleValues = {}
      for (const key of CHAT_STYLE_KEYS) if (typeof state[key] === "number") values[key] = state[key]
      return values
    },
    shallow
  )
  const updateSettings = useStoreChatModelSettings((state) => state.updateSettings)
  const [saved, setSaved] = React.useState<{ device: ChatStyleValues | null; perModel: ChatStyleValues | null }>({
    device: null,
    perModel: null
  })
  React.useEffect(() => {
    let cancelled = false
    const selection = input.modelId ? parseProviderQualifiedModelSelection(input.modelId) : null
    void Promise.all([
      getAllDefaultModelSettings().catch(() => null),
      input.modelId
        ? getSavedModelSettings(input.modelId, selection?.provider ? selection.modelId : null).catch(() => null)
        : Promise.resolve(null)
    ]).then(([device, perModel]) => {
      if (!cancelled) setSaved({ device: device as ChatStyleValues | null, perModel: perModel as ChatStyleValues | null })
    })
    return () => {
      cancelled = true
    }
  }, [input.modelId])

  const override = (input.record.settings?.chatGenerationOverride ?? null) as ChatGenerationOverride | null
  const { record } = input

  const choose = React.useCallback(
    (key: StylePresetKey) => {
      const preset = getPresetByKey(key)?.settings ?? {}
      if (target === "override") {
        void record.updateSettings({
          chatGenerationOverride: {
            ...(override ?? {}),
            enabled: true,
            temperature: preset.temperature,
            top_p: preset.topP,
            repetition_penalty: preset.repeatPenalty
          }
        })
        return
      }
      const keys = target === "characterStore" ? CHARACTER_STYLE_KEYS : CHAT_STYLE_KEYS
      updateSettings(
        Object.fromEntries(CHAT_STYLE_KEYS.map((name) => [name, (keys as readonly string[]).includes(name) ? preset[name] : undefined]))
      )
    },
    [override, record, target, updateSettings]
  )

  const reset = React.useCallback(() => {
    if (target === "override") {
      void record.updateSettings({ chatGenerationOverride: { ...(override ?? {}), enabled: false } })
      return
    }
    updateSettings(Object.fromEntries(CHAT_STYLE_KEYS.map((name) => [name, undefined])))
  }, [override, record, target, updateSettings])

  return React.useMemo(() => {
    if (target === "override") {
      if (!override?.enabled)
        return { preset: null, isSet: false, valueLine: t("playground:composer.tools.styleCharacterDefault", "Character default"), ready: record.isReady, choose, reset }
      const own: ChatStyleValues = {}
      if (typeof override.temperature === "number") own.temperature = override.temperature
      if (typeof override.top_p === "number") own.topP = override.top_p
      const sent = resolveInheritedSampling(saved.device, { chat: own })
      return { preset: matchStylePreset(own), isSet: true, valueLine: styleValueLine(own, sent, t), ready: record.isReady, choose, reset }
    }
    const sent = resolveInheritedSampling(saved.device, { chat, perModel: saved.perModel })
    return { preset: matchStylePreset(chat), isSet: chatStyleIsSet(chat), valueLine: styleValueLine(chat, sent, t), ready: true, choose, reset }
  }, [chat, choose, override, record.isReady, reset, saved, t, target])
}
