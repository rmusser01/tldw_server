import React from "react"
import { useTranslation } from "react-i18next"
import { shallow } from "zustand/shallow"
import {
  chatStyleIsSet,
  matchStylePreset,
  STYLE_PRESET_SETTINGS,
  styleValueLine,
  type StylePresetKey
} from "@/utils/style-presets"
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
      const preset = STYLE_PRESET_SETTINGS[key]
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
        // The send falls back to the store's values; clear them so the override is all that is sent.
        updateSettings(Object.fromEntries(CHAT_STYLE_KEYS.map((name) => [name, undefined])))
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
    if (target === "override")
      void record.updateSettings({ chatGenerationOverride: { ...(override ?? {}), enabled: false } })
    updateSettings(Object.fromEntries(CHAT_STYLE_KEYS.map((name) => [name, undefined])))
  }, [override, record, target, updateSettings])

  return React.useMemo(() => {
    if (target !== "store") {
      // What a character send carries (native-history-character-send): the override's temperature and
      // top-p while it is on, otherwise the store's; the penalties always come from the store.
      const ready = target === "override" ? record.isReady : true
      const overrideOn = target === "override" && override != null && override.enabled !== false
      const own: ChatStyleValues = {}
      const temperature = overrideOn && typeof override.temperature === "number" ? override.temperature : chat.temperature
      const topP = overrideOn && typeof override.top_p === "number" ? override.top_p : chat.topP
      if (typeof temperature === "number") own.temperature = temperature
      if (typeof topP === "number") own.topP = topP
      for (const key of ["frequencyPenalty", "presencePenalty"] as const)
        if (typeof chat[key] === "number") own[key] = chat[key]
      if (!chatStyleIsSet(own))
        return { preset: null, isSet: false, valueLine: t("playground:composer.tools.styleCharacterDefault", "Character default"), ready, choose, reset }
      const sent = resolveInheritedSampling(saved.device, { chat: own })
      return { preset: matchStylePreset(own), isSet: true, valueLine: styleValueLine(own, sent, t), ready, choose, reset }
    }
    const sent = resolveInheritedSampling(saved.device, { chat, perModel: saved.perModel })
    return { preset: matchStylePreset(chat), isSet: chatStyleIsSet(chat), valueLine: styleValueLine(chat, sent, t), ready: true, choose, reset }
  }, [chat, choose, override, record.isReady, reset, saved, t, target])
}
