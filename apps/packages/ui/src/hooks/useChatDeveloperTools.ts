import { useSetting } from "@/hooks/useSetting"
import { coerceBoolean, defineSetting } from "@/services/settings/registry"
import { CHAT_DEVELOPER_TOOLS_SETTING } from "@/services/settings/ui-settings"

const FALLBACK_CHAT_DEVELOPER_TOOLS_SETTING = defineSetting(
  "chatDeveloperTools",
  false,
  (value) => coerceBoolean(value, false)
)

/**
 * Explicit opt-in preference for developer-only /chat controls (cost estimation,
 * raw payload preview, parameter presets, startup templates), replacing the
 * retired Casual / Pro sidebar mode toggle on WebUI /chat (ADR-097).
 */
export const useChatDeveloperTools = (): readonly [
  boolean,
  (value: boolean) => Promise<void>
] => {
  const settingDef =
    CHAT_DEVELOPER_TOOLS_SETTING &&
    typeof CHAT_DEVELOPER_TOOLS_SETTING === "object" &&
    "key" in CHAT_DEVELOPER_TOOLS_SETTING
      ? CHAT_DEVELOPER_TOOLS_SETTING
      : FALLBACK_CHAT_DEVELOPER_TOOLS_SETTING
  const [enabled, setEnabled] = useSetting(settingDef)
  return [Boolean(enabled), setEnabled] as const
}
