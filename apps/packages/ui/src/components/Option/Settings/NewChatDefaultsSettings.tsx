import { Input, Switch } from "antd"
import { useStorage } from "@plasmohq/storage/hook"
import React from "react"
import { useTranslation } from "react-i18next"
import { SettingRow } from "@/components/Common/SettingRow"
import { setSystemPromptForNonRagOption, systemPromptForNonRagOption } from "@/services/tldw-server"
import { PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY } from "@/utils/output-formatting-guide"

/** Defaults for new chats (Settings › Chat): Markdown formatting and the default instructions. */
export const NewChatDefaultsSettings: React.FC = () => {
  const { t } = useTranslation("settings")
  // Same key the composer used, so an existing choice carries over.
  const [formatMarkdown, setFormatMarkdown] = useStorage(PLAYGROUND_APPEND_FORMATTING_GUIDE_PROMPT_STORAGE_KEY, false)
  const [instructions, setInstructions] = React.useState("")
  // Typing before the saved value arrives wins over it.
  const editedRef = React.useRef(false)
  React.useEffect(() => {
    let cancelled = false
    systemPromptForNonRagOption()
      .then((value) => {
        if (!cancelled && !editedRef.current) setInstructions(value ?? "")
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [])
  const markdownLabel = t("formatAnswersMarkdown", "Ask models to format answers in Markdown")
  const instructionsLabel = t("defaultInstructions", "Default instructions")
  return (
    <>
      <SettingRow
        label={markdownLabel}
        description={t(
          "formatAnswersMarkdownHelp",
          "Adds a short formatting guide to what each chat sends. Not sent in character chats."
        )}
        control={
          <Switch checked={Boolean(formatMarkdown)} onChange={(checked) => void setFormatMarkdown(checked)} aria-label={markdownLabel} />
        }
      />
      <SettingRow
        label={instructionsLabel}
        description={t("defaultInstructionsHelp", "Sent in new chats until you give a chat its own instructions.")}
        control={
          <Input.TextArea
            aria-label={instructionsLabel}
            value={instructions}
            onChange={(event) => {
              editedRef.current = true
              setInstructions(event.target.value)
              // Saved as typed: leaving Settings without clicking away keeps the text.
              void setSystemPromptForNonRagOption(event.target.value)
            }}
            autoSize={{ minRows: 2, maxRows: 6 }}
            className="w-72"
          />
        }
      />
    </>
  )
}
